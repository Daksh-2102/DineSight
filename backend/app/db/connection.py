"""
DineSight AI - Database Connection & Session Management (Module 4: Database)
============================================================================
Manages SQLite engine lifecycle, connection parameters, foreign-key enforcement,
session creation, and database initialization.
"""

import os
from typing import Generator, Optional
from dotenv import load_dotenv
from sqlalchemy import create_engine, event
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session, sessionmaker

from backend.app.db.base import Base

# Load environment configuration
load_dotenv()

# Centralized Database URL configuration (defaults to local data/dinesight.db)
DATABASE_URL = os.getenv("DATABASE_URL", "sqlite:///./data/dinesight.db")

# SQLite connection arguments: allow multi-threaded access for FastAPI / CV workers
connect_args = {}
if DATABASE_URL.startswith("sqlite"):
    connect_args["check_same_thread"] = False


# Create standard SQLAlchemy engine
engine = create_engine(
    DATABASE_URL,
    connect_args=connect_args,
    echo=False,  # Set to True for verbose SQL query logging during debug
)


# SQLite Foreign Key Constraint Enforcement
@event.listens_for(Engine, "connect")
def set_sqlite_pragma(dbapi_connection, connection_record):
    """
    Enforce foreign key constraints on SQLite connections.
    SQLite has foreign key checking disabled by default; PRAGMA foreign_keys = ON
    ensures relational integrity between tables and events.
    """
    # Only execute pragma on SQLite connections
    cursor = dbapi_connection.cursor()
    try:
        cursor.execute("PRAGMA foreign_keys=ON")
    except Exception:
        pass
    finally:
        cursor.close()


# Database Session Factory
SessionLocal = sessionmaker(
    autocommit=False,
    autoflush=False,
    bind=engine,
)


def get_db() -> Generator[Session, None, None]:
    """
    FastAPI dependency that provides a transactional database session per request.
    Automatically closes the session when the request context finishes.
    """
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


def ensure_db_directory(db_url: str) -> None:
    """Ensure parent directory exists for file-based SQLite databases."""
    if db_url.startswith("sqlite:///") and not db_url.startswith("sqlite:///:memory:"):
        # Strip scheme prefix
        file_path = db_url.replace("sqlite:///", "")
        dir_path = os.path.dirname(file_path)
        if dir_path and not os.path.exists(dir_path):
            os.makedirs(dir_path, exist_ok=True)


def _apply_sqlite_migrations(target_engine: Engine) -> None:
    """
    Backward-compatible SQLite column migration:
    Adds `session_id` to legacy tables on existing SQLite databases without
    dropping or modifying historical data.
    """
    if not str(target_engine.url).startswith("sqlite"):
        return

    migrated_tables = (
        "table_state_events",
        "queue_sessions",
        "occupancy_snapshots",
        "footfall_events",
    )
    with target_engine.begin() as conn:
        for tbl in migrated_tables:
            cols = [row[1] for row in conn.exec_driver_sql(f"PRAGMA table_info({tbl})").fetchall()]
            if cols and "session_id" not in cols:
                conn.exec_driver_sql(
                    f"ALTER TABLE {tbl} ADD COLUMN session_id VARCHAR(64) NOT NULL DEFAULT 'LEGACY_SESSION'"
                )
                conn.exec_driver_sql(
                    f"CREATE INDEX IF NOT EXISTS ix_{tbl}_session_id ON {tbl} (session_id)"
                )

        user_cols = [row[1] for row in conn.exec_driver_sql("PRAGMA table_info(user_accounts)").fetchall()]
        if user_cols and "camera_permissions_json" not in user_cols:
            conn.exec_driver_sql(
                "ALTER TABLE user_accounts ADD COLUMN camera_permissions_json TEXT"
            )

        # Phase 2 backward-compatible migrations on temporal_events
        te_cols = [row[1] for row in conn.exec_driver_sql("PRAGMA table_info(temporal_events)").fetchall()]
        if te_cols:
            extra_te_cols = {
                "evidence_json": "TEXT",
                "vlm_model_name": "VARCHAR(64)",
                "vlm_confidence": "FLOAT",
                "vlm_status": "VARCHAR(32)",
            }
            for col_name, col_type in extra_te_cols.items():
                if col_name not in te_cols:
                    conn.exec_driver_sql(f"ALTER TABLE temporal_events ADD COLUMN {col_name} {col_type}")

        # Create SQLite FTS5 virtual table for BM25 lexical caption search (FR-32)
        try:
            conn.exec_driver_sql(
                "CREATE VIRTUAL TABLE IF NOT EXISTS event_fts USING fts5("
                "event_id UNINDEXED, caption, vlm_description, tags, "
                "tokenize='porter unicode61'"
                ")"
            )
        except Exception:
            pass


def init_db(engine_override: Optional[Engine] = None) -> None:
    """
    Initialize database schema by creating all registered SQLAlchemy tables
    and applying backward-compatible SQLite migrations.
    """
    target_engine = engine_override or engine
    ensure_db_directory(str(target_engine.url))

    # Import models so Base.metadata is fully populated
    import backend.app.db.models  # noqa: F401

    Base.metadata.create_all(bind=target_engine)
    _apply_sqlite_migrations(target_engine)


def reset_db(engine_override: Optional[Engine] = None) -> None:
    """
    Drop and recreate all tables in the database.
    WARNING: Drops all existing records. Use strictly for development or tests.
    """
    target_engine = engine_override or engine
    import backend.app.db.models  # noqa: F401

    Base.metadata.drop_all(bind=target_engine)
    Base.metadata.create_all(bind=target_engine)
    _apply_sqlite_migrations(target_engine)
