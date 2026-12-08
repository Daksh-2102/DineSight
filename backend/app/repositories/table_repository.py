"""
DineSight AI - Table Repository (Module 4: Repositories)
========================================================
Handles CRUD queries and automated seeding for physical dining tables.
"""

from datetime import datetime, timezone
import json
import os
from typing import Dict, List, Optional
from sqlalchemy import select
from sqlalchemy.orm import Session

from backend.app.db.models import RestaurantTable


class TableRepository:
    """Data access repository for RestaurantTable entities."""

    def __init__(self, db: Session):
        self.db = db

    def get_by_id(self, table_id: str) -> Optional[RestaurantTable]:
        """Retrieve a table by its unique identifier (e.g. 'table_1')."""
        return self.db.query(RestaurantTable).filter(RestaurantTable.id == table_id).first()

    def get_all(
        self,
        active_only: bool = True,
        table_ids: Optional[List[str]] = None,
    ) -> List[RestaurantTable]:
        """Retrieve registered tables, optionally filtered to a specific ROI layout table ID list."""
        query = self.db.query(RestaurantTable)
        if active_only:
            query = query.filter(RestaurantTable.is_active == True)  # noqa: E712
        if table_ids:
            query = query.filter(RestaurantTable.id.in_(table_ids))
        return query.order_by(RestaurantTable.id.asc()).all()

    def create_or_update(
        self,
        table_id: str,
        table_name: str,
        max_capacity: int = 2,
        is_active: bool = True,
    ) -> RestaurantTable:
        """Create a new table or update existing table metadata."""
        table = self.get_by_id(table_id)
        if table:
            table.table_name = table_name
            table.max_capacity = max_capacity
            table.is_active = is_active
        else:
            table = RestaurantTable(
                id=table_id,
                table_name=table_name,
                max_capacity=max_capacity,
                is_active=is_active,
                created_at=datetime.now(timezone.utc),
            )
            self.db.add(table)
        self.db.commit()
        self.db.refresh(table)
        return table

    def seed_from_config(self, config_path: str = "config/rois.json") -> List[RestaurantTable]:
        """
        Seed or sync database tables from the perspective ROI configuration.
        Ensures table metadata in SQLite matches config/rois.json without duplicates.
        """
        if not os.path.exists(config_path):
            raise FileNotFoundError(f"ROI configuration file not found at: {config_path}")

        with open(config_path, "r", encoding="utf-8") as f:
            roi_data = json.load(f)

        tables_config = roi_data.get("tables", [])
        seeded_tables: List[RestaurantTable] = []

        for tbl in tables_config:
            t_id = tbl.get("id")
            t_name = tbl.get("name", t_id.replace("_", " ").title())
            cap = int(tbl.get("max_capacity", 2))

            table = self.create_or_update(
                table_id=t_id,
                table_name=t_name,
                max_capacity=cap,
                is_active=True,
            )
            seeded_tables.append(table)

        return seeded_tables

    def count_active(self) -> int:
        """Return the count of active tables."""
        return self.db.query(RestaurantTable).filter(RestaurantTable.is_active == True).count()  # noqa: E712
