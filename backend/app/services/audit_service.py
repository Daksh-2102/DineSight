"""
DineSight AI - Append-Only Audit, Model Registry & FTS5 Indexing Service
=========================================================================
Implements immutable audit logging (NFR-09), model & license seeding (NFR-12, NFR-14),
retention defaults (NFR-11), and SQLite FTS5 caption indexing (FR-32).
"""

import json
from typing import Any, Dict, List, Optional
from sqlalchemy import text
from sqlalchemy.orm import Session

from backend.app.db.models import (
    AuditLogEntry,
    IndexConfigurationVersion,
    ModelRegistryEntry,
    RetentionPolicyConfig,
    TemporalEventRecord,
)


DEFAULT_WSQI_WEIGHTS = {
    "S1_approach_promptness": 0.35,
    "S2_on_time_rate": 0.25,
    "S3_attendance_continuity": 0.25,
    "S4_revisit_regularity": 0.15,
}

DEFAULT_RSQI_WEIGHTS = {
    "R1_approach_promptness": 0.25,
    "R2_on_time_rate": 0.20,
    "R3_attendance_continuity": 0.20,
    "R4_incident_rate": 0.20,
    "R5_workload_balance": 0.15,
    "R6_crm_rating": 0.00,
}

DEFAULT_INDEX_THRESHOLDS = {
    "T_good_sec": 30.0,
    "T_delay_sec": 60.0,
    "T_poor_sec": 180.0,
    "U_max": 0.5,
    "I_max_per_100": 20.0,
    "CV_max": 1.0,
    "min_weight_share": 0.6,
    "N_min_seatings": 10,
    "min_coverage": 0.7,
    "revisit_window_sec": 300.0,
    "long_seating_min_sec": 120.0,
    "service_distance_norm": 0.22,
}


def record_audit(
    db: Session,
    actor_username: str,
    actor_role: str,
    action: str,
    target_type: str,
    target_id: str,
    old_state: Optional[Any] = None,
    new_state: Optional[Any] = None,
    note: Optional[str] = None,
    commit: bool = True,
) -> AuditLogEntry:
    """Append an immutable audit log entry (NFR-09)."""
    entry = AuditLogEntry(
        actor_username=str(actor_username or "system"),
        actor_role=str(actor_role or "system"),
        action=str(action),
        target_type=str(target_type),
        target_id=str(target_id),
        old_state_json=json.dumps(old_state, default=str) if old_state is not None else None,
        new_state_json=json.dumps(new_state, default=str) if new_state is not None else None,
        note=note,
    )
    db.add(entry)
    if commit:
        db.commit()
        db.refresh(entry)
    else:
        db.flush()
    return entry


def sync_event_fts(
    db: Session,
    event_id: str,
    caption: str,
    vlm_description: Optional[str] = None,
    tags: Optional[str] = None,
) -> None:
    """Upsert event text into the SQLite FTS5 BM25 virtual index."""
    try:
        db.execute(text("DELETE FROM event_fts WHERE event_id = :eid"), {"eid": event_id})
        db.execute(
            text(
                "INSERT INTO event_fts (event_id, caption, vlm_description, tags) "
                "VALUES (:eid, :cap, :vlm, :tags)"
            ),
            {
                "eid": event_id,
                "cap": caption or "",
                "vlm": vlm_description or "",
                "tags": tags or "",
            },
        )
    except Exception:
        # Safe degradation if engine is not SQLite FTS5-enabled
        pass


def get_active_index_config(db: Session) -> IndexConfigurationVersion:
    """Return the active WSQI/RSQI configuration version, seeding v1.0.0 if missing."""
    cfg = (
        db.query(IndexConfigurationVersion)
        .filter(IndexConfigurationVersion.is_active == True)  # noqa: E712
        .order_by(IndexConfigurationVersion.id.desc())
        .first()
    )
    if cfg:
        return cfg
    cfg = IndexConfigurationVersion(
        version="v1.0.0",
        wsqi_weights_json=json.dumps(DEFAULT_WSQI_WEIGHTS),
        rsqi_weights_json=json.dumps(DEFAULT_RSQI_WEIGHTS),
        thresholds_json=json.dumps(DEFAULT_INDEX_THRESHOLDS),
        is_active=True,
        updated_by="system",
        change_note="Initial illustrative SRS Appendix B placeholders (experimental until validated)",
    )
    db.add(cfg)
    db.commit()
    db.refresh(cfg)
    return cfg


def get_retention_policy(db: Session) -> RetentionPolicyConfig:
    """Return persisted retention and optional integration configuration."""
    pol = db.query(RetentionPolicyConfig).filter(RetentionPolicyConfig.id == 1).first()
    if pol:
        return pol
    pol = RetentionPolicyConfig(id=1)
    db.add(pol)
    db.commit()
    db.refresh(pol)
    return pol


def seed_srs_defaults(db: Session) -> None:
    """Seed initial SRS configuration versions, retention policy, and model registry."""
    get_active_index_config(db)
    get_retention_policy(db)

    default_models: List[Dict[str, str]] = [
        {
            "model_name": "yolov8n",
            "version": "8.x-coco",
            "capability": "object_detection",
            "license_name": "AGPL-3.0 (Ultralytics)",
            "status": "active",
            "device": "CPU/CUDA",
            "notes": "Pretrained person, chair, and tableware detection baseline.",
        },
        {
            "model_name": "bytetrack",
            "version": "eccv2022-mot",
            "capability": "multi_object_tracking",
            "license_name": "MIT",
            "status": "active",
            "device": "CPU",
            "notes": "Ephemeral session-scoped tracking without facial or appearance embeddings.",
        },
        {
            "model_name": "efficientnet_b0_scene",
            "version": "imagenet-v1",
            "capability": "scene_classification",
            "license_name": "Apache-2.0 (torchvision)",
            "status": "baseline",
            "device": "CPU/CUDA",
            "notes": "Zero-shot semantic baseline for restaurant vs non-restaurant gating.",
        },
        {
            "model_name": "temporal_rule_engine",
            "version": "temporal_rules_v1",
            "capability": "temporal_event_detection",
            "license_name": "MIT (Internal)",
            "status": "active",
            "device": "CPU",
            "notes": "Deterministic track+ROI rules for seated, approach, left, unattended events.",
        },
        {
            "model_name": "sqlite_fts5_bm25",
            "version": "bm25-v1",
            "capability": "video_event_search",
            "license_name": "Public Domain (SQLite)",
            "status": "active",
            "device": "CPU",
            "notes": "Structured filter + lexical BM25 retrieval over indexed event captions.",
        },
        {
            "model_name": "local_vlm_adapter",
            "version": "SmolVLM-256M-Instruct",
            "capability": "clip_scene_description",
            "license_name": "Apache-2.0 (HuggingFaceTB)",
            "status": "active",
            "device": "CPU (local cached)",
            "notes": "Lightweight local SmolVLM-256M-Instruct (~256M params); event-triggered, local-only, labelled hypothesis.",
        },
    ]

    for m in default_models:
        existing = db.query(ModelRegistryEntry).filter(ModelRegistryEntry.model_name == m["model_name"]).first()
        if not existing:
            db.add(ModelRegistryEntry(**m))
        elif m["model_name"] == "local_vlm_adapter" and existing.version == "qwen2-vl-optional-v1":
            existing.version = m["version"]
            existing.license_name = m["license_name"]
            existing.status = m["status"]
            existing.device = m["device"]
            existing.notes = m["notes"]
    db.commit()
