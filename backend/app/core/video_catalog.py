"""
DineSight AI - Validated CCTV Video Source Catalog
=================================================
Whitelisted video sources and matched ROI configurations so the web dashboard
can switch between CCTV recordings safely without exposing unrestricted filesystem paths.
"""

import json
import os
from typing import Any, Dict, List, Optional


VIDEO_CATALOG: Dict[str, Dict[str, Any]] = {
    "cctv_1796713816471": {
        "source_id": "cctv_1796713816471",
        "label": "New Cafe CCTV Recording (1796713816471.mp4)",
        "video_path": "1796713816471.mp4",
        "roi_config_path": "config/rois_1796713816471.json",
        "default_session_id": "CCTV_1796713816471",
        "description": "1920x1088 HEVC @ 6 FPS (~27m 12s). 6 calibrated dining tables (T1-T6). No dedicated queue/entrance.",
    },
    "sample_restaurant": {
        "source_id": "sample_restaurant",
        "label": "Reference Sample CCTV (restaurant_cctv_sample.mp4)",
        "video_path": "data/sample_videos/restaurant_cctv_sample.mp4",
        "roi_config_path": "config/rois.json",
        "default_session_id": "SAMPLE_RESTAURANT_CCTV",
        "description": "848x480 @ 25 FPS (59s). 5 tables (table_1-5), service counter, queue zone & entrance tripwire.",
    },
}


def load_roi_capabilities(roi_config_path: str) -> Dict[str, Any]:
    """Read queue/entrance availability flags and table IDs from an ROI JSON file."""
    if not os.path.exists(roi_config_path):
        return {
            "table_ids": [],
            "queue_supported": False,
            "entrance_supported": False,
            "queue_unavailable_reason": "ROI configuration file missing.",
            "entrance_unavailable_reason": "ROI configuration file missing.",
        }
    with open(roi_config_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    has_queue_poly = bool(data.get("queue"))
    has_entrance_poly = bool(data.get("entrance") and data["entrance"].get("tripwire"))
    queue_supported = bool(data.get("queue_supported", has_queue_poly)) and has_queue_poly
    entrance_supported = bool(data.get("entrance_supported", has_entrance_poly)) and has_entrance_poly

    return {
        "table_ids": [t["id"] for t in data.get("tables", [])],
        "queue_supported": queue_supported,
        "entrance_supported": entrance_supported,
        "queue_unavailable_reason": data.get(
            "queue_unavailable_reason",
            None if queue_supported else "Queue region not configured for this camera.",
        ),
        "entrance_unavailable_reason": data.get(
            "entrance_unavailable_reason",
            None if entrance_supported else "Entrance tripwire not visible in this camera view.",
        ),
    }


def list_available_sources() -> List[Dict[str, Any]]:
    """Return catalog entries enriched with file existence and capability metadata."""
    items = []
    for src_id, meta in VIDEO_CATALOG.items():
        exists = os.path.exists(meta["video_path"])
        caps = load_roi_capabilities(meta["roi_config_path"])
        items.append({
            **meta,
            "exists": exists,
            "table_count": len(caps["table_ids"]),
            "table_ids": caps["table_ids"],
            "queue_supported": caps["queue_supported"],
            "entrance_supported": caps["entrance_supported"],
        })
    return items


def resolve_video_source(source_id: str) -> Dict[str, Any]:
    """Safely resolve a whitelisted source_id to its validated paths and capabilities."""
    if source_id not in VIDEO_CATALOG:
        raise ValueError(f"Unknown or unauthorized video source ID: '{source_id}'")
    entry = dict(VIDEO_CATALOG[source_id])
    if not os.path.exists(entry["video_path"]):
        raise FileNotFoundError(f"Configured video file not found: '{entry['video_path']}'")
    if not os.path.exists(entry["roi_config_path"]):
        raise FileNotFoundError(f"Configured ROI file not found: '{entry['roi_config_path']}'")
    caps = load_roi_capabilities(entry["roi_config_path"])
    entry.update(caps)
    return entry


def infer_catalog_for_path(video_path: str) -> Optional[Dict[str, Any]]:
    """Match a CLI video path (e.g. from run.py --source) to its catalog entry if registered."""
    norm_in = os.path.normpath(str(video_path)).lower()
    base_in = os.path.basename(norm_in)
    for src_id, meta in VIDEO_CATALOG.items():
        if os.path.normpath(meta["video_path"]).lower() == norm_in or os.path.basename(meta["video_path"]).lower() == base_in:
            return resolve_video_source(src_id)
    return None
