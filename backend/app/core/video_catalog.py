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
    "cctv_waiter_ccvt7": {
        "source_id": "cctv_waiter_ccvt7",
        "label": "Waiter Service & Sanitization (ccvt7.mp4)",
        "video_path": "ccvt7.mp4",
        "roi_config_path": "config/rois_ccvt7.json",
        "default_session_id": "CCTV_WAITER_CCVT7",
        "description": "Resort terrace dining w/ uniformed waiter wiping T1 & seated diners at T2/T3.",
    },
    "cctv_waiter_ccvt8": {
        "source_id": "cctv_waiter_ccvt8",
        "label": "Busy Dining Floor & Waiters (ccvt8.mp4)",
        "video_path": "ccvt8.mp4",
        "roi_config_path": "config/rois_ccvt8.json",
        "default_session_id": "CCTV_WAITER_CCVT8",
        "description": "Multiple seated couples (T1-T4) and circulating uniformed waiters.",
    },
    "cctv_waiter_ccvt9": {
        "source_id": "cctv_waiter_ccvt9",
        "label": "Waiter Order-Taking Interaction (ccvt9.mp4)",
        "video_path": "ccvt9.mp4",
        "roi_config_path": "config/rois_ccvt9.json",
        "default_session_id": "CCTV_WAITER_CCVT9",
        "description": "Waiter taking order from seated booth customers at T1 with notepad.",
    },
    "cctv_fight_georgia_wing": {
        "source_id": "cctv_fight_georgia_wing",
        "label": "Incident Fight CCTV: Wing Restaurant Counter (georgia_wing_fight.mp4)",
        "video_path": "dataset/videos/incidents/georgia_wing_fight.mp4",
        "roi_config_path": "config/rois_georgia_wing.json",
        "default_session_id": "SUP_inc_georgia_wing_fight",
        "description": "1280x720 @ 29.97 FPS (27.9s). Employee-patron physical altercation across service counter + 2 seated wing tables.",
    },
    "cctv_fight_clip1": {
        "source_id": "cctv_fight_clip1",
        "label": "Incident Fight CCTV: Diner Billing Counter (cctv_fight_clip1.mp4)",
        "video_path": "dataset/videos/incidents/cctv_fight_clip1.mp4",
        "roi_config_path": "config/rois_fight_clip1.json",
        "default_session_id": "SUP_inc_cctv_fight_clip1",
        "description": "720x1280 @ 30 FPS (4.2s). Diner billing counter confrontation + 3 stainless dining tables.",
    },
    "cctv_1": {
        "source_id": "cctv_1",
        "label": "Entrance & Dining Floor CCTV 1 (cctv1.mp4)",
        "video_path": "cctv1.mp4",
        "roi_config_path": "config/rois_cctv1.json",
        "default_session_id": "SUP_cctv1",
        "description": "1280x720 @ 29.97 FPS (9m 54s). Main entrance door, host queue, 4 dining tables.",
    },
    "cctv_2": {
        "source_id": "cctv_2",
        "label": "Bistro Aisle & Bar CCTV 2 (ccvt2.mp4)",
        "video_path": "ccvt2.mp4",
        "roi_config_path": "config/rois_ccvt2.json",
        "default_session_id": "SUP_ccvt2",
        "description": "1280x720 @ 24 FPS (15s). Bistro dining booths T1-T3 + bar counter + street door.",
    },
    "cctv_3": {
        "source_id": "cctv_3",
        "label": "Empty Formal Dining Hall CCTV 3 (ccvt3.mp4)",
        "video_path": "ccvt3.mp4",
        "roi_config_path": "config/rois_ccvt3.json",
        "default_session_id": "SUP_ccvt3",
        "description": "1280x720 @ 25 FPS (10.1s). Empty 5-table baseline room.",
    },
    "cctv_4": {
        "source_id": "cctv_4",
        "label": "Empty Cafe Interior CCTV 4 (ccvt4.mp4)",
        "video_path": "ccvt4.mp4",
        "roi_config_path": "config/rois_ccvt4.json",
        "default_session_id": "SUP_ccvt4",
        "description": "596x336 @ 24 FPS (8.1s). Empty modern cafe 4 tables.",
    },
    "cctv_5": {
        "source_id": "cctv_5",
        "label": "Patio Alley Restaurant CCTV 5 (ccvt5.mp4)",
        "video_path": "ccvt5.mp4",
        "roi_config_path": "config/rois_ccvt5.json",
        "default_session_id": "SUP_ccvt5",
        "description": "898x506 @ 24 FPS (14.2s). Covered patio restaurant tables T1-T4.",
    },
    "cctv_6": {
        "source_id": "cctv_6",
        "label": "Boardwalk Diner Booths CCTV 6 (ccvt6.mp4)",
        "video_path": "ccvt6.mp4",
        "roi_config_path": "config/rois_ccvt6.json",
        "default_session_id": "SUP_ccvt6",
        "description": "960x720 @ 50 FPS (28.7s). Empty fast-casual booths T1-T5 + register counter.",
    },
    "cctv_10": {
        "source_id": "cctv_10",
        "label": "Modern Lounge Bar CCTV 10 (ccvt10.mp4)",
        "video_path": "ccvt10.mp4",
        "roi_config_path": "config/rois_ccvt10.json",
        "default_session_id": "SUP_ccvt10",
        "description": "898x506 @ 30 FPS (20s). Empty 4-table lounge & bar counter.",
    },
    "sample_campus_restaurant": {
        "source_id": "sample_campus_restaurant",
        "label": "Campus Cafeteria Hall (campus_restaurant.mp4)",
        "video_path": "data/sample_videos/campus_restaurant.mp4",
        "roi_config_path": "config/rois_campus_restaurant.json",
        "default_session_id": "SUP_campus_restaurant",
        "description": "1920x1080 @ 30 FPS (8.8s). Campus dining tables T1-T4 + cafeteria queue.",
    },
    "sample_restaurant_caravela": {
        "source_id": "sample_restaurant_caravela",
        "label": "Caravela Restaurant Sample (restaurant_caravela.webm)",
        "video_path": "data/sample_videos/restaurant_caravela.webm",
        "roi_config_path": "config/rois_incident_floor.json",
        "default_session_id": "SUP_restaurant_caravela",
        "description": "854x480 @ 50 FPS (129.3s). Sample restaurant video clip.",
    },
    "sample_restaurant_dining_hall": {
        "source_id": "sample_restaurant_dining_hall",
        "label": "Outdoor Dining Hall (restaurant_dining_hall.webm)",
        "video_path": "data/sample_videos/restaurant_dining_hall.webm",
        "roi_config_path": "config/rois_incident_floor.json",
        "default_session_id": "SUP_restaurant_dining_hall",
        "description": "1920x1080 @ 30 FPS (26.5s). Outdoor hawker dining hall view.",
    },
    "sample_restaurant_sim": {
        "source_id": "sample_restaurant_sim",
        "label": "Simulated Layout Demo (restaurant_sample.mp4)",
        "video_path": "data/sample_videos/restaurant_sample.mp4",
        "roi_config_path": "config/rois_restaurant_sample.json",
        "default_session_id": "SUP_restaurant_sample",
        "description": "1280x720 @ 30 FPS (15s). Synthetic 3-table + queue simulation.",
    },
    "sample_pedestrians": {
        "source_id": "sample_pedestrians",
        "label": "Non-Restaurant Pedestrian Control (pedestrians_surveillance.mp4)",
        "video_path": "data/sample_videos/pedestrians_surveillance.mp4",
        "roi_config_path": "config/rois_incident_floor.json",
        "default_session_id": "SUP_pedestrians_surveillance",
        "description": "768x576 @ 10 FPS (79.5s). Non-restaurant pedestrian walkway baseline.",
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


def resolve_roi_for_session(session_id: Optional[str]) -> Optional[str]:
    """Match a session_id (e.g. SUP_ccvt8, CCTV_WAITER_CCVT8, CCTV_1796713816471_LIVE) to its ROI JSON."""
    if not session_id:
        return None
    norm = str(session_id).strip()
    stripped_live = norm[:-5] if norm.endswith("_LIVE") else norm
    for _sid, meta in VIDEO_CATALOG.items():
        def_sid = meta.get("default_session_id", "")
        stem = os.path.splitext(os.path.basename(meta["video_path"]))[0]
        if norm in (def_sid, f"{def_sid}_LIVE", f"SUP_{stem}", f"SUP_inc_{stem}") or stripped_live == def_sid:
            if os.path.exists(meta["roi_config_path"]):
                return meta["roi_config_path"]
    return None
