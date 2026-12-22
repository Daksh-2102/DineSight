"""
DineSight AI - Module 3: Intelligent Natural-Language Video Search
=================================================================
Deterministic natural-language query parser + metadata filter + SQLite FTS5 BM25
caption ranker over real stored footage events (FR-30 to FR-38).
"""

from datetime import datetime
import json
import re
from typing import Any, Dict, List, Optional
from sqlalchemy import text
from sqlalchemy.orm import Session

from backend.app.db.models import TemporalEventRecord, VideoSegmentRecord


CATEGORY_SYNONYMS: Dict[str, str] = {
    "argument": "UNUSUAL_INTERACTION",
    "fight": "UNUSUAL_INTERACTION",
    "altercation": "UNUSUAL_INTERACTION",
    "disturbance": "UNUSUAL_INTERACTION",
    "unusual": "UNUSUAL_INTERACTION",
    "waiter": "STAFF_APPROACHED_TABLE",
    "staff": "STAFF_APPROACHED_TABLE",
    "approach": "STAFF_APPROACHED_TABLE",
    "visited": "STAFF_APPROACHED_TABLE",
    "visit": "STAFF_APPROACHED_TABLE",
    "service": "SERVICE_DELIVERY_ACTIVITY",
    "delivery": "SERVICE_DELIVERY_ACTIVITY",
    "food": "SERVICE_DELIVERY_ACTIVITY",
    "seated": "CUSTOMER_SEATED",
    "sat": "CUSTOMER_SEATED",
    "occupied": "CUSTOMER_SEATED",
    "left": "CUSTOMER_LEFT",
    "departed": "CUSTOMER_LEFT",
    "vacated": "CUSTOMER_LEFT",
    "entered": "CUSTOMER_ENTERED",
    "entrance": "CUSTOMER_ENTERED",
    "arrival": "CUSTOMER_ENTERED",
    "waiting": "CUSTOMER_WAITING_ASSISTANCE",
    "unattended": "CUSTOMER_WAITING_ASSISTANCE",
    "delayed": "CUSTOMER_WAITING_ASSISTANCE",
    "delay": "CUSTOMER_WAITING_ASSISTANCE",
}

UNSUPPORTED_TERMS = {"smiling", "angry", "emotion", "face", "identity", "sad", "mood"}

STOPWORDS = {
    "show", "me", "find", "when", "where", "the", "a", "an", "at", "near", "by",
    "in", "on", "to", "for", "with", "all", "events", "clips", "footage", "video",
    "any", "was", "were", "did", "customer", "customers", "people", "table",
}


def parse_nl_query(query_text: str) -> Dict[str, Any]:
    """
    Convert a free-text query into structured filters + residual keywords (FR-31).
    Explicitly flags unsupported emotional/biometric concepts so caller can inform user.
    """
    q = (query_text or "").strip()
    lowered = q.lower()
    if not lowered:
        return {"interpretable": False, "reason": "Empty search query.", "filters": {}, "residual_terms": []}

    # Detect out-of-scope emotional/biometric requests (Section 2.2 / FR-31)
    words = re.findall(r"[a-z0-9_]+", lowered)
    unsupported = [w for w in words if w in UNSUPPORTED_TERMS]

    tables = re.findall(r"\b(?:table[\s_-]*)?(t\d+)\b", lowered)
    if not tables:
        num_tbl = re.findall(r"\btable\s+(\d+)\b", lowered)
        tables = [f"T{n}" for n in num_tbl]
    table_filter = tables[0].upper() if tables else None

    cameras = re.findall(r"\b(cam_[a-z0-9_]+)\b", lowered)
    camera_filter = cameras[0] if cameras else None

    severities = [s.capitalize() for s in ("critical", "high", "medium", "low", "informational") if re.search(rf"\b{s}\b", lowered)]
    severity_filter = severities[0] if severities else None

    time_bucket = None
    for bucket in ("morning", "afternoon", "evening", "night"):
        if re.search(rf"\b{bucket}\b", lowered):
            time_bucket = bucket
            break

    categories = []
    for w in words:
        if w in CATEGORY_SYNONYMS:
            mapped = CATEGORY_SYNONYMS[w]
            if mapped not in categories:
                categories.append(mapped)

    dur_match = re.search(r"(?:over|above|more than|>=?)\s*(\d+)\s*(?:s|sec|seconds|m|min)", lowered)
    min_duration = float(dur_match.group(1)) if dur_match else None
    if min_duration and dur_match and ("m" in dur_match.group(0) and "sec" not in dur_match.group(0)):
        min_duration *= 60.0

    residual = [
        w for w in words
        if w not in STOPWORDS
        and w not in CATEGORY_SYNONYMS
        and w not in UNSUPPORTED_TERMS
        and (not table_filter or w != table_filter.lower())
        and w not in ("morning", "afternoon", "evening", "night", "critical", "high", "medium", "low", "informational")
    ]

    interpretable = bool(table_filter or camera_filter or categories or severity_filter or time_bucket or min_duration or residual)
    return {
        "interpretable": interpretable,
        "unsupported_concepts": unsupported,
        "reason": (
            f"Unsupported non-observable concept(s): {', '.join(unsupported)}"
            if unsupported and not interpretable
            else (None if interpretable else "Query could not be mapped to observable filters or keywords.")
        ),
        "filters": {
            "table_id": table_filter,
            "camera_id": camera_filter,
            "categories": categories,
            "severity": severity_filter,
            "time_bucket": time_bucket,
            "min_duration_sec": min_duration,
        },
        "residual_terms": residual,
    }


def _time_bucket_matches(dt: Optional[datetime], bucket: Optional[str]) -> bool:
    if not bucket or dt is None:
        return True
    hr = dt.hour
    if bucket == "morning":
        return 5 <= hr < 12
    if bucket == "afternoon":
        return 12 <= hr < 17
    if bucket == "evening":
        return 17 <= hr < 22
    if bucket == "night":
        return hr >= 22 or hr < 5
    return True


def search_indexed_events(
    db: Session,
    query_text: str = "",
    permitted_cameras: Optional[List[str]] = None,
    camera_filter: Optional[str] = None,
    category_filter: Optional[str] = None,
    severity_filter: Optional[str] = None,
    date_from: Optional[datetime] = None,
    date_to: Optional[datetime] = None,
    limit: int = 20,
    min_relevance: float = 0.15,
) -> Dict[str, Any]:
    """
    Search stored TemporalEventRecords using structured metadata filters + SQLite FTS5 BM25
    ranking, enforcing camera permissions and neighbouring-clip lookup (FR-30 to FR-38).
    """
    # Empty permitted list => Administrator / zero footage access
    if permitted_cameras is not None and len(permitted_cameras) == 0:
        return {
            "status": "forbidden",
            "message": "No camera permissions assigned for video search.",
            "interpreted_query": {},
            "results": [],
        }

    parsed = parse_nl_query(query_text) if query_text.strip() else {
        "interpretable": True,
        "unsupported_concepts": [],
        "reason": None,
        "filters": {},
        "residual_terms": [],
    }
    if query_text.strip() and not parsed["interpretable"]:
        return {
            "status": "uninterpretable",
            "message": parsed["reason"] or "Query could not be interpreted.",
            "interpreted_query": parsed,
            "results": [],
        }

    qf = parsed.get("filters", {})
    eff_camera = camera_filter or qf.get("camera_id")
    eff_table = qf.get("table_id")
    eff_cats = [category_filter] if category_filter else (qf.get("categories") or [])
    eff_sev = severity_filter or qf.get("severity")
    eff_bucket = qf.get("time_bucket")
    eff_min_dur = qf.get("min_duration_sec")

    # 1. Structured metadata filtering (FR-32)
    q = db.query(TemporalEventRecord)
    if permitted_cameras is not None:
        q = q.filter(TemporalEventRecord.camera_id.in_(permitted_cameras))
    if eff_camera:
        q = q.filter(TemporalEventRecord.camera_id == eff_camera)
    if eff_table:
        q = q.filter((TemporalEventRecord.table_id == eff_table) | (TemporalEventRecord.zone_label == eff_table))
    if eff_cats:
        q = q.filter(TemporalEventRecord.event_type.in_(eff_cats))
    if eff_sev:
        q = q.filter(TemporalEventRecord.severity == eff_sev)
    if date_from:
        q = q.filter(TemporalEventRecord.start_ts >= date_from)
    if date_to:
        q = q.filter(TemporalEventRecord.start_ts <= date_to)
    if eff_min_dur is not None:
        q = q.filter(TemporalEventRecord.duration_sec >= eff_min_dur)

    candidates = q.order_by(TemporalEventRecord.start_ts.desc()).limit(250).all()
    if eff_bucket:
        candidates = [c for c in candidates if _time_bucket_matches(c.start_ts, eff_bucket)]

    # 2. FTS5 BM25 lexical scoring when terms exist
    search_tokens = parsed.get("residual_terms", []) or re.findall(r"[a-z0-9_]+", (query_text or "").lower())
    search_tokens = [t for t in search_tokens if t not in STOPWORDS][:8]
    bm25_scores: Dict[str, float] = {}
    if search_tokens:
        fts_expr = " OR ".join(search_tokens)
        try:
            rows = db.execute(
                text(
                    "SELECT event_id, bm25(event_fts) AS rank_score "
                    "FROM event_fts WHERE event_fts MATCH :expr LIMIT 150"
                ),
                {"expr": fts_expr},
            ).fetchall()
            for r in rows:
                # SQLite bm25() returns negative values where more negative = stronger match
                raw_bm25 = abs(float(r[1]))
                bm25_scores[r[0]] = min(1.0, 0.35 + (raw_bm25 / (raw_bm25 + 1.5)) * 0.65)
        except Exception:
            pass

    # Preload referenced clips so checksum & path exist
    clip_ids = [c.clip_id for c in candidates if c.clip_id]
    clip_map: Dict[str, VideoSegmentRecord] = {}
    if clip_ids:
        segs = db.query(VideoSegmentRecord).filter(VideoSegmentRecord.clip_id.in_(clip_ids)).all()
        clip_map = {s.clip_id: s for s in segs if not s.is_purged}

    scored_results: List[Dict[str, Any]] = []
    for c in candidates:
        meta_match_pts = 0.0
        basis: List[str] = []
        if eff_table and (c.table_id == eff_table or c.zone_label == eff_table):
            meta_match_pts += 0.35
            basis.append(f"table={eff_table}")
        if eff_cats and c.event_type in eff_cats:
            meta_match_pts += 0.35
            basis.append(f"category={c.event_type}")
        if eff_camera and c.camera_id == eff_camera:
            meta_match_pts += 0.2
            basis.append(f"camera={eff_camera}")
        if eff_bucket:
            meta_match_pts += 0.15
            basis.append(f"time={eff_bucket}")
        if not query_text.strip():
            meta_match_pts = max(meta_match_pts, 0.75)
            basis.append("browse_filter")

        lex_score = bm25_scores.get(c.event_id, 0.0)
        if lex_score > 0:
            basis.append("fts5_bm25_caption")
        elif search_tokens:
            cap_low = f"{c.system_caption or ''} {c.vlm_description or ''}".lower()
            hits = sum(1 for tok in search_tokens if tok in cap_low)
            if hits > 0:
                lex_score = min(0.75, 0.25 + 0.15 * hits)
                basis.append("caption_keyword")

        relevance = round(min(1.0, (0.6 * min(1.0, meta_match_pts)) + (0.4 * lex_score) if basis else lex_score), 3)
        if query_text.strip() and relevance < min_relevance:
            continue

        clip_seg = clip_map.get(c.clip_id) if c.clip_id else None
        vlm_contrib = bool(c.vlm_description and any(tok in c.vlm_description.lower() for tok in search_tokens))

        scored_results.append({
            "event_id": c.event_id,
            "event_type": c.event_type,
            "camera_id": c.camera_id,
            "session_id": c.session_id,
            "table_id": c.table_id,
            "zone_label": c.zone_label,
            "start_ts": c.start_ts.isoformat(),
            "end_ts": c.end_ts.isoformat() if c.end_ts else None,
            "duration_sec": c.duration_sec,
            "severity": c.severity,
            "method": c.method,
            "confidence": c.confidence,
            "system_caption": c.system_caption,
            "vlm_description": c.vlm_description,
            "model_generated": vlm_contrib,
            "relevance_score": relevance,
            "basis_of_match": basis,
            "clip_id": clip_seg.clip_id if clip_seg else None,
            "clip_checksum": clip_seg.sha256_checksum if clip_seg else None,
        })

    scored_results.sort(key=lambda r: (r["relevance_score"], r["start_ts"]), reverse=True)
    top_results = scored_results[:limit]

    # Link neighbouring events on same camera for clip navigation (FR-36)
    for item in top_results:
        item_ts = datetime.fromisoformat(item["start_ts"])
        prev_ev = (
            db.query(TemporalEventRecord)
            .filter(
                TemporalEventRecord.camera_id == item["camera_id"],
                TemporalEventRecord.start_ts < item_ts,
            )
            .order_by(TemporalEventRecord.start_ts.desc())
            .first()
        )
        next_ev = (
            db.query(TemporalEventRecord)
            .filter(
                TemporalEventRecord.camera_id == item["camera_id"],
                TemporalEventRecord.start_ts > item_ts,
            )
            .order_by(TemporalEventRecord.start_ts.asc())
            .first()
        )
        item["prev_event_id"] = prev_ev.event_id if prev_ev else None
        item["next_event_id"] = next_ev.event_id if next_ev else None

    if not top_results:
        return {
            "status": "no_matches",
            "message": "no matching events",
            "interpreted_query": parsed,
            "results": [],
        }

    return {
        "status": "ok",
        "message": f"Found {len(top_results)} matching event(s).",
        "interpreted_query": parsed,
        "results": top_results,
    }
