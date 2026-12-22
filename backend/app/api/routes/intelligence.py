"""
DineSight AI - Phase 1 Restaurant Intelligence & Batch Evaluation API Routes
===========================================================================
Exposes isolated FastAPI endpoints for Step 1 Scene Classification, Step 2
Occupancy Classification, Step 3/4 Role Tracking, and single-worker sequential
batch evaluation without touching historical operational analytics.
"""

import csv
from datetime import datetime, timezone
import json
import os
import re
import threading
import time
from typing import Any, Dict, Generator, List, Optional
import cv2
from fastapi import APIRouter, Depends, HTTPException, Query, status
from fastapi.responses import FileResponse, Response, StreamingResponse
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from backend.app.api.dependencies import require_role
from backend.app.core.intelligence.occupancy_classifier import (
    OccupancyClassifier,
    OccupancyLabel,
)
from backend.app.core.intelligence.role_classifier import RoleClassifier
from backend.app.core.intelligence.scene_classifier import (
    SceneClassifier,
    SceneLabel,
)
from backend.app.core.tracker import ByteTracker
from backend.app.core.video_catalog import VIDEO_CATALOG
from backend.app.db.connection import SessionLocal, get_db
from backend.app.db.models import IntelligenceEvaluationRecord
from evaluation.batch_evaluate import (
    _hardware_summary,
    _probe_video_metadata,
    _run_tracking_and_annotate,
    run_batch_evaluation,
)
from dataset.audit_role_annotations import audit_role_crops_and_drafts
from dataset.prepare_role_crops import save_role_annotation_updates

ROLE_LABELING_CSV = "dataset/role_crops/role_labeling_sheet.csv"

router = APIRouter(prefix="/intelligence", tags=["Restaurant Intelligence"])

MANIFEST_PATH = "dataset/manifests/videos.json"
EVAL_RESULTS_DIR = "evaluation/results"

# Whitelisted extra samples outside manifest so teacher demos can test a non-restaurant MP4 too
EXTRA_SAMPLE_SOURCES: List[Dict[str, Any]] = [
    {
        "video_id": "sample_pedestrians",
        "filename": "pedestrians_surveillance.mp4",
        "file_path": "data/sample_videos/pedestrians_surveillance.mp4",
        "recommended_split": "test",
        "ground_truth": {
            "scene_category": "NON_RESTAURANT",
            "occupancy_category": "NOT_APPLICABLE",
            "labels_verified": False,
        },
        "license_source_notes": "Bundled non-restaurant outdoor pedestrian surveillance sample.",
    },
]

_INFERENCE_LOCK = threading.Lock()
_BATCH_STATE: Dict[str, Any] = {
    "status": "IDLE",  # IDLE | RUNNING | COMPLETED | FAILED
    "running": False,
    "started_at": None,
    "finished_at": None,
    "bypass_scene_gate": False,
    "error": None,
    "last_summary_path": os.path.join(EVAL_RESULTS_DIR, "batch_summary.json"),
}


class ClassifyVideoRequest(BaseModel):
    video_id: str = Field(..., min_length=1, max_length=64, description="Whitelisted manifest video_id")
    bypass_scene_gate: bool = Field(default=False, description="Run Steps 2-4 even if Step 1 predicts NON_RESTAURANT")
    max_annotated_frames: int = Field(default=60, ge=5, le=120)


class BatchStartRequest(BaseModel):
    bypass_scene_gate: bool = Field(default=False)
    max_annotated_frames: int = Field(default=60, ge=5, le=120)
    sample_interval_sec: float = Field(default=2.0, ge=0.5, le=10.0)


def _load_allowed_video_catalog() -> Dict[str, Dict[str, Any]]:
    catalog: Dict[str, Dict[str, Any]] = {}
    seen_paths = set()
    if os.path.exists(MANIFEST_PATH):
        with open(MANIFEST_PATH, "r", encoding="utf-8") as f:
            data = json.load(f)
        for item in data.get("videos", []):
            catalog[item["video_id"]] = item
            seen_paths.add(os.path.normpath(item.get("file_path", "")).lower())
    for extra in EXTRA_SAMPLE_SOURCES:
        catalog.setdefault(extra["video_id"], extra)
        seen_paths.add(os.path.normpath(extra.get("file_path", "")).lower())
    for src_id, meta in VIDEO_CATALOG.items():
        vp = meta.get("video_path", "")
        if not vp or not os.path.exists(vp):
            continue
        if os.path.normpath(vp).lower() in seen_paths:
            continue
        seen_paths.add(os.path.normpath(vp).lower())
        catalog[src_id] = {
            "video_id": src_id,
            "filename": os.path.basename(vp),
            "file_path": vp,
            "recommended_split": "unassigned",
            "ground_truth": {
                "scene_category": "NON_RESTAURANT" if "pedestrian" in src_id else "RESTAURANT",
                "occupancy_category": "NOT_APPLICABLE" if "pedestrian" in src_id else None,
                "labels_verified": False,
            },
            "license_source_notes": meta.get("description", "Registered project video."),
        }
    return catalog


def _sanitize_video_id(video_id: str) -> str:
    if not re.fullmatch(r"[A-Za-z0-9_\-]+", video_id or ""):
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Invalid video_id format.")
    return video_id


def _persist_record(db: Session, record: Dict[str, Any], run_type: str = "single") -> IntelligenceEvaluationRecord:
    sc = record.get("scene_classification", {}) or {}
    oc = record.get("occupancy_classification", {}) or {}
    tr = record.get("tracking_and_roles", {}) or {}
    model_info = {
        "scene_backbone": sc.get("backbone", "efficientnet_b0"),
        "scene_mode": sc.get("inference_mode", ""),
        "occupancy_role_mode": oc.get("role_inference_mode", ""),
        "yolo_weights": "data/models/yolov8n.pt + ByteTrack",
    }

    row = IntelligenceEvaluationRecord(
        video_id=record["video_id"],
        file_path=record.get("file_path", ""),
        split=record.get("split", "unassigned"),
        run_type=run_type,
        status=record.get("status", "COMPLETED"),
        scene_label=sc.get("label"),
        scene_confidence=float(sc.get("confidence", 0.0) or 0.0),
        scene_consistency=float(sc.get("consistency", 0.0) or 0.0),
        occupancy_label=oc.get("label"),
        occupancy_confidence=float(oc.get("confidence", 0.0) or 0.0),
        customer_count=int(tr.get("customer_count", 0) or 0),
        waiter_count=int(tr.get("waiter_count", 0) or 0),
        manager_count=int(tr.get("manager_count", 0) or 0),
        unknown_count=int(tr.get("unknown_count", 0) or 0),
        tableware_mean_count=float(tr.get("tableware_mean_count", 0.0) or 0.0),
        processing_fps=float(tr.get("processing_fps", 0.0) or 0.0),
        total_processing_time_sec=float(record.get("total_processing_time_sec", 0.0) or 0.0),
        device_name=str(record.get("hardware", "CPU")),
        model_info_json=json.dumps(model_info),
        annotated_video_path=tr.get("annotated_video_path"),
        ground_truth_scene=record.get("ground_truth_scene"),
        ground_truth_occupancy=record.get("ground_truth_occupancy"),
        labels_verified=bool(record.get("labels_verified", False)),
        error_message=record.get("error"),
        payload_json=json.dumps(record),
    )
    db.add(row)
    db.commit()
    db.refresh(row)
    return row


def _record_to_summary_dict(row: IntelligenceEvaluationRecord) -> Dict[str, Any]:
    payload = {}
    if row.payload_json:
        try:
            payload = json.loads(row.payload_json)
        except Exception:
            payload = {}
    model_info = {}
    if row.model_info_json:
        try:
            model_info = json.loads(row.model_info_json)
        except Exception:
            model_info = {}

    return {
        "id": row.id,
        "video_id": row.video_id,
        "file_path": row.file_path,
        "split": row.split,
        "run_type": row.run_type,
        "status": row.status,
        "scene_label": row.scene_label,
        "scene_confidence": row.scene_confidence,
        "scene_consistency": row.scene_consistency,
        "occupancy_label": row.occupancy_label,
        "occupancy_confidence": row.occupancy_confidence,
        "customer_count": row.customer_count,
        "waiter_count": row.waiter_count,
        "manager_count": row.manager_count,
        "unknown_count": row.unknown_count,
        "tableware_mean_count": row.tableware_mean_count,
        "processing_fps": row.processing_fps,
        "total_processing_time_sec": row.total_processing_time_sec,
        "device_name": row.device_name,
        "model_info": model_info,
        "has_annotated_video": bool(row.annotated_video_path and os.path.exists(row.annotated_video_path)),
        "annotated_video_path": row.annotated_video_path,
        "ground_truth_scene": row.ground_truth_scene,
        "ground_truth_occupancy": row.ground_truth_occupancy,
        "labels_verified": row.labels_verified,
        "error": row.error_message,
        "created_at": row.created_at.isoformat() if row.created_at else None,
        "details": payload,
    }


def _sync_disk_results_if_empty(db: Session) -> None:
    """Import real disk JSON outputs created by CLI batch_evaluate.py when missing or newer on disk."""
    per_video_dir = os.path.join(EVAL_RESULTS_DIR, "per_video")
    if not os.path.isdir(per_video_dir):
        return
    for fname in sorted(os.listdir(per_video_dir)):
        if not fname.endswith(".json"):
            continue
        fpath = os.path.join(per_video_dir, fname)
        try:
            with open(fpath, "r", encoding="utf-8") as f:
                rec = json.load(f)
            vid = rec.get("video_id")
            if not vid:
                continue
            latest = (
                db.query(IntelligenceEvaluationRecord)
                .filter(IntelligenceEvaluationRecord.video_id == vid)
                .order_by(IntelligenceEvaluationRecord.id.desc())
                .first()
            )
            file_mtime = datetime.fromtimestamp(os.path.getmtime(fpath), tz=timezone.utc)
            if latest is None:
                _persist_record(db, rec, run_type="batch")
            else:
                db_ts = latest.created_at
                if db_ts and db_ts.tzinfo is None:
                    db_ts = db_ts.replace(tzinfo=timezone.utc)
                if db_ts is None or file_mtime > db_ts:
                    _persist_record(db, rec, run_type="batch")
        except Exception:
            continue


@router.get("/videos", summary="List Whitelisted Videos for Scene Intelligence")
def list_intelligence_videos(
    current_user: dict = Depends(require_role("owner", "manager")),
):
    catalog = _load_allowed_video_catalog()
    items = []
    for vid, entry in catalog.items():
        vpath = entry.get("file_path", "")
        gt = entry.get("ground_truth", {})
        items.append({
            "video_id": vid,
            "filename": entry.get("filename", os.path.basename(vpath)),
            "file_path": vpath,
            "exists": os.path.exists(vpath),
            "split": entry.get("recommended_split", "unassigned"),
            "duration_seconds": entry.get("duration_seconds"),
            "resolution": entry.get("resolution"),
            "fps": entry.get("fps"),
            "ground_truth_scene": gt.get("scene_category"),
            "ground_truth_occupancy": gt.get("occupancy_category"),
            "labels_verified": bool(gt.get("labels_verified", False)),
            "notes": entry.get("license_source_notes", ""),
        })
    return {"videos": items, "count": len(items)}


@router.post("/classify", summary="Run Phase 1 Scene, Occupancy & Role Pipeline on a Video")
def classify_single_video(
    payload: ClassifyVideoRequest,
    db: Session = Depends(get_db),
    current_user: dict = Depends(require_role("owner", "manager")),
):
    vid = _sanitize_video_id(payload.video_id)
    catalog = _load_allowed_video_catalog()
    entry = catalog.get(vid)
    if not entry:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"Video '{vid}' is not in the manifest.")

    vpath = entry.get("file_path", "")
    if not os.path.exists(vpath):
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"Video file not found on disk: '{vpath}'.")

    if not _INFERENCE_LOCK.acquire(blocking=False):
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Another intelligence inference or batch job is currently active on the hardware.",
        )

    t0 = time.perf_counter()
    try:
        hw = _hardware_summary()
        meta = _probe_video_metadata(vpath)
        gt = entry.get("ground_truth", {})

        scene_clf = SceneClassifier()
        scene_res = scene_clf.classify_video(vpath)

        role_clf = RoleClassifier()
        occ_clf = OccupancyClassifier(role_classifier_fn=role_clf.as_occupancy_role_fn())
        if scene_res.label == SceneLabel.RESTAURANT or payload.bypass_scene_gate:
            occ_res = occ_clf.classify_video(
                vpath,
                scene_result=None if payload.bypass_scene_gate else scene_res,
            )
            occ_dict = occ_res.to_dict(include_frames=True)
            pred_occ = occ_res.label
        else:
            pred_occ = (
                OccupancyLabel.NOT_APPLICABLE
                if scene_res.label == SceneLabel.NON_RESTAURANT
                else OccupancyLabel.UNCERTAIN
            )
            occ_dict = {
                "label": pred_occ,
                "confidence": scene_res.confidence,
                "skipped_reason": f"Scene gate returned {scene_res.label} (strict hierarchy).",
            }

        tracker = ByteTracker(conf_threshold=0.20, include_tableware=True)
        run_det = (pred_occ == OccupancyLabel.NON_EMPTY) or payload.bypass_scene_gate
        annot_dir = os.path.join(EVAL_RESULTS_DIR, "annotated_videos")
        out_mp4 = os.path.join(annot_dir, f"{vid}_annotated.mp4")

        track_info = _run_tracking_and_annotate(
            video_id=vid,
            video_path=vpath,
            out_video_path=out_mp4,
            tracker=tracker,
            role_clf=role_clf,
            scene_label=scene_res.label,
            scene_conf=scene_res.confidence,
            occ_label=pred_occ,
            run_detection_roles=run_det,
            max_annotated_frames=payload.max_annotated_frames,
            sample_stride=1,
            device_label=hw["device_used"],
        )

        record = {
            "video_id": vid,
            "file_path": vpath,
            "split": entry.get("recommended_split", "unassigned"),
            "ground_truth_scene": gt.get("scene_category"),
            "ground_truth_occupancy": gt.get("occupancy_category"),
            "labels_verified": bool(gt.get("labels_verified", False)),
            "status": "COMPLETED",
            "error": None,
            "hardware": hw["device_used"],
            "bypass_scene_gate": payload.bypass_scene_gate,
            "metadata": meta,
            "scene_classification": scene_res.to_dict(include_frames=True),
            "occupancy_classification": occ_dict,
            "tracking_and_roles": track_info,
            "total_processing_time_sec": round(time.perf_counter() - t0, 3),
        }

        per_vid_dir = os.path.join(EVAL_RESULTS_DIR, "per_video")
        os.makedirs(per_vid_dir, exist_ok=True)
        with open(os.path.join(per_vid_dir, f"{vid}.json"), "w", encoding="utf-8") as f:
            json.dump(record, f, indent=2)

        saved = _persist_record(db, record, run_type="single")
        return _record_to_summary_dict(saved)
    finally:
        _INFERENCE_LOCK.release()


@router.get("/results", summary="List Stored Phase 1 Video Intelligence Results")
def list_intelligence_results(
    db: Session = Depends(get_db),
    current_user: dict = Depends(require_role("owner", "manager")),
):
    _sync_disk_results_if_empty(db)
    rows = (
        db.query(IntelligenceEvaluationRecord)
        .order_by(IntelligenceEvaluationRecord.id.desc())
        .all()
    )
    # Latest result per video_id plus complete run count
    latest_by_vid: Dict[str, Dict[str, Any]] = {}
    for row in rows:
        if row.video_id not in latest_by_vid:
            latest_by_vid[row.video_id] = _record_to_summary_dict(row)
    return {"items": list(latest_by_vid.values()), "total_records": len(rows)}


@router.get("/results/{video_id}", summary="Get Detailed Intelligence Result for One Video")
def get_intelligence_result(
    video_id: str,
    db: Session = Depends(get_db),
    current_user: dict = Depends(require_role("owner", "manager")),
):
    vid = _sanitize_video_id(video_id)
    _sync_disk_results_if_empty(db)
    row = (
        db.query(IntelligenceEvaluationRecord)
        .filter(IntelligenceEvaluationRecord.video_id == vid)
        .order_by(IntelligenceEvaluationRecord.id.desc())
        .first()
    )
    if not row:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"No evaluation result found for '{vid}'.")
    return _record_to_summary_dict(row)


def _background_batch_runner(bypass_scene_gate: bool, max_annotated_frames: int, sample_interval_sec: float):
    try:
        summary = run_batch_evaluation(
            manifest_path=MANIFEST_PATH,
            output_dir=EVAL_RESULTS_DIR,
            sample_interval_sec=sample_interval_sec,
            max_annotated_frames=max_annotated_frames,
            bypass_scene_gate=bypass_scene_gate,
        )
        db = SessionLocal()
        try:
            for item in summary.get("videos", []):
                _persist_record(db, item, run_type="batch")
        finally:
            db.close()

        _BATCH_STATE.update({
            "status": "COMPLETED",
            "running": False,
            "finished_at": datetime.now(timezone.utc).isoformat(),
            "error": None,
        })
    except Exception as exc:
        _BATCH_STATE.update({
            "status": "FAILED",
            "running": False,
            "finished_at": datetime.now(timezone.utc).isoformat(),
            "error": str(exc),
        })
    finally:
        if _INFERENCE_LOCK.locked():
            _INFERENCE_LOCK.release()


@router.post("/batch/start", summary="Start Controlled Single-Worker Multi-Video Batch Evaluation")
def start_batch_evaluation(
    payload: Optional[BatchStartRequest] = None,
    current_user: dict = Depends(require_role("owner", "manager")),
):
    if not _INFERENCE_LOCK.acquire(blocking=False):
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Batch or single-video evaluation is already running.",
        )

    bypass = bool(payload.bypass_scene_gate) if payload else False
    max_fr = int(payload.max_annotated_frames) if payload else 40
    interval = float(payload.sample_interval_sec) if payload else 2.0

    _BATCH_STATE.update({
        "status": "RUNNING",
        "running": True,
        "started_at": datetime.now(timezone.utc).isoformat(),
        "finished_at": None,
        "bypass_scene_gate": bypass,
        "error": None,
    })

    worker = threading.Thread(
        target=_background_batch_runner,
        args=(bypass, max_fr, interval),
        daemon=True,
    )
    worker.start()
    return {"message": "Batch evaluation started sequentially (single worker).", **_BATCH_STATE}


@router.get("/batch/status", summary="Get Batch Evaluation Progress & State")
def get_batch_status(
    current_user: dict = Depends(require_role("owner", "manager")),
):
    return dict(_BATCH_STATE)


@router.get("/batch/results", summary="Get Combined Batch Evaluation Results & Confusion Matrices")
def get_batch_results(
    current_user: dict = Depends(require_role("owner", "manager")),
):
    summary_path = os.path.join(EVAL_RESULTS_DIR, "batch_summary.json")
    if not os.path.exists(summary_path):
        return {
            "available": False,
            "message": "No batch_summary.json generated yet. Click 'Run Batch Evaluation' to evaluate all manifest videos.",
            "videos": [],
        }
    with open(summary_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    return {"available": True, **data}


@router.get("/batch/export", summary="Export Batch Evaluation Results as CSV or JSON")
def export_batch_results(
    format: str = Query(default="csv", pattern="^(csv|json)$"),
    current_user: dict = Depends(require_role("owner", "manager")),
):
    fname = "batch_summary.csv" if format == "csv" else "batch_summary.json"
    target = os.path.join(EVAL_RESULTS_DIR, fname)
    if not os.path.exists(target):
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"{fname} not generated yet.")
    media = "text/csv" if format == "csv" else "application/json"
    with open(target, "rb") as f:
        content = f.read()
    return Response(
        content=content,
        media_type=media,
        headers={"Content-Disposition": f'attachment; filename="dinesight_phase1_{fname}"'},
    )


def _resolve_annotated_mp4(video_id: str) -> str:
    vid = _sanitize_video_id(video_id)
    catalog = _load_allowed_video_catalog()
    if vid not in catalog:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"Unknown video_id '{vid}'.")
    mp4_path = os.path.join(EVAL_RESULTS_DIR, "annotated_videos", f"{vid}_annotated.mp4")
    if not os.path.exists(mp4_path):
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"Annotated video not yet generated for '{vid}'.")
    return mp4_path


@router.get("/annotated-video/{video_id}", summary="Download Annotated Output MP4")
def download_annotated_video(video_id: str):
    mp4_path = _resolve_annotated_mp4(video_id)
    return FileResponse(
        path=mp4_path,
        media_type="video/mp4",
        filename=f"{video_id}_annotated.mp4",
    )


def _annotated_mjpeg_generator(mp4_path: str) -> Generator[bytes, None, None]:
    boundary = b"--frame\r\nContent-Type: image/jpeg\r\n\r\n"
    delimiter = b"\r\n"
    cap = cv2.VideoCapture(mp4_path)
    if not cap.isOpened():
        return
    try:
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 12.0) or 12.0
        delay = max(0.05, min(0.14, 1.0 / fps))
        loops = 0
        while loops < 30:
            ok, frame = cap.read()
            if not ok or frame is None:
                cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                loops += 1
                continue
            enc_ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 90])
            if enc_ok:
                yield boundary + buf.tobytes() + delimiter
            time.sleep(delay)
    finally:
        cap.release()


@router.get("/annotated-stream/{video_id}", summary="Stream Annotated Clip as Browser-Native MJPEG")
def stream_annotated_video(video_id: str):
    mp4_path = _resolve_annotated_mp4(video_id)
    return StreamingResponse(
        _annotated_mjpeg_generator(mp4_path),
        media_type="multipart/x-mixed-replace; boundary=frame",
    )


class RoleCropLabelItem(BaseModel):
    crop_id: str = Field(..., min_length=1, max_length=128)
    manual_role_label: str = Field(default="")
    annotator_notes: str = Field(default="", max_length=256)
    clear: bool = Field(default=False)


class SaveRoleAnnotationsRequest(BaseModel):
    updates: List[RoleCropLabelItem] = Field(..., min_length=1, max_length=250)


def _read_crop_csv_rows(csv_path: str = ROLE_LABELING_CSV) -> List[Dict[str, str]]:
    if not os.path.exists(csv_path):
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Role labeling sheet not found at '{csv_path}'.",
        )
    with open(csv_path, "r", encoding="utf-8") as cf:
        return list(csv.DictReader(cf))


@router.get("/annotations/crops", summary="List Extracted Role Crops & Human Verification Progress")
def get_role_annotation_crops(
    video_id: Optional[str] = Query(default=None),
    split: Optional[str] = Query(default=None),
    status_filter: Optional[str] = Query(default=None, alias="status"),
    current_user: dict = Depends(require_role("owner", "manager")),
):
    progress = audit_role_crops_and_drafts(csv_path=ROLE_LABELING_CSV)
    rows = _read_crop_csv_rows(ROLE_LABELING_CSV)

    vid_f = video_id if isinstance(video_id, str) and video_id else None
    split_f = split if isinstance(split, str) and split else None
    status_f = status_filter if isinstance(status_filter, str) and status_filter else None

    filtered = []
    for row in rows:
        if vid_f and row.get("video_id") != vid_f:
            continue
        if split_f and row.get("split") != split_f:
            continue
        if status_f and row.get("label_status", "").upper() != status_f.upper():
            continue
        filtered.append({
            "crop_id": row["crop_id"],
            "video_id": row["video_id"],
            "split": row["split"],
            "frame_index": int(row["frame_index"]),
            "timestamp_sec": float(row["timestamp_sec"]),
            "track_id": int(row["track_id"]),
            "crop_width": int(row["crop_width"]),
            "crop_height": int(row["crop_height"]),
            "manual_role_label": row.get("manual_role_label", ""),
            "label_status": row.get("label_status", "UNVERIFIED"),
            "annotator_notes": row.get("annotator_notes", ""),
        })

    return {
        "progress": progress,
        "crops": filtered,
        "count": len(filtered),
    }


@router.post("/annotations/save", summary="Save Manual Role Annotations Preserving Existing Labels")
def save_role_annotations_endpoint(
    payload: SaveRoleAnnotationsRequest,
    current_user: dict = Depends(require_role("owner", "manager")),
):
    try:
        save_res = save_role_annotation_updates(
            csv_path=ROLE_LABELING_CSV,
            updates=[u.model_dump() for u in payload.updates],
        )
    except KeyError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc))
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc))
    except FileNotFoundError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc))

    progress = audit_role_crops_and_drafts(csv_path=ROLE_LABELING_CSV)
    return {
        **save_res,
        "progress": progress,
    }


@router.get("/annotations/crop-image/{crop_id}", summary="Serve Extracted Person Crop Image")
def get_role_crop_image(crop_id: str):
    cid = _sanitize_video_id(crop_id)
    rows = _read_crop_csv_rows(ROLE_LABELING_CSV)
    match = next((r for r in rows if r.get("crop_id") == cid), None)
    if not match or not os.path.exists(match.get("crop_path", "")):
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"Crop '{cid}' not found.")
    return FileResponse(path=match["crop_path"], media_type="image/jpeg")


@router.get("/annotations/context-frame/{crop_id}", summary="Serve Original Scene Frame Around Crop Timestamp")
def get_role_crop_context_frame(crop_id: str):
    cid = _sanitize_video_id(crop_id)
    rows = _read_crop_csv_rows(ROLE_LABELING_CSV)
    match = next((r for r in rows if r.get("crop_id") == cid), None)
    if not match:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"Crop '{cid}' not found.")

    catalog = _load_allowed_video_catalog()
    entry = catalog.get(match["video_id"])
    if not entry or not os.path.exists(entry.get("file_path", "")):
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Source video unavailable.")

    cap = cv2.VideoCapture(entry["file_path"])
    if not cap.isOpened():
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail="Could not open source video.")
    try:
        fidx = int(match["frame_index"])
        cap.set(cv2.CAP_PROP_POS_FRAMES, fidx)
        ok, frame = cap.read()
        if not ok or frame is None:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Could not decode context frame.")
        banner = f"{match['video_id']} | Frame {fidx} ({match['timestamp_sec']}s) | Track #{match['track_id']} | Raw Scene Context (No Heuristic Label)"
        cv2.rectangle(frame, (0, 0), (frame.shape[1], 34), (16, 20, 28), -1)
        cv2.putText(frame, banner, (10, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (235, 240, 250), 1, cv2.LINE_AA)
        enc_ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 88])
        if not enc_ok:
            raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail="JPEG encode failed.")
        return Response(content=buf.tobytes(), media_type="image/jpeg")
    finally:
        cap.release()
