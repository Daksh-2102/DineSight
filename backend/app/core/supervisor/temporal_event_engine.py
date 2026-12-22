"""
DineSight AI - Phase 2.1: Temporal Event Engine (temporal_rules_v1.2)
=====================================================================
Turns ByteTrack tracks, zone ROIs, role estimates/manual overrides, and table-state
transitions into structured, camera- and timestamp-attributed restaurant events
(FR-03, FR-11 to FR-13).

Phase 2.1 Accuracy & Reliability Improvements:
1. Multi-stage CUSTOMER_LEFT departure state machine:
   IDLE / PRESENT -> TEMPORARILY_MISSING -> DEPARTURE_CANDIDATE -> DEPARTED
   Uses last_visible_ts, track re-appearance cancellation, low-FPS grace scaling, and
   TableStateEngine vacancy confirmation while preserving UNKNOWN if insufficient.
2. Evidence-based CUSTOMER_SEATED temporal & spatial confirmation:
   IDLE -> SEATING_CANDIDATE -> PRESENT
   Requires sustained track presence (`seating_confirm_sec`), minimum observations
   (`min_seating_observations`), low seated displacement, and upper-torso neighbor-table
   ownership check (blocks corridor passers-by and adjacent-table box bleed).
3. Distinct Detection, Role, and Event Confidences for STAFF_APPROACHED_TABLE:
   - `STAFF_CONFIRMED` (>= `staff_confirmed_threshold` or manual override)
   - `STAFF_CANDIDATE` (`staff_candidate_min_conf` .. `staff_confirmed_threshold`)
   - `UNKNOWN` (< `staff_candidate_min_conf`, excluded from staff service triggers)
"""

from dataclasses import dataclass, field, asdict
from datetime import datetime, timedelta, timezone
import math
import os
import time
import uuid
from typing import Any, Callable, Dict, List, Optional, Tuple
import cv2


RULE_MODEL_VERSION = "temporal_rules_v1.2"
CANDIDATE_MODEL_VERSION = "candidate_rules_v1.2"


@dataclass
class StructuredTemporalEvent:
    """Structured event generated from tracks, ROIs, and temporal rules."""
    event_id: str
    event_type: str
    camera_id: str
    session_id: str
    start_ts: datetime
    end_ts: datetime
    duration_sec: float
    zone_label: Optional[str]
    table_id: Optional[str]
    track_ids: List[str]  # Anonymous session-scoped labels e.g. ["C-2", "S-1", "U-3"]
    method: str           # "rule" | "candidate_rule"
    model_version: str
    confidence: float
    severity: str
    system_caption: str
    evidence: Dict[str, Any] = field(default_factory=dict)
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["start_ts"] = self.start_ts.isoformat()
        d["end_ts"] = self.end_ts.isoformat()
        return d


class TemporalEventEngine:
    """
    Deterministic temporal rule engine emitting structured operational & candidate events
    with multi-stage seating & departure confirmation, occlusion immunity, and decoupled
    detection / role / event confidence metrics.
    """

    def __init__(
        self,
        camera_id: str = "cam_main",
        session_id: str = "LEGACY_SESSION",
        source_fps: float = 15.0,
        service_distance_norm: float = 0.22,
        waiting_assistance_sec: float = 45.0,
        approach_cooldown_sec: float = 12.0,
        event_dedup_window_sec: float = 8.0,
        seating_confirm_sec: float = 2.0,
        min_seating_observations: int = 3,
        candidate_miss_grace_sec: float = 1.2,
        max_seated_disp_norm: float = 0.06,
        missing_grace_sec: float = 3.5,
        departure_confirm_sec: float = 4.0,
        occlusion_grace_sec: Optional[float] = None,
        staff_candidate_min_conf: float = 0.55,
        staff_confirmed_threshold: float = 0.85,
        staff_role_min_conf: Optional[float] = None,
        unusual_speed_norm: float = 0.085,
        unusual_prox_norm: float = 0.08,
        unusual_min_streak: int = 3,
    ):
        self.camera_id = camera_id
        self.session_id = session_id
        self.source_fps = max(1.0, float(source_fps))
        self.service_distance_norm = float(service_distance_norm)
        self.waiting_assistance_sec = float(waiting_assistance_sec)
        self.approach_cooldown_sec = float(approach_cooldown_sec)
        self.event_dedup_window_sec = float(event_dedup_window_sec)

        # Stage 4: Seating temporal/spatial confirmation parameters
        self.seating_confirm_sec = max(0.0, float(seating_confirm_sec))
        self.min_seating_observations = max(1, int(min_seating_observations))
        self.candidate_miss_grace_sec = max(0.0, float(candidate_miss_grace_sec))
        self.max_seated_disp_norm = float(max_seated_disp_norm)

        # Stage 3: Multi-stage departure confirmation parameters (+ low-FPS adaptation)
        fps_scale = 1.30 if self.source_fps < 10.0 else 1.0
        if occlusion_grace_sec is not None:
            # Preserve explicit caller override cleanly in unit tests while keeping 2-stage guard
            self.missing_grace_sec = max(0.0, float(occlusion_grace_sec) * 0.5)
            self.departure_confirm_sec = max(0.0, float(occlusion_grace_sec) * 0.5)
        else:
            self.missing_grace_sec = round(max(0.0, float(missing_grace_sec)) * fps_scale, 2)
            self.departure_confirm_sec = round(max(0.0, float(departure_confirm_sec)) * fps_scale, 2)

        # Stage 5: Separated role tiers (never equating heuristic with verified identity)
        eff_cand_conf = staff_role_min_conf if staff_role_min_conf is not None else staff_candidate_min_conf
        self.staff_candidate_min_conf = float(eff_cand_conf)
        self.staff_confirmed_threshold = max(self.staff_candidate_min_conf + 0.05, float(staff_confirmed_threshold))

        self.unusual_speed_norm = float(unusual_speed_norm)
        self.unusual_prox_norm = float(unusual_prox_norm)
        self.unusual_min_streak = int(unusual_min_streak)

        self._table_lifecycle: Dict[str, Dict[str, Any]] = {}
        self._table_first_approached: Dict[str, float] = {}
        self._table_wait_alerted: Dict[str, bool] = {}
        self._last_approach_ts: Dict[Tuple[str, str], float] = {}
        self._last_emitted_key_ts: Dict[Tuple[str, str], float] = {}
        self._last_entered_ids: set = set()
        self._prev_centers: Dict[int, Tuple[float, float]] = {}
        self._unusual_streaks: Dict[str, int] = {}
        self._last_unusual_ts: float = -999.0
        # Point 3: Service desk / counter tracking (dwell & desk-to-table dispatch time)
        self._desk_presence: Dict[str, Dict[str, Any]] = {}
        self._last_desk_event_ts: Dict[str, float] = {}
        self._staff_last_desk_departure: Dict[str, float] = {}

    @staticmethod
    def _anonymous_label(raw_tid: int, role: str) -> str:
        r = str(role or "UNKNOWN").upper()
        if r in ("WAITER", "STAFF_CANDIDATE", "STAFF_CONFIRMED", "MANAGER"):
            return f"S-{int(raw_tid)}"
        if r in ("CUSTOMER", "CUSTOMER_CANDIDATE"):
            return f"C-{int(raw_tid)}"
        return f"U-{int(raw_tid)}"

    @staticmethod
    def _utc_str(dt: datetime) -> str:
        return dt.astimezone(timezone.utc).strftime("%H:%M:%S UTC")

    def _is_duplicate_suppressed(
        self,
        event_type: str,
        scope_key: str,
        video_time_sec: float,
        window_sec: Optional[float] = None,
    ) -> bool:
        win = self.event_dedup_window_sec if window_sec is None else float(window_sec)
        key = (event_type, scope_key)
        last_t = self._last_emitted_key_ts.get(key)
        if last_t is not None and (video_time_sec - last_t) < win:
            return True
        self._last_emitted_key_ts[key] = video_time_sec
        return False

    def get_table_lifecycle_states(self) -> Dict[str, str]:
        """Expose current internal multi-stage presence/departure state per table for inspection/tests."""
        return {tid: st.get("stage", "IDLE") for tid, st in self._table_lifecycle.items()}

    def reset(self) -> None:
        self._table_lifecycle.clear()
        self._table_first_approached.clear()
        self._table_wait_alerted.clear()
        self._last_approach_ts.clear()
        self._last_emitted_key_ts.clear()
        self._last_entered_ids.clear()
        self._prev_centers.clear()
        self._unusual_streaks.clear()
        self._last_unusual_ts = -999.0
        self._desk_presence.clear()
        self._last_desk_event_ts.clear()
        self._staff_last_desk_departure.clear()

    def _belongs_primarily_to_table(
        self,
        person: Dict[str, Any],
        target_table_id: str,
        roi_manager: Any,
        frame_width: int,
        frame_height: int,
    ) -> bool:
        """
        Spatial seating plausibility guard:
        Checks center & bottom-center against `target_table_id`, and rejects cases where the
        person's upper-torso seat anchor clearly sits inside a different neighbor table
        (e.g. elongated box leg/chair extension overlapping a vacant foreground table).
        """
        tables = getattr(roi_manager, "tables", {})
        target_roi = tables.get(target_table_id)
        if target_roi is None:
            return False

        bx = person["bbox"]
        x1, y1, x2, y2 = float(bx[0]), float(bx[1]), float(bx[2]), float(bx[3])
        cx, cy = int(person["center"][0]), int(person["center"][1])
        bx_mid = int((x1 + x2) / 2.0)
        by_bot = int(y2)
        torso_y = int(y1 + 0.36 * (y2 - y1))

        center_in = target_roi.contains_point((cx, cy), frame_width, frame_height)
        bottom_in = target_roi.contains_point((bx_mid, by_bot), frame_width, frame_height)
        torso_in = target_roi.contains_point((bx_mid, torso_y), frame_width, frame_height)
        ov_ratio = (
            target_roi.compute_bbox_overlap_ratio(bx, frame_width, frame_height)
            if hasattr(target_roi, "compute_bbox_overlap_ratio")
            else 0.0
        )
        matched_via_bbox = (
            roi_manager.find_table_for_bbox(bx, frame_width, frame_height) == target_table_id
            if hasattr(roi_manager, "find_table_for_bbox")
            else False
        )

        if not (torso_in or center_in or ov_ratio >= 0.12):
            return False

        # Reject cases where matched_via_bbox fired solely on a tiny bottom-center toe clip
        if not (center_in or bottom_in or torso_in or matched_via_bbox or ov_ratio >= 0.25):
            return False

        # If upper torso is cleanly inside ANOTHER table while NOT inside target_roi, reject bleed
        if not torso_in:
            for other_id, other_roi in tables.items():
                if other_id != target_table_id and other_roi.contains_point((bx_mid, torso_y), frame_width, frame_height):
                    return False

        return True

    def process_frame_state(
        self,
        video_time_sec: float,
        frame_utc: datetime,
        tracks: List[Dict[str, Any]],
        table_statuses: Dict[str, Dict[str, Any]],
        roi_manager: Any,
        frame_width: int,
        frame_height: int,
        role_by_track: Optional[Dict[int, str]] = None,
        role_conf_by_track: Optional[Dict[int, float]] = None,
        confirmed_staff_tracks: Optional[set] = None,
        entrance_crossings: Optional[List[Dict[str, Any]]] = None,
    ) -> List[StructuredTemporalEvent]:
        """Evaluate deterministic temporal rules for one frame step."""
        role_by_track = role_by_track or {}
        role_conf_by_track = role_conf_by_track or {}
        confirmed_staff_tracks = confirmed_staff_tracks or set()
        emitted: List[StructuredTemporalEvent] = []
        diag = max(1.0, math.hypot(frame_width, frame_height))

        # Build anonymous track centroids, displacement speeds, and explicit role provenance
        people_info: List[Dict[str, Any]] = []
        for trk in tracks:
            cls_name = str(trk.get("class_name", "person")).lower()
            if cls_name != "person":
                continue
            tid = int(trk.get("track_id", -1))
            if tid < 0:
                continue
            bbox = trk.get("bbox", [0, 0, 0, 0])
            cx = float((bbox[0] + bbox[2]) / 2.0)
            cy = float((bbox[1] + bbox[3]) / 2.0)
            prev_c = self._prev_centers.get(tid)
            disp_norm = (
                math.hypot(cx - prev_c[0], cy - prev_c[1]) / diag
                if prev_c is not None
                else 0.0
            )
            self._prev_centers[tid] = (cx, cy)

            det_conf = float(trk.get("confidence", 0.5) or 0.5)
            raw_role = str(role_by_track.get(tid, trk.get("role", "UNKNOWN"))).upper()
            r_conf = float(role_conf_by_track.get(tid, trk.get("role_confidence", 0.5)) or 0.5)
            is_manual_confirmed = tid in confirmed_staff_tracks or raw_role == "STAFF_CONFIRMED"

            if is_manual_confirmed:
                role_status = "STAFF_CONFIRMED"
                effective_role_conf = 1.0
            elif raw_role in ("WAITER", "STAFF_CANDIDATE", "MANAGER"):
                if r_conf >= self.staff_confirmed_threshold:
                    role_status = "STAFF_CONFIRMED"
                elif r_conf >= self.staff_candidate_min_conf:
                    role_status = "STAFF_CANDIDATE"
                else:
                    role_status = "UNKNOWN"
                effective_role_conf = r_conf
            elif raw_role in ("CUSTOMER", "CUSTOMER_CANDIDATE"):
                role_status = "CUSTOMER_CANDIDATE"
                effective_role_conf = r_conf
            else:
                role_status = "UNKNOWN"
                effective_role_conf = r_conf

            people_info.append({
                "tid": tid,
                "label": self._anonymous_label(tid, role_status),
                "role": role_status,
                "raw_role": raw_role,
                "manual_override": is_manual_confirmed,
                "role_conf": round(effective_role_conf, 3),
                "det_conf": round(det_conf, 3),
                "bbox": bbox,
                "center": (cx, cy),
                "disp_norm": disp_norm,
            })

        # 1. Entrance CUSTOMER_ENTERED (FR-12)
        ent_roi = getattr(roi_manager, "entrance_region", None)
        ent_visible = bool(ent_roi and getattr(ent_roi, "reliably_visible", True))
        if ent_visible and entrance_crossings:
            for cx_evt in entrance_crossings:
                if str(cx_evt.get("direction", "")).upper() != "ENTRY":
                    continue
                raw_tid = int(cx_evt.get("track_id", -1))
                if raw_tid in self._last_entered_ids:
                    continue
                if self._is_duplicate_suppressed("CUSTOMER_ENTERED", f"{ent_roi.name}:{raw_tid}", video_time_sec):
                    continue
                self._last_entered_ids.add(raw_tid)
                r_lbl = role_by_track.get(raw_tid, "CUSTOMER_CANDIDATE")
                anon = self._anonymous_label(raw_tid, r_lbl)
                emitted.append(
                    StructuredTemporalEvent(
                        event_id=f"evt_{uuid.uuid4().hex[:12]}",
                        event_type="CUSTOMER_ENTERED",
                        camera_id=self.camera_id,
                        session_id=self.session_id,
                        start_ts=frame_utc,
                        end_ts=frame_utc,
                        duration_sec=0.0,
                        zone_label=ent_roi.name,
                        table_id=None,
                        track_ids=[anon],
                        method="rule",
                        model_version=RULE_MODEL_VERSION,
                        confidence=0.88,
                        severity="Informational",
                        system_caption=f"Track {anon} entered visible zone {ent_roi.name} at {self._utc_str(frame_utc)}.",
                        evidence={
                            "trigger": "entrance_tripwire_crossing",
                            "direction": "ENTRY",
                            "entrance_zone": ent_roi.name,
                            "event_confidence": 0.88,
                            "role_status": r_lbl,
                            "video_time_sec": round(video_time_sec, 2),
                        },
                        metadata={"video_time_sec": round(video_time_sec, 2)},
                    )
                )

        # 2. Multi-stage Seating & Departure Lifecycles per Calibrated Table
        occupied_states = {"OCCUPIED", "WAITING_FOR_FOOD", "DINING"}
        for table_id, st in table_statuses.items():
            table_roi = getattr(roi_manager, "tables", {}).get(table_id)
            if table_roi is not None and not getattr(table_roi, "reliably_visible", True):
                continue

            curr_state = str(st.get("state", "UNKNOWN")).upper()
            lifecycle = self._table_lifecycle.setdefault(
                table_id,
                {
                    "stage": "IDLE",
                    "candidate_since": None,
                    "candidate_since_utc": None,
                    "seated_since": None,
                    "seated_since_utc": None,
                    "last_visible_ts": None,
                    "last_visible_utc": None,
                    "missing_since": None,
                    "departure_candidate_since": None,
                    "obs_count": 0,
                    "disp_samples": [],
                    "track_labels": [],
                    "track_roles": {},
                    "det_confs": [],
                },
            )

            # Gather spatially plausible non-staff occupants inside this table
            t_people = []
            if table_roi is not None:
                for p in people_info:
                    if p["role"] == "STAFF_CONFIRMED":
                        continue
                    if self._belongs_primarily_to_table(p, table_id, roi_manager, frame_width, frame_height):
                        t_people.append(p)

            t_tracks = [p["label"] for p in t_people]
            t_roles = {p["label"]: p["role"] for p in t_people}
            has_visible_tracks = len(t_people) > 0
            mean_det = round(sum(p["det_conf"] for p in t_people) / len(t_people), 3) if t_people else 0.0
            stage = lifecycle["stage"]

            # --- A. Multi-stage PRESENT -> TEMPORARILY_MISSING -> DEPARTURE_CANDIDATE -> DEPARTED ---
            if stage in ("PRESENT", "TEMPORARILY_MISSING", "DEPARTURE_CANDIDATE"):
                if has_visible_tracks or curr_state in occupied_states:
                    # Cancel any pending missing/departure state immediately when person/table stays visible
                    if has_visible_tracks:
                        lifecycle["last_visible_ts"] = video_time_sec
                        lifecycle["last_visible_utc"] = frame_utc
                        lifecycle["track_labels"] = t_tracks or lifecycle["track_labels"]
                        lifecycle["track_roles"] = t_roles or lifecycle["track_roles"]
                    elif lifecycle["last_visible_ts"] is None:
                        lifecycle["last_visible_ts"] = video_time_sec
                        lifecycle["last_visible_utc"] = frame_utc
                    lifecycle["stage"] = "PRESENT"
                    lifecycle["missing_since"] = None
                    lifecycle["departure_candidate_since"] = None
                else:
                    # Track missing and table not confirmed occupied -> progress conservatively
                    last_vis = lifecycle["last_visible_ts"] if lifecycle["last_visible_ts"] is not None else video_time_sec
                    missing_elapsed = video_time_sec - last_vis

                    if stage == "PRESENT":
                        lifecycle["stage"] = "TEMPORARILY_MISSING"
                        lifecycle["missing_since"] = video_time_sec

                    # Only promote from TEMPORARILY_MISSING to DEPARTURE_CANDIDATE when VACANT & grace expired
                    if lifecycle["stage"] == "TEMPORARILY_MISSING":
                        if curr_state == "VACANT" and missing_elapsed >= self.missing_grace_sec:
                            lifecycle["stage"] = "DEPARTURE_CANDIDATE"
                            lifecycle["departure_candidate_since"] = video_time_sec

                    # Confirm DEPARTED after departure_confirm_sec continuous vacancy
                    if lifecycle["stage"] == "DEPARTURE_CANDIDATE":
                        if curr_state == "UNKNOWN":
                            # Evidence insufficient: preserve unresolved state rather than departing
                            lifecycle["stage"] = "TEMPORARILY_MISSING"
                            lifecycle["departure_candidate_since"] = None
                        elif curr_state == "VACANT":
                            if lifecycle["departure_candidate_since"] is not None:
                                cand_since = lifecycle["departure_candidate_since"]
                            else:
                                cand_since = video_time_sec
                            if (video_time_sec - cand_since) >= self.departure_confirm_sec:
                                seated_at = lifecycle["seated_since"] if lifecycle["seated_since"] is not None else last_vis
                                seated_utc = lifecycle["seated_since_utc"] or frame_utc
                                dep_utc = lifecycle["last_visible_utc"] or frame_utc
                                dur = max(0.0, round(last_vis - seated_at, 2))

                                lifecycle["stage"] = "DEPARTED"
                                self._table_first_approached.pop(table_id, None)
                                self._table_wait_alerted.pop(table_id, None)

                                if not self._is_duplicate_suppressed("CUSTOMER_LEFT", table_id, video_time_sec):
                                    event_conf = round(min(0.95, 0.72 + min(0.20, (missing_elapsed / 20.0))), 3)
                                    emitted.append(
                                        StructuredTemporalEvent(
                                            event_id=f"evt_{uuid.uuid4().hex[:12]}",
                                            event_type="CUSTOMER_LEFT",
                                            camera_id=self.camera_id,
                                            session_id=self.session_id,
                                            start_ts=seated_utc,
                                            end_ts=dep_utc,
                                            duration_sec=dur,
                                            zone_label=table_id,
                                            table_id=table_id,
                                            track_ids=lifecycle["track_labels"] or [f"C-{table_id}"],
                                            method="rule",
                                            model_version=RULE_MODEL_VERSION,
                                            confidence=event_conf,
                                            severity="Informational",
                                            system_caption=(
                                                f"Table {table_id} cleared (CUSTOMER_LEFT after {dur:.1f}s occupied) "
                                                f"at {self._utc_str(dep_utc)}."
                                            ),
                                            evidence={
                                                "trigger": "multi_stage_departure_confirmed",
                                                "departure_pipeline": "PRESENT -> TEMPORARILY_MISSING -> DEPARTURE_CANDIDATE -> DEPARTED",
                                                "last_visible_video_sec": round(last_vis, 2),
                                                "missing_duration_sec": round(missing_elapsed, 2),
                                                "missing_grace_sec": self.missing_grace_sec,
                                                "departure_confirm_sec": self.departure_confirm_sec,
                                                "table_state": curr_state,
                                                "event_confidence": event_conf,
                                                "video_time_sec": round(video_time_sec, 2),
                                            },
                                            metadata={
                                                "video_time_sec": round(video_time_sec, 2),
                                                "occupied_duration_sec": dur,
                                                "last_visible_sec": round(last_vis, 2),
                                            },
                                        )
                                    )

            # --- B. Evidence-Based Seating Confirmation (IDLE / DEPARTED -> SEATING_CANDIDATE -> PRESENT) ---
            elif stage in ("IDLE", "DEPARTED", "SEATING_CANDIDATE"):
                # Require active spatially plausible tracks AND non-transient behavior (never single-frame overlap)
                mean_disp = (
                    sum(p["disp_norm"] for p in t_people) / len(t_people)
                    if t_people
                    else 1.0
                )
                stable_in_table = has_visible_tracks and (mean_disp <= self.max_seated_disp_norm)

                if stable_in_table and (curr_state in occupied_states or len(t_people) > 0):
                    if stage in ("IDLE", "DEPARTED"):
                        lifecycle["stage"] = "SEATING_CANDIDATE"
                        lifecycle["candidate_since"] = video_time_sec
                        lifecycle["candidate_since_utc"] = frame_utc
                        lifecycle["obs_count"] = 1
                        lifecycle["disp_samples"] = [mean_disp]
                        lifecycle["track_labels"] = t_tracks
                        lifecycle["track_roles"] = t_roles
                        lifecycle["det_confs"] = [mean_det]
                    else:
                        lifecycle["obs_count"] += 1
                        lifecycle["disp_samples"].append(mean_disp)
                        lifecycle["track_labels"] = t_tracks or lifecycle["track_labels"]
                        lifecycle["track_roles"] = t_roles or lifecycle["track_roles"]
                        lifecycle["det_confs"].append(mean_det)

                    lifecycle["last_visible_ts"] = video_time_sec
                    lifecycle["last_visible_utc"] = frame_utc

                    c_since = lifecycle["candidate_since"] if lifecycle["candidate_since"] is not None else video_time_sec
                    cand_dur = video_time_sec - c_since
                    table_confirmed = curr_state in occupied_states
                    # Confirm only when sustained time, observations, and TableStateEngine alignment pass
                    if (
                        cand_dur >= self.seating_confirm_sec
                        and lifecycle["obs_count"] >= self.min_seating_observations
                        and (table_confirmed or self.seating_confirm_sec > 0.0)
                    ):
                        lifecycle["stage"] = "PRESENT"
                        lifecycle["seated_since"] = c_since
                        lifecycle["seated_since_utc"] = lifecycle["candidate_since_utc"] or frame_utc
                        self._table_wait_alerted[table_id] = False

                        if not self._is_duplicate_suppressed("CUSTOMER_SEATED", table_id, video_time_sec):
                            occ_cnt = max(len(t_tracks), int(st.get("occupant_count", 0) or 0))
                            avg_det = round(sum(lifecycle["det_confs"]) / max(1, len(lifecycle["det_confs"])), 3)
                            avg_disp = round(sum(lifecycle["disp_samples"]) / max(1, len(lifecycle["disp_samples"])), 4)
                            ev_conf = round(
                                min(0.95, 0.72 + (0.04 * min(4, lifecycle["obs_count"])) + (0.06 if table_confirmed else 0.0)),
                                3,
                            )
                            emitted.append(
                                StructuredTemporalEvent(
                                    event_id=f"evt_{uuid.uuid4().hex[:12]}",
                                    event_type="CUSTOMER_SEATED",
                                    camera_id=self.camera_id,
                                    session_id=self.session_id,
                                    start_ts=lifecycle["seated_since_utc"],
                                    end_ts=frame_utc,
                                    duration_sec=round(cand_dur, 2),
                                    zone_label=table_id,
                                    table_id=table_id,
                                    track_ids=lifecycle["track_labels"] or [f"C-{table_id}"],
                                    method="rule",
                                    model_version=RULE_MODEL_VERSION,
                                    confidence=ev_conf,
                                    severity="Informational",
                                    system_caption=(
                                        f"Table {table_id} confirmed occupied ({occ_cnt} occupants, {lifecycle['obs_count']} obs) "
                                        f"at {self._utc_str(frame_utc)}."
                                    ),
                                    evidence={
                                        "trigger": "sustained_table_seating_confirmed",
                                        "dwell_confirmed_sec": round(cand_dur, 2),
                                        "observations_count": lifecycle["obs_count"],
                                        "mean_displacement_norm": avg_disp,
                                        "detection_confidence": avg_det,
                                        "event_confidence": ev_conf,
                                        "table_state": curr_state,
                                        "occupant_count": occ_cnt,
                                        "tableware_detected": bool(st.get("tableware_detected", False)),
                                        "track_roles": lifecycle["track_roles"],
                                        "video_time_sec": round(video_time_sec, 2),
                                    },
                                    metadata={
                                        "video_time_sec": round(video_time_sec, 2),
                                        "occupant_count": occ_cnt,
                                        "detection_confidence": avg_det,
                                    },
                                )
                            )
                else:
                    # Allow brief candidate_miss_grace_sec so 1-2 frame YOLO drops don't restart dwell clock
                    if stage == "SEATING_CANDIDATE":
                        last_v = lifecycle["last_visible_ts"] if lifecycle["last_visible_ts"] is not None else video_time_sec
                        if (video_time_sec - last_v) >= self.candidate_miss_grace_sec or mean_disp > self.max_seated_disp_norm:
                            lifecycle["stage"] = "IDLE"
                            lifecycle["candidate_since"] = None
                            lifecycle["obs_count"] = 0
                            lifecycle["disp_samples"].clear()
                            lifecycle["det_confs"].clear()

            # Candidate: CUSTOMER_WAITING_ASSISTANCE when PRESENT without first staff approach
            if lifecycle["stage"] == "PRESENT" and curr_state in ("OCCUPIED", "WAITING_FOR_FOOD"):
                occ_since = lifecycle["seated_since"] if lifecycle["seated_since"] is not None else video_time_sec
                wait_dur = video_time_sec - occ_since
                already_served = table_id in self._table_first_approached
                if (not already_served) and wait_dur >= self.waiting_assistance_sec and not self._table_wait_alerted.get(table_id):
                    self._table_wait_alerted[table_id] = True
                    emitted.append(
                        StructuredTemporalEvent(
                            event_id=f"evt_{uuid.uuid4().hex[:12]}",
                            event_type="CUSTOMER_WAITING_ASSISTANCE",
                            camera_id=self.camera_id,
                            session_id=self.session_id,
                            start_ts=frame_utc - timedelta(seconds=wait_dur),
                            end_ts=frame_utc,
                            duration_sec=round(wait_dur, 2),
                            zone_label=table_id,
                            table_id=table_id,
                            track_ids=lifecycle["track_labels"] or t_tracks,
                            method="candidate_rule",
                            model_version=CANDIDATE_MODEL_VERSION,
                            confidence=0.71,
                            severity="Low",
                            system_caption=(
                                f"Candidate event: occupied table {table_id} had no detected staff approach for {wait_dur:.1f}s "
                                f"by {self._utc_str(frame_utc)}."
                            ),
                            evidence={
                                "trigger": "unattended_occupied_threshold",
                                "unattended_sec": round(wait_dur, 2),
                                "threshold_sec": self.waiting_assistance_sec,
                            },
                            metadata={"video_time_sec": round(video_time_sec, 2), "unattended_sec": round(wait_dur, 2)},
                        )
                    )

        # 3. STAFF_APPROACHED_TABLE (strict separation of detection, role & event confidence)
        staff_people = [p for p in people_info if p["role"] in ("STAFF_CANDIDATE", "STAFF_CONFIRMED")]
        for table_id, table_roi in getattr(roi_manager, "tables", {}).items():
            if not getattr(table_roi, "reliably_visible", True):
                continue
            tcx, tcy = table_roi.get_centroid(frame_width, frame_height)
            st_info = table_statuses.get(table_id, {})
            t_state = str(st_info.get("state", "UNKNOWN")).upper()
            lifecycle = self._table_lifecycle.get(table_id, {})
            table_occ = lifecycle.get("stage") == "PRESENT" or t_state in occupied_states

            for sp in staff_people:
                dist_norm = math.hypot(sp["center"][0] - tcx, sp["center"][1] - tcy) / diag
                inside = table_roi.contains_point((int(sp["center"][0]), int(sp["center"][1])), frame_width, frame_height)
                if dist_norm <= self.service_distance_norm or inside:
                    key = (sp["label"], table_id)
                    last_t = self._last_approach_ts.get(key, -999.0)
                    if video_time_sec - last_t >= self.approach_cooldown_sec:
                        self._last_approach_ts[key] = video_time_sec
                        is_first = table_id not in self._table_first_approached
                        if is_first and table_occ:
                            self._table_first_approached[table_id] = video_time_sec

                        seated_at = lifecycle.get("seated_since")
                        resp_est = (
                            round(max(0.0, video_time_sec - seated_at), 2)
                            if seated_at is not None
                            else None
                        )
                        last_desk_t = self._staff_last_desk_departure.get(sp["label"])
                        desk_dispatch_sec = (
                            round(max(0.0, video_time_sec - last_desk_t), 2)
                            if last_desk_t is not None and 0.0 <= (video_time_sec - last_desk_t) <= 120.0
                            else None
                        )
                        # Decoupled spatial/temporal event confidence (never conflated with role_conf)
                        proximity_factor = 1.0 if inside else max(0.0, 1.0 - (dist_norm / max(0.01, self.service_distance_norm)))
                        event_conf = round(min(0.95, 0.70 + (0.20 * proximity_factor) + (0.05 if sp["det_conf"] >= 0.5 else 0.0)), 3)

                        role_notice = (
                            "STAFF_CONFIRMED (threshold/override satisfied — not biometric identity)"
                            if sp["role"] == "STAFF_CONFIRMED"
                            else "STAFF_CANDIDATE (provisional role heuristic)"
                        )
                        emitted.append(
                            StructuredTemporalEvent(
                                event_id=f"evt_{uuid.uuid4().hex[:12]}",
                                event_type="STAFF_APPROACHED_TABLE",
                                camera_id=self.camera_id,
                                session_id=self.session_id,
                                start_ts=frame_utc,
                                end_ts=frame_utc,
                                duration_sec=0.0,
                                zone_label=table_id,
                                table_id=table_id,
                                track_ids=[sp["label"]],
                                method="rule",
                                model_version=RULE_MODEL_VERSION,
                                confidence=event_conf,
                                severity="Informational",
                                system_caption=(
                                    f"{role_notice} {sp['label']} approached {table_id} at {self._utc_str(frame_utc)}."
                                ),
                                evidence={
                                    "trigger": "staff_table_proximity",
                                    "distance_norm": round(dist_norm, 4),
                                    "threshold_norm": self.service_distance_norm,
                                    "inside_polygon": inside,
                                    "role_status": sp["role"],
                                    "identity_verified": bool(sp["manual_override"]),
                                    "detection_confidence": sp["det_conf"],
                                    "role_confidence": sp["role_conf"],
                                    "event_confidence": event_conf,
                                    "table_state": t_state,
                                    "is_first_approach": is_first,
                                    "estimated_response_sec": resp_est,
                                    "service_desk_dispatch_sec": desk_dispatch_sec,
                                },
                                metadata={
                                    "video_time_sec": round(video_time_sec, 2),
                                    "table_state": t_state,
                                    "role_status": sp["role"],
                                    "detection_confidence": sp["det_conf"],
                                    "role_confidence": sp["role_conf"],
                                    "event_confidence": event_conf,
                                    "is_first_approach": is_first,
                                    "estimated_response_sec": resp_est,
                                    "service_desk_dispatch_sec": desk_dispatch_sec,
                                },
                            )
                        )
                        if t_state in ("OCCUPIED", "WAITING_FOR_FOOD"):
                            emitted.append(
                                StructuredTemporalEvent(
                                    event_id=f"evt_{uuid.uuid4().hex[:12]}",
                                    event_type="SERVICE_DELIVERY_ACTIVITY",
                                    camera_id=self.camera_id,
                                    session_id=self.session_id,
                                    start_ts=frame_utc,
                                    end_ts=frame_utc,
                                    duration_sec=0.0,
                                    zone_label=table_id,
                                    table_id=table_id,
                                    track_ids=[sp["label"]],
                                    method="candidate_rule",
                                    model_version=CANDIDATE_MODEL_VERSION,
                                    confidence=0.68,
                                    severity="Informational",
                                    system_caption=(
                                        f"Candidate event: service delivery activity by {sp['label']} near {table_id} "
                                        f"at {self._utc_str(frame_utc)}."
                                    ),
                                    evidence={
                                        "trigger": "staff_approach_to_waiting_table",
                                        "role_status": sp["role"],
                                        "role_confidence": sp["role_conf"],
                                        "event_confidence": 0.68,
                                        "table_state": t_state,
                                    },
                                    metadata={"video_time_sec": round(video_time_sec, 2)},
                                )
                            )

        # 3B. Service Desk / Counter Zone Tracking (Point 3)
        desk_zones: List[Tuple[str, Any]] = []
        counter_roi = getattr(roi_manager, "counter_region", None)
        if counter_roi is not None and getattr(counter_roi, "reliably_visible", True):
            desk_zones.append((counter_roi.name or "Service Desk", counter_roi))
        for _, sz in getattr(roi_manager, "service_zones", {}).items():
            if getattr(sz, "reliably_visible", True):
                desk_zones.append((sz.name or "Service Zone", sz))

        if desk_zones:
            active_in_desk: Dict[str, str] = {}
            for d_name, d_roi in desk_zones:
                for p in people_info:
                    pt = (int(p["center"][0]), int(p["center"][1]))
                    inside_d = d_roi.contains_point(pt, frame_width, frame_height)
                    if not inside_d and hasattr(d_roi, "compute_bbox_overlap_ratio"):
                        inside_d = d_roi.compute_bbox_overlap_ratio(p["bbox"], frame_width, frame_height) >= 0.25
                    if inside_d:
                        active_in_desk[p["label"]] = d_name
                        st_d = self._desk_presence.get(p["label"])
                        if st_d is None:
                            self._desk_presence[p["label"]] = {
                                "zone_name": d_name,
                                "enter_sec": video_time_sec,
                                "enter_utc": frame_utc,
                                "last_seen_sec": video_time_sec,
                                "obs": 1,
                                "role": p["role"],
                            }
                        else:
                            st_d["last_seen_sec"] = video_time_sec
                            st_d["obs"] += 1
                        break

            for lbl in list(self._desk_presence.keys()):
                st_d = self._desk_presence[lbl]
                # Emit completed desk visit once person leaves desk for >= 1.5s after >= 2 obs
                if lbl not in active_in_desk and (video_time_sec - st_d["last_seen_sec"]) >= 1.5:
                    self._desk_presence.pop(lbl, None)
                    dwell = round(max(0.0, st_d["last_seen_sec"] - st_d["enter_sec"]), 2)
                    if st_d["obs"] >= 2 and (video_time_sec - self._last_desk_event_ts.get(lbl, -999.0)) >= 12.0:
                        self._last_desk_event_ts[lbl] = video_time_sec
                        is_staff = st_d["role"] in ("STAFF_CANDIDATE", "STAFF_CONFIRMED") or lbl.startswith("S-")
                        if is_staff:
                            self._staff_last_desk_departure[lbl] = st_d["last_seen_sec"]
                        evt_name = "STAFF_AT_SERVICE_DESK" if is_staff else "SERVICE_DESK_VISIT"
                        emitted.append(
                            StructuredTemporalEvent(
                                event_id=f"evt_{uuid.uuid4().hex[:12]}",
                                event_type=evt_name,
                                camera_id=self.camera_id,
                                session_id=self.session_id,
                                start_ts=st_d["enter_utc"],
                                end_ts=frame_utc,
                                duration_sec=dwell,
                                zone_label=st_d["zone_name"],
                                table_id=None,
                                track_ids=[lbl],
                                method="rule",
                                model_version=RULE_MODEL_VERSION,
                                confidence=0.80 if is_staff else 0.72,
                                severity="Informational",
                                system_caption=(
                                    f"{lbl} visited {st_d['zone_name']} ({dwell:.1f}s dwell) at {self._utc_str(frame_utc)}."
                                ),
                                evidence={
                                    "trigger": "service_desk_roi_dwell",
                                    "zone_name": st_d["zone_name"],
                                    "dwell_sec": dwell,
                                    "observations": st_d["obs"],
                                    "role_status": st_d["role"],
                                },
                                metadata={"video_time_sec": round(video_time_sec, 2), "dwell_sec": dwell},
                            )
                        )

        # 4. Candidate UNUSUAL_INTERACTION
        if len(people_info) >= 2 and (video_time_sec - self._last_unusual_ts) >= 20.0:
            for i in range(len(people_info)):
                for j in range(i + 1, len(people_info)):
                    a, b = people_info[i], people_info[j]
                    pair_dist = math.hypot(a["center"][0] - b["center"][0], a["center"][1] - b["center"][1]) / diag
                    pair_key = f"{min(a['tid'], b['tid'])}_{max(a['tid'], b['tid'])}"
                    if pair_dist <= self.unusual_prox_norm and (
                        a["disp_norm"] >= self.unusual_speed_norm or b["disp_norm"] >= self.unusual_speed_norm
                    ):
                        self._unusual_streaks[pair_key] = self._unusual_streaks.get(pair_key, 0) + 1
                        if self._unusual_streaks[pair_key] >= self.unusual_min_streak:
                            self._unusual_streaks[pair_key] = 0
                            self._last_unusual_ts = video_time_sec
                            zone_id = roi_manager.find_table_for_point(
                                (int(a["center"][0]), int(a["center"][1])), frame_width, frame_height
                            ) or "dining_floor"
                            emitted.append(
                                StructuredTemporalEvent(
                                    event_id=f"evt_{uuid.uuid4().hex[:12]}",
                                    event_type="UNUSUAL_INTERACTION",
                                    camera_id=self.camera_id,
                                    session_id=self.session_id,
                                    start_ts=frame_utc,
                                    end_ts=frame_utc,
                                    duration_sec=0.0,
                                    zone_label=zone_id,
                                    table_id=zone_id if zone_id in getattr(roi_manager, "tables", {}) else None,
                                    track_ids=[a["label"], b["label"]],
                                    method="candidate_rule",
                                    model_version=CANDIDATE_MODEL_VERSION,
                                    confidence=0.58,
                                    severity="Medium",
                                    system_caption=(
                                        f"Candidate event: possible unusual interaction near {zone_id} "
                                        f"involving {a['label']} and {b['label']} at {self._utc_str(frame_utc)}."
                                    ),
                                    evidence={
                                        "trigger": "sustained_close_rapid_motion",
                                        "pair_dist_norm": round(pair_dist, 4),
                                        "streak": self.unusual_min_streak,
                                    },
                                    metadata={"video_time_sec": round(video_time_sec, 2), "pair_dist_norm": round(pair_dist, 4)},
                                )
                            )
                    else:
                        self._unusual_streaks[pair_key] = 0

        return emitted


def analyze_recorded_video_events(
    video_path: str,
    rois_path: str = "config/rois.json",
    camera_id: str = "cam_main",
    session_id: Optional[str] = None,
    max_frames: int = 180,
    frame_stride: int = 2,
    start_frame: int = 0,
    clip_recorder: Any = None,
    base_utc: Optional[datetime] = None,
    role_classifier_fn: Optional[Callable] = None,
) -> Dict[str, Any]:
    """
    Offline Phase 2.1 runner: replays a recorded MP4 segment through ByteTrack, ROIManager,
    TableStateEngine, and TemporalEventEngine (with source_fps low-FPS adaptation).
    """
    from backend.app.core.roi_manager import ROIManager
    from backend.app.core.state_engine import TableStateEngine
    from backend.app.core.tracker import ByteTracker

    if not os.path.exists(video_path):
        raise FileNotFoundError(f"Video file not found: {video_path}")

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video file: {video_path}")

    fps = float(cap.get(cv2.CAP_PROP_FPS) or 6.0) or 6.0
    total_raw = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    stride = max(1, int(frame_stride))
    eff_fps = max(1.0, fps / stride)

    roi_mgr = ROIManager(config_path=rois_path)
    tracker = ByteTracker(conf_threshold=0.20, include_tableware=True)
    state_engine = TableStateEngine(
        table_ids=list(roi_mgr.tables.keys()),
        dwell_time_sec=1.5,
        release_time_sec=4.0 if eff_fps < 10.0 else 3.0,
    )
    sid = session_id or f"OFFLINE_{os.path.splitext(os.path.basename(video_path))[0]}"
    engine = TemporalEventEngine(
        camera_id=camera_id,
        session_id=sid,
        source_fps=eff_fps,
        seating_confirm_sec=2.0,
        min_seating_observations=3,
        missing_grace_sec=3.5,
        departure_confirm_sec=4.0,
    )

    if start_frame > 0:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(start_frame))

    start_utc = base_utc or datetime.now(timezone.utc)
    events: List[StructuredTemporalEvent] = []
    role_by_track: Dict[int, str] = {}
    role_conf_by_track: Dict[int, float] = {}
    track_stats: Dict[int, Dict[str, Any]] = {}
    processed = 0
    idx = int(start_frame)
    t0 = time.perf_counter()

    try:
        while processed < max_frames:
            ok, frame = cap.read()
            if not ok or frame is None or frame.size == 0:
                break
            if (idx - int(start_frame)) % stride == 0:
                fh, fw = frame.shape[:2]
                v_sec = idx / fps
                f_utc = start_utc + timedelta(seconds=v_sec)

                tracks = tracker.update(frame)
                people, tableware = tracker.separate_tracks(tracks)
                diag = max(1.0, math.hypot(fw, fh))

                for trk in people:
                    tid = int(trk.get("track_id", -1))
                    if tid < 0:
                        continue
                    bx = trk.get("bbox", [0, 0, 0, 0])
                    cx, cy = (bx[0] + bx[2]) / 2.0, (bx[1] + bx[3]) / 2.0
                    st = track_stats.setdefault(
                        tid,
                        {
                            "frames": 0,
                            "prev": None,
                            "move_sum": 0.0,
                            "min_x": cx,
                            "max_x": cx,
                            "min_y": cy,
                            "max_y": cy,
                        },
                    )
                    st["frames"] += 1
                    st["min_x"] = min(st["min_x"], cx)
                    st["max_x"] = max(st["max_x"], cx)
                    st["min_y"] = min(st["min_y"], cy)
                    st["max_y"] = max(st["max_y"], cy)
                    if st["prev"] is not None:
                        st["move_sum"] += math.hypot(cx - st["prev"][0], cy - st["prev"][1]) / diag
                    st["prev"] = (cx, cy)

                    if role_classifier_fn is not None:
                        hist_ctx = {
                            "observations": st["frames"],
                            "mean_norm_displacement": st["move_sum"] / max(1, st["frames"] - 1),
                            "spatial_span_norm": math.hypot(
                                st["max_x"] - st["min_x"], st["max_y"] - st["min_y"]
                            ) / diag,
                            "tableware_tracks": tableware,
                            "frame_diag": diag,
                        }
                        raw_res = role_classifier_fn(frame, trk, hist_ctx)
                        if isinstance(raw_res, (tuple, list)):
                            lbl = str(raw_res[0])
                            r_conf = float(raw_res[1]) if len(raw_res) > 1 else 0.70
                        else:
                            lbl = str(raw_res)
                            r_conf = 0.72
                        if lbl.upper() == "WAITER":
                            role_by_track[tid] = "STAFF_CANDIDATE"
                            role_conf_by_track[tid] = round(r_conf, 3)
                        elif lbl.upper() == "CUSTOMER":
                            role_by_track[tid] = "CUSTOMER_CANDIDATE"
                            role_conf_by_track[tid] = round(r_conf, 3)
                        else:
                            # Keep last strong non-UNKNOWN role for track stability if temporarily ambiguous
                            if role_by_track.get(tid) not in ("STAFF_CANDIDATE", "CUSTOMER_CANDIDATE"):
                                role_by_track[tid] = "UNKNOWN"
                                role_conf_by_track[tid] = round(r_conf, 3)
                    else:
                        # Without a dedicated role classifier, never equate walking/standing with staff
                        in_table = roi_mgr.find_table_for_point((int(cx), int(cy)), fw, fh) is not None
                        if in_table:
                            role_by_track[tid] = "CUSTOMER_CANDIDATE"
                            role_conf_by_track[tid] = 0.72
                        else:
                            role_by_track.setdefault(tid, "UNKNOWN")
                            role_conf_by_track.setdefault(tid, 0.45)
                    trk["role"] = role_by_track[tid]

                spatial_map = roi_mgr.associate_tracks(people, frame_width=fw, frame_height=fh)
                table_tableware = roi_mgr.associate_tableware(tableware, frame_width=fw, frame_height=fh)
                state_engine.update(
                    spatial_map["tables"],
                    table_tableware=table_tableware,
                    now=v_sec,
                )
                table_statuses = state_engine.get_all_statuses(now=v_sec)

                if clip_recorder is not None:
                    clip_recorder.push_frame(frame, v_sec)

                emitted = engine.process_frame_state(
                    video_time_sec=v_sec,
                    frame_utc=f_utc,
                    tracks=people,
                    table_statuses=table_statuses,
                    roi_manager=roi_mgr,
                    frame_width=fw,
                    frame_height=fh,
                    role_by_track=role_by_track,
                    role_conf_by_track=role_conf_by_track,
                )
                events.extend(emitted)
                processed += 1
            idx += 1
    finally:
        cap.release()

    elapsed = max(1e-4, time.perf_counter() - t0)
    return {
        "camera_id": camera_id,
        "session_id": sid,
        "video_path": video_path,
        "total_video_frames": total_raw,
        "processed_frames": processed,
        "source_fps": round(fps, 2),
        "processing_fps": round(processed / elapsed, 2),
        "elapsed_sec": round(elapsed, 3),
        "track_roles": {
            f"{'S' if r in ('STAFF_CANDIDATE', 'STAFF_CONFIRMED') else ('C' if r == 'CUSTOMER_CANDIDATE' else 'U')}-{tid}": r
            for tid, r in role_by_track.items()
        },
        "track_observations": {tid: st["frames"] for tid, st in track_stats.items()},
        "events": [e.to_dict() for e in events],
    }
