"""
DineSight AI - Phase 2.2: 17-Keypoint Pose & Body Language Behaviour Analyzer
=============================================================================
Extracts grounded body-language kinematics, customer/staff postures, attention/waiting
gestures, and physical altercation / fall / unusual-event candidates using YOLOv8n-Pose.

Strictly adheres to SRS non-inference principles:
- Reports observable posture & movement kinematics (leaning, arms raised, wrist strike
  velocity, close physical proximity, low horizontal posture), never claims facial identity
  or human emotion as fact.
"""

from collections import deque
from dataclasses import dataclass, asdict
import math
import os
import time
from typing import Any, Dict, List, Optional, Tuple
import cv2
import numpy as np

os.environ.setdefault(
    "YOLO_CONFIG_DIR",
    os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", ".ultralytics")),
)
from ultralytics import YOLO


# Standard COCO 17-keypoint skeleton pairs for clear visual overlay
POSE_SKELETON = (
    (0, 1), (0, 2), (1, 3), (2, 4),
    (5, 6), (5, 7), (7, 9), (6, 8), (8, 10),
    (5, 11), (6, 12), (11, 12),
    (11, 13), (13, 15), (12, 14), (14, 16),
)


@dataclass
class PersonBodyLanguageObservation:
    person_idx: int
    bbox: List[int]
    det_confidence: float
    posture: str              # STANDING | SEATED | BENT_OR_LOW
    torso_lean_deg: float
    body_language_cues: List[str]
    wrist_speed_norm: float
    arms_raised: bool
    forward_lean_reaching: bool
    alert_flag: Optional[str]


class PoseBehaviorAnalyzer:
    """
    Runs YOLOv8n-Pose on frames or video segments to quantify:
    - Customer body language & postures (seated relaxed, leaning forward, hand raised, crouched/low)
    - Staff service kinematics (standing upright, leaning/reaching across table)
    - Unusual / physical altercation indicators (rapid arm strike velocity + close proximity / fight candidate)
    """

    def __init__(
        self,
        pose_model_path: str = "data/models/yolov8n-pose.pt",
        conf_threshold: float = 0.25,
        imgsz: int = 640,
        device: Optional[str] = None,
    ):
        self.pose_model_path = pose_model_path
        self.conf_threshold = float(conf_threshold)
        self.imgsz = int(imgsz)
        self.device = device or "cpu"
        self._model: Optional[YOLO] = None
        # Maps 2D quantized center cell -> (cx, cy, wrists_list) from the PREVIOUS frame only
        self._prev_wrists: Dict[Tuple[int, int], Tuple[float, float, List[Tuple[float, float]]]] = {}

    def reset_temporal_state(self) -> None:
        self._prev_wrists.clear()

    def _get_model(self) -> YOLO:
        if self._model is None:
            path = self.pose_model_path if os.path.exists(self.pose_model_path) else "yolov8n-pose.pt"
            self._model = YOLO(path)
        return self._model

    @staticmethod
    def _valid_kp(kps: np.ndarray, idx: int, min_conf: float = 0.25) -> Optional[Tuple[float, float]]:
        if idx >= len(kps):
            return None
        x, y, c = float(kps[idx][0]), float(kps[idx][1]), float(kps[idx][2])
        if c < min_conf or (x == 0.0 and y == 0.0):
            return None
        return (x, y)

    def analyze_frame(
        self,
        frame: np.ndarray,
        diag: Optional[float] = None,
        annotate: bool = False,
        dt_sec: Optional[float] = None,
    ) -> Dict[str, Any]:
        """Analyze one BGR frame and extract 17-keypoint posture/gesture cues + pair interactions."""
        if frame is None or frame.size == 0:
            return {"persons": [], "interactions": [], "annotated_frame": frame}

        fh, fw = frame.shape[:2]
        frame_diag = float(diag or max(1.0, math.hypot(fw, fh)))
        model = self._get_model()

        res = model.predict(
            source=frame,
            conf=self.conf_threshold,
            imgsz=self.imgsz,
            device=self.device,
            verbose=False,
        )

        persons: List[PersonBodyLanguageObservation] = []
        raw_kps_list: List[np.ndarray] = []
        next_wrists: Dict[Tuple[int, int], Tuple[float, float, List[Tuple[float, float]]]] = {}
        valid_dt = dt_sec if (dt_sec is not None and 0.02 <= dt_sec <= 1.25) else None

        if res and len(res) > 0 and res[0].boxes is not None and res[0].keypoints is not None:
            boxes = res[0].boxes
            kps_tensor = res[0].keypoints.data.cpu().numpy()  # (N, 17, 3)

            for i, box in enumerate(boxes):
                xyxy = [int(v) for v in box.xyxy[0].cpu().numpy()]
                det_c = float(box.conf[0].cpu().numpy())
                kps = kps_tensor[i] if i < len(kps_tensor) else np.zeros((17, 3))
                raw_kps_list.append(kps)

                x1, y1, x2, y2 = xyxy
                bw = max(1.0, float(x2 - x1))
                bh = max(1.0, float(y2 - y1))

                nose = self._valid_kp(kps, 0)
                l_sh = self._valid_kp(kps, 5)
                r_sh = self._valid_kp(kps, 6)
                l_wr = self._valid_kp(kps, 9)
                r_wr = self._valid_kp(kps, 10)
                l_hp = self._valid_kp(kps, 11)
                r_hp = self._valid_kp(kps, 12)
                l_kn = self._valid_kp(kps, 13)
                r_kn = self._valid_kp(kps, 14)

                sh_pts = [p for p in (l_sh, r_sh) if p is not None]
                hp_pts = [p for p in (l_hp, r_hp) if p is not None]
                kn_pts = [p for p in (l_kn, r_kn) if p is not None]

                torso_len = bh * 0.40
                lean_deg = 0.0
                if sh_pts and hp_pts:
                    sh_mid = (sum(p[0] for p in sh_pts) / len(sh_pts), sum(p[1] for p in sh_pts) / len(sh_pts))
                    hp_mid = (sum(p[0] for p in hp_pts) / len(hp_pts), sum(p[1] for p in hp_pts) / len(hp_pts))
                    dx = sh_mid[0] - hp_mid[0]
                    dy = max(1.0, hp_mid[1] - sh_mid[1])
                    torso_len = max(12.0, math.hypot(dx, dy))
                    lean_deg = round(math.degrees(math.atan2(abs(dx), dy)), 1)

                # Posture classification: horizontal/collapsed vs seated vs standing
                if bw > bh * 1.35 or lean_deg >= 58.0:
                    posture = "BENT_OR_LOW"
                elif hp_pts and kn_pts:
                    hp_y = sum(p[1] for p in hp_pts) / len(hp_pts)
                    kn_y = sum(p[1] for p in kn_pts) / len(kn_pts)
                    posture = "SEATED" if (kn_y - hp_y) < (0.45 * torso_len) else "STANDING"
                elif bh / max(1.0, fw) < 0.34 and (bw / bh) > 0.55:
                    posture = "SEATED"
                else:
                    posture = "STANDING"

                cues: List[str] = []
                if lean_deg >= 20.0:
                    cues.append("leaning_forward_engaged")
                elif lean_deg <= 8.0:
                    cues.append("upright_posture")

                # Wrist elevation & reach kinematics
                arms_raised = False
                reaching = False
                ref_sh_y = min(p[1] for p in sh_pts) if sh_pts else (y1 + 0.25 * bh)
                ref_sh_x_l = l_sh[0] if l_sh else x1
                ref_sh_x_r = r_sh[0] if r_sh else x2

                cur_wrists: List[Tuple[float, float]] = []
                for wr in (l_wr, r_wr):
                    if wr is None:
                        continue
                    cur_wrists.append(wr)
                    if wr[1] < (ref_sh_y - 0.12 * torso_len) or (nose and wr[1] < nose[1] + 5.0):
                        arms_raised = True
                    if abs(wr[0] - ref_sh_x_l) > 0.85 * torso_len or abs(wr[0] - ref_sh_x_r) > 0.85 * torso_len:
                        reaching = True

                if arms_raised:
                    cues.append("arms_raised_gesture")
                if reaching:
                    cues.append("extended_arm_reach")
                if posture == "BENT_OR_LOW":
                    cues.append("low_or_crouched_body_axis")

                # Match nearest previous-frame person center (within 6% diag) to measure wrist velocity
                best_speed = 0.0
                cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
                cell_key = (int(cx // 40), int(cy // 40))
                if valid_dt is not None and cur_wrists and self._prev_wrists:
                    best_prev = None
                    best_center_dist = 0.06 * frame_diag
                    for pcx, pcy, p_wrists in self._prev_wrists.values():
                        cdist = math.hypot(cx - pcx, cy - pcy)
                        if cdist <= best_center_dist:
                            best_center_dist = cdist
                            best_prev = p_wrists
                    if best_prev:
                        for w_cur in cur_wrists:
                            d_min = min(math.hypot(w_cur[0] - pw[0], w_cur[1] - pw[1]) for pw in best_prev)
                            # Ignore single-frame keypoint identity flips across huge jumps (> 22% diag in one step)
                            step_norm = d_min / frame_diag
                            if step_norm <= 0.22:
                                best_speed = max(best_speed, step_norm / valid_dt)
                if cur_wrists:
                    next_wrists[cell_key] = (cx, cy, cur_wrists)

                alert_flag = None
                if best_speed >= 0.30 or (best_speed >= 0.16 and (arms_raised or reaching)):
                    cues.append("rapid_upper_limb_motion")
                    alert_flag = "RAPID_LIMB_STRIKE_CANDIDATE"
                elif arms_raised and posture == "SEATED":
                    alert_flag = "RAISED_HAND_ATTENTION_CUE"
                elif posture == "BENT_OR_LOW" and det_c >= 0.45:
                    alert_flag = "LOW_OR_COLLAPSED_POSTURE_CUE"

                if not cues:
                    cues.append("neutral_relaxed_posture")

                persons.append(
                    PersonBodyLanguageObservation(
                        person_idx=i + 1,
                        bbox=xyxy,
                        det_confidence=round(det_c, 3),
                        posture=posture,
                        torso_lean_deg=lean_deg,
                        body_language_cues=cues,
                        wrist_speed_norm=round(best_speed, 4),
                        arms_raised=arms_raised,
                        forward_lean_reaching=reaching,
                        alert_flag=alert_flag,
                    )
                )

        # Commit previous wrists AFTER the entire frame has been processed (prevents cross-person leakage)
        self._prev_wrists = next_wrists

        # Pairwise physical altercation / struggle candidate check
        interactions: List[Dict[str, Any]] = []
        for i in range(len(persons)):
            for j in range(i + 1, len(persons)):
                a, b = persons[i], persons[j]
                acx = (a.bbox[0] + a.bbox[2]) / 2.0
                acy = (a.bbox[1] + a.bbox[3]) / 2.0
                bcx = (b.bbox[0] + b.bbox[2]) / 2.0
                bcy = (b.bbox[1] + b.bbox[3]) / 2.0
                dist_norm = math.hypot(acx - bcx, acy - bcy) / frame_diag

                max_w_speed = max(a.wrist_speed_norm, b.wrist_speed_norm)
                min_w_speed = min(a.wrist_speed_norm, b.wrist_speed_norm)
                at_least_one_standing = (a.posture != "SEATED") or (b.posture != "SEATED")
                both_not_seated = (a.posture != "SEATED") and (b.posture != "SEATED")
                active_reach = a.arms_raised or b.arms_raised or a.forward_lean_reaching or b.forward_lean_reaching
                high_kinetic = (max_w_speed >= 0.33) or (both_not_seated and max_w_speed >= 0.17 and active_reach)
                both_raised_close = both_not_seated and dist_norm <= 0.11 and a.arms_raised and b.arms_raised and max_w_speed >= 0.08
                close_altercation = dist_norm <= 0.16 and (high_kinetic or both_raised_close)
                counter_gap_altercation = (
                    dist_norm <= 0.28
                    and max_w_speed >= 0.28
                    and (active_reach or min_w_speed >= 0.12)
                )
                if at_least_one_standing and (close_altercation or counter_gap_altercation):
                    conf = round(
                        min(0.94, 0.58 + (0.24 if max_w_speed >= 0.30 else (0.18 if high_kinetic else 0.10)) + (0.10 if dist_norm <= 0.14 else 0.0)),
                        3,
                    )
                    interactions.append({
                        "type": "POSSIBLE_PHYSICAL_ALTERCATION",
                        "person_indices": [a.person_idx, b.person_idx],
                        "dist_norm": round(dist_norm, 4),
                        "max_wrist_speed_norm": round(max_w_speed, 4),
                        "confidence": conf,
                        "neutral_description": (
                            f"Candidate physical altercation / intense close-range limb activity "
                            f"(dist={dist_norm:.2f}, max_wrist_speed={max_w_speed:.3f}/s)"
                        ),
                    })

        annotated = None
        if annotate:
            annotated = frame.copy()
            for idx_p, obs in enumerate(persons):
                kps = raw_kps_list[idx_p]
                x1, y1, x2, y2 = obs.bbox
                col = (0, 60, 255) if obs.alert_flag == "RAPID_LIMB_STRIKE_CANDIDATE" else (
                    (0, 190, 255) if obs.arms_raised else (40, 200, 120)
                )
                cv2.rectangle(annotated, (x1, y1), (x2, y2), col, 2)
                for p_a, p_b in POSE_SKELETON:
                    pa = self._valid_kp(kps, p_a, 0.25)
                    pb = self._valid_kp(kps, p_b, 0.25)
                    if pa and pb:
                        cv2.line(annotated, (int(pa[0]), int(pa[1])), (int(pb[0]), int(pb[1])), (255, 220, 60), 1)
                tag = f"#{obs.person_idx} {obs.posture} ({obs.torso_lean_deg:.0f}deg)"
                if obs.arms_raised:
                    tag += " ARMS_UP"
                cv2.putText(annotated, tag, (x1, max(16, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, col, 1, cv2.LINE_AA)

        return {
            "persons": [asdict(p) for p in persons],
            "interactions": interactions,
            "annotated_frame": annotated,
        }


def analyze_video_behavior(
    video_path: str,
    max_sampled_frames: int = 24,
    pose_model_path: str = "data/models/yolov8n-pose.pt",
) -> Dict[str, Any]:
    """
    Analyze body language, postures, attention signals, and unusual/altercation candidates
    across sampled frames of an entire video clip.
    """
    if not os.path.exists(video_path):
        raise FileNotFoundError(f"Video file not found: {video_path}")

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")

    analyzer = PoseBehaviorAnalyzer(pose_model_path=pose_model_path)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 15.0) or 15.0
    step = max(1, total_frames // max(1, max_sampled_frames)) if total_frames > max_sampled_frames else 1
    pair_gap = max(1, min(6, int(round(fps * 0.2))))
    pair_dt = pair_gap / fps

    posture_counts = {"STANDING": 0, "SEATED": 0, "BENT_OR_LOW": 0}
    cue_counts: Dict[str, int] = {}
    altercation_hits: List[Dict[str, Any]] = []
    altercation_timestamps = set()
    low_posture_timestamps = set()
    hand_raise_timestamps = set()
    hand_raise_candidates: List[Dict[str, Any]] = []
    attention_hits = 0
    low_posture_hits = 0
    total_person_obs = 0
    sampled = 0
    high_activity_keyframes: List[np.ndarray] = []
    fallback_keyframes: List[np.ndarray] = []
    t0 = time.perf_counter()

    try:
        for f_idx in range(0, max(1, total_frames), step):
            if sampled >= max_sampled_frames:
                break
            cap.set(cv2.CAP_PROP_POS_FRAMES, f_idx)
            ok, frame = cap.read()
            if not ok or frame is None or frame.size == 0:
                break

            analyzer.reset_temporal_state()
            out = analyzer.analyze_frame(frame, annotate=False, dt_sec=None)

            # Read a short-interval paired frame (~0.2s later) for genuine wrist velocity estimation
            frame2 = None
            if f_idx + pair_gap < total_frames:
                cap.set(cv2.CAP_PROP_POS_FRAMES, f_idx + pair_gap)
                ok2, f2 = cap.read()
                if ok2 and f2 is not None and f2.size > 0:
                    frame2 = f2
                    out = analyzer.analyze_frame(frame2, annotate=False, dt_sec=pair_dt)

            ts_sec = round(f_idx / fps, 2)
            frame_has_strike = False
            for p in out["persons"]:
                total_person_obs += 1
                posture_counts[p["posture"]] = posture_counts.get(p["posture"], 0) + 1
                for cue in p["body_language_cues"]:
                    cue_counts[cue] = cue_counts.get(cue, 0) + 1
                if p["alert_flag"] == "RAISED_HAND_ATTENTION_CUE":
                    attention_hits += 1
                    hand_raise_timestamps.add(ts_sec)
                    if len(hand_raise_candidates) < 10:
                        hand_raise_candidates.append({
                            "video_time_sec": ts_sec,
                            "type": "CUSTOMER_RAISING_HAND",
                            "person_idx": p["person_idx"],
                            "bbox": p["bbox"],
                            "neutral_description": (
                                f"Seated guest raising hand near t={ts_sec}s (possible assistance request)."
                            ),
                        })
                elif p["alert_flag"] == "LOW_OR_COLLAPSED_POSTURE_CUE":
                    low_posture_hits += 1
                    low_posture_timestamps.add(ts_sec)
                elif p["alert_flag"] == "RAPID_LIMB_STRIKE_CANDIDATE":
                    frame_has_strike = True

            for inter in out["interactions"]:
                altercation_hits.append({"video_time_sec": ts_sec, **inter})
                altercation_timestamps.add(ts_sec)

            # Prioritize peak fight / strike frames for VLM scene inspection
            if (len(out["interactions"]) > 0 or frame_has_strike) and len(high_activity_keyframes) < 4:
                high_activity_keyframes.append(cv2.resize(frame2 if frame2 is not None else frame, (448, 252)))
            elif len(fallback_keyframes) < 4 and sampled in (
                0,
                max(1, max_sampled_frames // 3),
                max(2, (2 * max_sampled_frames) // 3),
                max(3, max_sampled_frames - 2),
            ):
                fallback_keyframes.append(cv2.resize(frame, (448, 252)))

            sampled += 1
    finally:
        cap.release()

    keyframes_for_vlm = (high_activity_keyframes + fallback_keyframes)[:4]

    elapsed = round(time.perf_counter() - t0, 3)
    needs_assistance_flagged = len(hand_raise_timestamps) >= 2
    unusual_detected = (
        len(altercation_timestamps) >= 2
        or (
            len(low_posture_timestamps) >= 2
            and low_posture_hits >= 3
            and (low_posture_hits / max(1, total_person_obs)) >= 0.08
        )
    )

    top_cues = sorted(cue_counts.items(), key=lambda kv: kv[1], reverse=True)[:5]
    return {
        "video_path": video_path,
        "sampled_frames": sampled,
        "elapsed_sec": elapsed,
        "posture_distribution": posture_counts,
        "top_body_language_cues": [{"cue": k, "count": v} for k, v in top_cues],
        "attention_raised_hand_events": attention_hits,
        "hand_raise_distinct_timestamps": len(hand_raise_timestamps),
        "hand_raise_candidates": hand_raise_candidates,
        "needs_assistance_flagged": needs_assistance_flagged,
        "low_posture_anomalies": low_posture_hits,
        "altercation_candidates_count": len(altercation_hits),
        "altercation_candidates": altercation_hits[:10],
        "unusual_activity_flagged": unusual_detected,
        "operational_insight": (
            f"Candidate unusual/physical altercation activity flagged ({len(altercation_hits)} kinematic spikes, "
            f"{low_posture_hits} low/bent postures) — inspect clip immediately."
            if unusual_detected
            else (
                f"Seated guest(s) raised hand across {len(hand_raise_timestamps)} moments ({attention_hits} cues) — check table assistance."
                if needs_assistance_flagged
                else (
                    f"Normal dining & service behaviour observed (seated={posture_counts['SEATED']}, "
                    f"standing={posture_counts['STANDING']}, attention_cues={attention_hits})."
                )
            )
        ),
        "keyframes": keyframes_for_vlm,
    }
