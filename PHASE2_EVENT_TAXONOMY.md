# DineSight AI — Phase 2 Event Taxonomy

This document specifies the structured operational event classes and rule-based candidate labels supported by `TemporalEventEngine` (`temporal_rules_v1.1` / `candidate_rules_v1.1`).

---

## 1. Primary Deterministic Events (`method="rule"`)

| Event Type | Triggering Condition & Evidence | Required ROIs / Inputs | Role Provenance Handling | Duplicate & Occlusion Safeguards |
| :--- | :--- | :--- | :--- | :--- |
| **`CUSTOMER_ENTERED`** | Directional `ENTRY` tripwire crossing emitted by `EntranceMonitor` inside a `reliably_visible` entrance zone. Evidence records `direction`, `entrance_zone`, and `video_time_sec`. | Calibrated entrance ROI + tripwire (`reliably_visible=True`). | Track labelled `C-<id>` (`CUSTOMER_CANDIDATE` default unless marked staff). | Track-ID entry set (`_last_entered_ids`) + `event_dedup_window_sec` (`8.0s`). |
| **`CUSTOMER_SEATED`** | Table state transitions from `VACANT` / `UNKNOWN` to an occupied state (`OCCUPIED`, `WAITING_FOR_FOOD`, `DINING`) inside a `reliably_visible` table polygon. Evidence logs `previous_state`, `current_state`, `occupant_count`, `tableware_detected`, and `track_roles`. | Calibrated table ROI + `TableStateEngine` transition. | Track role recorded in `evidence.track_roles`; never asserts identity. | Preserves `_table_occupied_since` across `UNKNOWN` occlusion intervals + `event_dedup_window_sec`. |
| **`STAFF_APPROACHED_TABLE`** | Track verified as `STAFF_CONFIRMED` (manual override) or `STAFF_CANDIDATE` with `role_confidence >= staff_role_min_conf` (`0.65`) enters or approaches within `service_distance_norm` (`0.22`) of a visible table centroid. Evidence records `distance_norm`, `inside_polygon`, `role_status`, `is_first_approach`, and `estimated_response_sec`. | Calibrated table ROI + ByteTrack + Role provenance. | **Guard:** Any role prediction with confidence `< 0.65` is downgraded to `UNKNOWN` and never emits `STAFF_APPROACHED_TABLE`. | Per `(track_label, table_id)` cooldown `approach_cooldown_sec` (`12.0s`). |
| **`CUSTOMER_LEFT`** | Occupied table remains cleanly `VACANT` continuously for `>= occlusion_grace_sec` (`3.0s` live / configurable offline). Sets `start_ts` to seating start and `end_ts` to departure confirmation (`duration_sec` = occupied duration). | Calibrated table ROI + `TableStateEngine` `VACANT` confirmation. | Reuses table seating history. | Requires `UNKNOWN` skip + `occlusion_grace_sec` continuous vacancy + `event_dedup_window_sec`. |

---

## 2. Rule-Based Candidate Events (`method="candidate_rule"`)

Neutral-worded hypothesis labels emitted for operator verification (never presented as confirmed human intent):

| Candidate Type | Triggering Condition | Method & Model Version | Neutral Caption Convention |
| :--- | :--- | :--- | :--- |
| **`SERVICE_DELIVERY_ACTIVITY`** | `STAFF_CANDIDATE` / `STAFF_CONFIRMED` approaches an `OCCUPIED` or `WAITING_FOR_FOOD` table. | `candidate_rule` (`candidate_rules_v1.1`) | `"Candidate event: service delivery activity by S-<id> near <table_id>..."` |
| **`CUSTOMER_WAITING_ASSISTANCE`** | Occupied table exceeds `waiting_assistance_sec` (`45.0s`) without an observed first staff approach. | `candidate_rule` (`candidate_rules_v1.1`) | `"Candidate event: occupied table <table_id> had no detected staff approach..."` |
| **`UNUSUAL_INTERACTION`** | Two tracks maintain proximity `<= unusual_prox_norm` (`0.08`) with normalized displacement `>= 0.085` for `>= 3` consecutive checks. | `candidate_rule` (`candidate_rules_v1.1`) | `"Candidate event: possible unusual interaction near <zone>..."` |

---

## 3. Role Label Discipline (`FR-18`, SRS Section 2.2)

- **`STAFF_CONFIRMED`**: Granted **only** after explicit human operator verification (`manual_override` saved in `track_sessions` + `audit_logs`).
- **`STAFF_CANDIDATE`**: Assigned when automated posture/mobility/service heuristics exceed `staff_role_min_conf` (`0.65`). Explicitly flagged as provisional in event `evidence`.
- **`CUSTOMER_CANDIDATE`**: Assigned when stationary/seated inside a calibrated table polygon.
- **`UNKNOWN`**: Assigned whenever visual confidence or context is insufficient (`< 0.65`). Uncertain tracks never trigger staff-service events.
