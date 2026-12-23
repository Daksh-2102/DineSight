"""
DineSight AI - Module 2: WSQI & RSQI Service Quality Index Engine
==================================================================
Exact implementation of SRS Appendix B (B.1 WSQI, B.2 RSQI, B.3 Validation):
- Computes normalized sub-indicators (S1..S4, R1..R6) from observed events only
- Separates observed behaviour from inferred indices
- Applies minimum weight-share & N_min renormalization guards
- Computes 95% bootstrap confidence intervals over seatings
- Supports ±20% weight sensitivity perturbation analysis (AC-07)
"""

import math
import random
from typing import Any, Dict, List, Optional, Tuple


NON_JUDGEMENT_NOTICE = (
    "Experimental indicator summary: reflects only camera-observable indicators "
    "under the configured rules and weights. Kitchen delays, table complexity, and off-camera "
    "context are not captured. Not a judgement of employee competence."
)


def _promptness_g(t_sec: float, t_good: float, t_poor: float) -> float:
    if t_poor <= t_good:
        return 1.0 if t_sec <= t_good else 0.0
    if t_sec <= t_good:
        return 1.0
    if t_sec >= t_poor:
        return 0.0
    return float((t_poor - t_sec) / (t_poor - t_good))


def _bootstrap_ci(
    values: List[float],
    n_resamples: int = 400,
    seed: int = 42,
) -> Optional[Tuple[float, float]]:
    if len(values) < 2:
        return None
    rng = random.Random(seed)
    n = len(values)
    means: List[float] = []
    for _ in range(n_resamples):
        sample = [values[rng.randrange(n)] for _ in range(n)]
        means.append(sum(sample) / n)
    means.sort()
    lo_idx = max(0, int(0.025 * len(means)))
    hi_idx = min(len(means) - 1, int(0.975 * len(means)))
    return (round(means[lo_idx], 2), round(means[hi_idx], 2))


def compute_wsqi_for_track(
    track_label: str,
    track_summary: Dict[str, Any],
    seating_records: List[Dict[str, Any]],
    weights: Dict[str, float],
    thresholds: Dict[str, float],
    config_version: str = "v1.0.0",
    has_section_assignment: bool = True,
    bootstrap_seed: int = 42,
) -> Dict[str, Any]:
    """Compute Appendix B.1 Waiter Service Quality Index (WSQI) for one anonymous staff track."""
    t_good = float(thresholds.get("T_good_sec", 30.0))
    t_delay = float(thresholds.get("T_delay_sec", 60.0))
    t_poor = float(thresholds.get("T_poor_sec", 180.0))
    u_max = max(1e-6, float(thresholds.get("U_max", 0.5)))
    min_weight_share = float(thresholds.get("min_weight_share", 0.6))
    n_min = int(thresholds.get("N_min_seatings", 10))
    min_cov = float(thresholds.get("min_coverage", 0.7))
    long_min = float(thresholds.get("long_seating_min_sec", 120.0))

    cov = float(track_summary.get("observation_coverage", 0.0) or 0.0)
    track_seatings = [s for s in seating_records if s.get("attributed_staff") == track_label]
    approached = [s for s in track_seatings if s.get("time_to_first_approach_sec") is not None]

    # Sub-indicator calculations
    sub_indicators: Dict[str, Dict[str, Any]] = {}

    if cov >= min_cov and len(approached) > 0:
        g_vals = [_promptness_g(float(s["time_to_first_approach_sec"]), t_good, t_poor) for s in approached]
        s1 = sum(g_vals) / len(g_vals)
        s2 = sum(1 for s in approached if float(s["time_to_first_approach_sec"]) <= t_delay) / len(approached)
        sub_indicators["S1_approach_promptness"] = {"value": round(s1, 4), "status": "available", "reason": None}
        sub_indicators["S2_on_time_rate"] = {"value": round(s2, 4), "status": "available", "reason": None}
    else:
        reason = "low observation coverage" if cov < min_cov else "too few attributed seatings"
        sub_indicators["S1_approach_promptness"] = {"value": None, "status": "unavailable", "reason": reason}
        sub_indicators["S2_on_time_rate"] = {"value": None, "status": "unavailable", "reason": reason}

    u_share = track_summary.get("unattended_share")
    if cov >= min_cov and has_section_assignment and u_share is not None:
        s3 = max(0.0, 1.0 - min(1.0, float(u_share) / u_max))
        sub_indicators["S3_attendance_continuity"] = {"value": round(s3, 4), "status": "available", "reason": None}
    else:
        reason = "low observation coverage" if cov < min_cov else "no section continuity data"
        sub_indicators["S3_attendance_continuity"] = {"value": None, "status": "unavailable", "reason": reason}

    long_seatings = [s for s in track_seatings if float(s.get("occupied_duration_sec", 0.0) or 0.0) >= long_min]
    if cov >= min_cov and len(long_seatings) > 0:
        s4 = sum(1 for s in long_seatings if s.get("revisit_within_window")) / len(long_seatings)
        sub_indicators["S4_revisit_regularity"] = {"value": round(s4, 4), "status": "available", "reason": None}
    else:
        reason = "low observation coverage" if cov < min_cov else "no long-enough seatings"
        sub_indicators["S4_revisit_regularity"] = {"value": None, "status": "unavailable", "reason": reason}

    total_w = sum(max(0.0, float(weights.get(k, 0.0))) for k in sub_indicators) or 1.0
    avail_w = sum(
        max(0.0, float(weights.get(k, 0.0)))
        for k, info in sub_indicators.items()
        if info["status"] == "available"
    )
    avail_share = avail_w / total_w

    wsqi_score: Optional[float] = None
    status = "insufficient_data"
    reason = None

    if len(track_seatings) < n_min:
        reason = f"attributed seatings ({len(track_seatings)}) < N_min ({n_min})"
    elif avail_share < min_weight_share:
        reason = f"available weight share ({avail_share:.2f}) < minimum ({min_weight_share:.2f})"
    else:
        weighted_sum = sum(
            max(0.0, float(weights.get(k, 0.0))) * float(info["value"])
            for k, info in sub_indicators.items()
            if info["status"] == "available"
        )
        wsqi_score = round(100.0 * (weighted_sum / max(1e-9, avail_w)), 2)
        status = "computed_experimental"

    # Per-seating bootstrap score distribution for sampling CI
    ci = None
    if wsqi_score is not None and len(approached) >= 2:
        seating_scores = [
            100.0 * (
                0.5 * _promptness_g(float(s["time_to_first_approach_sec"]), t_good, t_poor)
                + 0.5 * (1.0 if float(s["time_to_first_approach_sec"]) <= t_delay else 0.0)
            )
            for s in approached
        ]
        ci = _bootstrap_ci(seating_scores, seed=bootstrap_seed)

    return {
        "track_label": track_label,
        "status": status,
        "wsqi_score": wsqi_score,
        "uncertainty_interval_95": {"low": ci[0], "high": ci[1]} if ci else None,
        "insufficient_reason": reason,
        "config_version": config_version,
        "weights_used": weights,
        "available_weight_share": round(avail_share, 4),
        "attributed_seatings_count": len(track_seatings),
        "observation_coverage": round(cov, 3),
        "sub_indicators": sub_indicators,
        "context_factors": {
            "workload_seatings": len(track_seatings),
            "tables_served": track_summary.get("tables_served", []),
            "attribution_method": track_summary.get("attribution_method", "first_approach_fallback"),
        },
        "experimental": True,
        "non_judgement_notice": NON_JUDGEMENT_NOTICE,
    }


def compute_rsqi(
    waiter_report: Dict[str, Any],
    verified_incidents_count: int,
    wsqi_weights: Dict[str, float],
    rsqi_weights: Dict[str, float],
    thresholds: Dict[str, float],
    config_version: str = "v1.0.0",
    crm_avg_rating: Optional[float] = None,
    crm_rating_count: int = 0,
    crm_enabled: bool = False,
) -> Dict[str, Any]:
    """
    Compute SRS Appendix B.2 Restaurant Service Quality Index (RSQI) and per-track WSQI cards.
    Deliberately excludes mean WSQI as an input (RSQI uses restaurant-level indicators + WSQI distribution).
    """
    t_good = float(thresholds.get("T_good_sec", 30.0))
    t_delay = float(thresholds.get("T_delay_sec", 60.0))
    t_poor = float(thresholds.get("T_poor_sec", 180.0))
    u_max = max(1e-6, float(thresholds.get("U_max", 0.5)))
    i_max = max(1e-6, float(thresholds.get("I_max_per_100", 20.0)))
    cv_max = max(1e-6, float(thresholds.get("CV_max", 1.0)))
    min_weight_share = float(thresholds.get("min_weight_share", 0.6))
    n_min = int(thresholds.get("N_min_seatings", 10))
    n_min_crm = int(thresholds.get("n_min_crm", 5))

    seatings = waiter_report.get("seating_records", [])
    staff_metrics = waiter_report.get("staff_metrics", [])
    approached = [s for s in seatings if s.get("time_to_first_approach_sec") is not None]

    # Compute individual WSQI reports (shown alongside RSQI, never fed into RSQI)
    wsqi_cards = [
        compute_wsqi_for_track(
            track_label=sm["track_label"],
            track_summary=sm,
            seating_records=seatings,
            weights=wsqi_weights,
            thresholds=thresholds,
            config_version=config_version,
            bootstrap_seed=42 + idx,
        )
        for idx, sm in enumerate(staff_metrics)
    ]

    r_subs: Dict[str, Dict[str, Any]] = {}
    mean_first_sec: Optional[float] = None
    on_time_count = 0
    if approached:
        first_times = [float(s["time_to_first_approach_sec"]) for s in approached]
        mean_first_sec = round(sum(first_times) / len(first_times), 2)
        on_time_count = sum(1 for t in first_times if t <= t_delay)
        r1 = sum(_promptness_g(t, t_good, t_poor) for t in first_times) / len(first_times)
        r2 = on_time_count / len(first_times)
        r_subs["R1_approach_promptness"] = {
            "value": round(r1, 4),
            "status": "available",
            "params": {
                "approached_seatings": len(approached),
                "mean_first_approach_sec": mean_first_sec,
                "T_good_sec": t_good,
                "T_poor_sec": t_poor,
                "weight": float(rsqi_weights.get("R1_approach_promptness", 0.0)),
            },
        }
        r_subs["R2_on_time_rate"] = {
            "value": round(r2, 4),
            "status": "available",
            "params": {
                "on_time_seatings": on_time_count,
                "approached_seatings": len(approached),
                "T_delay_sec": t_delay,
                "weight": float(rsqi_weights.get("R2_on_time_rate", 0.0)),
            },
        }
    else:
        r_subs["R1_approach_promptness"] = {"value": None, "status": "unavailable", "params": {"approached_seatings": 0, "T_good_sec": t_good, "T_poor_sec": t_poor}}
        r_subs["R2_on_time_rate"] = {"value": None, "status": "unavailable", "params": {"approached_seatings": 0, "T_delay_sec": t_delay}}

    tot_occ = sum(float(s.get("occupied_duration_sec", 0.0) or 0.0) for s in seatings)
    tot_unatt = sum(float(s.get("unattended_duration_sec", 0.0) or 0.0) for s in seatings)
    u_all: Optional[float] = None
    if tot_occ > 0:
        u_all = tot_unatt / tot_occ
        r3 = max(0.0, 1.0 - min(1.0, u_all / u_max))
        r_subs["R3_attendance_continuity"] = {
            "value": round(r3, 4),
            "status": "available",
            "params": {
                "total_unattended_sec": round(tot_unatt, 2),
                "total_occupied_sec": round(tot_occ, 2),
                "unattended_ratio": round(u_all, 4),
                "U_max": u_max,
                "weight": float(rsqi_weights.get("R3_attendance_continuity", 0.0)),
            },
        }
    else:
        r_subs["R3_attendance_continuity"] = {"value": None, "status": "unavailable", "params": {"total_occupied_sec": 0, "U_max": u_max}}

    inc_per_100: Optional[float] = None
    if len(seatings) > 0:
        inc_per_100 = (float(verified_incidents_count) / len(seatings)) * 100.0
        r4 = max(0.0, 1.0 - min(1.0, inc_per_100 / i_max))
        r_subs["R4_incident_rate"] = {
            "value": round(r4, 4),
            "status": "available",
            "params": {
                "verified_incidents": verified_incidents_count,
                "total_seatings": len(seatings),
                "incidents_per_100": round(inc_per_100, 2),
                "I_max_per_100": i_max,
                "weight": float(rsqi_weights.get("R4_incident_rate", 0.0)),
            },
        }
    else:
        r_subs["R4_incident_rate"] = {"value": None, "status": "unavailable", "params": {"verified_incidents": verified_incidents_count, "total_seatings": 0, "I_max_per_100": i_max}}

    workloads = [float(sm.get("attributed_seatings_count", 0)) for sm in staff_metrics]
    mean_wl: Optional[float] = None
    std_wl: Optional[float] = None
    cv_wl: Optional[float] = None
    if len(workloads) >= 2 and (sum(workloads) / len(workloads)) > 0:
        mean_wl = sum(workloads) / len(workloads)
        std_wl = math.sqrt(sum((w - mean_wl) ** 2 for w in workloads) / len(workloads))
        cv_wl = std_wl / mean_wl
        r5 = max(0.0, 1.0 - min(1.0, cv_wl / cv_max))
        r_subs["R5_workload_balance"] = {
            "value": round(r5, 4),
            "status": "available",
            "note": "Unequal workload may reflect planned sections.",
            "params": {
                "active_staff_tracks": len(workloads),
                "tracks_with_seatings": sum(1 for x in workloads if x > 0),
                "mean_seatings_per_track": round(mean_wl, 3),
                "std_seatings": round(std_wl, 3),
                "cv": round(cv_wl, 3),
                "CV_max": cv_max,
                "weight": float(rsqi_weights.get("R5_workload_balance", 0.0)),
            },
        }
    else:
        r_subs["R5_workload_balance"] = {"value": None, "status": "unavailable", "note": "Needs >=2 active staff tracks.", "params": {"active_staff_tracks": len(workloads), "CV_max": cv_max}}

    if crm_enabled and crm_avg_rating is not None and crm_rating_count >= n_min_crm:
        r6 = max(0.0, min(1.0, (float(crm_avg_rating) - 1.0) / 4.0))
        r_subs["R6_crm_rating"] = {
            "value": round(r6, 4),
            "status": "available",
            "sample_size": crm_rating_count,
            "params": {
                "crm_avg_rating": round(float(crm_avg_rating), 2),
                "crm_rating_count": crm_rating_count,
                "n_min_crm": n_min_crm,
                "weight": float(rsqi_weights.get("R6_crm_rating", 0.0)),
            },
        }
    else:
        r_subs["R6_crm_rating"] = {
            "value": None,
            "status": "unavailable",
            "sample_size": crm_rating_count,
            "params": {
                "crm_enabled": bool(crm_enabled),
                "crm_rating_count": crm_rating_count,
                "n_min_crm": n_min_crm,
                "weight": float(rsqi_weights.get("R6_crm_rating", 0.0)),
            },
        }

    tot_w = sum(max(0.0, float(rsqi_weights.get(k, 0.0))) for k in r_subs) or 1.0
    avail_w = sum(
        max(0.0, float(rsqi_weights.get(k, 0.0)))
        for k, info in r_subs.items()
        if info["status"] == "available"
    )
    avail_share = avail_w / tot_w

    rsqi_score: Optional[float] = None
    w_sum = 0.0
    status = "insufficient_data"
    reason = None
    if len(seatings) < n_min:
        reason = f"total seatings ({len(seatings)}) < N_min ({n_min})"
    elif avail_share < min_weight_share:
        reason = f"available weight share ({avail_share:.2f}) < minimum ({min_weight_share:.2f})"
    else:
        w_sum = sum(
            max(0.0, float(rsqi_weights.get(k, 0.0))) * float(info["value"])
            for k, info in r_subs.items()
            if info["status"] == "available"
        )
        rsqi_score = round(100.0 * (w_sum / max(1e-9, avail_w)), 2)
        status = "computed_experimental"

    return {
        "status": status,
        "rsqi_score": rsqi_score,
        "insufficient_reason": reason,
        "config_version": config_version,
        "weights_used": rsqi_weights,
        "thresholds_used": thresholds,
        "available_weight_share": round(avail_share, 4),
        "calculation_details": {
            "total_weight_sum": round(tot_w, 4),
            "available_weight_sum": round(avail_w, 4),
            "weighted_score_sum": round(w_sum, 4),
            "approached_seatings": len(approached),
            "unapproached_seatings": len(seatings) - len(approached),
            "mean_first_approach_sec": mean_first_sec,
            "on_time_count": on_time_count,
            "total_occupied_sec": round(tot_occ, 2),
            "total_unattended_sec": round(tot_unatt, 2),
            "unattended_ratio": round(u_all, 4) if u_all is not None else None,
            "incidents_per_100": round(inc_per_100, 2) if inc_per_100 is not None else None,
            "workload_cv": round(cv_wl, 3) if cv_wl is not None else None,
            "n_min_seatings": n_min,
            "min_weight_share": min_weight_share,
            "t_delay_sec": t_delay,
        },
        "total_seatings": len(seatings),
        "excluded_unknown_seatings": waiter_report.get("excluded_unknown_seatings", 0),
        "verified_incidents_count": verified_incidents_count,
        "sub_indicators": r_subs,
        "wsqi_distribution": wsqi_cards,
        "experimental": True,
        "non_judgement_notice": NON_JUDGEMENT_NOTICE,
    }


def run_weight_sensitivity_check(
    waiter_report: Dict[str, Any],
    wsqi_weights: Dict[str, float],
    thresholds: Dict[str, float],
) -> Dict[str, Any]:
    """Perturb each WSQI weight by +/-20% and report score delta & ranking stability (AC-07)."""
    seatings = waiter_report.get("seating_records", [])
    staff_metrics = waiter_report.get("staff_metrics", [])
    base = [
        compute_wsqi_for_track(sm["track_label"], sm, seatings, wsqi_weights, thresholds)
        for sm in staff_metrics
    ]
    base_scores = {c["track_label"]: c["wsqi_score"] for c in base if c["wsqi_score"] is not None}
    if not base_scores:
        return {"perturbed_runs": 0, "max_score_delta": None, "ranking_changed": False}

    base_rank = sorted(base_scores.keys(), key=lambda k: base_scores[k], reverse=True)
    max_delta = 0.0
    rank_changed = False
    runs = 0
    for key in wsqi_weights:
        for factor in (0.8, 1.2):
            pert = dict(wsqi_weights)
            pert[key] = round(pert[key] * factor, 4)
            s_sum = sum(pert.values()) or 1.0
            pert = {k: round(v / s_sum, 4) for k, v in pert.items()}
            res = [
                compute_wsqi_for_track(sm["track_label"], sm, seatings, pert, thresholds)
                for sm in staff_metrics
            ]
            p_scores = {c["track_label"]: c["wsqi_score"] for c in res if c["wsqi_score"] is not None}
            for k, val in p_scores.items():
                if k in base_scores:
                    max_delta = max(max_delta, abs(val - base_scores[k]))
            if sorted(p_scores.keys(), key=lambda k: p_scores[k], reverse=True) != base_rank:
                rank_changed = True
            runs += 1

    return {
        "perturbed_runs": runs,
        "max_score_delta": round(max_delta, 2),
        "ranking_changed": rank_changed,
    }
