"""Threshold calibration and consecutive-cycle alarm rules for early warning.

Note:
    Thresholds and consecutive-cycle hyperparameter ``k`` are calibrated strictly on
    TRAIN (critical quantile) and VAL (healthy false-alarm cap & missed-warning minimization)
    engines. Held-out TEST engines never influence calibration. This is a maintenance-support
    prototype on simulated data, NOT a failure-date predictor.
"""

from __future__ import annotations

from dataclasses import dataclass
import logging
from typing import Any, Iterable

import numpy as np
import pandas as pd

LOGGER = logging.getLogger("hankel_vs_lstm")


@dataclass
class CalibratedWarningConfig:
    """Calibrated thresholds and alarm consecutive count for one seed."""

    seed: int
    hi_variant: str
    critical_threshold: float
    warning_threshold: float
    consecutive_k: int
    val_engine_false_alarm_rate: float
    val_window_false_alarm_rate: float
    val_missed_warning_rate: float
    val_mean_lead_time: float
    n_train_full_engines_for_critical: int
    n_val_engines_for_fa: int


def count_max_consecutive_true(mask_1d: np.ndarray) -> int:
    """Return length of longest contiguous True run in a 1D boolean array."""
    arr = np.asarray(mask_1d, dtype=bool)
    if arr.size == 0 or not np.any(arr):
        return 0
    padded = np.concatenate(([False], arr, [False]))
    starts = np.flatnonzero(~padded[:-1] & padded[1:])
    ends = np.flatnonzero(padded[:-1] & ~padded[1:])
    return int(np.max(ends - starts))


def detect_consecutive_crossings_2d(
    hi_sequences: np.ndarray,
    threshold: float,
    consecutive_k: int,
) -> np.ndarray:
    """Return boolean alarm flags (N,) where sequence exceeds threshold for >= k consecutive steps."""
    seq = np.asarray(hi_sequences, dtype=np.float64)
    if seq.ndim != 2:
        raise ValueError(f"Expected 2D sequence (N, H), got shape {seq.shape}")
    k = int(consecutive_k)
    if k < 1:
        raise ValueError(f"consecutive_k must be >= 1, got {consecutive_k}")
    if seq.shape[0] == 0:
        return np.zeros((0,), dtype=bool)
    if seq.shape[1] < k:
        return np.zeros((seq.shape[0],), dtype=bool)

    above = (seq >= float(threshold)).astype(np.int32)
    if k == 1:
        return np.any(above > 0, axis=1)

    # Exact sliding sum over axis=1 of width k via cumulative sum
    csum = np.cumsum(above, axis=1)
    win_sums = csum[:, k - 1 :].copy()
    win_sums[:, 1:] = csum[:, k:] - csum[:, :-k]
    return np.any(win_sums >= k, axis=1)


def apply_no_forecast_alarm_rule(
    obs_smoothed_hi: np.ndarray,
    eval_end_indices: np.ndarray,
    threshold: float,
    consecutive_k: int,
) -> np.ndarray:
    """Evaluate identical consecutive-k threshold rule on current/past observed causal HI only.

    At evaluation step index ``idx``, an alarm triggers iff observed smoothed HI
    at ``idx - k + 1 .. idx`` (inclusive) is >= ``threshold`` for all k trailing cycles.
    Never looks ahead beyond ``idx``.
    """
    y = np.asarray(obs_smoothed_hi, dtype=np.float64)
    idx_arr = np.asarray(eval_end_indices, dtype=np.int64)
    k = int(consecutive_k)
    if k < 1:
        raise ValueError(f"consecutive_k must be >= 1, got {consecutive_k}")
    if idx_arr.size == 0:
        return np.zeros((0,), dtype=bool)

    above = y >= float(threshold)
    out = np.zeros(idx_arr.shape[0], dtype=bool)
    for m, idx in enumerate(idx_arr):
        if idx + 1 >= k and np.all(above[idx - k + 1 : idx + 1]):
            out[m] = True
    return out


def compute_engine_warning_outcome(
    eval_cycles: np.ndarray,
    eval_life_fraction: np.ndarray,
    alarm_flags: np.ndarray,
    final_cycle: int,
    life_total: int,
    min_lead_cycles: int = 5,
    healthy_lf_max: float = 0.40,
    critical_flags: np.ndarray | None = None,
    is_censored: bool = False,
) -> dict[str, Any]:
    """Compute exact per-engine warning outcomes from cycle-indexed alarm flags.

    Parameters
    ----------
    eval_cycles:
        1D array of cycle numbers (1-indexed) aligned with ``alarm_flags``.
    eval_life_fraction:
        1D array of ``cycle / life_total`` aligned with ``eval_cycles``.
    alarm_flags:
        1D boolean array of length ``len(eval_cycles)`` indicating warning triggers.
    final_cycle:
        Last observed cycle of the engine (observed failure cycle for ``train_full``).
    life_total:
        Known total life of the engine (equals ``final_cycle`` for ``train_full``, or
        ``final_cycle + RUL`` for ``test_truncated``).
    min_lead_cycles:
        Required lead cycles before failure for a primary warning not to count as missed.
    healthy_lf_max:
        Cycles with ``life_fraction < healthy_lf_max`` constitute the healthy baseline phase.
    critical_flags:
        Optional 1D boolean array indicating critical-threshold triggers.
    is_censored:
        Whether the engine trajectory comes from ``test_truncated`` (censored outcome).
    """
    cyc = np.asarray(eval_cycles, dtype=np.int64)
    lf = np.asarray(eval_life_fraction, dtype=np.float64)
    alm = np.asarray(alarm_flags, dtype=bool)
    if not (cyc.shape == lf.shape == alm.shape):
        raise ValueError("eval_cycles, eval_life_fraction, and alarm_flags must share identical 1D shape.")

    healthy_mask = lf < float(healthy_lf_max)
    n_healthy_windows = int(np.sum(healthy_mask))
    window_fa_rate = (
        float(np.mean(alm[healthy_mask])) if n_healthy_windows > 0 else float("nan")
    )

    trig_pos = np.flatnonzero(alm)
    warned = bool(trig_pos.size > 0)
    if warned:
        first_idx = int(trig_pos[0])
        first_cycle = int(cyc[first_idx])
        first_lf = float(lf[first_idx])
        engine_false_alarm = bool(first_lf < float(healthy_lf_max))
        ref_end = int(life_total) if is_censored else int(final_cycle)
        lead_time = float(ref_end - first_cycle)
        missed = False if is_censored else bool(lead_time < float(min_lead_cycles))
    else:
        first_cycle = None
        first_lf = float("nan")
        engine_false_alarm = False
        lead_time = float("nan")
        missed = True

    crit_warned = False
    crit_lead = float("nan")
    if critical_flags is not None:
        c_alm = np.asarray(critical_flags, dtype=bool)
        c_pos = np.flatnonzero(c_alm)
        if c_pos.size > 0:
            crit_warned = True
            c_first_cycle = int(cyc[int(c_pos[0])])
            ref_end = int(life_total) if is_censored else int(final_cycle)
            crit_lead = float(ref_end - c_first_cycle)

    return {
        "warned": warned,
        "first_warning_cycle": first_cycle,
        "first_warning_life_fraction": first_lf,
        "lead_time": lead_time,
        "engine_false_alarm": engine_false_alarm,
        "window_false_alarm_rate": window_fa_rate,
        "n_healthy_windows": n_healthy_windows,
        "n_eval_windows": int(cyc.size),
        "missed_warning": missed,
        "critical_warned": crit_warned,
        "critical_lead_time": crit_lead,
        "is_censored": bool(is_censored),
    }


def compute_critical_threshold(
    train_trajectories: Iterable[dict[str, Any]],
    hi_model: Any,
    critical_quantile: float = 0.25,
) -> tuple[float, int]:
    """Compute critical HI threshold as configured quantile of final-cycle HI on TRAIN full-run engines."""
    final_his: list[float] = []
    for tr in train_trajectories:
        if "split" in tr and str(tr["split"]) != "train":
            raise ValueError(f"Non-train engine passed to compute_critical_threshold: {tr.get('engine_uid')}")
        if str(tr["source"]) != "train_full":
            continue
        _, hi_smooth = hi_model.transform_trajectory(tr["sensors_scaled"], dataset=str(tr["dataset"]))
        final_his.append(float(hi_smooth[-1]))

    if not final_his:
        raise ValueError("No full run-to-failure TRAIN engines available to compute critical threshold.")
    crit = float(np.quantile(np.asarray(final_his, dtype=np.float64), float(critical_quantile)))
    return crit, len(final_his)


def calibrate_warning_threshold_and_k_on_val(
    seed: int,
    hi_model: Any,
    train_trajectories: Iterable[dict[str, Any]],
    val_engine_records: list[dict[str, Any]],
    critical_quantile: float = 0.25,
    healthy_lf_max: float = 0.40,
    false_alarm_alpha: float = 0.05,
    k_candidates: Iterable[int] = (1, 2, 3, 5, 8, 10),
    thr_grid: np.ndarray | None = None,
    min_lead_cycles: int = 5,
) -> tuple[CalibratedWarningConfig, pd.DataFrame]:
    """Calibrate critical_threshold (TRAIN only) and (warning_threshold, k) strictly on VAL engines.

    Each entry in ``val_engine_records`` must contain:
        ``engine_uid, source, final_cycle, life_total, eval_cycles, eval_life_fraction, forecast_hi``
    where ``forecast_hi`` has shape ``(W_eng, H)``.
    """
    crit_thr, n_tr_crit = compute_critical_threshold(
        train_trajectories=train_trajectories,
        hi_model=hi_model,
        critical_quantile=critical_quantile,
    )

    if not val_engine_records:
        raise ValueError("val_engine_records must not be empty.")
    grid = (
        np.linspace(0.05, 0.95, 181, dtype=np.float64)
        if thr_grid is None
        else np.sort(np.asarray(thr_grid, dtype=np.float64))
    )

    grid_rows: list[dict[str, Any]] = []
    best_tuple: tuple[float, float, int, float, dict[str, Any]] | None = None

    for k in [int(x) for x in k_candidates]:
        feasible_row: dict[str, Any] | None = None
        min_fa_row: dict[str, Any] | None = None

        for thr in grid:
            eng_fa_flags: list[bool] = []
            win_fa_rates: list[float] = []
            full_missed: list[bool] = []
            full_leads: list[float] = []

            for rec in val_engine_records:
                alarms = detect_consecutive_crossings_2d(rec["forecast_hi"], threshold=float(thr), consecutive_k=k)
                is_cens = str(rec["source"]) != "train_full"
                out = compute_engine_warning_outcome(
                    eval_cycles=rec["eval_cycles"],
                    eval_life_fraction=rec["eval_life_fraction"],
                    alarm_flags=alarms,
                    final_cycle=int(rec["final_cycle"]),
                    life_total=int(rec["life_total"]),
                    min_lead_cycles=min_lead_cycles,
                    healthy_lf_max=healthy_lf_max,
                    is_censored=is_cens,
                )
                if out["n_healthy_windows"] > 0:
                    eng_fa_flags.append(bool(out["engine_false_alarm"]))
                    win_fa_rates.append(float(out["window_false_alarm_rate"]))
                if not is_cens:
                    full_missed.append(bool(out["missed_warning"]))
                    if np.isfinite(out["lead_time"]):
                        full_leads.append(float(out["lead_time"]))

            eng_fa = float(np.mean(eng_fa_flags)) if eng_fa_flags else 0.0
            win_fa = float(np.mean(win_fa_rates)) if win_fa_rates else 0.0
            miss_rate = float(np.mean(full_missed)) if full_missed else 1.0
            mean_lead = float(np.mean(full_leads)) if full_leads else 0.0

            row = {
                "seed": int(seed),
                "hi_variant": str(hi_model.variant),
                "consecutive_k": int(k),
                "threshold": float(thr),
                "val_engine_fa_rate": eng_fa,
                "val_window_fa_rate": win_fa,
                "val_missed_warning_rate": miss_rate,
                "val_mean_lead_time": mean_lead,
                "feasible": bool(eng_fa <= float(false_alarm_alpha) + 1e-12),
            }
            if min_fa_row is None or (eng_fa, thr) < (min_fa_row["val_engine_fa_rate"], min_fa_row["threshold"]):
                min_fa_row = row
            # grid is sorted ascending -> first feasible threshold is the LOWEST satisfying FA <= alpha
            if row["feasible"] and feasible_row is None:
                feasible_row = row
                break

        chosen_k_row = feasible_row if feasible_row is not None else min_fa_row
        assert chosen_k_row is not None
        grid_rows.append(chosen_k_row)

        # Pick k minimizing VAL missed_warning_rate (prefer higher mean_lead, then larger k for noise smoothness)
        score_key = (
            float(chosen_k_row["val_missed_warning_rate"]),
            -float(chosen_k_row["val_mean_lead_time"]),
            -int(k),
        )
        if best_tuple is None or score_key < best_tuple[:3]:
            best_tuple = (*score_key, chosen_k_row)

    assert best_tuple is not None
    winner = best_tuple[3]
    cal = CalibratedWarningConfig(
        seed=int(seed),
        hi_variant=str(hi_model.variant),
        critical_threshold=float(crit_thr),
        warning_threshold=float(winner["threshold"]),
        consecutive_k=int(winner["consecutive_k"]),
        val_engine_false_alarm_rate=float(winner["val_engine_fa_rate"]),
        val_window_false_alarm_rate=float(winner["val_window_fa_rate"]),
        val_missed_warning_rate=float(winner["val_missed_warning_rate"]),
        val_mean_lead_time=float(winner["val_mean_lead_time"]),
        n_train_full_engines_for_critical=int(n_tr_crit),
        n_val_engines_for_fa=int(len(val_engine_records)),
    )
    LOGGER.info(
        "Seed %d warning calibration (TRAIN+VAL) | crit=%.4f, warn=%.4f, k=%d, val_FA_eng=%.4f, val_miss=%.4f, val_lead=%.1f",
        seed,
        cal.critical_threshold,
        cal.warning_threshold,
        cal.consecutive_k,
        cal.val_engine_false_alarm_rate,
        cal.val_missed_warning_rate,
        cal.val_mean_lead_time,
    )
    return cal, pd.DataFrame(grid_rows)
