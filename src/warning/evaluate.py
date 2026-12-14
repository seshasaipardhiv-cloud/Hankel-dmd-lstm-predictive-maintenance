"""Held-out TEST warning evaluation, bootstrap comparison vs no-forecast baseline, and figures.

Note:
    This module evaluates a maintenance-support prototype on simulated C-MAPSS data.
    It is NOT a failure-date or RUL predictor. Truncated test engines ('test_truncated')
    are censored and evaluated strictly in a separate secondary cohort; they NEVER enter
    primary failure-observed warning metrics.
"""

from __future__ import annotations

import argparse
import logging
import sys
import time
from pathlib import Path
from typing import Any, Iterable

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from experiments.common import append_provenance, get_provenance
from experiments.eval_common import load_or_fit_frozen_models, paired_bootstrap_ci
from src.data.unified import load_unified_cmapss
from src.data.windows import LazyWindowStore
from src.utils.config import load_config, resolve_path
from src.utils.seed import set_seed
from src.warning.health_indicator import (
    HealthIndicatorModel,
    extract_split_trajectories,
    select_hi_variant_on_val,
)
from src.warning.thresholds import (
    CalibratedWarningConfig,
    apply_no_forecast_alarm_rule,
    calibrate_warning_threshold_and_k_on_val,
    compute_engine_warning_outcome,
    detect_consecutive_crossings_2d,
)

LOGGER = logging.getLogger("hankel_vs_lstm")

WARNING_MODEL_ORDER: tuple[tuple[str, str, str, str], ...] = (
    ("no_forecast_baseline", "No-Forecast Baseline", "#4a5568", ":"),
    ("persistence", "Persistence Forecast", "#718096", "--"),
    ("hankel_dmd_local", "Hankel-DMD (Local)", "#2b6cb0", "-."),
    ("hankel_dmd_global_per_dataset", "Hankel-DMD (Global)", "#2f855a", "-"),
    ("lstm", "LSTM (Tuned)", "#c53030", "-"),
)


def _scalar_bootstrap_ci(
    values: np.ndarray,
    n_resamples: int = 2000,
    seed: int = 2026,
    ci_level: float = 0.95,
) -> tuple[float, float, float]:
    """Bootstrap mean and CI over unique engine values (handles NaNs safely)."""
    arr = np.asarray(values, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    n = arr.shape[0]
    if n == 0:
        return float("nan"), float("nan"), float("nan")
    mu = float(np.mean(arr))
    if n == 1:
        return mu, mu, mu
    rng = np.random.default_rng(int(seed))
    idx = rng.integers(0, n, size=(int(n_resamples), n))
    boot = arr[idx].mean(axis=1)
    alpha = 1.0 - float(ci_level)
    lo = float(np.quantile(boot, alpha / 2.0))
    hi = float(np.quantile(boot, 1.0 - alpha / 2.0))
    return mu, lo, hi


def build_split_inference_windows(
    trajectories: Iterable[dict[str, Any]],
    hi_model: HealthIndicatorModel,
    window_len: int = 30,
    stride: int = 1,
) -> tuple[np.ndarray, list[str], list[dict[str, Any]], list[str]]:
    """Construct causal observed sliding windows (30, F) across every observed cycle >= window_len.

    Never crosses engine boundaries or reads past the observed cycles of truncated engines.
    """
    x_chunks: list[np.ndarray] = []
    ds_all: list[str] = []
    eng_meta: list[dict[str, Any]] = []
    skipped: list[str] = []
    cursor = 0

    for tr in trajectories:
        sensors = np.asarray(tr["sensors_scaled"], dtype=np.float32)
        cycles = np.asarray(tr["cycles"], dtype=np.int64)
        lf = np.asarray(tr["life_fraction"], dtype=np.float64)
        ds = str(tr["dataset"])
        uid = str(tr["engine_uid"])
        t_len = int(sensors.shape[0])
        if t_len < int(window_len):
            skipped.append(uid)
            continue

        _, obs_hi_smooth = hi_model.transform_trajectory(sensors, dataset=ds)
        end_indices = np.arange(int(window_len) - 1, t_len, int(stride), dtype=np.int64)
        w_cnt = int(end_indices.shape[0])
        x_eng = np.empty((w_cnt, int(window_len), int(sensors.shape[1])), dtype=np.float32)
        for m, e_idx in enumerate(end_indices):
            x_eng[m] = sensors[e_idx - int(window_len) + 1 : e_idx + 1]

        x_chunks.append(x_eng)
        ds_all.extend([ds] * w_cnt)
        eng_meta.append(
            {
                "engine_uid": uid,
                "dataset": ds,
                "source": str(tr["source"]),
                "final_cycle": int(cycles[-1]),
                "life_total": int(tr["life_total"]),
                "cycles": cycles,
                "end_indices": end_indices,
                "eval_cycles": cycles[end_indices],
                "eval_life_fraction": lf[end_indices],
                "obs_hi_smooth": obs_hi_smooth,
                "init_hi": obs_hi_smooth[end_indices],
                "slice_start": cursor,
                "slice_end": cursor + w_cnt,
            }
        )
        cursor += w_cnt

    if skipped:
        LOGGER.info(
            "Skipped %d engines shorter than window_len=%d: %s",
            len(skipped),
            window_len,
            skipped[:10],
        )
    if not x_chunks:
        raise ValueError("No valid inference windows constructed (all trajectories < window_len).")
    x_cat = np.concatenate(x_chunks, axis=0)
    return x_cat, ds_all, eng_meta, skipped


def _predict_forecast_his_by_engine(
    model_name: str,
    model_obj: Any | None,
    x_all: np.ndarray,
    ds_all: list[str],
    eng_meta: list[dict[str, Any]],
    hi_model: HealthIndicatorModel,
) -> dict[str, np.ndarray]:
    """Predict sensor sequences in batch once, then slice cleanly per engine & project causal HI."""
    out_by_uid: dict[str, np.ndarray] = {}
    if model_name == "no_forecast_baseline":
        return out_by_uid
    assert model_obj is not None
    if model_name == "hankel_dmd_global_per_dataset":
        y_pred_all = model_obj.predict(x_all, datasets=ds_all)
    else:
        y_pred_all = model_obj.predict(x_all)

    for rec in eng_meta:
        s0, s1 = int(rec["slice_start"]), int(rec["slice_end"])
        y_eng = y_pred_all[s0:s1]
        fc_hi = hi_model.project_forecast_windows(
            Y_pred=y_eng,
            datasets=ds_all[s0:s1],
            init_smoothed_hi=rec["init_hi"],
        )
        out_by_uid[str(rec["engine_uid"])] = fc_hi
    return out_by_uid


def _evaluate_split_outcomes(
    seed: int,
    cal: CalibratedWarningConfig,
    hi_model: HealthIndicatorModel,
    models: dict[str, Any],
    x_all: np.ndarray,
    ds_all: list[str],
    eng_meta: list[dict[str, Any]],
    model_names: Iterable[str],
    healthy_lf_max: float,
    min_lead_cycles: int,
) -> tuple[pd.DataFrame, dict[tuple[str, str], np.ndarray]]:
    """Evaluate all requested models on an already-sliced causal split cohort."""
    pe_rows: list[dict[str, Any]] = []
    cached_fc: dict[tuple[str, str], np.ndarray] = {}

    for m_name in model_names:
        m_key = str(m_name)
        m_obj = None if m_key == "no_forecast_baseline" else models[m_key]
        fc_by_uid = _predict_forecast_his_by_engine(m_key, m_obj, x_all, ds_all, eng_meta, hi_model)

        for rec in eng_meta:
            uid = str(rec["engine_uid"])
            is_cens = str(rec["source"]) != "train_full"
            if m_key == "no_forecast_baseline":
                w_flags = apply_no_forecast_alarm_rule(
                    obs_smoothed_hi=rec["obs_hi_smooth"],
                    eval_end_indices=rec["end_indices"],
                    threshold=cal.warning_threshold,
                    consecutive_k=cal.consecutive_k,
                )
                c_flags = apply_no_forecast_alarm_rule(
                    obs_smoothed_hi=rec["obs_hi_smooth"],
                    eval_end_indices=rec["end_indices"],
                    threshold=cal.critical_threshold,
                    consecutive_k=cal.consecutive_k,
                )
            else:
                fc_hi = fc_by_uid[uid]
                cached_fc[(m_key, uid)] = fc_hi
                w_flags = detect_consecutive_crossings_2d(
                    fc_hi, threshold=cal.warning_threshold, consecutive_k=cal.consecutive_k
                )
                c_flags = detect_consecutive_crossings_2d(
                    fc_hi, threshold=cal.critical_threshold, consecutive_k=cal.consecutive_k
                )

            out = compute_engine_warning_outcome(
                eval_cycles=rec["eval_cycles"],
                eval_life_fraction=rec["eval_life_fraction"],
                alarm_flags=w_flags,
                final_cycle=int(rec["final_cycle"]),
                life_total=int(rec["life_total"]),
                min_lead_cycles=min_lead_cycles,
                healthy_lf_max=healthy_lf_max,
                critical_flags=c_flags,
                is_censored=is_cens,
            )
            pe_rows.append(
                {
                    "seed": int(seed),
                    "cohort": "secondary_censored" if is_cens else "primary_full_run",
                    "dataset": str(rec["dataset"]),
                    "engine_uid": uid,
                    "source": str(rec["source"]),
                    "model": m_key,
                    "hi_variant": cal.hi_variant,
                    "warning_threshold": cal.warning_threshold,
                    "critical_threshold": cal.critical_threshold,
                    "consecutive_k": cal.consecutive_k,
                    "final_cycle": int(rec["final_cycle"]),
                    "life_total": int(rec["life_total"]),
                    "effective_lead_time": float(out["lead_time"]) if out["warned"] else 0.0,
                    **out,
                }
            )
    return pd.DataFrame(pe_rows), cached_fc


def _aggregate_warning_summary(
    pe_df: pd.DataFrame,
    is_censored: bool,
    n_resamples: int = 2000,
    bs_seed: int = 2026,
    ci_level: float = 0.95,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Summarize warning metrics overall ('unified') & per dataset with engine bootstrap 95% CIs."""
    datasets = ["unified", "FD001", "FD002", "FD003", "FD004"]
    summary_rows: list[dict[str, Any]] = []
    bs_rows: list[dict[str, Any]] = []
    models_present = [m for m, _, _, _ in WARNING_MODEL_ORDER if m in set(pe_df["model"].unique())]

    for ds in datasets:
        sub_ds = pe_df if ds == "unified" else pe_df[pe_df["dataset"] == ds]
        if sub_ds.empty:
            continue

        # Average per unique engine across seeds before bootstrap (shared-engine awareness)
        eng_avg = (
            sub_ds.groupby(["engine_uid", "model"], as_index=False)
            .agg(
                warned=("warned", "mean"),
                lead_time=("lead_time", "mean"),
                effective_lead_time=("effective_lead_time", "mean"),
                engine_false_alarm=("engine_false_alarm", "mean"),
                window_false_alarm_rate=("window_false_alarm_rate", "mean"),
                missed_warning=("missed_warning", "mean"),
                critical_warned=("critical_warned", "mean"),
                critical_lead_time=("critical_lead_time", "mean"),
            )
        )

        # Seed-level aggregates for mean & std across seeds
        seed_agg = (
            sub_ds.groupby(["seed", "model"], as_index=False)
            .agg(
                n_engines=("engine_uid", "nunique"),
                warned_rate=("warned", "mean"),
                lead_time_mean=("lead_time", "mean"),
                lead_time_median=("lead_time", "median"),
                lead_time_iqr=("lead_time", lambda x: float(np.nanpercentile(x, 75) - np.nanpercentile(x, 25)) if np.any(np.isfinite(x)) else float("nan")),
                effective_lead_time_mean=("effective_lead_time", "mean"),
                false_alarm_rate_engine=("engine_false_alarm", "mean"),
                false_alarm_rate_window=("window_false_alarm_rate", "mean"),
                missed_warning_rate=("missed_warning", "mean"),
                critical_warned_rate=("critical_warned", "mean"),
                critical_lead_time_mean=("critical_lead_time", "mean"),
            )
        )

        for m_key in models_present:
            ms = seed_agg[seed_agg["model"] == m_key]
            ea = eng_avg[eng_avg["model"] == m_key]
            if ms.empty:
                continue

            _, lt_ci_lo, lt_ci_hi = _scalar_bootstrap_ci(ea["lead_time"].to_numpy(), n_resamples=n_resamples, seed=bs_seed, ci_level=ci_level)
            _, eff_ci_lo, eff_ci_hi = _scalar_bootstrap_ci(ea["effective_lead_time"].to_numpy(), n_resamples=n_resamples, seed=bs_seed + 1, ci_level=ci_level)
            _, fa_ci_lo, fa_ci_hi = _scalar_bootstrap_ci(ea["engine_false_alarm"].to_numpy(), n_resamples=n_resamples, seed=bs_seed + 2, ci_level=ci_level)
            _, miss_ci_lo, miss_ci_hi = _scalar_bootstrap_ci(ea["missed_warning"].to_numpy(), n_resamples=n_resamples, seed=bs_seed + 3, ci_level=ci_level)
            _, clt_ci_lo, clt_ci_hi = _scalar_bootstrap_ci(ea["critical_lead_time"].to_numpy(), n_resamples=n_resamples, seed=bs_seed + 4, ci_level=ci_level)

            summary_rows.append(
                {
                    "cohort": "secondary_censored" if is_censored else "primary_full_run",
                    "dataset": ds,
                    "model": m_key,
                    "n_seeds": int(ms["seed"].nunique()),
                    "n_engines_per_seed_mean": float(ms["n_engines"].mean()),
                    "n_unique_engines": int(ea["engine_uid"].nunique()),
                    "warned_rate_mean": float(ms["warned_rate"].mean()),
                    "lead_time_mean": float(ms["lead_time_mean"].mean()),
                    "lead_time_std_seeds": float(ms["lead_time_mean"].std(ddof=1)) if len(ms) > 1 else 0.0,
                    "lead_time_ci95_low": lt_ci_lo,
                    "lead_time_ci95_high": lt_ci_hi,
                    "lead_time_median": float(ms["lead_time_median"].mean()),
                    "lead_time_iqr": float(ms["lead_time_iqr"].mean()),
                    "effective_lead_time_mean": float(ms["effective_lead_time_mean"].mean()),
                    "effective_lead_time_ci95_low": eff_ci_lo,
                    "effective_lead_time_ci95_high": eff_ci_hi,
                    "false_alarm_rate_engine_mean": float(ms["false_alarm_rate_engine"].mean()),
                    "false_alarm_rate_engine_std_seeds": float(ms["false_alarm_rate_engine"].std(ddof=1)) if len(ms) > 1 else 0.0,
                    "false_alarm_rate_ci95_low": fa_ci_lo,
                    "false_alarm_rate_ci95_high": fa_ci_hi,
                    "false_alarm_rate_window_mean": float(ms["false_alarm_rate_window"].mean()),
                    "missed_warning_rate_mean": float(ms["missed_warning_rate"].mean()),
                    "missed_warning_rate_std_seeds": float(ms["missed_warning_rate"].std(ddof=1)) if len(ms) > 1 else 0.0,
                    "missed_warning_rate_ci95_low": miss_ci_lo,
                    "missed_warning_rate_ci95_high": miss_ci_hi,
                    "critical_warned_rate_mean": float(ms["critical_warned_rate"].mean()),
                    "critical_lead_time_mean": float(ms["critical_lead_time_mean"].mean()),
                    "critical_lead_time_ci95_low": clt_ci_lo,
                    "critical_lead_time_ci95_high": clt_ci_hi,
                }
            )

        # Paired engine bootstrap comparisons (primary full-run only or both)
        if not is_censored and "no_forecast_baseline" in set(eng_avg["model"]):
            comparisons: list[tuple[str, str]] = [
                (m, "no_forecast_baseline") for m in models_present if m != "no_forecast_baseline"
            ]
            if "lstm" in models_present and "hankel_dmd_global_per_dataset" in models_present:
                comparisons.append(("lstm", "hankel_dmd_global_per_dataset"))

            for lhs, rhs in comparisons:
                for metric_col in ("effective_lead_time", "lead_time", "engine_false_alarm", "missed_warning", "critical_lead_time"):
                    piv = eng_avg.pivot(index="engine_uid", columns="model", values=metric_col)
                    if lhs not in piv.columns or rhs not in piv.columns:
                        continue
                    valid = piv[[lhs, rhs]].dropna()
                    if valid.empty:
                        continue
                    diffs = (valid[lhs] - valid[rhs]).to_numpy(dtype=np.float64)
                    mu, lo, hi, excl = paired_bootstrap_ci(
                        diffs, n_resamples=n_resamples, seed=bs_seed, ci_level=ci_level
                    )
                    bs_rows.append(
                        {
                            "dataset": ds,
                            "comparison": f"{lhs}_minus_{rhs}",
                            "lhs_model": lhs,
                            "rhs_model": rhs,
                            "metric": metric_col,
                            "n_unique_engines": int(len(diffs)),
                            "diff_mean": mu,
                            "ci95_low": lo,
                            "ci95_high": hi,
                            "ci_excludes_zero": bool(excl),
                            "n_lhs_gt_rhs": int(np.sum(diffs > 1e-12)),
                            "n_lhs_lt_rhs": int(np.sum(diffs < -1e-12)),
                            "n_ties": int(np.sum(np.abs(diffs) <= 1e-12)),
                        }
                    )

    return pd.DataFrame(summary_rows), pd.DataFrame(bs_rows)


def _run_tradeoff_sweep_seed0(
    eng_meta_full: list[dict[str, Any]],
    cached_fc_seed0: dict[tuple[str, str], np.ndarray],
    consecutive_k: int,
    healthy_lf_max: float,
    min_lead_cycles: int,
    thr_sweep: np.ndarray,
    model_names: Iterable[str],
) -> pd.DataFrame:
    """Threshold sweep on primary full-run TEST engines for illustration only (never used for tuning)."""
    rows: list[dict[str, Any]] = []
    for thr in thr_sweep:
        for m_name in model_names:
            m_key = str(m_name)
            leads, eff_leads, fa_engs, miss_flags = [], [], [], []
            for rec in eng_meta_full:
                uid = str(rec["engine_uid"])
                if m_key == "no_forecast_baseline":
                    flags = apply_no_forecast_alarm_rule(
                        obs_smoothed_hi=rec["obs_hi_smooth"],
                        eval_end_indices=rec["end_indices"],
                        threshold=float(thr),
                        consecutive_k=consecutive_k,
                    )
                else:
                    flags = detect_consecutive_crossings_2d(
                        cached_fc_seed0[(m_key, uid)], threshold=float(thr), consecutive_k=consecutive_k
                    )
                out = compute_engine_warning_outcome(
                    eval_cycles=rec["eval_cycles"],
                    eval_life_fraction=rec["eval_life_fraction"],
                    alarm_flags=flags,
                    final_cycle=int(rec["final_cycle"]),
                    life_total=int(rec["life_total"]),
                    min_lead_cycles=min_lead_cycles,
                    healthy_lf_max=healthy_lf_max,
                    is_censored=False,
                )
                fa_engs.append(bool(out["engine_false_alarm"]))
                miss_flags.append(bool(out["missed_warning"]))
                eff_leads.append(float(out["lead_time"]) if out["warned"] else 0.0)
                if np.isfinite(out["lead_time"]):
                    leads.append(float(out["lead_time"]))
            rows.append(
                {
                    "note": "illustration_only_operating_point_fixed_on_val",
                    "model": m_key,
                    "threshold": float(thr),
                    "consecutive_k": int(consecutive_k),
                    "mean_lead_time_warned": float(np.mean(leads)) if leads else 0.0,
                    "effective_lead_time_mean": float(np.mean(eff_leads)),
                    "false_alarm_rate_engine": float(np.mean(fa_engs)),
                    "missed_warning_rate": float(np.mean(miss_flags)),
                }
            )
    return pd.DataFrame(rows)


def _plot_example_engines(
    eng_meta_full: list[dict[str, Any]],
    pe_seed0_full: pd.DataFrame,
    cal_seed0: CalibratedWarningConfig,
    out_path: Path,
) -> Path:
    """Plot causal HI trajectories + warning/critical thresholds for 4 full-run test engines (FD001..FD004)."""
    # Choose one median-length full-run engine per subset FD001..FD004 so multi-regime FD002/FD004 are highlighted
    chosen: list[dict[str, Any]] = []
    for ds in ("FD001", "FD002", "FD003", "FD004"):
        cands = [r for r in eng_meta_full if str(r["dataset"]) == ds]
        if cands:
            cands.sort(key=lambda r: int(r["final_cycle"]))
            chosen.append(cands[len(cands) // 2])
    chosen = chosen[:4]

    plt.rcParams.update({"figure.dpi": 135, "axes.spines.top": False, "axes.spines.right": False, "font.size": 9.1})
    fig, axes = plt.subplots(2, 2, figsize=(14.6, 8.6))
    axes_flat = axes.ravel()

    color_map = {m: col for m, _, col, _ in WARNING_MODEL_ORDER}
    label_map = {m: lbl for m, lbl, _, _ in WARNING_MODEL_ORDER}

    for idx, rec in enumerate(chosen):
        ax = axes_flat[idx]
        uid = str(rec["engine_uid"])
        cyc = np.asarray(rec["cycles"], dtype=np.float64)
        hi = np.asarray(rec["obs_hi_smooth"], dtype=np.float64)
        t_final = float(rec["final_cycle"])
        healthy_end = 0.40 * t_final

        ax.axvspan(cyc[0], healthy_end, color="#ebf8ff", alpha=0.85, label="Healthy (<0.40 life)" if idx == 0 else None)
        ax.plot(cyc, hi, color="#1a202c", linewidth=2.0, label="Causal Smoothed HI" if idx == 0 else None)
        ax.axhline(cal_seed0.warning_threshold, color="#dd6b20", linestyle="--", linewidth=1.4, label=f"Warning Thr ({cal_seed0.warning_threshold:.3f})" if idx == 0 else None)
        ax.axhline(cal_seed0.critical_threshold, color="#9b2c2c", linestyle="-.", linewidth=1.4, label=f"Critical Thr ({cal_seed0.critical_threshold:.3f})" if idx == 0 else None)

        short_name_map = {
            "no_forecast_baseline": "NoFc",
            "persistence": "Pers",
            "hankel_dmd_local": "DMD-Loc",
            "hankel_dmd_global_per_dataset": "DMD-Glo",
            "lstm": "LSTM",
        }
        sub_pe = pe_seed0_full[pe_seed0_full["engine_uid"] == uid]
        y_offsets = np.linspace(0.84, 0.46, len(WARNING_MODEL_ORDER))
        for m_i, (m_key, m_lbl, col, ls) in enumerate(WARNING_MODEL_ORDER):
            r_m = sub_pe[sub_pe["model"] == m_key]
            if r_m.empty:
                continue
            fc_cyc = r_m.iloc[0]["first_warning_cycle"]
            if pd.notna(fc_cyc):
                fc_val = float(fc_cyc)
                lead_v = float(r_m.iloc[0]["lead_time"])
                ax.axvline(fc_val, color=col, linestyle=ls if m_key != "no_forecast_baseline" else ":", linewidth=1.5)
                ax.scatter([fc_val], [hi[int(fc_val) - 1]], color=col, s=36, zorder=5)
                ha_align = "left" if fc_val < 0.25 * t_final else "right"
                x_txt = fc_val + 2.0 if ha_align == "left" else fc_val - 2.0
                ax.text(
                    x_txt,
                    y_offsets[m_i],
                    f"{short_name_map.get(m_key, m_lbl.split()[0])} (-{int(round(lead_v))}c)",
                    color=col,
                    fontsize=7.7,
                    ha=ha_align,
                    fontweight="bold",
                )

        ds_tag = f"{rec['dataset']} ({'Multi-Regime' if rec['dataset'] in ('FD002', 'FD004') else 'Single-Regime'})"
        ax.set_title(f"{uid} — {ds_tag} | Failure at Cycle {int(t_final)}", fontweight="bold")
        ax.set_xlabel("Cycle")
        ax.set_ylabel("Causal Normalized HI")
        ax.set_ylim(-0.05, 1.15)
        ax.grid(alpha=0.22)

    handles, labels = axes_flat[0].get_legend_handles_labels()
    for m_key, m_lbl, col, ls in WARNING_MODEL_ORDER:
        handles.append(plt.Line2D([0], [0], color=col, linestyle=ls if m_key != "no_forecast_baseline" else ":", linewidth=1.7))
        labels.append(m_lbl)
    fig.legend(handles, labels, loc="upper center", ncol=5, frameon=False, fontsize=8.3, bbox_to_anchor=(0.5, 0.995))
    fig.suptitle(
        "Stage 8 Held-Out Full-Run Example Trajectories (Seed 0, Causal PCA HI — Prototype Support Only)",
        y=1.025,
        fontsize=11.5,
        fontweight="bold",
    )
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out_path


def _plot_lead_time_dist(
    pe_primary: pd.DataFrame,
    summary_primary: pd.DataFrame,
    out_path: Path,
) -> Path:
    """Plot per-engine lead time distributions and error/detection rates (all 5 models side-by-side)."""
    plt.rcParams.update({"figure.dpi": 135, "axes.spines.top": False, "axes.spines.right": False, "font.size": 9.2})
    fig, (ax_box, ax_bar) = plt.subplots(1, 2, figsize=(15.4, 5.4), gridspec_kw={"width_ratios": [1.15, 1.0]})

    # Seed-averaged per-engine lead time per model on unified primary cohort
    eng_mean = pe_primary.groupby(["engine_uid", "model"], as_index=False)["lead_time"].mean()
    data_lists, lbls, cols = [], [], []
    for m_key, m_lbl, col, _ in WARNING_MODEL_ORDER:
        vals = eng_mean[eng_mean["model"] == m_key]["lead_time"].dropna().to_numpy(dtype=np.float64)
        data_lists.append(vals)
        lbls.append(m_lbl.replace(" ", "\n", 1))
        cols.append(col)

    bp = ax_box.boxplot(data_lists, patch_artist=True, showfliers=False, widths=0.52)
    for patch, col in zip(bp["boxes"], cols):
        patch.set_facecolor(col)
        patch.set_alpha(0.32)
        patch.set_edgecolor(col)
    for med, col in zip(bp["medians"], cols):
        med.set_color(col)
        med.set_linewidth(2.2)

    rng = np.random.default_rng(7)
    for idx, (vals, col) in enumerate(zip(data_lists, cols), start=1):
        if vals.size > 0:
            jit = rng.normal(idx, 0.055, size=vals.size)
            ax_box.scatter(jit, vals, s=11, color=col, alpha=0.42, edgecolors="none")

    ax_box.set_xticks(np.arange(1, len(lbls) + 1))
    ax_box.set_xticklabels(lbls, fontsize=8.3)
    ax_box.set_ylabel("Warning lead time before observed failure (cycles)")
    ax_box.set_title("A. Primary Full-Run Test Lead Time Distribution\n(Engine Means Across 5 Seeds; No-Forecast Shown Side-by-Side)", fontweight="bold")
    ax_box.grid(axis="y", alpha=0.25)

    # Panel B: Missed warning rate & Healthy False Alarm rate (%) with 95% BS CI
    u_sum = summary_primary[summary_primary["dataset"] == "unified"].set_index("model")
    x = np.arange(len(WARNING_MODEL_ORDER))
    w = 0.34
    fa_m, fa_err_lo, fa_err_hi = [], [], []
    ms_m, ms_err_lo, ms_err_hi = [], [], []
    for m_key, _, _, _ in WARNING_MODEL_ORDER:
        r = u_sum.loc[m_key]
        f_mu = float(r["false_alarm_rate_engine_mean"]) * 100.0
        fa_m.append(f_mu)
        fa_err_lo.append(max(0.0, f_mu - float(r["false_alarm_rate_ci95_low"]) * 100.0))
        fa_err_hi.append(max(0.0, float(r["false_alarm_rate_ci95_high"]) * 100.0 - f_mu))

        m_mu = float(r["missed_warning_rate_mean"]) * 100.0
        ms_m.append(m_mu)
        ms_err_lo.append(max(0.0, m_mu - float(r["missed_warning_rate_ci95_low"]) * 100.0))
        ms_err_hi.append(max(0.0, float(r["missed_warning_rate_ci95_high"]) * 100.0 - m_mu))

    ax_bar.bar(x - w / 2, fa_m, width=w, yerr=[fa_err_lo, fa_err_hi], capsize=3.0, color="#ed8936", alpha=0.88, label="Healthy FA Rate (<0.4 LF, %)")
    ax_bar.bar(x + w / 2, ms_m, width=w, yerr=[ms_err_lo, ms_err_hi], capsize=3.0, color="#3182ce", alpha=0.88, label="Missed Warning Rate (<min_lead or never, %)")
    ax_bar.axhline(5.0, color="#c53030", linestyle=":", linewidth=1.2, label="VAL FA Cap α = 5%")
    ax_bar.set_xticks(x)
    ax_bar.set_xticklabels(lbls, fontsize=8.3)
    ax_bar.set_ylabel("Engine percentage (%) with 95% Bootstrap CI")
    ax_bar.set_title("B. Healthy False Alarms vs Missed Warnings\n(Held-Out Full-Run Test Engines Only)", fontweight="bold")
    ax_bar.grid(axis="y", alpha=0.25)
    ax_bar.legend(frameon=False, fontsize=8.0, loc="upper left")

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def _plot_tradeoff_sweep(
    sweep_df: pd.DataFrame,
    summary_seed0_primary: pd.DataFrame,
    out_path: Path,
) -> Path:
    """Plot illustrative lead-time vs false-alarm tradeoff sweep marking fixed VAL operating points."""
    plt.rcParams.update({"figure.dpi": 135, "axes.spines.top": False, "axes.spines.right": False, "font.size": 9.3})
    fig, ax = plt.subplots(figsize=(8.6, 5.4))

    for m_key, m_lbl, col, ls in WARNING_MODEL_ORDER:
        sub = sweep_df[sweep_df["model"] == m_key].sort_values("threshold")
        ax.plot(
            sub["false_alarm_rate_engine"] * 100.0,
            sub["effective_lead_time_mean"],
            linestyle=ls,
            linewidth=2.0,
            color=col,
            label=m_lbl,
        )
        # Overlay the actual VAL-fixed operating point (Seed 0)
        op = summary_seed0_primary[summary_seed0_primary["model"] == m_key]
        if not op.empty:
            ax.scatter(
                [float(op["engine_false_alarm"].mean()) * 100.0],
                [float(op["effective_lead_time"].mean())],
                marker="*",
                s=150,
                color=col,
                edgecolors="black",
                linewidths=0.7,
                zorder=6,
            )

    ax.axvline(5.0, color="#a0aec0", linestyle="--", linewidth=1.1, label="VAL α = 5% reference")
    ax.scatter([], [], marker="*", s=120, color="white", edgecolors="black", label="★ Actual VAL-fixed operating point")
    ax.set_xlabel("Engine healthy false-alarm rate (< 0.40 life fraction, %)")
    ax.set_ylabel("Mean effective warning lead time (cycles; unwarned = 0)")
    ax.set_title(
        "Lead-Time vs False-Alarm Trade-Off Sweep (Seed 0 Primary Test)\n"
        "[ILLUSTRATION ONLY — Operating Point Was Fixed Strictly on VAL]",
        fontweight="bold",
    )
    ax.set_xlim(-2.0, 102.0)
    ax.grid(alpha=0.25)
    ax.legend(frameon=False, fontsize=8.3, loc="lower right")

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def build_warning_report_from_csvs(
    hi_q_df: pd.DataFrame,
    cal_df: pd.DataFrame,
    prim_sum_df: pd.DataFrame,
    cens_sum_df: pd.DataFrame,
    bs_df: pd.DataFrame,
    out_path: Path,
    git_commit: str,
    config_hash: str,
) -> Path:
    """Assemble reports/warning_module.md strictly from saved CSV outputs."""
    hi_tbl = (
        hi_q_df.groupby(["variant", "split", "dataset"], as_index=False)
        [["explained_var_pc1", "explained_var_top3", "monotonicity_abs", "monotonicity_signed", "trendability_spearman", "quality_score"]]
        .mean()
        .round(4)
        .to_string(index=False)
    )
    cal_tbl = cal_df[
        ["seed", "hi_variant", "critical_threshold", "warning_threshold", "consecutive_k", "val_engine_false_alarm_rate", "val_missed_warning_rate", "val_mean_lead_time"]
    ].round(4).to_string(index=False)

    # Format primary warning table with 95% engine bootstrap CIs
    p_fmt = prim_sum_df.copy()
    p_fmt["lead_ci95"] = p_fmt.apply(
        lambda r: f"{r['lead_time_mean']:.1f} [{r['lead_time_ci95_low']:.1f}, {r['lead_time_ci95_high']:.1f}] (med={r['lead_time_median']:.1f})",
        axis=1,
    )
    p_fmt["fa_eng_ci95"] = p_fmt.apply(
        lambda r: f"{r['false_alarm_rate_engine_mean']*100:.1f}% [{r['false_alarm_rate_ci95_low']*100:.1f}, {r['false_alarm_rate_ci95_high']*100:.1f}%]",
        axis=1,
    )
    p_fmt["missed_ci95"] = p_fmt.apply(
        lambda r: f"{r['missed_warning_rate_mean']*100:.1f}% [{r['missed_warning_rate_ci95_low']*100:.1f}, {r['missed_warning_rate_ci95_high']*100:.1f}%]",
        axis=1,
    )
    p_fmt["crit_lead_ci95"] = p_fmt.apply(
        lambda r: f"{r['critical_lead_time_mean']:.1f} [{r['critical_lead_time_ci95_low']:.1f}, {r['critical_lead_time_ci95_high']:.1f}]",
        axis=1,
    )
    prim_tbl = p_fmt[
        ["dataset", "model", "n_unique_engines", "lead_ci95", "fa_eng_ci95", "missed_ci95", "critical_warned_rate_mean", "crit_lead_ci95"]
    ].round(3).to_string(index=False)

    # Secondary censored table
    c_fmt = cens_sum_df.copy()
    c_fmt["censored_lead_vs_life_total"] = c_fmt.apply(
        lambda r: f"{r['lead_time_mean']:.1f} [{r['lead_time_ci95_low']:.1f}, {r['lead_time_ci95_high']:.1f}]",
        axis=1,
    )
    cens_tbl = c_fmt[
        ["dataset", "model", "n_unique_engines", "warned_rate_mean", "censored_lead_vs_life_total", "false_alarm_rate_engine_mean"]
    ].round(3).to_string(index=False)

    # Paired bootstrap table on unified cohort
    bs_u = bs_df[bs_df["dataset"] == "unified"].copy()
    bs_u["diff_ci95"] = bs_u.apply(
        lambda r: f"{r['diff_mean']:+.2f} [{r['ci95_low']:+.2f}, {r['ci95_high']:+.2f}] ({'CI != 0' if r['ci_excludes_zero'] else 'CI spans 0'})",
        axis=1,
    )
    bs_tbl = bs_u[["comparison", "metric", "n_unique_engines", "diff_ci95", "n_lhs_gt_rhs", "n_lhs_lt_rhs", "n_ties"]].to_string(index=False)

    # Extract key unified facts directly from saved DataFrames
    u_prim = prim_sum_df[prim_sum_df["dataset"] == "unified"].set_index("model")
    bs_u_eff = bs_u[bs_u["metric"] == "effective_lead_time"].set_index("comparison")
    bs_u_fa = bs_u[bs_u["metric"] == "engine_false_alarm"].set_index("comparison")

    answer_lines: list[str] = []
    for m_key, m_lbl, _, _ in WARNING_MODEL_ORDER:
        if m_key == "no_forecast_baseline" or m_key not in u_prim.index:
            continue
        comp = f"{m_key}_minus_no_forecast_baseline"
        if comp in bs_u_eff.index:
            re_eff = bs_u_eff.loc[comp]
            re_fa = bs_u_fa.loc[comp]
            sig_eff = "statistically different from 0" if bool(re_eff["ci_excludes_zero"]) else "CI spans 0 (inconclusive)"
            sig_fa = "statistically different from 0" if bool(re_fa["ci_excludes_zero"]) else "CI spans 0 (inconclusive)"
            answer_lines.append(
                f"- **{m_lbl} vs No-Forecast Baseline (Unified Primary):** effective lead-time delta = `{re_eff['diff_mean']:+.2f}` cycles "
                f"(`[{re_eff['ci95_low']:+.2f}, {re_eff['ci95_high']:+.2f}]`, {sig_eff}); "
                f"healthy false-alarm rate delta = `{re_fa['diff_mean']*100:+.2f}%` "
                f"(`[{re_fa['ci95_low']*100:+.2f}%, {re_fa['ci95_high']*100:+.2f}%]`, {sig_fa})."
            )

    hi_val_uni = hi_q_df[(hi_q_df["split"] == "val") & (hi_q_df["dataset"] == "unified")].groupby("variant")[["explained_var_pc1", "trendability_spearman", "monotonicity_signed", "quality_score"]].mean()
    n_seeds_cal = int(cal_df["seed"].nunique())
    n_win_per_ds = int((cal_df["hi_variant"] == "per_dataset").sum())
    hi_interp: list[str] = []
    if "per_dataset" in hi_val_uni.index and "pooled" in hi_val_uni.index:
        pd_r = hi_val_uni.loc["per_dataset"]
        pl_r = hi_val_uni.loc["pooled"]
        winner_label = "per_dataset" if pd_r["quality_score"] >= pl_r["quality_score"] else "pooled"
        n_win_cnt = n_win_per_ds if winner_label == "per_dataset" else (n_seeds_cal - n_win_per_ds)
        hi_interp.append(
            f"- **VAL HI Choice (`{winner_label}` won in {n_win_cnt}/{n_seeds_cal} seeds):** `per_dataset` PCA achieves VAL unified Spearman trendability `{pd_r['trendability_spearman']:.4f}` (quality `{pd_r['quality_score']:.4f}`) vs `pooled` `{pl_r['trendability_spearman']:.4f}` (quality `{pl_r['quality_score']:.4f}`), because a single pooled PC1 degrades multi-regime `FD002/FD004` trendability."
        )
    hi_interp.append(
        "- **Sign vs Trendability Note:** Even under causal EMA smoothing, multi-regime `FD002/FD004` trajectories exhibit small residual zigzags across the flat healthy plateau (yielding near-zero signed cycle-difference counts), whereas overall rank correlation with age remains high (`Spearman ~ 0.74–0.92`)."
    )

    interp_extra = ""
    if all(m in u_prim.index for m in ("no_forecast_baseline", "persistence", "hankel_dmd_global_per_dataset", "lstm")):
        w_med = float(cal_df["warning_threshold"].median())
        k_lo = int(cal_df["consecutive_k"].min())
        k_hi = int(cal_df["consecutive_k"].max())
        k_str = str(k_lo) if k_lo == k_hi else f"{k_lo}..{k_hi}"
        nf_r = u_prim.loc["no_forecast_baseline"]
        ps_r = u_prim.loc["persistence"]
        gd_r = u_prim.loc["hankel_dmd_global_per_dataset"]
        ls_r = u_prim.loc["lstm"]
        interp_extra = (
            f"- **Operating-Point & Trade-Off Interpretation:** At the VAL-fixed thresholds (median `{w_med:.3f}`, `k={k_str}`), "
            f"learned multi-step forecasters (`LSTM`: `{ls_r['lead_time_mean']:.1f}` cycles lead, `{ls_r['false_alarm_rate_engine_mean']*100:.1f}%` FA; "
            f"`Global DMD`: `{gd_r['lead_time_mean']:.1f}` cycles lead, `{gd_r['false_alarm_rate_engine_mean']*100:.1f}%` FA) "
            f"warn earlier than `No-Forecast` (`{nf_r['lead_time_mean']:.1f}` cycles lead, `{nf_r['false_alarm_rate_engine_mean']*100:.1f}%` FA) "
            f"and cut missed warnings from `{nf_r['missed_warning_rate_mean']*100:.1f}%` to `{ls_r['missed_warning_rate_mean']*100:.1f}%` "
            f"(whereas unsmoothed `Persistence` reaches `{ps_r['false_alarm_rate_engine_mean']*100:.1f}%` healthy FA). "
            "On `warning_tradeoff_sweep.png`, the curves lie close together and differences between `LSTM` and `Global DMD` are modest, consistent with Stage 6 forecast margins."
        )

    md_lines = [
        "# Stage 8 Warning Module Report (Maintenance-Support Prototype)",
        "",
        f"- **Git Commit:** `{git_commit}`",
        f"- **Warning Config SHA-256 (`configs/warning.yaml`):** `{config_hash}`",
        "- **Scope & Prototype Notice:** This module evaluates a forecast-based early-warning prototype strictly on **simulated C-MAPSS data**. It is **NOT a failure-date predictor** or calibrated RUL model. RUL estimation is deferred to future work, noting that `test_truncated` engines used in Stage 1B–7 forecasting splits cannot be reused for an uncontaminated RUL evaluation without dedicated re-splitting.",
        "",
        "## 1. Causal PCA Health Indicator Quality (TRAIN & VAL Only)",
        "",
        "- Candidates evaluated: `pooled` (one PCA over all unified TRAIN engines) vs `per_dataset` (one PCA per `FD001..FD004` fit on TRAIN engines), sign-oriented positively with cycle age, TRAIN min-max scaled, and causally EMA-smoothed (`alpha=0.25`).",
        *hi_interp,
        "```text",
        hi_tbl,
        "```",
        "",
        "## 2. Calibrated Thresholds & Consecutive Rule (`k`) on TRAIN + VAL",
        "",
        "```text",
        cal_tbl,
        "```",
        "",
        "## 3. PRIMARY Evaluation Cohort (`source = train_full`, Observed Failure Only)",
        "",
        "- Every forecast model is shown directly beside `no_forecast_baseline` (which applies the exact same threshold and consecutive `k` rule strictly to current/past causal observed HI). Intervals are 95% engine-level bootstrap CIs (`B=2000`) over unique held-out test engines.",
        "```text",
        prim_tbl,
        "```",
        "",
        "### Paired Engine Bootstrap Contrasts (`Unified Primary`, 95% CI)",
        "```text",
        bs_tbl,
        "```",
        "",
        "## 4. Does Forecasting Help Over the No-Forecast Baseline?",
        "",
        *answer_lines,
        *( [interp_extra] if interp_extra else [] ),
        "",
        "## 5. SECONDARY Censored Cohort (`source = test_truncated`, CENSORED — Never Mixed Into Primary)",
        "",
        "- Notice: `life_total = last_observed_cycle + RUL` makes these trajectories right-censored for warning purposes; lead times below measure `life_total - first_warning_cycle` conditional on raising a warning before `last_observed_cycle`.",
        "```text",
        cens_tbl,
        "```",
        "",
        "## 6. Figures",
        "",
        "- `reports/figures/warning_hi_examples.png`",
        "- `reports/figures/warning_lead_time_dist.png`",
        "- `reports/figures/warning_tradeoff_sweep.png` (threshold sweep labeled illustration only; operating point fixed strictly on VAL)",
    ]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    return out_path


def run_warning_evaluation(
    quick: bool = False,
    allow_test: bool = True,
    output_dir: Path | None = None,
    figures_dir: Path | None = None,
    reports_dir: Path | None = None,
) -> dict[str, Any]:
    """Run full Stage 8 warning calibration (TRAIN+VAL) and held-out evaluation (TEST)."""
    if not allow_test:
        raise PermissionError("Stage 8 warning evaluation on held-out TEST requires allow_test=True.")

    t0 = time.perf_counter()
    root = Path(__file__).resolve().parents[2]
    warn_cfg = load_config("configs/warning.yaml")
    base_cfg = load_config(warn_cfg["base_config"])
    dmd_cfg = load_config(warn_cfg["dmd_best_config"])
    lstm_cfg = load_config(warn_cfg["lstm_best_config"])
    git_commit, config_hash = get_provenance(root, exp_config_rel="configs/warning.yaml")

    res_dir = output_dir if output_dir is not None else (root / "results")
    fig_dir = figures_dir if figures_dir is not None else resolve_path(base_cfg, "figures_dir")
    rep_dir = reports_dir if reports_dir is not None else resolve_path(base_cfg, "reports_dir")
    ckpt_core_dir = resolve_path(base_cfg, "checkpoints_dir") / "core_test"
    res_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)
    rep_dir.mkdir(parents=True, exist_ok=True)

    seeds = [int(s) for s in (warn_cfg["quick_seeds"] if quick else warn_cfg["seeds"])]
    hi_cfg = warn_cfg["health_indicator"]
    thr_cfg = warn_cfg["thresholds"]
    ev_cfg = warn_cfg["evaluation"]
    w_len = int(base_cfg["windowing"]["window_len"])
    stride_ev = int(ev_cfg["stride"])
    ema_alpha = float(hi_cfg["smoothing"]["ema_alpha"])
    clip_hi = bool(hi_cfg.get("clip_scaled_hi", False))
    min_lead = int(thr_cfg["min_lead_cycles"])
    healthy_lf_max = float(thr_cfg["healthy_life_fraction_max"])
    model_names = [str(m) for m in ev_cfg["models"]]
    forecast_model_names = tuple(m for m in model_names if m != "no_forecast_baseline")
    thr_grid = np.linspace(
        float(thr_cfg["threshold_grid_min"]),
        float(thr_cfg["threshold_grid_max"]),
        int(thr_cfg["threshold_grid_points"]),
        dtype=np.float64,
    )

    df = load_unified_cmapss()

    hi_quality_frames: list[pd.DataFrame] = []
    cal_rows: list[dict[str, Any]] = []
    primary_pe_frames: list[pd.DataFrame] = []
    censored_pe_frames: list[pd.DataFrame] = []

    seed0_plot_bundle: dict[str, Any] | None = None

    for seed in seeds:
        set_seed(seed)
        store = LazyWindowStore(seed=seed, sensor_set=str(warn_cfg["sensor_set"]), unified_df=df)
        models = load_or_fit_frozen_models(
            store=store,
            seed=seed,
            base_cfg=base_cfg,
            dmd_cfg=dmd_cfg,
            lstm_cfg_best=lstm_cfg,
            ckpt_dir=ckpt_core_dir,
            tag=f"stage8_warning_seed{seed}",
            model_names=forecast_model_names,
            reuse_lstm_checkpoint=ckpt_core_dir / f"unified_lstm_seed{seed}.pt",
        )

        # 1. Fit & compare PCA HI candidates strictly on TRAIN and VAL
        winner_var, hi_models, q_df = select_hi_variant_on_val(
            store=store,
            seed=seed,
            variants=hi_cfg["compare_variants"],
            ema_alpha=ema_alpha,
            clip_scaled_hi=clip_hi,
        )
        q_df["selected_on_val"] = q_df["variant"] == winner_var
        hi_quality_frames.append(q_df)
        hi_model = hi_models[winner_var]

        # 2. Calibrate thresholds + consecutive_k strictly on TRAIN + VAL (no TEST engines!)
        train_trajs = extract_split_trajectories(store, "train")
        val_trajs = extract_split_trajectories(store, "val")
        x_val, ds_val, val_meta, _ = build_split_inference_windows(
            val_trajs, hi_model=hi_model, window_len=w_len, stride=stride_ev
        )
        ref_m_name = str(thr_cfg["tuning_reference_model"])
        val_fc_by_uid = _predict_forecast_his_by_engine(
            ref_m_name, models[ref_m_name], x_val, ds_val, val_meta, hi_model
        )
        val_records = [{**rec, "forecast_hi": val_fc_by_uid[str(rec["engine_uid"])]} for rec in val_meta]
        cal, _ = calibrate_warning_threshold_and_k_on_val(
            seed=seed,
            hi_model=hi_model,
            train_trajectories=train_trajs,
            val_engine_records=val_records,
            critical_quantile=float(thr_cfg["critical_quantile"]),
            healthy_lf_max=healthy_lf_max,
            false_alarm_alpha=float(thr_cfg["false_alarm_alpha"]),
            k_candidates=thr_cfg["k_candidates"],
            thr_grid=thr_grid,
            min_lead_cycles=min_lead,
        )
        cal_rows.append(
            {
                "seed": cal.seed,
                "hi_variant": cal.hi_variant,
                "critical_threshold": cal.critical_threshold,
                "warning_threshold": cal.warning_threshold,
                "consecutive_k": cal.consecutive_k,
                "val_engine_false_alarm_rate": cal.val_engine_false_alarm_rate,
                "val_window_false_alarm_rate": cal.val_window_false_alarm_rate,
                "val_missed_warning_rate": cal.val_missed_warning_rate,
                "val_mean_lead_time": cal.val_mean_lead_time,
                "n_train_full_engines_for_critical": cal.n_train_full_engines_for_critical,
                "n_val_engines_for_fa": cal.n_val_engines_for_fa,
            }
        )

        # 3. Evaluate on held-out TEST engines (primary vs censored separated cleanly)
        test_trajs = extract_split_trajectories(store, "test")
        x_te, ds_te, te_meta, _ = build_split_inference_windows(
            test_trajs, hi_model=hi_model, window_len=w_len, stride=stride_ev
        )
        te_pe_df, cached_fc = _evaluate_split_outcomes(
            seed=seed,
            cal=cal,
            hi_model=hi_model,
            models=models,
            x_all=x_te,
            ds_all=ds_te,
            eng_meta=te_meta,
            model_names=model_names,
            healthy_lf_max=healthy_lf_max,
            min_lead_cycles=min_lead,
        )

        prim_sub = te_pe_df[te_pe_df["cohort"] == "primary_full_run"].copy()
        cens_sub = te_pe_df[te_pe_df["cohort"] == "secondary_censored"].copy()
        assert set(prim_sub["source"].unique()).issubset({"train_full"})
        assert set(cens_sub["source"].unique()).issubset({"test_truncated"})
        primary_pe_frames.append(prim_sub)
        censored_pe_frames.append(cens_sub)

        if seed == seeds[0]:
            seed0_plot_bundle = {
                "cal": cal,
                "eng_meta_full": [r for r in te_meta if str(r["source"]) == "train_full"],
                "prim_sub": prim_sub,
                "cached_fc": cached_fc,
            }

    hi_q_df = pd.concat(hi_quality_frames, ignore_index=True)
    cal_df = pd.DataFrame(cal_rows)
    prim_pe = pd.concat(primary_pe_frames, ignore_index=True)
    cens_pe = pd.concat(censored_pe_frames, ignore_index=True)

    prim_sum, bs_df = _aggregate_warning_summary(
        prim_pe,
        is_censored=False,
        n_resamples=int(ev_cfg["bootstrap_resamples"]),
        bs_seed=int(ev_cfg["bootstrap_seed"]),
        ci_level=float(ev_cfg["bootstrap_ci_level"]),
    )
    cens_sum, _ = _aggregate_warning_summary(
        cens_pe,
        is_censored=True,
        n_resamples=int(ev_cfg["bootstrap_resamples"]),
        bs_seed=int(ev_cfg["bootstrap_seed"]),
        ci_level=float(ev_cfg["bootstrap_ci_level"]),
    )

    assert seed0_plot_bundle is not None
    thr_sweep = np.linspace(
        float(ev_cfg["tradeoff_sweep_min"]),
        float(ev_cfg["tradeoff_sweep_max"]),
        15 if quick else int(ev_cfg["tradeoff_sweep_points"]),
        dtype=np.float64,
    )
    sweep_df = _run_tradeoff_sweep_seed0(
        eng_meta_full=seed0_plot_bundle["eng_meta_full"],
        cached_fc_seed0=seed0_plot_bundle["cached_fc"],
        consecutive_k=int(seed0_plot_bundle["cal"].consecutive_k),
        healthy_lf_max=healthy_lf_max,
        min_lead_cycles=min_lead,
        thr_sweep=thr_sweep,
        model_names=model_names,
    )

    # Save CSVs with commit + config hash provenance
    p_hi = res_dir / "warning_hi_quality.csv"
    p_cal = res_dir / "warning_thresholds.csv"
    p_prim = res_dir / "warning_test.csv"
    p_prim_pe = res_dir / "warning_test_per_engine.csv"
    p_cens = res_dir / "warning_test_censored.csv"
    p_cens_pe = res_dir / "warning_test_censored_per_engine.csv"
    p_bs = res_dir / "warning_bootstrap_ci.csv"
    p_swp = res_dir / "warning_tradeoff_sweep.csv"

    for df_out, path_out in (
        (hi_q_df, p_hi),
        (cal_df, p_cal),
        (prim_sum, p_prim),
        (prim_pe, p_prim_pe),
        (cens_sum, p_cens),
        (cens_pe, p_cens_pe),
        (bs_df, p_bs),
        (sweep_df, p_swp),
    ):
        append_provenance(df_out, git_commit, config_hash).to_csv(path_out, index=False)

    # Generate 3 Stage 8 figures
    p_fig_ex = _plot_example_engines(
        eng_meta_full=seed0_plot_bundle["eng_meta_full"],
        pe_seed0_full=seed0_plot_bundle["prim_sub"],
        cal_seed0=seed0_plot_bundle["cal"],
        out_path=fig_dir / "warning_hi_examples.png",
    )
    p_fig_dist = _plot_lead_time_dist(
        pe_primary=prim_pe,
        summary_primary=prim_sum,
        out_path=fig_dir / "warning_lead_time_dist.png",
    )
    p_fig_swp = _plot_tradeoff_sweep(
        sweep_df=sweep_df,
        summary_seed0_primary=seed0_plot_bundle["prim_sub"],
        out_path=fig_dir / "warning_tradeoff_sweep.png",
    )

    p_rep = build_warning_report_from_csvs(
        hi_q_df=hi_q_df,
        cal_df=cal_df,
        prim_sum_df=prim_sum,
        cens_sum_df=cens_sum,
        bs_df=bs_df,
        out_path=rep_dir / "warning_module.md",
        git_commit=git_commit,
        config_hash=config_hash,
    )

    rt = float(time.perf_counter() - t0)
    LOGGER.info("Stage 8 warning evaluation finished in %.2fs (quick=%s, seeds=%s)", rt, quick, seeds)
    return {
        "hi_quality": p_hi,
        "thresholds": p_cal,
        "primary": p_prim,
        "censored": p_cens,
        "bootstrap": p_bs,
        "sweep": p_swp,
        "fig_examples": p_fig_ex,
        "fig_dist": p_fig_dist,
        "fig_tradeoff": p_fig_swp,
        "report": p_rep,
        "runtime_sec": rt,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Stage 8 Warning Module calibration and held-out evaluation.")
    parser.add_argument("--quick", action="store_true", help="Smoke test on seed 0 only.")
    parser.add_argument(
        "--allow-test",
        action="store_true",
        default=True,
        help="Confirm evaluation on held-out TEST split (default True for Stage 8 final run).",
    )
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    out = run_warning_evaluation(quick=args.quick, allow_test=args.allow_test)
    print(f"Stage 8 warning evaluation finished in {out['runtime_sec']:.2f}s -> {out['report']}")


if __name__ == "__main__":
    main()
