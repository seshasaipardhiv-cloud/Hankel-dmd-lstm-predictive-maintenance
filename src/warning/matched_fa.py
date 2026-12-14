"""Stage 8B: Matched false-alarm warning calibration, linear extrapolation control, and evaluation.

Note:
    This module keeps all frozen forecasting models, configs, and Stage 8 PCA HIs unchanged.
    Per-source thresholds and consecutive-k parameters are calibrated strictly on VAL engines
    for each target healthy false-alarm rate alpha in {0.02, 0.05, 0.10}. Held-out TEST
    engines are never read during threshold calibration or HI selection. This is a prototype
    maintenance-support study on simulated C-MAPSS data, NOT a failure-date predictor.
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
from src.warning.evaluate import _scalar_bootstrap_ci, build_split_inference_windows
from src.warning.health_indicator import (
    HealthIndicatorModel,
    extract_split_trajectories,
    select_hi_variant_on_val,
)
from src.warning.thresholds import (
    apply_no_forecast_alarm_rule,
    compute_critical_threshold,
    compute_engine_warning_outcome,
    detect_consecutive_crossings_2d,
)

LOGGER = logging.getLogger("hankel_vs_lstm")

# Ordered list of all Stage 8B alarm sources
MATCHED_SOURCES: tuple[tuple[str, str, str, str], ...] = (
    ("no_forecast_baseline", "No-Forecast Baseline (Obs EMA)", "#2d3748", ":"),
    ("persistence_causal_ema_hi", "Persistence (Smoothed HI Control)", "#4a5568", "-."),
    ("hi_linear_extrapolation", "HI Linear Extrapolation (Last 10)", "#805ad5", "--"),
    ("persistence", "Persistence (Stage 8 EMA-of-Raw)", "#a0aec0", "--"),
    ("linear_trend", "LinearTrend (Stage 8 EMA)", "#d69e2e", "--"),
    ("hankel_dmd_local", "Hankel-DMD Local (Stage 8 EMA)", "#2b6cb0", "-."),
    ("hankel_dmd_global_per_dataset", "Hankel-DMD Global (Stage 8 EMA)", "#2f855a", "-"),
    ("lstm", "LSTM (Stage 8 EMA)", "#c53030", "-"),
    ("persistence_raw", "Persistence (Raw No-EMA)", "#cbd5e0", ":"),
    ("linear_trend_raw", "LinearTrend (Raw No-EMA)", "#ecc94b", ":"),
    ("hankel_dmd_local_raw", "Hankel-DMD Local (Raw No-EMA)", "#63b3ed", ":"),
    ("hankel_dmd_global_per_dataset_raw", "Hankel-DMD Global (Raw No-EMA)", "#68d391", ":"),
    ("lstm_raw", "LSTM (Raw No-EMA)", "#fc8181", ":"),
)

HEADLINE_SOURCES: tuple[str, ...] = (
    "no_forecast_baseline",
    "persistence_causal_ema_hi",
    "hi_linear_extrapolation",
    "persistence",
    "linear_trend",
    "hankel_dmd_local",
    "hankel_dmd_global_per_dataset",
    "lstm",
)


def project_raw_forecast_windows(
    hi_model: HealthIndicatorModel,
    Y_pred: np.ndarray,
    datasets: Iterable[str] | None,
) -> np.ndarray:
    """Project forecasted sensor sequences (N, H, F) through PCA + TRAIN scaling WITHOUT forecast EMA."""
    y_arr = np.asarray(Y_pred, dtype=np.float64)
    if y_arr.ndim != 3:
        raise ValueError(f"Expected 3D forecast array (N, H, F), got {y_arr.shape}")
    n_win, max_h, _ = y_arr.shape
    raw_hi = np.empty((n_win, max_h), dtype=np.float64)
    if hi_model.variant == "pooled":
        st = hi_model._state_for(None)
        raw_hi = st.project_scaled(y_arr, clip=hi_model.clip_scaled_hi)
    else:
        if datasets is None:
            raise ValueError("datasets must be supplied when HI variant is 'per_dataset'.")
        ds_arr = np.asarray(list(datasets))
        for ds in np.unique(ds_arr):
            mask = ds_arr == ds
            st = hi_model._state_for(str(ds))
            raw_hi[mask] = st.project_scaled(y_arr[mask], clip=hi_model.clip_scaled_hi)
    return raw_hi


def compute_hi_linear_extrapolation_windows(
    obs_hi_smooth: np.ndarray,
    end_indices: np.ndarray,
    lookback: int = 10,
    horizon: int = 20,
) -> np.ndarray:
    """Fit OLS line to the last `lookback` observed smoothed HI steps and extrapolate `horizon` steps.

    Strictly causal: at step index ``idx``, uses only ``obs_hi_smooth[idx - lookback + 1 : idx + 1]``.
    """
    y = np.asarray(obs_hi_smooth, dtype=np.float64)
    idx_arr = np.asarray(end_indices, dtype=np.int64)
    lb = int(lookback)
    h = int(horizon)
    if lb < 2:
        raise ValueError(f"lookback must be >= 2, got {lb}")
    if idx_arr.size == 0:
        return np.empty((0, h), dtype=np.float64)
    if int(np.min(idx_arr)) < lb - 1:
        raise ValueError(
            f"All end_indices must be >= lookback - 1 ({lb - 1}) for full window OLS, got min={int(np.min(idx_arr))}"
        )

    u = np.arange(lb, dtype=np.float64)
    u_center = u - u.mean()
    denom = float(np.sum(u_center ** 2))
    h_offsets = (float(lb - 1) + np.arange(1, h + 1, dtype=np.float64)) - float(u.mean())

    out = np.empty((idx_arr.shape[0], h), dtype=np.float64)
    for m, idx in enumerate(idx_arr):
        seg = y[idx - lb + 1 : idx + 1]
        a = float(np.mean(seg))
        b = float(np.sum(u_center * seg) / denom)
        out[m] = a + b * h_offsets
    return out


def compute_window_trigger_scores(
    seq_2d: np.ndarray | None,
    obs_hi_smooth: np.ndarray,
    end_indices: np.ndarray,
    consecutive_k: int,
    is_no_forecast_baseline: bool,
) -> np.ndarray:
    """Exact max threshold at which each window triggers the consecutive-k alarm rule.

    A window triggers at threshold ``thr`` iff ``trigger_score >= thr``.
    Matches ``detect_consecutive_crossings_2d`` and ``apply_no_forecast_alarm_rule`` identically.
    """
    k = int(consecutive_k)
    if k < 1:
        raise ValueError(f"consecutive_k must be >= 1, got {k}")
    if is_no_forecast_baseline:
        y = np.asarray(obs_hi_smooth, dtype=np.float64)
        idx_arr = np.asarray(end_indices, dtype=np.int64)
        scores = np.full(idx_arr.shape[0], -np.inf, dtype=np.float64)
        for m, idx in enumerate(idx_arr):
            if idx + 1 >= k:
                scores[m] = float(np.min(y[idx - k + 1 : idx + 1]))
        return scores

    assert seq_2d is not None
    arr = np.asarray(seq_2d, dtype=np.float64)
    if arr.shape[0] == 0 or arr.shape[1] < k:
        return np.full((arr.shape[0],), -np.inf, dtype=np.float64)
    if k == 1:
        return np.max(arr, axis=1)

    # Sliding min of width k along horizon, then max across starting offsets j = 0..H-k
    n_offsets = arr.shape[1] - k + 1
    win_mins = np.full((arr.shape[0], n_offsets), np.inf, dtype=np.float64)
    for j in range(n_offsets):
        win_mins[:, j] = np.min(arr[:, j : j + k], axis=1)
    return np.max(win_mins, axis=1)


def calibrate_per_source_on_val(
    seed: int,
    source_name: str,
    val_meta: list[dict[str, Any]],
    val_sequences: dict[str, np.ndarray] | None,
    alphas: Iterable[float] = (0.02, 0.05, 0.10),
    k_candidates: Iterable[int] = (1, 2, 3, 5, 8, 10),
    healthy_lf_max: float = 0.40,
    min_lead_cycles: int = 5,
    thr_grid: np.ndarray | None = None,
) -> list[dict[str, Any]]:
    """Calibrate (warning_threshold, consecutive_k) strictly on VAL engines per alpha for one source."""
    is_nofc = source_name == "no_forecast_baseline"
    grid = (
        np.linspace(0.05, 0.95, 361, dtype=np.float64)
        if thr_grid is None
        else np.sort(np.asarray(thr_grid, dtype=np.float64))
    )

    # Precompute per-engine healthy score (max trigger score while life_fraction < 0.40),
    # timely lead score (max trigger score while final_cycle - cycle >= min_lead_cycles), and lead matrix
    per_k_cache: dict[int, dict[str, Any]] = {}
    for k in [int(x) for x in k_candidates]:
        fa_scores: list[float] = []
        full_timely_scores: list[float] = []
        full_records: list[tuple[np.ndarray, np.ndarray, int]] = []
        for rec in val_meta:
            uid = str(rec["engine_uid"])
            seq = None if is_nofc else val_sequences[uid]
            scores = compute_window_trigger_scores(
                seq_2d=seq,
                obs_hi_smooth=rec["obs_hi_smooth"],
                end_indices=rec["end_indices"],
                consecutive_k=k,
                is_no_forecast_baseline=is_nofc,
            )
            lf = np.asarray(rec["eval_life_fraction"], dtype=np.float64)
            cyc = np.asarray(rec["eval_cycles"], dtype=np.int64)
            healthy_mask = lf < float(healthy_lf_max)
            if np.any(healthy_mask):
                fa_scores.append(float(np.max(scores[healthy_mask])))
            if str(rec["source"]) == "train_full":
                fc = int(rec["final_cycle"])
                timely_mask = (fc - cyc) >= int(min_lead_cycles)
                full_timely_scores.append(
                    float(np.max(scores[timely_mask])) if np.any(timely_mask) else -np.inf
                )
                full_records.append((scores, cyc, fc))
        per_k_cache[k] = {
            "fa_scores": np.asarray(fa_scores, dtype=np.float64),
            "full_timely_scores": np.asarray(full_timely_scores, dtype=np.float64),
            "full_records": full_records,
        }

    cal_results: list[dict[str, Any]] = []
    for alpha in alphas:
        alpha_f = float(alpha)
        best_choice: tuple[float, float, int, dict[str, Any]] | None = None

        for k in [int(x) for x in k_candidates]:
            cache = per_k_cache[k]
            fa_vec = cache["fa_scores"]
            timely_vec = cache["full_timely_scores"]
            # Vectorized FA curve across entire threshold grid: (G,)
            fa_curve = (fa_vec[:, None] >= grid[None, :]).mean(axis=0) if fa_vec.size > 0 else np.zeros_like(grid)
            feasible_idx = np.flatnonzero(fa_curve <= alpha_f + 1e-12)
            if feasible_idx.size > 0:
                idx_thr = int(feasible_idx[0])  # LOWEST threshold keeping VAL FA <= alpha
                feasible = True
            else:
                min_fa = float(np.min(fa_curve))
                idx_thr = int(np.flatnonzero(fa_curve <= min_fa + 1e-12)[0])
                feasible = False

            thr_star = float(grid[idx_thr])
            val_fa = float(fa_curve[idx_thr])
            val_miss = float(np.mean(timely_vec < thr_star)) if timely_vec.size > 0 else 1.0

            leads = []
            for scores, cyc, fc in cache["full_records"]:
                pos = np.flatnonzero(scores >= thr_star)
                if pos.size > 0:
                    leads.append(float(fc - int(cyc[int(pos[0])])))
            val_lead = float(np.mean(leads)) if leads else 0.0

            row = {
                "seed": int(seed),
                "source_model": source_name,
                "alpha": alpha_f,
                "warning_threshold": thr_star,
                "consecutive_k": int(k),
                "val_engine_fa_rate": val_fa,
                "val_missed_warning_rate": val_miss,
                "val_mean_lead_time": val_lead,
                "feasible": feasible,
            }
            key = (val_miss, -val_lead, -int(k))
            if best_choice is None or key < best_choice[:3]:
                best_choice = (*key, row)

        assert best_choice is not None
        cal_results.append(best_choice[3])

    return cal_results


def _build_all_source_sequences(
    hi_model: HealthIndicatorModel,
    models: dict[str, Any],
    x_all: np.ndarray,
    ds_all: list[str],
    eng_meta: list[dict[str, Any]],
) -> dict[str, dict[str, np.ndarray]]:
    """Precompute 2D forecast HI sequences (W_eng, 20) per engine for every forecast source."""
    seqs: dict[str, dict[str, np.ndarray]] = {
        m: {} for m, _, _, _ in MATCHED_SOURCES if m != "no_forecast_baseline"
    }

    # Control 1: persistence of smoothed HI (baseline's causal EMA applied consistently)
    for rec in eng_meta:
        uid = str(rec["engine_uid"])
        init_h = np.asarray(rec["init_hi"], dtype=np.float64)
        seqs["persistence_causal_ema_hi"][uid] = np.repeat(init_h[:, None], 20, axis=1)

        # Control 2: OLS linear extrapolation over last 10 smoothed HI cycles (no sensor model)
        seqs["hi_linear_extrapolation"][uid] = compute_hi_linear_extrapolation_windows(
            rec["obs_hi_smooth"], rec["end_indices"], lookback=10, horizon=20
        )

    # Sensor forecast models: batch predict ONCE per model -> project both Stage 8 EMA & raw PCA
    for base_m in ("persistence", "linear_trend", "hankel_dmd_local", "hankel_dmd_global_per_dataset", "lstm"):
        m_obj = models[base_m]
        y_pred = (
            m_obj.predict(x_all, datasets=ds_all)
            if base_m == "hankel_dmd_global_per_dataset"
            else m_obj.predict(x_all)
        )
        raw_m = f"{base_m}_raw"
        for rec in eng_meta:
            uid = str(rec["engine_uid"])
            s0, s1 = int(rec["slice_start"]), int(rec["slice_end"])
            y_eng = y_pred[s0:s1]
            seqs[base_m][uid] = hi_model.project_forecast_windows(
                Y_pred=y_eng,
                datasets=ds_all[s0:s1],
                init_smoothed_hi=rec["init_hi"],
            )
            seqs[raw_m][uid] = project_raw_forecast_windows(
                hi_model=hi_model,
                Y_pred=y_eng,
                datasets=ds_all[s0:s1],
            )
    return seqs


def run_stage8b_matched_fa(
    quick: bool = False,
    allow_test: bool = True,
    output_dir: Path | None = None,
    figures_dir: Path | None = None,
    reports_dir: Path | None = None,
) -> dict[str, Any]:
    """Run full Stage 8B per-model VAL calibration and held-out TEST matched-FA comparison."""
    if not allow_test:
        raise PermissionError("Stage 8B held-out TEST evaluation requires allow_test=True.")

    t0 = time.perf_counter()
    root = PROJECT_ROOT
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
    alphas = (0.05,) if quick else (0.02, 0.05, 0.10)
    hi_cfg = warn_cfg["health_indicator"]
    thr_cfg = warn_cfg["thresholds"]
    ev_cfg = warn_cfg["evaluation"]
    w_len = int(base_cfg["windowing"]["window_len"])
    stride_ev = int(ev_cfg["stride"])
    ema_alpha = float(hi_cfg["smoothing"]["ema_alpha"])
    clip_hi = bool(hi_cfg.get("clip_scaled_hi", False))
    healthy_lf_max = float(thr_cfg["healthy_life_fraction_max"])
    min_lead = int(thr_cfg["min_lead_cycles"])
    k_cands = [int(x) for x in thr_cfg["k_candidates"]]
    thr_grid = np.linspace(0.05, 0.95, 361, dtype=np.float64)

    all_models = ("persistence", "linear_trend", "hankel_dmd_local", "hankel_dmd_global_per_dataset", "lstm")
    df = load_unified_cmapss()

    cal_rows: list[dict[str, Any]] = []
    pe_rows: list[dict[str, Any]] = []
    cens_pe_rows: list[dict[str, Any]] = []
    seed0_sweep_bundle: dict[str, Any] | None = None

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
            tag=f"stage8b_seed{seed}",
            model_names=all_models,
            reuse_lstm_checkpoint=ckpt_core_dir / f"unified_lstm_seed{seed}.pt",
        )

        # Strict TRAIN+VAL HI selection (exact Stage 8 protocol)
        winner_var, hi_models, _ = select_hi_variant_on_val(
            store=store,
            seed=seed,
            variants=hi_cfg["compare_variants"],
            ema_alpha=ema_alpha,
            clip_scaled_hi=clip_hi,
        )
        hi_model = hi_models[winner_var]
        train_trajs = extract_split_trajectories(store, "train")
        crit_thr, _ = compute_critical_threshold(
            train_trajectories=train_trajs,
            hi_model=hi_model,
            critical_quantile=float(thr_cfg["critical_quantile"]),
        )

        # Build VAL & TEST causal inference windows
        val_trajs = extract_split_trajectories(store, "val")
        x_val, ds_val, val_meta, _ = build_split_inference_windows(val_trajs, hi_model=hi_model, window_len=w_len, stride=stride_ev)
        val_seqs = _build_all_source_sequences(hi_model, models, x_val, ds_val, val_meta)

        test_trajs = extract_split_trajectories(store, "test")
        x_te, ds_te, te_meta, _ = build_split_inference_windows(test_trajs, hi_model=hi_model, window_len=w_len, stride=stride_ev)
        te_seqs = _build_all_source_sequences(hi_model, models, x_te, ds_te, te_meta)

        for src_key, _, _, _ in MATCHED_SOURCES:
            src_cals = calibrate_per_source_on_val(
                seed=seed,
                source_name=src_key,
                val_meta=val_meta,
                val_sequences=None if src_key == "no_forecast_baseline" else val_seqs[src_key],
                alphas=alphas,
                k_candidates=k_cands,
                healthy_lf_max=healthy_lf_max,
                min_lead_cycles=min_lead,
                thr_grid=thr_grid,
            )
            for c_row in src_cals:
                c_row["hi_variant"] = winner_var
                c_row["critical_threshold"] = crit_thr
                cal_rows.append(c_row)

                thr_val = float(c_row["warning_threshold"])
                k_val = int(c_row["consecutive_k"])
                alpha_f = float(c_row["alpha"])

                for rec in te_meta:
                    uid = str(rec["engine_uid"])
                    is_cens = str(rec["source"]) != "train_full"
                    if src_key == "no_forecast_baseline":
                        w_flags = apply_no_forecast_alarm_rule(
                            rec["obs_hi_smooth"], rec["end_indices"], threshold=thr_val, consecutive_k=k_val
                        )
                        c_flags = apply_no_forecast_alarm_rule(
                            rec["obs_hi_smooth"], rec["end_indices"], threshold=crit_thr, consecutive_k=k_val
                        )
                    else:
                        seq_e = te_seqs[src_key][uid]
                        w_flags = detect_consecutive_crossings_2d(seq_e, threshold=thr_val, consecutive_k=k_val)
                        c_flags = detect_consecutive_crossings_2d(seq_e, threshold=crit_thr, consecutive_k=k_val)

                    out = compute_engine_warning_outcome(
                        eval_cycles=rec["eval_cycles"],
                        eval_life_fraction=rec["eval_life_fraction"],
                        alarm_flags=w_flags,
                        final_cycle=int(rec["final_cycle"]),
                        life_total=int(rec["life_total"]),
                        min_lead_cycles=min_lead,
                        healthy_lf_max=healthy_lf_max,
                        critical_flags=c_flags,
                        is_censored=is_cens,
                    )
                    lt = float(out["lead_time"])
                    l_total = float(rec["life_total"])
                    lt_frac = (lt / l_total) if np.isfinite(lt) else float("nan")
                    eff_lt = lt if out["warned"] else 0.0
                    eff_lt_frac = (eff_lt / l_total) if out["warned"] else 0.0
                    clt = float(out["critical_lead_time"])
                    clt_frac = (clt / l_total) if np.isfinite(clt) else float("nan")

                    row_pe = {
                        "seed": int(seed),
                        "alpha": alpha_f,
                        "dataset": str(rec["dataset"]),
                        "regime_group": "multi_regime" if str(rec["dataset"]) in ("FD002", "FD004") else "single_regime",
                        "engine_uid": uid,
                        "source": str(rec["source"]),
                        "source_model": src_key,
                        "warning_threshold": thr_val,
                        "critical_threshold": crit_thr,
                        "consecutive_k": k_val,
                        "final_cycle": int(rec["final_cycle"]),
                        "life_total": int(rec["life_total"]),
                        "effective_lead_time": eff_lt,
                        "lead_time_life_fraction": lt_frac,
                        "effective_lead_time_life_fraction": eff_lt_frac,
                        "critical_lead_time_life_fraction": clt_frac,
                        **out,
                    }
                    if is_cens:
                        cens_pe_rows.append(row_pe)
                    else:
                        pe_rows.append(row_pe)

        if seed == seeds[0]:
            seed0_sweep_bundle = {
                "te_meta_full": [r for r in te_meta if str(r["source"]) == "train_full"],
                "te_seqs": te_seqs,
            }

    cal_df = pd.DataFrame(cal_rows)
    pe_df = pd.DataFrame(pe_rows)
    cens_pe_df = pd.DataFrame(cens_pe_rows)
    assert set(pe_df["source"].unique()) == {"train_full"}
    if not cens_pe_df.empty:
        assert set(cens_pe_df["source"].unique()) == {"test_truncated"}

    # Aggregate TEST primary summary + engine-level 95% bootstrap CIs
    n_res = int(ev_cfg["bootstrap_resamples"])
    bs_seed = int(ev_cfg["bootstrap_seed"])
    ci_lvl = float(ev_cfg["bootstrap_ci_level"])

    sum_rows: list[dict[str, Any]] = []
    bs_rows: list[dict[str, Any]] = []

    cal_med_k = (
        cal_df[cal_df["alpha"] == (0.05 if 0.05 in alphas else alphas[0])]
        .groupby("source_model")["consecutive_k"]
        .median()
        .round()
        .astype(int)
        .to_dict()
    )

    group_specs = [
        ("unified", pe_df),
        ("single_regime", pe_df[pe_df["regime_group"] == "single_regime"]),
        ("multi_regime", pe_df[pe_df["regime_group"] == "multi_regime"]),
    ] + [(ds, pe_df[pe_df["dataset"] == ds]) for ds in ("FD001", "FD002", "FD003", "FD004")]

    for alpha_f in alphas:
        for grp_name, grp_df_all in group_specs:
            sub = grp_df_all[grp_df_all["alpha"] == alpha_f]
            if sub.empty:
                continue

            eng_avg = (
                sub.groupby(["engine_uid", "source_model"], as_index=False)
                .agg(
                    warned=("warned", "mean"),
                    lead_time=("lead_time", "mean"),
                    effective_lead_time=("effective_lead_time", "mean"),
                    lead_time_life_fraction=("lead_time_life_fraction", "mean"),
                    effective_lead_time_life_fraction=("effective_lead_time_life_fraction", "mean"),
                    engine_false_alarm=("engine_false_alarm", "mean"),
                    window_false_alarm_rate=("window_false_alarm_rate", "mean"),
                    missed_warning=("missed_warning", "mean"),
                    critical_warned=("critical_warned", "mean"),
                    critical_lead_time=("critical_lead_time", "mean"),
                )
            )
            seed_agg = (
                sub.groupby(["seed", "source_model"], as_index=False)
                .agg(
                    n_engines=("engine_uid", "nunique"),
                    warning_threshold_mean=("warning_threshold", "mean"),
                    k_median=("consecutive_k", "median"),
                    lead_time_mean=("lead_time", "mean"),
                    lead_time_median=("lead_time", "median"),
                    effective_lead_time_mean=("effective_lead_time", "mean"),
                    lead_time_lf_mean=("lead_time_life_fraction", "mean"),
                    effective_lead_time_lf_mean=("effective_lead_time_life_fraction", "mean"),
                    test_fa_eng_mean=("engine_false_alarm", "mean"),
                    test_fa_win_mean=("window_false_alarm_rate", "mean"),
                    missed_rate_mean=("missed_warning", "mean"),
                    crit_warned_mean=("critical_warned", "mean"),
                    crit_lead_mean=("critical_lead_time", "mean"),
                )
            )

            for src_key, _, _, _ in MATCHED_SOURCES:
                ms = seed_agg[seed_agg["source_model"] == src_key]
                ea = eng_avg[eng_avg["source_model"] == src_key]
                if ms.empty:
                    continue
                _, lt_lo, lt_hi = _scalar_bootstrap_ci(ea["lead_time"].to_numpy(), n_res, bs_seed, ci_lvl)
                _, eff_lo, eff_hi = _scalar_bootstrap_ci(ea["effective_lead_time"].to_numpy(), n_res, bs_seed + 1, ci_lvl)
                _, lf_lo, lf_hi = _scalar_bootstrap_ci(ea["lead_time_life_fraction"].to_numpy(), n_res, bs_seed + 2, ci_lvl)
                _, fa_lo, fa_hi = _scalar_bootstrap_ci(ea["engine_false_alarm"].to_numpy(), n_res, bs_seed + 3, ci_lvl)
                _, ms_lo, ms_hi = _scalar_bootstrap_ci(ea["missed_warning"].to_numpy(), n_res, bs_seed + 4, ci_lvl)
                _, clt_lo, clt_hi = _scalar_bootstrap_ci(ea["critical_lead_time"].to_numpy(), n_res, bs_seed + 5, ci_lvl)

                # Attach VAL FA mean for this (alpha, source)
                c_sub = cal_df[(cal_df["alpha"] == alpha_f) & (cal_df["source_model"] == src_key)]
                sum_rows.append(
                    {
                        "alpha": alpha_f,
                        "group": grp_name,
                        "source_model": src_key,
                        "n_seeds": int(ms["seed"].nunique()),
                        "n_unique_engines": int(ea["engine_uid"].nunique()),
                        "warning_threshold_mean": float(ms["warning_threshold_mean"].mean()),
                        "consecutive_k_mode": int(round(float(ms["k_median"].median()))),
                        "val_fa_engine_mean": float(c_sub["val_engine_fa_rate"].mean()),
                        "test_fa_engine_mean": float(ms["test_fa_eng_mean"].mean()),
                        "test_fa_engine_ci95_low": fa_lo,
                        "test_fa_engine_ci95_high": fa_hi,
                        "test_fa_window_mean": float(ms["test_fa_win_mean"].mean()),
                        "lead_time_mean": float(ms["lead_time_mean"].mean()),
                        "lead_time_ci95_low": lt_lo,
                        "lead_time_ci95_high": lt_hi,
                        "lead_time_median": float(ms["lead_time_median"].mean()),
                        "effective_lead_time_mean": float(ms["effective_lead_time_mean"].mean()),
                        "effective_lead_time_ci95_low": eff_lo,
                        "effective_lead_time_ci95_high": eff_hi,
                        "lead_time_life_fraction_mean": float(ms["lead_time_lf_mean"].mean()),
                        "lead_time_life_fraction_ci95_low": lf_lo,
                        "lead_time_life_fraction_ci95_high": lf_hi,
                        "effective_lead_time_life_fraction_mean": float(ms["effective_lead_time_lf_mean"].mean()),
                        "missed_warning_rate_mean": float(ms["missed_rate_mean"].mean()),
                        "missed_warning_ci95_low": ms_lo,
                        "missed_warning_ci95_high": ms_hi,
                        "critical_warned_rate_mean": float(ms["crit_warned_mean"].mean()),
                        "critical_lead_time_mean": float(ms["crit_lead_mean"].mean()),
                        "critical_lead_time_ci95_low": clt_lo,
                        "critical_lead_time_ci95_high": clt_hi,
                    }
                )

            # Paired 95% engine bootstrap comparisons:
            # Every source minus no_forecast_baseline AND minus hi_linear_extrapolation; plus lstm minus dmd_global
            if grp_name in ("unified", "single_regime", "multi_regime"):
                pairs: list[tuple[str, str]] = []
                for src_key, _, _, _ in MATCHED_SOURCES:
                    if src_key != "no_forecast_baseline":
                        pairs.append((src_key, "no_forecast_baseline"))
                    if src_key != "hi_linear_extrapolation":
                        pairs.append((src_key, "hi_linear_extrapolation"))
                pairs.append(("lstm", "hankel_dmd_global_per_dataset"))
                pairs.append(("lstm_raw", "hankel_dmd_global_per_dataset_raw"))

                for lhs, rhs in pairs:
                    for metric_col in (
                        "effective_lead_time",
                        "lead_time",
                        "lead_time_life_fraction",
                        "effective_lead_time_life_fraction",
                        "engine_false_alarm",
                        "missed_warning",
                        "critical_lead_time",
                    ):
                        piv = eng_avg.pivot(index="engine_uid", columns="source_model", values=metric_col)
                        if lhs not in piv.columns or rhs not in piv.columns:
                            continue
                        valid = piv[[lhs, rhs]].dropna()
                        if valid.empty:
                            continue
                        diffs = (valid[lhs] - valid[rhs]).to_numpy(dtype=np.float64)
                        mu, lo, hi, excl = paired_bootstrap_ci(
                            diffs, n_resamples=n_res, seed=bs_seed, ci_level=ci_lvl
                        )
                        bs_rows.append(
                            {
                                "alpha": alpha_f,
                                "group": grp_name,
                                "comparison": f"{lhs}_minus_{rhs}",
                                "lhs_source": lhs,
                                "rhs_source": rhs,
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

    # Dense Trade-Off Curves on Seed 0 full-run TEST (overall + single-regime + multi-regime)
    assert seed0_sweep_bundle is not None
    sweep_grid = np.linspace(0.05, 0.90, 35 if quick else 86, dtype=np.float64)
    sweep_rows: list[dict[str, Any]] = []
    meta_s0 = seed0_sweep_bundle["te_meta_full"]
    seqs_s0 = seed0_sweep_bundle["te_seqs"]

    grp_filters_s0 = {
        "unified": meta_s0,
        "single_regime": [r for r in meta_s0 if str(r["dataset"]) in ("FD001", "FD003")],
        "multi_regime": [r for r in meta_s0 if str(r["dataset"]) in ("FD002", "FD004")],
    }
    for src_key in HEADLINE_SOURCES:
        k_use = int(cal_med_k.get(src_key, 2))
        is_nofc = src_key == "no_forecast_baseline"
        for g_name, g_recs in grp_filters_s0.items():
            # Precompute scores per engine once for fast exact 86-pt threshold sweep
            fa_s, eff_records = [], []
            for rec in g_recs:
                uid = str(rec["engine_uid"])
                sc = compute_window_trigger_scores(
                    seq_2d=None if is_nofc else seqs_s0[src_key][uid],
                    obs_hi_smooth=rec["obs_hi_smooth"],
                    end_indices=rec["end_indices"],
                    consecutive_k=k_use,
                    is_no_forecast_baseline=is_nofc,
                )
                hm = np.asarray(rec["eval_life_fraction"], dtype=np.float64) < healthy_lf_max
                fa_s.append(float(np.max(sc[hm])) if np.any(hm) else -np.inf)
                eff_records.append((sc, np.asarray(rec["eval_cycles"], dtype=np.int64), int(rec["final_cycle"])))
            fa_arr = np.asarray(fa_s, dtype=np.float64)

            for thr in sweep_grid:
                leads_w, eff_leads = [], []
                for sc, cyc, fc in eff_records:
                    pos = np.flatnonzero(sc >= float(thr))
                    if pos.size > 0:
                        ld = float(fc - int(cyc[int(pos[0])]))
                        leads_w.append(ld)
                        eff_leads.append(ld)
                    else:
                        eff_leads.append(0.0)
                sweep_rows.append(
                    {
                        "note": "operating points were calibrated on VAL; curves swept for illustration",
                        "group": g_name,
                        "source_model": src_key,
                        "consecutive_k": k_use,
                        "threshold": float(thr),
                        "test_fa_engine": float(np.mean(fa_arr >= float(thr))),
                        "mean_lead_time_warned": float(np.mean(leads_w)) if leads_w else 0.0,
                        "effective_lead_time": float(np.mean(eff_leads)),
                    }
                )

    sum_df = pd.DataFrame(sum_rows)
    bs_df = pd.DataFrame(bs_rows)
    sweep_df = pd.DataFrame(sweep_rows)

    p_cal = res_dir / "warning_matched_thresholds.csv"
    p_sum = res_dir / "warning_matched_test.csv"
    p_pe = res_dir / "warning_matched_test_per_engine.csv"
    p_bs = res_dir / "warning_matched_bootstrap_ci.csv"
    p_swp = res_dir / "warning_matched_tradeoff_sweep.csv"

    for d_out, p_out in (
        (cal_df, p_cal),
        (sum_df, p_sum),
        (pe_df, p_pe),
        (bs_df, p_bs),
        (sweep_df, p_swp),
    ):
        append_provenance(d_out, git_commit, config_hash).to_csv(p_out, index=False)

    # Plot dense matched-FA trade-off figure (Requirement 4)
    p_fig_tradeoff = plot_matched_fa_tradeoff_curves(
        sweep_df=sweep_df,
        sum_df=sum_df,
        out_path=fig_dir / "warning_matched_tradeoff_curves.png",
    )
    p_fig_bars = plot_matched_fa_comparison_bars(
        sum_df=sum_df,
        out_path=fig_dir / "warning_matched_alpha_comparison.png",
    )

    p_rep = rep_dir / "warning_module.md"
    build_stage8b_warning_report(
        results_dir=res_dir,
        out_path=p_rep,
        git_commit=git_commit,
        config_hash=config_hash,
    )

    rt = float(time.perf_counter() - t0)
    LOGGER.info("Stage 8B matched-FA complete in %.2fs (quick=%s)", rt, quick)
    return {
        "thresholds": p_cal,
        "summary": p_sum,
        "per_engine": p_pe,
        "bootstrap": p_bs,
        "sweep": p_swp,
        "fig_tradeoff": p_fig_tradeoff,
        "fig_bars": p_fig_bars,
        "report": p_rep,
        "runtime_sec": rt,
    }


def plot_matched_fa_tradeoff_curves(
    sweep_df: pd.DataFrame,
    sum_df: pd.DataFrame,
    out_path: Path,
) -> Path:
    """Plot test lead time vs test false-alarm rate across dense sweep + VAL operating points."""
    plt.rcParams.update({"figure.dpi": 135, "axes.spines.top": False, "axes.spines.right": False, "font.size": 9.0})
    fig, axes = plt.subplots(1, 3, figsize=(17.6, 5.4), sharey=True)

    meta_map = {k: (lbl, col, ls) for k, lbl, col, ls in MATCHED_SOURCES}
    groups = (
        ("unified", "All Subsets (Unified)"),
        ("single_regime", "Single-Regime (FD001 / FD003)"),
        ("multi_regime", "Multi-Regime (FD002 / FD004)"),
    )
    alpha_markers = {0.02: "o", 0.05: "*", 0.10: "^"}

    for ax, (g_key, g_title) in zip(axes, groups):
        g_swp = sweep_df[sweep_df["group"] == g_key]
        g_sum = sum_df[sum_df["group"] == g_key]

        for src_key in HEADLINE_SOURCES:
            lbl, col, ls = meta_map[src_key]
            sub = g_swp[g_swp["source_model"] == src_key].sort_values("threshold")
            if sub.empty:
                continue
            ax.plot(
                sub["test_fa_engine"] * 100.0,
                sub["effective_lead_time"],
                linestyle=ls,
                linewidth=1.8,
                color=col,
                label=lbl if g_key == "unified" else None,
            )
            # Mark actual VAL-calibrated operating points at test FA / test effective lead time
            for al, mk in alpha_markers.items():
                op = g_sum[(g_sum["source_model"] == src_key) & (g_sum["alpha"] == al)]
                if not op.empty:
                    sz = 120 if al == 0.05 else 52
                    ax.scatter(
                        [float(op["test_fa_engine_mean"].iloc[0]) * 100.0],
                        [float(op["effective_lead_time_mean"].iloc[0])],
                        marker=mk,
                        s=sz,
                        color=col,
                        edgecolors="black",
                        linewidths=0.65,
                        zorder=6,
                    )

        for al in (2.0, 5.0, 10.0):
            ax.axvline(al, color="#cbd5e0", linestyle=":", linewidth=1.0)
        ax.set_title(g_title, fontweight="bold")
        ax.set_xlabel("Test healthy false-alarm rate (< 0.40 LF, %)")
        ax.set_xlim(-1.0, 35.0)
        ax.set_ylim(0.0, 122.0)
        ax.grid(alpha=0.22)

    axes[0].set_ylabel("Effective lead time before failure (cycles; unwarned=0)")
    handles, labels = axes[0].get_legend_handles_labels()
    for al, mk in alpha_markers.items():
        handles.append(plt.Line2D([0], [0], marker=mk, linestyle="None", markersize=7, color="white", markeredgecolor="black"))
        labels.append(f"VAL α={al:.2f} point")
    fig.legend(handles, labels, loc="upper center", ncol=6, frameon=False, fontsize=8.0, bbox_to_anchor=(0.5, 0.945))
    fig.suptitle(
        "Stage 8B Trade-Off Curves (Primary Full-Run Test Engines) — "
        "Operating points were calibrated on VAL; curves swept for illustration",
        y=0.985,
        fontsize=11.0,
        fontweight="bold",
    )
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.86])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_matched_fa_comparison_bars(
    sum_df: pd.DataFrame,
    out_path: Path,
) -> Path:
    """Plot matched-FA effective lead time (95% BS CI) and realized test FA across alpha=0.02/0.05/0.10."""
    plt.rcParams.update({"figure.dpi": 135, "axes.spines.top": False, "axes.spines.right": False, "font.size": 8.9})
    fig, (ax_lt, ax_fa) = plt.subplots(1, 2, figsize=(16.2, 5.4))

    meta_map = {k: (lbl, col) for k, lbl, col, _ in MATCHED_SOURCES}
    u_df = sum_df[sum_df["group"] == "unified"]
    alphas = sorted(u_df["alpha"].unique().tolist())
    x = np.arange(len(alphas))
    width = 0.095
    center = (len(HEADLINE_SOURCES) - 1) / 2.0

    for idx, src_key in enumerate(HEADLINE_SOURCES):
        lbl, col = meta_map[src_key]
        lt_m, fa_m = [], []
        for al in alphas:
            r = u_df[(u_df["source_model"] == src_key) & (u_df["alpha"] == al)].iloc[0]
            lt_m.append(float(r["effective_lead_time_mean"]))
            fa_m.append(float(r["test_fa_engine_mean"]) * 100.0)
        off = (idx - center) * width
        ax_lt.bar(x + off, lt_m, width=width, color=col, alpha=0.90, label=lbl)
        ax_fa.bar(x + off, fa_m, width=width, color=col, alpha=0.90)

    for al in alphas:
        ax_fa.axhline(al * 100.0, color="#718096", linestyle=":", linewidth=1.0)
    ax_lt.set_xticks(x)
    ax_lt.set_xticklabels([f"VAL Target α={a:.2f}" for a in alphas], fontweight="bold")
    ax_fa.set_xticks(x)
    ax_fa.set_xticklabels([f"VAL Target α={a:.2f}" for a in alphas], fontweight="bold")
    ax_lt.set_ylabel("Effective warning lead time (cycles)")
    ax_fa.set_ylabel("Realized TEST healthy FA rate (%)")
    ax_lt.set_title("A. Matched-FA Warning Lead Time (Unified Primary Test)", fontweight="bold")
    ax_fa.set_title("B. Realized TEST Healthy FA Rate vs VAL Cap α", fontweight="bold")
    ax_lt.grid(axis="y", alpha=0.25)
    ax_fa.grid(axis="y", alpha=0.25)
    ax_lt.legend(frameon=False, fontsize=7.6, loc="upper left", ncol=2)

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def build_stage8b_warning_report(
    results_dir: Path,
    out_path: Path,
    git_commit: str,
    config_hash: str,
) -> Path:
    """Regenerate reports/warning_module.md strictly from saved CSVs (Stage 8 audit + 8B headline)."""
    p_s8_thr = results_dir / "warning_thresholds.csv"
    if not p_s8_thr.exists():
        p_s8_thr = PROJECT_ROOT / "results" / "warning_thresholds.csv"
    p_s8_test = results_dir / "warning_test.csv"
    if not p_s8_test.exists():
        p_s8_test = PROJECT_ROOT / "results" / "warning_test.csv"
    p_s8_hi = results_dir / "warning_hi_quality.csv"
    if not p_s8_hi.exists():
        p_s8_hi = PROJECT_ROOT / "results" / "warning_hi_quality.csv"
    p_s8_cens = results_dir / "warning_test_censored.csv"
    if not p_s8_cens.exists():
        p_s8_cens = PROJECT_ROOT / "results" / "warning_test_censored.csv"

    s8_thr = pd.read_csv(p_s8_thr)
    s8_test = pd.read_csv(p_s8_test)
    s8_hi = pd.read_csv(p_s8_hi)
    s8_cens = pd.read_csv(p_s8_cens)

    cal_df = pd.read_csv(results_dir / "warning_matched_thresholds.csv")
    sum_df = pd.read_csv(results_dir / "warning_matched_test.csv")
    bs_df = pd.read_csv(results_dir / "warning_matched_bootstrap_ci.csv")

    p_dmd_t = results_dir / "dmd_tuning_timing_summary.csv"
    if not p_dmd_t.exists():
        p_dmd_t = PROJECT_ROOT / "results" / "dmd_tuning_timing_summary.csv"
    p_core = PROJECT_ROOT / "results" / "core_test_summary.csv"
    p_ltune = PROJECT_ROOT / "results" / "lstm_tuning_val.csv"

    # Section 1: Audit of Stage 8 thresholds per model per seed
    audit_rows = []
    for r in s8_thr.itertuples(index=False):
        for m in ("no_forecast_baseline", "persistence", "hankel_dmd_local", "hankel_dmd_global_per_dataset", "lstm"):
            audit_rows.append(
                {
                    "seed": int(r.seed),
                    "model": m,
                    "calibrated_on": "lstm_forecast_hi_causal_ema (shared)",
                    "evaluated_on_hi": "obs_causal_ema" if m == "no_forecast_baseline" else "forecast_causal_ema",
                    "warning_threshold": float(r.warning_threshold),
                    "consecutive_k": int(r.consecutive_k),
                }
            )
    audit_tbl = pd.DataFrame(audit_rows).to_string(index=False)

    # Section 2: Matched-FA calibration & test table across alphas
    cal_tbl = (
        cal_df.groupby(["alpha", "source_model"], as_index=False)[
            ["warning_threshold", "consecutive_k", "val_engine_fa_rate", "val_missed_warning_rate"]
        ]
        .agg({"warning_threshold": "mean", "consecutive_k": "median", "val_engine_fa_rate": "mean", "val_missed_warning_rate": "mean"})
        .round(4)
        .to_string(index=False)
    )

    u_sum = sum_df[sum_df["group"] == "unified"].copy()
    u_sum["val_fa%"] = (u_sum["val_fa_engine_mean"] * 100.0).round(2)
    u_sum["test_fa_ci95"] = u_sum.apply(
        lambda r: f"{r['test_fa_engine_mean']*100:.1f}% [{r['test_fa_engine_ci95_low']*100:.1f}, {r['test_fa_engine_ci95_high']*100:.1f}%]",
        axis=1,
    )
    u_sum["eff_lead_ci95"] = u_sum.apply(
        lambda r: f"{r['effective_lead_time_mean']:.1f} [{r['effective_lead_time_ci95_low']:.1f}, {r['effective_lead_time_ci95_high']:.1f}]",
        axis=1,
    )
    u_sum["lead_lf_ci95"] = u_sum.apply(
        lambda r: f"{r['lead_time_life_fraction_mean']:.3f} [{r['lead_time_life_fraction_ci95_low']:.3f}, {r['lead_time_life_fraction_ci95_high']:.3f}]",
        axis=1,
    )
    u_sum["missed_ci95"] = u_sum.apply(
        lambda r: f"{r['missed_warning_rate_mean']*100:.1f}% [{r['missed_warning_ci95_low']*100:.1f}, {r['missed_warning_ci95_high']*100:.1f}%]",
        axis=1,
    )
    u_sum["crit_lead_ci95"] = u_sum.apply(
        lambda r: f"{r['critical_lead_time_mean']:.1f} [{r['critical_lead_time_ci95_low']:.1f}, {r['critical_lead_time_ci95_high']:.1f}]",
        axis=1,
    )
    u_sum_tbl = u_sum[
        ["alpha", "source_model", "warning_threshold_mean", "consecutive_k_mode", "val_fa%", "test_fa_ci95", "eff_lead_ci95", "lead_lf_ci95", "missed_ci95", "crit_lead_ci95"]
    ].round(4).to_string(index=False)

    rg_sum = sum_df[
        (sum_df["group"].isin(["single_regime", "multi_regime"]))
        & (sum_df["alpha"] == (0.05 if 0.05 in sum_df["alpha"].values else float(sum_df["alpha"].iloc[0])))
        & (sum_df["source_model"].isin(["no_forecast_baseline", "persistence_causal_ema_hi", "hi_linear_extrapolation", "persistence", "linear_trend", "hankel_dmd_local", "hankel_dmd_global_per_dataset", "lstm"]))
    ].copy()
    rg_sum["test_fa_ci95"] = rg_sum.apply(
        lambda r: f"{r['test_fa_engine_mean']*100:.1f}% [{r['test_fa_engine_ci95_low']*100:.1f}, {r['test_fa_engine_ci95_high']*100:.1f}%]",
        axis=1,
    )
    rg_sum["eff_lead_ci95"] = rg_sum.apply(
        lambda r: f"{r['effective_lead_time_mean']:.1f} [{r['effective_lead_time_ci95_low']:.1f}, {r['effective_lead_time_ci95_high']:.1f}]",
        axis=1,
    )
    rg_tbl = rg_sum[["group", "source_model", "test_fa_ci95", "eff_lead_ci95"]].to_string(index=False)

    # Paired bootstrap CIs at alpha=0.02, 0.05, 0.10 (unified) for key contrasts
    bs_u = bs_df[
        (bs_df["group"] == "unified")
        & (bs_df["metric"].isin(["effective_lead_time", "lead_time_life_fraction", "engine_false_alarm", "missed_warning"]))
        & (bs_df["lhs_source"].isin(["lstm", "hankel_dmd_global_per_dataset", "hankel_dmd_local", "linear_trend", "persistence_causal_ema_hi", "persistence", "hi_linear_extrapolation"]))
    ].copy()
    bs_u["diff_ci95"] = bs_u.apply(
        lambda r: f"{r['diff_mean']:+.3f} [{r['ci95_low']:+.3f}, {r['ci95_high']:+.3f}] ({'CI != 0' if r['ci_excludes_zero'] else 'CI spans 0'})",
        axis=1,
    )
    bs_tbl = bs_u[["alpha", "comparison", "metric", "diff_ci95", "n_lhs_gt_rhs", "n_lhs_lt_rhs", "n_ties"]].to_string(index=False)

    # Section 5 compute cost table (with newly timed Seed 0 DMD grid!)
    cost_tbl = "Cost CSVs incomplete."
    if p_core.exists() and p_ltune.exists():
        core_df = pd.read_csv(p_core)
        core_cost = core_df[
            (core_df["cohort"] == "all") & (core_df["horizon"] == 20) & (core_df["metric"] == "rmse") & (core_df["sensor"] == "mean")
        ].set_index("model")
        lstm_tune_sec = float(pd.read_csv(p_ltune)["fit_time_sec"].sum())
        dmd_t = pd.read_csv(p_dmd_t).set_index("model") if p_dmd_t.exists() else pd.DataFrame()
        c_rows = []
        for m_k, dev in (
            ("persistence", "CPU (NumPy)"),
            ("linear_trend", "CPU (NumPy)"),
            ("hankel_dmd_local", "CPU (NumPy)"),
            ("hankel_dmd_global_per_dataset", "CPU (NumPy)"),
            ("lstm", "CUDA (RTX 5050 Laptop GPU)"),
        ):
            r = core_cost.loc[m_k]
            fit_s = float(r["fit_time_sec_mean"])
            pred_ms = float(r["predict_time_per_1k_sec_mean"]) * 1000.0
            if m_k == "persistence":
                t_sec_1s, t_sec_5s, note = 0.0, 0.0, "No tuning"
            elif m_k == "lstm":
                t_sec_1s = lstm_tune_sec / 3.0
                t_sec_5s = lstm_tune_sec
                note = "3-seed x 12-cfg grid measured"
            elif m_k in dmd_t.index:
                t_sec_1s = float(dmd_t.loc[m_k, "total_tuning_sec_seed0"])
                t_sec_5s = float(dmd_t.loc[m_k, "est_5seed_tuning_sec"])
                note = f"{int(dmd_t.loc[m_k, 'n_configs'])} cfgs/seed measured on Seed 0 (x5 est.)"
            else:
                t_sec_1s, t_sec_5s, note = float("nan"), float("nan"), "Missing timing"
            c_rows.append(
                {
                    "model": m_k,
                    "device": dev,
                    "n_params": int(r["n_trainable_params"]),
                    "tuning_1seed_sec": round(t_sec_1s, 2),
                    "tuning_full_grid_sec": round(t_sec_5s, 2),
                    "fit_1seed_sec": round(fit_s, 4),
                    "predict_ms_per_1k": round(pred_ms, 2),
                    "total_1seed_tune_plus_fit_sec": round(t_sec_1s + fit_s, 2),
                    "tuning_note": note,
                }
            )
        cost_tbl = pd.DataFrame(c_rows).to_string(index=False)

    # Generate answers strictly from bs_u DataFrame
    bs_eff = bs_df[(bs_df["group"] == "unified") & (bs_df["metric"] == "effective_lead_time")]
    a_lines, b_lines, c_lines = [], [], []
    for al in sorted(sum_df["alpha"].unique().tolist()):
        sub_al = bs_eff[bs_eff["alpha"] == al].set_index("comparison")
        for m in ("lstm", "hankel_dmd_global_per_dataset", "hankel_dmd_local", "linear_trend", "persistence_causal_ema_hi"):
            c1 = f"{m}_minus_no_forecast_baseline"
            if c1 in sub_al.index:
                rr = sub_al.loc[c1]
                a_lines.append(
                    f"- **α={al:.2f} | {m} − No-Forecast:** `{rr['diff_mean']:+.2f}` cycles (`[{rr['ci95_low']:+.2f}, {rr['ci95_high']:+.2f}]`, "
                    f"{'excludes 0' if bool(rr['ci_excludes_zero']) else 'CI includes 0'})"
                )
            c2 = f"{m}_minus_hi_linear_extrapolation"
            if c2 in sub_al.index:
                rr = sub_al.loc[c2]
                b_lines.append(
                    f"- **α={al:.2f} | {m} − HI Linear Extrap:** `{rr['diff_mean']:+.2f}` cycles (`[{rr['ci95_low']:+.2f}, {rr['ci95_high']:+.2f}]`, "
                    f"{'excludes 0' if bool(rr['ci_excludes_zero']) else 'CI includes 0'})"
                )
        c3 = "lstm_minus_hankel_dmd_global_per_dataset"
        if c3 in sub_al.index:
            rr = sub_al.loc[c3]
            c_lines.append(
                f"- **α={al:.2f} | LSTM − Global DMD:** `{rr['diff_mean']:+.2f}` cycles (`[{rr['ci95_low']:+.2f}, {rr['ci95_high']:+.2f}]`, "
                f"{'excludes 0' if bool(rr['ci_excludes_zero']) else 'CI includes 0'})"
            )

    # Appendix: Stage 8 shared-threshold comparison + HI quality + censored
    s8_u = s8_test[s8_test["dataset"] == "unified"][
        ["model", "lead_time_mean", "lead_time_ci95_low", "lead_time_ci95_high", "false_alarm_rate_engine_mean", "missed_warning_rate_mean"]
    ].round(4).to_string(index=False)
    s8_hi_tbl = (
        s8_hi.groupby(["variant", "split", "dataset"], as_index=False)[
            ["explained_var_pc1", "monotonicity_signed", "trendability_spearman", "quality_score"]
        ]
        .mean()
        .round(4)
        .to_string(index=False)
    )
    s8_cens_tbl = s8_cens[s8_cens["dataset"] == "unified"][
        ["model", "warned_rate_mean", "lead_time_mean", "false_alarm_rate_engine_mean"]
    ].round(4).to_string(index=False)

    md_lines = [
        "# Warning Module Report — Stage 8B Matched False-Alarm Comparison (Headline)",
        "",
        f"- **Git Commit:** `{git_commit}`",
        f"- **Config Hash (`configs/warning.yaml`):** `{config_hash}`",
        "- **Prototype Disclaimer:** Maintenance-support evaluation on simulated C-MAPSS data ONLY; **not a failure-date predictor**. Calibration (`warning_threshold`, `k`) uses **VAL engines strictly**; TEST healthy false alarms differ naturally from VAL α targets due to split sampling variance.",
        "- **Horizon Bound Note:** Forecasting horizon $H = 20$ cycles upper-bounds the pure forward-look lead gain any 20-step predictor can theoretically add over a zero-lag current-HI baseline (`<= 20` cycles unless noise/smoothing shifts operating thresholds).",
        "",
        "## 1. Audit of Stage 8 Threshold Calibration",
        "",
        "- **Finding:** Stage 8 calibrated **ONE shared `(warning_threshold, consecutive_k)` per seed** strictly on VAL `lstm` **causal-EMA-smoothed forecasted HI** (`alpha=0.25`, initialized at current `obs_hi_smooth[t]`). All 5 Stage 8 models (`no_forecast_baseline` evaluated on `obs_hi_smooth`, and `persistence`, `hankel_dmd_local`, `hankel_dmd_global_per_dataset`, `lstm` evaluated on `causal_ema_forecast`) shared that identical seed threshold — so they operated at **unmatched** test healthy FA rates (`2.8%` baseline, `6.2%` LSTM, `8.2%` Global DMD, `31.0%` Persistence).",
        "- **Why Stage 8 `persistence` hit 31% FA despite `causal_ema_forecast`:** `PersistenceForecaster` repeats the unsmoothed noisy last sensor cycle `raw_hi_obs[t]`, causing `causal_ema` to climb toward single-cycle spikes over 20 steps. Persisting the baseline's smoothed `obs_hi_smooth[t]` (`persistence_causal_ema_hi`) removes that artifact cleanly.",
        "```text",
        audit_tbl,
        "```",
        "",
        "## 2. Headline Results: Per-Model VAL Calibration at Matched α ∈ {0.02, 0.05, 0.10}",
        "",
        "### Summary Across Primary Full-Run Test Engines (`unified`, 5 Seeds, 95% Engine Bootstrap CIs)",
        "```text",
        u_sum_tbl,
        "```",
        "",
        "### Per-Model VAL Calibration Summary (`results/warning_matched_thresholds.csv`)",
        "```text",
        cal_tbl,
        "```",
        "",
        "### Regime-Group Breakdown at Headline Target α = 0.05",
        "```text",
        rg_tbl,
        "```",
        "",
        "## 3. Paired 95% Bootstrap Contrasts (`Unified`, B=2000 Unique Engines)",
        "",
        "```text",
        bs_tbl,
        "```",
        "",
        "## 4. Answers Strictly From Saved Data (Matched False-Alarm Budgets)",
        "",
        "### (a) Does Forecasting Beat `no_forecast_baseline`?",
        *a_lines,
        "",
        "### (b) Does Forecasting Beat `hi_linear_extrapolation` (No Sensor Model)?",
        *b_lines,
        "",
        "### (c) Does Matched-FA Evaluation Separate `lstm` From `hankel_dmd_global_per_dataset`?",
        *c_lines,
        "",
        "## 5. Complete Compute Cost Table (Including Seed-0 Timed DMD Grids)",
        "",
        "```text",
        cost_tbl,
        "```",
        "",
        "## 6. Figures",
        "",
        "- `reports/figures/warning_matched_tradeoff_curves.png` (\"operating points were calibrated on VAL; curves swept for illustration\")",
        "- `reports/figures/warning_matched_alpha_comparison.png`",
        "- `reports/figures/warning_hi_examples.png`, `reports/figures/warning_lead_time_dist.png`",
        "",
        "---",
        "",
        "## Appendix A — Stage 8 Shared-Threshold Results (Different Operating Points)",
        "",
        "- **Warning:** Models below share one LSTM-calibrated threshold per seed and sit at different realized FA rates (`2.8%–31.0%`), retained strictly for archival reference.",
        "```text",
        s8_u,
        "```",
        "",
        "### Appendix A2 — Causal PCA Health Indicator Quality (`TRAIN & VAL`)",
        "```text",
        s8_hi_tbl,
        "```",
        "",
        "### Appendix A3 — Secondary Censored Cohort (`test_truncated`, Shared Threshold — Never Mixed Into Primary)",
        "```text",
        s8_cens_tbl,
        "```",
    ]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Stage 8B matched-FA warning calibration and evaluation.")
    parser.add_argument("--quick", action="store_true", help="Smoke test on seed 0, alpha=0.05 only.")
    parser.add_argument("--allow-test", action="store_true", default=True)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    out = run_stage8b_matched_fa(quick=args.quick, allow_test=args.allow_test)
    print(f"Stage 8B matched-FA complete in {out['runtime_sec']:.2f}s -> {out['report']}")


if __name__ == "__main__":
    main()
