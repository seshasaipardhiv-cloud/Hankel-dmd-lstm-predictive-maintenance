"""Experiment 2 (Stage 7D): Training-set size (5..100%) with 15 seeds (<=25%), Frozen + Val-Retuned, and 95% Bootstrap CIs."""

from __future__ import annotations

import argparse
import itertools
import logging
import sys
import time
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import psutil
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from experiments.common import append_provenance, fit_frozen_models, get_provenance, load_experiment_configs
from experiments.eval_common import (
    compute_pooled_train_sensor_stds,
    evaluate_with_common_metric,
    load_or_fit_frozen_models,
    paired_bootstrap_ci,
)
from experiments.noise_floor import (
    compute_excess_error,
    compute_skill_vs_persistence,
    ensure_split_and_store_for_seed,
    get_noise_floor_lookup,
)
from src.eval.timing import count_trainable_params, track_timing_and_memory
from src.models.hankel_dmd import HankelDMDForecaster, build_global_svd_cache
from src.models.lstm import LSTMForecaster
from src.utils.config import resolve_path

LOGGER = logging.getLogger("hankel_vs_lstm")


def verify_nested_subsets(split_dict: dict[str, Any], pct_keys: list[str]) -> None:
    """Assert nested training subsets satisfy exact strict set inclusion S_5 <= S_10 <= ..."""
    subsets = split_dict["train_subsets"]
    prev: set[str] = set()
    for k in pct_keys:
        curr = {str(x) for x in subsets[str(k)]}
        if not prev.issubset(curr):
            raise AssertionError(f"Training subset {k}% is not a superset of smaller subset!")
        prev = curr


def _val_engine_equal_rmse_cum20(
    y_val: np.ndarray,
    preds: np.ndarray,
    val_eng_positions: list[np.ndarray],
) -> float:
    """Compute exact engine-equal mean cumulative RMSE over horizons 1..20 on VAL windows."""
    se = (np.asarray(y_val, dtype=np.float64) - np.asarray(preds, dtype=np.float64)) ** 2
    eng_scores = [float(np.sqrt(se[pos].mean(axis=0)).mean()) for pos in val_eng_positions]
    return float(np.mean(eng_scores))


def tune_global_dmd_on_val(
    train_trajs: list[dict[str, Any]],
    x_val_tune: np.ndarray,
    y_val_tune: np.ndarray,
    ds_val_tune: list[str],
    val_tune_eng_positions: list[np.ndarray],
    dmd_grid: dict[str, Any],
    max_h: int = 20,
    n_target_features: int = 12,
    quick: bool = False,
) -> tuple[HankelDMDForecaster, dict[str, Any]]:
    """Tune Global DMD (q, rank, reg, global_scope) strictly on TRAIN + VAL engines (never test)."""
    q_list = [int(x) for x in (dmd_grid["quick_q"] if quick else dmd_grid["q"])]
    rank_list = list(dmd_grid["quick_rank"] if quick else dmd_grid["rank"])
    reg_list = [float(x) for x in (dmd_grid["quick_reg"] if quick else dmd_grid["reg"])]
    scope_list = [str(x) for x in (dmd_grid["quick_global_scope"] if quick else dmd_grid["global_scope"])]

    t_tune0 = time.perf_counter()
    best_score = float("inf")
    best_cfg: dict[str, Any] | None = None
    n_candidates = 0

    for scope in scope_list:
        for q_val in q_list:
            try:
                svd_cache, n_feat = build_global_svd_cache(
                    train_trajectories=train_trajs,
                    q=q_val,
                    global_scope=scope,
                    n_target_features=n_target_features,
                )
            except ValueError:
                continue

            for rank_val in rank_list:
                r_parsed = int(rank_val) if isinstance(rank_val, int) and not isinstance(rank_val, bool) else float(rank_val)
                if isinstance(r_parsed, float) and r_parsed >= 1.0:
                    r_parsed = int(round(r_parsed))
                for reg_val in reg_list:
                    n_candidates += 1
                    m = HankelDMDForecaster(
                        q=q_val,
                        rank=r_parsed,
                        reg=reg_val,
                        mode="global",
                        global_scope=scope,
                        max_horizon=max_h,
                        stabilize=False,
                        imag_tol=1e-2,
                        n_target_features=n_feat,
                    )
                    try:
                        m.fit_from_svd_cache(svd_cache, n_features=n_feat)
                        preds = m.predict(x_val_tune, datasets=ds_val_tune if scope == "per_dataset" else None)
                        score = _val_engine_equal_rmse_cum20(y_val_tune, preds, val_tune_eng_positions)
                    except (RuntimeError, np.linalg.LinAlgError, ValueError):
                        continue
                    if np.isfinite(score) and score < best_score:
                        best_score = score
                        best_cfg = {"q": q_val, "rank": r_parsed, "reg": reg_val, "global_scope": scope}

    tuning_time_sec = float(time.perf_counter() - t_tune0)
    if best_cfg is None:
        raise RuntimeError("No stable Global DMD candidate succeeded during VAL tuning.")

    # Separate clean refit timing of the winning configuration
    winner = HankelDMDForecaster(
        q=int(best_cfg["q"]),
        rank=best_cfg["rank"],
        reg=float(best_cfg["reg"]),
        mode="global",
        global_scope=str(best_cfg["global_scope"]),
        max_horizon=max_h,
        stabilize=False,
        imag_tol=1e-2,
        n_target_features=n_target_features,
    )
    with track_timing_and_memory("exp2_dmd_retuned_fit") as t_fit:
        winner.fit(train_trajs)
    winner.fit_time_sec = t_fit.wall_time_sec
    winner.fit_peak_memory_mb = t_fit.peak_memory_mb
    winner.name = "hankel_dmd_global"

    info = {
        **best_cfg,
        "val_rmse_cum20": best_score,
        "tuning_time_sec": tuning_time_sec,
        "fit_time_sec": float(t_fit.wall_time_sec),
        "n_candidates_evaluated": n_candidates,
    }
    return winner, info


def tune_lstm_on_val(
    x_tr: np.ndarray,
    y_tr: np.ndarray,
    x_va: np.ndarray,
    y_va: np.ndarray,
    val_eng_positions: list[np.ndarray],
    lstm_grid: dict[str, Any],
    base_lstm_cfg: dict[str, Any],
    seed: int,
    max_h: int = 20,
    n_features: int = 12,
    quick: bool = False,
) -> tuple[LSTMForecaster, dict[str, Any]]:
    """Tune LSTM (hidden, dropout, lr) strictly on TRAIN + VAL windows (never test)."""
    tp = base_lstm_cfg["training_params"]
    hiddens = [int(x) for x in (lstm_grid["quick_hidden_size"] if quick else lstm_grid["hidden_size"])]
    dropouts = [float(x) for x in (lstm_grid["quick_dropout"] if quick else lstm_grid["dropout"])]
    lrs = [float(x) for x in (lstm_grid["quick_learning_rate"] if quick else lstm_grid["learning_rate"])]
    max_epochs = 2 if quick else int(tp["max_epochs"])
    patience = 1 if quick else int(tp["patience"])
    eval_bs = max(4096, int(tp["eval_batch_size"]))

    t_tune0 = time.perf_counter()
    best_score = float("inf")
    best_hp: dict[str, Any] | None = None
    best_epochs_run = 0
    n_candidates = 0

    for hid, drop, lr in itertools.product(hiddens, dropouts, lrs):
        n_candidates += 1
        m = LSTMForecaster(
            hidden_size=hid,
            dropout=drop,
            learning_rate=lr,
            max_horizon=max_h,
            n_input_features=n_features,
            n_target_features=n_features,
            batch_size=int(tp["batch_size"]),
            eval_batch_size=eval_bs,
            max_epochs=max_epochs,
            patience=patience,
            grad_clip_norm=float(tp["grad_clip_norm"]),
            min_delta=float(tp["min_delta"]),
            epoch_budget_sec=float(base_lstm_cfg.get("epoch_budget_sec", 600.0)),
            seed=int(seed),
            checkpoint_path=None,
            stride_train=1,
            deterministic=True,
            name="lstm",
        )
        m.fit([(x_tr, y_tr)], [(x_va, y_va)])
        preds_va = m.predict(x_va)
        score = _val_engine_equal_rmse_cum20(y_va, preds_va, val_eng_positions)
        if np.isfinite(score) and score < best_score:
            best_score = score
            best_hp = {"hidden_size": hid, "dropout": drop, "learning_rate": lr}
            best_epochs_run = int(m.epochs_run_)

    tuning_time_sec = float(time.perf_counter() - t_tune0)
    assert best_hp is not None

    # Clean isolated fit timing of the winning LSTM configuration
    winner = LSTMForecaster(
        hidden_size=int(best_hp["hidden_size"]),
        dropout=float(best_hp["dropout"]),
        learning_rate=float(best_hp["learning_rate"]),
        max_horizon=max_h,
        n_input_features=n_features,
        n_target_features=n_features,
        batch_size=int(tp["batch_size"]),
        eval_batch_size=eval_bs,
        max_epochs=max_epochs,
        patience=patience,
        grad_clip_norm=float(tp["grad_clip_norm"]),
        min_delta=float(tp["min_delta"]),
        epoch_budget_sec=float(base_lstm_cfg.get("epoch_budget_sec", 600.0)),
        seed=int(seed),
        checkpoint_path=None,
        stride_train=1,
        deterministic=True,
        name="lstm",
    )
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    rss_before = psutil.Process().memory_info().rss
    t_fit0 = time.perf_counter()
    winner.fit([(x_tr, y_tr)], [(x_va, y_va)])
    fit_time_sec = float(time.perf_counter() - t_fit0)
    rss_after = psutil.Process().memory_info().rss
    cuda_mb = float(torch.cuda.max_memory_allocated() / (1024.0 * 1024.0)) if torch.cuda.is_available() else 0.0
    winner.fit_time_sec = fit_time_sec
    winner.fit_peak_memory_mb = max(cuda_mb, float(max(0, rss_after - rss_before) / (1024.0 * 1024.0)))

    info = {
        **best_hp,
        "val_rmse_cum20": best_score,
        "tuning_time_sec": tuning_time_sec,
        "fit_time_sec": fit_time_sec,
        "best_epoch": int(winner.best_epoch_),
        "epochs_run": int(winner.epochs_run_),
        "grid_best_epochs_run": best_epochs_run,
        "n_trainable_params": count_trainable_params(winner),
        "n_candidates_evaluated": n_candidates,
    }
    return winner, info


def plot_exp2(
    summary_df: pd.DataFrame,
    ref_df: pd.DataFrame,
    bs_df: pd.DataFrame,
    cross_df: pd.DataFrame,
    out_path: Path,
) -> Path:
    """Plot Frozen (primary) + Retuned (secondary) learning curves and paired 95% bootstrap CIs vs train engine count."""
    plt.rcParams.update({
        "figure.dpi": 135,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "font.size": 9.3,
    })
    fig, (ax_err, ax_ci) = plt.subplots(1, 2, figsize=(15.4, 5.4), sharex=True)

    sub = summary_df[(summary_df["metric"] == "rmse_common") & (summary_df["horizon"] == 20)].copy()
    sub_ref = ref_df[(ref_df["metric"] == "rmse_common") & (ref_df["horizon"] == 20)].set_index("model")

    style_specs = [
        ("frozen", "lstm", "LSTM (Frozen, primary)", "#c53030", "-", "o"),
        ("frozen", "hankel_dmd_global", "Global DMD (Frozen, primary)", "#2f855a", "-", "s"),
        ("retuned", "lstm", "LSTM (Val-Retuned)", "#e53e3e", "--", "^"),
        ("retuned", "hankel_dmd_global", "Global DMD (Val-Retuned)", "#38a169", "--", "D"),
    ]
    for s_key, m_key, lbl, col, ls, mk in style_specs:
        g = sub[(sub["series"] == s_key) & (sub["model"] == m_key)].sort_values("pct")
        if g.empty:
            continue
        xs = g["n_train_engines_mean"].to_numpy()
        mu = g["rmse_mean"].to_numpy()
        sd = g["rmse_std"].to_numpy()
        ax_err.plot(xs, mu, marker=mk, markersize=5.0, linestyle=ls, linewidth=1.9 if s_key == "frozen" else 1.6, color=col, label=lbl)
        if s_key == "frozen":
            ax_err.fill_between(xs, mu - sd, mu + sd, color=col, alpha=0.12)

    for r_key, r_lbl, col, ls in (
        ("hankel_dmd_local", "Local DMD (0 train engines)", "#2b6cb0", "-."),
        ("linear_trend", "LinearTrend (0 train engines)", "#d69e2e", ":"),
        ("persistence", "Persistence (0 train engines)", "#718096", ":"),
    ):
        if r_key in sub_ref.index:
            val = float(sub_ref.loc[r_key, "rmse_mean"])
            ax_err.axhline(val, linestyle=ls, linewidth=1.35, color=col, label=f"{r_lbl} ({val:.4f})")

    ticks_df = sub[(sub["series"] == "frozen") & (sub["model"] == "lstm")].sort_values("pct")
    ax_err.set_xscale("log")
    ax_err.set_xticks(ticks_df["n_train_engines_mean"].to_numpy())
    ax_err.set_xticklabels([f"{int(round(n))}\n({int(p)}%)" for n, p in zip(ticks_df["n_train_engines_mean"], ticks_df["pct"])], fontsize=8.3)
    ax_err.set_xlabel("Number of training engines (log scale, % of train split)")
    ax_err.set_ylabel("Engine-equal rmse_common (h=20)")
    ax_err.set_title("A. Data Efficiency: Frozen (Primary) vs Val-Retuned\n(15 seeds for 5–25%, 5 seeds for 50–100%)", fontweight="bold")
    ax_err.grid(alpha=0.25)
    ax_err.legend(frameon=False, fontsize=7.5, loc="upper right")

    # Right panel: Paired bootstrap CI (LSTM - Global DMD) vs engine count
    b_sub = bs_df[(bs_df["metric"] == "rmse_common") & (bs_df["horizon"] == 20)].copy()
    for s_key, lbl, col, mk, offset_mul in (
        ("frozen", "Frozen: LSTM − Global DMD (95% CI)", "#2b6cb0", "o", 0.97),
        ("retuned", "Retuned: LSTM − Global DMD (95% CI)", "#805ad5", "^", 1.03),
    ):
        g = b_sub[b_sub["series"] == s_key].sort_values("pct")
        if g.empty:
            continue
        xs = g["n_train_engines_mean"].to_numpy() * offset_mul
        mu = g["lstm_minus_dmd_global_mean"].to_numpy()
        lo = np.maximum(0.0, mu - g["ci95_low"].to_numpy())
        hi = np.maximum(0.0, g["ci95_high"].to_numpy() - mu)
        ax_ci.errorbar(xs, mu, yerr=[lo, hi], marker=mk, markersize=5.2, capsize=3.0, linewidth=1.8, color=col, label=lbl)

    ax_ci.axhline(0.0, color="#4a5568", linestyle="--", linewidth=1.1)
    # Annotate first fraction where CI excludes zero
    c_sub = cross_df[(cross_df["metric"] == "rmse_common") & (cross_df["horizon"] == 20)]
    note_lines = []
    for r in c_sub.itertuples(index=False):
        note_lines.append(f"{r.series}: {r.first_fraction_note}")
    ax_ci.text(
        0.03,
        0.04,
        "\n".join(note_lines),
        transform=ax_ci.transAxes,
        fontsize=7.9,
        bbox={"facecolor": "#f7fafc", "edgecolor": "#cbd5e0", "alpha": 0.92},
    )
    ax_ci.set_xscale("log")
    ax_ci.set_xticks(ticks_df["n_train_engines_mean"].to_numpy())
    ax_ci.set_xticklabels([f"{int(round(n))}\n({int(p)}%)" for n, p in zip(ticks_df["n_train_engines_mean"], ticks_df["pct"])], fontsize=8.3)
    ax_ci.set_xlabel("Number of training engines (log scale, % of train split)")
    ax_ci.set_ylabel("Paired Δ rmse_common (LSTM − Global DMD, h=20)")
    ax_ci.set_title("B. Paired 95% Bootstrap CI (B=2000, Unique Engines)\n(< 0: LSTM Better | > 0: Global DMD Better)", fontweight="bold")
    ax_ci.grid(alpha=0.25)
    ax_ci.legend(frameon=False, fontsize=8.0, loc="upper right")

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def run_exp2(
    quick: bool = False,
    output_dir: Path | None = None,
    figures_dir: Path | None = None,
) -> dict[str, Any]:
    """Execute Stage 7D Experiment 2: 15 seeds (<=25%), Frozen + Val-Retuned, paired bootstrap CIs."""
    t0 = time.perf_counter()
    root, base_cfg, dmd_cfg, lstm_cfg, exp7d = load_experiment_configs(exp_config_name="experiments_7d.yaml")
    git_commit, config_hash = get_provenance(root, exp_config_rel="configs/experiments_7d.yaml")
    results_dir = output_dir if output_dir is not None else (root / "results")
    fig_dir = figures_dir if figures_dir is not None else resolve_path(base_cfg, "figures_dir")
    results_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)
    ckpt_exp2_dir = resolve_path(base_cfg, "checkpoints_dir") / "exp2"
    ckpt_exp2_dir.mkdir(parents=True, exist_ok=True)
    ckpt_core_dir = resolve_path(base_cfg, "checkpoints_dir") / "core_test"

    e2_cfg = exp7d["exp2_training_fraction"]
    fractions = [float(f) for f in (e2_cfg["quick_fractions"] if quick else e2_cfg["fractions"])]
    seeds_small = [int(s) for s in (e2_cfg["quick_seeds"] if quick else e2_cfg["seeds_small"])]
    seeds_large = [int(s) for s in (e2_cfg["quick_seeds"] if quick else e2_cfg["seeds_large"])]
    cutoff = float(e2_cfg["small_fraction_cutoff"])
    extra_dir = str(e2_cfg["extra_splits_dir"])
    horizons = [int(h) for h in e2_cfg["horizons_report"]]
    max_h = int(e2_cfg["horizon_eval"])
    sens_pct = float(exp7d["noise_floor"]["sensitivity_pct"])
    bs_cfg = exp7d["bootstrap"]
    stride_tune = int(e2_cfg["dmd_tune_grid"]["stride_eval_tuning"])

    floor_lookup = get_noise_floor_lookup(root / exp7d["noise_floor"]["output_csv"], sensor="mean", estimator="smoother")
    pct_keys_all = [str(int(round(f * 100))) for f in e2_cfg["fractions"]]
    all_needed_seeds = sorted(set(seeds_small) | set(seeds_large))

    raw_rows: list[dict[str, Any]] = []
    pe_rows: list[pd.DataFrame] = []
    ref_raw_rows: list[dict[str, Any]] = []
    tune_rows: list[dict[str, Any]] = []

    for seed in all_needed_seeds:
        split_dict, store, _ = ensure_split_and_store_for_seed(
            seed=seed, base_config_path=root / str(exp7d["base_config"]), extra_dir=extra_dir
        )
        verify_nested_subsets(split_dict, pct_keys_all)
        pooled_stds = compute_pooled_train_sensor_stds(seed=seed, sensor_cols=store.sensor_cols, split_dict=split_dict)

        # Precompute VAL objects ONCE per seed (never test!)
        val_idx = store.build_window_index(horizon=max_h, split="val")
        val_eng_positions = [np.asarray(pos, dtype=np.int64) for _, pos in val_idx.groupby("engine_uid", sort=False).indices.items()]
        x_va, y_va, _ = store.get_arrays(split="val", horizon=max_h, stride=1, shuffle=False)

        val_idx_tune = (
            val_idx.groupby("engine_uid", sort=False, group_keys=False)
            .nth(slice(None, None, stride_tune))
            .reset_index(drop=True)
        )
        val_tune_positions = [np.asarray(pos, dtype=np.int64) for _, pos in val_idx_tune.groupby("engine_uid", sort=False).indices.items()]
        x_va_tune, y_va_tune, _ = store.get_arrays(split="val", horizon=max_h, stride=stride_tune, shuffle=False)
        ds_val_tune = val_idx_tune["dataset"].tolist()

        train_trajs_all = list(store.iter_engine_trajectories("train"))

        # Zero-training-engine baselines evaluated ONCE per seed
        ref_models = fit_frozen_models(
            store=store,
            seed=seed,
            base_cfg=base_cfg,
            dmd_cfg=dmd_cfg,
            lstm_cfg_best=lstm_cfg,
            ckpt_dir=ckpt_exp2_dir,
            tag=f"ref_s{seed}",
            model_names=("persistence", "linear_trend", "hankel_dmd_local"),
        )
        for m_key, r_model in ref_models.items():
            s_ref, _ = evaluate_with_common_metric(
                model=r_model, store=store, pooled_stds=pooled_stds, split="test", seed=seed, scope="unified", horizons=horizons, allow_test=True
            )
            for h_val in horizons:
                for met in ("rmse_common", "rmse_common_cum", "rmse", "rmse_cum"):
                    val = float(s_ref[(s_ref["metric"] == met) & (s_ref["horizon"] == h_val)]["value"].iloc[0])
                    ref_raw_rows.append(
                        {"seed": seed, "model": m_key, "metric": met, "horizon": h_val, "value": val}
                    )

        for frac in fractions:
            allowed_seeds = seeds_small if frac <= cutoff + 1e-9 else seeds_large
            if seed not in allowed_seeds:
                continue

            pct_key = str(int(round(frac * 100)))
            pct_int = int(pct_key)
            train_sub_uids = {str(u) for u in split_dict["train_subsets"][pct_key]}
            n_train_eng = len(train_sub_uids)
            sub_trajs = [t for t in train_trajs_all if str(t["engine_uid"]) in train_sub_uids]
            x_tr, y_tr, _ = store.get_arrays(
                split="train", horizon=max_h, stride=1, shuffle=False, filters={"engine_uids": sorted(train_sub_uids)}
            )

            # ---- Series A (Primary): FROZEN hyperparameters ----
            reuse_ckpt: Path | None = None
            if seed < 5:
                if pct_int == 100 and (ckpt_core_dir / f"unified_lstm_seed{seed}.pt").exists():
                    reuse_ckpt = ckpt_core_dir / f"unified_lstm_seed{seed}.pt"
                elif (ckpt_exp2_dir / f"pct{pct_int}_lstm_seed{seed}.pt").exists():
                    reuse_ckpt = ckpt_exp2_dir / f"pct{pct_int}_lstm_seed{seed}.pt"

            fr_dmd_cfg = dmd_cfg["global"]
            t_fd0 = time.perf_counter()
            fr_dmd = HankelDMDForecaster(
                q=int(fr_dmd_cfg["q"]),
                rank=fr_dmd_cfg["rank"],
                reg=float(fr_dmd_cfg["reg"]),
                mode="global",
                global_scope=str(fr_dmd_cfg["global_scope"]),
                max_horizon=max_h,
                stabilize=False,
                imag_tol=1e-2,
                n_target_features=store.n_sensor_features,
            ).fit(sub_trajs)
            fr_dmd.fit_time_sec = float(time.perf_counter() - t_fd0)
            fr_dmd.name = "hankel_dmd_global"

            if reuse_ckpt is not None:
                loaded_fr = load_or_fit_frozen_models(
                    store=store,
                    seed=seed,
                    base_cfg=base_cfg,
                    dmd_cfg=dmd_cfg,
                    lstm_cfg_best=lstm_cfg,
                    ckpt_dir=ckpt_exp2_dir,
                    tag=f"pct{pct_int}",
                    model_names=("lstm",),
                    reuse_lstm_checkpoint=reuse_ckpt,
                    train_uid_filter=train_sub_uids,
                )
                fr_lstm = loaded_fr["lstm"]
            else:
                hp = lstm_cfg["best"]
                tp = lstm_cfg["training_params"]
                fr_lstm = LSTMForecaster(
                    hidden_size=int(hp["hidden_size"]),
                    dropout=float(hp["dropout"]),
                    learning_rate=float(hp["learning_rate"]),
                    max_horizon=max_h,
                    n_input_features=store.n_input_features,
                    n_target_features=store.n_sensor_features,
                    batch_size=int(tp["batch_size"]),
                    eval_batch_size=max(4096, int(tp["eval_batch_size"])),
                    max_epochs=2 if quick else int(tp["max_epochs"]),
                    patience=1 if quick else int(tp["patience"]),
                    grad_clip_norm=float(tp["grad_clip_norm"]),
                    min_delta=float(tp["min_delta"]),
                    epoch_budget_sec=float(lstm_cfg.get("epoch_budget_sec", 600.0)),
                    seed=int(seed),
                    checkpoint_path=ckpt_exp2_dir / f"pct{pct_int}_lstm_seed{seed}.pt",
                    stride_train=1,
                    deterministic=True,
                    name="lstm",
                )
                t_fl0 = time.perf_counter()
                fr_lstm.fit([(x_tr, y_tr)], [(x_va, y_va)])
                fr_lstm.fit_time_sec = float(time.perf_counter() - t_fl0)

            for m_key, m_obj in (("hankel_dmd_global", fr_dmd), ("lstm", fr_lstm)):
                s_df, pe_df = evaluate_with_common_metric(
                    model=m_obj, store=store, pooled_stds=pooled_stds, split="test", seed=seed, scope="unified", horizons=horizons, allow_test=True
                )
                pe_sub = pe_df[pe_df["metric"].isin(["rmse_common", "rmse_common_cum", "rmse", "rmse_cum"])].copy()
                pe_sub["series"] = "frozen"
                pe_sub["pct"] = pct_int
                pe_sub["n_train_engines"] = n_train_eng
                pe_sub["model"] = m_key
                pe_rows.append(pe_sub)
                for h_val in horizons:
                    for met in ("rmse_common", "rmse_common_cum", "rmse", "rmse_cum"):
                        val = float(s_df[(s_df["metric"] == met) & (s_df["horizon"] == h_val)]["value"].iloc[0])
                        raw_rows.append(
                            {
                                "series": "frozen",
                                "seed": seed,
                                "pct": pct_int,
                                "fraction": frac,
                                "n_train_engines": n_train_eng,
                                "model": m_key,
                                "metric": met,
                                "horizon": h_val,
                                "value": val,
                                "fit_time_sec": float(getattr(m_obj, "fit_time_sec", 0.0)),
                                "tuning_time_sec": 0.0,
                            }
                        )

            # ---- Series B (Secondary): VAL-RETUNED hyperparameters ----
            rt_dmd, dmd_info = tune_global_dmd_on_val(
                train_trajs=sub_trajs,
                x_val_tune=x_va_tune,
                y_val_tune=y_va_tune,
                ds_val_tune=ds_val_tune,
                val_tune_eng_positions=val_tune_positions,
                dmd_grid=e2_cfg["dmd_tune_grid"],
                max_h=max_h,
                n_target_features=store.n_sensor_features,
                quick=quick,
            )
            rt_lstm, lstm_info = tune_lstm_on_val(
                x_tr=x_tr,
                y_tr=y_tr,
                x_va=x_va,
                y_va=y_va,
                val_eng_positions=val_eng_positions,
                lstm_grid=e2_cfg["lstm_tune_grid"],
                base_lstm_cfg=lstm_cfg,
                seed=seed,
                max_h=max_h,
                n_features=store.n_sensor_features,
                quick=quick,
            )

            tune_rows.append(
                {
                    "seed": seed,
                    "pct": pct_int,
                    "n_train_engines": n_train_eng,
                    "model": "hankel_dmd_global",
                    "chosen_q": int(dmd_info["q"]),
                    "chosen_rank": str(dmd_info["rank"]),
                    "chosen_reg": float(dmd_info["reg"]),
                    "chosen_global_scope": str(dmd_info["global_scope"]),
                    "chosen_hidden_size": -1,
                    "chosen_dropout": -1.0,
                    "chosen_learning_rate": -1.0,
                    "val_rmse_cum20": float(dmd_info["val_rmse_cum20"]),
                    "tuning_time_sec": float(dmd_info["tuning_time_sec"]),
                    "fit_time_sec": float(dmd_info["fit_time_sec"]),
                    "n_candidates_evaluated": int(dmd_info["n_candidates_evaluated"]),
                }
            )
            tune_rows.append(
                {
                    "seed": seed,
                    "pct": pct_int,
                    "n_train_engines": n_train_eng,
                    "model": "lstm",
                    "chosen_q": -1,
                    "chosen_rank": "none",
                    "chosen_reg": -1.0,
                    "chosen_global_scope": "none",
                    "chosen_hidden_size": int(lstm_info["hidden_size"]),
                    "chosen_dropout": float(lstm_info["dropout"]),
                    "chosen_learning_rate": float(lstm_info["learning_rate"]),
                    "val_rmse_cum20": float(lstm_info["val_rmse_cum20"]),
                    "tuning_time_sec": float(lstm_info["tuning_time_sec"]),
                    "fit_time_sec": float(lstm_info["fit_time_sec"]),
                    "n_candidates_evaluated": int(lstm_info["n_candidates_evaluated"]),
                }
            )

            for m_key, m_obj, info_d in (
                ("hankel_dmd_global", rt_dmd, dmd_info),
                ("lstm", rt_lstm, lstm_info),
            ):
                s_df, pe_df = evaluate_with_common_metric(
                    model=m_obj, store=store, pooled_stds=pooled_stds, split="test", seed=seed, scope="unified", horizons=horizons, allow_test=True
                )
                pe_sub = pe_df[pe_df["metric"].isin(["rmse_common", "rmse_common_cum", "rmse", "rmse_cum"])].copy()
                pe_sub["series"] = "retuned"
                pe_sub["pct"] = pct_int
                pe_sub["n_train_engines"] = n_train_eng
                pe_sub["model"] = m_key
                pe_rows.append(pe_sub)
                for h_val in horizons:
                    for met in ("rmse_common", "rmse_common_cum", "rmse", "rmse_cum"):
                        val = float(s_df[(s_df["metric"] == met) & (s_df["horizon"] == h_val)]["value"].iloc[0])
                        raw_rows.append(
                            {
                                "series": "retuned",
                                "seed": seed,
                                "pct": pct_int,
                                "fraction": frac,
                                "n_train_engines": n_train_eng,
                                "model": m_key,
                                "metric": met,
                                "horizon": h_val,
                                "value": val,
                                "fit_time_sec": float(info_d["fit_time_sec"]),
                                "tuning_time_sec": float(info_d["tuning_time_sec"]),
                            }
                        )

            LOGGER.info(
                "Exp 2 | seed=%d pct=%d%% (%d train eng) | DMD val=%.4f (%s,q=%s,r=%s,reg=%s,tune=%.1fs) | LSTM val=%.4f (h=%d,d=%.1f,lr=%.0e,tune=%.1fs)",
                seed,
                pct_int,
                n_train_eng,
                dmd_info["val_rmse_cum20"],
                dmd_info["global_scope"],
                dmd_info["q"],
                dmd_info["rank"],
                dmd_info["reg"],
                dmd_info["tuning_time_sec"],
                lstm_info["val_rmse_cum20"],
                lstm_info["hidden_size"],
                lstm_info["dropout"],
                lstm_info["learning_rate"],
                lstm_info["tuning_time_sec"],
            )

    raw_df = pd.DataFrame(raw_rows)
    ref_raw_df = pd.DataFrame(ref_raw_rows)
    tune_df = pd.DataFrame(tune_rows)
    pe_all = pd.concat(pe_rows, ignore_index=True)

    # Zero-train reference summaries
    ref_df = (
        ref_raw_df.groupby(["model", "metric", "horizon"], as_index=False)
        .agg(n_seeds=("seed", "nunique"), rmse_mean=("value", "mean"), rmse_std=("value", "std"))
        .sort_values(["metric", "horizon", "model"])
        .reset_index(drop=True)
    )
    ref_df["rmse_std"] = ref_df["rmse_std"].fillna(0.0)

    pers_by_seed = (
        ref_raw_df[ref_raw_df["model"] == "persistence"]
        .set_index(["seed", "metric", "horizon"])["value"]
    )
    raw_df["pers_value"] = [
        float(pers_by_seed.loc[(r.seed, r.metric, r.horizon)]) for r in raw_df.itertuples(index=False)
    ]
    raw_df["skill_vs_persistence"] = compute_skill_vs_persistence(
        raw_df["value"].to_numpy(dtype=np.float64), raw_df["pers_value"].to_numpy(dtype=np.float64)
    )

    sum_df = (
        raw_df.groupby(["series", "pct", "fraction", "model", "metric", "horizon"], as_index=False)
        .agg(
            n_seeds=("seed", "nunique"),
            n_train_engines_mean=("n_train_engines", "mean"),
            rmse_mean=("value", "mean"),
            rmse_std=("value", "std"),
            skill_vs_persistence=("skill_vs_persistence", "mean"),
            fit_time_mean_sec=("fit_time_sec", "mean"),
            tuning_time_mean_sec=("tuning_time_sec", "mean"),
        )
        .sort_values(["series", "metric", "horizon", "model", "pct"])
        .reset_index(drop=True)
    )
    sum_df["rmse_std"] = sum_df["rmse_std"].fillna(0.0)
    unit_key = lambda m: "rmse" if m in ("rmse", "rmse_cum") else "rmse_common"
    floors = np.array([float(floor_lookup[("unified", unit_key(str(r.metric)))][0]) for r in sum_df.itertuples(index=False)])
    ex, ex_lo, ex_hi = compute_excess_error(sum_df["rmse_mean"].to_numpy(dtype=np.float64), floors, sens_pct)
    sum_df["floor"] = floors
    sum_df["excess_error"] = ex
    sum_df["excess_low"] = ex_lo
    sum_df["excess_high"] = ex_hi

    # Paired per-engine 95% bootstrap CIs (B=2000) of LSTM - Global DMD at every fraction
    bs_rows: list[dict[str, Any]] = []
    for (s_key, pct_val, met, h_val), grp in pe_all.groupby(["series", "pct", "metric", "horizon"]):
        if met not in ("rmse_common", "rmse_common_cum", "rmse", "rmse_cum"):
            continue
        avg_eng = grp.groupby(["engine_uid", "model"], as_index=False)["value"].mean()
        piv = avg_eng.pivot(index="engine_uid", columns="model", values="value").dropna(
            subset=["lstm", "hankel_dmd_global"]
        )
        diffs = (piv["lstm"] - piv["hankel_dmd_global"]).to_numpy(dtype=np.float64)
        mu, lo, hi, excl = paired_bootstrap_ci(
            diffs, n_resamples=int(bs_cfg["n_resamples"]), seed=int(bs_cfg["seed"]) + int(pct_val) + int(h_val)
        )
        n_lstm_wins = int(np.sum(diffs < 0.0))
        bs_rows.append(
            {
                "series": str(s_key),
                "pct": int(pct_val),
                "n_train_engines_mean": float(grp["n_train_engines"].mean()),
                "n_seeds": int(grp["seed"].nunique()),
                "n_unique_test_engines": int(len(diffs)),
                "metric": str(met),
                "horizon": int(h_val),
                "lstm_minus_dmd_global_mean": mu,
                "ci95_low": lo,
                "ci95_high": hi,
                "ci_excludes_zero": bool(excl),
                "n_lstm_wins": n_lstm_wins,
                "n_dmd_wins": int(len(diffs) - n_lstm_wins),
            }
        )
    bs_df = pd.DataFrame(bs_rows).sort_values(["series", "metric", "horizon", "pct"]).reset_index(drop=True)

    # First fraction where the 95% CI excludes zero (LSTM < Global DMD or vice versa; NO "crossover at X%")
    cross_rows: list[dict[str, Any]] = []
    for (s_key, met, h_val), grp in bs_df.groupby(["series", "metric", "horizon"]):
        g = grp.sort_values("pct")
        sig_rows = g[g["ci_excludes_zero"]]
        if sig_rows.empty:
            first_pct = -1
            first_eng = -1.0
            direction = "none"
            note = "none (no fraction where 95% CI excludes zero)"
        else:
            r0 = sig_rows.iloc[0]
            first_pct = int(r0["pct"])
            first_eng = float(r0["n_train_engines_mean"])
            direction = "LSTM < Global DMD" if float(r0["lstm_minus_dmd_global_mean"]) < 0.0 else "Global DMD < LSTM"
            note = f"first fraction CI excludes zero: {first_pct}% (~{int(round(first_eng))} eng, {direction})"
        # Also track first fraction where LSTM specifically outperforms (CI upper < 0)
        sig_lstm = g[g["ci95_high"] < 0.0]
        lstm_first_pct = int(sig_lstm.iloc[0]["pct"]) if not sig_lstm.empty else -1
        cross_rows.append(
            {
                "series": str(s_key),
                "metric": str(met),
                "horizon": int(h_val),
                "first_pct_ci_excludes_zero": first_pct,
                "first_n_train_engines": first_eng,
                "direction_at_first": direction,
                "first_pct_lstm_better_ci": lstm_first_pct,
                "first_fraction_note": note,
            }
        )
    cross_df = pd.DataFrame(cross_rows)

    p_raw = results_dir / "exp2_training_fraction_raw.csv"
    p_sum = results_dir / "exp2_training_fraction.csv"
    p_pe = results_dir / "exp2_training_fraction_per_engine.csv"
    p_bs = results_dir / "exp2_bootstrap_ci.csv"
    p_ref = results_dir / "exp2_references.csv"
    p_tune = results_dir / "exp2_retuning_val.csv"
    p_crs = results_dir / "exp2_crossover.csv"

    append_provenance(raw_df, git_commit, config_hash).to_csv(p_raw, index=False)
    append_provenance(sum_df, git_commit, config_hash).to_csv(p_sum, index=False)
    append_provenance(pe_all, git_commit, config_hash).to_csv(p_pe, index=False)
    append_provenance(bs_df, git_commit, config_hash).to_csv(p_bs, index=False)
    append_provenance(ref_df, git_commit, config_hash).to_csv(p_ref, index=False)
    append_provenance(tune_df, git_commit, config_hash).to_csv(p_tune, index=False)
    append_provenance(cross_df, git_commit, config_hash).to_csv(p_crs, index=False)

    p_fig = plot_exp2(sum_df, ref_df, bs_df, cross_df, fig_dir / "exp2_training_fraction.png")
    runtime_sec = float(time.perf_counter() - t0)
    LOGGER.info("Exp 2 complete in %.2fs (quick=%s)", runtime_sec, quick)
    return {
        "raw": p_raw,
        "summary": p_sum,
        "per_engine": p_pe,
        "bootstrap": p_bs,
        "references": p_ref,
        "tuning": p_tune,
        "crossover": p_crs,
        "figure": p_fig,
        "runtime_sec": runtime_sec,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Experiment 2 (Stage 7D): Training-Set Fraction + Retuning.")
    parser.add_argument("--quick", action="store_true", help="Smoke test on seed 0 & reduced grids.")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    out = run_exp2(quick=args.quick)
    print(f"Exp 2 finished in {out['runtime_sec']:.2f}s -> {out['summary']}")


if __name__ == "__main__":
    main()
