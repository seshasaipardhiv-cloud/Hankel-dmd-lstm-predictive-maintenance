"""Experiment 7 (Stage 7C): Truncated-engine ablation using ONE shared TRAIN-full scaler + bootstrap CIs."""

from __future__ import annotations

import argparse
import logging
import sys
import time
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from experiments.common import (
    append_provenance,
    fit_frozen_models,
    get_provenance,
    load_experiment_configs,
)
from experiments.domain_stores import build_exp7_shared_scaler_stores
from experiments.eval_common import (
    compute_pooled_train_sensor_stds,
    evaluate_with_common_metric,
    paired_bootstrap_ci,
)
from experiments.exp2_training_fraction import verify_nested_subsets
from src.data.unified import load_unified_cmapss
from src.utils.config import resolve_path

LOGGER = logging.getLogger("hankel_vs_lstm")


def _compute_paired_ci_table(
    pe_a: pd.DataFrame,
    pe_b: pd.DataFrame,
    seeds: list[int],
    n_resamples: int,
    boot_seed: int,
    ci_level: float,
    group_cols_a: list[str],
    group_cols_b: list[str] | None = None,
) -> list[dict[str, Any]]:
    """Pair engine errors across conditions (a minus b), seed-average per engine, and bootstrap CI."""
    if pe_a.empty or pe_b.empty:
        return []
    m_cols = ["model", "horizon", "metric"]
    # Per-seed pairing first to count seeds where condition a beats b (< 0)
    merged_seed = pd.merge(
        pe_a[["seed", "engine_uid", *m_cols, "value"]],
        pe_b[["seed", "engine_uid", *m_cols, "value"]],
        on=["seed", "engine_uid", *m_cols],
        suffixes=("_a", "_b"),
    )
    if merged_seed.empty:
        return []
    merged_seed["diff"] = merged_seed["value_a"] - merged_seed["value_b"]

    rows: list[dict[str, Any]] = []
    for (m_key, h_val, met_name), grp in merged_seed.groupby(m_cols, sort=True):
        # Count seeds where condition a beats condition b cleanly
        seed_means = grp.groupby("seed")["diff"].mean()
        n_seeds_a_better = int((seed_means < 0.0).sum())
        n_seeds_present = int(len(seed_means))

        # Seed-averaged error per unique engine_uid -> independent bootstrap over test engines
        eng_avg = grp.groupby("engine_uid", as_index=False)[["value_a", "value_b", "diff"]].mean()
        mean_diff, ci_lo, ci_hi, excl_zero = paired_bootstrap_ci(
            eng_avg["diff"].to_numpy(dtype=np.float64),
            n_resamples=n_resamples,
            seed=boot_seed + int(h_val),
            ci_level=ci_level,
        )
        mean_a = float(eng_avg["value_a"].mean())
        mean_b = float(eng_avg["value_b"].mean())
        pct_chg = (100.0 * mean_diff / mean_b) if mean_b != 0.0 else 0.0
        rows.append(
            {
                "model": str(m_key),
                "horizon": int(h_val),
                "metric": str(met_name),
                "n_seeds": n_seeds_present,
                "n_seeds_with_better": n_seeds_a_better,
                "n_unique_test_engines": int(len(eng_avg)),
                "value_with_mean": mean_a,
                "value_without_mean": mean_b,
                "mean_diff": mean_diff,
                "ci95_low": ci_lo,
                "ci95_high": ci_hi,
                "ci_excludes_zero": bool(excl_zero),
                "pct_change": pct_chg,
            }
        )
    return rows


def plot_exp7(
    sum_df: pd.DataFrame,
    delta_df: pd.DataFrame,
    out_path: Path,
) -> Path:
    """Plot rmse_common_cum20 learning curve and paired per-engine difference with 95% bootstrap CIs."""
    plt.rcParams.update({
        "figure.dpi": 135,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "font.size": 9.5,
    })
    fig, (ax_lc, ax_ci) = plt.subplots(1, 2, figsize=(15.2, 5.3))

    lc_sub = sum_df[(sum_df["metric"] == "rmse_common_cum") & (sum_df["horizon"] == 20)]
    styles = [
        ("hankel_dmd_global_per_dataset", "with_truncated", "#2f855a", "-", "s", "Global DMD (with trunc.)"),
        ("hankel_dmd_global_per_dataset", "without_truncated", "#68d391", "--", "s", "Global DMD (full only)"),
        ("lstm", "with_truncated", "#c53030", "-", "o", "LSTM (with trunc.)"),
        ("lstm", "without_truncated", "#fc8181", "--", "o", "LSTM (full only)"),
    ]
    for m_key, tmode, col, ls, mk, lbl in styles:
        d = lc_sub[(lc_sub["model"] == m_key) & (lc_sub["train_mode"] == tmode)].sort_values("pct")
        xs = d["n_train_engines_mean"].to_numpy()
        mu = d["value_mean"].to_numpy()
        sd = d["value_std"].to_numpy()
        ax_lc.plot(xs, mu, linestyle=ls, marker=mk, markersize=5.2, linewidth=2.0, color=col, label=lbl)
        ax_lc.fill_between(xs, mu - sd, mu + sd, color=col, alpha=0.12)

    for r_key, r_lbl, col, ls in (
        ("hankel_dmd_local", "Local DMD (no train)", "#2b6cb0", "-."),
        ("linear_trend", "LinearTrend (no train)", "#d69e2e", "--"),
        ("persistence", "Persistence (no train)", "#718096", ":"),
    ):
        r_rows = lc_sub[(lc_sub["model"] == r_key) & (lc_sub["train_mode"] == "with_truncated")]
        if not r_rows.empty:
            ax_lc.axhline(float(r_rows["value_mean"].iloc[0]), linestyle=ls, linewidth=1.4, color=col, label=r_lbl)

    ax_lc.set_xscale("log")
    ax_lc.set_xlabel("Training engines count (log scale; IDENTICAL full-only scaler)")
    ax_lc.set_ylabel("Cumulative Common-Scale RMSE (h=1..20)")
    ax_lc.set_title("Exp 7: Shared-Scaler Learning Curves (± 1 SD)", fontweight="bold")
    ymin, ymax = ax_lc.get_ylim()
    ax_lc.set_ylim(ymin, ymax + 0.015)
    ax_lc.grid(alpha=0.25)
    ax_lc.legend(frameon=False, fontsize=7.6, ncol=2, loc="upper right")

    # Right panel: Paired delta (with - without) on rmse_common h=20 across pct with 95% bootstrap CI
    ci_sub = delta_df[
        (delta_df["metric"] == "rmse_common")
        & (delta_df["horizon"] == 20)
        & (delta_df["model"].isin(["lstm", "hankel_dmd_global_per_dataset"]))
    ].sort_values("pct")
    pcts = sorted(ci_sub["pct"].unique().tolist())
    x = np.arange(len(pcts), dtype=np.float64)
    w = 0.25
    ax_ci.axhline(0.0, color="#2d3748", linestyle="--", linewidth=1.2)
    for idx_m, (m_key, m_lbl, col) in enumerate(
        [("hankel_dmd_global_per_dataset", "Global DMD (with - without)", "#2f855a"), ("lstm", "LSTM (with - without)", "#c53030")]
    ):
        sub_m = ci_sub[ci_sub["model"] == m_key].set_index("pct")
        means = np.array([float(sub_m.loc[p, "mean_diff"]) for p in pcts])
        err_lo = means - np.array([float(sub_m.loc[p, "ci95_low"]) for p in pcts])
        err_hi = np.array([float(sub_m.loc[p, "ci95_high"]) for p in pcts]) - means
        ax_ci.errorbar(
            x + (idx_m - 0.5) * w,
            means,
            yerr=[np.maximum(0.0, err_lo), np.maximum(0.0, err_hi)],
            fmt="o",
            markersize=6.0,
            capsize=4.0,
            linewidth=2.0,
            color=col,
            label=m_lbl,
        )

    ax_ci.set_xticks(x)
    ax_ci.set_xticklabels([f"{int(p)}%" for p in pcts], fontweight="bold")
    ax_ci.set_xlabel("Nested Split Fraction (truncated adds ~2× engines)")
    ax_ci.set_ylabel("Paired Δ rmse_common at h=20 (< 0 favors with_truncated)")
    ax_ci.set_title("Paired Engine Difference & 95% Bootstrap CI (h=20)", fontweight="bold")
    ax_ci.grid(axis="y", alpha=0.25)
    ax_ci.legend(frameon=False, fontsize=8.2, loc="lower right")

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def run_exp7(
    quick: bool = False,
    output_dir: Path | None = None,
    figures_dir: Path | None = None,
) -> dict[str, Any]:
    """Execute Stage 7C Experiment 7 using ONE TRAIN-full scaler across both conditions."""
    t0 = time.perf_counter()
    root, base_cfg, dmd_cfg, lstm_cfg, exp_cfg = load_experiment_configs(exp_config_name="experiments_7c.yaml")
    git_commit, config_hash = get_provenance(root, exp_config_rel="configs/experiments_7c.yaml")

    results_dir = output_dir if output_dir is not None else (root / "results")
    fig_dir = figures_dir if figures_dir is not None else resolve_path(base_cfg, "figures_dir")
    results_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = resolve_path(base_cfg, "checkpoints_dir") / "exp7c"

    e7_cfg = exp_cfg["experiment_7"]
    seeds = [int(s) for s in (e7_cfg["quick_seeds"] if quick else e7_cfg["seeds"])]
    fracs = e7_cfg["quick_fractions"] if quick else e7_cfg["fractions"]
    pct_keys = [str(int(round(float(f) * 100))) for f in fracs]
    horizons = tuple(int(h) for h in e7_cfg["horizons"])
    trainable_models = tuple(str(m) for m in e7_cfg["trainable_models"])
    ref_models = tuple(str(m) for m in e7_cfg["reference_models"])
    n_boot = int(e7_cfg.get("bootstrap_resamples", 2000))
    boot_seed = int(e7_cfg.get("bootstrap_seed", 2026))
    ci_level = float(e7_cfg.get("ci_level", 0.95))
    max_h = int(base_cfg["windowing"]["max_horizon"])

    df = load_unified_cmapss()
    raw_rows: list[dict[str, Any]] = []
    pe_all_parts: list[pd.DataFrame] = []

    for seed in seeds:
        store_with, store_without, eval_uids = build_exp7_shared_scaler_stores(seed=seed, unified_df=df)
        if store_with.scaler_params != store_without.scaler_params:
            raise AssertionError("Exp 7 Stage 7C requires IDENTICAL scaler_params across both conditions!")
        if eval_uids != sorted(store_without.split_dict["test"]):
            raise AssertionError("Evaluation engine lists differ across conditions!")
        if any("_test_" in u for u in store_without.split_dict["train"]) or any("_test_" in u for u in store_without.split_dict["val"]):
            raise AssertionError("without_truncated unexpectedly contains truncated engines!")

        verify_nested_subsets(store_with.split_dict, pct_keys)
        verify_nested_subsets(store_without.split_dict, pct_keys)
        pooled_stds = compute_pooled_train_sensor_stds(
            seed=seed, sensor_cols=store_without.sensor_cols, unified_df=df
        )
        eval_filter = {"engine_uids": eval_uids}

        for tmode, use_flag, store in (
            ("with_truncated", True, store_with),
            ("without_truncated", False, store_without),
        ):
            train_idx_df = store.build_window_index(horizon=max_h, split="train")

            # Zero-train reference models evaluated once at pct=100
            ref_fitted = fit_frozen_models(
                store=store,
                seed=seed,
                base_cfg=base_cfg,
                dmd_cfg=dmd_cfg,
                lstm_cfg_best=lstm_cfg,
                ckpt_dir=ckpt_dir,
                tag=f"{tmode}_refs_shared",
                model_names=ref_models,
            )
            for m_key, model in ref_fitted.items():
                s_df, pe_df = evaluate_with_common_metric(
                    model=model,
                    store=store,
                    pooled_stds=pooled_stds,
                    split="test",
                    seed=seed,
                    scope="unified",
                    filters=eval_filter,
                    horizons=horizons,
                    allow_test=True,
                )
                pe_df["train_mode"] = tmode
                pe_df["pct"] = 100
                pe_all_parts.append(pe_df)
                for r in s_df.itertuples(index=False):
                    raw_rows.append(
                        {
                            "seed": seed,
                            "train_mode": tmode,
                            "use_truncated_for_forecasting": use_flag,
                            "pct": 100,
                            "n_train_engines": len(store.split_dict["train"]),
                            "n_train_full_engines": sum("_train_" in u for u in store.split_dict["train"]),
                            "n_train_trunc_engines": sum("_test_" in u for u in store.split_dict["train"]),
                            "n_train_windows": int(len(train_idx_df)),
                            "n_test_engines": int(r.n_engines),
                            "n_test_windows": int(r.n_windows),
                            "model": m_key,
                            "horizon": int(r.horizon),
                            "metric": str(r.metric),
                            "value": float(r.value),
                            "fit_time_sec": float(r.fit_time_sec),
                        }
                    )

            for pct_k in pct_keys:
                sub_uids = {str(u) for u in store.split_dict["train_subsets"][pct_k]}
                sub_win_df = train_idx_df[train_idx_df["engine_uid"].isin(sub_uids)]
                fitted = fit_frozen_models(
                    store=store,
                    seed=seed,
                    base_cfg=base_cfg,
                    dmd_cfg=dmd_cfg,
                    lstm_cfg_best=lstm_cfg,
                    ckpt_dir=ckpt_dir,
                    tag=f"{tmode}_shared_pct{pct_k}",
                    model_names=trainable_models,
                    train_uid_filter=sub_uids,
                )
                for m_key, model in fitted.items():
                    s_df, pe_df = evaluate_with_common_metric(
                        model=model,
                        store=store,
                        pooled_stds=pooled_stds,
                        split="test",
                        seed=seed,
                        scope="unified",
                        filters=eval_filter,
                        horizons=horizons,
                        allow_test=True,
                    )
                    pe_df["train_mode"] = tmode
                    pe_df["pct"] = int(pct_k)
                    pe_all_parts.append(pe_df)
                    for r in s_df.itertuples(index=False):
                        raw_rows.append(
                            {
                                "seed": seed,
                                "train_mode": tmode,
                                "use_truncated_for_forecasting": use_flag,
                                "pct": int(pct_k),
                                "n_train_engines": len(sub_uids),
                                "n_train_full_engines": sum("_train_" in u for u in sub_uids),
                                "n_train_trunc_engines": sum("_test_" in u for u in sub_uids),
                                "n_train_windows": int(len(sub_win_df)),
                                "n_test_engines": int(r.n_engines),
                                "n_test_windows": int(r.n_windows),
                                "model": m_key,
                                "horizon": int(r.horizon),
                                "metric": str(r.metric),
                                "value": float(r.value),
                                "fit_time_sec": float(r.fit_time_sec),
                            }
                        )

    raw_df = append_provenance(pd.DataFrame(raw_rows), git_commit, config_hash)
    pe_all_df = pd.concat(pe_all_parts, ignore_index=True)

    sum_df = (
        raw_df.groupby(["train_mode", "use_truncated_for_forecasting", "pct", "model", "horizon", "metric"], as_index=False)
        .agg(
            n_seeds=("seed", "nunique"),
            n_train_engines_mean=("n_train_engines", "mean"),
            n_train_full_mean=("n_train_full_engines", "mean"),
            n_train_trunc_mean=("n_train_trunc_engines", "mean"),
            n_train_windows_mean=("n_train_windows", "mean"),
            n_test_engines_mean=("n_test_engines", "mean"),
            n_test_windows_mean=("n_test_windows", "mean"),
            value_mean=("value", "mean"),
            value_std=("value", "std"),
            fit_time_sec_mean=("fit_time_sec", "mean"),
        )
    )
    sum_df["value_std"] = sum_df["value_std"].fillna(0.0)
    sum_df = append_provenance(sum_df, git_commit, config_hash)

    # Paired bootstrap CIs per pct across unique held-out full-run test engines
    delta_rows: list[dict[str, Any]] = []
    for pct_int in [int(k) for k in pct_keys]:
        pe_w = pe_all_df[(pe_all_df["train_mode"] == "with_truncated") & (pe_all_df["pct"] == pct_int)]
        pe_wo = pe_all_df[(pe_all_df["train_mode"] == "without_truncated") & (pe_all_df["pct"] == pct_int)]
        ci_list = _compute_paired_ci_table(
            pe_w, pe_wo, seeds=seeds, n_resamples=n_boot, boot_seed=boot_seed + pct_int, ci_level=ci_level,
            group_cols_a=[],
        )
        n_tr_w = float(raw_df[(raw_df["train_mode"] == "with_truncated") & (raw_df["pct"] == pct_int)]["n_train_engines"].mean())
        n_tr_wo = float(raw_df[(raw_df["train_mode"] == "without_truncated") & (raw_df["pct"] == pct_int)]["n_train_engines"].mean())
        for item in ci_list:
            delta_rows.append(
                {
                    "pct": pct_int,
                    "n_train_with_mean": n_tr_w,
                    "n_train_without_mean": n_tr_wo,
                    **item,
                }
            )
    delta_df = append_provenance(pd.DataFrame(delta_rows), git_commit, config_hash)

    # Matched total-engine budget (~496): with_truncated pct=50 vs without_truncated pct=100
    mb_rows: list[dict[str, Any]] = []
    pe_w50 = pe_all_df[(pe_all_df["train_mode"] == "with_truncated") & (pe_all_df["pct"] == 50) & (pe_all_df["model"].isin(trainable_models))]
    pe_wo100 = pe_all_df[(pe_all_df["train_mode"] == "without_truncated") & (pe_all_df["pct"] == 100) & (pe_all_df["model"].isin(trainable_models))]
    if not pe_w50.empty and not pe_wo100.empty:
        ci_mb = _compute_paired_ci_table(
            pe_w50, pe_wo100, seeds=seeds, n_resamples=n_boot, boot_seed=boot_seed + 999, ci_level=ci_level,
            group_cols_a=[],
        )
        n_tr_w50 = float(raw_df[(raw_df["train_mode"] == "with_truncated") & (raw_df["pct"] == 50)]["n_train_engines"].mean())
        n_tr_wo100 = float(raw_df[(raw_df["train_mode"] == "without_truncated") & (raw_df["pct"] == 100)]["n_train_engines"].mean())
        for item in ci_mb:
            mb_rows.append(
                {
                    "comparison": "with_50pct_mixed_vs_without_100pct_full",
                    "n_train_with50_mean": n_tr_w50,
                    "n_train_without100_mean": n_tr_wo100,
                    **item,
                }
            )
    mb_df = append_provenance(pd.DataFrame(mb_rows), git_commit, config_hash) if mb_rows else pd.DataFrame()

    p_raw = results_dir / "exp7_truncated_raw.csv"
    p_sum = results_dir / "exp7_truncated_summary.csv"
    p_del = results_dir / "exp7_truncated_deltas.csv"
    p_mb = results_dir / "exp7_matched_budget.csv"
    raw_df.to_csv(p_raw, index=False)
    sum_df.to_csv(p_sum, index=False)
    delta_df.to_csv(p_del, index=False)
    mb_df.to_csv(p_mb, index=False)

    fig_path = plot_exp7(sum_df, delta_df, fig_dir / "exp7_truncated_ablation.png")
    elapsed = float(time.perf_counter() - t0)
    LOGGER.info("Exp 7 (Stage 7C) finished in %.2fs -> %s", elapsed, p_sum)
    return {
        "raw_csv": p_raw,
        "summary_csv": p_sum,
        "deltas_csv": p_del,
        "matched_budget_csv": p_mb,
        "figure": fig_path,
        "runtime_sec": elapsed,
    }


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
    parser = argparse.ArgumentParser(description="Run Stage 7C Experiment 7.")
    parser.add_argument("--quick", action="store_true", help="Run 1 seed & reduced fractions smoke run.")
    args = parser.parse_args()
    out = run_exp7(quick=args.quick)
    print(f"Exp 7 complete in {out['runtime_sec']:.2f}s | {out['summary_csv']}")


if __name__ == "__main__":
    main()
