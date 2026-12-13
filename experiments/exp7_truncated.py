"""Experiment 7: Truncated-engine ablation on fixed full run-to-failure held-out test engines."""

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
from experiments.domain_stores import build_truncated_ablation_store
from experiments.exp2_training_fraction import verify_nested_subsets
from src.data.unified import load_unified_cmapss
from src.eval.harness import run_evaluation
from src.utils.config import resolve_path

LOGGER = logging.getLogger("hankel_vs_lstm")


def plot_exp7(
    sum_df: pd.DataFrame,
    out_path: Path,
) -> Path:
    """Plot Exp 7 learning curves (with vs without truncated) and 100%-split model comparison."""
    plt.rcParams.update({
        "figure.dpi": 135,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "font.size": 9.5,
    })
    fig, (ax_lc, ax_bar) = plt.subplots(1, 2, figsize=(15.0, 5.2))

    # Left panel: rmse_cum20 learning curve vs training engines (log x-axis)
    lc_sub = sum_df[(sum_df["metric"] == "rmse_cum") & (sum_df["horizon"] == 20)]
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

    ref_styles = [
        ("hankel_dmd_local", "Local DMD (no train)", "#2b6cb0", "-."),
        ("linear_trend", "LinearTrend (no train)", "#d69e2e", "--"),
        ("persistence", "Persistence (no train)", "#718096", ":"),
    ]
    for r_key, r_lbl, col, ls in ref_styles:
        r_rows = lc_sub[(lc_sub["model"] == r_key) & (lc_sub["train_mode"] == "with_truncated")]
        if not r_rows.empty:
            ax_lc.axhline(float(r_rows["value_mean"].iloc[0]), linestyle=ls, linewidth=1.4, color=col, label=r_lbl)

    ax_lc.set_xscale("log")
    ax_lc.set_xlabel("Training engines count (log scale)")
    ax_lc.set_ylabel("Cumulative Test RMSE (h=1..20, full-run test)")
    ax_lc.set_title("Exp 7: Training Size & Truncated Trajectories (± 1 SD)", fontweight="bold")
    _, lc_ymax = ax_lc.get_ylim()
    lc_ymin, _ = ax_lc.get_ylim()
    ax_lc.set_ylim(lc_ymin, lc_ymax + 0.008)
    ax_lc.grid(alpha=0.25)
    ax_lc.legend(frameon=False, fontsize=7.6, ncol=2, loc="upper right")

    # Right panel: 100%-split h=20 RMSE across all 5 models (with vs without truncated)
    bar_models = [
        ("persistence", "Persist."),
        ("linear_trend", "LinTrend"),
        ("hankel_dmd_local", "DMD Loc"),
        ("hankel_dmd_global_per_dataset", "DMD Glo"),
        ("lstm", "LSTM"),
    ]
    b100 = sum_df[(sum_df["pct"] == 100) & (sum_df["metric"] == "rmse") & (sum_df["horizon"] == 20)]
    x = np.arange(len(bar_models), dtype=np.float64)
    w = 0.34
    for idx_m, (tmode, col, lbl) in enumerate(
        [
            ("with_truncated", "#2b6cb0", "With Truncated (train ~991)"),
            ("without_truncated", "#ed8936", "Full-Run Only (train ~496)"),
        ]
    ):
        sub_m = b100[b100["train_mode"] == tmode].set_index("model")
        ys = [float(sub_m.loc[k, "value_mean"]) for k, _ in bar_models]
        es = [float(sub_m.loc[k, "value_std"]) for k, _ in bar_models]
        ax_bar.bar(x + (idx_m - 0.5) * w, ys, width=w, color=col, yerr=es, capsize=2.5, label=lbl)

    ax_bar.set_xticks(x)
    ax_bar.set_xticklabels([lbl for _, lbl in bar_models], fontweight="bold")
    ax_bar.set_ylabel("Normalized RMSE at h=20 (same full-run test set)")
    ax_bar.set_title("100% Split: With vs Without Truncated Train Engines", fontweight="bold")
    _, by_max = ax_bar.get_ylim()
    ax_bar.set_ylim(0.0, by_max * 1.18)
    ax_bar.grid(axis="y", alpha=0.25)
    ax_bar.legend(frameon=False, fontsize=8.2, loc="upper left")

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
    """Execute Experiment 7 comparing training with vs without truncated engines on identical test engines."""
    t0 = time.perf_counter()
    root, base_cfg, dmd_cfg, lstm_cfg, exp_cfg = load_experiment_configs(exp_config_name="experiments_5_8.yaml")
    git_commit, config_hash = get_provenance(root, exp_config_rel="configs/experiments_5_8.yaml")

    results_dir = output_dir if output_dir is not None else (root / "results")
    fig_dir = figures_dir if figures_dir is not None else resolve_path(base_cfg, "figures_dir")
    results_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = resolve_path(base_cfg, "checkpoints_dir") / "exp7"

    e7_cfg = exp_cfg["experiment_7"]
    seeds = [int(s) for s in (e7_cfg["quick_seeds"] if quick else e7_cfg["seeds"])]
    fracs = e7_cfg["quick_fractions"] if quick else e7_cfg["fractions"]
    pct_keys = [str(int(round(float(f) * 100))) for f in fracs]
    horizons = tuple(int(h) for h in e7_cfg["horizons"])
    trainable_models = tuple(str(m) for m in e7_cfg["trainable_models"])
    ref_models = tuple(str(m) for m in e7_cfg["reference_models"])
    max_h = int(base_cfg["windowing"]["max_horizon"])

    df = load_unified_cmapss()
    raw_rows: list[dict[str, Any]] = []

    for seed in seeds:
        store_with, eval_uids_with = build_truncated_ablation_store(seed=seed, use_truncated=True, unified_df=df)
        store_without, eval_uids_without = build_truncated_ablation_store(seed=seed, use_truncated=False, unified_df=df)

        if eval_uids_with != eval_uids_without:
            raise AssertionError("Evaluation engine list must be identical across with_truncated and without_truncated.")
        if any("_test_" in u for u in store_without.split_dict["train"]):
            raise AssertionError("without_truncated train split unexpectedly contains truncated engines!")
        if any("_test_" in u for u in store_without.split_dict["val"]):
            raise AssertionError("without_truncated val split unexpectedly contains truncated engines!")

        verify_nested_subsets(store_with.split_dict, pct_keys)
        verify_nested_subsets(store_without.split_dict, pct_keys)

        eval_filter = {"engine_uids": eval_uids_with}
        eval_counts: dict[str, tuple[int, int]] = {}

        for tmode, use_flag, store in (
            ("with_truncated", True, store_with),
            ("without_truncated", False, store_without),
        ):
            train_idx_df = store.build_window_index(horizon=max_h, split="train")

            # Evaluate zero-training-data baselines once at pct=100 for this mode/scaler
            ref_fitted = fit_frozen_models(
                store=store,
                seed=seed,
                base_cfg=base_cfg,
                dmd_cfg=dmd_cfg,
                lstm_cfg_best=lstm_cfg,
                ckpt_dir=ckpt_dir,
                tag=f"{tmode}_refs",
                model_names=ref_models,
            )
            for m_key, model in ref_fitted.items():
                s_df, _ = run_evaluation(
                    model=model,
                    split="test",
                    seed=seed,
                    scope="unified",
                    filters=eval_filter,
                    allow_test=True,
                    store=store,
                    group_by=(),
                )
                sub = s_df[
                    (s_df["sensor"] == "mean")
                    & (s_df["horizon"].isin(horizons))
                    & (s_df["metric"].isin(["rmse", "rmse_cum", "rmse_orig_scale"]))
                ]
                for r in sub.itertuples(index=False):
                    eval_counts[tmode] = (int(r.n_engines), int(r.n_windows))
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
                n_tr_full = sum("_train_" in u for u in sub_uids)
                n_tr_trunc = sum("_test_" in u for u in sub_uids)
                n_tr_wins = int(len(sub_win_df))

                fitted = fit_frozen_models(
                    store=store,
                    seed=seed,
                    base_cfg=base_cfg,
                    dmd_cfg=dmd_cfg,
                    lstm_cfg_best=lstm_cfg,
                    ckpt_dir=ckpt_dir,
                    tag=f"{tmode}_pct{pct_k}",
                    model_names=trainable_models,
                    train_uid_filter=sub_uids,
                )
                for m_key, model in fitted.items():
                    s_df, _ = run_evaluation(
                        model=model,
                        split="test",
                        seed=seed,
                        scope="unified",
                        filters=eval_filter,
                        allow_test=True,
                        store=store,
                        group_by=(),
                    )
                    sub = s_df[
                        (s_df["sensor"] == "mean")
                        & (s_df["horizon"].isin(horizons))
                        & (s_df["metric"].isin(["rmse", "rmse_cum", "rmse_orig_scale"]))
                    ]
                    for r in sub.itertuples(index=False):
                        raw_rows.append(
                            {
                                "seed": seed,
                                "train_mode": tmode,
                                "use_truncated_for_forecasting": use_flag,
                                "pct": int(pct_k),
                                "n_train_engines": len(sub_uids),
                                "n_train_full_engines": n_tr_full,
                                "n_train_trunc_engines": n_tr_trunc,
                                "n_train_windows": n_tr_wins,
                                "n_test_engines": int(r.n_engines),
                                "n_test_windows": int(r.n_windows),
                                "model": m_key,
                                "horizon": int(r.horizon),
                                "metric": str(r.metric),
                                "value": float(r.value),
                                "fit_time_sec": float(r.fit_time_sec),
                            }
                        )

        if len(eval_counts) == 2 and eval_counts["with_truncated"] != eval_counts["without_truncated"]:
            raise AssertionError(
                f"Test engine/window count mismatch for seed {seed}: {eval_counts}"
            )

    raw_df = append_provenance(pd.DataFrame(raw_rows), git_commit, config_hash)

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

    # Paired-pct delta (with_truncated minus without_truncated; negative = truncated helps)
    w_df = raw_df[raw_df["train_mode"] == "with_truncated"]
    wo_df = raw_df[raw_df["train_mode"] == "without_truncated"]
    merged = pd.merge(
        w_df[["seed", "pct", "model", "horizon", "metric", "n_train_engines", "value"]],
        wo_df[["seed", "pct", "model", "horizon", "metric", "n_train_engines", "value"]],
        on=["seed", "pct", "model", "horizon", "metric"],
        suffixes=("_with", "_without"),
    )
    merged["delta_with_minus_without"] = merged["value_with"] - merged["value_without"]
    merged["pct_change"] = 100.0 * merged["delta_with_minus_without"] / merged["value_without"]
    delta_df = (
        merged.groupby(["pct", "model", "horizon", "metric"], as_index=False)
        .agg(
            n_seeds=("seed", "nunique"),
            n_train_with_mean=("n_train_engines_with", "mean"),
            n_train_without_mean=("n_train_engines_without", "mean"),
            value_with_mean=("value_with", "mean"),
            value_without_mean=("value_without", "mean"),
            delta_mean=("delta_with_minus_without", "mean"),
            delta_std=("delta_with_minus_without", "std"),
            pct_change_mean=("pct_change", "mean"),
        )
    )
    delta_df["delta_std"] = delta_df["delta_std"].fillna(0.0)
    delta_df = append_provenance(delta_df, git_commit, config_hash)

    p_raw = results_dir / "exp7_truncated_raw.csv"
    p_sum = results_dir / "exp7_truncated_summary.csv"
    p_del = results_dir / "exp7_truncated_deltas.csv"
    raw_df.to_csv(p_raw, index=False)
    sum_df.to_csv(p_sum, index=False)
    delta_df.to_csv(p_del, index=False)

    fig_path = plot_exp7(sum_df, fig_dir / "exp7_truncated_ablation.png")
    elapsed = float(time.perf_counter() - t0)
    LOGGER.info("Exp 7 finished in %.2fs -> %s", elapsed, p_sum)
    return {
        "raw_csv": p_raw,
        "summary_csv": p_sum,
        "deltas_csv": p_del,
        "figure": fig_path,
        "runtime_sec": elapsed,
    }


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
    parser = argparse.ArgumentParser(description="Run Stage 7B Experiment 7 (truncated-engine ablation).")
    parser.add_argument("--quick", action="store_true", help="Run 1 seed & reduced fractions smoke run.")
    args = parser.parse_args()
    out = run_exp7(quick=args.quick)
    print(f"Exp 7 complete in {out['runtime_sec']:.2f}s | {out['summary_csv']}")


if __name__ == "__main__":
    main()
