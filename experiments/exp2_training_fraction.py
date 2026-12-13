"""Experiment 2: Effect of training-set size (nested 5..100% subsets) on LSTM vs Global DMD."""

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
from src.data.unified import load_unified_cmapss
from src.data.windows import LazyWindowStore
from src.eval.harness import run_evaluation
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


def plot_exp2(
    summary_df: pd.DataFrame,
    ref_df: pd.DataFrame,
    out_path: Path,
) -> Path:
    """Plot RMSE vs training engine count (log x-axis) + flat zero-training-data baselines."""
    plt.rcParams.update({
        "figure.dpi": 135,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "font.size": 9.8,
    })
    fig, (ax_c20, ax_h20) = plt.subplots(1, 2, figsize=(14.4, 5.2), sharex=True)

    train_styles = [
        ("hankel_dmd_global_per_dataset", "Hankel-DMD (Global)", "#2f855a", "s"),
        ("lstm", "LSTM (Tuned)", "#c53030", "o"),
    ]
    ref_styles = [
        ("hankel_dmd_local", "Hankel-DMD Local (no train)", "#2b6cb0", "-."),
        ("linear_trend", "LinearTrend k=30 (no train)", "#d69e2e", "--"),
        ("persistence", "Persistence (no train)", "#718096", ":"),
    ]

    panels = [
        (ax_c20, "rmse_cum", 20, "Cumulative Test RMSE (h=1..20)"),
        (ax_h20, "rmse", 20, "Horizon h=20 Test RMSE"),
    ]

    for idx, (ax, m_name, h_val, ylabel) in enumerate(panels):
        sub_m = summary_df[(summary_df["metric"] == m_name) & (summary_df["horizon"] == h_val)]
        sub_r = ref_df[(ref_df["metric"] == m_name) & (ref_df["horizon"] == h_val)]

        for m_key, m_lbl, col, mk in train_styles:
            d = sub_m[sub_m["model"] == m_key].sort_values("n_train_engines")
            xs = d["n_train_engines"].to_numpy()
            mu = d["rmse_mean"].to_numpy()
            sd = d["rmse_std"].to_numpy()
            ax.plot(xs, mu, marker=mk, markersize=5.5, linewidth=2.1, color=col, label=m_lbl)
            ax.fill_between(xs, mu - sd, mu + sd, color=col, alpha=0.14)

        for r_key, r_lbl, col, ls in ref_styles:
            r_row = sub_r[sub_r["model"] == r_key].iloc[0]
            ax.axhline(float(r_row["rmse_mean"]), linestyle=ls, linewidth=1.6, color=col, label=r_lbl)

        ax.set_xscale("log")
        # Clean tick labels showing engine count and subset percentage
        pts = sub_m[sub_m["model"] == "lstm"].sort_values("n_train_engines")
        ticks = pts["n_train_engines"].to_numpy()
        tick_lbls = [f"{int(n)}\n({int(p)}%)" for n, p in zip(pts["n_train_engines"], pts["pct"])]
        ax.set_xticks(ticks)
        ax.set_xticklabels(tick_lbls, fontsize=8.4)
        ax.minorticks_off()
        ax.set_xlabel("Training engines count (log scale; nested fraction %)")
        ax.set_ylabel(ylabel)
        ax.set_title(f"Exp 2: Learning Curve — {ylabel}", fontweight="bold")
        ax.grid(alpha=0.25)
        if idx == 0:
            ax.legend(frameon=False, fontsize=8.0, loc="upper right")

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
    """Execute Experiment 2 across nested training engine subsets."""
    t0 = time.perf_counter()
    root, base_cfg, dmd_cfg, lstm_cfg, exp_cfg = load_experiment_configs()
    git_commit, config_hash = get_provenance(root)
    src_results_dir = root / "results"
    results_dir = output_dir if output_dir is not None else src_results_dir
    fig_dir = figures_dir if figures_dir is not None else resolve_path(base_cfg, "figures_dir")
    results_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = resolve_path(base_cfg, "checkpoints_dir") / "exp2"

    seeds = [int(exp_cfg["quick_seed"])] if quick else [int(s) for s in exp_cfg["full_seeds"]]
    e2_cfg = exp_cfg["experiment_2"]
    fracs = e2_cfg["quick_fractions"] if quick else e2_cfg["fractions"]
    pct_keys = [str(int(round(float(f) * 100))) for f in fracs]
    max_h = int(base_cfg["windowing"]["max_horizon"])

    df = load_unified_cmapss()
    raw_rows: list[dict[str, Any]] = []

    for seed in seeds:
        store = LazyWindowStore(seed=seed, sensor_set="default", unified_df=df)
        verify_nested_subsets(store.split_dict, pct_keys)

        for pct_k in pct_keys:
            sub_uids = {str(u) for u in store.split_dict["train_subsets"][pct_k]}
            n_assigned = len(sub_uids)
            train_idx_df = store.build_window_index(horizon=max_h, split="train")
            sub_win_df = train_idx_df[train_idx_df["engine_uid"].isin(sub_uids)]
            n_eligible = int(sub_win_df["engine_uid"].nunique())
            n_train_wins = int(len(sub_win_df))

            models = fit_frozen_models(
                store=store,
                seed=seed,
                base_cfg=base_cfg,
                dmd_cfg=dmd_cfg,
                lstm_cfg_best=lstm_cfg,
                ckpt_dir=ckpt_dir,
                tag=f"pct{pct_k}",
                model_names=("hankel_dmd_global_per_dataset", "lstm"),
                train_uid_filter=sub_uids,
            )

            for m_key, model in models.items():
                s_df, _ = run_evaluation(
                    model=model,
                    split="test",
                    seed=seed,
                    scope="unified",
                    allow_test=True,
                    store=store,
                    group_by=(),
                )
                for h_val in (1, 5, 10, 20):
                    for metric_name in ("rmse", "rmse_cum"):
                        val = float(
                            s_df[(s_df["metric"] == metric_name) & (s_df["horizon"] == h_val) & (s_df["sensor"] == "mean")][
                                "value"
                            ].iloc[0]
                        )
                        raw_rows.append(
                            {
                                "seed": seed,
                                "pct": int(pct_k),
                                "n_train_engines": n_assigned,
                                "n_train_engines_eligible": n_eligible,
                                "n_train_windows": n_train_wins,
                                "model": m_key,
                                "metric": metric_name,
                                "horizon": h_val,
                                "value": val,
                                "fit_time_sec": float(getattr(model, "fit_time_sec", 0.0)),
                            }
                        )
                LOGGER.info(
                    "Exp2 | seed=%d | pct=%s%% (%d eng, %d wins) | model=%s | fit=%.2fs",
                    seed,
                    pct_k,
                    n_assigned,
                    n_train_wins,
                    m_key,
                    float(getattr(model, "fit_time_sec", 0.0)),
                )

    raw_df = pd.DataFrame(raw_rows)
    sum_df = (
        raw_df.groupby(["pct", "n_train_engines", "model", "metric", "horizon"], as_index=False)
        .agg(
            n_seeds=("seed", "nunique"),
            n_train_engines_eligible_mean=("n_train_engines_eligible", "mean"),
            n_train_windows_mean=("n_train_windows", "mean"),
            rmse_mean=("value", "mean"),
            rmse_std=("value", "std"),
            fit_time_sec_mean=("fit_time_sec", "mean"),
        )
        .sort_values(["metric", "horizon", "model", "pct"])
        .reset_index(drop=True)
    )
    sum_df["rmse_std"] = sum_df["rmse_std"].fillna(0.0)

    # Extract zero-training-engine reference baselines from Stage 6 saved core_test_long.csv
    core_long = pd.read_csv(src_results_dir / "core_test_long.csv")
    ref_raw = core_long[
        (core_long["protocol"] == "unified")
        & (core_long["cohort"] == "all")
        & (core_long["model"].isin(["persistence", "linear_trend", "hankel_dmd_local"]))
        & (core_long["metric"].isin(["rmse", "rmse_cum"]))
        & (core_long["horizon"].isin([1, 5, 10, 20]))
        & (core_long["sensor"] == "mean")
        & (core_long["seed"].isin(seeds))
    ]
    ref_df = (
        ref_raw.groupby(["model", "metric", "horizon"], as_index=False)
        .agg(
            n_seeds=("seed", "nunique"),
            rmse_mean=("value", "mean"),
            rmse_std=("value", "std"),
        )
        .sort_values(["metric", "horizon", "model"])
        .reset_index(drop=True)
    )
    ref_df["rmse_std"] = ref_df["rmse_std"].fillna(0.0)

    # Crossover summary: where does LSTM overtake Global DMD & Local DMD?
    cross_rows: list[dict[str, Any]] = []
    for m_name, h_val in [("rmse_cum", 20), ("rmse", 1), ("rmse", 5), ("rmse", 10), ("rmse", 20)]:
        sub = sum_df[(sum_df["metric"] == m_name) & (sum_df["horizon"] == h_val)]
        loc_ref = float(
            ref_df[(ref_df["model"] == "hankel_dmd_local") & (ref_df["metric"] == m_name) & (ref_df["horizon"] == h_val)][
                "rmse_mean"
            ].iloc[0]
        )
        for p in sorted(sum_df["pct"].unique()):
            l_row = sub[(sub["model"] == "lstm") & (sub["pct"] == p)].iloc[0]
            g_row = sub[(sub["model"] == "hankel_dmd_global_per_dataset") & (sub["pct"] == p)].iloc[0]
            cross_rows.append(
                {
                    "metric": m_name,
                    "horizon": h_val,
                    "pct": int(p),
                    "n_train_engines": int(l_row["n_train_engines"]),
                    "lstm_mean": float(l_row["rmse_mean"]),
                    "global_dmd_mean": float(g_row["rmse_mean"]),
                    "local_dmd_ref": loc_ref,
                    "diff_lstm_minus_global": float(l_row["rmse_mean"] - g_row["rmse_mean"]),
                    "lstm_beats_global_dmd": bool(l_row["rmse_mean"] < g_row["rmse_mean"]),
                    "lstm_beats_local_dmd": bool(l_row["rmse_mean"] < loc_ref),
                }
            )
    cross_df = pd.DataFrame(cross_rows)

    p_raw = results_dir / "exp2_training_fraction_raw.csv"
    p_sum = results_dir / "exp2_training_fraction.csv"
    p_ref = results_dir / "exp2_references.csv"
    p_cross = results_dir / "exp2_crossover.csv"

    append_provenance(raw_df, git_commit, config_hash).to_csv(p_raw, index=False)
    append_provenance(sum_df, git_commit, config_hash).to_csv(p_sum, index=False)
    append_provenance(ref_df, git_commit, config_hash).to_csv(p_ref, index=False)
    append_provenance(cross_df, git_commit, config_hash).to_csv(p_cross, index=False)

    p_fig = plot_exp2(sum_df, ref_df, fig_dir / "exp2_training_fraction.png")
    runtime_sec = float(time.perf_counter() - t0)
    LOGGER.info("Exp 2 complete in %.2fs (quick=%s, seeds=%s)", runtime_sec, quick, seeds)
    return {
        "raw": p_raw,
        "summary": p_sum,
        "references": p_ref,
        "crossover": p_cross,
        "figure": p_fig,
        "runtime_sec": runtime_sec,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Experiment 2: Training Data Size Curve.")
    parser.add_argument("--quick", action="store_true", help="Smoke test: 1 seed, 3 fractions.")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
    out = run_exp2(quick=args.quick)
    print(f"Exp 2 finished in {out['runtime_sec']:.2f}s -> {out['summary']}")


if __name__ == "__main__":
    main()
