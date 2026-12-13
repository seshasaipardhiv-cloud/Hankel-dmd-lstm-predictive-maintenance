"""Experiment 1: Forecast horizon growth rates and persistence crossings (from Stage 6)."""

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

from experiments.common import ALL_MODELS_ORDER, append_provenance, get_provenance, load_experiment_configs
from src.utils.config import resolve_path

LOGGER = logging.getLogger("hankel_vs_lstm")


def analyze_horizon_growth(
    df_horizon: pd.DataFrame,
    datasets: list[str],
    horizons: list[int],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compute per-horizon curve table and log-error growth slope + persistence crossing."""
    h_arr = np.asarray(sorted(horizons), dtype=np.float64)
    curve_df = (
        df_horizon.groupby(["dataset", "model", "horizon"], as_index=False)
        .agg(
            n_seeds=("seed", "nunique"),
            rmse_mean=("value", "mean"),
            rmse_std=("value", "std"),
        )
        .sort_values(["dataset", "model", "horizon"])
        .reset_index(drop=True)
    )
    curve_df["rmse_std"] = curve_df["rmse_std"].fillna(0.0)
    curve_df["log_rmse_mean"] = np.log(np.maximum(curve_df["rmse_mean"], 1e-12))

    # Per-seed log-RMSE slopes and first horizon where rmse_model >= rmse_persistence
    growth_rows: list[dict[str, Any]] = []
    seeds = sorted(df_horizon["seed"].unique().tolist())

    for ds in datasets:
        ds_sub = df_horizon[df_horizon["dataset"] == ds]
        pers_mean_map = (
            ds_sub[ds_sub["model"] == "persistence"]
            .groupby("horizon")["value"]
            .mean()
            .to_dict()
        )
        for m_key, _, _, _ in ALL_MODELS_ORDER:
            m_sub = ds_sub[ds_sub["model"] == m_key]
            slopes = []
            for seed in seeds:
                s_curve = (
                    m_sub[m_sub["seed"] == seed]
                    .set_index("horizon")["value"]
                    .reindex(sorted(horizons))
                    .to_numpy(dtype=np.float64)
                )
                slope, _ = np.polyfit(h_arr, np.log(np.maximum(s_curve, 1e-12)), deg=1)
                slopes.append(float(slope))

            mean_curve = (
                m_sub.groupby("horizon")["value"]
                .mean()
                .reindex(sorted(horizons))
            )
            slope_mu = float(np.mean(slopes))
            slope_sd = float(np.std(slopes, ddof=1)) if len(slopes) > 1 else 0.0

            first_loss_h: int | None = None
            if m_key != "persistence":
                for h_val in sorted(horizons):
                    if float(mean_curve.loc[h_val]) >= float(pers_mean_map[h_val]):
                        first_loss_h = int(h_val)
                        break

            growth_rows.append(
                {
                    "dataset": ds,
                    "model": m_key,
                    "n_seeds": len(seeds),
                    "rmse_h1_mean": float(mean_curve.loc[1]),
                    "rmse_h20_mean": float(mean_curve.loc[max(horizons)]),
                    "rmse_ratio_h20_over_h1": float(mean_curve.loc[max(horizons)] / mean_curve.loc[1]),
                    "log_slope_mean": slope_mu,
                    "log_slope_std": slope_sd,
                    "pct_growth_per_step": float((np.exp(slope_mu) - 1.0) * 100.0),
                    "loses_to_persistence": bool(first_loss_h is not None),
                    "first_loss_horizon_note": (
                        "reference"
                        if m_key == "persistence"
                        else (f"h={first_loss_h}" if first_loss_h is not None else f"never (>{max(horizons)})")
                    ),
                }
            )

    return curve_df, pd.DataFrame(growth_rows)


def plot_exp1(curve_df: pd.DataFrame, growth_df: pd.DataFrame, out_path: Path) -> Path:
    """Plot log(RMSE) vs horizon on unified test + log-error slope comparison across datasets."""
    plt.rcParams.update({
        "figure.dpi": 135,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "font.size": 9.8,
    })
    fig, (ax_log, ax_slope) = plt.subplots(1, 2, figsize=(14.2, 5.2), gridspec_kw={"width_ratios": [1.05, 1.25]})

    u_df = curve_df[curve_df["dataset"] == "unified"]
    g_u = growth_df[growth_df["dataset"] == "unified"].set_index("model")
    for m_key, m_lbl, col, ls in ALL_MODELS_ORDER:
        sub = u_df[u_df["model"] == m_key].sort_values("horizon")
        slope_pct = float(g_u.loc[m_key, "pct_growth_per_step"])
        ax_log.plot(
            sub["horizon"],
            sub["log_rmse_mean"],
            marker="o",
            markersize=2.6,
            linestyle=ls,
            linewidth=1.9,
            color=col,
            label=f"{m_lbl} ({slope_pct:+.2f}%/cyc)",
        )
    ax_log.set_title("Exp 1: Log-Error Trajectory vs Horizon (Unified Test)", fontweight="bold")
    ax_log.set_xlabel("Forecast horizon h (cycles)")
    ax_log.set_ylabel("ln(Engine-equal RMSE)")
    ax_log.set_xticks([1, 5, 10, 15, 20])
    ymin_log, ymax_log = ax_log.get_ylim()
    ax_log.set_ylim(ymin_log, ymax_log + 0.18)
    ax_log.grid(alpha=0.25)
    ax_log.legend(frameon=False, fontsize=8.0, ncol=2, loc="upper left")

    datasets = ["unified", "FD001", "FD002", "FD003", "FD004"]
    x = np.arange(len(datasets))
    width = 0.16
    for idx, (m_key, m_lbl, col, _) in enumerate(ALL_MODELS_ORDER):
        vals, errs = [], []
        for ds in datasets:
            r = growth_df[(growth_df["dataset"] == ds) & (growth_df["model"] == m_key)].iloc[0]
            vals.append(float(r["log_slope_mean"]) * 1e3)
            errs.append(float(r["log_slope_std"]) * 1e3)
        offset = (idx - 2.0) * width
        ax_slope.bar(x + offset, vals, width=width, yerr=errs, capsize=2.2, color=col, alpha=0.9, label=m_lbl)

    ax_slope.set_xticks(x)
    ax_slope.set_xticklabels(["Unified", "FD001", "FD002", "FD003", "FD004"], fontweight="bold")
    ax_slope.set_ylabel("Log-RMSE growth slope (× 10⁻³ / cycle)")
    ax_slope.set_title("Horizon Error Growth Rate Across Subsets (± 1 SD)", fontweight="bold")
    _, sy_max = ax_slope.get_ylim()
    ax_slope.set_ylim(0.0, max(sy_max * 1.32, 13.5))
    ax_slope.grid(axis="y", alpha=0.25)
    ax_slope.legend(frameon=False, fontsize=8.0, ncol=2, loc="upper right")

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def run_exp1(
    quick: bool = False,
    output_dir: Path | None = None,
    figures_dir: Path | None = None,
) -> dict[str, Any]:
    """Execute Experiment 1 from frozen Stage 6 held-out test predictions."""
    t0 = time.perf_counter()
    root, base_cfg, _, _, exp_cfg = load_experiment_configs()
    git_commit, config_hash = get_provenance(root)
    src_results_dir = root / "results"
    results_dir = output_dir if output_dir is not None else src_results_dir
    fig_dir = figures_dir if figures_dir is not None else resolve_path(base_cfg, "figures_dir")
    results_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    seeds = [int(exp_cfg["quick_seed"])] if quick else [int(s) for s in exp_cfg["full_seeds"]]
    e1_cfg = exp_cfg["experiment_1"]
    horizons = [int(h) for h in e1_cfg["horizons"]]
    datasets = [str(d) for d in e1_cfg["datasets"]]

    core_long = pd.read_csv(src_results_dir / "core_test_long.csv")
    df_h = core_long[
        (core_long["protocol"] == "unified")
        & (core_long["cohort"].isin(["all", "per_dataset"]))
        & (core_long["metric"] == "rmse")
        & (core_long["sensor"] == "mean")
        & (core_long["seed"].isin(seeds))
        & (core_long["dataset"].isin(datasets))
        & (core_long["horizon"].isin(horizons))
    ].copy()

    curve_df, growth_df = analyze_horizon_growth(df_h, datasets=datasets, horizons=horizons)
    curve_out = append_provenance(curve_df, git_commit, config_hash)
    growth_out = append_provenance(growth_df, git_commit, config_hash)

    p_curve = results_dir / "exp1_horizon.csv"
    p_growth = results_dir / "exp1_growth_and_crossings.csv"
    curve_out.to_csv(p_curve, index=False)
    growth_out.to_csv(p_growth, index=False)

    p_fig = plot_exp1(curve_df, growth_df, fig_dir / "exp1_horizon_growth.png")
    runtime_sec = float(time.perf_counter() - t0)
    LOGGER.info("Exp 1 complete in %.2fs (quick=%s, seeds=%s)", runtime_sec, quick, seeds)
    return {"curve": p_curve, "growth": p_growth, "figure": p_fig, "runtime_sec": runtime_sec}


def main() -> None:
    parser = argparse.ArgumentParser(description="Experiment 1: Forecast Horizon Analysis.")
    parser.add_argument("--quick", action="store_true", help="Run smoke test on single seed.")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
    out = run_exp1(quick=args.quick)
    print(f"Exp 1 finished in {out['runtime_sec']:.2f}s -> {out['growth']}")


if __name__ == "__main__":
    main()
