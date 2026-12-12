"""Tune LinearTrend k on val, run 5-seed baseline evaluation, and plot RMSE vs horizon."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml

from src.data.unified import load_unified_cmapss
from src.data.windows import LazyWindowStore
from src.eval.harness import run_evaluation
from src.eval.timing import track_timing_and_memory
from src.models.baselines import LinearTrendForecaster, PersistenceForecaster
from src.utils.config import get_project_root, load_config, resolve_path

LOGGER = logging.getLogger("hankel_vs_lstm")


def tune_linear_trend_k_on_val(
    config_path: str | Path | None = None,
    unified_df: pd.DataFrame | None = None,
) -> tuple[int, pd.DataFrame]:
    """Tune LinearTrend lookback ``k`` strictly on validation splits (never test)."""
    cfg = load_config(config_path)
    candidates = [int(k) for k in cfg["baselines"]["linear_trend_k_candidates"]]
    seeds = [int(s) for s in cfg["expanded_split_seeds"]]
    max_h = int(cfg["windowing"]["max_horizon"])
    df = unified_df if unified_df is not None else load_unified_cmapss(config_path)

    rows: list[dict[str, Any]] = []
    for seed in seeds:
        store = LazyWindowStore(seed=seed, sensor_set="default", unified_df=df)
        for k in candidates:
            model = LinearTrendForecaster(
                k=k, max_horizon=max_h, n_target_features=store.n_sensor_features
            )
            with track_timing_and_memory(f"fit_linear_k{k}_s{seed}") as t_fit:
                model.fit(store.iter_arrays("train"), store.iter_arrays("val"))
            model.fit_time_sec = t_fit.wall_time_sec
            model.fit_peak_memory_mb = t_fit.peak_memory_mb

            summary_df, _ = run_evaluation(
                model=model, split="val", seed=seed, scope="unified", store=store
            )
            cum20 = summary_df[
                (summary_df["metric"] == "rmse_cum") & (summary_df["horizon"] == max_h)
            ]["value"].iloc[0]
            h1 = summary_df[
                (summary_df["metric"] == "rmse") & (summary_df["horizon"] == 1)
            ]["value"].iloc[0]
            h20 = summary_df[
                (summary_df["metric"] == "rmse") & (summary_df["horizon"] == max_h)
            ]["value"].iloc[0]
            rows.append(
                {
                    "seed": seed,
                    "k": k,
                    "val_rmse_h1": float(h1),
                    "val_rmse_h20": float(h20),
                    "val_rmse_cum20": float(cum20),
                }
            )

    tuning_df = pd.DataFrame(rows)
    mean_by_k = (
        tuning_df.groupby("k", as_index=False)[["val_rmse_h1", "val_rmse_h20", "val_rmse_cum20"]]
        .mean()
        .sort_values("val_rmse_cum20")
    )
    best_k = int(mean_by_k.iloc[0]["k"])
    LOGGER.info("Tuned LinearTrend k=%d on val (mean_val_rmse_cum20=%.5f)", best_k, mean_by_k.iloc[0]["val_rmse_cum20"])
    return best_k, tuning_df


def _update_config_linear_k(best_k: int) -> None:
    cfg_path = get_project_root() / "configs" / "base.yaml"
    with cfg_path.open("r", encoding="utf-8") as handle:
        raw = yaml.safe_load(handle)
    if int(raw["baselines"]["linear_trend_k"]) != best_k:
        raw["baselines"]["linear_trend_k"] = int(best_k)
        with cfg_path.open("w", encoding="utf-8") as handle:
            yaml.safe_dump(raw, handle, sort_keys=False)


def plot_baselines_horizon(
    summary_df: pd.DataFrame,
    out_path: Path,
) -> Path:
    """Plot RMSE vs horizon overall (unified) and per dataset (mean ± std across seeds)."""
    plt.rcParams.update({
        "figure.dpi": 120,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "font.size": 10,
    })

    panels = ["unified", "FD001", "FD002", "FD003", "FD004"]
    fig, axes = plt.subplots(2, 3, figsize=(14.5, 8.2), sharex=True)
    axes_flat = axes.ravel()

    colors = {"persistence": "#2b6cb0", "linear_trend": "#c53030"}
    labels_map = {"persistence": "Persistence", "linear_trend": "LinearTrend"}

    rmse_df = summary_df[
        (summary_df["metric"] == "rmse") & (summary_df["sensor"] == "mean")
    ].copy()

    for idx, panel_ds in enumerate(panels):
        ax = axes_flat[idx]
        sub = rmse_df[rmse_df["dataset"] == panel_ds]
        for model_name in ("persistence", "linear_trend"):
            m_sub = sub[sub["model"] == model_name]
            stats = (
                m_sub.groupby("horizon")["value"]
                .agg(["mean", "std"])
                .reset_index()
                .sort_values("horizon")
            )
            h = stats["horizon"].to_numpy()
            mu = stats["mean"].to_numpy()
            sd = stats["std"].fillna(0.0).to_numpy()
            c = colors[model_name]
            ax.plot(h, mu, marker="o", markersize=3.5, linewidth=1.8, color=c, label=labels_map[model_name])
            ax.fill_between(h, mu - sd, mu + sd, color=c, alpha=0.18)

        title = "Unified (All 4 Subsets)" if panel_ds == "unified" else panel_ds
        ax.set_title(title, fontweight="bold")
        ax.set_xlabel("Forecast horizon h (cycles)")
        ax.set_ylabel("Engine-equal RMSE (norm)")
        ax.set_xticks([1, 5, 10, 15, 20])
        ax.grid(alpha=0.25)
        if idx == 0:
            ax.legend(frameon=False, loc="upper left")

    axes_flat[5].axis("off")
    fig.suptitle("Stage 3 Baselines: Validation RMSE vs Horizon (Mean ± 1 SD across 5 Seeds)", y=0.995, fontsize=13)
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def run_all_baselines_val(
    config_path: str | Path | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Tune LinearTrend k, evaluate both baselines across 5 val seeds, and save artifacts."""
    cfg = load_config(config_path)
    root = Path(cfg.get("_project_root", get_project_root()))
    results_dir = root / "results"
    figures_dir = resolve_path(cfg, "figures_dir")
    results_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    df = load_unified_cmapss(config_path)
    best_k, tuning_df = tune_linear_trend_k_on_val(config_path=config_path, unified_df=df)
    tuning_df.to_csv(results_dir / "linear_trend_val_tuning.csv", index=False)
    _update_config_linear_k(best_k)

    seeds = [int(s) for s in cfg["expanded_split_seeds"]]
    max_h = int(cfg["windowing"]["max_horizon"])

    summary_parts: list[pd.DataFrame] = []
    per_engine_parts: list[pd.DataFrame] = []

    for seed in seeds:
        store = LazyWindowStore(seed=seed, sensor_set="default", unified_df=df)
        models = [
            PersistenceForecaster(max_horizon=max_h, n_target_features=store.n_sensor_features),
            LinearTrendForecaster(k=best_k, max_horizon=max_h, n_target_features=store.n_sensor_features),
        ]

        for model in models:
            with track_timing_and_memory(f"fit_{model.name}_seed{seed}") as t_fit:
                model.fit(store.iter_arrays("train"), store.iter_arrays("val"))
            model.fit_time_sec = t_fit.wall_time_sec
            model.fit_peak_memory_mb = t_fit.peak_memory_mb

            sum_overall, pe_df = run_evaluation(
                model=model,
                split="val",
                seed=seed,
                scope="unified",
                store=store,
                group_by=(),
            )
            sum_ds, _ = run_evaluation(
                model=model,
                split="val",
                seed=seed,
                scope="unified",
                store=store,
                group_by=("dataset",),
            )
            summary_parts.extend([sum_overall, sum_ds])
            per_engine_parts.append(pe_df)

    summary_all = pd.concat(summary_parts, ignore_index=True)
    per_engine_all = pd.concat(per_engine_parts, ignore_index=True)

    summary_path = results_dir / "baselines_val.csv"
    pe_path = results_dir / "baselines_val_per_engine.csv"
    summary_all.to_csv(summary_path, index=False)
    per_engine_all.to_csv(pe_path, index=False)

    fig_path = plot_baselines_horizon(summary_all, figures_dir / "baselines_horizon.png")
    LOGGER.info(
        "Saved %s (%d rows), %s (%d rows), and %s",
        summary_path,
        len(summary_all),
        pe_path,
        len(per_engine_all),
        fig_path,
    )
    return summary_all, per_engine_all, tuning_df


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
    summary_all, pe_all, tuning_df = run_all_baselines_val()

    print("=== LinearTrend k validation tuning (mean across 5 seeds) ===")
    print(tuning_df.groupby("k")[["val_rmse_h1", "val_rmse_h20", "val_rmse_cum20"]].mean().round(5).to_string())

    print("\n=== Val Summary (mean across 5 seeds, h in {1, 5, 10, 20}) ===")
    sub = summary_all[
        (summary_all["horizon"].isin([1, 5, 10, 20]))
        & (summary_all["metric"].isin(["rmse", "rmse_cum", "mae", "rmse_orig_scale"]))
        & (summary_all["sensor"] == "mean")
    ]
    tbl = (
        sub.groupby(["dataset", "model", "metric", "horizon"])["value"]
        .mean()
        .unstack("horizon")
        .round(4)
    )
    print(tbl.to_string())
