"""Experiment 4: Held-out test performance stratified by degradation stage."""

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
    ALL_MODELS_ORDER,
    append_provenance,
    fit_frozen_models,
    get_provenance,
    load_experiment_configs,
)
from src.data.unified import load_unified_cmapss
from src.data.windows import LazyWindowStore
from src.eval.aggregation import EngineErrorAccumulator
from src.utils.config import resolve_path

LOGGER = logging.getLogger("hankel_vs_lstm")


def assign_degradation_stage(
    life_fractions: pd.Series,
    bins: list[float],
    labels: list[str],
) -> pd.Series:
    """Assign each window strictly once into healthy / early_degradation / late_degradation."""
    cats = pd.cut(
        life_fractions,
        bins=bins,
        labels=labels,
        right=False,
        include_lowest=True,
    )
    if cats.isna().any():
        bad = life_fractions[cats.isna()].tolist()[:5]
        raise ValueError(f"Unassigned life_fraction values outside stage_bins {bins}: {bad}")
    return cats.astype(str)


def _evaluate_variant_by_stage(
    models: dict[str, Any],
    store: LazyWindowStore,
    seed: int,
    variant: str,
    bins: list[float],
    labels: list[str],
    horizons: list[int],
    mape_eps: float,
    chunk_size: int = 4096,
) -> list[dict[str, Any]]:
    """Evaluate all fitted models by degradation stage with identical chunked test slices."""
    max_h = max(horizons)
    idx_df = store.build_window_index(horizon=max_h, split="test")
    if variant == "full_run_only":
        idx_df = idx_df[idx_df["source"] == "train_full"].reset_index(drop=True)
    elif variant != "all_test_engines":
        raise ValueError(f"Unsupported variant: {variant!r}")

    idx_df = idx_df.copy()
    idx_df["degradation_stage"] = assign_degradation_stage(idx_df["life_fraction"], bins=bins, labels=labels)

    # Verify exact partition of windows across the 3 stages
    stage_sum = int(idx_df["degradation_stage"].value_counts().sum())
    assert stage_sum == len(idx_df), "Stage partitioning must cover every window exactly once!"

    accs = {
        m_key: EngineErrorAccumulator(
            horizon=max_h,
            sensor_cols=store.sensor_cols,
            scaler_params=store.scaler_params,
            mape_eps=mape_eps,
            group_cols=("degradation_stage",),
        )
        for m_key in models
    }

    uids = idx_df["engine_uid"].to_numpy()
    end_cycles = idx_df["window_end_cycle"].to_numpy(dtype=np.int64)
    w = store.window_len
    f_in = store.n_input_features
    f_out = store.n_sensor_features
    n_total = len(idx_df)

    for start in range(0, n_total, chunk_size):
        end = min(start + chunk_size, n_total)
        bsz = end - start
        xb = np.empty((bsz, w, f_in), dtype=np.float32)
        yb = np.empty((bsz, max_h, f_out), dtype=np.float32)
        regb = np.empty((bsz, max_h), dtype=np.int64)

        for i, row_i in enumerate(range(start, end)):
            traj = store.engines[str(uids[row_i])]
            end_pos = int(end_cycles[row_i]) - 1
            x_start = end_pos - w + 1
            y_start = end_pos + 1
            y_end = y_start + max_h
            xb[i] = traj.sensors_scaled[x_start : end_pos + 1]
            yb[i] = traj.sensors_scaled[y_start:y_end]
            regb[i] = traj.regime_ids[y_start:y_end]

        meta_chunk = idx_df.iloc[start:end].reset_index(drop=True)
        ds_list = meta_chunk["dataset"].tolist()

        for m_key, model in models.items():
            if getattr(model, "requires_dataset_ids", False):
                preds = model.predict(xb, datasets=ds_list)
            else:
                preds = model.predict(xb)
            accs[m_key].update(y_true=yb, y_pred=preds, meta_df=meta_chunk, target_regime_ids=regb)

    out_rows: list[dict[str, Any]] = []
    for m_key in models:
        sum_df, _ = accs[m_key].to_tables(
            horizons_at=horizons,
            horizons_cum=[20],
            per_engine_horizons=horizons,
            include_per_sensor=False,
            summary_group_cols=("degradation_stage",),
        )
        for row in sum_df.itertuples(index=False):
            if row.sensor != "mean":
                continue
            if (row.metric == "rmse" and row.horizon in horizons) or (row.metric == "rmse_cum" and row.horizon == 20):
                out_rows.append(
                    {
                        "seed": seed,
                        "variant": variant,
                        "degradation_stage": str(row.degradation_stage),
                        "model": m_key,
                        "metric": str(row.metric),
                        "horizon": int(row.horizon),
                        "n_engines": int(row.n_engines),
                        "n_windows": int(row.n_windows),
                        "value": float(row.value),
                    }
                )
    return out_rows


def plot_exp4_variant(
    summary_df: pd.DataFrame,
    variant: str,
    stage_labels: list[str],
    out_path: Path,
) -> Path:
    """Create grouped-bar chart across degradation stages for one variant (h=1 & h=20)."""
    plt.rcParams.update({
        "figure.dpi": 135,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "font.size": 9.6,
    })
    v_df = summary_df[(summary_df["variant"] == variant) & (summary_df["metric"] == "rmse")]
    fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.2), sharey=False)

    display_map = {
        "healthy": "Healthy\n(<0.33)",
        "early_degradation": "Early Deg.\n(0.33–0.66)",
        "late_degradation": "Late Deg.\n(>=0.66)",
    }

    for ax_idx, h_val in enumerate((1, 20)):
        ax = axes[ax_idx]
        sub_h = v_df[v_df["horizon"] == h_val]
        x = np.arange(len(stage_labels))
        width = 0.155

        for m_idx, (m_key, m_lbl, col, _) in enumerate(ALL_MODELS_ORDER):
            means, stds = [], []
            for st in stage_labels:
                r = sub_h[(sub_h["degradation_stage"] == st) & (sub_h["model"] == m_key)].iloc[0]
                means.append(float(r["rmse_mean"]))
                stds.append(float(r["rmse_std"]))
            offset = (m_idx - 2.0) * width
            ax.bar(x + offset, means, width=width, yerr=stds, capsize=2.2, color=col, alpha=0.92, label=m_lbl)

        x_labels = []
        for st in stage_labels:
            r0 = sub_h[(sub_h["degradation_stage"] == st) & (sub_h["model"] == "persistence")].iloc[0]
            x_labels.append(f"{display_map[st]}\nE={r0['n_engines_mean']:.0f}, W={r0['n_windows_mean']:.0f}")

        ax.set_xticks(x)
        ax.set_xticklabels(x_labels, fontsize=8.4)
        ax.set_ylabel("Engine-equal RMSE (norm)")
        ax.set_title(f"Horizon h={h_val}", fontweight="bold")
        ax.grid(axis="y", alpha=0.25)

    handles, labels = axes[0].get_legend_handles_labels()
    v_title = "All Held-Out Test Engines" if variant == "all_test_engines" else "Full Run-to-Failure Test Engines Only"
    fig.suptitle(f"Exp 4: Degradation Stage Breakdown — {v_title} (± 1 SD)", y=0.99, fontsize=12.5, fontweight="bold")
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.945), ncol=5, frameon=False, fontsize=8.2)
    fig.tight_layout(rect=[0, 0, 1, 0.89])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def run_exp4(
    quick: bool = False,
    output_dir: Path | None = None,
    figures_dir: Path | None = None,
) -> dict[str, Any]:
    """Execute Experiment 4 on all test engines and full-run-only test engines."""
    t0 = time.perf_counter()
    root, base_cfg, dmd_cfg, lstm_cfg, exp_cfg = load_experiment_configs()
    git_commit, config_hash = get_provenance(root)
    results_dir = output_dir if output_dir is not None else (root / "results")
    fig_dir = figures_dir if figures_dir is not None else resolve_path(base_cfg, "figures_dir")
    results_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = resolve_path(base_cfg, "checkpoints_dir") / "exp4"

    seeds = [int(exp_cfg["quick_seed"])] if quick else [int(s) for s in exp_cfg["full_seeds"]]
    e4_cfg = exp_cfg["experiment_4"]
    bins = [float(b) for b in e4_cfg["stage_bins"]]
    labels = [str(l) for l in e4_cfg["stage_labels"]]
    horizons = [int(h) for h in e4_cfg["horizons"]]
    variants = [str(v) for v in e4_cfg["variants"]]
    mape_eps = float(base_cfg["evaluation"]["mape_eps"])

    df = load_unified_cmapss()
    raw_rows: list[dict[str, Any]] = []

    for seed in seeds:
        store = LazyWindowStore(seed=seed, sensor_set="default", unified_df=df)
        models = fit_frozen_models(
            store=store,
            seed=seed,
            base_cfg=base_cfg,
            dmd_cfg=dmd_cfg,
            lstm_cfg_best=lstm_cfg,
            ckpt_dir=ckpt_dir,
            tag="stage",
        )
        for variant in variants:
            raw_rows.extend(
                _evaluate_variant_by_stage(
                    models=models,
                    store=store,
                    seed=seed,
                    variant=variant,
                    bins=bins,
                    labels=labels,
                    horizons=horizons,
                    mape_eps=mape_eps,
                )
            )

    raw_df = pd.DataFrame(raw_rows)
    sum_df = (
        raw_df.groupby(["variant", "degradation_stage", "model", "metric", "horizon"], as_index=False)
        .agg(
            n_seeds=("seed", "nunique"),
            n_engines_mean=("n_engines", "mean"),
            n_windows_mean=("n_windows", "mean"),
            rmse_mean=("value", "mean"),
            rmse_std=("value", "std"),
        )
        .sort_values(["variant", "metric", "horizon", "degradation_stage", "model"])
        .reset_index(drop=True)
    )
    sum_df["rmse_std"] = sum_df["rmse_std"].fillna(0.0)

    p_raw = results_dir / "exp4_stage_raw.csv"
    p_sum = results_dir / "exp4_stage_summary.csv"
    append_provenance(raw_df, git_commit, config_hash).to_csv(p_raw, index=False)
    append_provenance(sum_df, git_commit, config_hash).to_csv(p_sum, index=False)

    p_fig_all = plot_exp4_variant(sum_df, "all_test_engines", labels, fig_dir / "exp4_stage_all_test_engines.png")
    p_fig_full = plot_exp4_variant(sum_df, "full_run_only", labels, fig_dir / "exp4_stage_full_run_only.png")

    runtime_sec = float(time.perf_counter() - t0)
    LOGGER.info("Exp 4 complete in %.2fs (quick=%s, seeds=%s)", runtime_sec, quick, seeds)
    return {
        "raw": p_raw,
        "summary": p_sum,
        "fig_all": p_fig_all,
        "fig_full": p_fig_full,
        "runtime_sec": runtime_sec,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Experiment 4: Degradation Stage Breakdown.")
    parser.add_argument("--quick", action="store_true", help="Smoke test on 1 seed.")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
    out = run_exp4(quick=args.quick)
    print(f"Exp 4 finished in {out['runtime_sec']:.2f}s -> {out['summary']}")


if __name__ == "__main__":
    main()
