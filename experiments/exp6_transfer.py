"""Experiment 6: Cross-subset domain transfer (4x4 matrices A -> B over FD001-FD004)."""

from __future__ import annotations

import argparse
import logging
import sys
import time
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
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
from experiments.domain_stores import (
    DATASET_META,
    TransferGlobalDMDAdapter,
    build_transfer_store,
    fit_single_dataset_domain_artifacts,
)
from src.data.unified import load_unified_cmapss
from src.eval.harness import run_evaluation
from src.utils.config import resolve_path

LOGGER = logging.getLogger("hankel_vs_lstm")


def classify_domain_shift(source_dataset: str, target_dataset: str) -> str:
    """Label whether transfer changes regimes only, fault modes only, both, or neither."""
    if source_dataset == target_dataset:
        return "same_domain"
    reg_diff = DATASET_META[source_dataset]["n_regimes"] != DATASET_META[target_dataset]["n_regimes"]
    flt_diff = DATASET_META[source_dataset]["n_faults"] != DATASET_META[target_dataset]["n_faults"]
    if reg_diff and flt_diff:
        return "regime_and_fault"
    if reg_diff:
        return "regime_only"
    if flt_diff:
        return "fault_only"
    return "same_domain"


def _fmt_cell(val: float) -> str:
    if val >= 100.0:
        return f"{val:.0f}"
    if val >= 10.0:
        return f"{val:.1f}"
    if val >= 1.0:
        return f"{val:.2f}"
    return f"{val:.3f}"


def plot_exp6_heatmaps(
    summary_df: pd.DataFrame,
    datasets: list[str],
    out_path: Path,
) -> Path:
    """Plot 2x5 grid of 4x4 transfer matrices: Row 1 Normalized RMSE (h=20), Row 2 Ratio to Target Diagonal."""
    plt.rcParams.update({
        "figure.dpi": 135,
        "font.size": 8.6,
    })
    fig, axes = plt.subplots(2, len(ALL_MODELS_ORDER), figsize=(18.5, 7.6), sharex=True, sharey=True)

    sub = summary_df[(summary_df["horizon"] == 20) & (summary_df["metric"] == "rmse")].copy()
    rmse_vals = sub["value_mean"].to_numpy(dtype=np.float64)
    gap_vals = sub["gap_vs_target_diag_mean"].to_numpy(dtype=np.float64)
    r_vmin = max(1e-3, float(np.nanmin(rmse_vals)))
    r_vmax = max(r_vmin * 2.0, float(np.nanmax(rmse_vals)))
    g_vmin = max(0.8, float(np.nanmin(gap_vals)))
    g_vmax = max(g_vmin * 2.0, float(np.nanmax(gap_vals)))

    for col_idx, (m_key, m_lbl, _, _) in enumerate(ALL_MODELS_ORDER):
        m_sub = sub[sub["model"] == m_key]
        mat_rmse = np.zeros((len(datasets), len(datasets)), dtype=np.float64)
        mat_gap = np.zeros((len(datasets), len(datasets)), dtype=np.float64)
        for i, src in enumerate(datasets):
            for j, dst in enumerate(datasets):
                row = m_sub[(m_sub["source_dataset"] == src) & (m_sub["target_dataset"] == dst)].iloc[0]
                mat_rmse[i, j] = float(row["value_mean"])
                mat_gap[i, j] = float(row["gap_vs_target_diag_mean"])

        for row_idx, (mat, vmin, vmax, cmap, r_title) in enumerate(
            [
                (mat_rmse, r_vmin, r_vmax, "YlGnBu", f"{m_lbl}\nNorm. RMSE (h=20)"),
                (mat_gap, g_vmin, g_vmax, "OrRd", "Gap Ratio vs Target Diag."),
            ]
        ):
            ax = axes[row_idx, col_idx]
            norm = LogNorm(vmin=vmin, vmax=vmax)
            im = ax.imshow(mat, cmap=cmap, norm=norm, aspect="auto")
            log_mid = np.sqrt(vmin * vmax)

            for i in range(len(datasets)):
                for j in range(len(datasets)):
                    val = mat[i, j]
                    txt_col = "white" if val > log_mid else "#1a202c"
                    fw = "bold" if i == j else "normal"
                    suffix = "×" if row_idx == 1 else ""
                    ax.text(
                        j,
                        i,
                        f"{_fmt_cell(val)}{suffix}",
                        ha="center",
                        va="center",
                        color=txt_col,
                        fontsize=7.8,
                        fontweight=fw,
                    )
                    if i == j:
                        rect = plt.Rectangle((j - 0.5, i - 0.5), 1, 1, fill=False, edgecolor="#1a202c", linewidth=1.4)
                        ax.add_patch(rect)

            ax.set_xticks(np.arange(len(datasets)))
            ax.set_xticklabels(datasets, fontsize=8.0, fontweight="bold")
            ax.set_yticks(np.arange(len(datasets)))
            ax.set_yticklabels(datasets, fontsize=8.0, fontweight="bold")
            if row_idx == 0:
                ax.set_title(r_title, fontweight="bold", fontsize=9.2)
            elif col_idx == 0:
                ax.set_ylabel("Source (Train A)  [Gap Ratio]", fontweight="bold")
            if row_idx == 0 and col_idx == 0:
                ax.set_ylabel("Source (Train A)  [RMSE]", fontweight="bold")
            if row_idx == 1:
                ax.set_xlabel("Target (Test B)", fontweight="bold")

            cbar = fig.colorbar(im, ax=ax, fraction=0.045, pad=0.03)
            cbar.ax.tick_params(labelsize=7.0)

    fig.suptitle(
        "Exp 6: Cross-Subset Domain Transfer (h=20, 3 Seeds; Unseen Regimes Assigned via Source KMeans)",
        y=0.99,
        fontsize=12.0,
        fontweight="bold",
    )
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def run_exp6(
    quick: bool = False,
    output_dir: Path | None = None,
    figures_dir: Path | None = None,
) -> dict[str, Any]:
    """Execute Experiment 6 cross-subset transfer (FD001-FD004 4x4 matrices)."""
    t0 = time.perf_counter()
    root, base_cfg, dmd_cfg, lstm_cfg, exp_cfg = load_experiment_configs(exp_config_name="experiments_5_8.yaml")
    git_commit, config_hash = get_provenance(root, exp_config_rel="configs/experiments_5_8.yaml")

    results_dir = output_dir if output_dir is not None else (root / "results")
    fig_dir = figures_dir if figures_dir is not None else resolve_path(base_cfg, "figures_dir")
    results_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = resolve_path(base_cfg, "checkpoints_dir") / "exp6"

    e6_cfg = exp_cfg["experiment_6"]
    seeds = [int(s) for s in (e6_cfg["quick_seeds"] if quick else e6_cfg["seeds"])]
    datasets = [str(d) for d in e6_cfg["datasets"]]
    horizons = tuple(int(h) for h in e6_cfg["horizons"])
    model_names = tuple(str(m) for m in e6_cfg["models"])

    df = load_unified_cmapss()
    raw_rows: list[dict[str, Any]] = []

    for seed in seeds:
        for src_ds in datasets:
            src_art = fit_single_dataset_domain_artifacts(
                dataset=src_ds,
                seed=seed,
                regime_mode="regime_aware",
                unified_df=df,
            )
            in_domain_store, _ = build_transfer_store(
                source_dataset=src_ds,
                target_dataset=src_ds,
                seed=seed,
                unified_df=df,
                source_artifacts=src_art,
            )
            n_tr_eng = len(in_domain_store.split_dict["train"])
            fitted_models = fit_frozen_models(
                store=in_domain_store,
                seed=seed,
                base_cfg=base_cfg,
                dmd_cfg=dmd_cfg,
                lstm_cfg_best=lstm_cfg,
                ckpt_dir=ckpt_dir,
                tag=f"transfer_src_{src_ds}",
                model_names=model_names,
            )

            for dst_ds in datasets:
                t_store, t_meta = build_transfer_store(
                    source_dataset=src_ds,
                    target_dataset=dst_ds,
                    seed=seed,
                    unified_df=df,
                    source_artifacts=src_art,
                )
                oor = t_meta["target_oor"]
                shift_type = classify_domain_shift(src_ds, dst_ds)

                for m_key, base_model in fitted_models.items():
                    eval_model = (
                        TransferGlobalDMDAdapter(base_model, source_dataset=src_ds)
                        if getattr(base_model, "requires_dataset_ids", False) and dst_ds != src_ds
                        else base_model
                    )
                    s_df, _ = run_evaluation(
                        model=eval_model,
                        split="test",
                        seed=seed,
                        scope=dst_ds,
                        allow_test=True,
                        store=t_store,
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
                                "source_dataset": src_ds,
                                "target_dataset": dst_ds,
                                "shift_type": shift_type,
                                "source_n_regimes": DATASET_META[src_ds]["n_regimes"],
                                "target_n_regimes": DATASET_META[dst_ds]["n_regimes"],
                                "model": m_key,
                                "horizon": int(r.horizon),
                                "metric": str(r.metric),
                                "value": float(r.value),
                                "n_train_engines": n_tr_eng,
                                "n_test_engines": int(r.n_engines),
                                "n_test_windows": int(r.n_windows),
                                "out_of_range_below0": int(oor["below_zero"]),
                                "out_of_range_above1": int(oor["above_one"]),
                                "out_of_range_total": int(oor["out_of_range_total"]),
                                "out_of_range_pct": float(oor["out_of_range_pct"]),
                                "fit_time_sec": float(r.fit_time_sec),
                                "predict_time_per_1k_sec": float(r.predict_time_per_1k_sec),
                            }
                        )

    raw_df = pd.DataFrame(raw_rows)
    # Pair with in-domain diagonal B -> B for generalization gap ratio RMSE(A->B)/RMSE(B->B)
    diag_ref = (
        raw_df[raw_df["source_dataset"] == raw_df["target_dataset"]][
            ["seed", "target_dataset", "model", "horizon", "metric", "value"]
        ]
        .rename(columns={"value": "diag_target_value"})
    )
    raw_df = pd.merge(raw_df, diag_ref, on=["seed", "target_dataset", "model", "horizon", "metric"], how="left")
    raw_df["gap_vs_target_diag"] = raw_df["value"] / raw_df["diag_target_value"]
    raw_df = append_provenance(raw_df, git_commit, config_hash)

    sum_df = (
        raw_df.groupby(
            [
                "source_dataset",
                "target_dataset",
                "shift_type",
                "source_n_regimes",
                "target_n_regimes",
                "model",
                "horizon",
                "metric",
            ],
            as_index=False,
        )
        .agg(
            n_seeds=("seed", "nunique"),
            value_mean=("value", "mean"),
            value_std=("value", "std"),
            diag_target_mean=("diag_target_value", "mean"),
            gap_vs_target_diag_mean=("gap_vs_target_diag", "mean"),
            gap_vs_target_diag_std=("gap_vs_target_diag", "std"),
            out_of_range_pct_mean=("out_of_range_pct", "mean"),
            out_of_range_pct_std=("out_of_range_pct", "std"),
            n_test_engines_mean=("n_test_engines", "mean"),
            n_test_windows_mean=("n_test_windows", "mean"),
        )
    )
    for c in ("value_std", "gap_vs_target_diag_std", "out_of_range_pct_std"):
        sum_df[c] = sum_df[c].fillna(0.0)
    sum_df = append_provenance(sum_df, git_commit, config_hash)

    mat_df = sum_df[sum_df["horizon"].isin([1, 20]) & sum_df["metric"].isin(["rmse", "rmse_cum", "rmse_orig_scale"])].copy()

    p_raw = results_dir / "exp6_transfer_raw.csv"
    p_sum = results_dir / "exp6_transfer_summary.csv"
    p_mat = results_dir / "exp6_transfer_matrices.csv"
    raw_df.to_csv(p_raw, index=False)
    sum_df.to_csv(p_sum, index=False)
    mat_df.to_csv(p_mat, index=False)

    fig_path = plot_exp6_heatmaps(sum_df, datasets, fig_dir / "exp6_transfer_heatmaps.png")
    elapsed = float(time.perf_counter() - t0)
    LOGGER.info("Exp 6 finished in %.2fs -> %s", elapsed, p_sum)
    return {
        "raw_csv": p_raw,
        "summary_csv": p_sum,
        "matrices_csv": p_mat,
        "figure": fig_path,
        "runtime_sec": elapsed,
    }


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
    parser = argparse.ArgumentParser(description="Run Stage 7B Experiment 6 (cross-subset transfer).")
    parser.add_argument("--quick", action="store_true", help="Run 1 seed smoke run.")
    args = parser.parse_args()
    out = run_exp6(quick=args.quick)
    print(f"Exp 6 complete in {out['runtime_sec']:.2f}s | {out['summary_csv']}")


if __name__ == "__main__":
    main()
