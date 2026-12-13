"""Experiment 6 (Stage 7C): Cross-subset transfer with validity rule, rmse_common, and label-free adaptation."""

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
    get_provenance,
    load_experiment_configs,
)
from experiments.domain_stores import (
    DATASET_META,
    TransferGlobalDMDAdapter,
    build_transfer_store,
    fit_single_dataset_domain_artifacts,
)
from experiments.eval_common import (
    compute_pooled_train_sensor_stds,
    evaluate_with_common_metric,
    load_or_fit_frozen_models,
)
from src.data.unified import load_unified_cmapss
from src.models.hankel_dmd import HankelDMDForecaster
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


def is_valid_transfer_oor(oor_pct: float, threshold_pct: float = 10.0) -> bool:
    """Return True iff target input out-of-range percentage is strictly below threshold."""
    return float(oor_pct) < float(threshold_pct)


def _fmt_cell(val: float) -> str:
    if val >= 100.0:
        return f"{val:.0f}"
    if val >= 10.0:
        return f"{val:.1f}"
    if val >= 1.0:
        return f"{val:.2f}"
    return f"{val:.3f}"


def plot_exp6_variant_heatmaps(
    mat_df: pd.DataFrame,
    variant: str,
    datasets: list[str],
    out_path: Path,
) -> Path:
    """Plot 2x5 transfer matrices for one variant: Row 1 rmse_common, Row 2 gap ratio (invalid masked grey)."""
    plt.rcParams.update({
        "figure.dpi": 135,
        "font.size": 8.6,
    })
    fig, axes = plt.subplots(2, len(ALL_MODELS_ORDER), figsize=(18.5, 7.8), sharex=True, sharey=True)

    sub = mat_df[(mat_df["variant"] == variant) & (mat_df["horizon"] == 20) & (mat_df["metric"] == "rmse_common")].copy()
    valid_sub = sub[sub["valid"]]
    rmse_vals = valid_sub["value_mean"].dropna().to_numpy(dtype=np.float64)
    gap_vals = valid_sub["gap_vs_target_diag_mean"].dropna().to_numpy(dtype=np.float64)
    r_vmin = max(1e-3, float(np.nanmin(rmse_vals)))
    r_vmax = max(r_vmin * 1.6, float(np.nanmax(rmse_vals)))
    g_vmin = max(0.85, float(np.nanmin(gap_vals)))
    g_vmax = max(g_vmin * 1.5, float(np.nanmax(gap_vals)))

    for col_idx, (m_key, m_lbl, _, _) in enumerate(ALL_MODELS_ORDER):
        m_sub = sub[sub["model"] == m_key]
        mat_rmse = np.full((len(datasets), len(datasets)), np.nan, dtype=np.float64)
        mat_gap = np.full((len(datasets), len(datasets)), np.nan, dtype=np.float64)
        mat_valid = np.ones((len(datasets), len(datasets)), dtype=bool)
        mat_oor = np.zeros((len(datasets), len(datasets)), dtype=np.float64)
        for i, src in enumerate(datasets):
            for j, dst in enumerate(datasets):
                row = m_sub[(m_sub["source_dataset"] == src) & (m_sub["target_dataset"] == dst)].iloc[0]
                is_v = bool(row["valid"])
                mat_valid[i, j] = is_v
                mat_oor[i, j] = float(row["out_of_range_pct_mean"])
                if is_v:
                    mat_rmse[i, j] = float(row["value_mean"])
                    mat_gap[i, j] = float(row["gap_vs_target_diag_mean"])

        for row_idx, (mat, vmin, vmax, cmap_name, r_title) in enumerate(
            [
                (mat_rmse, r_vmin, r_vmax, "YlGnBu", f"{m_lbl}\nrmse_common (h=20)"),
                (mat_gap, g_vmin, g_vmax, "OrRd", "Common Gap Ratio vs B->B"),
            ]
        ):
            ax = axes[row_idx, col_idx]
            cmap_obj = plt.get_cmap(cmap_name).copy()
            cmap_obj.set_bad(color="#d9dde3")
            masked_mat = np.ma.masked_invalid(mat)
            norm = LogNorm(vmin=vmin, vmax=vmax)
            im = ax.imshow(masked_mat, cmap=cmap_obj, norm=norm, aspect="auto")
            log_mid = np.sqrt(vmin * vmax)

            for i in range(len(datasets)):
                for j in range(len(datasets)):
                    if not mat_valid[i, j]:
                        ax.text(
                            j,
                            i,
                            f"INVALID\n({mat_oor[i, j]:.0f}%)",
                            ha="center",
                            va="center",
                            color="#4a5568",
                            fontsize=6.8,
                            fontweight="bold",
                        )
                    else:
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
                ax.set_ylabel("Source (Train A) [Gap]", fontweight="bold")
            if row_idx == 0 and col_idx == 0:
                ax.set_ylabel("Source (Train A) [rmse_common]", fontweight="bold")
            if row_idx == 1:
                ax.set_xlabel("Target (Test B)", fontweight="bold")

            cbar = fig.colorbar(im, ax=ax, fraction=0.045, pad=0.03)
            cbar.ax.tick_params(labelsize=7.0)

    v_desc = (
        "Source-Scaled (Invalid Cells: ≥10% Out-of-Range Greyed Out)"
        if variant == "source_scaled"
        else "Target-Train-Normalized (Label-Free B Train Input Adaptation; Weights Fixed on A)"
    )
    fig.suptitle(f"Exp 6 Transfer ({v_desc})", y=0.99, fontsize=11.6, fontweight="bold")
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
    """Execute Stage 7C Experiment 6 (validity mask, rmse_common, target_train_normalized, DMD eig diagnostic)."""
    t0 = time.perf_counter()
    root, base_cfg, dmd_cfg, lstm_cfg, exp_cfg = load_experiment_configs(exp_config_name="experiments_7c.yaml")
    git_commit, config_hash = get_provenance(root, exp_config_rel="configs/experiments_7c.yaml")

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
    oor_thresh = float(e6_cfg.get("out_of_range_validity_threshold_pct", 10.0))
    diag_cap = float(e6_cfg.get("diagnostic_eig_cap", 1.0))

    df = load_unified_cmapss()
    all_raw_rows: list[dict[str, Any]] = []
    diag_rows: list[dict[str, Any]] = []

    for seed in seeds:
        # Fit domain artifacts ONLY on each dataset's own TRAIN split (never target val/test)
        ds_artifacts = {
            ds: fit_single_dataset_domain_artifacts(
                dataset=ds, seed=seed, regime_mode="regime_aware", unified_df=df
            )
            for ds in datasets
        }
        in_domain_stores: dict[str, Any] = {}
        in_domain_oors: dict[str, dict[str, Any]] = {}
        for ds in datasets:
            st, meta = build_transfer_store(
                source_dataset=ds,
                target_dataset=ds,
                seed=seed,
                unified_df=df,
                source_artifacts=ds_artifacts[ds],
            )
            in_domain_stores[ds] = st
            in_domain_oors[ds] = meta["target_oor"]

        pooled_stds = compute_pooled_train_sensor_stds(
            seed=seed, sensor_cols=in_domain_stores[datasets[0]].sensor_cols, unified_df=df
        )

        for src_ds in datasets:
            src_store = in_domain_stores[src_ds]
            n_tr_eng = len(src_store.split_dict["train"])
            fitted_models = load_or_fit_frozen_models(
                store=src_store,
                seed=seed,
                base_cfg=base_cfg,
                dmd_cfg=dmd_cfg,
                lstm_cfg_best=lstm_cfg,
                ckpt_dir=ckpt_dir,
                tag=f"transfer_src_{src_ds}",
                model_names=model_names,
                reuse_lstm_checkpoint=ckpt_dir / f"transfer_src_{src_ds}_lstm_seed{seed}.pt",
            )

            # Diagnostic-only Global DMD with eigenvalue cap = 1.0 (fit on src_ds TRAIN only)
            gcfg = dmd_cfg["global"]
            max_h = int(base_cfg["windowing"]["max_horizon"])
            diag_dmd = HankelDMDForecaster(
                q=int(gcfg["q"]),
                rank=gcfg["rank"],
                reg=float(gcfg["reg"]),
                mode="global",
                global_scope=str(gcfg["global_scope"]),
                max_horizon=max_h,
                stabilize=True,
                eig_cap=diag_cap,
                imag_tol=1e-2,
                n_target_features=src_store.n_sensor_features,
            )
            diag_dmd.fit(list(src_store.iter_engine_trajectories("train")))
            uncapped_op = fitted_models["hankel_dmd_global_per_dataset"].operators_[src_ds]
            capped_op = diag_dmd.operators_[src_ds]

            for dst_ds in datasets:
                shift_type = classify_domain_shift(src_ds, dst_ds)

                # Variant 1: source_scaled (all target B normalization uses source A KMeans & scaler)
                t_store_src, t_meta_src = build_transfer_store(
                    source_dataset=src_ds,
                    target_dataset=dst_ds,
                    seed=seed,
                    unified_df=df,
                    source_artifacts=ds_artifacts[src_ds],
                )
                oor_src = t_meta_src["target_oor"]
                valid_src = is_valid_transfer_oor(oor_src["out_of_range_pct"], oor_thresh)
                status_src = "valid" if valid_src else "invalid: scaler mismatch"

                for m_key, base_model in fitted_models.items():
                    eval_model = (
                        TransferGlobalDMDAdapter(base_model, source_dataset=src_ds)
                        if getattr(base_model, "requires_dataset_ids", False) and dst_ds != src_ds
                        else base_model
                    )
                    s_df, _ = evaluate_with_common_metric(
                        model=eval_model,
                        store=t_store_src,
                        pooled_stds=pooled_stds,
                        split="test",
                        seed=seed,
                        scope=dst_ds,
                        horizons=horizons,
                        allow_test=True,
                    )
                    for r in s_df.itertuples(index=False):
                        all_raw_rows.append(
                            {
                                "variant": "source_scaled",
                                "seed": seed,
                                "source_dataset": src_ds,
                                "target_dataset": dst_ds,
                                "shift_type": shift_type,
                                "valid": valid_src,
                                "validity_status": status_src,
                                "source_n_regimes": DATASET_META[src_ds]["n_regimes"],
                                "target_n_regimes": DATASET_META[dst_ds]["n_regimes"],
                                "model": m_key,
                                "horizon": int(r.horizon),
                                "metric": str(r.metric),
                                "value": float(r.value),
                                "n_train_engines": n_tr_eng,
                                "n_test_engines": int(r.n_engines),
                                "n_test_windows": int(r.n_windows),
                                "out_of_range_pct": float(oor_src["out_of_range_pct"]),
                                "out_of_range_total": int(oor_src["out_of_range_total"]),
                            }
                        )

                # Diagnostic-only re-run on invalid source_scaled transfers
                if not valid_src:
                    eval_uncapped = TransferGlobalDMDAdapter(fitted_models["hankel_dmd_global_per_dataset"], source_dataset=src_ds)
                    eval_capped = TransferGlobalDMDAdapter(diag_dmd, source_dataset=src_ds)
                    su_df, _ = evaluate_with_common_metric(
                        model=eval_uncapped, store=t_store_src, pooled_stds=pooled_stds,
                        split="test", seed=seed, scope=dst_ds, horizons=horizons, allow_test=True,
                    )
                    sc_df, _ = evaluate_with_common_metric(
                        model=eval_capped, store=t_store_src, pooled_stds=pooled_stds,
                        split="test", seed=seed, scope=dst_ds, horizons=horizons, allow_test=True,
                    )
                    for h_val in horizons:
                        for m_name in ("rmse", "rmse_common"):
                            uv = float(su_df[(su_df["horizon"] == h_val) & (su_df["metric"] == m_name)]["value"].iloc[0])
                            cv = float(sc_df[(sc_df["horizon"] == h_val) & (sc_df["metric"] == m_name)]["value"].iloc[0])
                            diag_rows.append(
                                {
                                    "seed": seed,
                                    "source_dataset": src_ds,
                                    "target_dataset": dst_ds,
                                    "shift_type": shift_type,
                                    "horizon": h_val,
                                    "metric": m_name,
                                    "uncapped_max_eig_abs": float(uncapped_op.max_eig_abs_raw),
                                    "capped_eig_cap": float(diag_cap),
                                    "n_stabilized_eigenvalues": int(capped_op.stabilized_count),
                                    "uncapped_value": uv,
                                    "capped_value": cv,
                                    "out_of_range_pct": float(oor_src["out_of_range_pct"]),
                                }
                            )

                # Variant 2: target_train_normalized (label-free normalization adaptation via B TRAIN only)
                tgt_store = in_domain_stores[dst_ds]
                oor_tgt = in_domain_oors[dst_ds]
                valid_tgt = is_valid_transfer_oor(oor_tgt["out_of_range_pct"], oor_thresh)
                status_tgt = "valid" if valid_tgt else "invalid: scaler mismatch"

                for m_key, base_model in fitted_models.items():
                    eval_model = (
                        TransferGlobalDMDAdapter(base_model, source_dataset=src_ds)
                        if getattr(base_model, "requires_dataset_ids", False) and dst_ds != src_ds
                        else base_model
                    )
                    s_df_t, _ = evaluate_with_common_metric(
                        model=eval_model,
                        store=tgt_store,
                        pooled_stds=pooled_stds,
                        split="test",
                        seed=seed,
                        scope=dst_ds,
                        horizons=horizons,
                        allow_test=True,
                    )
                    for r in s_df_t.itertuples(index=False):
                        all_raw_rows.append(
                            {
                                "variant": "target_train_normalized",
                                "seed": seed,
                                "source_dataset": src_ds,
                                "target_dataset": dst_ds,
                                "shift_type": shift_type,
                                "valid": valid_tgt,
                                "validity_status": status_tgt,
                                "source_n_regimes": DATASET_META[src_ds]["n_regimes"],
                                "target_n_regimes": DATASET_META[dst_ds]["n_regimes"],
                                "model": m_key,
                                "horizon": int(r.horizon),
                                "metric": str(r.metric),
                                "value": float(r.value),
                                "n_train_engines": n_tr_eng,
                                "n_test_engines": int(r.n_engines),
                                "n_test_windows": int(r.n_windows),
                                "out_of_range_pct": float(oor_tgt["out_of_range_pct"]),
                                "out_of_range_total": int(oor_tgt["out_of_range_total"]),
                            }
                        )

    full_df = pd.DataFrame(all_raw_rows)
    # Pair against in-domain target diagonal B->B within same variant, seed, model, horizon, metric
    diag_ref = (
        full_df[full_df["source_dataset"] == full_df["target_dataset"]][
            ["variant", "seed", "target_dataset", "model", "horizon", "metric", "value"]
        ]
        .rename(columns={"value": "diag_target_value"})
    )
    full_df = pd.merge(
        full_df, diag_ref, on=["variant", "seed", "target_dataset", "model", "horizon", "metric"], how="left"
    )
    full_df["gap_vs_target_diag"] = full_df["value"] / full_df["diag_target_value"]
    full_df = append_provenance(full_df, git_commit, config_hash)

    # Separate invalid raw numbers completely from valid transfer CSVs & shift summaries
    invalid_raw_df = full_df[~full_df["valid"]].copy()
    valid_raw_df = full_df[full_df["valid"]].copy()

    # Valid summary across seeds (excludes invalid cells strictly)
    valid_sum_df = (
        valid_raw_df.groupby(
            [
                "variant",
                "source_dataset",
                "target_dataset",
                "shift_type",
                "valid",
                "validity_status",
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
            n_test_engines_mean=("n_test_engines", "mean"),
            n_test_windows_mean=("n_test_windows", "mean"),
        )
    )
    valid_sum_df["value_std"] = valid_sum_df["value_std"].fillna(0.0)
    valid_sum_df["gap_vs_target_diag_std"] = valid_sum_df["gap_vs_target_diag_std"].fillna(0.0)
    valid_sum_df = append_provenance(valid_sum_df, git_commit, config_hash)

    # Full 16-cell matrix frame marking invalid cells cleanly (masked NaN values)
    cell_meta = (
        full_df.groupby(
            ["variant", "source_dataset", "target_dataset", "shift_type", "model", "horizon", "metric"],
            as_index=False,
        )
        .agg(
            valid=("valid", "all"),
            validity_status=("validity_status", "first"),
            out_of_range_pct_mean=("out_of_range_pct", "mean"),
        )
    )
    mat_df = pd.merge(
        cell_meta,
        valid_sum_df[
            [
                "variant",
                "source_dataset",
                "target_dataset",
                "model",
                "horizon",
                "metric",
                "value_mean",
                "value_std",
                "gap_vs_target_diag_mean",
                "gap_vs_target_diag_std",
            ]
        ],
        on=["variant", "source_dataset", "target_dataset", "model", "horizon", "metric"],
        how="left",
    )
    mat_df = append_provenance(mat_df, git_commit, config_hash)

    # Shift-type summary (off-diagonal, VALID cells ONLY; report n_valid_cells / n_total_cells)
    off_meta = cell_meta[cell_meta["source_dataset"] != cell_meta["target_dataset"]].copy()
    total_counts = (
        off_meta.groupby(["variant", "shift_type", "model", "horizon", "metric"], as_index=False)
        .agg(n_total_cells=("target_dataset", "count"), n_valid_cells=("valid", "sum"))
    )
    valid_off = valid_sum_df[valid_sum_df["source_dataset"] != valid_sum_df["target_dataset"]].copy()
    shift_agg = (
        valid_off.groupby(["variant", "shift_type", "model", "horizon", "metric"], as_index=False)
        .agg(
            mean_value=("value_mean", "mean"),
            mean_gap_ratio=("gap_vs_target_diag_mean", "mean"),
            std_gap_ratio=("gap_vs_target_diag_mean", "std"),
            max_gap_ratio=("gap_vs_target_diag_mean", "max"),
        )
    )
    shift_sum_df = pd.merge(total_counts, shift_agg, on=["variant", "shift_type", "model", "horizon", "metric"], how="left")
    shift_sum_df["std_gap_ratio"] = shift_sum_df["std_gap_ratio"].fillna(0.0)
    shift_sum_df = append_provenance(shift_sum_df, git_commit, config_hash)

    diag_df = (
        pd.DataFrame(diag_rows)
        .groupby(["source_dataset", "target_dataset", "shift_type", "horizon", "metric"], as_index=False)
        .agg(
            n_seeds=("seed", "nunique"),
            uncapped_max_eig_abs_mean=("uncapped_max_eig_abs", "mean"),
            capped_eig_cap=("capped_eig_cap", "first"),
            n_stabilized_eigenvalues_mean=("n_stabilized_eigenvalues", "mean"),
            uncapped_value_mean=("uncapped_value", "mean"),
            capped_value_mean=("capped_value", "mean"),
            out_of_range_pct_mean=("out_of_range_pct", "mean"),
        )
        if diag_rows
        else pd.DataFrame()
    )
    if not diag_df.empty:
        diag_df = append_provenance(diag_df, git_commit, config_hash)

    p_raw = results_dir / "exp6_transfer_raw.csv"
    p_inv = results_dir / "exp6_invalid_cells_raw.csv"
    p_sum = results_dir / "exp6_transfer_summary.csv"
    p_mat = results_dir / "exp6_transfer_matrices.csv"
    p_shf = results_dir / "exp6_shift_summary.csv"
    p_dmd = results_dir / "exp6_diagnostic_dmd_capped.csv"

    valid_raw_df.to_csv(p_raw, index=False)
    invalid_raw_df.to_csv(p_inv, index=False)
    valid_sum_df.to_csv(p_sum, index=False)
    mat_df.to_csv(p_mat, index=False)
    shift_sum_df.to_csv(p_shf, index=False)
    diag_df.to_csv(p_dmd, index=False)

    f_src = plot_exp6_variant_heatmaps(
        mat_df, "source_scaled", datasets, fig_dir / "exp6_transfer_heatmaps.png"
    )
    f_tgt = plot_exp6_variant_heatmaps(
        mat_df, "target_train_normalized", datasets, fig_dir / "exp6_transfer_target_norm.png"
    )
    elapsed = float(time.perf_counter() - t0)
    LOGGER.info("Exp 6 (Stage 7C) finished in %.2fs -> %s", elapsed, p_sum)
    return {
        "raw_csv": p_raw,
        "invalid_csv": p_inv,
        "summary_csv": p_sum,
        "matrices_csv": p_mat,
        "shift_summary_csv": p_shf,
        "diagnostic_dmd_csv": p_dmd,
        "figure": f_src,
        "figure_target_norm": f_tgt,
        "runtime_sec": elapsed,
    }


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
    parser = argparse.ArgumentParser(description="Run Stage 7C Experiment 6.")
    parser.add_argument("--quick", action="store_true", help="Run 1 seed smoke run.")
    args = parser.parse_args()
    out = run_exp6(quick=args.quick)
    print(f"Exp 6 complete in {out['runtime_sec']:.2f}s | {out['summary_csv']}")


if __name__ == "__main__":
    main()
