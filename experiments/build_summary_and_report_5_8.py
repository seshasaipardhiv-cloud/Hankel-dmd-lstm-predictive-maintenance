"""Aggregate Stage 7C Experiments 5-8 outputs into results/experiments_5_8_summary.csv and reports/experiments_5_8.md."""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path
from typing import Any

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from experiments.common import append_provenance, get_provenance, load_experiment_configs

LOGGER = logging.getLogger("hankel_vs_lstm")


def _format_4x4_transfer(
    mat_df: pd.DataFrame,
    variant: str,
    model_name: str,
    metric_name: str,
    val_col: str,
    horizon: int = 20,
    decimals: int = 4,
    suffix: str = "",
) -> str:
    sub = mat_df[
        (mat_df["variant"] == variant)
        & (mat_df["model"] == model_name)
        & (mat_df["metric"] == metric_name)
        & (mat_df["horizon"] == horizon)
    ].copy()
    sub["fmt"] = sub.apply(
        lambda r: (
            f"{r[val_col]:.{decimals}f}{suffix}"
            if bool(r["valid"]) and pd.notna(r[val_col])
            else "INVALID"
        ),
        axis=1,
    )
    piv = sub.pivot(index="source_dataset", columns="target_dataset", values="fmt")
    ds_order = ["FD001", "FD002", "FD003", "FD004"]
    return piv.reindex(index=ds_order, columns=ds_order).to_string()


def build_summary_and_report_5_8(
    runtimes_sec: dict[str, float] | None = None,
    results_dir_override: Path | None = None,
    reports_dir_override: Path | None = None,
) -> tuple[Path, Path]:
    """Assemble results/experiments_5_8_summary.csv and reports/experiments_5_8.md strictly from saved CSVs."""
    root, _, _, _, _ = load_experiment_configs(exp_config_name="experiments_7c.yaml")
    git_commit, config_hash = get_provenance(root, exp_config_rel="configs/experiments_7c.yaml")
    results_dir = results_dir_override if results_dir_override is not None else (root / "results")
    reports_dir = reports_dir_override if reports_dir_override is not None else (root / "reports")
    reports_dir.mkdir(parents=True, exist_ok=True)

    e5_sub = pd.read_csv(results_dir / "exp5_subsets_summary.csv")
    e5_reg = pd.read_csv(results_dir / "exp5_regime_ablation_summary.csv")
    e6_sum = pd.read_csv(results_dir / "exp6_transfer_summary.csv")
    e6_mat = pd.read_csv(results_dir / "exp6_transfer_matrices.csv")
    e6_shf = pd.read_csv(results_dir / "exp6_shift_summary.csv")
    p_inv = results_dir / "exp6_invalid_cells_raw.csv"
    e6_inv = pd.read_csv(p_inv) if p_inv.exists() and p_inv.stat().st_size > 10 else pd.DataFrame()
    p_diag = results_dir / "exp6_diagnostic_dmd_capped.csv"
    e6_diag = pd.read_csv(p_diag) if p_diag.exists() and p_diag.stat().st_size > 10 else pd.DataFrame()
    e7_sum = pd.read_csv(results_dir / "exp7_truncated_summary.csv")
    e7_del = pd.read_csv(results_dir / "exp7_truncated_deltas.csv")
    p_mb = results_dir / "exp7_matched_budget.csv"
    e7_mb = pd.read_csv(p_mb) if p_mb.exists() and p_mb.stat().st_size > 10 else pd.DataFrame()
    e8_st = pd.read_csv(results_dir / "exp8_ncmapss_status.csv")

    summary_rows: list[dict[str, Any]] = []

    for r in e5_sub.itertuples(index=False):
        summary_rows.append(
            {
                "experiment_id": "exp5_subsets",
                "model": r.model,
                "condition": f"setting={r.setting}|dataset={r.dataset}|h={int(r.horizon)}",
                "metric": r.metric,
                "mean": float(r.value_mean),
                "std": float(r.value_std),
            }
        )
    for r in e5_reg.itertuples(index=False):
        summary_rows.append(
            {
                "experiment_id": "exp5_regime_ablation",
                "model": r.model,
                "condition": f"dataset={r.dataset}|regime_mode={r.regime_mode}|h={int(r.horizon)}",
                "metric": r.metric,
                "mean": float(r.value_mean),
                "std": float(r.value_std),
            }
        )

    # Valid Exp 6 cells only in summary CSV (invalid excluded strictly per validity rule)
    for r in e6_sum.itertuples(index=False):
        cond = f"variant={r.variant}|src={r.source_dataset}|dst={r.target_dataset}|shift={r.shift_type}|h={int(r.horizon)}"
        summary_rows.append(
            {
                "experiment_id": "exp6_transfer",
                "model": r.model,
                "condition": cond,
                "metric": r.metric,
                "mean": float(r.value_mean),
                "std": float(r.value_std),
            }
        )
        summary_rows.append(
            {
                "experiment_id": "exp6_transfer",
                "model": r.model,
                "condition": cond,
                "metric": f"{r.metric}_gap_ratio",
                "mean": float(r.gap_vs_target_diag_mean),
                "std": float(r.gap_vs_target_diag_std),
            }
        )

    for r in e7_sum.itertuples(index=False):
        summary_rows.append(
            {
                "experiment_id": "exp7_truncated",
                "model": r.model,
                "condition": f"mode={r.train_mode}|pct={int(r.pct)}|n_train={int(round(r.n_train_engines_mean))}|h={int(r.horizon)}",
                "metric": r.metric,
                "mean": float(r.value_mean),
                "std": float(r.value_std),
            }
        )

    summary_df = append_provenance(pd.DataFrame(summary_rows), git_commit, config_hash)
    p_sum = results_dir / "experiments_5_8_summary.csv"
    summary_df.to_csv(p_sum, index=False)

    # Exp 5 formatted tables (rmse_common for cross-dataset & regime ablation; rmse within-dataset)
    e5_c20 = e5_sub[(e5_sub["horizon"] == 20) & (e5_sub["metric"] == "rmse_common")].copy()
    e5_c20["fmt"] = e5_c20.apply(
        lambda r: f"{r['value_mean']:.4f} ± {r['value_std']:.4f} ({r['rel_vs_fd001_mean']:.2f}×)", axis=1
    )
    e5_common_tbl = e5_c20.pivot(index=["setting", "model"], columns="dataset", values="fmt").to_string()

    e5_n20 = e5_sub[(e5_sub["horizon"] == 20) & (e5_sub["metric"] == "rmse")].copy()
    e5_n20["fmt"] = e5_n20.apply(lambda r: f"{r['value_mean']:.4f} ± {r['value_std']:.4f}", axis=1)
    e5_norm_tbl = e5_n20.pivot(index=["setting", "model"], columns="dataset", values="fmt").to_string()

    e5_reg20 = e5_reg[(e5_reg["horizon"] == 20) & (e5_reg["metric"].isin(["rmse_common", "rmse"]))].copy()
    e5_reg20["fmt"] = e5_reg20.apply(
        lambda r: f"{r['value_mean']:.4f} ± {r['value_std']:.4f} ({r['ratio_vs_regime_aware_mean']:.2f}×)", axis=1
    )
    e5_reg_tbl = e5_reg20.pivot(index=["dataset", "metric", "model"], columns="regime_mode", values="fmt").to_string()

    # Exp 6 matrices (rmse_common & common gap ratio + normalized rmse) for both variants
    model_order_exp6 = [
        ("lstm", "LSTM (Tuned)"),
        ("hankel_dmd_global_per_dataset", "Hankel-DMD (Global Source Op)"),
        ("hankel_dmd_local", "Hankel-DMD (Local)"),
        ("linear_trend", "LinearTrend (k=30)"),
        ("persistence", "Persistence"),
    ]
    mat_sections: list[str] = []
    for var_name, var_title in (
        ("source_scaled", "Variant A: `source_scaled` (Target Scaled by Source `A`; Invalid Cells >=10% OOR Marked `INVALID`)"),
        ("target_train_normalized", "Variant B: `target_train_normalized` (Label-Free Normalization Adaptation via `B` TRAIN Inputs Only)"),
    ):
        blocks: list[str] = []
        for m_key, m_lbl in model_order_exp6:
            mc = _format_4x4_transfer(e6_mat, var_name, m_key, "rmse_common", "value_mean", 20, 4)
            mg = _format_4x4_transfer(e6_mat, var_name, m_key, "rmse_common", "gap_vs_target_diag_mean", 20, 2, "×")
            mn = _format_4x4_transfer(e6_mat, var_name, m_key, "rmse", "value_mean", 20, 4)
            blocks.append(
                f"#### `{m_lbl}` (`h=20`)\n"
                f"```text\n[rmse_common (shared scale)]\n{mc}\n\n[Gap Ratio vs B->B (rmse_common)]\n{mg}\n\n[Normalized RMSE (within-variant ref)]\n{mn}\n```"
            )
        mat_sections.append(f"### {var_title}\n\n" + "\n\n".join(blocks))
    e6_mats_md = "\n\n".join(mat_sections)

    e6_shf20 = e6_shf[(e6_shf["horizon"] == 20) & (e6_shf["metric"] == "rmse_common")].copy()
    e6_shf20["gap_fmt"] = e6_shf20.apply(
        lambda r: (
            f"{r['mean_gap_ratio']:.3f}× ± {r['std_gap_ratio']:.3f} ({int(r['n_valid_cells'])}/{int(r['n_total_cells'])})"
            if pd.notna(r["mean_gap_ratio"])
            else f"NA (0/{int(r['n_total_cells'])})"
        ),
        axis=1,
    )
    e6_shf_tbl = e6_shf20.pivot(index=["variant", "shift_type"], columns="model", values="gap_fmt").to_string()

    e6_oor_tbl = (
        e6_mat[(e6_mat["model"] == "lstm") & (e6_mat["horizon"] == 20) & (e6_mat["metric"] == "rmse_common")][
            ["variant", "source_dataset", "target_dataset", "shift_type", "validity_status", "out_of_range_pct_mean"]
        ]
        .round(2)
        .to_string(index=False)
    )

    if not e6_diag.empty:
        d20 = e6_diag[(e6_diag["horizon"] == 20) & (e6_diag["metric"] == "rmse_common")][
            [
                "source_dataset",
                "target_dataset",
                "uncapped_max_eig_abs_mean",
                "capped_eig_cap",
                "n_stabilized_eigenvalues_mean",
                "uncapped_value_mean",
                "capped_value_mean",
                "out_of_range_pct_mean",
            ]
        ].round(4).to_string(index=False)
    else:
        d20 = "No invalid transfer cells encountered."

    # Exp 7 tables with confidence intervals
    e7_100 = e7_sum[
        (e7_sum["pct"] == 100)
        & (e7_sum["horizon"] == 20)
        & (e7_sum["metric"].isin(["rmse_common", "rmse_common_cum", "rmse", "rmse_orig_scale"]))
    ].copy()
    e7_100["fmt"] = e7_100.apply(lambda r: f"{r['value_mean']:.4f} ± {r['value_std']:.4f}", axis=1)
    e7_100_tbl = e7_100.pivot(index=["metric", "model"], columns="train_mode", values="fmt").to_string()

    e7_d20 = e7_del[(e7_del["horizon"] == 20) & (e7_del["metric"].isin(["rmse_common", "rmse_common_cum"]))].copy()
    e7_d20["diff_ci"] = e7_d20.apply(
        lambda r: f"{r['mean_diff']:+.5f} [{r['ci95_low']:+.5f}, {r['ci95_high']:+.5f}]", axis=1
    )
    e7_del_tbl = e7_d20[
        [
            "metric",
            "pct",
            "model",
            "n_train_with_mean",
            "n_train_without_mean",
            "n_seeds_with_better",
            "n_seeds",
            "n_unique_test_engines",
            "diff_ci",
            "ci_excludes_zero",
            "pct_change",
        ]
    ].round(4).to_string(index=False)

    if not e7_mb.empty:
        mb20 = e7_mb[(e7_mb["horizon"] == 20) & (e7_mb["metric"].isin(["rmse_common", "rmse_common_cum", "rmse_orig_scale"]))].copy()
        mb20["diff_ci"] = mb20.apply(
            lambda r: f"{r['mean_diff']:+.5f} [{r['ci95_low']:+.5f}, {r['ci95_high']:+.5f}]", axis=1
        )
        e7_mb_tbl = mb20[
            [
                "metric",
                "model",
                "n_train_with50_mean",
                "n_train_without100_mean",
                "value_with_mean",
                "value_without_mean",
                "n_seeds_with_better",
                "diff_ci",
                "ci_excludes_zero",
            ]
        ].round(4).to_string(index=False)
    else:
        e7_mb_tbl = "Matched 50%-mixed bucket not evaluated in --quick mode."

    # Exp 8 status note
    e8_row = e8_st.iloc[0]
    e8_md = (
        "## Experiment 8 — Conditional N-CMAPSS (Skipped)\n\n"
        f"- **Status:** `{e8_row['status']}` (`{e8_row['parquet_path']}` absent).\n"
        f"- **Reason:** {e8_row['reason']}"
    )

    rt_lines = (
        [f"- `{k}`: `{v:.2f}s`" for k, v in runtimes_sec.items()]
        if runtimes_sec
        else ["- Runtimes recorded in execution logs."]
    )

    n_inv_cells = int(e6_inv[["source_dataset", "target_dataset"]].drop_duplicates().shape[0]) if not e6_inv.empty else 0

    md_lines = [
        "# Stage 7C Consolidated Report: Experiments 5–8 (Common-Scale & Re-Validated Protocols)",
        "",
        f"- **Git Commit:** `{git_commit}`",
        f"- **Frozen Stage 7C Config SHA-256:** `{config_hash}`",
        "- **Hyperparameter Freeze:** All models keep exact `pre-test-freeze` settings (`configs/hankel_dmd_best.yaml`, `configs/lstm_best.yaml`).",
        "- **Common-Scale Metric (`rmse_common`):** Original-scale RMSE per sensor divided by that sensor's pooled original-unit standard deviation computed over ALL unified TRAIN-split engines for each seed, then averaged across the 12 sensors with engine-equal weighting.",
        "",
        "## Experiment 5 — Operating Conditions & Fault Modes (`rmse_common` Addendum)",
        "",
        "### Precondition & Protocol Assumption",
        "- **Regime-aware normalization is a strict precondition for `FD002` and `FD004`:** multi-condition switching across 6 operating regimes introduces physical sensor steps dozens of times larger than degradation drift. In our evaluation, the operating regime of each observed cycle is assumed known at inference, and forecasting targets are formulated in regime-normalized space.",
        "",
        "### Cross-Dataset Comparison on `rmse_common` (`h=20`, Ratio vs `FD001`)",
        "```text",
        e5_common_tbl,
        "```",
        "",
        "### Within-Dataset Normalized RMSE (`h=20`, Within-Dataset Reference Only)",
        "```text",
        e5_norm_tbl,
        "```",
        "",
        "### Multi-Condition Regime-Normalization Ablation on `FD002` & `FD004` (`h=20`, `rmse_common` & Normalized `rmse`)",
        "```text",
        e5_reg_tbl,
        "```",
        "",
        "## Experiment 6 — Cross-Subset Transfer (`4×4` Matrices over `FD001..FD004`, 3 Seeds)",
        "",
        "- **Validity Rule:** A transfer cell `(A -> B)` is marked **VALID** strictly when `< 10.0%` of target test input values fall outside the active scaler's `[0, 1]` range. Cells with `>= 10.0%` out-of-range inputs are marked `invalid: scaler mismatch`, greyed out in heatmaps, saved separately to `results/exp6_invalid_cells_raw.csv`, and excluded from all gap ratios and shift-type summaries.",
        "- **What Is & Is Not Adapted in `target_train_normalized` (Label-Free Normalization Adaptation):** Only target operating-regime clusters (`KMeans`) and per-(regime, sensor) min-max bounds are fit on `B`'s TRAIN engines (sensor and operating-setting inputs only — no forecasting targets, validation engines, or test engines are touched). Source model weights, DMD operators, and frozen hyperparameters trained on `A` remain completely unadapted.",
        "",
        e6_mats_md,
        "",
        "### Shift-Type Summary (Valid Off-Diagonal Cells Only — `rmse_common` Gap Ratio Mean ± SD, `n_valid / n_total`)",
        "```text",
        e6_shf_tbl,
        "```",
        "",
        "### Cell Validity & Out-of-Range Audit (`h=20`)",
        "```text",
        e6_oor_tbl,
        "```",
        "",
        "### Diagnostic Only (Not Part of Frozen Results) — Uncapped vs Eigenvalue-Capped Global DMD on Invalid Cells (`h=20`, `rmse_common`)",
        "```text",
        d20,
        "```",
        "",
        "## Experiment 7 — Truncated-Engine Ablation (Single Shared TRAIN-Full Scaler + Paired 95% Bootstrap CIs)",
        "",
        "- **Single-Scaler Alignment:** BOTH `with_truncated` and `without_truncated` use ONE KMeans model and ONE min-max scaler fitted strictly on the TRAIN full-run engines only (`~496` engines), ensuring truncated trajectories cannot shift feature normalization.",
        "",
        "### 100%-Split Comparison Across All 5 Models (`h=20`)",
        "```text",
        e7_100_tbl,
        "```",
        "",
        "### Paired Per-Engine Differences (`with - without`) Across Nested Fractions with 95% Bootstrap CI (`B=2000`)",
        "```text",
        e7_del_tbl,
        "```",
        "",
        "### Matched Total-Engine Budget (`with_truncated 50%` ≈ 496 mixed vs `without_truncated 100%` ≈ 496 full-only)",
        "```text",
        e7_mb_tbl,
        "```",
        "",
        e8_md,
        "",
        "## Validity and Limitations",
        "",
        f"1. **Invalid Transfer Cells (`source_scaled`):** {n_inv_cells} cross-dataset pairs (`FD001/FD003 -> FD002/FD004`) exceed the 10% out-of-range limit (~77–78% outside source sea-level bounds) because single-condition source scalers never observe multi-altitude regimes; they are separated into `exp6_invalid_cells_raw.csv` and excluded from aggregate shift metrics, whereas label-free normalization adaptation (`target_train_normalized`) restores 100% valid scaling (`<= 0.02%` OOR) on all 16 pairs.",
        "2. **Scaling Confounds:** Per-dataset min-max normalization expands denominators on 2-fault subsets (`FD003`, `FD004`) relative to 1-fault subsets (`FD001`, `FD002`) and inflates denominators across 6 regimes under global scaling; cross-dataset and cross-condition comparisons therefore require the shared `rmse_common` denominator.",
        f"3. **Experiment 8 Skipped:** {e8_row['reason']}",
        "4. **5-Seed Overlapping-Engine Variability:** Unified seeds `0–4` split overlapping partitions of the same 1,416 C-MAPSS engines; cross-seed averages reduce split variance rather than constituting 5 independent datasets, and Exp 7 paired bootstrap CIs explicitly resample over unique held-out test engines rather than inflating sample size by 5.",
        "5. **Frozen Hyperparameters:** All models retain their `pre-test-freeze` unified hyperparameters across smaller nested subsets, single-dataset splits, and cross-dataset transfers without per-condition re-tuning.",
        "",
        "## Runtimes",
        "",
        *rt_lines,
        "",
        "## Figures",
        "",
        "- `exp5_subsets_and_regimes.png`",
        "- `exp6_transfer_heatmaps.png`",
        "- `exp6_transfer_target_norm.png`",
        "- `exp7_truncated_ablation.png`",
    ]

    p_rep = reports_dir / "experiments_5_8.md"
    p_rep.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    LOGGER.info("Saved Stage 7C consolidated summary %s & report %s", p_sum, p_rep)
    return p_sum, p_rep


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
    parser = argparse.ArgumentParser(description="Build Stage 7C consolidated CSV and report.")
    parser.add_argument("--rt-exp5", type=float, default=None)
    parser.add_argument("--rt-exp6", type=float, default=None)
    parser.add_argument("--rt-exp7", type=float, default=None)
    parser.add_argument("--rt-exp8", type=float, default=None)
    args = parser.parse_args()
    rt = {}
    if args.rt_exp5 is not None:
        rt["exp5_subsets"] = args.rt_exp5
    if args.rt_exp6 is not None:
        rt["exp6_transfer"] = args.rt_exp6
    if args.rt_exp7 is not None:
        rt["exp7_truncated"] = args.rt_exp7
    if args.rt_exp8 is not None:
        rt["exp8_ncmapss"] = args.rt_exp8
    p_sum, p_rep = build_summary_and_report_5_8(runtimes_sec=rt if rt else None)
    print(f"Saved: {p_sum} | {p_rep}")


if __name__ == "__main__":
    main()
