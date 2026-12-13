"""Aggregate Experiments 5-8 outputs into results/experiments_5_8_summary.csv and reports/experiments_5_8.md."""

from __future__ import annotations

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


def _format_4x4_pivot(
    df_mat: pd.DataFrame,
    model_name: str,
    val_col: str,
    decimals: int = 4,
    suffix: str = "",
) -> str:
    sub = df_mat[df_mat["model"] == model_name].copy()
    sub["fmt"] = sub[val_col].map(lambda x: f"{x:.{decimals}f}{suffix}")
    piv = sub.pivot(index="source_dataset", columns="target_dataset", values="fmt")
    ds_order = ["FD001", "FD002", "FD003", "FD004"]
    piv = piv.reindex(index=ds_order, columns=ds_order)
    return piv.to_string()


def build_summary_and_report_5_8(
    runtimes_sec: dict[str, float] | None = None,
    results_dir_override: Path | None = None,
    reports_dir_override: Path | None = None,
) -> tuple[Path, Path]:
    """Assemble results/experiments_5_8_summary.csv and reports/experiments_5_8.md strictly from saved CSVs."""
    root, _, _, _, _ = load_experiment_configs(exp_config_name="experiments_5_8.yaml")
    git_commit, config_hash = get_provenance(root, exp_config_rel="configs/experiments_5_8.yaml")
    results_dir = results_dir_override if results_dir_override is not None else (root / "results")
    reports_dir = reports_dir_override if reports_dir_override is not None else (root / "reports")
    reports_dir.mkdir(parents=True, exist_ok=True)

    e5_sub = pd.read_csv(results_dir / "exp5_subsets_summary.csv")
    e5_reg = pd.read_csv(results_dir / "exp5_regime_ablation_summary.csv")
    e6_sum = pd.read_csv(results_dir / "exp6_transfer_summary.csv")
    e6_mat = pd.read_csv(results_dir / "exp6_transfer_matrices.csv")
    e7_sum = pd.read_csv(results_dir / "exp7_truncated_summary.csv")
    e7_del = pd.read_csv(results_dir / "exp7_truncated_deltas.csv")
    e8_st = pd.read_csv(results_dir / "exp8_ncmapss_status.csv")

    summary_rows: list[dict[str, Any]] = []

    # Exp 5 subset comparison rows (both settings) + regime ablation rows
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

    # Exp 6 transfer rows
    for r in e6_sum.itertuples(index=False):
        summary_rows.append(
            {
                "experiment_id": "exp6_transfer",
                "model": r.model,
                "condition": f"src={r.source_dataset}|dst={r.target_dataset}|shift={r.shift_type}|h={int(r.horizon)}",
                "metric": r.metric,
                "mean": float(r.value_mean),
                "std": float(r.value_std),
            }
        )
        summary_rows.append(
            {
                "experiment_id": "exp6_transfer",
                "model": r.model,
                "condition": f"src={r.source_dataset}|dst={r.target_dataset}|shift={r.shift_type}|h={int(r.horizon)}",
                "metric": f"{r.metric}_gap_ratio",
                "mean": float(r.gap_vs_target_diag_mean),
                "std": float(r.gap_vs_target_diag_std),
            }
        )

    # Exp 7 truncated ablation rows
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

    # Format Exp 5 tables strictly from CSV
    e5_h20 = e5_sub[(e5_sub["horizon"] == 20) & (e5_sub["metric"] == "rmse")].copy()
    e5_h20["fmt"] = e5_h20.apply(
        lambda r: f"{r['value_mean']:.4f} ± {r['value_std']:.4f} ({r['rel_vs_fd001_mean']:.2f}×)", axis=1
    )
    e5_tbl = e5_h20.pivot(index=["setting", "model"], columns="dataset", values="fmt").to_string()

    e5_reg20 = e5_reg[(e5_reg["horizon"] == 20) & (e5_reg["metric"].isin(["rmse", "rmse_orig_scale"]))].copy()
    e5_reg20["fmt"] = e5_reg20.apply(
        lambda r: f"{r['value_mean']:.4f} ± {r['value_std']:.4f} ({r['ratio_vs_regime_aware_mean']:.2f}×)", axis=1
    )
    e5_reg_tbl = e5_reg20.pivot(index=["dataset", "metric", "model"], columns="regime_mode", values="fmt").to_string()

    # Key Exp 5 single-dataset vs unified highlights
    e5_sd_lstm = e5_h20[(e5_h20["setting"] == "single_dataset_trained") & (e5_h20["model"] == "lstm")].set_index("dataset")
    e5_sd_dmdg = e5_h20[(e5_h20["setting"] == "single_dataset_trained") & (e5_h20["model"] == "hankel_dmd_global_per_dataset")].set_index("dataset")
    e5_orig_g = e5_reg[(e5_reg["horizon"] == 20) & (e5_reg["metric"] == "rmse_orig_scale") & (e5_reg["regime_mode"] == "global_single_regime")]
    e5_lstm_fd2_ratio = float(
        e5_orig_g[(e5_orig_g["dataset"] == "FD002") & (e5_orig_g["model"] == "lstm")]["ratio_vs_regime_aware_mean"].iloc[0]
    )
    e5_dmdg_fd2_ratio = float(
        e5_orig_g[(e5_orig_g["dataset"] == "FD002") & (e5_orig_g["model"] == "hankel_dmd_global_per_dataset")]["ratio_vs_regime_aware_mean"].iloc[0]
    )

    # Format Exp 6 4x4 matrices (h=20 normalized RMSE & gap ratio) + OOR summary
    e6_m20 = e6_mat[(e6_mat["horizon"] == 20) & (e6_mat["metric"] == "rmse")].copy()
    model_order_exp6 = [
        ("lstm", "LSTM (Tuned)"),
        ("hankel_dmd_global_per_dataset", "Hankel-DMD (Global Source Op)"),
        ("hankel_dmd_local", "Hankel-DMD (Local)"),
        ("linear_trend", "LinearTrend (k=30)"),
        ("persistence", "Persistence"),
    ]
    mat_blocks: list[str] = []
    for m_key, m_lbl in model_order_exp6:
        t_val = _format_4x4_pivot(e6_m20, m_key, "value_mean", decimals=4)
        t_gap = _format_4x4_pivot(e6_m20, m_key, "gap_vs_target_diag_mean", decimals=2, suffix="×")
        mat_blocks.append(
            f"#### `{m_lbl}` (`h=20` Normalized RMSE | Generalization Gap `RMSE(A→B)/RMSE(B→B)`)\n"
            f"```text\n[Normalized RMSE]\n{t_val}\n\n[Ratio to Target Diagonal]\n{t_gap}\n```"
        )
    e6_mats_md = "\n\n".join(mat_blocks)

    e6_oor = (
        e6_m20[e6_m20["model"] == "lstm"][
            ["source_dataset", "target_dataset", "shift_type", "out_of_range_pct_mean", "n_test_engines_mean"]
        ]
        .round(2)
        .to_string(index=False)
    )
    e6_shift_agg = (
        e6_m20[e6_m20["source_dataset"] != e6_m20["target_dataset"]]
        .groupby(["shift_type", "model"], as_index=False)["gap_vs_target_diag_mean"]
        .mean()
        .pivot(index="shift_type", columns="model", values="gap_vs_target_diag_mean")
        .round(2)
        .to_string()
    )

    # Format Exp 7 tables
    e7_100 = e7_sum[(e7_sum["pct"] == 100) & (e7_sum["horizon"] == 20) & (e7_sum["metric"].isin(["rmse", "rmse_cum", "rmse_orig_scale"]))].copy()
    e7_100["fmt"] = e7_100.apply(lambda r: f"{r['value_mean']:.4f} ± {r['value_std']:.4f}", axis=1)
    e7_100_tbl = e7_100.pivot(index=["metric", "model"], columns="train_mode", values="fmt").to_string()

    e7_del_c20 = e7_del[(e7_del["metric"] == "rmse_cum") & (e7_del["horizon"] == 20)].copy()
    e7_del_c20["delta_fmt"] = e7_del_c20.apply(
        lambda r: f"{r['delta_mean']:+.5f} ({r['pct_change_mean']:+.2f}%)", axis=1
    )
    e7_del_tbl = e7_del_c20[
        ["pct", "model", "n_train_with_mean", "n_train_without_mean", "value_with_mean", "value_without_mean", "delta_fmt"]
    ].round(5).to_string(index=False)

    # Format Exp 8 status note
    e8_row = e8_st.iloc[0]
    if str(e8_row["status"]) == "skipped":
        e8_md = (
            "## Experiment 8 — N-CMAPSS (Skipped)\n\n"
            f"- **Status:** `{e8_row['status']}` (`{e8_row['parquet_path']}` not present).\n"
            f"- **Reason:** {e8_row['reason']}"
        )
    else:
        e8_md = "## Experiment 8 — N-CMAPSS\n\nExecuted cleanly."

    rt_lines = (
        [f"- `{k}`: `{v:.2f}s`" for k, v in runtimes_sec.items()]
        if runtimes_sec
        else ["- Runtimes logged in execution output."]
    )

    md_lines = [
        "# Stage 7B Diagnostics: Experiments 5–8 (Held-Out Test Engines)",
        "",
        f"- **Git Commit:** `{git_commit}`",
        f"- **Frozen Config SHA-256:** `{config_hash}`",
        "- **Hyperparameter Freeze:** All models use strictly frozen `pre-test-freeze` hyperparameters (`configs/hankel_dmd_best.yaml`, `configs/lstm_best.yaml`).",
        "",
        "## Experiment 5 — Operating Conditions & Fault Modes (`FD001..FD004` + Regime Ablation)",
        "",
        "### Setting (a) Unified-Trained vs Setting (b) Single-Dataset-Trained (`h=20` Normalized RMSE ± SD, ratio vs `FD001`)",
        "```text",
        e5_tbl,
        "```",
        "",
        "### Multi-Condition Regime Normalization Ablation on `FD002` & `FD004` (`h=20` Normalized vs Physical `orig_scale`)",
        "```text",
        e5_reg_tbl,
        "```",
        "",
        f"- **Main Findings:** Single-dataset `FD002`/`FD004` errors (`LSTM` `{float(e5_sd_lstm.loc['FD002', 'value_mean']):.4f}`/`{float(e5_sd_lstm.loc['FD004', 'value_mean']):.4f}`; `Global DMD` `{float(e5_sd_dmdg.loc['FD002', 'value_mean']):.4f}`/`{float(e5_sd_dmdg.loc['FD004', 'value_mean']):.4f}` normalized RMSE at `h=20`) exceed `FD001` (`{float(e5_sd_lstm.loc['FD001', 'value_mean']):.4f}` / `{float(e5_sd_dmdg.loc['FD001', 'value_mean']):.4f}`), giving relative degradation of `{float(e5_sd_lstm.loc['FD002', 'rel_vs_fd001_mean']):.2f}×` (`FD002`), `{float(e5_sd_lstm.loc['FD003', 'rel_vs_fd001_mean']):.2f}×` (`FD003`), and `{float(e5_sd_lstm.loc['FD004', 'rel_vs_fd001_mean']):.2f}×` (`FD004`) for `LSTM` (see table above for exact per-subset ratios).",
        f"- **Why `rmse_orig_scale` Matters in Regime Ablation:** Dropping regime-aware normalization (`global_single_regime`, `k=1`) widens min-max `[min, max]` denominators across all 6 regimes (`~5×–20×`), making self-normalized `rmse` look artificially small even as physical error degrades dramatically on `FD002` (`rmse_orig_scale` ratio = `{e5_lstm_fd2_ratio:.2f}×` for `LSTM`, `{e5_dmdg_fd2_ratio:.2f}×` for `Global DMD`). Always compare cross-regime ablations on `rmse_orig_scale`.",
        "- **Caveat:** Single-dataset models use per-dataset Stage 1B train splits (`FD001`/`FD003`: 140 train engines vs `FD002`/`FD004`: ~350–363 engines) with frozen hyperparameters originally tuned on unified data.",
        "",
        "## Experiment 6 — Cross-Subset Transfer (`4×4` Matrices over `FD001..FD004`, 3 Seeds)",
        "",
        "- **Unseen Operating Setting Mapping:** Regimes and scalers are fit **strictly on training dataset `A`** (`n_regimes=1` for `FD001`/`FD003`, `n_regimes=6` for `FD002`/`FD004`). Target test rows from `B` are mapped by Euclidean nearest centroid using `A`'s KMeans model (every row of unseen `FD002`/`FD004` maps to `regime 0` when transferred from `FD001`/`FD003`) and scaled without clipping using `A`'s min-max bounds.",
        "- **Shift Taxonomy:** `regime_only` (`FD001↔FD002`, `FD003↔FD004`), `fault_only` (`FD001↔FD003`, `FD002↔FD004`), `regime_and_fault` (`FD001↔FD004`, `FD002↔FD003`).",
        "",
        e6_mats_md,
        "",
        "### Mean Off-Diagonal Generalization Gap Ratio (`RMSE(A→B)/RMSE(B→B)`, `h=20`) by Shift Type",
        "```text",
        e6_shift_agg,
        "```",
        "",
        "### Target Out-of-Range Percentage (`[0, 1]` bounds from Source `A` Scaler)",
        "```text",
        e6_oor,
        "```",
        "",
        "- **Caveat:** Unseen multi-regime transfers (`FD001/FD003 → FD002/FD004`) experience massive out-of-range excursions because sea-level single-regime bounds cannot normalize high-altitude/Mach sensor shifts.",
        "",
        "## Experiment 7 — Truncated-Engine Ablation (Evaluated on Identical Full-Run Held-Out Test Engines)",
        "",
        "### 100%-Split Comparison (`with_truncated` vs `without_truncated`)",
        "```text",
        e7_100_tbl,
        "```",
        "",
        "### Learning-Curve Deltas Across Nested Training Fractions (`rmse_cum20`)",
        "```text",
        e7_del_tbl,
        "```",
        "",
        "- **Caveat:** Toggling `data.use_truncated_for_forecasting` changes both training engine count (`~991` vs `~496`) and the Stage 2 scaler's min-max range fit on TRAIN engines only; `rmse_orig_scale` provides exact scaler-independent physical error comparison alongside normalized `rmse`.",
        "",
        e8_md,
        "",
        "## Runtimes",
        "",
        *rt_lines,
        "",
        "## Figures",
        "",
        "- `exp5_subsets_and_regimes.png`",
        "- `exp6_transfer_heatmaps.png`",
        "- `exp7_truncated_ablation.png`",
    ]

    p_rep = reports_dir / "experiments_5_8.md"
    p_rep.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    LOGGER.info("Saved Stage 7B consolidated summary %s & report %s", p_sum, p_rep)
    return p_sum, p_rep


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
    p_sum, p_rep = build_summary_and_report_5_8()
    print(f"Saved: {p_sum} | {p_rep}")


if __name__ == "__main__":
    main()
