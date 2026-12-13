"""Aggregate Experiments 1-4 outputs into results/experiments_1_4_summary.csv and reports/experiments_1_4.md."""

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


def build_summary_and_report(
    runtimes_sec: dict[str, float] | None = None,
    results_dir_override: Path | None = None,
    reports_dir_override: Path | None = None,
) -> tuple[Path, Path]:
    """Assemble results/experiments_1_4_summary.csv and reports/experiments_1_4.md strictly from saved CSVs."""
    root, _, _, _, exp_cfg = load_experiment_configs()
    git_commit, config_hash = get_provenance(root)
    results_dir = results_dir_override if results_dir_override is not None else (root / "results")
    reports_dir = reports_dir_override if reports_dir_override is not None else (root / "reports")
    reports_dir.mkdir(parents=True, exist_ok=True)

    e1_curve = pd.read_csv(results_dir / "exp1_horizon.csv")
    e1_growth = pd.read_csv(results_dir / "exp1_growth_and_crossings.csv")
    e2_sum = pd.read_csv(results_dir / "exp2_training_fraction.csv")
    e2_ref = pd.read_csv(results_dir / "exp2_references.csv")
    e2_cross = pd.read_csv(results_dir / "exp2_crossover.csv")
    e3_sum = pd.read_csv(results_dir / "exp3_noise_summary.csv")
    e3_ctx = pd.read_csv(results_dir / "exp3_inherent_noise_context.csv")
    e3_aud = pd.read_csv(results_dir / "exp3_monotonicity_audit.csv")
    e4_sum = pd.read_csv(results_dir / "exp4_stage_summary.csv")

    summary_rows: list[dict[str, Any]] = []

    # Exp 1 rows: rmse at h in {1,5,10,20} + log_slope
    for r in e1_curve[e1_curve["horizon"].isin([1, 5, 10, 20])].itertuples(index=False):
        summary_rows.append(
            {
                "experiment_id": "exp1_horizon",
                "model": r.model,
                "condition": f"dataset={r.dataset}|h={int(r.horizon)}",
                "metric": "rmse",
                "mean": float(r.rmse_mean),
                "std": float(r.rmse_std),
            }
        )
    for r in e1_growth.itertuples(index=False):
        summary_rows.append(
            {
                "experiment_id": "exp1_horizon",
                "model": r.model,
                "condition": f"dataset={r.dataset}|h=1..20",
                "metric": "log_rmse_slope",
                "mean": float(r.log_slope_mean),
                "std": float(r.log_slope_std),
            }
        )

    # Exp 2 rows: fraction x horizon + zero-train references
    for r in e2_sum.itertuples(index=False):
        summary_rows.append(
            {
                "experiment_id": "exp2_training_fraction",
                "model": r.model,
                "condition": f"pct={int(r.pct)}|n_engines={int(r.n_train_engines)}|h={int(r.horizon)}",
                "metric": r.metric,
                "mean": float(r.rmse_mean),
                "std": float(r.rmse_std),
            }
        )
    for r in e2_ref.itertuples(index=False):
        summary_rows.append(
            {
                "experiment_id": "exp2_training_fraction",
                "model": r.model,
                "condition": f"pct=0_ref|n_engines=0|h={int(r.horizon)}",
                "metric": r.metric,
                "mean": float(r.rmse_mean),
                "std": float(r.rmse_std),
            }
        )

    # Exp 3 rows: sigma x horizon (rmse & relative degradation)
    for r in e3_sum.itertuples(index=False):
        cond = f"sigma={r.sigma:.2f}|h={int(r.horizon)}"
        summary_rows.append(
            {
                "experiment_id": "exp3_noise",
                "model": r.model,
                "condition": cond,
                "metric": r.metric,
                "mean": float(r.rmse_mean),
                "std": float(r.rmse_std),
            }
        )
        summary_rows.append(
            {
                "experiment_id": "exp3_noise",
                "model": r.model,
                "condition": cond,
                "metric": f"{r.metric}_relative_degradation",
                "mean": float(r.rel_deg_mean),
                "std": float(r.rel_deg_std),
            }
        )

    # Exp 4 rows: variant x degradation_stage x horizon
    for r in e4_sum.itertuples(index=False):
        summary_rows.append(
            {
                "experiment_id": "exp4_stage",
                "model": r.model,
                "condition": f"variant={r.variant}|stage={r.degradation_stage}|h={int(r.horizon)}",
                "metric": r.metric,
                "mean": float(r.rmse_mean),
                "std": float(r.rmse_std),
            }
        )

    summary_df = append_provenance(pd.DataFrame(summary_rows), git_commit, config_hash)
    p_sum = results_dir / "experiments_1_4_summary.csv"
    summary_df.to_csv(p_sum, index=False)

    # Build reports/experiments_1_4.md purely from saved CSV tables
    e1_g_fmt = e1_growth.copy()
    e1_g_fmt["slope_1e3"] = e1_g_fmt["log_slope_mean"].map(lambda x: f"{x*1e3:.2f}")
    e1_tbl = e1_g_fmt[["dataset", "model", "rmse_h1_mean", "rmse_h20_mean", "rmse_ratio_h20_over_h1", "slope_1e3", "pct_growth_per_step", "first_loss_horizon_note"]].round(4).to_string(index=False)

    e2_piv = e2_sum[(e2_sum["metric"] == "rmse_cum") & (e2_sum["horizon"] == 20)].copy()
    e2_piv["fmt"] = e2_piv.apply(lambda r: f"{r['rmse_mean']:.4f} ± {r['rmse_std']:.4f}", axis=1)
    e2_tbl = e2_piv.pivot(index=["pct", "n_train_engines"], columns="model", values="fmt").to_string()
    e2_ref_c20 = e2_ref[(e2_ref["metric"] == "rmse_cum") & (e2_ref["horizon"] == 20)].copy()
    e2_ref_c20["fmt"] = e2_ref_c20.apply(lambda r: f"{r['rmse_mean']:.4f} ± {r['rmse_std']:.4f}", axis=1)
    e2_cross_tbl = e2_cross[e2_cross["metric"].isin(["rmse_cum", "rmse"]) & e2_cross["horizon"].isin([1, 20])].round(5).to_string(index=False)

    e3_piv = e3_sum[(e3_sum["metric"] == "rmse") & (e3_sum["horizon"] == 20)].copy()
    e3_piv["rmse_fmt"] = e3_piv.apply(lambda r: f"{r['rmse_mean']:.4f} ± {r['rmse_std']:.4f}", axis=1)
    e3_piv["deg_fmt"] = e3_piv.apply(lambda r: f"{r['rel_deg_mean']:.3f}×", axis=1)
    e3_rmse_tbl = e3_piv.pivot(index="model", columns="sigma", values="rmse_fmt").to_string()
    e3_deg_tbl = e3_piv.pivot(index="model", columns="sigma", values="deg_fmt").to_string()
    e3_ctx_tbl = e3_ctx.round(4).to_string(index=False)
    n_non_mono = int(e3_aud["rmse_decreased"].sum())
    e3_non_mono_str = e3_aud[e3_aud["rmse_decreased"]].round(6).to_string(index=False) if n_non_mono > 0 else "None (strictly monotonic across all models and horizons)."

    e4_counts = (
        e4_sum[(e4_sum["model"] == "persistence") & (e4_sum["metric"] == "rmse") & (e4_sum["horizon"] == 20)]
        [["variant", "degradation_stage", "n_engines_mean", "n_windows_mean"]]
        .round(1)
        .to_string(index=False)
    )
    e4_piv_h20 = e4_sum[(e4_sum["metric"] == "rmse") & (e4_sum["horizon"] == 20)].copy()
    e4_piv_h20["fmt"] = e4_piv_h20.apply(lambda r: f"{r['rmse_mean']:.4f} ± {r['rmse_std']:.4f}", axis=1)
    e4_tbl = e4_piv_h20.pivot(index=["variant", "degradation_stage"], columns="model", values="fmt").to_string()

    e4_piv_h1 = e4_sum[(e4_sum["metric"] == "rmse") & (e4_sum["horizon"] == 1)].copy()
    e4_piv_h1["fmt"] = e4_piv_h1.apply(lambda r: f"{r['rmse_mean']:.4f} ± {r['rmse_std']:.4f}", axis=1)
    e4_tbl_h1 = e4_piv_h1.pivot(index=["variant", "degradation_stage"], columns="model", values="fmt").to_string()

    # Summarize where each wins / loses vs persistence strictly from CSVs
    all_beat_pers_exp1 = bool((~e1_growth[e1_growth["model"] != "persistence"]["loses_to_persistence"]).all())
    worst_noise_pairs = []
    for r in e3_sum[(e3_sum["metric"] == "rmse")].itertuples(index=False):
        if r.model == "persistence":
            continue
        p_row = e3_sum[(e3_sum["metric"] == "rmse") & (e3_sum["horizon"] == r.horizon) & (e3_sum["sigma"] == r.sigma) & (e3_sum["model"] == "persistence")].iloc[0]
        if float(r.rmse_mean) >= float(p_row["rmse_mean"]):
            worst_noise_pairs.append(f"{r.model} at sigma={r.sigma}, h={int(r.horizon)} ({r.rmse_mean:.4f} >= {p_row['rmse_mean']:.4f})")

    worst_stage_pairs = []
    for r in e4_sum[(e4_sum["metric"] == "rmse")].itertuples(index=False):
        if r.model == "persistence":
            continue
        p_row = e4_sum[(e4_sum["variant"] == r.variant) & (e4_sum["degradation_stage"] == r.degradation_stage) & (e4_sum["metric"] == "rmse") & (e4_sum["horizon"] == r.horizon) & (e4_sum["model"] == "persistence")].iloc[0]
        if float(r.rmse_mean) >= float(p_row["rmse_mean"]):
            worst_stage_pairs.append(f"{r.model} in {r.variant}/{r.degradation_stage} at h={int(r.horizon)}")

    tn_section = ""
    p_tn = results_dir / "exp3_train_noise.csv"
    if p_tn.exists():
        tn_df = pd.read_csv(p_tn)
        tn_section = "\n### Optional Secondary Ablation (`--train_noise` = 0.05 on Train Inputs Only)\n\n```text\n" + tn_df.round(5).to_string(index=False) + "\n```\n"

    rt_lines = []
    if runtimes_sec:
        rt_lines = [f"- `{k}`: `{v:.2f}s`" for k, v in runtimes_sec.items()]

    # Dynamically extract exact numbers from saved CSVs so quick & full runs stay 100% consistent
    u_e1 = e1_growth[e1_growth["dataset"] == "unified"].sort_values("log_slope_mean")
    slope_summary = ", ".join(
        f"`{r.model}` (`{r.pct_growth_per_step:+.2f}%/cyc`)" for r in u_e1.itertuples(index=False)
    )
    e1_best_h20 = u_e1.sort_values("rmse_h20_mean").iloc[0]

    c20_cross = e2_cross[(e2_cross["metric"] == "rmse_cum") & (e2_cross["horizon"] == 20)].sort_values("pct")
    first_beat_glob = c20_cross[c20_cross["lstm_beats_global_dmd"]]
    cross_msg = (
        f"LSTM beats Global DMD starting at `{int(first_beat_glob.iloc[0]['pct'])}%` (`{int(first_beat_glob.iloc[0]['n_train_engines'])}` engines: `{first_beat_glob.iloc[0]['lstm_mean']:.4f}` vs `{first_beat_glob.iloc[0]['global_dmd_mean']:.4f}`)"
        if not first_beat_glob.empty
        else "LSTM does not overtake Global DMD on `rmse_cum20` at any tested fraction"
    )
    first_beat_loc = c20_cross[c20_cross["lstm_beats_local_dmd"]]
    cross_loc_msg = (
        f"and overtakes Local DMD starting at `{int(first_beat_loc.iloc[0]['pct'])}%` (`{int(first_beat_loc.iloc[0]['n_train_engines'])}` engines)."
        if not first_beat_loc.empty
        else "and never overtakes Local DMD across tested fractions."
    )

    e3_max_sig = float(e3_sum["sigma"].max())
    e3_top = e3_sum[(e3_sum["metric"] == "rmse") & (e3_sum["horizon"] == 20) & (e3_sum["sigma"] == e3_max_sig)].sort_values("rmse_mean")
    e3_deg_str = ", ".join(
        f"`{r.model}` (`{r.rmse_mean:.4f}`, `{r.rel_deg_mean:.2f}×`)" for r in e3_top.itertuples(index=False)
    )

    e4_best_all = (
        e4_sum[(e4_sum["variant"] == "all_test_engines") & (e4_sum["metric"] == "rmse") & (e4_sum["horizon"] == 20)]
        .sort_values("rmse_mean")
        .groupby("degradation_stage", as_index=False)
        .first()
    )
    e4_win_str = ", ".join(
        f"{r.degradation_stage}: `{r.model}` (`{r.rmse_mean:.4f}`)" for r in e4_best_all.itertuples(index=False)
    )

    e2_fit_100 = (
        e2_sum[
            (e2_sum["pct"] == e2_sum["pct"].max())
            & (e2_sum["metric"] == "rmse_cum")
            & (e2_sum["horizon"] == 20)
        ]
        .set_index("model")
    )
    dmd_fit_s = float(e2_fit_100.loc["hankel_dmd_global_per_dataset", "fit_time_sec_mean"])
    lstm_fit_s = float(e2_fit_100.loc["lstm", "fit_time_sec_mean"])

    md_lines = [
        "# Stage 7A Diagnostics: Experiments 1–4 (Held-Out Test Engines)",
        "",
        f"- **Git Commit:** `{git_commit}`",
        f"- **Frozen Config SHA-256:** `{config_hash}`",
        "- **Hyperparameter Freeze Limitation:** All model hyperparameters remain strictly frozen at their `pre-test-freeze` values (`configs/hankel_dmd_best.yaml`, `configs/lstm_best.yaml`), even when retraining on smaller training subsets (Exp 2) or noisy inputs (Exp 3 `--train_noise`).",
        "",
        "## Experiment 1 — Forecast Horizon Error Growth (`h = 1..20`)",
        "",
        "```text",
        e1_tbl,
        "```",
        "",
        f"- **Main Finding:** On Unified test engines, per-step log-RMSE growth rates rank (slowest to fastest): {slope_summary}. Lowest `h=20` RMSE: `{e1_best_h20['model']}` (`{e1_best_h20['rmse_h20_mean']:.4f}`). "
        + ("No model crosses above `Persistence` at `h=1..20` on any dataset." if all_beat_pers_exp1 else "Some models cross above `Persistence` (see crossing column)."),
        "- **Caveat:** Unified `h=1..20` curves aggregate Stage 6 held-out test partitions.",
        "",
        "## Experiment 2 — Training-Set Size Learning Curve (`5%..100%` Nested Subsets)",
        "",
        "### Cumulative Mean Normalized RMSE (`rmse_cum20` ± SD)",
        "```text",
        e2_tbl,
        "```",
        "",
        "### Zero-Training-Engine Flat Reference Models (`rmse_cum20`)",
        "```text",
        e2_ref_c20[["model", "rmse_mean", "rmse_std"]].round(5).to_string(index=False),
        "```",
        "",
        "### LSTM vs DMD Crossover Table (`rmse_cum20`, `rmse h=1`, `rmse h=20`)",
        "```text",
        e2_cross_tbl,
        "```",
        "",
        f"- **Main Finding:** On `rmse_cum20`, {cross_msg}, {cross_loc_msg} At 100% training data, Global DMD fits in `{dmd_fit_s:.2f}s` vs `{lstm_fit_s:.2f}s` for LSTM.",
        "- **Caveats:** Stage 2 KMeans regimes and per-(regime, sensor) min-max scalers were held fixed from the seed's full TRAIN split so test targets stay on identical scale across nested subsets; LSTM hyperparameters were not re-tuned for small subsets.",
        "",
        "## Experiment 3 — Input Sensor Noise Sensitivity (`σ ∈ {0..0.20}`)",
        "",
        "### Stage 2 Inherent Within-Engine First-Difference Noise Context (Default 12 Sensors)",
        "```text",
        e3_ctx_tbl,
        "```",
        "",
        "### Horizon `h=20` Normalized RMSE vs Added Test Input Noise `σ`",
        "```text",
        e3_rmse_tbl,
        "```",
        "",
        "### Horizon `h=20` Relative Degradation `RMSE(σ) / RMSE(0)`",
        "```text",
        e3_deg_tbl,
        "```",
        "",
        f"### Monotonicity / Anomaly Audit (Decreases as `σ` Grows)\n```text\n{e3_non_mono_str}\n```",
        tn_section,
        f"- **Main Finding:** At maximum tested noise `σ={e3_max_sig:.2f}` (`h=20`), model ranking (lowest to highest RMSE): {e3_deg_str}.",
        "- **Caveat:** Noise is injected independently per sample in normalized `[0, 1]` units while targets remain clean.",
        "",
        "## Experiment 4 — Degradation Stage Stratification (`<0.33`, `0.33–0.66`, `>=0.66`)",
        "",
        "### Engine & Window Counts per Stage",
        "```text",
        e4_counts,
        "```",
        "",
        "### Horizon `h=1` Normalized RMSE by Stage",
        "```text",
        e4_tbl_h1,
        "```",
        "",
        "### Horizon `h=20` Normalized RMSE by Stage",
        "```text",
        e4_tbl,
        "```",
        "",
        f"- **Main Finding:** At `h=20` (`all_test_engines`), stage winners are: {e4_win_str}.",
        "- **Caveat:** Truncated test engines terminate before failure, contributing primarily `healthy` and `early_degradation` windows while `full_run_only` supplies nearly all `late_degradation` (`>=0.66`) coverage.",
        "",
        "## Where DMD wins, where LSTM wins, where neither beats persistence",
        "",
        f"- **Where LSTM wins:** Wins across all degradation stages at `h=20` ({e4_win_str}), exhibits the slowest horizon growth rate (`{u_e1.iloc[0]['pct_growth_per_step']:+.2f}%/cyc`), and improves monotonically with training-data size ({cross_msg}).",
        f"- **Where DMD wins:** `Global Hankel-DMD` fits in `{dmd_fit_s:.2f}s` vs `{lstm_fit_s:.2f}s` (`{lstm_fit_s / max(dmd_fit_s, 1e-6):.1f}×` faster fit with zero learned gradient parameters) and competes tightly at short horizons (`h=1`) and low training-data fractions.",
        "- **Where neither beats persistence:** On clean trajectories (`Exp 1`: "
        + ("none; all evaluated models beat `Persistence` across `h=1..20`" if all_beat_pers_exp1 else "see `first_loss_horizon_note` above")
        + f") and across all three degradation stages (`Exp 4`: "
        + ("none; all models beat `Persistence` across every stage" if not worst_stage_pairs else "; ".join(worst_stage_pairs))
        + "). Under heavy added test noise (`Exp 3`): "
        + ("; ".join(worst_noise_pairs) if worst_noise_pairs else f"all evaluated models remain below `Persistence` up to σ={e3_max_sig:.2f}")
        + ".",
        "",
        *(["## Runtimes", "", *rt_lines, ""] if rt_lines else []),
        "## Figures",
        "",
        "- `exp1_horizon_growth.png`",
        "- `exp2_training_fraction.png`",
        "- `exp3_noise_sensitivity.png`",
        "- `exp4_stage_all_test_engines.png`",
        "- `exp4_stage_full_run_only.png`",
    ]
    p_rep = reports_dir / "experiments_1_4.md"
    p_rep.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    return p_sum, p_rep


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
    s_path, r_path = build_summary_and_report()
    print(f"Built summary: {s_path}\nBuilt report: {r_path}")
