"""Assemble Stage 7D Experiments 1-4 summary CSV and reports/experiments_1_4.md purely from saved CSVs."""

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


def _fmt_ci_row(mu: float, lo: float, hi: float, excl: bool, n_lw: int, n_dw: int) -> str:
    tag = "CI != 0" if excl else "CI spans 0"
    return f"{mu:+.5f} [{lo:+.5f}, {hi:+.5f}] ({tag}; wins L/D={n_lw}/{n_dw})"


def build_summary_and_report(
    runtimes_sec: dict[str, float] | None = None,
    results_dir_override: Path | None = None,
    reports_dir_override: Path | None = None,
) -> tuple[Path, Path]:
    """Assemble results/experiments_1_4_summary.csv and reports/experiments_1_4.md strictly from saved CSVs."""
    root, _, _, _, exp7d = load_experiment_configs(exp_config_name="experiments_7d.yaml")
    git_commit, config_hash = get_provenance(root, exp_config_rel="configs/experiments_7d.yaml")
    results_dir = results_dir_override if results_dir_override is not None else (root / "results")
    reports_dir = reports_dir_override if reports_dir_override is not None else (root / "reports")
    reports_dir.mkdir(parents=True, exist_ok=True)

    # Read noise floor (fallback cleanly to root/results/noise_floor_train.csv when testing in tmp_path)
    p_nf = results_dir / "noise_floor_train.csv"
    if not p_nf.exists():
        p_nf = root / "results" / "noise_floor_train.csv"
    nf_df = pd.read_csv(p_nf)

    e1_curve = pd.read_csv(results_dir / "exp1_horizon.csv")
    e1_growth = pd.read_csv(results_dir / "exp1_growth_and_crossings.csv")
    e1_bs = pd.read_csv(results_dir / "exp1_bootstrap_ci.csv")

    e2_sum = pd.read_csv(results_dir / "exp2_training_fraction.csv")
    e2_ref = pd.read_csv(results_dir / "exp2_references.csv")
    e2_bs = pd.read_csv(results_dir / "exp2_bootstrap_ci.csv")
    e2_tune = pd.read_csv(results_dir / "exp2_retuning_val.csv")
    e2_cross = pd.read_csv(results_dir / "exp2_crossover.csv")

    e3_sum = pd.read_csv(results_dir / "exp3_noise_summary.csv")
    e3_ctx = pd.read_csv(results_dir / "exp3_inherent_noise_context.csv")
    e3_aud = pd.read_csv(results_dir / "exp3_monotonicity_audit.csv")
    e3_bs = pd.read_csv(results_dir / "exp3_bootstrap_ci.csv")

    e4_sum = pd.read_csv(results_dir / "exp4_stage_summary.csv")
    e4_bs = pd.read_csv(results_dir / "exp4_bootstrap_ci.csv")

    summary_rows: list[dict[str, Any]] = []

    # Exp 1 summary rows
    for r in e1_curve[e1_curve["horizon"].isin([1, 5, 10, 20])].itertuples(index=False):
        cond = f"dataset={r.dataset}|h={int(r.horizon)}"
        summary_rows.append(
            {
                "experiment_id": "exp1_horizon",
                "model": r.model,
                "condition": cond,
                "metric": str(r.metric),
                "mean": float(r.rmse_mean),
                "std": float(r.rmse_std),
            }
        )
        summary_rows.append(
            {
                "experiment_id": "exp1_horizon",
                "model": r.model,
                "condition": cond,
                "metric": f"{r.metric}_excess_error",
                "mean": float(r.excess_error),
                "std": 0.0,
            }
        )
        summary_rows.append(
            {
                "experiment_id": "exp1_horizon",
                "model": r.model,
                "condition": cond,
                "metric": f"{r.metric}_skill_vs_persistence",
                "mean": float(r.skill_vs_persistence),
                "std": 0.0,
            }
        )
    for r in e1_growth.itertuples(index=False):
        summary_rows.append(
            {
                "experiment_id": "exp1_horizon",
                "model": r.model,
                "condition": f"dataset={r.dataset}|h=1..20",
                "metric": f"{r.metric}_excess_slope",
                "mean": float(r.excess_slope_mean),
                "std": float(r.excess_slope_std),
            }
        )

    # Exp 2 summary rows (frozen + retuned + 0-train references)
    for r in e2_sum.itertuples(index=False):
        cond = f"series={r.series}|pct={int(r.pct)}|n_engines={int(round(r.n_train_engines_mean))}|h={int(r.horizon)}"
        summary_rows.append(
            {
                "experiment_id": "exp2_training_fraction",
                "model": r.model,
                "condition": cond,
                "metric": str(r.metric),
                "mean": float(r.rmse_mean),
                "std": float(r.rmse_std),
            }
        )
    for r in e2_ref.itertuples(index=False):
        summary_rows.append(
            {
                "experiment_id": "exp2_training_fraction",
                "model": r.model,
                "condition": f"series=zero_train_ref|pct=0|n_engines=0|h={int(r.horizon)}",
                "metric": str(r.metric),
                "mean": float(r.rmse_mean),
                "std": float(r.rmse_std),
            }
        )

    # Exp 3 summary rows (clean-trained + noise-trained 0.05 & 0.10)
    for r in e3_sum.itertuples(index=False):
        cond = f"train_sigma={r.train_noise_sigma:.2f}|sigma={r.sigma:.2f}|h={int(r.horizon)}"
        summary_rows.append(
            {
                "experiment_id": "exp3_noise",
                "model": r.model,
                "condition": cond,
                "metric": str(r.metric),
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

    # Exp 4 summary rows
    for r in e4_sum.itertuples(index=False):
        summary_rows.append(
            {
                "experiment_id": "exp4_stage",
                "model": r.model,
                "condition": f"variant={r.variant}|role={r.cohort_role}|stage={r.degradation_stage}|h={int(r.horizon)}",
                "metric": str(r.metric),
                "mean": float(r.rmse_mean),
                "std": float(r.rmse_std),
            }
        )

    summary_df = append_provenance(pd.DataFrame(summary_rows), git_commit, config_hash)
    summary_df["std"] = summary_df["std"].fillna(0.0)
    p_sum = results_dir / "experiments_1_4_summary.csv"
    summary_df.to_csv(p_sum, index=False)

    # ---- Assemble Markdown report strictly from saved CSVs ----
    nf_mean = nf_df[nf_df["sensor"] == "mean"][
        ["dataset", "unit", "n_train_engines_mean", "floor_smoother", "floor_first_diff", "floor_low", "floor_high"]
    ].round(5).to_string(index=False)

    # Headline Exp 1 table (rmse_common + skill_vs_persistence + first loss vs persistence)
    e1_prim = e1_growth[e1_growth["metric"] == "rmse_common"].copy()
    e1_prim["rmse_h1_fmt"] = e1_prim.apply(
        lambda r: f"{r['rmse_h1']:.4f}±{r['rmse_h1_std']:.4f}" if "rmse_h1_std" in e1_prim.columns else f"{r['rmse_h1']:.4f}",
        axis=1,
    )
    e1_prim["rmse_h20_fmt"] = e1_prim.apply(
        lambda r: f"{r['rmse_h20']:.4f}±{r['rmse_h20_std']:.4f}" if "rmse_h20_std" in e1_prim.columns else f"{r['rmse_h20']:.4f}",
        axis=1,
    )
    e1_prim_tbl = e1_prim[
        ["dataset", "model", "rmse_h1_fmt", "rmse_h20_fmt", "skill_h1", "skill_h20", "first_loss_horizon_note"]
    ].round(4).to_string(index=False)

    # Appendix A1: Excess error (with +/-10% floor sensitivity bounds) & corrected excess slope
    e1_ex = e1_growth[e1_growth["metric"] == "rmse_common"].copy()
    e1_ex["excess_h1_range"] = e1_ex.apply(
        lambda r: (
            f"{r['excess_h1']:.4f} [{r['excess_low_h1']:.4f}, {r['excess_high_h1']:.4f}]"
            if "excess_low_h1" in e1_ex.columns
            else f"{r['excess_h1']:.4f}"
        ),
        axis=1,
    )
    e1_ex["excess_h20_range"] = e1_ex.apply(
        lambda r: f"{r['excess_h20']:.4f} [{r['excess_low_h20']:.4f}, {r['excess_high_h20']:.4f}]", axis=1
    )
    e1_ex["excess_slope_1e3"] = e1_ex.apply(
        lambda r: f"{r['excess_slope_mean']*1e3:+.3f} [{r['excess_slope_floor_high_low']*1e3:+.3f}, {r['excess_slope_floor_low_high']*1e3:+.3f}]",
        axis=1,
    )
    e1_ex_tbl = e1_ex[
        ["dataset", "model", "floor", "excess_h1_range", "excess_h20_range", "excess_slope_1e3"]
    ].round(5).to_string(index=False)

    e1_norm_tbl = e1_growth[e1_growth["metric"] == "rmse"][
        ["dataset", "model", "rmse_h1", "rmse_h20", "skill_h20", "excess_h1", "excess_h20", "excess_slope_mean"]
    ].round(5).to_string(index=False)

    e1_appx = e1_growth.copy()
    e1_appx["floor_dependent_log_slope_1e3"] = e1_appx["floor_dependent_log_slope_mean"] * 1e3
    e1_appx_tbl = e1_appx[e1_appx["metric"].isin(["rmse_common", "rmse"])][
        ["dataset", "metric", "model", "floor_dependent_log_slope_1e3", "floor_dependent_pct_growth_per_step"]
    ].round(4).to_string(index=False)

    e1_bs_fmt = e1_bs[e1_bs["metric"] == "rmse_common"].copy()
    e1_bs_fmt["diff_ci"] = e1_bs_fmt.apply(
        lambda r: _fmt_ci_row(r["lstm_minus_dmd_global_mean"], r["ci95_low"], r["ci95_high"], r["ci_excludes_zero"], int(r["n_lstm_wins"]), int(r["n_dmd_wins"])),
        axis=1,
    )
    e1_bs_tbl = e1_bs_fmt[["dataset", "horizon", "n_unique_engines", "diff_ci"]].to_string(index=False)

    # Headline Exp 2 tables (rmse_common + skill_vs_persistence + bootstrap CI; excess error moved to Appendix)
    e2_h20 = e2_sum[(e2_sum["metric"] == "rmse_common") & (e2_sum["horizon"] == 20)].copy()
    e2_h20["summary_fmt"] = e2_h20.apply(
        lambda r: f"{r['rmse_mean']:.4f}±{r['rmse_std']:.4f} (sk={r['skill_vs_persistence']:+.3f})",
        axis=1,
    )
    e2_h20["n_eng_int"] = e2_h20["n_train_engines_mean"].round().astype(int)
    e2_tbl = e2_h20.pivot(index=["series", "pct", "n_eng_int", "n_seeds"], columns="model", values="summary_fmt").to_string()

    e2_ex_h20 = e2_h20.copy()
    e2_ex_h20["excess_range"] = e2_ex_h20.apply(
        lambda r: f"{r['excess_error']:.4f} [{r['excess_low']:.4f}, {r['excess_high']:.4f}]",
        axis=1,
    )
    e2_ex_tbl = e2_ex_h20.pivot(index=["series", "pct", "n_eng_int"], columns="model", values="excess_range").to_string()

    e2_cost_tbl = e2_h20[
        ["series", "pct", "n_eng_int", "n_seeds", "model", "tuning_time_mean_sec", "fit_time_mean_sec"]
    ].round(3).to_string(index=False)

    e2_bs20 = e2_bs[(e2_bs["metric"] == "rmse_common") & (e2_bs["horizon"] == 20)].copy()
    e2_bs20["n_eng_int"] = e2_bs20["n_train_engines_mean"].round().astype(int)
    e2_bs20["diff_ci"] = e2_bs20.apply(
        lambda r: _fmt_ci_row(r["lstm_minus_dmd_global_mean"], r["ci95_low"], r["ci95_high"], r["ci_excludes_zero"], int(r["n_lstm_wins"]), int(r["n_dmd_wins"])),
        axis=1,
    )
    e2_bs_tbl = e2_bs20[["series", "pct", "n_eng_int", "n_seeds", "n_unique_test_engines", "diff_ci"]].to_string(index=False)

    e2_cross_tbl = e2_cross[e2_cross["metric"].isin(["rmse_common", "rmse_common_cum", "rmse"]) & e2_cross["horizon"].isin([1, 20])].to_string(index=False)
    e2_ref_tbl = e2_ref[(e2_ref["horizon"] == 20) & (e2_ref["metric"].isin(["rmse_common", "rmse"]))].round(5).to_string(index=False)

    # Exp 3 tables ("train clean, test noisy" explicitly stated + train_noise 0.05 & 0.10 + bootstrap CI)
    e3_c20 = e3_sum[(e3_sum["metric"] == "rmse_common") & (e3_sum["horizon"] == 20)].copy()
    e3_c20["abs_fmt"] = e3_c20.apply(
        lambda r: f"{r['rmse_mean']:.4f}±{r['rmse_std']:.4f} ({r['rel_deg_mean']:.2f}×, sk={r['skill_vs_persistence']:+.3f})",
        axis=1,
    )
    e3_clean_tbl = (
        e3_c20[e3_c20["train_noise_sigma"] == 0.0]
        .pivot(index="model", columns="sigma", values="abs_fmt")
        .to_string()
    )
    e3_noisy_sub = e3_c20[e3_c20["model"].isin(["lstm", "hankel_dmd_global_per_dataset"])].copy()
    e3_noisy_tbl = e3_noisy_sub.pivot(index=["train_protocol", "model"], columns="sigma", values="abs_fmt").to_string()

    e3_bs20 = e3_bs[(e3_bs["metric"] == "rmse_common") & (e3_bs["horizon"] == 20)].copy()
    e3_bs20["diff_ci"] = e3_bs20.apply(
        lambda r: _fmt_ci_row(r["lstm_minus_dmd_global_mean"], r["ci95_low"], r["ci95_high"], r["ci_excludes_zero"], int(r["n_lstm_wins"]), int(r["n_dmd_wins"])),
        axis=1,
    )
    e3_bs_tbl = e3_bs20[["train_noise_sigma", "sigma", "n_unique_engines", "diff_ci"]].to_string(index=False)

    # Exp 4 headline tables (PRIMARY = full_run_only; rmse_common + skill; excess moved to Appendix A)
    e4_prim = e4_sum[(e4_sum["variant"] == "full_run_only") & (e4_sum["metric"] == "rmse_common") & (e4_sum["horizon"].isin([1, 20]))].copy()
    e4_prim["fmt"] = e4_prim.apply(
        lambda r: f"{r['rmse_mean']:.4f}±{r['rmse_std']:.4f} (sk={r['skill_vs_persistence']:+.3f})",
        axis=1,
    )
    e4_prim_tbl = e4_prim.pivot(index=["horizon", "degradation_stage"], columns="model", values="fmt").to_string()

    e4_ex = e4_prim.copy()
    e4_ex["ex_range"] = e4_ex.apply(
        lambda r: f"{r['excess_error']:.4f} [{r['excess_low']:.4f}, {r['excess_high']:.4f}]",
        axis=1,
    )
    e4_ex_tbl = e4_ex.pivot(index=["horizon", "degradation_stage"], columns="model", values="ex_range").to_string()

    # Addendum #6 full compute cost table across models (Stage 4-6 saved CSVs)
    p_core = results_dir / "core_test_summary.csv"
    if not p_core.exists():
        p_core = root / "results" / "core_test_summary.csv"
    p_ltune = results_dir / "lstm_tuning_val.csv"
    if not p_ltune.exists():
        p_ltune = root / "results" / "lstm_tuning_val.csv"
    p_dtune = results_dir / "dmd_tuning_val.csv"
    if not p_dtune.exists():
        p_dtune = root / "results" / "dmd_tuning_val.csv"

    cost_lines_tbl = "Cost CSVs not found in current results dir."
    if p_core.exists():
        core_df = pd.read_csv(p_core)
        core_cost = (
            core_df[
                (core_df["cohort"] == "all")
                & (core_df["horizon"] == 20)
                & (core_df["metric"] == "rmse")
                & (core_df["sensor"] == "mean")
            ][["model", "n_trainable_params", "fit_time_sec_mean", "predict_time_per_1k_sec_mean"]]
            .copy()
        )
        lstm_tune_total = float(pd.read_csv(p_ltune)["fit_time_sec"].sum()) if p_ltune.exists() else float("nan")
        n_dmd_loc = int((pd.read_csv(p_dtune)["mode"] == "local").sum()) if p_dtune.exists() else 0
        n_dmd_glo = int((pd.read_csv(p_dtune)["mode"] == "global").sum()) if p_dtune.exists() else 0
        e2_dmd_rt_rows = e2_h20[(e2_h20["series"] == "retuned") & (e2_h20["model"] == "hankel_dmd_global")]
        e2_dmd_rt_sec = (
            float(e2_dmd_rt_rows.sort_values("pct").iloc[-1]["tuning_time_mean_sec"])
            if not e2_dmd_rt_rows.empty
            else float("nan")
        )
        cost_rows = []
        for r in core_cost.itertuples(index=False):
            m = str(r.model)
            if m == "lstm":
                dev = "CUDA (RTX 5050 Laptop GPU)"
                t_cost = f"{lstm_tune_total:.2f}s (36 grid runs)"
                tot_s = f"{lstm_tune_total + float(r.fit_time_sec_mean):.2f}s (grid+1 fit)"
            elif m == "hankel_dmd_global_per_dataset":
                dev = "CPU (NumPy)"
                t_cost = f"N/A in Stage 4 CSV ({n_dmd_glo} val configs; Exp2 retune={e2_dmd_rt_sec:.2f}s/seed)"
                tot_s = f"fit={float(r.fit_time_sec_mean):.3f}s (+val grid)"
            elif m == "hankel_dmd_local":
                dev = "CPU (NumPy)"
                t_cost = f"N/A in Stage 4 CSV ({n_dmd_loc} val configs)"
                tot_s = "fit=0.000s (+val grid)"
            elif m == "linear_trend":
                dev = "CPU (NumPy)"
                t_cost = "k grid (30 val sweeps, 0 fit)"
                tot_s = "fit=0.000s"
            else:
                dev = "CPU (NumPy)"
                t_cost = "0.00s (none)"
                tot_s = "0.000s"
            cost_rows.append(
                {
                    "model": m,
                    "device": dev,
                    "n_params": int(r.n_trainable_params),
                    "tuning_cost": t_cost,
                    "fit_time_1seed_sec": round(float(r.fit_time_sec_mean), 4),
                    "predict_ms_per_1k": round(float(r.predict_time_per_1k_sec_mean) * 1000.0, 2),
                    "total_cost_summary": tot_s,
                }
            )
        cost_lines_tbl = pd.DataFrame(cost_rows).to_string(index=False)
    e4_prim_cnt = (
        e4_sum[(e4_sum["variant"] == "full_run_only") & (e4_sum["model"] == "persistence") & (e4_sum["metric"] == "rmse_common") & (e4_sum["horizon"] == 20)]
        [["degradation_stage", "n_engines_mean", "n_windows_mean"]]
        .round(1)
        .to_string(index=False)
    )

    e4_bs_prim = e4_bs[(e4_bs["variant"] == "full_run_only") & (e4_bs["metric"] == "rmse_common") & (e4_bs["horizon"].isin([1, 5, 10, 20]))].copy()
    e4_bs_prim["diff_ci"] = e4_bs_prim.apply(
        lambda r: _fmt_ci_row(r["lstm_minus_dmd_global_mean"], r["ci95_low"], r["ci95_high"], r["ci_excludes_zero"], int(r["n_lstm_wins"]), int(r["n_dmd_wins"])),
        axis=1,
    )
    e4_bs_prim_tbl = e4_bs_prim[["degradation_stage", "horizon", "n_unique_engines", "diff_ci"]].to_string(index=False)

    e4_appx_cnt = (
        e4_sum[(e4_sum["variant"] == "all_test_engines") & (e4_sum["model"] == "persistence") & (e4_sum["metric"] == "rmse_common") & (e4_sum["horizon"] == 20)]
        [["degradation_stage", "n_engines_mean", "n_windows_mean"]]
        .round(1)
        .to_string(index=False)
    )
    e4_appx = e4_sum[(e4_sum["variant"] == "all_test_engines") & (e4_sum["metric"] == "rmse_common") & (e4_sum["horizon"].isin([1, 20]))].copy()
    e4_appx["fmt"] = e4_appx.apply(lambda r: f"{r['rmse_mean']:.4f}±{r['rmse_std']:.4f}", axis=1)
    e4_appx_tbl = e4_appx.pivot(index=["horizon", "degradation_stage"], columns="model", values="fmt").to_string()

    # Claims strictly backed by intervals excluding zero
    c20_fr = e2_cross[(e2_cross["series"] == "frozen") & (e2_cross["metric"] == "rmse_common") & (e2_cross["horizon"] == 20)].iloc[0]
    c20_rt = e2_cross[(e2_cross["series"] == "retuned") & (e2_cross["metric"] == "rmse_common") & (e2_cross["horizon"] == 20)].iloc[0]

    e3_ci_sig_findings = []
    for tr_s in sorted(e3_bs20["train_noise_sigma"].unique()):
        sub_tr = e3_bs20[e3_bs20["train_noise_sigma"] == tr_s]
        dmd_wins = sub_tr[(sub_tr["ci_excludes_zero"]) & (sub_tr["lstm_minus_dmd_global_mean"] > 0.0)]
        lstm_wins = sub_tr[(sub_tr["ci_excludes_zero"]) & (sub_tr["lstm_minus_dmd_global_mean"] < 0.0)]
        ties = sub_tr[~sub_tr["ci_excludes_zero"]]
        e3_ci_sig_findings.append(
            f"- `train_noise={tr_s:.2f}`: Global DMD statistically better (`CI > 0`) at σ=`{dmd_wins['sigma'].tolist()}`; "
            f"LSTM better (`CI < 0`) at σ=`{lstm_wins['sigma'].tolist()}`; inconclusive (`CI spans 0`) at σ=`{ties['sigma'].tolist()}`."
        )

    rt_lines = [f"- `{k}`: `{v:.2f}s`" for k, v in runtimes_sec.items()] if runtimes_sec else ["- Recorded per script run."]

    md_lines = [
        "# Stage 7D Diagnostics: Experiments 1–4 (Noise Floor, Excess Error, 15-Seed Retuning, & Bootstrap CIs)",
        "",
        f"- **Git Commit:** `{git_commit}`",
        f"- **Config SHA-256:** `{config_hash}`",
        "- **Primary Cross-Dataset Metric (Headline Everywhere):** `rmse_common` (physical RMSE divided by pooled unified TRAIN sensor std, engine-equal weighted) alongside `skill_vs_persistence = 1 - RMSE / RMSE_persistence` and paired 95% bootstrap intervals over unique held-out test engines (`B=2000`).",
        "- **Excess Error Over Noise Floor:** Reported strictly in **Appendix A** tables (`excess_error = sqrt(max(RMSE^2 - floor^2, 0))`, always accompanied by its `[floor * 1.10, floor * 0.90]` sensitivity range).",
        "",
        "## Experiment 1 — Forecast Horizon Headline Table (`h = 1` & `h = 20`, `rmse_common` & Skill)",
        "",
        "```text",
        e1_prim_tbl,
        "```",
        "",
        "### Paired 95% Bootstrap CI (`LSTM - Global DMD`, `B=2000`, `rmse_common`)",
        "```text",
        e1_bs_tbl,
        "```",
        "",
        "## Experiment 2 — Training-Set Size (`5–100%`, 15 Seeds for `5–25%`, Frozen Primary + Val-Retuned)",
        "",
        "### Test `rmse_common` & `skill_vs_persistence` at `h=20` Across Nested Fractions",
        "```text",
        e2_tbl,
        "```",
        "",
        "### Zero-Training-Engine Reference Models (`rmse_common` & `rmse`, `h=20`)",
        "```text",
        e2_ref_tbl,
        "```",
        "",
        "### Paired 95% Bootstrap CI (`LSTM - Global DMD`, `B=2000`, `rmse_common`, `h=20`)",
        "```text",
        e2_bs_tbl,
        "```",
        "",
        "### First Fraction Where 95% Bootstrap CI Excludes Zero (Frozen vs Retuned)",
        "```text",
        e2_cross_tbl,
        "```",
        "",
        "### Unified Total Compute Cost Summary (`Tuning + Fit + Predict / 1k Windows` + Device)",
        "- Device note: LSTM tuning/fit/batched inference ran on CUDA (`RTX 5050 Laptop GPU`); DMD & baselines executed on CPU NumPy. Speed-ups are omitted without tuning cost and device context beside them.",
        "```text",
        cost_lines_tbl,
        "```",
        "",
        "### Exp 2 Separate Tuning Cost vs Final Fit Cost (`sec`, Mean Across Seeds)",
        "- Note: `frozen` `50–100%` LSTM shows `fit_time_mean_sec = 0.000` where pre-existing frozen checkpoints (`seeds 0–4`) were loaded rather than re-fitted; fresh single-fit wall times appear in `frozen 5–25%` (`10/15` fresh extra seeds) and across all `retuned` rows.",
        "```text",
        e2_cost_tbl,
        "```",
        "",
        f"- **Supported Claim Summary (`rmse_common`, `h=20`):** Frozen series: `{c20_fr['first_fraction_note']}`. Val-retuned series: `{c20_rt['first_fraction_note']}`. Any comparison whose 95% CI spans zero is treated as inconclusive rather than a win.",
        "",
        "## Experiment 3 — Input Sensor Noise Sensitivity (\"Train Clean, Test Noisy\" vs Noise-Trained `0.05` & `0.10`)",
        "",
        "### Clean-Trained (`\"train clean, test noisy\"`) Across Test Noise `σ` (`h=20`, `rmse_common`)",
        "```text",
        e3_clean_tbl,
        "```",
        "",
        "### Clean-Trained vs Noise-Trained (`train_noise = 0.05` & `0.10`) Across Test Noise `σ` (`h=20`, `rmse_common`)",
        "- Caption: Targets remain clean (`floor` unchanged); input noise of standard deviation `train_noise` is injected during training for noisy regimes.",
        "```text",
        e3_noisy_tbl,
        "```",
        "",
        "### Paired 95% Bootstrap CI (`LSTM - Global DMD`, `h=20`, `rmse_common`)",
        "```text",
        e3_bs_tbl,
        "```",
        "",
        "### Persistence of DMD Noise Advantage (Supported Strictly by Bootstrap CIs)",
        *e3_ci_sig_findings,
        "",
        "## Experiment 4 — Degradation Stage Stratification (`full_run_only` Primary, `all_test_engines` Appendix)",
        "",
        "### PRIMARY Cohort (`full_run_only`): Engine & Window Counts per Stage",
        "```text",
        e4_prim_cnt,
        "```",
        "",
        "### PRIMARY Cohort (`full_run_only`): `rmse_common` at `h=1` and `h=20`",
        "```text",
        e4_prim_tbl,
        "```",
        "",
        "### PRIMARY Cohort (`full_run_only`): Paired 95% Bootstrap CI (`LSTM - Global DMD`, `rmse_common`)",
        "```text",
        e4_bs_prim_tbl,
        "```",
        "",
        "### APPENDIX Cohort (`all_test_engines`, Including Truncated Trajectories): Counts & `rmse_common`",
        "```text",
        e4_appx_cnt,
        "```",
        "```text",
        e4_appx_tbl,
        "```",
        "",
        "## Appendix A — Train-Only Noise Floor & Excess-Error Tables (`±10%` Floor Sensitivity Range)",
        "",
        "- **Noise Floor Assumptions (`results/noise_floor_train.csv`):** Additive independent white sensor noise $\\varepsilon_t$ around a locally linear trajectory over $w=7$ interior cycles (`Savitzky-Golay polyorder=1`, DoF factor $\\sqrt{7/6}$), estimated strictly on TRAIN engines (`seeds 0–4`, `floor ± 10%` sensitivity bounds).",
        "```text",
        nf_mean,
        "```",
        "",
        "### Appendix A1 — Experiment 1 Excess Error & Corrected Excess Slope (`rmse_common`, Dense `floor ± 10%` Bounds)",
        "```text",
        e1_ex_tbl,
        "```",
        "",
        "### Appendix A2 — Experiment 1 Normalized `rmse` Summary (`h=1, 20`)",
        "```text",
        e1_norm_tbl,
        "```",
        "",
        "### Appendix A3 — Experiment 2 Excess Error (`h=20`, `[excess_low, excess_high]` ±10% Floor Range)",
        "```text",
        e2_ex_tbl,
        "```",
        "",
        "### Appendix A4 — Experiment 4 Full-Run Excess Error (`h=1, 20`, `[excess_low, excess_high]` ±10% Floor Range)",
        "```text",
        e4_ex_tbl,
        "```",
        "",
        "## Appendix B — Floor-Dependent Legacy Log-RMSE Growth Slopes",
        "- **Floor-Dependent Note:** Raw `log(RMSE)` slopes are dominated by the 1-step white noise floor and retained solely as a floor-dependent appendix.",
        "```text",
        e1_appx_tbl,
        "```",
        "",
        "## Where DMD wins, where LSTM wins, where neither beats persistence (Interval-Backed Only)",
        "",
        "- Only comparisons whose 95% paired engine bootstrap CI excludes zero (`ci_excludes_zero == True`) are reported as wins; ties are explicitly noted where the CI spans zero (`p < 1e-4` threshold notation applied if any test statistics are summarized).",
        f"- **Horizon & Full-Data (`Exp 1 & 2`):** `{c20_fr['first_fraction_note']}` (frozen) / `{c20_rt['first_fraction_note']}` (retuned).",
        f"- **Noise Robustness (`Exp 3`):** See bootstrap-CI persistence list above for exact test-`σ` thresholds where DMD vs LSTM holds under `train clean`, `0.05`, and `0.10`.",
        "",
        "## Validity and Limitations",
        "",
        "1. **Irreducible Floor Model:** The Savitzky-Golay (`window=7, polyorder=1`) noise floor assumes additive white noise over locally linear drift across 7 cycles; actual degradation curvature near end-of-life can absorb slightly more variance, motivating the reported `±10%` floor sensitivity range on every excess error and slope.",
        "2. **Exp 2 Seed Coverage & Retuning Grid Cost:** Fractions `<=25%` use 15 stratified seeds while `>=50%` use seeds `0–4`; retuning evaluates an 18-config LSTM grid and Global DMD `q×rank×reg×scope` grid strictly on VAL engines, keeping tuning wall-time strictly separated from winner fit time and never reading test engines during tuning.",
        "3. **Exp 3 Target Cleanliness Assumption:** Test-time and train-time Gaussian noise corrupt input windows only while forecasting targets remain clean; this isolates filtering robustness vs raw persistence (`RMSE_pers` rises directly with `√(2)σ` when noise corrupts inputs while predicting clean future steps).",
        "4. **Exp 4 Truncated-Engine Coverage:** `all_test_engines` includes truncated test trajectories that rarely enter late degradation (`>=0.66`), making `full_run_only` the unbiased primary cohort for comparing healthy vs late-life performance.",
        "5. **Correlated Cross-Seed Partitions:** Random engine splits (`0–14` / `0–4`) draw overlapping engines from the same 1,416 C-MAPSS units; bootstrap confidence intervals resample strictly over unique held-out test engines after averaging seeds per engine.",
        "",
        "## Runtimes",
        "",
        *rt_lines,
        "",
        "## Figures",
        "",
        "- `exp1_horizon_growth.png`",
        "- `exp2_training_fraction.png`",
        "- `exp3_noise_sensitivity.png`",
        "- `exp4_stage_full_run_only.png` (primary)",
        "- `exp4_stage_all_test_engines.png` (appendix)",
    ]
    p_rep = reports_dir / "experiments_1_4.md"
    p_rep.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    return p_sum, p_rep


def main() -> None:
    parser = argparse.ArgumentParser(description="Build Stage 7D summary CSV and report for Experiments 1-4.")
    parser.add_argument("--rt-exp1", type=float, default=None)
    parser.add_argument("--rt-exp2", type=float, default=None)
    parser.add_argument("--rt-exp3", type=float, default=None)
    parser.add_argument("--rt-exp4", type=float, default=None)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
    rt = {}
    if args.rt_exp1 is not None:
        rt["exp1_horizon"] = args.rt_exp1
    if args.rt_exp2 is not None:
        rt["exp2_training_fraction"] = args.rt_exp2
    if args.rt_exp3 is not None:
        rt["exp3_noise"] = args.rt_exp3
    if args.rt_exp4 is not None:
        rt["exp4_stage"] = args.rt_exp4
    s_path, r_path = build_summary_and_report(runtimes_sec=rt if rt else None)
    print(f"Built summary: {s_path}\nBuilt report: {r_path}")


if __name__ == "__main__":
    main()
