"""Experiment 3 (Stage 7D): Clean-trained vs noise-trained (0.05 & 0.10) sensor-noise robustness."""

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
from experiments.eval_common import (
    compute_pooled_train_sensor_stds,
    evaluate_with_common_metric,
    load_or_fit_frozen_models,
    paired_bootstrap_ci,
)
from experiments.noise_floor import (
    compute_excess_error,
    compute_skill_vs_persistence,
    get_noise_floor_lookup,
)
from src.data.sensors import load_selected_sensors
from src.data.unified import load_unified_cmapss
from src.data.windows import LazyWindowStore
from src.utils.config import resolve_path

LOGGER = logging.getLogger("hankel_vs_lstm")


def compute_stage2_inherent_noise_context(root: Path) -> pd.DataFrame:
    """Summarize Stage 2 first-difference std (norm and implied sigma = diff_std/sqrt(2)) for 12 default sensors."""
    sel_sensors = set(load_selected_sensors("default"))
    tbl = pd.read_csv(root / "data" / "processed" / "sensor_selection_unified.csv")
    sub = tbl[tbl["sensor"].isin(sel_sensors)].copy()
    agg = (
        sub.groupby("dataset", as_index=False)["noise_mean"]
        .agg(
            n_sensors="count",
            diff_noise_mean="mean",
            diff_noise_median="median",
            diff_noise_min="min",
            diff_noise_max="max",
        )
        .sort_values("dataset")
        .reset_index(drop=True)
    )
    agg["implied_sigma_mean"] = agg["diff_noise_mean"] / np.sqrt(2.0)
    agg["implied_sigma_median"] = agg["diff_noise_median"] / np.sqrt(2.0)
    return agg


def audit_noise_monotonicity(sum_df: pd.DataFrame) -> pd.DataFrame:
    """Flag any non-monotonic step where mean RMSE drops slightly as test noise sigma rises."""
    rows: list[dict[str, Any]] = []
    for (tr_sig, m_key, met, h_val), grp in sum_df.groupby(["train_noise_sigma", "model", "metric", "horizon"]):
        g = grp.sort_values("sigma")
        sigs = g["sigma"].to_numpy()
        vals = g["rmse_mean"].to_numpy()
        diffs = np.diff(vals)
        is_mono = bool(np.all(diffs >= -1e-9))
        worst_drop = float(np.min(diffs)) if diffs.size else 0.0
        rows.append(
            {
                "train_noise_sigma": float(tr_sig),
                "model": m_key,
                "metric": met,
                "horizon": int(h_val),
                "monotonic_non_decreasing": is_mono,
                "min_step_delta": worst_drop,
                "sigmas": str(sigs.tolist()),
            }
        )
    return pd.DataFrame(rows)


def plot_exp3(
    summary_df: pd.DataFrame,
    noise_ctx_df: pd.DataFrame,
    bs_df: pd.DataFrame,
    out_path: Path,
) -> Path:
    """Plot clean-trained ('train clean, test noisy') vs noise-trained (0.05 & 0.10) across test sigmas."""
    plt.rcParams.update({
        "figure.dpi": 135,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "font.size": 9.2,
    })
    fig, axes = plt.subplots(2, 2, figsize=(14.4, 9.6))
    median_implied = float(noise_ctx_df["implied_sigma_median"].median())

    # Panel A: Train clean, test noisy (all 5 models, h=20 rmse_common)
    ax0 = axes[0, 0]
    sub_clean = summary_df[
        (summary_df["train_noise_sigma"] == 0.0) & (summary_df["metric"] == "rmse_common") & (summary_df["horizon"] == 20)
    ]
    for m_key, m_lbl, col, ls in ALL_MODELS_ORDER:
        g = sub_clean[sub_clean["model"] == m_key].sort_values("sigma")
        xs, mu, sd = g["sigma"].to_numpy(), g["rmse_mean"].to_numpy(), g["rmse_std"].to_numpy()
        ax0.plot(xs, mu, marker="o", markersize=4.0, linestyle=ls, linewidth=1.8, color=col, label=m_lbl)
        ax0.fill_between(xs, mu - sd, mu + sd, color=col, alpha=0.12)
    ax0.axvline(median_implied, color="#4a5568", linestyle=":", linewidth=1.1, label=f"Stage 2 median σ≈{median_implied:.3f}")
    ax0.set_title("A. Train Clean, Test Noisy (All 5 Models, h=20 rmse_common)", fontweight="bold")
    ax0.set_ylabel("Engine-equal rmse_common")
    ax0.grid(alpha=0.25)
    ax0.legend(frameon=False, fontsize=7.6, loc="upper left")

    # Panel B: Main Stage 7D Comparison — Clean vs train_noise=0.05 vs train_noise=0.10 (LSTM vs Global DMD)
    ax1 = axes[0, 1]
    tr_styles = [
        (0.0, "train clean (σ_tr=0.00)", "-", 1.9, "o"),
        (0.05, "train noisy (σ_tr=0.05)", "--", 1.9, "s"),
        (0.10, "train noisy (σ_tr=0.10)", "-.", 2.0, "^"),
    ]
    for m_key, m_short, col in (
        ("lstm", "LSTM", "#c53030"),
        ("hankel_dmd_global_per_dataset", "Global DMD", "#2f855a"),
    ):
        for tr_sig, tr_lbl, ls, lw, mk in tr_styles:
            g = summary_df[
                (np.isclose(summary_df["train_noise_sigma"], tr_sig))
                & (summary_df["model"] == m_key)
                & (summary_df["metric"] == "rmse_common")
                & (summary_df["horizon"] == 20)
            ].sort_values("sigma")
            if g.empty:
                continue
            ax1.plot(
                g["sigma"].to_numpy(),
                g["rmse_mean"].to_numpy(),
                marker=mk,
                markersize=4.2,
                linestyle=ls,
                linewidth=lw,
                color=col,
                label=f"{m_short} ({tr_lbl})",
            )
    ax1.axvline(median_implied, color="#4a5568", linestyle=":", linewidth=1.1)
    ax1.set_title("B. Clean-Trained vs Noise-Trained (0.05 & 0.10), h=20 rmse_common", fontweight="bold")
    ax1.set_ylabel("Engine-equal rmse_common")
    ax1.grid(alpha=0.25)
    ax1.legend(frameon=False, fontsize=7.4, loc="upper left")

    # Panel C: Relative Degradation RMSE(sigma)/RMSE(0)
    ax2 = axes[1, 0]
    for m_key, m_lbl, col, ls in ALL_MODELS_ORDER:
        g = sub_clean[sub_clean["model"] == m_key].sort_values("sigma")
        ax2.plot(g["sigma"].to_numpy(), g["rel_deg_mean"].to_numpy(), marker="o", markersize=3.8, linestyle=ls, linewidth=1.7, color=col, label=f"{m_lbl} (clean)")
    for m_key, m_short, col in (("lstm", "LSTM", "#c53030"), ("hankel_dmd_global_per_dataset", "Global DMD", "#2f855a")):
        g = summary_df[
            (np.isclose(summary_df["train_noise_sigma"], 0.10))
            & (summary_df["model"] == m_key)
            & (summary_df["metric"] == "rmse_common")
            & (summary_df["horizon"] == 20)
        ].sort_values("sigma")
        if not g.empty:
            ax2.plot(g["sigma"].to_numpy(), g["rel_deg_mean"].to_numpy(), marker="^", markersize=4.0, linestyle=":", linewidth=1.9, color=col, label=f"{m_short} (σ_tr=0.10)")
    ax2.axhline(1.0, color="#a0aec0", linestyle="--", linewidth=0.9)
    ax2.set_title("C. Relative Degradation RMSE(σ) / RMSE(0) (h=20 rmse_common)", fontweight="bold")
    ax2.set_xlabel("Added test input noise std σ (normalized units)")
    ax2.set_ylabel("RMSE(σ) / RMSE(0)")
    ax2.grid(alpha=0.25)
    ax2.legend(frameon=False, fontsize=7.2, loc="upper left", ncol=2)

    # Panel D: Paired 95% Bootstrap CI (LSTM - Global DMD) across test sigma for clean vs 0.05 vs 0.10
    ax3 = axes[1, 1]
    bs_sub = bs_df[(bs_df["metric"] == "rmse_common") & (bs_df["horizon"] == 20)].copy()
    tr_cols = [(0.0, "Train Clean", "#2d3748", "o"), (0.05, "Train σ=0.05", "#3182ce", "s"), (0.10, "Train σ=0.10", "#d69e2e", "^")]
    for tr_sig, lbl, col, mk in tr_cols:
        g = bs_sub[np.isclose(bs_sub["train_noise_sigma"], tr_sig)].sort_values("sigma")
        if g.empty:
            continue
        xs = g["sigma"].to_numpy()
        mu = g["lstm_minus_dmd_global_mean"].to_numpy()
        err_lo = np.maximum(0.0, mu - g["ci95_low"].to_numpy())
        err_hi = np.maximum(0.0, g["ci95_high"].to_numpy() - mu)
        ax3.errorbar(xs, mu, yerr=[err_lo, err_hi], marker=mk, markersize=4.2, capsize=2.8, linewidth=1.8, color=col, label=lbl)
    ax3.axhline(0.0, color="#718096", linestyle="--", linewidth=1.1)
    ax3.set_title("D. Paired Difference (LSTM − Global DMD, 95% Bootstrap CI)\n(< 0: LSTM Better | > 0: Global DMD Better)", fontweight="bold")
    ax3.set_xlabel("Added test input noise std σ (normalized units)")
    ax3.set_ylabel("Paired mean Δ rmse_common (h=20)")
    ax3.grid(alpha=0.25)
    ax3.legend(frameon=False, fontsize=7.8, loc="upper right")

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def run_exp3(
    quick: bool = False,
    train_noise: bool | None = None,
    output_dir: Path | None = None,
    figures_dir: Path | None = None,
) -> dict[str, Any]:
    """Execute Stage 7D Experiment 3: clean-trained ('train clean, test noisy') + noise-trained (0.05, 0.10)."""
    t0 = time.perf_counter()
    root, base_cfg, dmd_cfg, lstm_cfg, exp7d = load_experiment_configs(exp_config_name="experiments_7d.yaml")
    git_commit, config_hash = get_provenance(root, exp_config_rel="configs/experiments_7d.yaml")
    results_dir = output_dir if output_dir is not None else (root / "results")
    fig_dir = figures_dir if figures_dir is not None else resolve_path(base_cfg, "figures_dir")
    results_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)
    ckpt_core_dir = resolve_path(base_cfg, "checkpoints_dir") / "core_test"
    ckpt_exp3_dir = resolve_path(base_cfg, "checkpoints_dir") / "exp3"
    ckpt_exp3_dir.mkdir(parents=True, exist_ok=True)

    e3_cfg = exp7d["exp3_noise"]
    seeds = [0] if quick else [int(s) for s in e3_cfg["seeds"]]
    sigmas = [float(s) for s in (e3_cfg["quick_sigmas"] if quick else e3_cfg["sigmas"])]
    if train_noise is False:
        train_sigmas = [0.0]
    else:
        train_sigmas = [float(s) for s in (e3_cfg["quick_train_noise_sigmas"] if quick else e3_cfg["train_noise_sigmas"])]

    horizons = [int(h) for h in e3_cfg["horizons_report"]]
    sens_pct = float(exp7d["noise_floor"]["sensitivity_pct"])
    bs_cfg = exp7d["bootstrap"]
    floor_lookup = get_noise_floor_lookup(root / exp7d["noise_floor"]["output_csv"], sensor="mean", estimator="smoother")

    noise_ctx_df = compute_stage2_inherent_noise_context(root)
    p_ctx = results_dir / "exp3_inherent_noise_context.csv"
    append_provenance(noise_ctx_df, git_commit, config_hash).to_csv(p_ctx, index=False)

    df = load_unified_cmapss()
    raw_rows: list[dict[str, Any]] = []
    pe_rows: list[pd.DataFrame] = []

    for seed in seeds:
        store = LazyWindowStore(seed=seed, sensor_set="default", unified_df=df)
        pooled_stds = compute_pooled_train_sensor_stds(seed=seed, sensor_cols=store.sensor_cols, unified_df=df)

        for tr_sig in train_sigmas:
            is_clean = np.isclose(tr_sig, 0.0)
            m_names = (
                ("persistence", "linear_trend", "hankel_dmd_local", "hankel_dmd_global_per_dataset", "lstm")
                if is_clean
                else ("hankel_dmd_global_per_dataset", "lstm")
            )
            reuse_ckpt = (
                ckpt_core_dir / f"unified_lstm_seed{seed}.pt"
                if is_clean
                else ckpt_exp3_dir / f"trnoise_{tr_sig:.2f}_lstm_seed{seed}.pt"
            )
            models = load_or_fit_frozen_models(
                store=store,
                seed=seed,
                base_cfg=base_cfg,
                dmd_cfg=dmd_cfg,
                lstm_cfg_best=lstm_cfg,
                ckpt_dir=ckpt_exp3_dir,
                tag="clean" if is_clean else f"trnoise_{tr_sig:.2f}",
                model_names=m_names,
                reuse_lstm_checkpoint=reuse_ckpt,
                train_input_noise_sigma=float(tr_sig),
            )

            for sigma in sigmas:
                n_seed = 5000 + int(seed) * 100 + int(round(sigma * 1000))
                for m_key, model in models.items():
                    s_df, pe_df = evaluate_with_common_metric(
                        model=model,
                        store=store,
                        pooled_stds=pooled_stds,
                        split="test",
                        seed=seed,
                        scope="unified",
                        horizons=horizons,
                        allow_test=True,
                        noise_sigma=float(sigma),
                        noise_seed=n_seed,
                    )
                    pe_sub = pe_df[pe_df["metric"].isin(["rmse", "rmse_common"])].copy()
                    pe_sub["train_noise_sigma"] = float(tr_sig)
                    pe_sub["sigma"] = float(sigma)
                    pe_rows.append(pe_sub)

                    for h_val in horizons:
                        for metric_name in ("rmse_common", "rmse"):
                            val = float(
                                s_df[(s_df["metric"] == metric_name) & (s_df["horizon"] == h_val)]["value"].iloc[0]
                            )
                            raw_rows.append(
                                {
                                    "seed": seed,
                                    "train_noise_sigma": float(tr_sig),
                                    "train_protocol": (
                                        "train clean, test noisy"
                                        if is_clean
                                        else f"train noisy (sigma={tr_sig:.2f}), test noisy"
                                    ),
                                    "sigma": float(sigma),
                                    "model": m_key,
                                    "metric": metric_name,
                                    "horizon": h_val,
                                    "value": val,
                                }
                            )

    raw_df = pd.DataFrame(raw_rows)
    base0 = (
        raw_df[raw_df["sigma"] == 0.0]
        .set_index(["seed", "train_noise_sigma", "model", "metric", "horizon"])["value"]
    )
    raw_df["rmse_zero"] = [
        float(base0.loc[(r.seed, r.train_noise_sigma, r.model, r.metric, r.horizon)]) for r in raw_df.itertuples(index=False)
    ]
    raw_df["relative_degradation"] = raw_df["value"] / np.maximum(raw_df["rmse_zero"], 1e-12)

    sum_df = (
        raw_df.groupby(["train_noise_sigma", "train_protocol", "sigma", "model", "metric", "horizon"], as_index=False)
        .agg(
            n_seeds=("seed", "nunique"),
            rmse_mean=("value", "mean"),
            rmse_std=("value", "std"),
            rel_deg_mean=("relative_degradation", "mean"),
            rel_deg_std=("relative_degradation", "std"),
        )
        .sort_values(["train_noise_sigma", "metric", "horizon", "model", "sigma"])
        .reset_index(drop=True)
    )
    sum_df["rmse_std"] = sum_df["rmse_std"].fillna(0.0)
    sum_df["rel_deg_std"] = sum_df["rel_deg_std"].fillna(0.0)

    # Attach skill_vs_persistence (relative to Persistence at the SAME test sigma) & target noise floor excess error
    pers_ref = (
        sum_df[(sum_df["train_noise_sigma"] == 0.0) & (sum_df["model"] == "persistence")]
        .set_index(["sigma", "metric", "horizon"])["rmse_mean"]
    )
    pers_vals = np.array(
        [float(pers_ref.loc[(r.sigma, r.metric, r.horizon)]) for r in sum_df.itertuples(index=False)],
        dtype=np.float64,
    )
    sum_df["skill_vs_persistence"] = compute_skill_vs_persistence(
        sum_df["rmse_mean"].to_numpy(dtype=np.float64), pers_vals
    )
    floors = np.array([float(floor_lookup[("unified", str(r.metric))][0]) for r in sum_df.itertuples(index=False)])
    ex, ex_lo, ex_hi = compute_excess_error(sum_df["rmse_mean"].to_numpy(dtype=np.float64), floors, sens_pct)
    sum_df["target_floor"] = floors
    sum_df["excess_error"] = ex
    sum_df["excess_low"] = ex_lo
    sum_df["excess_high"] = ex_hi

    # Paired bootstrap CIs for LSTM - Global DMD at every (train_noise_sigma, test sigma)
    pe_all = pd.concat(pe_rows, ignore_index=True)
    bs_rows: list[dict[str, Any]] = []
    for (tr_sig, sigma, met, h_val), grp in pe_all.groupby(["train_noise_sigma", "sigma", "metric", "horizon"]):
        avg_eng = grp.groupby(["engine_uid", "model"], as_index=False)["value"].mean()
        piv = avg_eng.pivot(index="engine_uid", columns="model", values="value")
        if not {"lstm", "hankel_dmd_global_per_dataset"}.issubset(piv.columns):
            continue
        piv = piv.dropna(subset=["lstm", "hankel_dmd_global_per_dataset"])
        diffs = (piv["lstm"] - piv["hankel_dmd_global_per_dataset"]).to_numpy(dtype=np.float64)
        mu, lo, hi, excl = paired_bootstrap_ci(
            diffs, n_resamples=int(bs_cfg["n_resamples"]), seed=int(bs_cfg["seed"]) + int(h_val) + int(round(sigma * 1000))
        )
        n_lstm_wins = int(np.sum(diffs < 0.0))
        bs_rows.append(
            {
                "train_noise_sigma": float(tr_sig),
                "sigma": float(sigma),
                "metric": str(met),
                "horizon": int(h_val),
                "n_unique_engines": int(len(diffs)),
                "lstm_minus_dmd_global_mean": mu,
                "ci95_low": lo,
                "ci95_high": hi,
                "ci_excludes_zero": bool(excl),
                "n_lstm_wins": n_lstm_wins,
                "n_dmd_wins": int(len(diffs) - n_lstm_wins),
            }
        )
    bs_df = pd.DataFrame(bs_rows).sort_values(["train_noise_sigma", "metric", "horizon", "sigma"]).reset_index(drop=True)

    audit_df = audit_noise_monotonicity(sum_df)

    p_raw = results_dir / "exp3_noise_raw.csv"
    p_sum = results_dir / "exp3_noise_summary.csv"
    p_aud = results_dir / "exp3_monotonicity_audit.csv"
    p_bs = results_dir / "exp3_bootstrap_ci.csv"
    p_tn = results_dir / "exp3_train_noise.csv"

    append_provenance(raw_df, git_commit, config_hash).to_csv(p_raw, index=False)
    append_provenance(sum_df, git_commit, config_hash).to_csv(p_sum, index=False)
    append_provenance(audit_df, git_commit, config_hash).to_csv(p_aud, index=False)
    append_provenance(bs_df, git_commit, config_hash).to_csv(p_bs, index=False)

    tn_sum = sum_df[sum_df["train_noise_sigma"] > 0.0].copy()
    append_provenance(tn_sum, git_commit, config_hash).to_csv(p_tn, index=False)

    p_fig = plot_exp3(sum_df, noise_ctx_df, bs_df, fig_dir / "exp3_noise_sensitivity.png")
    runtime_sec = float(time.perf_counter() - t0)
    LOGGER.info("Exp 3 complete in %.2fs (quick=%s, train_sigmas=%s)", runtime_sec, quick, train_sigmas)
    return {
        "context": p_ctx,
        "raw": p_raw,
        "summary": p_sum,
        "audit": p_aud,
        "bootstrap": p_bs,
        "train_noise": p_tn,
        "figure": p_fig,
        "runtime_sec": runtime_sec,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Experiment 3 (Stage 7D): Sensor Noise Sensitivity.")
    parser.add_argument("--quick", action="store_true", help="Smoke test on seed 0.")
    parser.add_argument("--train_noise", action="store_true", help="Included by default in Stage 7D (kept for CLI compat).")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    out = run_exp3(quick=args.quick, train_noise=True)
    print(f"Exp 3 finished in {out['runtime_sec']:.2f}s -> {out['summary']}")


if __name__ == "__main__":
    main()
