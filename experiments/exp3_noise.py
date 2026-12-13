"""Experiment 3: Input sensor noise sensitivity & optional noisy-training ablation."""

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
from src.data.sensors import load_selected_sensors
from src.data.unified import load_unified_cmapss
from src.data.windows import LazyWindowStore
from src.eval.harness import run_evaluation
from src.utils.config import resolve_path

LOGGER = logging.getLogger("hankel_vs_lstm")


def compute_stage2_inherent_noise_context(root: Path) -> pd.DataFrame:
    """Summarize Stage 2 within-engine first-difference noise for default 12 sensors."""
    sel = pd.read_csv(root / "data" / "processed" / "sensor_selection_unified.csv")
    default_sensors = set(load_selected_sensors("default"))
    sub = sel[sel["sensor"].isin(default_sensors)].copy()
    sub["implied_white_noise_sigma"] = sub["noise_mean"] / np.sqrt(2.0)
    return (
        sub.groupby("dataset", as_index=False)
        .agg(
            n_sensors=("sensor", "nunique"),
            diff_noise_mean=("noise_mean", "mean"),
            diff_noise_median=("noise_mean", "median"),
            diff_noise_min=("noise_mean", "min"),
            diff_noise_max=("noise_mean", "max"),
            implied_sigma_mean=("implied_white_noise_sigma", "mean"),
            implied_sigma_median=("implied_white_noise_sigma", "median"),
        )
        .sort_values("dataset")
        .reset_index(drop=True)
    )


def audit_noise_monotonicity(summary_df: pd.DataFrame) -> pd.DataFrame:
    """Flag any case where test RMSE decreases as injected noise sigma increases."""
    rows: list[dict[str, Any]] = []
    for (metric_name, h_val, m_key), grp in summary_df.groupby(["metric", "horizon", "model"]):
        g = grp.sort_values("sigma")
        sigs = g["sigma"].to_numpy(dtype=np.float64)
        vals = g["rmse_mean"].to_numpy(dtype=np.float64)
        for i in range(1, len(sigs)):
            delta = float(vals[i] - vals[i - 1])
            decreased = bool(delta < -1e-6)
            if decreased:
                LOGGER.warning(
                    "Suspicious non-monotonicity: model=%s metric=%s h=%d sigma %.3f->%.3f changed RMSE by %.6f",
                    m_key,
                    metric_name,
                    int(h_val),
                    sigs[i - 1],
                    sigs[i],
                    delta,
                )
            rows.append(
                {
                    "model": m_key,
                    "metric": metric_name,
                    "horizon": int(h_val),
                    "sigma_prev": float(sigs[i - 1]),
                    "sigma_curr": float(sigs[i]),
                    "delta_rmse": delta,
                    "rmse_decreased": decreased,
                }
            )
    return pd.DataFrame(rows)


def plot_exp3(summary_df: pd.DataFrame, noise_ctx_df: pd.DataFrame, out_path: Path) -> Path:
    """Plot RMSE vs sigma and relative degradation RMSE(sigma)/RMSE(0) at h=1 and h=20."""
    plt.rcParams.update({
        "figure.dpi": 135,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "font.size": 9.6,
    })
    fig, axes = plt.subplots(2, 2, figsize=(13.8, 9.2), sharex=True)
    median_implied = float(noise_ctx_df["implied_sigma_median"].median())

    specs = [
        (axes[0, 0], "rmse", 1, "rmse_mean", "rmse_std", "Horizon h=1: RMSE vs Input Noise σ"),
        (axes[0, 1], "rmse", 20, "rmse_mean", "rmse_std", "Horizon h=20: RMSE vs Input Noise σ"),
        (axes[1, 0], "rmse", 1, "rel_deg_mean", "rel_deg_std", "Horizon h=1: Relative Degradation RMSE(σ)/RMSE(0)"),
        (axes[1, 1], "rmse", 20, "rel_deg_mean", "rel_deg_std", "Horizon h=20: Relative Degradation RMSE(σ)/RMSE(0)"),
    ]

    for idx, (ax, met, h_val, mu_col, sd_col, title) in enumerate(specs):
        sub = summary_df[(summary_df["metric"] == met) & (summary_df["horizon"] == h_val)]
        for m_key, m_lbl, col, ls in ALL_MODELS_ORDER:
            g = sub[sub["model"] == m_key].sort_values("sigma")
            xs = g["sigma"].to_numpy()
            mu = g[mu_col].to_numpy()
            sd = g[sd_col].to_numpy()
            ax.plot(xs, mu, marker="o", markersize=4.0, linestyle=ls, linewidth=1.9, color=col, label=m_lbl)
            ax.fill_between(xs, mu - sd, mu + sd, color=col, alpha=0.12)

        ax.axvline(median_implied, color="#4a5568", linestyle=":", linewidth=1.2, label=f"Stage 2 median σ≈{median_implied:.3f}")
        if "rel_deg" in mu_col:
            ax.axhline(1.0, color="#a0aec0", linestyle="--", linewidth=0.9)
            ax.set_ylabel("RMSE(σ) / RMSE(0)")
        else:
            ax.set_ylabel("Engine-equal RMSE (norm)")
        ax.set_title(title, fontweight="bold")
        ax.grid(alpha=0.25)
        if idx >= 2:
            ax.set_xlabel("Added test input noise std σ (normalized units)")
        if idx == 0:
            ax.legend(frameon=False, fontsize=7.9, loc="upper left")

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def run_exp3(
    quick: bool = False,
    train_noise: bool = False,
    output_dir: Path | None = None,
    figures_dir: Path | None = None,
) -> dict[str, Any]:
    """Execute Experiment 3 (test noise injection; optional --train_noise ablation)."""
    t0 = time.perf_counter()
    root, base_cfg, dmd_cfg, lstm_cfg, exp_cfg = load_experiment_configs()
    git_commit, config_hash = get_provenance(root)
    results_dir = output_dir if output_dir is not None else (root / "results")
    fig_dir = figures_dir if figures_dir is not None else resolve_path(base_cfg, "figures_dir")
    results_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = resolve_path(base_cfg, "checkpoints_dir") / "exp3"

    seeds = [int(exp_cfg["quick_seed"])] if quick else [int(s) for s in exp_cfg["full_seeds"]]
    e3_cfg = exp_cfg["experiment_3"]
    sigmas = [float(s) for s in (e3_cfg["quick_sigmas"] if quick else e3_cfg["sigmas"])]
    horizons = [int(h) for h in e3_cfg["horizons"]]

    noise_ctx_df = compute_stage2_inherent_noise_context(root)
    p_ctx = results_dir / "exp3_inherent_noise_context.csv"
    append_provenance(noise_ctx_df, git_commit, config_hash).to_csv(p_ctx, index=False)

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
            tag="clean",
        )

        for sigma in sigmas:
            # Shared paired noise realization per (seed, sigma) across all 5 models
            n_seed = 5000 + int(seed) * 100 + int(round(sigma * 1000))
            for m_key, model in models.items():
                s_df, _ = run_evaluation(
                    model=model,
                    split="test",
                    seed=seed,
                    scope="unified",
                    noise_sigma=float(sigma),
                    noise_seed=n_seed,
                    allow_test=True,
                    store=store,
                    group_by=(),
                )
                for h_val in horizons:
                    for metric_name in ("rmse", "rmse_cum"):
                        if metric_name == "rmse_cum" and h_val != 20:
                            continue
                        val = float(
                            s_df[(s_df["metric"] == metric_name) & (s_df["horizon"] == h_val) & (s_df["sensor"] == "mean")][
                                "value"
                            ].iloc[0]
                        )
                        raw_rows.append(
                            {
                                "seed": seed,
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
        .set_index(["seed", "model", "metric", "horizon"])["value"]
    )
    raw_df["rmse_zero"] = [
        float(base0.loc[(r.seed, r.model, r.metric, r.horizon)]) for r in raw_df.itertuples(index=False)
    ]
    raw_df["relative_degradation"] = raw_df["value"] / np.maximum(raw_df["rmse_zero"], 1e-12)

    sum_df = (
        raw_df.groupby(["sigma", "model", "metric", "horizon"], as_index=False)
        .agg(
            n_seeds=("seed", "nunique"),
            rmse_mean=("value", "mean"),
            rmse_std=("value", "std"),
            rel_deg_mean=("relative_degradation", "mean"),
            rel_deg_std=("relative_degradation", "std"),
        )
        .sort_values(["metric", "horizon", "model", "sigma"])
        .reset_index(drop=True)
    )
    sum_df["rmse_std"] = sum_df["rmse_std"].fillna(0.0)
    sum_df["rel_deg_std"] = sum_df["rel_deg_std"].fillna(0.0)

    audit_df = audit_noise_monotonicity(sum_df)

    p_raw = results_dir / "exp3_noise_raw.csv"
    p_sum = results_dir / "exp3_noise_summary.csv"
    p_aud = results_dir / "exp3_monotonicity_audit.csv"
    append_provenance(raw_df, git_commit, config_hash).to_csv(p_raw, index=False)
    append_provenance(sum_df, git_commit, config_hash).to_csv(p_sum, index=False)
    append_provenance(audit_df, git_commit, config_hash).to_csv(p_aud, index=False)

    p_fig = plot_exp3(sum_df, noise_ctx_df, fig_dir / "exp3_noise_sensitivity.png")

    outputs: dict[str, Any] = {
        "context": p_ctx,
        "raw": p_raw,
        "summary": p_sum,
        "audit": p_aud,
        "figure": p_fig,
    }

    # Optional cleanly separated ablation: retrain LSTM & Global DMD with noisy training inputs
    if train_noise:
        tr_sigma = float(e3_cfg.get("train_noise_sigma", 0.05))
        eval_sigs = [float(x) for x in e3_cfg.get("train_noise_eval_sigmas", [0.0, 0.05, 0.2])]
        tn_rows: list[dict[str, Any]] = []
        for seed in seeds:
            store = LazyWindowStore(seed=seed, sensor_set="default", unified_df=df)
            noisy_models = fit_frozen_models(
                store=store,
                seed=seed,
                base_cfg=base_cfg,
                dmd_cfg=dmd_cfg,
                lstm_cfg_best=lstm_cfg,
                ckpt_dir=ckpt_dir,
                tag=f"trnoise_{tr_sigma:.2f}",
                model_names=("hankel_dmd_global_per_dataset", "lstm"),
                train_input_noise_sigma=tr_sigma,
            )
            for sigma in eval_sigs:
                n_seed = 5000 + int(seed) * 100 + int(round(sigma * 1000))
                for m_key, model in noisy_models.items():
                    s_df, _ = run_evaluation(
                        model=model,
                        split="test",
                        seed=seed,
                        scope="unified",
                        noise_sigma=float(sigma),
                        noise_seed=n_seed,
                        allow_test=True,
                        store=store,
                        group_by=(),
                    )
                    for h_val in horizons:
                        val = float(
                            s_df[(s_df["metric"] == "rmse") & (s_df["horizon"] == h_val) & (s_df["sensor"] == "mean")][
                                "value"
                            ].iloc[0]
                        )
                        tn_rows.append(
                            {
                                "seed": seed,
                                "train_regime": f"noisy_sigma_{tr_sigma:.2f}",
                                "eval_sigma": sigma,
                                "model": m_key,
                                "metric": "rmse",
                                "horizon": h_val,
                                "value": val,
                            }
                        )
        tn_df = pd.DataFrame(tn_rows)
        tn_sum = (
            tn_df.groupby(["train_regime", "eval_sigma", "model", "metric", "horizon"], as_index=False)
            .agg(n_seeds=("seed", "nunique"), rmse_mean=("value", "mean"), rmse_std=("value", "std"))
            .sort_values(["model", "horizon", "eval_sigma"])
        )
        tn_sum["rmse_std"] = tn_sum["rmse_std"].fillna(0.0)
        p_tn = results_dir / "exp3_train_noise.csv"
        append_provenance(tn_sum, git_commit, config_hash).to_csv(p_tn, index=False)
        outputs["train_noise"] = p_tn

    runtime_sec = float(time.perf_counter() - t0)
    outputs["runtime_sec"] = runtime_sec
    LOGGER.info("Exp 3 complete in %.2fs (quick=%s, train_noise=%s, seeds=%s)", runtime_sec, quick, train_noise, seeds)
    return outputs


def main() -> None:
    parser = argparse.ArgumentParser(description="Experiment 3: Sensor Noise Robustness.")
    parser.add_argument("--quick", action="store_true", help="Smoke test: 1 seed, 3 noise levels.")
    parser.add_argument("--train_noise", action="store_true", help="Also run separated noisy-training ablation.")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
    out = run_exp3(quick=args.quick, train_noise=args.train_noise)
    print(f"Exp 3 finished in {out['runtime_sec']:.2f}s -> {out['summary']}")


if __name__ == "__main__":
    main()
