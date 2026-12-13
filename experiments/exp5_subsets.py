"""Experiment 5 (Stage 7C): Operating conditions & fault modes + regime ablation on rmse_common."""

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
    get_provenance,
    load_experiment_configs,
)
from experiments.domain_stores import DATASET_META, build_single_dataset_store
from experiments.eval_common import (
    compute_pooled_train_sensor_stds,
    evaluate_with_common_metric,
    load_or_fit_frozen_models,
)
from src.data.splits import load_split
from src.data.unified import load_unified_cmapss
from src.data.windows import LazyWindowStore
from src.utils.config import resolve_path

LOGGER = logging.getLogger("hankel_vs_lstm")


def _extract_metrics_rows(s_df: pd.DataFrame) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for r in s_df.itertuples(index=False):
        rows.append(
            {
                "horizon": int(r.horizon),
                "metric": str(r.metric),
                "value": float(r.value),
                "n_engines": int(r.n_engines),
                "n_windows": int(r.n_windows),
                "fit_time_sec": float(r.fit_time_sec),
                "predict_time_per_1k_sec": float(r.predict_time_per_1k_sec),
            }
        )
    return rows


def plot_exp5(
    sub_sum: pd.DataFrame,
    reg_sum: pd.DataFrame,
    out_path: Path,
) -> Path:
    """Plot cross-dataset rmse_common (h=20) and FD002/FD004 regime-ablation rmse_common."""
    plt.rcParams.update({
        "figure.dpi": 135,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "font.size": 9.5,
    })
    fig, (ax_ds, ax_reg) = plt.subplots(1, 2, figsize=(15.4, 5.4), gridspec_kw={"width_ratios": [1.15, 1.0]})

    datasets = ["FD001", "FD002", "FD003", "FD004"]
    x_labels = [
        "FD001\n(1R, 1F)",
        "FD002\n(6R, 1F)",
        "FD003\n(1R, 2F)",
        "FD004\n(6R, 2F)",
    ]
    x = np.arange(len(datasets), dtype=np.float64)
    focus_models = [
        ("hankel_dmd_local", "Hankel-DMD (Local)", "#2b6cb0"),
        ("hankel_dmd_global_per_dataset", "Hankel-DMD (Global)", "#2f855a"),
        ("lstm", "LSTM (Tuned)", "#c53030"),
    ]
    width = 0.13
    offsets = [-2.5, -1.5, -0.5, 0.5, 1.5, 2.5]
    bar_idx = 0
    for m_key, m_lbl, col in focus_models:
        for setting, alpha, hatch, s_lbl in (
            ("unified_trained", 0.90, "", "Unified"),
            ("single_dataset_trained", 0.50, "//", "Single-DS"),
        ):
            d = sub_sum[
                (sub_sum["setting"] == setting)
                & (sub_sum["model"] == m_key)
                & (sub_sum["metric"] == "rmse_common")
                & (sub_sum["horizon"] == 20)
            ].set_index("dataset")
            ys = [float(d.loc[ds, "value_mean"]) for ds in datasets]
            es = [float(d.loc[ds, "value_std"]) for ds in datasets]
            ax_ds.bar(
                x + offsets[bar_idx] * width,
                ys,
                width=width,
                color=col,
                alpha=alpha,
                hatch=hatch,
                edgecolor="white" if hatch else "none",
                yerr=es,
                capsize=2.0,
                label=f"{m_lbl} ({s_lbl})",
            )
            bar_idx += 1

    ax_ds.set_xticks(x)
    ax_ds.set_xticklabels(x_labels, fontweight="bold")
    ax_ds.set_ylabel("Common-Scale RMSE (h=20, / unified train σ)")
    ax_ds.set_title("Exp 5a/b: Subsets on Common Scale (rmse_common ± 1 SD)", fontweight="bold")
    _, y_max_ds = ax_ds.get_ylim()
    ax_ds.set_ylim(0.0, y_max_ds * 1.24)
    ax_ds.grid(axis="y", alpha=0.25)
    ax_ds.legend(frameon=False, fontsize=7.6, ncol=2, loc="upper left")

    models_reg = [m[0] for m in ALL_MODELS_ORDER]
    m_short = {
        "persistence": "Persist.",
        "linear_trend": "LinTrend",
        "hankel_dmd_local": "DMD Loc",
        "hankel_dmd_global_per_dataset": "DMD Glo",
        "lstm": "LSTM",
    }
    x_r = np.arange(len(models_reg), dtype=np.float64)
    w_r = 0.20
    reg_styles = [
        ("FD002", "regime_aware", "#2b6cb0", 0.90, "", "FD002 Regime-Aware (k=6)"),
        ("FD002", "global_single_regime", "#63b3ed", 0.85, "//", "FD002 Global Norm (k=1)"),
        ("FD004", "regime_aware", "#c53030", 0.90, "", "FD004 Regime-Aware (k=6)"),
        ("FD004", "global_single_regime", "#fc8181", 0.85, "//", "FD004 Global Norm (k=1)"),
    ]
    for idx_s, (ds_name, rmode, col, alpha, hatch, lbl) in enumerate(reg_styles):
        sub_r = reg_sum[
            (reg_sum["dataset"] == ds_name)
            & (reg_sum["regime_mode"] == rmode)
            & (reg_sum["metric"] == "rmse_common")
            & (reg_sum["horizon"] == 20)
        ].set_index("model")
        ys = [float(sub_r.loc[m, "value_mean"]) for m in models_reg]
        es = [float(sub_r.loc[m, "value_std"]) for m in models_reg]
        ax_reg.bar(
            x_r + (idx_s - 1.5) * w_r,
            ys,
            width=w_r,
            color=col,
            alpha=alpha,
            hatch=hatch,
            edgecolor="white" if hatch else "none",
            yerr=es,
            capsize=2.0,
            label=lbl,
        )

    ax_reg.set_xticks(x_r)
    ax_reg.set_xticklabels([m_short[m] for m in models_reg], fontweight="bold")
    ax_reg.set_ylabel("Common-Scale RMSE (h=20, / unified train σ)")
    ax_reg.set_title("Exp 5 Ablation: Regime-Aware vs Global Normalization (rmse_common)", fontweight="bold")
    _, y_max_reg = ax_reg.get_ylim()
    ax_reg.set_ylim(0.0, y_max_reg * 1.24)
    ax_reg.grid(axis="y", alpha=0.25)
    ax_reg.legend(frameon=False, fontsize=7.6, ncol=2, loc="upper left")

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def run_exp5(
    quick: bool = False,
    output_dir: Path | None = None,
    figures_dir: Path | None = None,
) -> dict[str, Any]:
    """Execute Stage 7C Experiment 5 with rmse_common + within-dataset normalized RMSE."""
    t0 = time.perf_counter()
    root, base_cfg, dmd_cfg, lstm_cfg, exp_cfg = load_experiment_configs(exp_config_name="experiments_7c.yaml")
    git_commit, config_hash = get_provenance(root, exp_config_rel="configs/experiments_7c.yaml")

    results_dir = output_dir if output_dir is not None else (root / "results")
    fig_dir = figures_dir if figures_dir is not None else resolve_path(base_cfg, "figures_dir")
    results_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)
    ckpt_root = resolve_path(base_cfg, "checkpoints_dir")
    ckpt_exp5 = ckpt_root / "exp5"
    ckpt_core = ckpt_root / "core_test"

    seeds = [int(exp_cfg["quick_seed"])] if quick else [int(s) for s in exp_cfg["full_seeds"]]
    e5_cfg = exp_cfg["experiment_5"]
    datasets = [str(d) for d in e5_cfg["datasets"]]
    ablation_datasets = [str(d) for d in e5_cfg["ablation_datasets"]]
    horizons = tuple(int(h) for h in e5_cfg["horizons"])
    model_names = tuple(str(m) for m in e5_cfg["models"])

    df = load_unified_cmapss()
    splits_dir = resolve_path(base_cfg, "splits_dir")
    sub_rows: list[dict[str, Any]] = []
    reg_rows: list[dict[str, Any]] = []

    for seed in seeds:
        # (a) Unified-trained models (reuse Stage 6 unified LSTM checkpoints) evaluated per subset
        u_store = LazyWindowStore(seed=seed, sensor_set="default", unified_df=df)
        pooled_stds = compute_pooled_train_sensor_stds(
            seed=seed, sensor_cols=u_store.sensor_cols, unified_df=df
        )
        n_tr_unified = len(load_split(splits_dir / f"cmapss_unified_split_seed{seed}.json")["train"])
        u_models = load_or_fit_frozen_models(
            store=u_store,
            seed=seed,
            base_cfg=base_cfg,
            dmd_cfg=dmd_cfg,
            lstm_cfg_best=lstm_cfg,
            ckpt_dir=ckpt_core,
            tag="unified",
            model_names=model_names,
            reuse_lstm_checkpoint=ckpt_core / f"unified_lstm_seed{seed}.pt",
        )
        for ds in datasets:
            for m_key, model in u_models.items():
                s_df, _ = evaluate_with_common_metric(
                    model=model,
                    store=u_store,
                    pooled_stds=pooled_stds,
                    split="test",
                    seed=seed,
                    scope=ds,
                    horizons=horizons,
                    allow_test=True,
                )
                for rec in _extract_metrics_rows(s_df):
                    sub_rows.append(
                        {
                            "setting": "unified_trained",
                            "tuning_status": "frozen",
                            "dataset": ds,
                            "n_regimes": DATASET_META[ds]["n_regimes"],
                            "n_faults": DATASET_META[ds]["n_faults"],
                            "seed": seed,
                            "model": m_key,
                            "n_train_engines": n_tr_unified,
                            "n_test_engines": rec["n_engines"],
                            "n_test_windows": rec["n_windows"],
                            **{k: rec[k] for k in ("horizon", "metric", "value", "fit_time_sec", "predict_time_per_1k_sec")},
                        }
                    )

        # (b) Single-dataset trained models + regime-aware ablation on FD002/FD004
        for ds in datasets:
            store_sd, _ = build_single_dataset_store(
                dataset=ds, seed=seed, regime_mode="regime_aware", unified_df=df
            )
            n_tr_sd = len(store_sd.split_dict["train"])
            models_sd = load_or_fit_frozen_models(
                store=store_sd,
                seed=seed,
                base_cfg=base_cfg,
                dmd_cfg=dmd_cfg,
                lstm_cfg_best=lstm_cfg,
                ckpt_dir=ckpt_exp5,
                tag=f"single_{ds}_regaware",
                model_names=model_names,
                reuse_lstm_checkpoint=ckpt_exp5 / f"single_{ds}_regaware_lstm_seed{seed}.pt",
            )
            for m_key, model in models_sd.items():
                s_df, _ = evaluate_with_common_metric(
                    model=model,
                    store=store_sd,
                    pooled_stds=pooled_stds,
                    split="test",
                    seed=seed,
                    scope=ds,
                    horizons=horizons,
                    allow_test=True,
                )
                for rec in _extract_metrics_rows(s_df):
                    sub_rows.append(
                        {
                            "setting": "single_dataset_trained",
                            "tuning_status": "frozen",
                            "dataset": ds,
                            "n_regimes": DATASET_META[ds]["n_regimes"],
                            "n_faults": DATASET_META[ds]["n_faults"],
                            "seed": seed,
                            "model": m_key,
                            "n_train_engines": n_tr_sd,
                            "n_test_engines": rec["n_engines"],
                            "n_test_windows": rec["n_windows"],
                            **{k: rec[k] for k in ("horizon", "metric", "value", "fit_time_sec", "predict_time_per_1k_sec")},
                        }
                    )
                    if ds in ablation_datasets:
                        reg_rows.append(
                            {
                                "dataset": ds,
                                "regime_mode": "regime_aware",
                                "n_scaler_regimes": DATASET_META[ds]["n_regimes"],
                                "seed": seed,
                                "model": m_key,
                                "n_train_engines": n_tr_sd,
                                "n_test_engines": rec["n_engines"],
                                "n_test_windows": rec["n_windows"],
                                **{k: rec[k] for k in ("horizon", "metric", "value", "fit_time_sec", "predict_time_per_1k_sec")},
                            }
                        )

        for ds in ablation_datasets:
            store_g, _ = build_single_dataset_store(
                dataset=ds, seed=seed, regime_mode="global_single_regime", unified_df=df
            )
            n_tr_g = len(store_g.split_dict["train"])
            models_g = load_or_fit_frozen_models(
                store=store_g,
                seed=seed,
                base_cfg=base_cfg,
                dmd_cfg=dmd_cfg,
                lstm_cfg_best=lstm_cfg,
                ckpt_dir=ckpt_exp5,
                tag=f"single_{ds}_glob1",
                model_names=model_names,
                reuse_lstm_checkpoint=ckpt_exp5 / f"single_{ds}_glob1_lstm_seed{seed}.pt",
            )
            for m_key, model in models_g.items():
                s_df, _ = evaluate_with_common_metric(
                    model=model,
                    store=store_g,
                    pooled_stds=pooled_stds,
                    split="test",
                    seed=seed,
                    scope=ds,
                    horizons=horizons,
                    allow_test=True,
                )
                for rec in _extract_metrics_rows(s_df):
                    reg_rows.append(
                        {
                            "dataset": ds,
                            "regime_mode": "global_single_regime",
                            "n_scaler_regimes": 1,
                            "seed": seed,
                            "model": m_key,
                            "n_train_engines": n_tr_g,
                            "n_test_engines": rec["n_engines"],
                            "n_test_windows": rec["n_windows"],
                            **{k: rec[k] for k in ("horizon", "metric", "value", "fit_time_sec", "predict_time_per_1k_sec")},
                        }
                    )

    sub_raw = pd.DataFrame(sub_rows)
    fd1_ref = (
        sub_raw[sub_raw["dataset"] == "FD001"][["setting", "seed", "model", "horizon", "metric", "value"]]
        .rename(columns={"value": "fd001_value"})
    )
    sub_raw = pd.merge(sub_raw, fd1_ref, on=["setting", "seed", "model", "horizon", "metric"], how="left")
    sub_raw["rel_vs_fd001"] = sub_raw["value"] / sub_raw["fd001_value"]
    sub_raw = append_provenance(sub_raw, git_commit, config_hash)

    sub_sum = (
        sub_raw.groupby(["setting", "tuning_status", "dataset", "n_regimes", "n_faults", "model", "horizon", "metric"], as_index=False)
        .agg(
            n_seeds=("seed", "nunique"),
            n_train_engines_mean=("n_train_engines", "mean"),
            n_test_engines_mean=("n_test_engines", "mean"),
            n_test_windows_mean=("n_test_windows", "mean"),
            value_mean=("value", "mean"),
            value_std=("value", "std"),
            rel_vs_fd001_mean=("rel_vs_fd001", "mean"),
            rel_vs_fd001_std=("rel_vs_fd001", "std"),
            fit_time_sec_mean=("fit_time_sec", "mean"),
        )
    )
    sub_sum["value_std"] = sub_sum["value_std"].fillna(0.0)
    sub_sum["rel_vs_fd001_std"] = sub_sum["rel_vs_fd001_std"].fillna(0.0)
    sub_sum = append_provenance(sub_sum, git_commit, config_hash)

    reg_raw = pd.DataFrame(reg_rows)
    aware_ref = (
        reg_raw[reg_raw["regime_mode"] == "regime_aware"][["dataset", "seed", "model", "horizon", "metric", "value"]]
        .rename(columns={"value": "regime_aware_value"})
    )
    reg_raw = pd.merge(reg_raw, aware_ref, on=["dataset", "seed", "model", "horizon", "metric"], how="left")
    reg_raw["ratio_vs_regime_aware"] = reg_raw["value"] / reg_raw["regime_aware_value"]
    reg_raw = append_provenance(reg_raw, git_commit, config_hash)

    reg_sum = (
        reg_raw.groupby(["dataset", "regime_mode", "n_scaler_regimes", "model", "horizon", "metric"], as_index=False)
        .agg(
            n_seeds=("seed", "nunique"),
            value_mean=("value", "mean"),
            value_std=("value", "std"),
            ratio_vs_regime_aware_mean=("ratio_vs_regime_aware", "mean"),
            ratio_vs_regime_aware_std=("ratio_vs_regime_aware", "std"),
            fit_time_sec_mean=("fit_time_sec", "mean"),
        )
    )
    reg_sum["value_std"] = reg_sum["value_std"].fillna(0.0)
    reg_sum["ratio_vs_regime_aware_std"] = reg_sum["ratio_vs_regime_aware_std"].fillna(0.0)
    reg_sum = append_provenance(reg_sum, git_commit, config_hash)

    p_sub_raw = results_dir / "exp5_subsets_raw.csv"
    p_sub_sum = results_dir / "exp5_subsets_summary.csv"
    p_reg_raw = results_dir / "exp5_regime_ablation_raw.csv"
    p_reg_sum = results_dir / "exp5_regime_ablation_summary.csv"
    sub_raw.to_csv(p_sub_raw, index=False)
    sub_sum.to_csv(p_sub_sum, index=False)
    reg_raw.to_csv(p_reg_raw, index=False)
    reg_sum.to_csv(p_reg_sum, index=False)

    fig_path = plot_exp5(sub_sum, reg_sum, fig_dir / "exp5_subsets_and_regimes.png")
    elapsed = float(time.perf_counter() - t0)
    LOGGER.info("Exp 5 (Stage 7C) finished in %.2fs -> %s", elapsed, p_sub_sum)
    return {
        "subsets_raw_csv": p_sub_raw,
        "subsets_summary_csv": p_sub_sum,
        "regime_raw_csv": p_reg_raw,
        "regime_summary_csv": p_reg_sum,
        "figure": fig_path,
        "runtime_sec": elapsed,
    }


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
    parser = argparse.ArgumentParser(description="Run Stage 7C Experiment 5.")
    parser.add_argument("--quick", action="store_true", help="Run 1 seed smoke run.")
    args = parser.parse_args()
    out = run_exp5(quick=args.quick)
    print(f"Exp 5 complete in {out['runtime_sec']:.2f}s | {out['subsets_summary_csv']}")


if __name__ == "__main__":
    main()
