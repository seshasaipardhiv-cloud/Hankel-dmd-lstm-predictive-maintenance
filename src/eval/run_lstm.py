"""Stage 5 runner: budget check, 3-seed val tuning, 5-seed eval, curves, and plots."""

from __future__ import annotations

import argparse
import logging
import time
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml

from src.data.unified import load_unified_cmapss
from src.data.windows import LazyWindowStore
from src.eval.harness import run_evaluation
from src.eval.timing import track_timing_and_memory
from src.models.lstm import LSTMForecaster, StreamedWindowIterable
from src.utils.config import get_project_root, load_config, resolve_path

LOGGER = logging.getLogger("hankel_vs_lstm")


def _extract_val_metrics(summary_df: pd.DataFrame, max_h: int) -> tuple[float, float, float]:
    h1 = float(summary_df[(summary_df["metric"] == "rmse") & (summary_df["horizon"] == 1)]["value"].iloc[0])
    h20 = float(summary_df[(summary_df["metric"] == "rmse") & (summary_df["horizon"] == max_h)]["value"].iloc[0])
    c20 = float(summary_df[(summary_df["metric"] == "rmse_cum") & (summary_df["horizon"] == max_h)]["value"].iloc[0])
    return h1, h20, c20


def _make_streams(
    store: LazyWindowStore,
    horizon: int,
    stride_train: int,
    seed: int,
    chunk_size: int = 16384,
) -> tuple[StreamedWindowIterable, list[tuple[np.ndarray, np.ndarray, np.ndarray]]]:
    """Create shuffled lazy train stream and fixed validation chunks (never mixed)."""
    train_stream = StreamedWindowIterable(
        store=store,
        split="train",
        horizon=horizon,
        stride=stride_train,
        shuffle=True,
        seed=seed,
        chunk_size=chunk_size,
    )
    val_chunks = list(
        store.iter_arrays(
            split="val",
            horizon=horizon,
            stride=1,
            shuffle=False,
            chunk_size=chunk_size,
        )
    )
    return train_stream, val_chunks


def _run_single_lstm_fit(
    store: LazyWindowStore,
    seed: int,
    hidden_size: int,
    dropout: float,
    learning_rate: float,
    lstm_cfg: dict[str, Any],
    max_h: int,
    stride_train: int,
    checkpoint_path: Path | None = None,
    name: str = "lstm",
    eval_per_dataset: bool = True,
) -> tuple[LSTMForecaster, pd.DataFrame, pd.DataFrame]:
    """Fit one LSTM configuration using lazy train stream + val early stopping, then evaluate on val."""
    train_stream, val_chunks = _make_streams(
        store=store,
        horizon=max_h,
        stride_train=stride_train,
        seed=seed,
    )
    model = LSTMForecaster(
        hidden_size=int(hidden_size),
        dropout=float(dropout),
        learning_rate=float(learning_rate),
        max_horizon=int(max_h),
        n_input_features=store.n_input_features,
        n_target_features=store.n_sensor_features,
        batch_size=int(lstm_cfg.get("batch_size", 512)),
        eval_batch_size=int(lstm_cfg.get("eval_batch_size", 2048)),
        max_epochs=int(lstm_cfg.get("max_epochs", 40)),
        patience=int(lstm_cfg.get("patience", 6)),
        grad_clip_norm=float(lstm_cfg.get("grad_clip_norm", 1.0)),
        min_delta=float(lstm_cfg.get("min_delta", 1e-5)),
        epoch_budget_sec=float(lstm_cfg.get("epoch_budget_sec", 600.0)),
        seed=int(seed),
        checkpoint_path=checkpoint_path,
        stride_train=int(stride_train),
        deterministic=True,
        name=name,
    )
    import psutil
    import torch

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    rss_before = psutil.Process().memory_info().rss
    model.fit(train_stream, val_chunks)
    rss_after = psutil.Process().memory_info().rss
    cuda_peak_mb = (
        float(torch.cuda.max_memory_allocated() / (1024.0 * 1024.0))
        if torch.cuda.is_available()
        else 0.0
    )
    model.fit_peak_memory_mb = max(
        cuda_peak_mb,
        float(max(0, rss_after - rss_before) / (1024.0 * 1024.0)),
    )

    sum_uni, pe_uni = run_evaluation(
        model=model,
        split="val",
        seed=seed,
        scope="unified",
        store=store,
        group_by=(),
    )
    if not eval_per_dataset:
        return model, sum_uni, pe_uni
    sum_ds, _ = run_evaluation(
        model=model,
        split="val",
        seed=seed,
        scope="unified",
        store=store,
        group_by=("dataset",),
    )
    return model, pd.concat([sum_uni, sum_ds], ignore_index=True), pe_uni


def verify_epoch_compute_budget(
    store_seed0: LazyWindowStore,
    lstm_cfg: dict[str, Any],
    max_h: int,
    base_stride_train: int = 1,
) -> tuple[int, float]:
    """Measure one epoch of max grid hidden_size; raise stride_train only if budget exceeded."""
    budget_sec = float(lstm_cfg.get("epoch_budget_sec", 600.0))
    ref = lstm_cfg["reference"]
    max_hidden = max(int(x) for x in lstm_cfg["grid"]["hidden_size"])
    probe_stride = int(base_stride_train)

    for candidate_stride in (probe_stride, 2, 3):
        if candidate_stride < probe_stride:
            continue
        train_stream, val_chunks = _make_streams(
            store=store_seed0,
            horizon=max_h,
            stride_train=candidate_stride,
            seed=0,
        )
        probe = LSTMForecaster(
            hidden_size=max_hidden,
            dropout=float(ref["dropout"]),
            learning_rate=float(ref["learning_rate"]),
            max_horizon=max_h,
            n_input_features=store_seed0.n_input_features,
            n_target_features=store_seed0.n_sensor_features,
            batch_size=int(lstm_cfg.get("batch_size", 512)),
            eval_batch_size=int(lstm_cfg.get("eval_batch_size", 2048)),
            max_epochs=1,
            patience=1,
            epoch_budget_sec=budget_sec,
            seed=0,
            stride_train=candidate_stride,
        )
        probe.fit(train_stream, val_chunks)
        ep_sec = float(probe.history_[0]["epoch_time_sec"])
        LOGGER.info(
            "Budget check (stride_train=%d, hidden=%d): epoch 1 = %.2fs (budget=%.1fs)",
            candidate_stride,
            max_hidden,
            ep_sec,
            budget_sec,
        )
        if ep_sec <= budget_sec:
            return candidate_stride, ep_sec
        LOGGER.warning(
            "Epoch time %.2fs exceeded budget %.1fs at stride_train=%d; escalating stride.",
            ep_sec,
            budget_sec,
            candidate_stride,
        )

    return 3, ep_sec


def tune_lstm_on_val(
    config_path: str | Path | None = None,
    unified_df: pd.DataFrame | None = None,
    stride_train: int | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Run 3-seed validation grid search over hidden_size, learning_rate, and dropout."""
    cfg = load_config(config_path)
    root = Path(cfg.get("_project_root", get_project_root()))
    lstm_cfg = cfg["lstm"]
    max_h = int(cfg["windowing"]["max_horizon"])
    base_stride = int(cfg["windowing"].get("stride_train", 1))
    seeds = [int(s) for s in lstm_cfg.get("tuning_seeds", [0, 1, 2])]
    ref_cfg = lstm_cfg["reference"]
    grid = lstm_cfg["grid"]

    df = unified_df if unified_df is not None else load_unified_cmapss(config_path)
    stores = {seed: LazyWindowStore(seed=seed, sensor_set="default", config_path=config_path, unified_df=df) for seed in seeds}

    if stride_train is None:
        chosen_stride, probe_ep_sec = verify_epoch_compute_budget(
            store_seed0=stores[seeds[0]],
            lstm_cfg=lstm_cfg,
            max_h=max_h,
            base_stride_train=base_stride,
        )
    else:
        chosen_stride = int(stride_train)
        probe_ep_sec = float("nan")

    rows: list[dict[str, Any]] = []
    ckpt_dir = resolve_path(cfg, "checkpoints_dir") / "tuning"
    hidden_vals = [int(x) for x in grid["hidden_size"]]
    lr_vals = [float(x) for x in grid["learning_rate"]]
    drop_vals = [float(x) for x in grid["dropout"]]
    total_runs = len(hidden_vals) * len(lr_vals) * len(drop_vals) * len(seeds)
    run_idx = 0

    for h_size in hidden_vals:
        for lr in lr_vals:
            for drop in drop_vals:
                is_ref = (
                    int(h_size) == int(ref_cfg["hidden_size"])
                    and abs(float(lr) - float(ref_cfg["learning_rate"])) < 1e-12
                    and abs(float(drop) - float(ref_cfg["dropout"])) < 1e-12
                )
                for seed in seeds:
                    run_idx += 1
                    tag = f"h{h_size}_lr{lr:.0e}_d{int(round(drop * 10))}_s{seed}"
                    model, sum_df, _ = _run_single_lstm_fit(
                        store=stores[seed],
                        seed=seed,
                        hidden_size=h_size,
                        dropout=drop,
                        learning_rate=lr,
                        lstm_cfg=lstm_cfg,
                        max_h=max_h,
                        stride_train=chosen_stride,
                        checkpoint_path=ckpt_dir / f"lstm_{tag}.pt",
                        name="lstm_tune",
                        eval_per_dataset=False,
                    )
                    uni_df = sum_df[sum_df["dataset"] == "unified"]
                    h1, h20, c20 = _extract_val_metrics(uni_df, max_h)
                    LOGGER.info(
                        "[Tune %02d/%02d] %s | ep=%d (best=%d) | cum20=%.5f | %.2fs/ep",
                        run_idx,
                        total_runs,
                        tag,
                        model.epochs_run_,
                        model.best_epoch_,
                        c20,
                        model.mean_epoch_time_sec_,
                    )
                    rows.append(
                        {
                            "seed": seed,
                            "hidden_size": h_size,
                            "learning_rate": lr,
                            "dropout": drop,
                            "is_reference": bool(is_ref),
                            "stride_train": chosen_stride,
                            "epochs_run": model.epochs_run_,
                            "best_epoch": model.best_epoch_,
                            "best_val_mse": model.best_val_loss_,
                            "val_rmse_h1": h1,
                            "val_rmse_h20": h20,
                            "val_rmse_cum20": c20,
                            "mean_epoch_time_sec": model.mean_epoch_time_sec_,
                            "fit_time_sec": model.fit_time_sec,
                            "n_trainable_params": model.n_trainable_params(),
                            "device": str(model.device),
                        }
                    )

    tuning_df = pd.DataFrame(rows)
    agg = (
        tuning_df.groupby(["hidden_size", "learning_rate", "dropout", "is_reference"], as_index=False)
        .agg(
            mean_cum20=("val_rmse_cum20", "mean"),
            std_cum20=("val_rmse_cum20", "std"),
            mean_h1=("val_rmse_h1", "mean"),
            mean_h20=("val_rmse_h20", "mean"),
            mean_epochs=("epochs_run", "mean"),
            mean_best_epoch=("best_epoch", "mean"),
            mean_epoch_sec=("mean_epoch_time_sec", "mean"),
            n_params=("n_trainable_params", "first"),
        )
        .sort_values("mean_cum20")
        .reset_index(drop=True)
    )

    winner = agg.iloc[0]
    ref_row = agg[agg["is_reference"]].iloc[0]

    per_seed_winners = (
        tuning_df.sort_values("val_rmse_cum20")
        .groupby("seed", as_index=False)
        .first()[["seed", "hidden_size", "learning_rate", "dropout", "val_rmse_cum20"]]
        .to_dict(orient="records")
    )

    best_payload: dict[str, Any] = {
        "tuning_criterion": "mean_val_rmse_cum20_engine_equal",
        "tuning_seeds": seeds,
        "stride_train": int(chosen_stride),
        "epoch_budget_sec": float(lstm_cfg.get("epoch_budget_sec", 600.0)),
        "budget_probe_epoch_sec": None if np.isnan(probe_ep_sec) else float(probe_ep_sec),
        "best": {
            "hidden_size": int(winner["hidden_size"]),
            "learning_rate": float(winner["learning_rate"]),
            "dropout": float(winner["dropout"]),
            "is_reference": bool(winner["is_reference"]),
            "mean_val_rmse_cum20": float(winner["mean_cum20"]),
            "std_val_rmse_cum20": float(winner["std_cum20"]),
            "mean_val_rmse_h1": float(winner["mean_h1"]),
            "mean_val_rmse_h20": float(winner["mean_h20"]),
            "n_trainable_params": int(winner["n_params"]),
        },
        "reference": {
            "hidden_size": int(ref_row["hidden_size"]),
            "learning_rate": float(ref_row["learning_rate"]),
            "dropout": float(ref_row["dropout"]),
            "mean_val_rmse_cum20": float(ref_row["mean_cum20"]),
            "std_val_rmse_cum20": float(ref_row["std_cum20"]),
            "mean_val_rmse_h1": float(ref_row["mean_h1"]),
            "mean_val_rmse_h20": float(ref_row["mean_h20"]),
            "n_trainable_params": int(ref_row["n_params"]),
        },
        "improved_over_reference": bool(float(winner["mean_cum20"]) < float(ref_row["mean_cum20"])),
        "improvement_vs_reference": float(ref_row["mean_cum20"] - winner["mean_cum20"]),
        "per_seed_winners": per_seed_winners,
        "training_params": {
            "batch_size": int(lstm_cfg.get("batch_size", 512)),
            "eval_batch_size": int(lstm_cfg.get("eval_batch_size", 2048)),
            "max_epochs": int(lstm_cfg.get("max_epochs", 40)),
            "patience": int(lstm_cfg.get("patience", 6)),
            "grad_clip_norm": float(lstm_cfg.get("grad_clip_norm", 1.0)),
            "min_delta": float(lstm_cfg.get("min_delta", 1e-5)),
        },
    }
    return tuning_df, best_payload


def plot_lstm_loss_curves(
    curves_by_seed: dict[int, pd.DataFrame],
    out_path: Path,
) -> Path:
    """Plot train vs validation MSE loss curves (Seed 0 detailed + all 5 seeds)."""
    plt.rcParams.update({
        "figure.dpi": 130,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "font.size": 10,
    })
    fig, (ax0, ax_all) = plt.subplots(1, 2, figsize=(13.5, 4.8))

    # Left: Seed 0 detailed train vs val MSE curve
    c0 = curves_by_seed[0]
    ax0.plot(c0["epoch"], c0["train_mse"], marker="o", markersize=3.2, linewidth=1.9, color="#2b6cb0", label="Train MSE")
    ax0.plot(c0["epoch"], c0["val_mse"], marker="s", markersize=3.2, linewidth=1.9, color="#dd6b20", label="Val MSE")
    best_row = c0[c0["is_best"]].iloc[-1]
    ax0.axvline(best_row["epoch"], color="#2f855a", linestyle="--", linewidth=1.3, label=f"Best Epoch ({int(best_row['epoch'])})")
    ax0.scatter([best_row["epoch"]], [best_row["val_mse"]], color="#2f855a", s=70, zorder=5)
    ax0.set_title("Seed 0: Train vs Validation MSE Curves", fontweight="bold")
    ax0.set_xlabel("Epoch")
    ax0.set_ylabel("Normalized MSE")
    ax0.grid(alpha=0.25)
    ax0.legend(frameon=False)

    # Right: All 5 seeds val MSE vs train MSE
    palette = ["#2b6cb0", "#dd6b20", "#2f855a", "#805ad5", "#e53e3e"]
    for idx, seed in enumerate(sorted(curves_by_seed.keys())):
        cdf = curves_by_seed[seed]
        col = palette[idx % len(palette)]
        ax_all.plot(cdf["epoch"], cdf["train_mse"], linestyle="--", alpha=0.65, linewidth=1.3, color=col, label=f"Seed {seed} train")
        ax_all.plot(cdf["epoch"], cdf["val_mse"], linestyle="-", linewidth=1.8, color=col, label=f"Seed {seed} val")

    ax_all.set_title("Tuned LSTM Learning Curves Across 5 Seeds", fontweight="bold")
    ax_all.set_xlabel("Epoch")
    ax_all.set_ylabel("Normalized MSE")
    ax_all.grid(alpha=0.25)
    ax_all.legend(frameon=False, fontsize=7.6, ncol=2)

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def plot_all_models_horizon(
    baselines_df: pd.DataFrame,
    dmd_df: pd.DataFrame,
    lstm_df: pd.DataFrame,
    out_path: Path,
) -> Path:
    """Plot RMSE vs horizon for all 5 models (unified + FD001..FD004)."""
    plt.rcParams.update({
        "figure.dpi": 130,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "font.size": 10,
    })

    combined = pd.concat([baselines_df, dmd_df, lstm_df], ignore_index=True)
    rmse_df = combined[(combined["metric"] == "rmse") & (combined["sensor"] == "mean")].copy()

    global_name = next(m for m in dmd_df["model"].unique() if str(m).startswith("hankel_dmd_global"))
    styles = [
        ("persistence", "Persistence", "#718096", ":"),
        ("linear_trend", "LinearTrend (k=30)", "#d69e2e", "--"),
        ("hankel_dmd_local", "Hankel-DMD (Local)", "#2b6cb0", "-."),
        (global_name, "Hankel-DMD (Global)", "#2f855a", "-"),
        ("lstm", "LSTM (Tuned)", "#c53030", "-"),
    ]

    panels = ["unified", "FD001", "FD002", "FD003", "FD004"]
    fig, axes = plt.subplots(2, 3, figsize=(15.5, 8.8), sharex=True)
    axes_flat = axes.ravel()

    for idx, panel_ds in enumerate(panels):
        ax = axes_flat[idx]
        sub = rmse_df[rmse_df["dataset"] == panel_ds]
        for m_key, m_label, color, ls in styles:
            m_sub = sub[sub["model"] == m_key]
            stats = m_sub.groupby("horizon")["value"].agg(["mean", "std"]).reset_index().sort_values("horizon")
            h = stats["horizon"].to_numpy()
            mu = stats["mean"].to_numpy()
            sd = stats["std"].fillna(0.0).to_numpy()
            ax.plot(h, mu, marker="o", markersize=2.8, linestyle=ls, linewidth=1.9, color=color, label=m_label)
            ax.fill_between(h, mu - sd, mu + sd, color=color, alpha=0.12)

        title = "Unified (All 4 Subsets)" if panel_ds == "unified" else panel_ds
        ax.set_title(title, fontweight="bold")
        ax.set_xlabel("Forecast horizon h (cycles)")
        ax.set_ylabel("Engine-equal RMSE (norm)")
        ax.set_xticks([1, 5, 10, 15, 20])
        ax.grid(alpha=0.25)
        if idx == 0:
            ax.legend(frameon=False, fontsize=8.3, loc="upper left")

    axes_flat[5].axis("off")
    fig.suptitle("Stage 5: All Five Models on Validation Splits (Mean ± 1 SD across 5 Seeds)", y=0.992, fontsize=13, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.965])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def evaluate_best_lstm_5seeds(
    best_cfg: dict[str, Any],
    config_path: str | Path | None = None,
    unified_df: pd.DataFrame | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[int, pd.DataFrame], pd.DataFrame]:
    """Train & evaluate best LSTM across all 5 expanded seeds and save artifacts."""
    cfg = load_config(config_path)
    root = Path(cfg.get("_project_root", get_project_root()))
    results_dir = root / "results"
    figures_dir = resolve_path(cfg, "figures_dir")
    ckpt_dir = resolve_path(cfg, "checkpoints_dir") / "final"
    lstm_cfg = dict(cfg["lstm"])
    lstm_cfg.update(best_cfg.get("training_params", {}))

    df = unified_df if unified_df is not None else load_unified_cmapss(config_path)
    seeds = [int(s) for s in cfg["expanded_split_seeds"]]
    max_h = int(cfg["windowing"]["max_horizon"])
    stride_train = int(best_cfg["stride_train"])
    hp = best_cfg["best"]

    summary_parts: list[pd.DataFrame] = []
    pe_parts: list[pd.DataFrame] = []
    curves_by_seed: dict[int, pd.DataFrame] = {}
    run_meta_rows: list[dict[str, Any]] = []

    for seed in seeds:
        store = LazyWindowStore(seed=seed, sensor_set="default", config_path=config_path, unified_df=df)
        model, sum_df, pe_df = _run_single_lstm_fit(
            store=store,
            seed=seed,
            hidden_size=int(hp["hidden_size"]),
            dropout=float(hp["dropout"]),
            learning_rate=float(hp["learning_rate"]),
            lstm_cfg=lstm_cfg,
            max_h=max_h,
            stride_train=stride_train,
            checkpoint_path=ckpt_dir / f"lstm_best_seed{seed}.pt",
            name="lstm",
        )
        curve_path = model.save_loss_curve(results_dir / f"lstm_curves_seed{seed}.csv")
        curves_by_seed[seed] = pd.read_csv(curve_path)
        summary_parts.append(sum_df)
        pe_parts.append(pe_df)

        run_meta_rows.append(
            {
                "seed": seed,
                "epochs_run": model.epochs_run_,
                "best_epoch": model.best_epoch_,
                "best_val_mse": model.best_val_loss_,
                "final_train_mse": float(curves_by_seed[seed]["train_mse"].iloc[-1]),
                "final_val_mse": float(curves_by_seed[seed]["val_mse"].iloc[-1]),
                "mean_epoch_time_sec": model.mean_epoch_time_sec_,
                "fit_time_sec": model.fit_time_sec,
                "predict_time_per_1k_sec": float(sum_df["predict_time_per_1k_sec"].iloc[0]),
                "n_trainable_params": model.n_trainable_params(),
                "stride_train": stride_train,
                "device": str(model.device),
            }
        )

    lstm_val_df = pd.concat(summary_parts, ignore_index=True)
    lstm_pe_df = pd.concat(pe_parts, ignore_index=True)
    run_meta_df = pd.DataFrame(run_meta_rows)

    lstm_val_df.to_csv(results_dir / "lstm_val.csv", index=False)
    lstm_pe_df.to_csv(results_dir / "lstm_val_per_engine.csv", index=False)
    run_meta_df.to_csv(results_dir / "lstm_run_summary.csv", index=False)

    plot_lstm_loss_curves(curves_by_seed, figures_dir / "lstm_loss_curves.png")
    baselines_df = pd.read_csv(results_dir / "baselines_val.csv")
    dmd_df = pd.read_csv(results_dir / "dmd_val.csv")
    plot_all_models_horizon(baselines_df, dmd_df, lstm_val_df, figures_dir / "val_horizon_all_models.png")

    # Sanity checks table: LSTM vs Persistence at h=1 and h=20, overall & per dataset
    comb = pd.concat([baselines_df, dmd_df, lstm_val_df], ignore_index=True)
    rmse_sub = comb[(comb["metric"] == "rmse") & (comb["sensor"] == "mean") & (comb["horizon"].isin([1, max_h]))]
    sanity_rows: list[dict[str, Any]] = []
    for ds in ["unified", "FD001", "FD002", "FD003", "FD004"]:
        for h in (1, max_h):
            pers_vals = rmse_sub[(rmse_sub["dataset"] == ds) & (rmse_sub["model"] == "persistence") & (rmse_sub["horizon"] == h)]["value"]
            lstm_vals = rmse_sub[(rmse_sub["dataset"] == ds) & (rmse_sub["model"] == "lstm") & (rmse_sub["horizon"] == h)]["value"]
            p_mu = float(pers_vals.mean())
            l_mu = float(lstm_vals.mean())
            sanity_rows.append(
                {
                    "dataset": ds,
                    "horizon": int(h),
                    "persistence_rmse_mean": p_mu,
                    "lstm_rmse_mean": l_mu,
                    "lstm_rmse_std": float(lstm_vals.std(ddof=1)),
                    "delta_vs_persistence": l_mu - p_mu,
                    "pct_vs_persistence": (l_mu - p_mu) / p_mu * 100.0,
                    "beats_persistence": bool(l_mu < p_mu),
                }
            )
    pd.DataFrame(sanity_rows).to_csv(results_dir / "lstm_sanity_checks.csv", index=False)

    return lstm_val_df, lstm_pe_df, curves_by_seed, run_meta_df


def run_pilot_seed0(config_path: str | Path | None = None) -> None:
    """Quick 1-seed pilot on reference config to verify epoch speed, convergence, and sanity vs persistence."""
    cfg = load_config(config_path)
    root = Path(cfg.get("_project_root", get_project_root()))
    lstm_cfg = cfg["lstm"]
    ref = lstm_cfg["reference"]
    max_h = int(cfg["windowing"]["max_horizon"])

    df = load_unified_cmapss(config_path)
    store = LazyWindowStore(seed=0, sensor_set="default", config_path=config_path, unified_df=df)

    t0 = time.perf_counter()
    train_stream, val_chunks = _make_streams(store, horizon=max_h, stride_train=1, seed=0)
    n_train = sum(xb.shape[0] for xb, _, _ in train_stream)
    train_stream._iter_count = 0
    stream_sec = time.perf_counter() - t0
    print(f"Pilot Seed 0 | Lazy train stream (stride=1): {n_train} windows built in {stream_sec:.2f}s")

    model, sum_df, _ = _run_single_lstm_fit(
        store=store,
        seed=0,
        hidden_size=int(ref["hidden_size"]),
        dropout=float(ref["dropout"]),
        learning_rate=float(ref["learning_rate"]),
        lstm_cfg=lstm_cfg,
        max_h=max_h,
        stride_train=1,
        checkpoint_path=root / "checkpoints" / "pilot_ref_seed0.pt",
        name="lstm_pilot",
    )
    uni = sum_df[sum_df["dataset"] == "unified"]
    h1, h20, c20 = _extract_val_metrics(uni, max_h)
    print(
        f"Pilot Reference (h={ref['hidden_size']}, drop={ref['dropout']}, lr={ref['learning_rate']}): "
        f"epochs={model.epochs_run_}, best_epoch={model.best_epoch_}, mean_ep={model.mean_epoch_time_sec_:.2f}s, "
        f"val_h1={h1:.4f}, val_h20={h20:.4f}, val_cum20={c20:.4f}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 5 LSTM tuning and evaluation.")
    parser.add_argument("--mode", choices=["pilot", "tune", "eval", "all"], default="all")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
    cfg = load_config()
    root = Path(cfg.get("_project_root", get_project_root()))
    results_dir = root / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    best_cfg_path = root / "configs" / "lstm_best.yaml"

    if args.mode == "pilot":
        run_pilot_seed0()
        return

    df = load_unified_cmapss()

    if args.mode in ("tune", "all"):
        tuning_df, best_payload = tune_lstm_on_val(unified_df=df)
        tuning_df.to_csv(results_dir / "lstm_tuning_val.csv", index=False)
        with best_cfg_path.open("w", encoding="utf-8") as handle:
            yaml.safe_dump(best_payload, handle, sort_keys=False)

    if args.mode in ("eval", "all"):
        best_cfg = yaml.safe_load(best_cfg_path.read_text(encoding="utf-8"))
        evaluate_best_lstm_5seeds(best_cfg=best_cfg, unified_df=df)


if __name__ == "__main__":
    main()
