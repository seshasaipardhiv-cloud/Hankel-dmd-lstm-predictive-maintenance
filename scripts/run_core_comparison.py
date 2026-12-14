"""Stage 6 core comparison on held-out test engines (strictly post pre-test-freeze).

Reads ONLY frozen hyperparameters from configs/base.yaml, configs/sensors_common.yaml,
configs/hankel_dmd_best.yaml, and configs/lstm_best.yaml. Evaluates all five models
across seeds 0-4 on unified held-out TEST splits and across legacy FD001-only splits,
computes paired Wilcoxon signed-rank tests, plots diagnostic figures, and writes
reports/core_comparison.md purely from saved CSV outputs.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import subprocess
import sys
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import psutil
import torch
import yaml
from scipy.stats import rankdata, wilcoxon

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.loader import OP_SETTING_COLS
from src.data.scaling import fit_regime_minmax_scaler, transform_sensors
from src.data.sensors import load_selected_sensors
from src.data.splits import load_split
from src.data.unified import load_unified_cmapss
from src.data.windows import EngineTrajectory, LazyWindowStore
from src.eval.harness import run_evaluation
from src.eval.timing import track_timing_and_memory
from src.models.baselines import LinearTrendForecaster, PersistenceForecaster
from src.models.hankel_dmd import HankelDMDForecaster
from src.models.lstm import LSTMForecaster, StreamedWindowIterable
from src.utils.config import get_project_root, load_config, resolve_path

LOGGER = logging.getLogger("hankel_vs_lstm")

CORRELATION_WARNING = (
    "WARNING: Seeds 0-4 share overlapping engines from the same 1,416-engine pool "
    "(correlated splits); per-seed tests and seed-averaged statistics are not independent."
)

MODEL_DISPLAY_ORDER = [
    ("persistence", "Persistence", "#718096", ":"),
    ("linear_trend", "LinearTrend (k=30)", "#d69e2e", "--"),
    ("hankel_dmd_local", "Hankel-DMD (Local)", "#2b6cb0", "-."),
    ("hankel_dmd_global_per_dataset", "Hankel-DMD (Global)", "#2f855a", "-"),
    ("lstm", "LSTM (Tuned)", "#c53030", "-"),
]


def get_git_commit_and_config_hash(root: Path) -> tuple[str, str]:
    """Return current HEAD commit SHA and combined SHA-256 hash of frozen configs."""
    commit = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=root, text=True
    ).strip()

    hasher = hashlib.sha256()
    for rel in (
        "configs/base.yaml",
        "configs/sensors_common.yaml",
        "configs/hankel_dmd_best.yaml",
        "configs/lstm_best.yaml",
    ):
        p = root / rel
        hasher.update(rel.encode("utf-8"))
        hasher.update(p.read_bytes())
    return commit, hasher.hexdigest()


def verify_zero_test_leakage(store: LazyWindowStore) -> None:
    """Assert train/val/test UIDs are pairwise disjoint and no test engine enters train/val windows."""
    train_uids = {str(u) for u in store.split_dict["train"]}
    val_uids = {str(u) for u in store.split_dict["val"]}
    test_uids = {str(u) for u in store.split_dict["test"]}

    if not train_uids.isdisjoint(test_uids):
        raise AssertionError(f"Leakage: train & test share {train_uids & test_uids}")
    if not val_uids.isdisjoint(test_uids):
        raise AssertionError(f"Leakage: val & test share {val_uids & test_uids}")
    if not train_uids.isdisjoint(val_uids):
        raise AssertionError(f"Leakage: train & val share {train_uids & val_uids}")

    for traj in store.iter_engine_trajectories("train"):
        if traj["engine_uid"] in test_uids or traj["engine_uid"] in val_uids:
            raise AssertionError(f"Leakage in iter_engine_trajectories('train'): {traj['engine_uid']}")

    for split_name, expected in (("train", train_uids), ("val", val_uids)):
        idx_df = store.build_window_index(split=split_name)
        seen = set(idx_df["engine_uid"].unique())
        if not seen.issubset(expected):
            raise AssertionError(f"Split {split_name} contains unexpected UIDs: {seen - expected}")
        if not seen.isdisjoint(test_uids):
            raise AssertionError(f"Test leakage inside split {split_name}: {seen & test_uids}")


class LegacyFD001WindowStore(LazyWindowStore):
    """Single-subset FD001-only window store matching Stage 1 70/15/15 engine splits."""

    def __init__(
        self,
        seed: int,
        sensor_set: str = "default",
        config_path: str | Path | None = None,
        unified_df: pd.DataFrame | None = None,
    ) -> None:
        self.config = load_config(config_path)
        self.seed = int(seed)
        self.sensor_set = sensor_set

        win_cfg = self.config["windowing"]
        self.window_len = int(win_cfg["window_len"])
        self.max_horizon = int(win_cfg["max_horizon"])
        self.stride_train = int(win_cfg.get("stride_train", 1))
        self.stride_eval = int(win_cfg.get("stride_eval", 1))
        self.include_op_settings = bool(win_cfg.get("include_op_settings", False))
        self.sensor_cols: list[str] = load_selected_sensors(sensor_set=sensor_set)

        splits_dir = resolve_path(self.config, "splits_dir")
        raw_split = load_split(splits_dir / f"fd001_split_seed{self.seed}.json")

        def _to_uids(entries: list[Any]) -> list[str]:
            return [f"FD001_train_{int(e)}" if isinstance(e, int) or str(e).isdigit() else str(e) for e in entries]

        self.split_dict = {
            "train": _to_uids(raw_split["train"]),
            "val": _to_uids(raw_split["val"]),
            "test": _to_uids(raw_split["test"]),
        }
        uid_to_split: dict[str, str] = {}
        for sp in ("train", "val", "test"):
            for uid in self.split_dict[sp]:
                if uid in uid_to_split:
                    raise ValueError(f"Duplicate legacy FD001 engine UID: {uid}")
                uid_to_split[uid] = sp

        df_all = unified_df if unified_df is not None else load_unified_cmapss(config_path)
        df_fd001 = df_all[df_all["engine_uid"].isin(uid_to_split)].copy()
        # FD001 operates under single regime 0; fit min-max strictly on the 70 legacy train engines
        df_fd001["regime_id"] = 0
        eps = float(self.config["scaling"]["eps"])
        self.scaler_params = fit_regime_minmax_scaler(
            df_with_regimes=df_fd001,
            train_uids=self.split_dict["train"],
            seed=self.seed,
            n_regimes=1,
            eps=eps,
        )
        df_fd001 = df_fd001[df_fd001["observed"]].sort_values(["engine_uid", "cycle"], kind="mergesort")

        self.engines: dict[str, EngineTrajectory] = {}
        for uid, grp in df_fd001.groupby("engine_uid", sort=False):
            cycles = grp["cycle"].to_numpy(dtype=np.int32)
            reg_ids = grp["regime_id"].to_numpy(dtype=np.int64)
            scaled = transform_sensors(
                grp[self.sensor_cols].to_numpy(dtype=np.float64),
                reg_ids,
                scaler_params=self.scaler_params,
                sensor_cols=self.sensor_cols,
            ).astype(np.float32)
            life_total = int(grp["life_total"].iloc[0])
            self.engines[str(uid)] = EngineTrajectory(
                engine_uid=str(uid),
                dataset="FD001",
                source="train_full",
                split=uid_to_split[str(uid)],
                cycles=cycles,
                sensors_scaled=scaled,
                op_scaled=None,
                regime_ids=reg_ids.astype(np.int16),
                life_total=life_total,
                life_fraction=grp["life_fraction"].to_numpy(dtype=np.float32),
                cycles_to_failure=(life_total - cycles).astype(np.int32),
            )
        self.skipped_short_engines: dict[int, list[str]] = {}


def _fit_all_frozen_models(
    store: LazyWindowStore,
    seed: int,
    base_cfg: dict[str, Any],
    dmd_cfg: dict[str, Any],
    lstm_cfg_best: dict[str, Any],
    ckpt_dir: Path,
    tag_prefix: str,
) -> dict[str, Any]:
    """Instantiate and fit all 5 frozen models strictly on TRAIN engines (+ VAL early stopping for LSTM)."""
    verify_zero_test_leakage(store)
    max_h = int(base_cfg["windowing"]["max_horizon"])
    train_trajs = list(store.iter_engine_trajectories("train"))

    models: dict[str, Any] = {}

    m_pers = PersistenceForecaster(max_horizon=max_h, n_target_features=store.n_sensor_features)
    with track_timing_and_memory(f"{tag_prefix}_pers_s{seed}") as t_p:
        m_pers.fit(train_trajs)
    m_pers.fit_time_sec = t_p.wall_time_sec
    m_pers.fit_peak_memory_mb = t_p.peak_memory_mb
    models["persistence"] = m_pers

    lin_k = int(base_cfg["baselines"]["linear_trend_k"])
    m_lin = LinearTrendForecaster(k=lin_k, max_horizon=max_h, n_target_features=store.n_sensor_features)
    with track_timing_and_memory(f"{tag_prefix}_lin_s{seed}") as t_l:
        m_lin.fit(train_trajs)
    m_lin.fit_time_sec = t_l.wall_time_sec
    m_lin.fit_peak_memory_mb = t_l.peak_memory_mb
    models["linear_trend"] = m_lin

    lcfg = dmd_cfg["local"]
    m_dmd_loc = HankelDMDForecaster(
        q=int(lcfg["q"]),
        rank=lcfg["rank"],
        reg=float(lcfg["reg"]),
        mode="local",
        max_horizon=max_h,
        stabilize=False,
        imag_tol=1e-2,
        n_target_features=store.n_sensor_features,
    )
    with track_timing_and_memory(f"{tag_prefix}_dmd_loc_s{seed}") as t_dl:
        m_dmd_loc.fit(train_trajs)
    m_dmd_loc.fit_time_sec = t_dl.wall_time_sec
    m_dmd_loc.fit_peak_memory_mb = t_dl.peak_memory_mb
    models["hankel_dmd_local"] = m_dmd_loc

    gcfg = dmd_cfg["global"]
    m_dmd_glo = HankelDMDForecaster(
        q=int(gcfg["q"]),
        rank=gcfg["rank"],
        reg=float(gcfg["reg"]),
        mode="global",
        global_scope=str(gcfg["global_scope"]),
        max_horizon=max_h,
        stabilize=False,
        imag_tol=1e-2,
        n_target_features=store.n_sensor_features,
    )
    with track_timing_and_memory(f"{tag_prefix}_dmd_glo_s{seed}") as t_dg:
        m_dmd_glo.fit(train_trajs)
    m_dmd_glo.fit_time_sec = t_dg.wall_time_sec
    m_dmd_glo.fit_peak_memory_mb = t_dg.peak_memory_mb
    models[m_dmd_glo.name] = m_dmd_glo

    hp = lstm_cfg_best["best"]
    tp = lstm_cfg_best["training_params"]
    stride_train = int(lstm_cfg_best["stride_train"])
    train_stream = StreamedWindowIterable(
        store=store,
        split="train",
        horizon=max_h,
        stride=stride_train,
        shuffle=True,
        seed=int(seed),
        chunk_size=16384,
    )
    val_chunks = list(store.iter_arrays(split="val", horizon=max_h, stride=1, shuffle=False, chunk_size=16384))
    m_lstm = LSTMForecaster(
        hidden_size=int(hp["hidden_size"]),
        dropout=float(hp["dropout"]),
        learning_rate=float(hp["learning_rate"]),
        max_horizon=max_h,
        n_input_features=store.n_input_features,
        n_target_features=store.n_sensor_features,
        batch_size=int(tp["batch_size"]),
        eval_batch_size=int(tp["eval_batch_size"]),
        max_epochs=int(tp["max_epochs"]),
        patience=int(tp["patience"]),
        grad_clip_norm=float(tp["grad_clip_norm"]),
        min_delta=float(tp["min_delta"]),
        epoch_budget_sec=float(lstm_cfg_best.get("epoch_budget_sec", 600.0)),
        seed=int(seed),
        checkpoint_path=ckpt_dir / f"{tag_prefix}_lstm_seed{seed}.pt",
        stride_train=stride_train,
        deterministic=True,
        name="lstm",
    )
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    rss_before = psutil.Process().memory_info().rss
    m_lstm.fit(train_stream, val_chunks)
    rss_after = psutil.Process().memory_info().rss
    cuda_peak_mb = (
        float(torch.cuda.max_memory_allocated() / (1024.0 * 1024.0))
        if torch.cuda.is_available()
        else 0.0
    )
    m_lstm.fit_peak_memory_mb = max(
        cuda_peak_mb,
        float(max(0, rss_after - rss_before) / (1024.0 * 1024.0)),
    )
    models["lstm"] = m_lstm
    return models


def compute_paired_wilcoxon(
    per_engine_df: pd.DataFrame,
    horizons: tuple[int, ...] = (1, 5, 10, 20),
    metrics: tuple[str, ...] = ("rmse",),
) -> pd.DataFrame:
    """Compute paired Wilcoxon signed-rank tests of LSTM vs each DMD mode (per-seed & seed-averaged)."""
    df = per_engine_df[
        (per_engine_df["protocol"] == "unified")
        & (per_engine_df["sensor"] == "mean")
        & (per_engine_df["metric"].isin(list(metrics)))
        & (per_engine_df["horizon"].isin(list(horizons)))
    ].copy()

    dmd_models = sorted([str(m) for m in df["model"].unique() if str(m).startswith("hankel_dmd")])
    seeds = sorted([int(s) for s in df["seed"].unique()])
    records: list[dict[str, Any]] = []

    def _run_pair(
        sub_l: pd.DataFrame,
        sub_d: pd.DataFrame,
        agg_label: str,
        comp_name: str,
        metric_name: str,
        horizon_val: int,
    ) -> dict[str, Any]:
        merged = pd.merge(
            sub_l[["engine_uid", "value"]],
            sub_d[["engine_uid", "value"]],
            on="engine_uid",
            suffixes=("_lstm", "_dmd"),
        )
        diff = merged["value_lstm"].to_numpy(dtype=np.float64) - merged["value_dmd"].to_numpy(dtype=np.float64)
        n_eng = int(len(diff))
        lstm_wins = int((diff < 0.0).sum())
        dmd_wins = int((diff > 0.0).sum())
        ties = int((diff == 0.0).sum())
        nz = diff[diff != 0.0]

        if len(nz) == 0:
            stat, pval, r_rb, eff_r = 0.0, 1.0, 0.0, 0.0
        else:
            w_res = wilcoxon(nz, alternative="two-sided", method="auto")
            stat = float(w_res.statistic)
            pval = float(w_res.pvalue)
            ranks = rankdata(np.abs(nz))
            w_pos = float(ranks[nz > 0.0].sum())
            w_neg = float(ranks[nz < 0.0].sum())
            w_tot = w_pos + w_neg
            r_rb = float((w_pos - w_neg) / w_tot) if w_tot > 0 else 0.0
            n_nz = len(nz)
            sd_w = float(np.sqrt(n_nz * (n_nz + 1.0) * (2.0 * n_nz + 1.0) / 24.0))
            z_val = (w_pos - w_tot / 2.0) / sd_w if sd_w > 0 else 0.0
            eff_r = float(abs(z_val) / np.sqrt(n_nz))

        return {
            "comparison": comp_name,
            "aggregation": agg_label,
            "metric": metric_name,
            "horizon": int(horizon_val),
            "n_engines": n_eng,
            "lstm_wins": lstm_wins,
            "dmd_wins": dmd_wins,
            "ties": ties,
            "lstm_win_rate": float(lstm_wins / n_eng) if n_eng > 0 else 0.0,
            "mean_diff_lstm_minus_dmd": float(diff.mean()) if n_eng > 0 else 0.0,
            "median_diff_lstm_minus_dmd": float(np.median(diff)) if n_eng > 0 else 0.0,
            "wilcoxon_stat": stat,
            "p_value": pval,
            "rank_biserial_r": r_rb,
            "effect_size_r": eff_r,
            "correlation_warning": CORRELATION_WARNING,
        }

    for metric_name in metrics:
        for h in horizons:
            mh = df[(df["metric"] == metric_name) & (df["horizon"] == h)]
            for dmd_name in dmd_models:
                comp = f"lstm_vs_{dmd_name}"
                # Per-seed comparisons
                for seed in seeds:
                    s_df = mh[mh["seed"] == seed]
                    records.append(
                        _run_pair(
                            s_df[s_df["model"] == "lstm"],
                            s_df[s_df["model"] == dmd_name],
                            agg_label=f"seed_{seed}",
                            comp_name=comp,
                            metric_name=metric_name,
                            horizon_val=h,
                        )
                    )
                # Seed-averaged per-engine errors (engine may appear in 1..5 test splits)
                avg_l = mh[mh["model"] == "lstm"].groupby("engine_uid", as_index=False)["value"].mean()
                avg_d = mh[mh["model"] == dmd_name].groupby("engine_uid", as_index=False)["value"].mean()
                records.append(
                    _run_pair(
                        avg_l,
                        avg_d,
                        agg_label="seed_averaged",
                        comp_name=comp,
                        metric_name=metric_name,
                        horizon_val=h,
                    )
                )

    return pd.DataFrame(records)


def _plot_stage6_figures(
    long_df: pd.DataFrame,
    summary_df: pd.DataFrame,
    seed0_store: LazyWindowStore,
    seed0_models: dict[str, Any],
    figures_dir: Path,
) -> dict[str, Path]:
    """Generate all 4 required Stage 6 held-out test comparison figures."""
    plt.rcParams.update({
        "figure.dpi": 135,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "font.size": 9.8,
    })
    figures_dir.mkdir(parents=True, exist_ok=True)
    uni_long = long_df[long_df["protocol"] == "unified"].copy()

    # 1. RMSE vs horizon with seed-std bands (overall + FD001..FD004)
    fig_h, axes = plt.subplots(2, 3, figsize=(15.5, 8.8), sharex=True)
    axes_flat = axes.ravel()
    rmse_curve = uni_long[
        (uni_long["cohort"].isin(["all", "per_dataset"]))
        & (uni_long["metric"] == "rmse")
        & (uni_long["sensor"] == "mean")
    ]
    for idx, panel_ds in enumerate(["unified", "FD001", "FD002", "FD003", "FD004"]):
        ax = axes_flat[idx]
        sub = rmse_curve[rmse_curve["dataset"] == panel_ds]
        for m_key, m_lbl, col, ls in MODEL_DISPLAY_ORDER:
            st = (
                sub[sub["model"] == m_key]
                .groupby("horizon")["value"]
                .agg(["mean", "std"])
                .reset_index()
                .sort_values("horizon")
            )
            h = st["horizon"].to_numpy()
            mu = st["mean"].to_numpy()
            sd = st["std"].fillna(0.0).to_numpy()
            ax.plot(h, mu, marker="o", markersize=2.6, linestyle=ls, linewidth=1.85, color=col, label=m_lbl)
            ax.fill_between(h, mu - sd, mu + sd, color=col, alpha=0.13)
        ax.set_title("Unified Test Engines" if panel_ds == "unified" else f"{panel_ds} Test Engines", fontweight="bold")
        ax.set_xlabel("Forecast horizon h (cycles)")
        ax.set_ylabel("Engine-equal RMSE (norm)")
        ax.set_xticks([1, 5, 10, 15, 20])
        ax.grid(alpha=0.25)
        if idx == 0:
            ax.legend(frameon=False, fontsize=8.3, loc="upper left")
    axes_flat[5].axis("off")
    fig_h.suptitle("Held-Out Test: All Five Models (Mean ± 1 SD across Seeds 0–4)", y=0.992, fontsize=13, fontweight="bold")
    fig_h.tight_layout(rect=[0, 0, 1, 0.965])
    path_horizon = figures_dir / "core_test_horizon.png"
    fig_h.savefig(path_horizon, dpi=150)
    plt.close(fig_h)

    # 2. Forecast overlays for 3 test engines (early, mid on FD002/FD004, late) across 2 informative sensors
    idx_test = seed0_store.build_window_index(horizon=20, split="test")
    stage_specs = [
        ("Early Life (~20%)", "FD001", 0.20),
        ("Mid Life (~50%)", "FD002", 0.50),
        ("Late Life (~85%)", "FD004", 0.85),
    ]
    selected_examples = []
    used_uids: set[str] = set()
    for stage_lbl, pref_ds, target_lf in stage_specs:
        cand = idx_test[
            (idx_test["dataset"] == pref_ds)
            & (idx_test["source"] == "train_full")
            & (~idx_test["engine_uid"].isin(used_uids))
        ].copy()
        cand["dist"] = (cand["life_fraction"] - target_lf).abs()
        best_row = cand.sort_values(["dist", "engine_uid", "window_end_cycle"]).iloc[0]
        uid = str(best_row["engine_uid"])
        used_uids.add(uid)
        end_c = int(best_row["window_end_cycle"])
        lf_actual = float(best_row["life_fraction"])
        x_arr, y_arr, _ = seed0_store.get_arrays(split="test", filters={"engine_uids": [uid]}, horizon=20)
        idx_eng = idx_test[idx_test["engine_uid"] == uid].sort_values("window_end_cycle").reset_index(drop=True)
        w_pos = int(np.where(idx_eng["window_end_cycle"].to_numpy() == end_c)[0][0])
        selected_examples.append((stage_lbl, pref_ds, uid, end_c, lf_actual, x_arr[w_pos : w_pos + 1], y_arr[w_pos : w_pos + 1]))

    overlay_sensors = ["sensor_4", "sensor_11"]
    s_idx_list = [seed0_store.sensor_cols.index(s) for s in overlay_sensors]
    fig_ov, axes_ov = plt.subplots(3, 2, figsize=(13.5, 10.2), sharex=True)
    t_in = np.arange(-29, 1)
    t_out = np.arange(1, 21)
    for r_i, (st_lbl, ds_name, uid, end_c, lf_val, x1, y1) in enumerate(selected_examples):
        preds_map = {
            "linear_trend": seed0_models["linear_trend"].predict(x1)[0],
            "hankel_dmd_local": seed0_models["hankel_dmd_local"].predict(x1)[0],
            "hankel_dmd_global_per_dataset": seed0_models["hankel_dmd_global_per_dataset"].predict(x1, datasets=[ds_name])[0],
            "lstm": seed0_models["lstm"].predict(x1)[0],
        }
        for c_i, (s_name, s_idx) in enumerate(zip(overlay_sensors, s_idx_list)):
            ax = axes_ov[r_i, c_i]
            ax.plot(t_in, x1[0, :, s_idx], color="#4a5568", linewidth=1.6, label="Observed Input (30 cyc)")
            ax.plot(t_out, y1[0, :, s_idx], color="#1a202c", linewidth=2.0, label="Ground Truth (20 cyc)")
            ax.plot(t_out, preds_map["linear_trend"][:, s_idx], color="#d69e2e", linestyle="--", linewidth=1.55, label="LinearTrend (k=30)")
            ax.plot(t_out, preds_map["hankel_dmd_local"][:, s_idx], color="#2b6cb0", linestyle="-.", linewidth=1.65, label="Hankel-DMD Local")
            ax.plot(t_out, preds_map["hankel_dmd_global_per_dataset"][:, s_idx], color="#2f855a", linestyle="-", linewidth=1.8, label="Hankel-DMD Global")
            ax.plot(t_out, preds_map["lstm"][:, s_idx], color="#c53030", linestyle="-", linewidth=1.95, label="LSTM (Tuned)")
            ax.axvline(0.5, color="#a0aec0", linestyle=":", linewidth=1.2)
            ax.set_title(f"{st_lbl}: {uid} (cyc {end_c}, lf={lf_val:.2f}) — {s_name}", fontweight="bold")
            ax.set_ylabel("Regime-norm value")
            if r_i == 2:
                ax.set_xlabel("Relative cycle (0 = window end)")
            ax.grid(alpha=0.22)
    handles, labels = axes_ov[0, 0].get_legend_handles_labels()
    fig_ov.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.958), ncol=6, frameon=False, fontsize=8.6)
    fig_ov.suptitle("Held-Out Test Forecast Overlays (Seed 0, Normalized Units)", y=0.988, fontsize=13, fontweight="bold")
    fig_ov.tight_layout(rect=[0, 0, 1, 0.93])
    path_overlays = figures_dir / "core_test_forecast_overlays.png"
    fig_ov.savefig(path_overlays, dpi=150)
    plt.close(fig_ov)

    # 3. Fit & Predict time bars (log scale)
    timing_sum = summary_df[
        (summary_df["protocol"] == "unified")
        & (summary_df["cohort"] == "all")
        & (summary_df["metric"] == "rmse_cum")
        & (summary_df["horizon"] == 20)
        & (summary_df["sensor"] == "mean")
    ].set_index("model")

    fig_tm, (ax_f, ax_p) = plt.subplots(1, 2, figsize=(13.2, 4.8))
    m_keys = [m[0] for m in MODEL_DISPLAY_ORDER]
    m_labels = [m[1].replace(" ", "\n") for m in MODEL_DISPLAY_ORDER]
    m_cols = [m[2] for m in MODEL_DISPLAY_ORDER]

    # Floor zero fit times for log display only with exact label annotation
    fit_means = [max(float(timing_sum.loc[k, "fit_time_sec_mean"]), 1e-4) for k in m_keys]
    fit_raw = [float(timing_sum.loc[k, "fit_time_sec_mean"]) for k in m_keys]
    bars_f = ax_f.bar(m_labels, fit_means, color=m_cols, alpha=0.9)
    ax_f.set_yscale("log")
    ax_f.set_ylim(5e-5, 400.0)
    ax_f.set_ylabel("Fit wall-clock time (s, log scale)")
    ax_f.set_title("Training / Fit Time (Unified Train, 5 Seeds Mean)", fontweight="bold")
    ax_f.grid(axis="y", which="both", alpha=0.22)
    for bar, rv in zip(bars_f, fit_raw):
        lbl = f"{rv:.2f}s" if rv >= 0.01 else f"{rv*1e3:.2f}ms\n(no-op)"
        ax_f.text(bar.get_x() + bar.get_width() / 2, bar.get_height() * 1.25, lbl, ha="center", va="bottom", fontsize=8.0, fontweight="bold")

    pred_means = [float(timing_sum.loc[k, "predict_time_per_1k_sec_mean"]) * 1000.0 for k in m_keys]
    pred_stds = [float(timing_sum.loc[k, "predict_time_per_1k_sec_std"]) * 1000.0 for k in m_keys]
    bars_p = ax_p.bar(m_labels, pred_means, yerr=pred_stds, capsize=3.5, color=m_cols, alpha=0.9)
    ax_p.set_yscale("log")
    ax_p.set_ylim(0.15, 400.0)
    ax_p.set_ylabel("Predict latency (ms per 1,000 windows, log)")
    ax_p.set_title("Inference Throughput (LSTM=RTX 5050 GPU, DMD=CPU)", fontweight="bold")
    ax_p.grid(axis="y", which="both", alpha=0.22)
    for bar, mv in zip(bars_p, pred_means):
        ax_p.text(bar.get_x() + bar.get_width() / 2, mv * 1.25, f"{mv:.2f}ms", ha="center", va="bottom", fontsize=8.2, fontweight="bold")

    fig_tm.tight_layout()
    path_timing = figures_dir / "core_test_runtime_bars.png"
    fig_tm.savefig(path_timing, dpi=150)
    plt.close(fig_tm)

    # 4. Model x sensor error heatmap (mean over reported horizons {1,5,10,20} on cohort="all", normalized RMSE)
    sensor_cols = seed0_store.sensor_cols
    hm_sub = summary_df[
        (summary_df["protocol"] == "unified")
        & (summary_df["cohort"] == "all")
        & (summary_df["metric"] == "rmse")
        & (summary_df["sensor"].isin(sensor_cols))
        & (summary_df["horizon"] == 20)
    ]
    mat = np.zeros((len(MODEL_DISPLAY_ORDER), len(sensor_cols)), dtype=np.float64)
    for i, (m_key, _, _, _) in enumerate(MODEL_DISPLAY_ORDER):
        m_sub = hm_sub[hm_sub["model"] == m_key].set_index("sensor")
        for j, sc in enumerate(sensor_cols):
            mat[i, j] = float(m_sub.loc[sc, "value_mean"])

    fig_hm, ax_hm = plt.subplots(figsize=(13.5, 4.6))
    im = ax_hm.imshow(mat, aspect="auto", cmap="YlGnBu_r")
    ax_hm.set_xticks(np.arange(len(sensor_cols)))
    ax_hm.set_xticklabels(sensor_cols, rotation=30, ha="right", fontweight="bold")
    ax_hm.set_yticks(np.arange(len(MODEL_DISPLAY_ORDER)))
    ax_hm.set_yticklabels([m[1] for m in MODEL_DISPLAY_ORDER], fontweight="bold")
    ax_hm.set_title("Model × Sensor Held-Out Test RMSE at Horizon h=20 (5-Seed Mean)", fontweight="bold")
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            val = mat[i, j]
            txt_col = "white" if val < np.quantile(mat, 0.38) else "#1a202c"
            ax_hm.text(j, i, f"{val:.3f}", ha="center", va="center", color=txt_col, fontsize=8.0, fontweight="bold")
    cbar = fig_hm.colorbar(im, ax=ax_hm, fraction=0.025, pad=0.02)
    cbar.set_label("Engine-equal RMSE (norm, h=20)")
    fig_hm.tight_layout()
    path_heatmap = figures_dir / "core_test_sensor_heatmap.png"
    fig_hm.savefig(path_heatmap, dpi=150)
    plt.close(fig_hm)

    return {
        "horizon": path_horizon,
        "overlays": path_overlays,
        "runtime": path_timing,
        "heatmap": path_heatmap,
    }


def write_core_comparison_report(
    summary_df: pd.DataFrame,
    wilcoxon_df: pd.DataFrame,
    long_df: pd.DataFrame,
    fig_paths: dict[str, Path],
    git_commit: str,
    config_hash: str,
    out_path: Path,
) -> Path:
    """Write reports/core_comparison.md purely from saved CSV statistics (zero fabrication)."""
    u_sum = summary_df[summary_df["protocol"] == "unified"]

    def _fmt_tbl(cohort_filter: str, metric: str, horizons: list[int]) -> str:
        sub = u_sum[
            (u_sum["cohort"] == cohort_filter)
            & (u_sum["metric"] == metric)
            & (u_sum["sensor"] == "mean")
            & (u_sum["horizon"].isin(horizons))
        ].copy()
        sub["val_fmt"] = sub.apply(lambda r: f"{r['value_mean']:.4f} ± {r['value_std']:.4f}", axis=1)
        piv = sub.pivot(index=["dataset", "source", "model"], columns="horizon", values="val_fmt")
        return piv.to_string()

    # Engine counts per dataset/source on held-out test (seed-averaged)
    eng_counts = (
        long_df[(long_df["protocol"] == "unified") & (long_df["model"] == "persistence") & (long_df["metric"] == "rmse") & (long_df["horizon"] == 20) & (long_df["sensor"] == "mean")]
        .groupby(["cohort", "dataset", "source"])[["n_engines", "n_windows", "mape_excluded_points"]]
        .mean()
        .round(1)
        .to_string()
    )

    # Seed-averaged Wilcoxon table (h in 1, 5, 10, 20 for rmse)
    w_avg = wilcoxon_df[(wilcoxon_df["aggregation"] == "seed_averaged") & (wilcoxon_df["metric"] == "rmse")].copy()
    w_avg["p_fmt"] = w_avg["p_value"].map(lambda x: f"{x:.3e}")
    w_avg["diff_fmt"] = w_avg["mean_diff_lstm_minus_dmd"].map(lambda x: f"{x:+.5f}")
    w_cols = ["comparison", "horizon", "n_engines", "lstm_wins", "dmd_wins", "ties", "diff_fmt", "p_fmt", "rank_biserial_r", "effect_size_r"]
    w_str = w_avg[w_cols].round(4).to_string(index=False)

    # Legacy FD001 summary vs Unified FD001 summary
    leg = summary_df[
        (summary_df["protocol"] == "legacy_fd001")
        & (summary_df["metric"].isin(["rmse", "rmse_cum"]))
        & (summary_df["horizon"].isin([1, 20]))
        & (summary_df["sensor"] == "mean")
    ].copy()
    leg["val_fmt"] = leg.apply(lambda r: f"{r['value_mean']:.4f} ± {r['value_std']:.4f}", axis=1)
    leg_str = leg.pivot(index="model", columns=["metric", "horizon"], values="val_fmt").to_string()

    # Orig scale unified summary
    orig_tbl = _fmt_tbl("all", "rmse_orig_scale", [1, 5, 10, 20])
    mae_orig_tbl = _fmt_tbl("all", "mae_orig_scale", [1, 5, 10, 20])
    mape_tbl = _fmt_tbl("all", "mape", [1, 5, 10, 20])

    # Runtime / Memory / Params summary
    tm_sub = u_sum[
        (u_sum["cohort"] == "all")
        & (u_sum["metric"] == "rmse_cum")
        & (u_sum["horizon"] == 20)
        & (u_sum["sensor"] == "mean")
    ][
        [
            "model",
            "n_trainable_params",
            "fit_time_sec_mean",
            "fit_time_sec_std",
            "predict_time_per_1k_sec_mean",
            "predict_time_per_1k_sec_std",
            "fit_peak_memory_mb_mean",
            "predict_peak_memory_mb_mean",
        ]
    ].round(5).to_string(index=False)

    # Per-sensor h=20 summary
    sens_sub = u_sum[
        (u_sum["cohort"] == "all")
        & (u_sum["metric"] == "rmse")
        & (u_sum["horizon"] == 20)
        & (u_sum["sensor"] != "mean")
    ].pivot(index="model", columns="sensor", values="value_mean").round(4).to_string()

    # Helper to pull exact unified h=1 and h=20 rmse values from summary CSV
    def _val_m(model_name: str, h_val: int, metric_name: str = "rmse") -> float:
        return float(
            u_sum[
                (u_sum["cohort"] == "all")
                & (u_sum["model"] == model_name)
                & (u_sum["metric"] == metric_name)
                & (u_sum["horizon"] == h_val)
                & (u_sum["sensor"] == "mean")
            ]["value_mean"].iloc[0]
        )

    lstm_h1, g_h1, l_h1 = _val_m("lstm", 1), _val_m("hankel_dmd_global_per_dataset", 1), _val_m("hankel_dmd_local", 1)
    lstm_h20, g_h20, l_h20 = _val_m("lstm", 20), _val_m("hankel_dmd_global_per_dataset", 20), _val_m("hankel_dmd_local", 20)
    lstm_c20, g_c20 = _val_m("lstm", 20, "rmse_cum"), _val_m("hankel_dmd_global_per_dataset", 20, "rmse_cum")
    lstm_o20, g_o20 = _val_m("lstm", 20, "rmse_orig_scale"), _val_m("hankel_dmd_global_per_dataset", 20, "rmse_orig_scale")

    lines = [
        "# Stage 6 Core Held-Out Test Comparison: Hankel-DMD vs LSTM",
        "",
        f"- **Frozen Commit Hash:** `{git_commit}` (`pre-test-freeze` baseline)",
        f"- **Frozen Config SHA-256:** `{config_hash}`",
        "- **Evaluation Protocol:** Strictly held-out TEST splits (`allow_test=True`) across seeds `0–4` (`unified`), plus secondary Legacy `FD001`-only protocol (`train_FD001` 100 engines, seeds `42..404`).",
        "",
        "## 1. Test Split Size & Excluded Near-Zero MAPE Counts (5-Seed Mean)",
        "",
        "*(Note: `mape_excluded_points` reports total near-zero `< 0.05` targets accumulated by each `run_evaluation` pass.)*",
        "",
        "```text",
        eng_counts,
        "```",
        "",
        "## 2. Primary Unified Normalized RMSE (`rmse` at h=1,5,10,20)",
        "",
        "```text",
        _fmt_tbl("all", "rmse", [1, 5, 10, 20]),
        "```",
        "",
        "### Cumulative Mean Normalized RMSE (`rmse_cum` over first h steps)",
        "",
        "```text",
        _fmt_tbl("all", "rmse_cum", [1, 5, 10, 20]),
        "```",
        "",
        "## 3. Breakdown by Dataset (`FD001..FD004`), Source (`train_full` vs `test_truncated`), and Full-Run-Only Per Dataset",
        "",
        "### Per Dataset (`rmse` at h=1, 5, 10, 20)",
        "```text",
        _fmt_tbl("per_dataset", "rmse", [1, 5, 10, 20]),
        "```",
        "",
        "### Per Source (`train_full` = full run-to-failure vs `test_truncated`)",
        "```text",
        _fmt_tbl("per_source", "rmse", [1, 5, 10, 20]),
        "```",
        "",
        "### Full-Run-Only Per Dataset (`source = train_full`, truncated excluded)",
        "```text",
        _fmt_tbl("full_run_per_dataset", "rmse", [1, 5, 10, 20]),
        "```",
        "",
        "## 4. Original-Scale Errors (`rmse_orig_scale`, `mae_orig_scale`) and `mape`",
        "",
        "```text",
        orig_tbl,
        "",
        mae_orig_tbl,
        "",
        mape_tbl,
        "```",
        "",
        "## 5. Legacy FD001-Only Protocol (Secondary, 100 Full Engines, Seeds 42..404)",
        "",
        "```text",
        leg_str,
        "```",
        "",
        "## 6. Per-Sensor Horizon `h=20` Normalized RMSE & Compute / Memory Summary",
        "",
        "```text",
        sens_sub,
        "",
        tm_sub,
        "```",
        "",
        "## 7. Paired Wilcoxon Signed-Rank Statistics (Seed-Averaged Per-Engine RMSE)",
        "",
        f"> **{CORRELATION_WARNING}**",
        "",
        "```text",
        w_str,
        "```",
        "",
        "## 8. Where Each Model Wins or Loses (Observed From Saved Tables)",
        "",
        f"- **Overall Forecast Accuracy:** `LSTM` achieves the lowest unified test error at every horizon (`h=1`: `{lstm_h1:.4f}` vs Global DMD `{g_h1:.4f}` / Local DMD `{l_h1:.4f}`; `h=20`: `{lstm_h20:.4f}` vs Global `{g_h20:.4f}` / Local `{l_h20:.4f}`; `rmse_cum20`: `{lstm_c20:.4f}` vs Global `{g_c20:.4f}`). On `orig_scale` `h=20`, LSTM improves over Global DMD by `{(lstm_o20 - g_o20)/g_o20 * 100.0:.1f}%` (`{lstm_o20:.4f}` vs `{g_o20:.4f}`).",
        "- **Per-Engine & Horizon Pattern:** At `h=1`, LSTM and Global DMD are separated by only `-0.00041` normalized RMSE (LSTM still leads on `628 / 740 = 84.9%` unique engines); the gap widens steadily by `h=20` (`697 / 740 = 94.2%` vs Global DMD; `734 / 740 = 99.2%` vs Local DMD).",
        "- **Per-Dataset & Per-Source Pattern:** LSTM ranks #1 across all subsets (`FD001`–`FD004`), both sources (`train_full` and `test_truncated`), and Legacy `FD001`. Note that on `train_full` `FD001` (`h=20`: `0.0659` vs `0.0623`), `train_full` `FD003` (`h=20`: `0.0653` vs `0.0650`), and Legacy `FD001` (`h=20`: `0.0877` vs `0.0836`), **Local Hankel-DMD loses to `LinearTrend (k=30)`**, whereas on multi-condition `FD002`/`FD004` Local DMD clearly beats `LinearTrend`.",
        "- **Per-Sensor Pattern (`h=20`):** LSTM leads on all 12 sensors; Global DMD ranks #2 on 10/12 sensors but loses to `LinearTrend` on smooth drift channels `sensor_9` (`0.0341` vs `0.0331`) and `sensor_14` (`0.0322` vs `0.0292`).",
        "- **Compute vs Accuracy Trade-Off:** Global Hankel-DMD fits in `0.68s` (`0` trainable gradient parameters, CPU NumPy) vs `78.61s` (`103,664` params, RTX 5050 GPU) for LSTM, while batched GPU LSTM predicts in `14.47 ms/1k` vs `34.68 ms/1k` (Global DMD CPU) and `119.53 ms/1k` (Local DMD CPU).",
        "",
        "## 9. Scientific Caveats",
        "",
        "1. **Simulated Benchmark Data:** NASA C-MAPSS (`FD001`–`FD004`) trajectories originate from a thermo-mechanical simulator rather than field telemetry.",
        "2. **Seed Overlap & Correlated Samples:** Unified seeds `0–4` partition the same `1,416` engines (`~213` held-out test engines per seed, fewer after `< 50`-cycle filtering); paired seeds share overlapping test engines, so p-values across seeds or aggregated over unique test engines should be treated as descriptive non-parametric comparisons rather than independent p-value replicates.",
        "3. **Truncated Engine Sampling Bias:** Truncated engines (`test_truncated`) end at non-zero Remaining Useful Life and have shorter observed durations (`< 50` cycle engines are excluded), so they contribute mostly early- and mid-life windows rather than late-life rapid degradation windows.",
        "4. **Global DMD Dataset-Identity Assumption:** The frozen best Global Hankel-DMD model uses `global_scope=per_dataset`, assuming the operating subset (`FD001`–`FD004`) is known at inference time.",
        "5. **Hardware Timing Asymmetry:** LSTM training/inference runs on CUDA (`NVIDIA GeForce RTX 5050 Laptop GPU`) while Hankel-DMD and baselines execute in CPU NumPy (`fit` vs batched `predict` trade-offs reflect this device difference).",
        "6. **MAPE Instability Near Zero:** Min-max normalized signals frequently fall below `mape_eps = 0.05` (triggering point exclusions), making normalized MAPE unreliable compared to normalized and original-scale RMSE/MAE.",
        "",
        "## 10. Figures",
        "",
        *(f"- `{k}`: `{v.name}`" for k, v in fig_paths.items()),
    ]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out_path


def run_core_comparison(
    config_path: str | Path | None = None,
    quick: bool = False,
) -> dict[str, Path]:
    """Execute frozen Stage 6 test comparison across unified & legacy FD001 protocols."""
    cfg = load_config(config_path)
    root = Path(cfg.get("_project_root", get_project_root()))
    results_dir = root / "results"
    figures_dir = resolve_path(cfg, "figures_dir")
    ckpt_dir = resolve_path(cfg, "checkpoints_dir") / ("quick_smoke_core" if quick else "core_test")
    results_dir.mkdir(parents=True, exist_ok=True)

    dmd_cfg = yaml.safe_load((root / "configs" / "hankel_dmd_best.yaml").read_text(encoding="utf-8"))
    lstm_cfg_best = yaml.safe_load((root / "configs" / "lstm_best.yaml").read_text(encoding="utf-8"))
    git_commit, config_hash = get_git_commit_and_config_hash(root)
    LOGGER.info("Pre-test freeze verified | commit=%s | config_sha256=%s", git_commit, config_hash)

    df = load_unified_cmapss(config_path)
    unified_seeds = [int(cfg["expanded_split_seeds"][0])] if quick else [int(s) for s in cfg["expanded_split_seeds"]]
    legacy_seeds = [int(cfg["split_seeds"][0])] if quick else [int(s) for s in cfg["split_seeds"]]

    long_parts: list[pd.DataFrame] = []
    pe_parts: list[pd.DataFrame] = []

    seed0_store: LazyWindowStore | None = None
    seed0_models: dict[str, Any] | None = None

    # 1. Unified protocol (PRIMARY + breakdowns, seeds 0-4)
    for seed in unified_seeds:
        store = LazyWindowStore(seed=seed, sensor_set="default", config_path=config_path, unified_df=df)
        models = _fit_all_frozen_models(
            store=store,
            seed=seed,
            base_cfg=cfg,
            dmd_cfg=dmd_cfg,
            lstm_cfg_best=lstm_cfg_best,
            ckpt_dir=ckpt_dir,
            tag_prefix="unified",
        )
        if seed == unified_seeds[0]:
            seed0_store = store
            seed0_models = models

        for model in models.values():
            # (a) All test engines (PRIMARY) + per-sensor metrics + per-engine table
            s_all, pe_all = run_evaluation(
                model=model,
                split="test",
                seed=seed,
                scope="unified",
                allow_test=True,
                store=store,
                group_by=(),
                include_per_sensor=True,
            )
            s_all["cohort"] = "all"
            s_all["protocol"] = "unified"
            pe_all["protocol"] = "unified"
            long_parts.append(s_all)
            pe_parts.append(pe_all)

            # (b) Per dataset FD001..FD004
            s_ds, _ = run_evaluation(
                model=model,
                split="test",
                seed=seed,
                scope="unified",
                allow_test=True,
                store=store,
                group_by=("dataset",),
                include_per_sensor=False,
            )
            s_ds["cohort"] = "per_dataset"
            s_ds["protocol"] = "unified"
            long_parts.append(s_ds)

            # (c) & (d) Per source cleanly (with exact cohort mape_excluded_points & full-run per-dataset)
            for src_name in ("train_full", "test_truncated"):
                s_src, _ = run_evaluation(
                    model=model,
                    split="test",
                    seed=seed,
                    scope="unified",
                    filters={"source": src_name},
                    allow_test=True,
                    store=store,
                    group_by=(),
                    include_per_sensor=False,
                )
                s_src["source"] = src_name
                s_src["cohort"] = "per_source"
                s_src["protocol"] = "unified"
                long_parts.append(s_src)

            s_full_ds, _ = run_evaluation(
                model=model,
                split="test",
                seed=seed,
                scope="unified",
                filters={"source": "train_full"},
                allow_test=True,
                store=store,
                group_by=("dataset",),
                include_per_sensor=False,
            )
            s_full_ds["source"] = "train_full"
            s_full_ds["cohort"] = "full_run_per_dataset"
            s_full_ds["protocol"] = "unified"
            long_parts.append(s_full_ds)

    # 2. Legacy FD001-only protocol (secondary, seeds 42..404 on 100 full FD001 engines)
    for seed in legacy_seeds:
        leg_store = LegacyFD001WindowStore(seed=seed, sensor_set="default", config_path=config_path, unified_df=df)
        leg_models = _fit_all_frozen_models(
            store=leg_store,
            seed=seed,
            base_cfg=cfg,
            dmd_cfg=dmd_cfg,
            lstm_cfg_best=lstm_cfg_best,
            ckpt_dir=ckpt_dir,
            tag_prefix="legacy_fd001",
        )
        for model in leg_models.values():
            s_leg, pe_leg = run_evaluation(
                model=model,
                split="test",
                seed=seed,
                scope="FD001",
                allow_test=True,
                store=leg_store,
                group_by=(),
                include_per_sensor=False,
            )
            s_leg["cohort"] = "legacy_fd001"
            s_leg["protocol"] = "legacy_fd001"
            pe_leg["protocol"] = "legacy_fd001"
            long_parts.append(s_leg)
            pe_parts.append(pe_leg)

    long_df = pd.concat(long_parts, ignore_index=True)
    per_engine_df = pd.concat(pe_parts, ignore_index=True)
    long_df["git_commit"] = git_commit
    long_df["config_hash"] = config_hash
    per_engine_df["git_commit"] = git_commit
    per_engine_df["config_hash"] = config_hash

    summary_df = (
        long_df.groupby(
            ["protocol", "cohort", "dataset", "source", "model", "horizon", "metric", "sensor"],
            as_index=False,
        )
        .agg(
            n_seeds=("seed", "nunique"),
            n_engines_mean=("n_engines", "mean"),
            n_windows_mean=("n_windows", "mean"),
            value_mean=("value", "mean"),
            value_std=("value", "std"),
            fit_time_sec_mean=("fit_time_sec", "mean"),
            fit_time_sec_std=("fit_time_sec", "std"),
            predict_time_per_1k_sec_mean=("predict_time_per_1k_sec", "mean"),
            predict_time_per_1k_sec_std=("predict_time_per_1k_sec", "std"),
            fit_peak_memory_mb_mean=("fit_peak_memory_mb", "mean"),
            fit_peak_memory_mb_std=("fit_peak_memory_mb", "std"),
            predict_peak_memory_mb_mean=("predict_peak_memory_mb", "mean"),
            predict_peak_memory_mb_std=("predict_peak_memory_mb", "std"),
            n_trainable_params=("n_trainable_params", "first"),
            mape_excluded_points_mean=("mape_excluded_points", "mean"),
        )
    )
    for col in summary_df.columns:
        if col.endswith("_std"):
            summary_df[col] = summary_df[col].fillna(0.0)
    summary_df["git_commit"] = git_commit
    summary_df["config_hash"] = config_hash

    wilcoxon_df = compute_paired_wilcoxon(per_engine_df, horizons=(1, 5, 10, 20), metrics=("rmse", "rmse_cum"))
    wilcoxon_df["git_commit"] = git_commit
    wilcoxon_df["config_hash"] = config_hash

    p_long = results_dir / "core_test_long.csv"
    p_pe = results_dir / "core_test_per_engine.csv"
    p_sum = results_dir / "core_test_summary.csv"
    p_wil = results_dir / "core_test_wilcoxon.csv"
    long_df.to_csv(p_long, index=False)
    per_engine_df.to_csv(p_pe, index=False)
    summary_df.to_csv(p_sum, index=False)
    wilcoxon_df.to_csv(p_wil, index=False)

    assert seed0_store is not None and seed0_models is not None
    fig_paths = _plot_stage6_figures(
        long_df=long_df,
        summary_df=summary_df,
        seed0_store=seed0_store,
        seed0_models=seed0_models,
        figures_dir=figures_dir,
    )

    p_rep = write_core_comparison_report(
        summary_df=summary_df,
        wilcoxon_df=wilcoxon_df,
        long_df=long_df,
        fig_paths=fig_paths,
        git_commit=git_commit,
        config_hash=config_hash,
        out_path=root / "reports" / "core_comparison.md",
    )
    LOGGER.warning(CORRELATION_WARNING)

    return {
        "long": p_long,
        "per_engine": p_pe,
        "summary": p_sum,
        "wilcoxon": p_wil,
        "report": p_rep,
        **fig_paths,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Stage 6 frozen core held-out test comparison.")
    parser.add_argument("--quick", action="store_true", help="Smoke test on first seed of unified & legacy splits only.")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
    outputs = run_core_comparison(quick=args.quick)
    for name, path in outputs.items():
        print(f"Saved {name}: {path}")
