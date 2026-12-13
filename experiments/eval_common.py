"""Common-scale metric (rmse_common), checkpoint reuse, and bootstrap CIs for Stage 7C."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd
import psutil
import torch

from experiments.common import fit_frozen_models
from src.data.splits import load_split
from src.data.unified import load_unified_cmapss
from src.data.windows import LazyWindowStore
from src.eval.metrics import to_original_scale
from src.eval.timing import count_trainable_params, predict_time_per_1k_windows, track_timing_and_memory
from src.models.lstm import LSTMForecaster
from src.utils.config import load_config, resolve_path
from src.utils.seed import set_seed

LOGGER = logging.getLogger("hankel_vs_lstm")


def compute_pooled_train_sensor_stds(
    seed: int,
    sensor_cols: Sequence[str],
    unified_df: pd.DataFrame | None = None,
    config_path: str | Path | None = None,
    split_dict: dict[str, Any] | None = None,
) -> dict[str, float]:
    """Compute per-sensor pooled std over ALL unified TRAIN-split engines in original units.

    Uses only engines belonging to ``split_dict['train']`` (never validation or test engines).
    """
    cfg = load_config(config_path)
    if split_dict is None:
        splits_dir = resolve_path(cfg, "splits_dir")
        split_dict = load_split(splits_dir / f"cmapss_unified_split_seed{int(seed)}.json")
    train_uids = set(split_dict["train"])

    df = unified_df if unified_df is not None else load_unified_cmapss(config_path)
    sub = df[df["observed"] & df["engine_uid"].isin(train_uids)]
    if sub.empty:
        raise ValueError(f"Empty unified TRAIN slice for seed={seed} pooled std.")

    stds: dict[str, float] = {}
    for col in sensor_cols:
        arr = sub[col].to_numpy(dtype=np.float64)
        s_val = float(np.std(arr, ddof=0))
        stds[str(col)] = max(s_val, 1e-12)
    return stds


def load_or_fit_frozen_models(
    store: LazyWindowStore,
    seed: int,
    base_cfg: dict[str, Any],
    dmd_cfg: dict[str, Any],
    lstm_cfg_best: dict[str, Any],
    ckpt_dir: Path,
    tag: str,
    model_names: tuple[str, ...] = (
        "persistence",
        "linear_trend",
        "hankel_dmd_local",
        "hankel_dmd_global_per_dataset",
        "lstm",
    ),
    reuse_lstm_checkpoint: Path | None = None,
    train_uid_filter: set[str] | None = None,
    train_input_noise_sigma: float = 0.0,
) -> dict[str, Any]:
    """Fit frozen non-LSTM models and either load existing frozen LSTM checkpoint or fit fresh."""
    non_lstm = tuple(m for m in model_names if m != "lstm")
    need_lstm = "lstm" in model_names
    can_load_lstm = need_lstm and reuse_lstm_checkpoint is not None and Path(reuse_lstm_checkpoint).exists()

    fit_names = non_lstm if can_load_lstm else tuple(model_names)
    fitted = fit_frozen_models(
        store=store,
        seed=seed,
        base_cfg=base_cfg,
        dmd_cfg=dmd_cfg,
        lstm_cfg_best=lstm_cfg_best,
        ckpt_dir=ckpt_dir,
        tag=tag,
        model_names=fit_names,
        train_uid_filter=train_uid_filter,
        train_input_noise_sigma=train_input_noise_sigma,
    )

    if can_load_lstm:
        assert reuse_lstm_checkpoint is not None
        ckpt = torch.load(reuse_lstm_checkpoint, map_location="cpu", weights_only=False)
        hp = lstm_cfg_best["best"]
        tp = lstm_cfg_best["training_params"]
        max_h = int(base_cfg["windowing"]["max_horizon"])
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
            checkpoint_path=reuse_lstm_checkpoint,
            stride_train=int(lstm_cfg_best["stride_train"]),
            deterministic=True,
            name="lstm",
        )
        assert m_lstm._module is not None
        m_lstm._module.load_state_dict(ckpt["model_state_dict"])
        m_lstm._module.eval()
        m_lstm.best_epoch_ = int(ckpt.get("best_epoch", 0))
        m_lstm.best_val_loss_ = float(ckpt.get("best_val_loss", float("nan")))
        m_lstm.fit_time_sec = 0.0
        m_lstm.fit_peak_memory_mb = 0.0
        fitted["lstm"] = m_lstm
        LOGGER.info("Loaded frozen LSTM checkpoint cleanly: %s", reuse_lstm_checkpoint)

    return fitted


def compute_rmse_common_from_orig_errors(
    se_orig_sum: np.ndarray,
    n_windows: int,
    pooled_stds_vec: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute per-step and cumulative rmse_common for a single engine from summed squared orig errors.

    Parameters
    ----------
    se_orig_sum:
        Shape ``(H, F)`` summed squared errors in original units over ``n_windows`` windows.
    n_windows:
        Number of evaluated windows for this engine.
    pooled_stds_vec:
        Shape ``(F,)`` pooled original-unit std over unified TRAIN engines.
    """
    rmse_orig_hs = np.sqrt(se_orig_sum / max(1, int(n_windows)))  # (H, F)
    rmse_common_hs = rmse_orig_hs / pooled_stds_vec[None, :]        # (H, F)
    rmse_common_h = rmse_common_hs.mean(axis=1)                     # (H,)
    return rmse_common_h, rmse_orig_hs.mean(axis=1)


def evaluate_with_common_metric(
    model: Any,
    store: LazyWindowStore,
    pooled_stds: dict[str, float],
    split: str = "test",
    seed: int = 0,
    scope: str = "unified",
    filters: dict[str, Any] | None = None,
    horizons: Sequence[int] = (1, 5, 10, 20),
    allow_test: bool = True,
    chunk_size: int = 4096,
    input_store_override: LazyWindowStore | None = None,
    noise_sigma: float = 0.0,
    noise_seed: int | None = None,
    stride: int = 1,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Evaluate a Forecaster returning rmse, rmse_cum, rmse_orig_scale, rmse_common, rmse_common_cum.

    Supports normal evaluation (``input_store_override=None``) and label-free
    ``target_train_normalized`` adaptation (``store`` carries target-train-fitted
    regimes/scaler used for both normalized input X, target Y, and inverse transform
    to physical units before dividing by ``pooled_stds``).

    When ``noise_sigma > 0``, seeded Gaussian noise in normalized units is added
    to INPUT windows ``X`` only; targets ``Y`` remain clean.
    """
    if split == "test" and not allow_test:
        raise PermissionError("Evaluating on split='test' requires allow_test=True.")

    eval_store = store if input_store_override is None else input_store_override
    max_h = max(int(h) for h in horizons)
    horizons_report = [int(h) for h in horizons]
    idx_df = eval_store.build_window_index(horizon=max_h, split=split)
    if int(stride) > 1:
        idx_df = (
            idx_df.groupby("engine_uid", sort=False, group_keys=False)
            .nth(slice(None, None, int(stride)))
            .reset_index(drop=True)
        )

    mask = idx_df["split"] == split
    if scope != "unified":
        mask &= idx_df["dataset"] == scope
    if filters:
        for k, v in filters.items():
            if k == "engine_uids":
                mask &= idx_df["engine_uid"].isin(set(v))
            elif k == "source":
                vals = {v} if isinstance(v, str) else set(v)
                mask &= idx_df["source"].isin(vals)
            elif k == "dataset":
                vals = {v} if isinstance(v, str) else set(v)
                mask &= idx_df["dataset"].isin(vals)
            elif k == "life_fraction_range":
                lo_lf, hi_lf = float(v[0]), float(v[1])
                mask &= (idx_df["life_fraction"] >= lo_lf) & (idx_df["life_fraction"] < hi_lf)
            else:
                raise KeyError(f"Unsupported filter key: {k!r}")

    filtered_idx = idx_df[mask].reset_index(drop=True)
    if filtered_idx.empty:
        return pd.DataFrame(), pd.DataFrame()

    pooled_vec = np.array([float(pooled_stds[c]) for c in eval_store.sensor_cols], dtype=np.float64)
    uids = filtered_idx["engine_uid"].to_numpy()
    end_cycles = filtered_idx["window_end_cycle"].to_numpy(dtype=np.int64)
    w = eval_store.window_len
    f_in = eval_store.n_input_features
    f_out = eval_store.n_sensor_features
    n_total = len(filtered_idx)
    noise_rng = (
        np.random.default_rng(int(seed) if noise_seed is None else int(noise_seed))
        if float(noise_sigma) > 0.0
        else None
    )

    # Engine buckets: uid -> stats
    buckets: dict[str, dict[str, Any]] = {}
    predict_wall = 0.0
    predict_mem = 0.0

    for start in range(0, n_total, chunk_size):
        end = min(start + chunk_size, n_total)
        bsz = end - start
        xb = np.empty((bsz, w, f_in), dtype=np.float32)
        yb = np.empty((bsz, max_h, f_out), dtype=np.float32)
        regb = np.empty((bsz, max_h), dtype=np.int64)

        for i, row_i in enumerate(range(start, end)):
            traj = eval_store.engines[str(uids[row_i])]
            end_pos = int(end_cycles[row_i]) - 1
            x_start = end_pos - w + 1
            y_start = end_pos + 1
            y_end = y_start + max_h
            if eval_store.include_op_settings and traj.op_scaled is not None:
                xb[i, :, :f_out] = traj.sensors_scaled[x_start : end_pos + 1]
                xb[i, :, f_out:] = traj.op_scaled[x_start : end_pos + 1]
            else:
                xb[i] = traj.sensors_scaled[x_start : end_pos + 1]
            yb[i] = traj.sensors_scaled[y_start:y_end]
            regb[i] = traj.regime_ids[y_start:y_end]

        if noise_rng is not None:
            xb = (xb + noise_rng.normal(0.0, float(noise_sigma), size=xb.shape)).astype(np.float32)

        with track_timing_and_memory(label=f"{model.name}_7c_pred") as t_p:
            if getattr(model, "requires_dataset_ids", False):
                ds_batch = filtered_idx.iloc[start:end]["dataset"].tolist()
                preds = model.predict(xb, datasets=ds_batch)
            else:
                preds = model.predict(xb)
        predict_wall += t_p.wall_time_sec
        predict_mem = max(predict_mem, t_p.peak_memory_mb)

        yt = np.asarray(yb, dtype=np.float64)
        yp = np.asarray(preds[:, :max_h, :f_out], dtype=np.float64)
        se_norm = (yt - yp) ** 2

        yt_orig, yp_orig = to_original_scale(
            yt, yp, regb, scaler_params=eval_store.scaler_params, sensor_cols=eval_store.sensor_cols
        )
        se_orig = (yt_orig - yp_orig) ** 2

        chunk_meta = filtered_idx.iloc[start:end].reset_index(drop=True)
        for uid_val, pos_idx in chunk_meta.groupby("engine_uid", sort=False).indices.items():
            pos = np.asarray(pos_idx, dtype=np.int64)
            u_str = str(uid_val)
            if u_str not in buckets:
                r0 = chunk_meta.iloc[int(pos[0])]
                buckets[u_str] = {
                    "dataset": str(r0["dataset"]),
                    "source": str(r0["source"]),
                    "n_windows": 0,
                    "se_norm": np.zeros((max_h, f_out), dtype=np.float64),
                    "se_orig": np.zeros((max_h, f_out), dtype=np.float64),
                }
            b = buckets[u_str]
            b["n_windows"] += int(len(pos))
            b["se_norm"] += se_norm[pos].sum(axis=0)
            b["se_orig"] += se_orig[pos].sum(axis=0)

    pe_rows: list[dict[str, Any]] = []
    eng_arrays: list[dict[str, Any]] = []
    for u_str, b in buckets.items():
        nw = b["n_windows"]
        rmse_norm_h = np.sqrt(b["se_norm"] / nw).mean(axis=1)
        rmse_common_h, rmse_orig_h = compute_rmse_common_from_orig_errors(
            b["se_orig"], nw, pooled_vec
        )
        eng_arrays.append(
            {
                "dataset": b["dataset"],
                "source": b["source"],
                "engine_uid": u_str,
                "n_windows": nw,
                "rmse_norm_h": rmse_norm_h,
                "rmse_common_h": rmse_common_h,
                "rmse_orig_h": rmse_orig_h,
            }
        )
        for h in horizons_report:
            idx = h - 1
            for m_name, val in (
                ("rmse", float(rmse_norm_h[idx])),
                ("rmse_cum", float(rmse_norm_h[:h].mean())),
                ("rmse_orig_scale", float(rmse_orig_h[idx])),
                ("rmse_common", float(rmse_common_h[idx])),
                ("rmse_common_cum", float(rmse_common_h[:h].mean())),
            ):
                pe_rows.append(
                    {
                        "engine_uid": u_str,
                        "dataset": b["dataset"],
                        "source": b["source"],
                        "n_windows": nw,
                        "horizon": h,
                        "metric": m_name,
                        "sensor": "mean",
                        "value": val,
                        "seed": int(seed),
                        "model": model.name,
                    }
                )

    pe_df = pd.DataFrame(pe_rows)
    n_eng = len(eng_arrays)
    rmse_norm_stack = np.vstack([r["rmse_norm_h"] for r in eng_arrays])
    rmse_comm_stack = np.vstack([r["rmse_common_h"] for r in eng_arrays])
    rmse_orig_stack = np.vstack([r["rmse_orig_h"] for r in eng_arrays])

    sum_rows: list[dict[str, Any]] = []
    pred_1k = predict_time_per_1k_windows(predict_wall, n_total)
    n_params = count_trainable_params(model)
    for h in horizons_report:
        idx = h - 1
        vals = {
            "rmse": float(rmse_norm_stack[:, idx].mean()),
            "rmse_cum": float(rmse_norm_stack[:, :h].mean(axis=1).mean()),
            "rmse_orig_scale": float(rmse_orig_stack[:, idx].mean()),
            "rmse_common": float(rmse_comm_stack[:, idx].mean()),
            "rmse_common_cum": float(rmse_comm_stack[:, :h].mean(axis=1).mean()),
        }
        for m_name, v in vals.items():
            sum_rows.append(
                {
                    "dataset": scope if scope != "unified" else "unified",
                    "n_engines": int(n_eng),
                    "n_windows": int(n_total),
                    "horizon": h,
                    "metric": m_name,
                    "sensor": "mean",
                    "value": v,
                    "seed": int(seed),
                    "model": model.name,
                    "fit_time_sec": float(getattr(model, "fit_time_sec", 0.0)),
                    "predict_time_per_1k_sec": float(pred_1k),
                    "n_trainable_params": int(n_params),
                }
            )

    return pd.DataFrame(sum_rows), pe_df


def paired_bootstrap_ci(
    diffs: np.ndarray,
    n_resamples: int = 2000,
    seed: int = 2026,
    ci_level: float = 0.95,
) -> tuple[float, float, float, bool]:
    """Compute paired mean difference and non-parametric percentile bootstrap CI.

    Returns ``(mean_diff, ci_low, ci_high, ci_excludes_zero)``.
    """
    arr = np.asarray(diffs, dtype=np.float64)
    if arr.size == 0:
        raise ValueError("Empty difference array for bootstrap CI.")
    mean_val = float(arr.mean())
    if arr.size == 1 or float(np.std(arr)) == 0.0:
        return mean_val, mean_val, mean_val, bool(mean_val != 0.0)

    rng = set_seed(seed, logger=LOGGER)
    idx = rng.integers(0, len(arr), size=(int(n_resamples), len(arr)))
    boot_means = arr[idx].mean(axis=1)
    alpha = (1.0 - float(ci_level)) / 2.0
    lo = float(np.quantile(boot_means, alpha))
    hi = float(np.quantile(boot_means, 1.0 - alpha))
    excludes_zero = bool((lo > 0.0) or (hi < 0.0))
    return mean_val, lo, hi, excludes_zero
