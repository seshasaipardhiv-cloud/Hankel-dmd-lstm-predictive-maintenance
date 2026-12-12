"""Common evaluation harness for baselines, Hankel-DMD, and LSTM models."""

from __future__ import annotations

import logging
from typing import Any, Sequence

import numpy as np
import pandas as pd

from src.data.windows import LazyWindowStore
from src.eval.aggregation import EngineErrorAccumulator
from src.eval.timing import (
    count_trainable_params,
    predict_time_per_1k_windows,
    track_timing_and_memory,
)
from src.models.base import Forecaster
from src.utils.config import load_config
from src.utils.seed import set_seed

LOGGER = logging.getLogger("hankel_vs_lstm")


def assign_life_fraction_stage(
    life_fractions: pd.Series,
    bins: Sequence[float] = (0.0, 0.33, 0.67, 1.000001),
    labels: Sequence[str] = ("early", "mid", "late"),
) -> pd.Series:
    """Discretize ``life_fraction`` into degradation stages (e.g., early/mid/late)."""
    return pd.cut(
        life_fractions,
        bins=list(bins),
        labels=list(labels),
        right=False,
        include_lowest=True,
    ).astype(str)


def run_evaluation(
    model: Forecaster,
    split: str = "val",
    seed: int = 0,
    scope: str = "unified",
    noise_sigma: float = 0.0,
    filters: dict[str, Any] | None = None,
    horizons: Sequence[int] = tuple(range(1, 21)),
    allow_test: bool = False,
    store: LazyWindowStore | None = None,
    sensor_set: str = "default",
    group_by: Sequence[str] = (),
    include_per_sensor: bool = False,
    chunk_size: int = 4096,
    noise_seed: int | None = None,
    stride: int | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Evaluate a fitted ``Forecaster`` with engine-equal weighting and strict guards.

    Parameters
    ----------
    model:
        Fitted ``Forecaster`` instance.
    split:
        One of ``'train'``, ``'val'``, or ``'test'``. Passing ``'test'`` requires
        ``allow_test=True`` to prevent accidental held-out test leakage.
    seed:
        Split/scaler seed (0..4).
    scope:
        ``'unified'`` (all 4 subsets) or a single dataset name (``'FD001'``..``'FD004'``).
    noise_sigma:
        Standard deviation of seeded Gaussian noise added to INPUT windows ``X``
        only, in normalized units. Targets ``Y`` remain clean.
    filters:
        Optional dictionary supporting ``dataset``, ``source``, ``engine_uids``,
        ``regime`` / ``regime_id``, and ``life_fraction`` ``(low, high)`` range.
    horizons:
        Target steps included in the output curve (default ``1..20``).
    allow_test:
        Must be ``True`` to evaluate on ``split='test'``.
    """
    if split not in {"train", "val", "test"}:
        raise ValueError(f"split must be 'train', 'val', or 'test', got {split!r}.")
    if split == "test" and not allow_test:
        raise PermissionError(
            "Evaluating on split='test' is blocked unless allow_test=True. "
            "Use split='val' during development and tuning."
        )
    if float(noise_sigma) < 0.0:
        raise ValueError(f"noise_sigma must be >= 0, got {noise_sigma}.")

    cfg = load_config()
    eval_cfg = cfg.get("evaluation", {})
    horizons_report = [int(h) for h in eval_cfg.get("horizons_report", [1, 5, 10, 20])]
    mape_eps = float(eval_cfg.get("mape_eps", 0.05))
    lf_bins = eval_cfg.get("life_fraction_bins", [0.0, 0.33, 0.67, 1.000001])
    lf_labels = eval_cfg.get("life_fraction_labels", ["early", "mid", "late"])

    max_h = max(int(h) for h in horizons)
    active_store = (
        store
        if store is not None
        else LazyWindowStore(seed=seed, sensor_set=sensor_set)
    )

    stride_eval = int(stride) if stride is not None else int(active_store.stride_eval)
    stride_train = int(stride) if stride is not None else int(active_store.stride_train)

    idx_df = active_store.build_window_index(
        horizon=max_h,
        stride_train=stride_train,
        stride_eval=stride_eval,
        split=split,
    )

    # Apply scope and custom filters consistently to index metadata and chunk slicing
    mask = idx_df["split"] == split
    if scope != "unified":
        mask &= idx_df["dataset"] == scope

    store_filters: dict[str, Any] = {}
    if scope != "unified":
        store_filters["dataset"] = scope

    if filters:
        for k, v in filters.items():
            if k == "dataset":
                vals = {v} if isinstance(v, str) else set(v)
                mask &= idx_df["dataset"].isin(vals)
            elif k == "source":
                vals = {v} if isinstance(v, str) else set(v)
                mask &= idx_df["source"].isin(vals)
            elif k in ("regime", "regime_id"):
                vals = {int(v)} if isinstance(v, (int, np.integer)) else {int(x) for x in v}
                mask &= idx_df["regime_id"].isin(vals)
            elif k == "engine_uids":
                mask &= idx_df["engine_uid"].isin(set(v))
            elif k == "life_fraction":
                if isinstance(v, dict):
                    lo, hi = float(v.get("min", 0.0)), float(v.get("max", 1.000001))
                else:
                    lo, hi = float(v[0]), float(v[1])
                mask &= (idx_df["life_fraction"] >= lo) & (idx_df["life_fraction"] <= hi)
            else:
                raise KeyError(f"Unsupported filter key: {k!r}")

    filtered_idx = idx_df[mask].reset_index(drop=True)
    if filtered_idx.empty:
        return pd.DataFrame(), pd.DataFrame()

    filtered_idx["life_fraction_stage"] = assign_life_fraction_stage(
        filtered_idx["life_fraction"], bins=lf_bins, labels=lf_labels
    )

    noise_rng: np.random.Generator | None = None
    if float(noise_sigma) > 0.0:
        n_seed = int(seed if noise_seed is None else noise_seed)
        noise_rng = set_seed(n_seed, logger=LOGGER)

    # Accumulate engine-equal errors lazily across chunks
    summary_groups = list(group_by)
    acc = EngineErrorAccumulator(
        horizon=max_h,
        sensor_cols=active_store.sensor_cols,
        scaler_params=active_store.scaler_params,
        mape_eps=mape_eps,
        group_cols=summary_groups,
    )

    # Slice directly from per-engine arrays aligned with filtered_idx rows
    uids = filtered_idx["engine_uid"].to_numpy()
    end_cycles = filtered_idx["window_end_cycle"].to_numpy(dtype=np.int64)
    w = active_store.window_len
    f_in = active_store.n_input_features
    f_out = active_store.n_sensor_features
    n_total_windows = len(filtered_idx)

    predict_wall_time = 0.0
    predict_peak_mem = 0.0

    for start in range(0, n_total_windows, chunk_size):
        end = min(start + chunk_size, n_total_windows)
        bsz = end - start
        xb = np.empty((bsz, w, f_in), dtype=np.float32)
        yb = np.empty((bsz, max_h, f_out), dtype=np.float32)
        regb = np.empty((bsz, max_h), dtype=np.int64)

        for i, row_i in enumerate(range(start, end)):
            traj = active_store.engines[str(uids[row_i])]
            end_pos = int(end_cycles[row_i]) - 1
            x_start = end_pos - w + 1
            y_start = end_pos + 1
            y_end = y_start + max_h

            if active_store.include_op_settings and traj.op_scaled is not None:
                xb[i, :, :f_out] = traj.sensors_scaled[x_start : end_pos + 1]
                xb[i, :, f_out:] = traj.op_scaled[x_start : end_pos + 1]
            else:
                xb[i] = traj.sensors_scaled[x_start : end_pos + 1]
            yb[i] = traj.sensors_scaled[y_start:y_end]
            regb[i] = traj.regime_ids[y_start:y_end]

        if noise_rng is not None:
            noise = noise_rng.normal(0.0, float(noise_sigma), size=xb.shape).astype(np.float32)
            xb_in = xb + noise
        else:
            xb_in = xb

        with track_timing_and_memory(label=f"{model.name}_predict") as t_pred:
            if getattr(model, "requires_dataset_ids", False):
                ds_batch = filtered_idx.iloc[start:end]["dataset"].tolist()
                preds = model.predict(xb_in, datasets=ds_batch)
            else:
                preds = model.predict(xb_in)
        predict_wall_time += t_pred.wall_time_sec
        predict_peak_mem = max(predict_peak_mem, t_pred.peak_memory_mb)

        if preds.shape != (bsz, max_h, f_out):
            # Allow models predicting >= max_h horizons to be sliced cleanly
            if preds.ndim == 3 and preds.shape[0] == bsz and preds.shape[1] >= max_h and preds.shape[2] == f_out:
                preds = preds[:, :max_h, :]
            else:
                raise ValueError(
                    f"Model {model.name} returned shape {preds.shape}, expected ({bsz}, {max_h}, {f_out})."
                )

        acc.update(
            y_true=yb,
            y_pred=preds,
            meta_df=filtered_idx.iloc[start:end].reset_index(drop=True),
            target_regime_ids=regb,
        )

    if acc.total_mape_excluded > 0:
        LOGGER.warning(
            "Model %s (seed=%d, scope=%s): MAPE is unreliable for near-zero values "
            "(|y_true| < %.3e); excluded %d / %d points.",
            model.name,
            seed,
            scope,
            mape_eps,
            acc.total_mape_excluded,
            acc.total_mape_points,
        )

    summary_df, per_engine_df = acc.to_tables(
        horizons_at=horizons,
        horizons_cum=horizons_report,
        per_engine_horizons=horizons_report,
        include_per_sensor=include_per_sensor,
        summary_group_cols=summary_groups,
    )

    pred_per_1k = predict_time_per_1k_windows(predict_wall_time, n_total_windows)
    n_params = count_trainable_params(model)
    common_cols = {
        "seed": int(seed),
        "model": model.name,
        "split": split,
        "scope": scope,
        "noise_sigma": float(noise_sigma),
        "fit_time_sec": float(getattr(model, "fit_time_sec", 0.0)),
        "fit_peak_memory_mb": float(getattr(model, "fit_peak_memory_mb", 0.0)),
        "predict_time_sec": float(predict_wall_time),
        "predict_time_per_1k_sec": float(pred_per_1k),
        "predict_peak_memory_mb": float(predict_peak_mem),
        "n_trainable_params": int(n_params),
        "mape_excluded_points": int(acc.total_mape_excluded),
    }

    for df_out in (summary_df, per_engine_df):
        if not df_out.empty:
            for col_k, col_v in common_cols.items():
                df_out[col_k] = col_v

    return summary_df, per_engine_df
