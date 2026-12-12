"""Forecasting error metrics (MAE, RMSE, MAPE) and original-scale helpers."""

from __future__ import annotations

import logging
from typing import Any, Sequence

import numpy as np

from src.data.scaling import inverse_transform_sensors

LOGGER = logging.getLogger("hankel_vs_lstm")


def compute_mae(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    axis: int | tuple[int, ...] | None = None,
) -> np.ndarray | float:
    """Mean Absolute Error between ``y_true`` and ``y_pred``."""
    yt = np.asarray(y_true, dtype=np.float64)
    yp = np.asarray(y_pred, dtype=np.float64)
    res = np.mean(np.abs(yt - yp), axis=axis)
    return float(res) if axis is None else res


def compute_rmse(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    axis: int | tuple[int, ...] | None = None,
) -> np.ndarray | float:
    """Root Mean Squared Error between ``y_true`` and ``y_pred``."""
    yt = np.asarray(y_true, dtype=np.float64)
    yp = np.asarray(y_pred, dtype=np.float64)
    res = np.sqrt(np.mean((yt - yp) ** 2, axis=axis))
    return float(res) if axis is None else res


def compute_mape(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    eps: float = 0.05,
    warn: bool = True,
) -> tuple[float, int]:
    """Mean Absolute Percentage Error (%) guarding near-zero denominators.

    Points with ``|y_true| < eps`` are excluded and counted. Always logs a
    warning when ``warn=True`` that MAPE is unreliable near zero (especially on
    min-max normalized data in ``[0, 1]``).
    """
    yt = np.asarray(y_true, dtype=np.float64)
    yp = np.asarray(y_pred, dtype=np.float64)
    if yt.shape != yp.shape:
        raise ValueError(f"Shape mismatch: y_true {yt.shape} != y_pred {yp.shape}.")
    if eps <= 0.0:
        raise ValueError(f"eps must be strictly positive, got {eps}.")

    valid = np.abs(yt) >= float(eps)
    n_excluded = int((~valid).sum())
    if warn:
        LOGGER.warning(
            "MAPE is unreliable for near-zero targets (|y_true| < %.3e); "
            "excluded %d of %d points.",
            eps,
            n_excluded,
            int(yt.size),
        )
    if not valid.any():
        return float("nan"), n_excluded
    pct_err = np.abs(yt[valid] - yp[valid]) / np.abs(yt[valid]) * 100.0
    return float(np.mean(pct_err)), n_excluded


def to_original_scale(
    y_true_scaled: np.ndarray,
    y_pred_scaled: np.ndarray,
    target_regime_ids: np.ndarray,
    scaler_params: dict[str, Any],
    sensor_cols: Sequence[str],
) -> tuple[np.ndarray, np.ndarray]:
    """Inverse-transform normalized targets & predictions using TRUE target regimes.

    Operating regimes are used strictly for original-scale error reporting;
    regimes themselves are never forecast.
    """
    yt_orig = inverse_transform_sensors(
        y_true_scaled,
        target_regime_ids,
        scaler_params=scaler_params,
        sensor_cols=sensor_cols,
    )
    yp_orig = inverse_transform_sensors(
        y_pred_scaled,
        target_regime_ids,
        scaler_params=scaler_params,
        sensor_cols=sensor_cols,
    )
    return yt_orig, yp_orig
