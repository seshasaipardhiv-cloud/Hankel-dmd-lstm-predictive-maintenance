"""Simple baseline forecasters: Persistence and local LinearTrend."""

from __future__ import annotations

from typing import Any, Iterable

import numpy as np

from src.models.base import Forecaster


class PersistenceForecaster(Forecaster):
    """Repeats the last observed input cycle across ``max_horizon`` future steps."""

    def __init__(
        self,
        max_horizon: int = 20,
        n_target_features: int | None = None,
    ) -> None:
        super().__init__(
            name="persistence",
            params={"max_horizon": int(max_horizon), "n_target_features": n_target_features},
        )
        self.max_horizon = int(max_horizon)
        self.n_target_features = n_target_features

    def fit(
        self,
        train_data: Iterable[tuple[np.ndarray, ...]],
        val_data: Iterable[tuple[np.ndarray, ...]] | None = None,
    ) -> PersistenceForecaster:
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        arr = np.asarray(X, dtype=np.float32)
        if arr.ndim != 3:
            raise ValueError(f"Expected 3D input (N, W, F), got shape {arr.shape}.")
        f_out = self.n_target_features if self.n_target_features is not None else arr.shape[2]
        last_obs = arr[:, -1:, :f_out]
        return np.repeat(last_obs, repeats=self.max_horizon, axis=1).astype(np.float32)


class LinearTrendForecaster(Forecaster):
    """Fits an OLS line over the last ``k`` cycles per sensor and extrapolates."""

    def __init__(
        self,
        k: int = 10,
        max_horizon: int = 20,
        n_target_features: int | None = None,
    ) -> None:
        if int(k) < 1:
            raise ValueError(f"Lookback window k must be >= 1, got {k}.")
        super().__init__(
            name="linear_trend",
            params={
                "k": int(k),
                "max_horizon": int(max_horizon),
                "n_target_features": n_target_features,
            },
        )
        self.k = int(k)
        self.max_horizon = int(max_horizon)
        self.n_target_features = n_target_features

    def fit(
        self,
        train_data: Iterable[tuple[np.ndarray, ...]],
        val_data: Iterable[tuple[np.ndarray, ...]] | None = None,
    ) -> LinearTrendForecaster:
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        arr = np.asarray(X, dtype=np.float32)
        if arr.ndim != 3:
            raise ValueError(f"Expected 3D input (N, W, F), got shape {arr.shape}.")
        n, w, f_in = arr.shape
        if self.k > w:
            raise ValueError(f"Lookback k={self.k} exceeds input window_len={w}.")
        f_out = self.n_target_features if self.n_target_features is not None else f_in

        tail = arr[:, -self.k :, :f_out].astype(np.float64)
        if self.k == 1:
            return np.repeat(tail, repeats=self.max_horizon, axis=1).astype(np.float32)

        t_mean = 0.5 * (self.k - 1)
        t_centered = np.arange(self.k, dtype=np.float64) - t_mean
        denom = float(np.dot(t_centered, t_centered))

        y_mean = tail.mean(axis=1, keepdims=True)
        slope = np.einsum("t,ntf->nf", t_centered, tail - y_mean) / denom
        h_steps = (np.arange(self.k, self.k + self.max_horizon, dtype=np.float64) - t_mean)
        preds = y_mean + slope[:, None, :] * h_steps[None, :, None]
        return preds.astype(np.float32)
