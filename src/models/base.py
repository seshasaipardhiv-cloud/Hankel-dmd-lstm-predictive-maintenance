"""Abstract Forecaster interface shared by all Stage 3-5 forecasting models."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Iterable

import numpy as np


class Forecaster(ABC):
    """Common interface for all multivariate degradation forecasting models.

    Every baseline, Hankel-DMD, and LSTM model inherits from ``Forecaster`` so
    the evaluation harness passes identical window streams and expects identical
    ``(N, max_horizon, F_sensors)`` predictions.
    """

    name: str
    params: dict[str, Any]

    def __init__(self, name: str, params: dict[str, Any] | None = None) -> None:
        self.name = str(name)
        self.params = dict(params or {})
        self.fit_time_sec: float = 0.0
        self.fit_peak_memory_mb: float = 0.0

    @abstractmethod
    def fit(
        self,
        train_data: Iterable[tuple[np.ndarray, ...]],
        val_data: Iterable[tuple[np.ndarray, ...]] | None = None,
    ) -> Forecaster:
        """Fit model parameters from streamed window iterables (may be a no-op)."""

    @abstractmethod
    def predict(self, X: np.ndarray) -> np.ndarray:
        """Forecast the next ``max_horizon`` cycles for batch ``X`` -> ``(N, H, F)``."""

    def n_trainable_params(self) -> int:
        """Return number of trainable parameters (0 for non-parametric baselines)."""
        return 0
