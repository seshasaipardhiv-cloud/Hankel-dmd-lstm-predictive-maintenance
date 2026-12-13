"""Forecasting models (baselines, Hankel-DMD, LSTM) sharing the Forecaster interface."""

from src.models.base import Forecaster
from src.models.baselines import LinearTrendForecaster, PersistenceForecaster
from src.models.hankel_dmd import HankelDMDForecaster
from src.models.lstm import LSTMForecaster

__all__ = [
    "Forecaster",
    "PersistenceForecaster",
    "LinearTrendForecaster",
    "HankelDMDForecaster",
    "LSTMForecaster",
]
