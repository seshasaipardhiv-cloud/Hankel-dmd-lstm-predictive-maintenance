"""Stage 3 tests for Forecaster baselines, metrics, engine-equal aggregation, and harness."""

from __future__ import annotations

import logging
from typing import Iterable

import numpy as np
import pandas as pd
import pytest

from src.data.unified import load_unified_cmapss
from src.data.windows import LazyWindowStore
from src.eval.aggregation import EngineErrorAccumulator, aggregate_engine_equal_scalar
from src.eval.harness import run_evaluation
from src.eval.metrics import compute_mae, compute_mape, compute_rmse, to_original_scale
from src.models.base import Forecaster
from src.models.baselines import LinearTrendForecaster, PersistenceForecaster


class _InputRecorderForecaster(Forecaster):
    """Test helper capturing exact input batches X and returning pre-supplied Y."""

    def __init__(self, expected_y: np.ndarray) -> None:
        super().__init__(name="spy_oracle", params={})
        self.expected_y = expected_y
        self.captured_x: list[np.ndarray] = []
        self._offset = 0

    def fit(
        self,
        train_data: Iterable[tuple[np.ndarray, ...]],
        val_data: Iterable[tuple[np.ndarray, ...]] | None = None,
    ) -> _InputRecorderForecaster:
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        self.captured_x.append(X.copy())
        n = len(X)
        out = self.expected_y[self._offset : self._offset + n]
        self._offset += n
        return out


def test_metrics_hand_computed_and_mape_warning(caplog: pytest.LogCaptureFixture) -> None:
    y_true = np.array([1.0, 2.0, -3.0, 5.0])
    y_pred = np.array([2.0, 0.0, -1.0, 5.0])
    # Errors: [1, -2, 2, 0] -> MAE = 5/4 = 1.25; MSE = (1+4+4+0)/4 = 2.25 -> RMSE = 1.5
    assert compute_mae(y_true, y_pred) == pytest.approx(1.25, rel=1e-12)
    assert compute_rmse(y_true, y_pred) == pytest.approx(1.5, rel=1e-12)

    yt_mape = np.array([0.01, 2.0, -4.0])
    yp_mape = np.array([0.50, 2.5, -3.0])
    with caplog.at_level(logging.WARNING, logger="hankel_vs_lstm"):
        mape_val, n_excl = compute_mape(yt_mape, yp_mape, eps=0.1, warn=True)
    assert n_excl == 1
    assert mape_val == pytest.approx(25.0, rel=1e-12)
    assert any("unreliable for near-zero" in rec.message for rec in caplog.records)


def test_persistence_repeats_last_input_cycle() -> None:
    rng = np.random.default_rng(7)
    x = rng.normal(size=(8, 30, 15)).astype(np.float32)

    model = PersistenceForecaster(max_horizon=20, n_target_features=12)
    model.fit([])
    preds = model.predict(x)

    assert preds.shape == (8, 20, 12)
    assert preds.dtype == np.float32
    for h in range(20):
        assert np.array_equal(preds[:, h, :], x[:, -1, :12])


def test_linear_trend_recovers_noiseless_line_exactly() -> None:
    # Build exact lines y(t) = intercept + slope * t over t = 0..49
    t_all = np.arange(50, dtype=np.float64)[None, :, None]
    intercepts = np.array([[[0.2, -1.5, 3.0, 0.0]], [[1.0, 0.5, -0.4, 2.2]]])
    slopes = np.array([[[0.03, -0.05, 0.0, 0.12]], [[-0.02, 0.08, 0.01, -0.04]]])
    series = intercepts + slopes * t_all

    x_in = series[:, :30, :].astype(np.float32)
    y_true = series[:, 30:50, :].astype(np.float32)

    model = LinearTrendForecaster(k=10, max_horizon=20)
    model.fit([])
    preds = model.predict(x_in)

    assert preds.shape == (2, 20, 4)
    assert preds.dtype == np.float32
    assert np.allclose(preds, y_true, atol=1e-5, rtol=1e-5)


def test_engine_equal_weighting_differs_from_window_weighting() -> None:
    # Engine A: 2 windows with error 0.1; Engine B: 100 windows with error 1.0
    errs = np.array([0.1] * 2 + [1.0] * 100, dtype=np.float64)
    uids = ["eng_A"] * 2 + ["eng_B"] * 100

    eq_mean, per_eng = aggregate_engine_equal_scalar(errs, uids, squared=False)
    win_mean = float(errs.mean())
    assert per_eng["eng_A"] == pytest.approx(0.1)
    assert per_eng["eng_B"] == pytest.approx(1.0)
    assert eq_mean == pytest.approx(0.55)
    assert abs(eq_mean - win_mean) > 0.40

    # Verify EngineErrorAccumulator matches exact engine-equal RMSE
    acc = EngineErrorAccumulator(horizon=2, sensor_cols=["s1", "s2"], mape_eps=0.01)
    y_true = np.ones((102, 2, 2), dtype=np.float64)
    y_pred = y_true.copy()
    y_pred[:2] += 0.1
    y_pred[2:] += 1.0
    meta = pd.DataFrame({
        "dataset": ["FD001"] * 102,
        "source": ["train_full"] * 102,
        "engine_uid": uids,
    })
    acc.update(y_true, y_pred, meta)
    summary_df, pe_df = acc.to_tables(horizons_at=[1, 2], horizons_cum=[1, 2], per_engine_horizons=[1, 2])
    rmse_h1 = summary_df[(summary_df["metric"] == "rmse") & (summary_df["horizon"] == 1)]["value"].iloc[0]
    win_pooled_rmse = float(np.sqrt(np.mean((y_true - y_pred) ** 2)))
    assert rmse_h1 == pytest.approx(0.55, rel=1e-12)
    assert abs(rmse_h1 - win_pooled_rmse) > 0.40
    assert len(pe_df[pe_df["metric"] == "rmse"]) == 4  # 2 engines x 2 horizons


def test_noise_sigma_targets_untouched_and_test_guard() -> None:
    df = load_unified_cmapss()
    store = LazyWindowStore(seed=0, sensor_set="default", unified_df=df)

    # Guard: split='test' must raise PermissionError unless allow_test=True
    p_model = PersistenceForecaster(max_horizon=20, n_target_features=store.n_sensor_features)
    with pytest.raises(PermissionError, match="allow_test=True"):
        run_evaluation(p_model, split="test", seed=0, scope="FD001", store=store)

    # Grab clean FD001 val subset
    x_clean, y_clean, _ = store.get_arrays(split="val", filters={"dataset": "FD001"}, horizon=20)
    spy = _InputRecorderForecaster(expected_y=y_clean)

    summary_df, _ = run_evaluation(
        model=spy,
        split="val",
        seed=0,
        scope="FD001",
        noise_sigma=0.25,
        store=store,
        noise_seed=123,
    )
    x_received = np.concatenate(spy.captured_x, axis=0)
    added_noise = x_received - x_clean
    assert abs(float(added_noise.std()) - 0.25) < 0.01

    # Because spy returned clean Y_clean and harness kept targets clean, RMSE == 0.0
    rmse_h20 = summary_df[(summary_df["metric"] == "rmse") & (summary_df["horizon"] == 20)]["value"].iloc[0]
    assert rmse_h20 == pytest.approx(0.0, abs=1e-7)

    # Verify grouping by life_fraction_stage and regime_id works cleanly
    sum_stage, _ = run_evaluation(
        p_model, split="val", seed=0, scope="FD002", store=store, group_by=("life_fraction_stage",)
    )
    assert set(sum_stage["life_fraction_stage"].unique()) == {"early", "mid", "late"}


def test_original_scale_inverse_transform_matches_manual_computation() -> None:
    df = load_unified_cmapss()
    store = LazyWindowStore(seed=0, sensor_set="default", unified_df=df)
    x_val, y_val, reg_val = store.get_arrays(
        split="val", filters={"dataset": "FD002"}, horizon=20, max_windows=32
    )
    model = PersistenceForecaster(max_horizon=20, n_target_features=store.n_sensor_features)
    preds = model.predict(x_val)

    yt_orig, yp_orig = to_original_scale(
        y_val, preds, reg_val, store.scaler_params, store.sensor_cols
    )

    # Manually invert every element using true target_regime_ids and scaler JSON
    manual_yt = np.empty_like(yt_orig)
    manual_yp = np.empty_like(yp_orig)
    for n in range(y_val.shape[0]):
        for h in range(y_val.shape[1]):
            r_key = str(int(reg_val[n, h]))
            for j, scol in enumerate(store.sensor_cols):
                p = store.scaler_params["sensors"][r_key][scol]
                manual_yt[n, h, j] = float(y_val[n, h, j]) * p["scale"] + p["min"]
                manual_yp[n, h, j] = float(preds[n, h, j]) * p["scale"] + p["min"]

    assert np.allclose(yt_orig, manual_yt, atol=1e-12, rtol=1e-12)
    assert np.allclose(yp_orig, manual_yp, atol=1e-12, rtol=1e-12)
