"""Stage 5 unit and integration tests for PyTorch LSTMForecaster and window streaming."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch

from src.data.windows import LazyWindowStore
from src.models.base import Forecaster
from src.models.lstm import LSTMForecaster, StreamedWindowIterable


def _make_synthetic_chunks(
    n_samples: int = 96,
    window_len: int = 30,
    horizon: int = 20,
    f_in: int = 4,
    f_out: int = 4,
    seed: int = 123,
) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    t_total = window_len + horizon
    t = np.linspace(0.0, 2.0 * np.pi, t_total, dtype=np.float32)[None, :, None]
    phases = rng.uniform(0.0, 2.0 * np.pi, size=(n_samples, 1, f_in)).astype(np.float32)
    slopes = rng.uniform(-0.02, 0.02, size=(n_samples, 1, f_in)).astype(np.float32)
    seq = 0.5 + 0.15 * np.sin(t + phases) + slopes * np.arange(t_total, dtype=np.float32)[None, :, None]
    x = seq[:, :window_len, :].astype(np.float32)
    y = seq[:, window_len:, :f_out].astype(np.float32)
    return x, y


def test_lstm_interface_output_shape_and_param_count() -> None:
    x, y = _make_synthetic_chunks(n_samples=64, window_len=30, horizon=20, f_in=15, f_out=12)
    model = LSTMForecaster(
        hidden_size=16,
        dropout=0.2,
        learning_rate=1e-3,
        max_horizon=20,
        batch_size=32,
        max_epochs=2,
        patience=2,
        seed=0,
    )
    assert isinstance(model, Forecaster)
    assert model.name == "lstm"

    # Train from a generator (one-shot iterator) to verify streaming compatibility
    fitted = model.fit(((x[i : i + 32], y[i : i + 32]) for i in range(0, 64, 32)))
    assert fitted is model

    # Exact parameter count for 1-layer LSTM(15, 16) + Linear(16, 20*12=240)
    expected_lstm = 4 * (15 * 16 + 16 * 16 + 16 + 16)
    expected_linear = 16 * 240 + 240
    assert model.n_trainable_params() == expected_lstm + expected_linear

    preds = model.predict(x[:10])
    assert preds.shape == (10, 20, 12)
    assert preds.dtype == np.float32
    assert np.all(np.isfinite(preds))

    empty_preds = model.predict(np.empty((0, 30, 15), dtype=np.float32))
    assert empty_preds.shape == (0, 20, 12)


def test_lstm_determinism_same_seed_matches_within_tolerance() -> None:
    x_tr, y_tr = _make_synthetic_chunks(n_samples=80, f_in=6, f_out=6, seed=11)
    x_va, y_va = _make_synthetic_chunks(n_samples=24, f_in=6, f_out=6, seed=22)

    m1 = LSTMForecaster(
        hidden_size=16, dropout=0.2, learning_rate=1e-3,
        max_horizon=20, batch_size=32, max_epochs=4, patience=4, seed=7,
    ).fit([(x_tr, y_tr)], [(x_va, y_va)])

    m2 = LSTMForecaster(
        hidden_size=16, dropout=0.2, learning_rate=1e-3,
        max_horizon=20, batch_size=32, max_epochs=4, patience=4, seed=7,
    ).fit([(x_tr, y_tr)], [(x_va, y_va)])

    assert m1.epochs_run_ == m2.epochs_run_ == 4
    assert m1.best_epoch_ == m2.best_epoch_
    np.testing.assert_allclose(
        [r["train_mse"] for r in m1.history_],
        [r["train_mse"] for r in m2.history_],
        atol=1e-7,
    )
    np.testing.assert_allclose(m1.predict(x_va), m2.predict(x_va), atol=1e-6)


def test_lstm_early_stopping_restores_best_weights(tmp_path: Path) -> None:
    # Construct training targets equal to 0 and val targets equal to +2, with tiny train set & high lr
    # initialized near 0 -> epoch 1 has small val error near 4, subsequent epochs overfit or shift ->
    # even simpler: construct train targets converging cleanly while val diverges after epoch 1!
    rng = np.random.default_rng(5)
    x_tr = rng.normal(0.0, 0.5, size=(64, 30, 4)).astype(np.float32)
    y_tr = np.full((64, 20, 4), 2.0, dtype=np.float32)

    # Set val target = 0.1 so as the model walks from ~0 -> 2.0 during training, val loss starts low
    # at epoch 1 and strictly increases monotonically afterward!
    x_va = rng.normal(0.0, 0.5, size=(16, 30, 4)).astype(np.float32)
    y_va = np.full((16, 20, 4), 0.1, dtype=np.float32)

    ckpt_file = tmp_path / "lstm_early_stop.pt"
    model = LSTMForecaster(
        hidden_size=16,
        dropout=0.0,
        learning_rate=5e-2,
        max_horizon=20,
        batch_size=32,
        max_epochs=15,
        patience=3,
        min_delta=1e-6,
        seed=0,
        checkpoint_path=ckpt_file,
    ).fit([(x_tr, y_tr)], [(x_va, y_va)])

    assert ckpt_file.exists()
    assert model.best_epoch_ == 1
    assert model.epochs_run_ == 4  # stopped after 3 epochs without improvement (2, 3, 4)
    assert model.history_[-1]["val_mse"] > model.best_val_loss_

    preds_va = model.predict(x_va)
    restored_val_mse = float(np.mean((preds_va - y_va) ** 2))
    np.testing.assert_allclose(restored_val_mse, model.best_val_loss_, rtol=1e-6, atol=1e-6)
    assert restored_val_mse < model.history_[-1]["val_mse"]


def test_val_data_never_enters_gradient_updates() -> None:
    x_tr, y_tr = _make_synthetic_chunks(n_samples=64, f_in=5, f_out=5, seed=31)
    x_va1, y_va1 = _make_synthetic_chunks(n_samples=16, f_in=5, f_out=5, seed=32)
    x_va2 = x_va1.copy()
    y_va2 = y_va1 + 500.0  # Extreme contamination in val targets only

    # Set patience > max_epochs so both models execute the exact same training steps
    m1 = LSTMForecaster(
        hidden_size=16, dropout=0.0, learning_rate=1e-3,
        max_horizon=20, batch_size=32, max_epochs=3, patience=10, seed=42,
    ).fit([(x_tr, y_tr)], [(x_va1, y_va1)])

    m2 = LSTMForecaster(
        hidden_size=16, dropout=0.0, learning_rate=1e-3,
        max_horizon=20, batch_size=32, max_epochs=3, patience=10, seed=42,
    ).fit([(x_tr, y_tr)], [(x_va2, y_va2)])

    # Val MSEs must reflect the +500 shift, while train MSEs & learned weights are bit-identical
    assert abs(m2.history_[0]["val_mse"] - m1.history_[0]["val_mse"]) > 1e4
    np.testing.assert_allclose(
        [r["train_mse"] for r in m1.history_],
        [r["train_mse"] for r in m2.history_],
        atol=0.0,
    )
    assert m1._module is not None and m2._module is not None
    for p1, p2 in zip(m1._module.parameters(), m2._module.parameters()):
        assert torch.equal(p1, p2)
    np.testing.assert_array_equal(m1.predict(x_va1), m2.predict(x_va1))


def test_streamed_loader_never_mixes_engines_even_when_shuffled() -> None:
    # Build minimal multi-subset store with constant, distinct sensor amplitudes per engine
    from src.data.loader import OP_SETTING_COLS, SENSOR_COLS

    specs = [
        ("FD001", "FD001_train_1", 1, 1.0, False, "train"),
        ("FD003", "FD003_train_1", 1, 20.0, False, "train"),
        ("FD002", "FD002_train_1", 1, 50.0, True, "train"),
        ("FD004", "FD004_train_1", 1, 80.0, True, "train"),
        ("FD001", "FD001_train_2", 2, 5.0, False, "val"),
        ("FD001", "FD001_train_3", 3, 6.0, False, "test"),
    ]
    rows = []
    train_uids, val_uids, test_uids = [], [], []
    for ds, uid, eid, val, multi_reg, sp in specs:
        if sp == "train":
            train_uids.append(uid)
        elif sp == "val":
            val_uids.append(uid)
        else:
            test_uids.append(uid)
        for cyc in range(1, 65):
            r_idx = (cyc % 6) if multi_reg else 0
            r = {
                "dataset": ds,
                "engine_id": eid,
                "engine_uid": uid,
                "source": "train_full",
                "cycle": cyc,
                "op_setting_1": float(r_idx * 10.0),
                "op_setting_2": float(r_idx * 0.2),
                "op_setting_3": 100.0,
                "life_total": 64,
                "life_fraction": cyc / 64.0,
                "observed": True,
            }
            for sc in SENSOR_COLS:
                r[sc] = val
            rows.append(r)

    df = pd.DataFrame(rows)
    split_dict = {"train": train_uids, "val": val_uids, "test": test_uids}
    uniform_sensor_entry = {
        "min": 0.0,
        "max": 100.0,
        "raw_range": 100.0,
        "scale": 100.0,
        "degenerate": False,
    }
    scaler = {
        "seed": 0,
        "eps": 1e-8,
        "n_regimes": 6,
        "sensor_cols": list(SENSOR_COLS),
        "op_cols": list(OP_SETTING_COLS),
        "sensors": {str(reg): {sc: dict(uniform_sensor_entry) for sc in SENSOR_COLS} for reg in range(6)},
        "degenerate_pairs": [],
        "op_settings": {oc: dict(uniform_sensor_entry) for oc in OP_SETTING_COLS},
    }

    store = LazyWindowStore(
        seed=0,
        sensor_set="default",
        unified_df=df,
        split_dict=split_dict,
        scaler_params=scaler,
    )
    stream = StreamedWindowIterable(
        store=store,
        split="train",
        horizon=20,
        stride=1,
        shuffle=True,
        seed=99,
        chunk_size=10,
    )
    total_windows = 0
    for _epoch_pass in range(2):
        pass_count = 0
        for xb, yb, _ in stream:
            assert xb.shape[1:] == (store.window_len, store.n_input_features)
            assert yb.shape[1:] == (20, store.n_sensor_features)
            for i in range(xb.shape[0]):
                combined = np.concatenate([xb[i, :, : store.n_sensor_features], yb[i]], axis=0)
                assert np.ptp(combined) < 1e-6, "Cross-engine window contamination detected!"
            pass_count += xb.shape[0]
        assert pass_count == 4 * (64 - 30 - 20 + 1)
        total_windows += pass_count
    assert total_windows == 2 * 4 * 15
