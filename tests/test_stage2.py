"""Stage 2 unit and integration tests for regimes, scaling, sensors, and lazy windows."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.data.loader import OP_SETTING_COLS, SENSOR_COLS
from src.data.regimes import fit_and_assign_regimes
from src.data.scaling import (
    fit_regime_minmax_scaler,
    inverse_transform_sensors,
    load_scaler,
    transform_sensors,
)
from src.data.sensors import load_selected_sensors
from src.data.splits import load_split
from src.data.unified import load_unified_cmapss
from src.data.windows import LazyWindowStore
from src.utils.config import load_config, resolve_path


def test_regimes_structure_and_determinism() -> None:
    cfg = load_config()
    splits_dir = resolve_path(cfg, "splits_dir")
    df = load_unified_cmapss()
    split0 = load_split(splits_dir / "cmapss_unified_split_seed0.json")

    df_a, sum_a = fit_and_assign_regimes(df, split0["train"], seed=0, n_regimes=6, n_init=20)
    df_b, sum_b = fit_and_assign_regimes(df, split0["train"], seed=0, n_regimes=6, n_init=20)

    assert np.array_equal(df_a["regime_id"].to_numpy(), df_b["regime_id"].to_numpy())
    for ca, cb in zip(sum_a["centroids"], sum_b["centroids"]):
        assert ca["regime_id"] == cb["regime_id"]
        for k in ("op_setting_1", "op_setting_2", "op_setting_3"):
            assert ca[k] == pytest.approx(cb[k], abs=1e-12)

    # FD001 and FD003 use 1 shared regime; FD002 and FD004 use all 6
    assert df_a[df_a["dataset"] == "FD001"]["regime_id"].nunique() == 1
    assert df_a[df_a["dataset"] == "FD003"]["regime_id"].nunique() == 1
    assert (
        set(df_a[df_a["dataset"] == "FD001"]["regime_id"].unique())
        == set(df_a[df_a["dataset"] == "FD003"]["regime_id"].unique())
    )
    assert df_a[df_a["dataset"] == "FD002"]["regime_id"].nunique() == 6
    assert df_a[df_a["dataset"] == "FD004"]["regime_id"].nunique() == 6
    assert sum_a["separation_ratio"] > 100.0


def test_scaler_and_regimes_invariant_to_val_test_mutations() -> None:
    cfg = load_config()
    splits_dir = resolve_path(cfg, "splits_dir")
    df = load_unified_cmapss()
    split0 = load_split(splits_dir / "cmapss_unified_split_seed0.json")
    train_set = set(split0["train"])

    df_orig_reg, sum_orig = fit_and_assign_regimes(df, train_set, seed=0, n_regimes=6, n_init=20)
    scaler_orig = fit_regime_minmax_scaler(df_orig_reg, train_set, seed=0, n_regimes=6, eps=1e-8)

    # Corrupt all val and test operating settings and sensor readings
    df_corrupt = df.copy()
    non_train_mask = ~df_corrupt["engine_uid"].isin(train_set)
    df_corrupt.loc[non_train_mask, OP_SETTING_COLS] = 9999.0
    df_corrupt.loc[non_train_mask, SENSOR_COLS] = -9999.0

    df_corr_reg, sum_corr = fit_and_assign_regimes(
        df_corrupt, train_set, seed=0, n_regimes=6, n_init=20, verify_structure=False
    )
    scaler_corr = fit_regime_minmax_scaler(df_corr_reg, train_set, seed=0, n_regimes=6, eps=1e-8)

    for ca, cb in zip(sum_orig["centroids"], sum_corr["centroids"]):
        assert ca["regime_id"] == cb["regime_id"]
        for k in ("op_setting_1", "op_setting_2", "op_setting_3"):
            assert ca[k] == pytest.approx(cb[k], abs=1e-12)
    assert scaler_orig["sensors"] == scaler_corr["sensors"]
    assert scaler_orig["op_settings"] == scaler_corr["op_settings"]


def test_inverse_transform_round_trip_with_regimes_within_1e8() -> None:
    cfg = load_config()
    splits_dir = resolve_path(cfg, "splits_dir")
    scalers_dir = resolve_path(cfg, "processed_dir") / "scalers"
    df = load_unified_cmapss()
    split0 = load_split(splits_dir / "cmapss_unified_split_seed0.json")

    df_reg, _ = fit_and_assign_regimes(df, split0["train"], seed=0, n_regimes=6, n_init=20)
    scaler = load_scaler(scalers_dir / "scaler_seed0.json")

    # 2D row-wise round-trip across all 6 regimes on FD004 test engines
    sample = df_reg[df_reg["dataset"] == "FD004"].iloc[:500]
    raw_2d = sample[SENSOR_COLS].to_numpy(dtype=np.float64)
    reg_1d = sample["regime_id"].to_numpy(dtype=np.int64)
    scaled_2d = transform_sensors(raw_2d, reg_1d, scaler, SENSOR_COLS)
    rec_2d = inverse_transform_sensors(scaled_2d, reg_1d, scaler, SENSOR_COLS)
    assert np.max(np.abs(raw_2d - rec_2d)) < 1e-8

    # 3D (N, horizon, F) target-horizon round-trip
    raw_3d = raw_2d[:400].reshape(20, 20, len(SENSOR_COLS))
    reg_2d = reg_1d[:400].reshape(20, 20)
    scaled_3d = transform_sensors(raw_3d, reg_2d, scaler, SENSOR_COLS)
    rec_3d = inverse_transform_sensors(scaled_3d, reg_2d, scaler, SENSOR_COLS)
    assert np.max(np.abs(raw_3d - rec_3d)) < 1e-8


def test_window_index_boundaries_disjoint_splits_and_truncated_limits() -> None:
    cfg = load_config()
    df = load_unified_cmapss()
    store = LazyWindowStore(seed=0, sensor_set="default", unified_df=df)
    idx_df = store.build_window_index(horizon=20, stride_train=1, stride_eval=1)

    # No engine appears in more than one split's index table
    tr_uids = set(idx_df[idx_df["split"] == "train"]["engine_uid"])
    va_uids = set(idx_df[idx_df["split"] == "val"]["engine_uid"])
    te_uids = set(idx_df[idx_df["split"] == "test"]["engine_uid"])
    assert tr_uids.isdisjoint(va_uids)
    assert tr_uids.isdisjoint(te_uids)
    assert va_uids.isdisjoint(te_uids)

    # Truncated engines never exceed their last observed cycle
    last_obs_map = df.groupby("engine_uid")["cycle"].max().to_dict()
    trunc_idx = idx_df[idx_df["source"] == "test_truncated"]
    assert not trunc_idx.empty
    for uid, end_c in zip(trunc_idx["engine_uid"], trunc_idx["window_end_cycle"]):
        assert int(end_c) + 20 <= int(last_obs_map[uid])

    # Engines shorter than window_len + horizon (50) produce 0 windows
    short_uids = {uid for uid, max_c in last_obs_map.items() if int(max_c) < 50}
    assert len(short_uids) == 54
    assert short_uids.isdisjoint(set(idx_df["engine_uid"].unique()))

    # Window end cycles start at window_len=30 and increment consecutively by stride=1
    for _, grp in idx_df.groupby("engine_uid", sort=False):
        ends = grp["window_end_cycle"].to_numpy()
        assert ends[0] == 30
        assert np.array_equal(ends, np.arange(30, ends[0] + len(ends)))


def test_hand_checked_windows_fd001_and_fd002() -> None:
    cfg = load_config()
    scalers_dir = resolve_path(cfg, "processed_dir") / "scalers"
    splits_dir = resolve_path(cfg, "splits_dir")
    df = load_unified_cmapss()
    split0 = load_split(splits_dir / "cmapss_unified_split_seed0.json")
    df_reg, _ = fit_and_assign_regimes(df, split0["train"], seed=0, n_regimes=6, n_init=20)
    scaler = load_scaler(scalers_dir / "scaler_seed0.json")
    selected = load_selected_sensors("default")

    store = LazyWindowStore(seed=0, sensor_set="default", unified_df=df)

    for ds in ("FD001", "FD002"):
        # Pick the first train_full engine of this dataset in the train split
        uid = sorted(u for u in split0["train"] if u.startswith(f"{ds}_train_"))[0]
        x, y, reg_y = store.get_arrays(
            split="train",
            filters={"engine_uids": [uid]},
            horizon=20,
            stride=1,
        )
        raw_eng = df_reg[df_reg["engine_uid"] == uid].sort_values("cycle")
        assert len(raw_eng) >= 50

        # Window 0 covers input cycles 1..30 and target cycles 31..50
        expected_x = transform_sensors(
            raw_eng[selected].iloc[0:30].to_numpy(dtype=np.float64),
            raw_eng["regime_id"].iloc[0:30].to_numpy(dtype=np.int64),
            scaler,
            selected,
        ).astype(np.float32)
        expected_y = transform_sensors(
            raw_eng[selected].iloc[30:50].to_numpy(dtype=np.float64),
            raw_eng["regime_id"].iloc[30:50].to_numpy(dtype=np.int64),
            scaler,
            selected,
        ).astype(np.float32)
        expected_reg = raw_eng["regime_id"].iloc[30:50].to_numpy(dtype=np.int64)

        assert np.array_equal(x[0], expected_x)
        assert np.array_equal(y[0], expected_y)
        assert np.array_equal(reg_y[0], expected_reg)


def test_determinism_generator_and_include_op_settings() -> None:
    df = load_unified_cmapss()
    store_a = LazyWindowStore(seed=0, sensor_set="default", unified_df=df)
    store_b = LazyWindowStore(seed=0, sensor_set="default", unified_df=df)

    idx_a = store_a.build_window_index(horizon=20)
    idx_b = store_b.build_window_index(horizon=20)
    pd.testing.assert_frame_equal(idx_a, idx_b)

    # Generator chunks match get_arrays exactly
    x_full, y_full, r_full = store_a.get_arrays(
        split="val", filters={"dataset": "FD001"}, horizon=20, stride=1
    )
    chunks = list(
        store_a.iter_arrays(
            split="val", filters={"dataset": "FD001"}, horizon=20, stride=1, chunk_size=500
        )
    )
    assert len(chunks) > 1
    assert np.array_equal(x_full, np.concatenate([c[0] for c in chunks], axis=0))
    assert np.array_equal(y_full, np.concatenate([c[1] for c in chunks], axis=0))
    assert np.array_equal(r_full, np.concatenate([c[2] for c in chunks], axis=0))

    # include_op_settings appends 3 input features without changing Y target dimension
    store_ops = LazyWindowStore(
        seed=0, sensor_set="default", unified_df=df, include_op_settings=True
    )
    x_ops, y_ops, _ = store_ops.get_arrays(
        split="val", filters={"dataset": "FD001"}, horizon=20, max_windows=64
    )
    assert x_ops.shape == (64, 30, len(store_ops.sensor_cols) + 3)
    assert y_ops.shape == (64, 20, len(store_ops.sensor_cols))
    assert x_ops.dtype == np.float32
    assert y_ops.dtype == np.float32
