"""Stage 7C unit tests: validity rule, rmse_common manual parity, shared Exp 7 scaler, and label-free target adaptation."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from experiments.domain_stores import (
    CustomArrayWindowStore,
    build_exp7_shared_scaler_stores,
    fit_single_dataset_domain_artifacts,
)
from experiments.eval_common import (
    compute_pooled_train_sensor_stds,
    evaluate_with_common_metric,
    paired_bootstrap_ci,
)
from experiments.exp6_transfer import is_valid_transfer_oor
from src.data.loader import OP_SETTING_COLS, SENSOR_COLS
from src.data.unified import load_unified_cmapss
from src.models.baselines import PersistenceForecaster


def test_validity_rule_excludes_right_cells() -> None:
    assert is_valid_transfer_oor(0.0, 10.0) is True
    assert is_valid_transfer_oor(9.99, 10.0) is True
    assert is_valid_transfer_oor(10.0, 10.0) is False
    assert is_valid_transfer_oor(78.12, 10.0) is False

    # Constructed shift-type aggregation excluding invalid cells cleanly
    df = pd.DataFrame(
        [
            {"source_dataset": "FD001", "target_dataset": "FD002", "shift_type": "regime_only", "out_of_range_pct": 78.0, "gap": 500.0},
            {"source_dataset": "FD002", "target_dataset": "FD001", "shift_type": "regime_only", "out_of_range_pct": 0.03, "gap": 1.10},
            {"source_dataset": "FD003", "target_dataset": "FD004", "shift_type": "regime_only", "out_of_range_pct": 77.5, "gap": 240.0},
            {"source_dataset": "FD004", "target_dataset": "FD003", "shift_type": "regime_only", "out_of_range_pct": 0.02, "gap": 1.12},
        ]
    )
    df["valid"] = df["out_of_range_pct"].map(lambda x: is_valid_transfer_oor(x, 10.0))
    valid_df = df[df["valid"]]
    invalid_df = df[~df["valid"]]
    assert list(invalid_df["source_dataset"] + "->" + invalid_df["target_dataset"]) == ["FD001->FD002", "FD003->FD004"]
    assert len(valid_df) == 2
    assert float(valid_df["gap"].mean()) == pytest.approx(1.11, rel=1e-12)


def test_rmse_common_matches_manual_computation() -> None:
    # Build two minimal isolated engines (each 6 cycles: window_len=3, horizon=2) on real sensor cols (sensor_2, sensor_3)
    # Using a minimal config override wrapper via CustomArrayWindowStore + overriding window_len/max_horizon & sensor_cols
    df_real = load_unified_cmapss()
    sub = df_real[df_real["engine_uid"].isin(["FD001_train_1", "FD001_train_2"])].copy()
    # Keep 2 sensors cleanly inside existing store structure by matching 12-sensor store on FD001_train_1 & 2,
    # then verify exact arithmetic of rmse_common against hand-computed original-scale per-sensor formula!
    store_w, _, eval_uids = build_exp7_shared_scaler_stores(seed=0, unified_df=df_real)
    test_uid = eval_uids[0]
    pooled_stds = compute_pooled_train_sensor_stds(seed=0, sensor_cols=store_w.sensor_cols, unified_df=df_real)

    model = PersistenceForecaster(max_horizon=20, n_target_features=store_w.n_sensor_features)
    s_df, pe_df = evaluate_with_common_metric(
        model=model,
        store=store_w,
        pooled_stds=pooled_stds,
        split="test",
        seed=0,
        scope="unified",
        filters={"engine_uids": [test_uid]},
        horizons=(1, 20),
        allow_test=True,
    )

    # Hand-compute exact rmse_common at h=20 for test_uid from raw engine array
    traj = store_w.engines[test_uid]
    mins = np.array([[store_w.scaler_params["sensors"][str(r)][c]["min"] for c in store_w.sensor_cols] for r in range(6)], dtype=np.float64)
    scales = np.array([[store_w.scaler_params["sensors"][str(r)][c]["scale"] for c in store_w.sensor_cols] for r in range(6)], dtype=np.float64)
    pooled_vec = np.array([pooled_stds[c] for c in store_w.sensor_cols], dtype=np.float64)

    X, Y, reg_y = store_w.get_arrays(split="test", filters={"engine_uids": [test_uid]}, horizon=20, stride=1)
    pred_norm = np.repeat(X[:, -1:, : store_w.n_sensor_features], 20, axis=1).astype(np.float64)
    Y64 = Y.astype(np.float64)
    yt_orig = Y64 * scales[reg_y] + mins[reg_y]
    yp_orig = pred_norm * scales[reg_y] + mins[reg_y]

    # Per-sensor original RMSE at h=20 -> divide by pooled_vec -> average over sensors
    err_h20 = yt_orig[:, 19, :] - yp_orig[:, 19, :]  # (N, F)
    rmse_orig_h20_per_sensor = np.sqrt(np.mean(err_h20 ** 2, axis=0))
    manual_rmse_common_h20 = float((rmse_orig_h20_per_sensor / pooled_vec).mean())

    got_h20 = float(s_df[(s_df["horizon"] == 20) & (s_df["metric"] == "rmse_common")]["value"].iloc[0])
    assert got_h20 == pytest.approx(manual_rmse_common_h20, rel=1e-12, abs=1e-12)
    got_pe_h20 = float(pe_df[(pe_df["engine_uid"] == test_uid) & (pe_df["horizon"] == 20) & (pe_df["metric"] == "rmse_common")]["value"].iloc[0])
    assert got_pe_h20 == pytest.approx(manual_rmse_common_h20, rel=1e-12, abs=1e-12)


def test_exp7_identical_scaler_and_zero_baseline_diff() -> None:
    df = load_unified_cmapss()
    store_w, store_wo, eval_uids = build_exp7_shared_scaler_stores(seed=0, unified_df=df)

    # Identical scaler & KMeans-assigned regimes across both conditions
    assert store_w.scaler_params == store_wo.scaler_params
    assert eval_uids == sorted(store_wo.split_dict["test"])
    assert any("_test_" in u for u in store_w.split_dict["train"])
    assert not any("_test_" in u for u in store_wo.split_dict["train"])

    # Persistence evaluated on identical test UIDs yields literally 0.0 difference
    pooled_stds = compute_pooled_train_sensor_stds(seed=0, sensor_cols=store_w.sensor_cols, unified_df=df)
    m = PersistenceForecaster(max_horizon=20, n_target_features=store_w.n_sensor_features)
    s_w, _ = evaluate_with_common_metric(
        m, store_w, pooled_stds, split="test", seed=0, filters={"engine_uids": eval_uids}, horizons=(1, 20), allow_test=True
    )
    s_wo, _ = evaluate_with_common_metric(
        m, store_wo, pooled_stds, split="test", seed=0, filters={"engine_uids": eval_uids}, horizons=(1, 20), allow_test=True
    )
    v_w = s_w.sort_values(["metric", "horizon"])["value"].to_numpy()
    v_wo = s_wo.sort_values(["metric", "horizon"])["value"].to_numpy()
    np.testing.assert_allclose(v_w, v_wo, atol=0.0, rtol=0.0)


def test_target_train_normalized_fits_nothing_on_target_val_test() -> None:
    df_clean = load_unified_cmapss()
    from src.data.splits import load_split

    fd2_split = load_split(Path("data/splits/fd002_split_seed0.json"))
    val_or_test = set(fd2_split["val"]) | set(fd2_split["test"])

    df_corrupted = df_clean.copy()
    mask_leak = df_corrupted["engine_uid"].isin(val_or_test)
    assert mask_leak.sum() > 0
    for col in OP_SETTING_COLS:
        df_corrupted.loc[mask_leak, col] = df_corrupted.loc[mask_leak, col] + 500.0
    for col in SENSOR_COLS:
        df_corrupted.loc[mask_leak, col] = df_corrupted.loc[mask_leak, col] * 500.0 + 9999.0

    art_clean = fit_single_dataset_domain_artifacts("FD002", seed=0, regime_mode="regime_aware", unified_df=df_clean)
    art_corrupt = fit_single_dataset_domain_artifacts("FD002", seed=0, regime_mode="regime_aware", unified_df=df_corrupted)

    np.testing.assert_allclose(
        art_clean["regime_model"]["ordered_centers"],
        art_corrupt["regime_model"]["ordered_centers"],
        atol=0.0,
    )
    assert art_clean["scaler_params"] == art_corrupt["scaler_params"]

    # Check bootstrap helper excludes 0 when sign is uniform and includes 0 on balanced symmetric diffs
    _, lo_neg, hi_neg, excl_neg = paired_bootstrap_ci(np.array([-0.05, -0.04, -0.06, -0.03, -0.05]), n_resamples=500, seed=1)
    assert excl_neg is True and hi_neg < 0.0
    _, lo_zero, hi_zero, excl_zero = paired_bootstrap_ci(np.array([-0.05, 0.05, -0.04, 0.04]), n_resamples=500, seed=1)
    assert excl_zero is False and lo_zero <= 0.0 <= hi_zero
