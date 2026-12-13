"""Stage 7D unit and leakage tests: bootstrap CI, train-only noise floor, retuning zero-test-leakage, excess error."""

from __future__ import annotations

import copy

import numpy as np
import pandas as pd

from experiments.eval_common import compute_pooled_train_sensor_stds, paired_bootstrap_ci
from experiments.exp2_training_fraction import tune_global_dmd_on_val, tune_lstm_on_val
from experiments.noise_floor import (
    compute_excess_error,
    compute_skill_vs_persistence,
    ensure_split_and_store_for_seed,
    estimate_noise_floor_from_train_engines,
)
from src.data.loader import OP_SETTING_COLS, SENSOR_COLS
from src.data.splits import load_split
from src.data.unified import load_unified_cmapss
from src.data.windows import LazyWindowStore
from src.utils.config import load_config


def test_bootstrap_helper_constructed() -> None:
    """Verify paired_bootstrap_ci on clearly nonzero vs zero-spanning constructed arrays."""
    diffs_neg = np.array([-0.10, -0.12, -0.09, -0.11, -0.105, -0.095], dtype=np.float64)
    mu1, lo1, hi1, excl1 = paired_bootstrap_ci(diffs_neg, n_resamples=2000, seed=2026)
    assert abs(mu1 - float(diffs_neg.mean())) < 1e-12
    assert lo1 < mu1 < hi1 < 0.0
    assert excl1 is True

    # Determinism check
    mu1b, lo1b, hi1b, excl1b = paired_bootstrap_ci(diffs_neg, n_resamples=2000, seed=2026)
    assert (mu1, lo1, hi1, excl1) == (mu1b, lo1b, hi1b, excl1b)

    diffs_zero = np.array([-0.10, 0.10, -0.05, 0.05, -0.08, 0.08], dtype=np.float64)
    _, lo2, hi2, excl2 = paired_bootstrap_ci(diffs_zero, n_resamples=2000, seed=2026)
    assert lo2 < 0.0 < hi2
    assert excl2 is False


def test_excess_error_and_skill_hand_computed() -> None:
    """Verify excess_error = sqrt(max(RMSE^2 - floor^2, 0)) and skill = 1 - RMSE/RMSE_pers."""
    ex, ex_lo, ex_hi = compute_excess_error(0.05, 0.03, sensitivity_pct=0.10)
    assert abs(ex - 0.04) < 1e-12
    assert abs(ex_lo - np.sqrt(0.05**2 - (0.03 * 1.1) ** 2)) < 1e-12
    assert abs(ex_hi - np.sqrt(0.05**2 - (0.03 * 0.9) ** 2)) < 1e-12
    assert ex_lo < ex < ex_hi

    # Sub-floor clamping
    ex_sub, lo_sub, hi_sub = compute_excess_error(0.02, 0.03, sensitivity_pct=0.10)
    assert (ex_sub, lo_sub, hi_sub) == (0.0, 0.0, 0.0)

    # Skill vs persistence
    sk = compute_skill_vs_persistence(0.06, 0.10)
    assert abs(sk - 0.40) < 1e-12


def test_noise_floor_uses_only_train_engines() -> None:
    """Corrupting val and test engines must leave train-only noise floor bit-for-bit identical."""
    rng = np.random.default_rng(123)
    rows = []
    sensors = list(SENSOR_COLS[:4])
    split = {"train": [], "val": [], "test": []}

    for idx in range(8):
        uid = f"FD001_{idx + 1}"
        if idx < 4:
            split["train"].append(uid)
        elif idx < 6:
            split["val"].append(uid)
        else:
            split["test"].append(uid)
        for cyc in range(1, 35):
            row = {
                "engine_uid": uid,
                "dataset": "FD001",
                "source": "train_full",
                "cycle": cyc,
                "observed": True,
                "regime_id": 0,
            }
            for o in OP_SETTING_COLS:
                row[o] = 0.0
            for s in SENSOR_COLS:
                row[s] = 100.0 + 0.2 * cyc + float(rng.normal(0.0, 0.5))
            rows.append(row)

    df_clean = pd.DataFrame(rows)
    nf_clean = estimate_noise_floor_from_train_engines(
        seeds=(0,),
        smoother_window=7,
        smoother_polyorder=1,
        sensitivity_pct=0.10,
        df_override=df_clean,
        split_overrides={0: split},
        sensor_cols_override=sensors,
        save_csv=False,
    )

    df_corrupt = df_clean.copy()
    mask_vt = df_corrupt["engine_uid"].isin(set(split["val"]) | set(split["test"]))
    for s in sensors:
        df_corrupt.loc[mask_vt, s] = 99999.0 + rng.uniform(-5000.0, 5000.0, size=int(mask_vt.sum()))

    nf_corrupt = estimate_noise_floor_from_train_engines(
        seeds=(0,),
        smoother_window=7,
        smoother_polyorder=1,
        sensitivity_pct=0.10,
        df_override=df_corrupt,
        split_overrides={0: split},
        sensor_cols_override=sensors,
        save_csv=False,
    )

    for col in ("floor_smoother", "floor_first_diff", "floor_low", "floor_high"):
        np.testing.assert_allclose(nf_clean[col].to_numpy(), nf_corrupt[col].to_numpy(), atol=1e-12, rtol=1e-12)


def test_exp2_retuning_never_reads_test_engines() -> None:
    """Poisoning test-engine trajectories in memory must not alter VAL-retuned hyperparameters or weights."""
    df = load_unified_cmapss()
    split = load_split("data/splits/cmapss_unified_split_seed0.json")
    store_clean = LazyWindowStore(seed=0, sensor_set="default", unified_df=df)

    # Create a poisoned store where ONLY test-engine arrays are massively corrupted
    df_poison = df.copy()
    test_mask = df_poison["engine_uid"].isin(set(split["test"]))
    for col in store_clean.sensor_cols:
        df_poison.loc[test_mask, col] = 1e6
    store_poison = LazyWindowStore(
        seed=0,
        sensor_set="default",
        unified_df=df_poison,
        split_dict=copy.deepcopy(split),
        scaler_params=copy.deepcopy(store_clean.scaler_params),
    )

    # Small 5% train subset + val
    pct5_uids = sorted(str(u) for u in split["train_subsets"]["5"])
    base_cfg = load_config("configs/base.yaml")
    lstm_cfg = load_config("configs/lstm_best.yaml")
    exp7d = load_config("configs/experiments_7d.yaml")

    for st in (store_clean, store_poison):
        assert {str(t["engine_uid"]) for t in st.iter_engine_trajectories("train")}.isdisjoint(set(split["test"]))

    def _run_retune(st: LazyWindowStore):
        tr_trajs = [t for t in st.iter_engine_trajectories("train") if str(t["engine_uid"]) in set(pct5_uids)]
        x_tr, y_tr, _ = st.get_arrays(split="train", horizon=20, stride=1, shuffle=False, filters={"engine_uids": pct5_uids})
        val_idx = st.build_window_index(horizon=20, split="val")
        val_pos = [np.asarray(p, dtype=np.int64) for _, p in val_idx.groupby("engine_uid", sort=False).indices.items()]
        x_va, y_va, _ = st.get_arrays(split="val", horizon=20, stride=1, shuffle=False)
        ds_va = val_idx["dataset"].tolist()

        dmd_m, dmd_info = tune_global_dmd_on_val(
            train_trajs=tr_trajs,
            x_val_tune=x_va,
            y_val_tune=y_va,
            ds_val_tune=ds_va,
            val_tune_eng_positions=val_pos,
            dmd_grid=exp7d["exp2_training_fraction"]["dmd_tune_grid"],
            max_h=20,
            n_target_features=st.n_sensor_features,
            quick=True,
        )
        lstm_m, lstm_info = tune_lstm_on_val(
            x_tr=x_tr,
            y_tr=y_tr,
            x_va=x_va,
            y_va=y_va,
            val_eng_positions=val_pos,
            lstm_grid=exp7d["exp2_training_fraction"]["lstm_tune_grid"],
            base_lstm_cfg=lstm_cfg,
            seed=0,
            max_h=20,
            n_features=st.n_sensor_features,
            quick=True,
        )
        return dmd_info, lstm_info, dmd_m.predict(x_va[:16], datasets=ds_va[:16]), lstm_m.predict(x_va[:16])

    d1, l1, pd1, pl1 = _run_retune(store_clean)
    d2, l2, pd2, pl2 = _run_retune(store_poison)

    assert d1["q"] == d2["q"] and d1["rank"] == d2["rank"] and d1["reg"] == d2["reg"]
    assert l1["hidden_size"] == l2["hidden_size"] and l1["dropout"] == l2["dropout"] and l1["learning_rate"] == l2["learning_rate"]
    np.testing.assert_allclose(pd1, pd2, atol=1e-6)
    np.testing.assert_allclose(pl1, pl2, atol=1e-5)


def test_extra_seed_split_and_pooled_stds(tmp_path) -> None:
    """Verify auto-generated stratified split and pooled train stds for extra seeds >= 5."""
    split_dict, store, _ = ensure_split_and_store_for_seed(seed=5, extra_dir=tmp_path / "extra_splits")
    assert set(split_dict["train"]).isdisjoint(set(split_dict["val"]))
    assert set(split_dict["train"]).isdisjoint(set(split_dict["test"]))
    assert set(split_dict["val"]).isdisjoint(set(split_dict["test"]))
    pooled_stds = compute_pooled_train_sensor_stds(seed=5, sensor_cols=store.sensor_cols, split_dict=split_dict)
    assert len(pooled_stds) == len(store.sensor_cols)
    assert all(v > 0.0 for v in pooled_stds.values())

