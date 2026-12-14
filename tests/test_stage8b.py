"""Stage 8B tests: per-source VAL calibration target FA hit, zero test leakage, controls."""

from __future__ import annotations

import copy

import numpy as np
import pytest

from src.data.splits import load_split
from src.data.unified import load_unified_cmapss
from src.data.windows import LazyWindowStore
from src.warning.evaluate import build_split_inference_windows
from src.warning.health_indicator import extract_split_trajectories, select_hi_variant_on_val
from src.warning.matched_fa import (
    calibrate_per_source_on_val,
    compute_hi_linear_extrapolation_windows,
    compute_window_trigger_scores,
)
from src.warning.thresholds import (
    apply_no_forecast_alarm_rule,
    compute_engine_warning_outcome,
    detect_consecutive_crossings_2d,
)


def test_trigger_scores_match_exact_alarm_rules_and_calibration_hits_target_fa() -> None:
    """Trigger scores match exact binary rules, and VAL calibration hits alpha in {0.02, 0.05, 0.10}."""
    rng = np.random.default_rng(2026)
    obs = rng.uniform(0.1, 0.9, size=80)
    end_idx = np.arange(29, 80, dtype=np.int64)
    fc = rng.uniform(0.1, 0.9, size=(len(end_idx), 20))
    for k in (1, 2, 3, 5):
        sc_fc = compute_window_trigger_scores(fc, obs, end_idx, consecutive_k=k, is_no_forecast_baseline=False)
        sc_nf = compute_window_trigger_scores(None, obs, end_idx, consecutive_k=k, is_no_forecast_baseline=True)
        for thr in (0.35, 0.55, 0.75):
            np.testing.assert_array_equal(
                sc_fc >= thr,
                detect_consecutive_crossings_2d(fc, threshold=thr, consecutive_k=k),
            )
            np.testing.assert_array_equal(
                sc_nf >= thr,
                apply_no_forecast_alarm_rule(obs, end_idx, threshold=thr, consecutive_k=k),
            )

    # Constructed 100-engine VAL cohort whose healthy max spans 0.005 .. 0.995 in steps of 0.01
    val_meta = []
    val_seqs = {}
    cycles = np.arange(1, 101, dtype=np.int64)
    lf = cycles.astype(np.float64) / 100.0
    end_i = np.arange(29, 100, dtype=np.int64)
    for i in range(100):
        uid = f"SYNTH_{i:03d}"
        hi_obs = np.full(100, 0.01 * i + 0.005, dtype=np.float64)
        # Healthy max occurs inside 30..39 (lf < 0.40); rises cleanly to 0.99 after lf=0.70
        hi_obs[70:] = np.linspace(0.75, 0.995, 30)
        fc_e = np.repeat(hi_obs[end_i][:, None], 20, axis=1)
        val_seqs[uid] = fc_e
        val_meta.append(
            {
                "engine_uid": uid,
                "dataset": "FD001",
                "source": "train_full",
                "final_cycle": 100,
                "life_total": 100,
                "end_indices": end_i,
                "eval_cycles": cycles[end_i],
                "eval_life_fraction": lf[end_i],
                "obs_hi_smooth": hi_obs,
            }
        )

    cals = calibrate_per_source_on_val(
        seed=0,
        source_name="synth_test",
        val_meta=val_meta,
        val_sequences=val_seqs,
        alphas=(0.02, 0.05, 0.10),
        k_candidates=(1, 2, 3),
        thr_grid=np.linspace(0.01, 0.99, 99),
    )
    by_alpha = {round(float(r["alpha"]), 2): r for r in cals}
    assert by_alpha[0.02]["val_engine_fa_rate"] == pytest.approx(0.02, abs=1e-12)
    assert by_alpha[0.05]["val_engine_fa_rate"] == pytest.approx(0.05, abs=1e-12)
    assert by_alpha[0.10]["val_engine_fa_rate"] == pytest.approx(0.10, abs=1e-12)


def test_matched_calibration_never_touches_test_engines() -> None:
    """Corrupting held-out TEST engines must leave VAL thresholds and consecutive-k bit-for-bit unchanged."""
    df = load_unified_cmapss()
    split = load_split("data/splits/cmapss_unified_split_seed0.json")
    store_clean = LazyWindowStore(seed=0, sensor_set="default", unified_df=df)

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

    def _calibrate_controls(st: LazyWindowStore):
        win_var, hi_models, _ = select_hi_variant_on_val(st, seed=0)
        hi_m = hi_models[win_var]
        val_trajs = extract_split_trajectories(st, "val")[:30]
        _, _, val_meta, _ = build_split_inference_windows(val_trajs, hi_model=hi_m, window_len=30, stride=1)
        extrap_seqs = {
            r["engine_uid"]: compute_hi_linear_extrapolation_windows(r["obs_hi_smooth"], r["end_indices"])
            for r in val_meta
        }
        c_nf = calibrate_per_source_on_val(0, "no_forecast_baseline", val_meta, None, alphas=(0.05,))[0]
        c_ex = calibrate_per_source_on_val(0, "hi_linear_extrapolation", val_meta, extrap_seqs, alphas=(0.05,))[0]
        return c_nf, c_ex

    c1_nf, c1_ex = _calibrate_controls(store_clean)
    c2_nf, c2_ex = _calibrate_controls(store_poison)
    assert c1_nf == c2_nf
    assert c1_ex == c2_ex


def test_ema_persistence_control_reproduces_baseline_on_synthetic_sequence() -> None:
    """Persisting baseline-smoothed HI matches no_forecast_baseline identically at k=1 and shifts by k-1 on ramps."""
    obs_smooth = np.linspace(0.10, 0.90, 81)
    end_idx = np.arange(29, 81, dtype=np.int64)
    fc_pers_ema = np.repeat(obs_smooth[end_idx][:, None], 20, axis=1)
    thr = 0.50

    # At k=1: identical bit-for-bit
    f_base_k1 = apply_no_forecast_alarm_rule(obs_smooth, end_idx, threshold=thr, consecutive_k=1)
    f_pers_k1 = detect_consecutive_crossings_2d(fc_pers_ema, threshold=thr, consecutive_k=1)
    np.testing.assert_array_equal(f_base_k1, f_pers_k1)

    # At k=3 on monotonic ramp: no_forecast waits k-1=2 extra observed cycles past single-point crossing
    f_base_k3 = apply_no_forecast_alarm_rule(obs_smooth, end_idx, threshold=thr, consecutive_k=3)
    f_pers_k3 = detect_consecutive_crossings_2d(fc_pers_ema, threshold=thr, consecutive_k=3)
    assert int(np.flatnonzero(f_pers_k3)[0]) + 2 == int(np.flatnonzero(f_base_k3)[0])


def test_hi_linear_extrapolation_uses_only_past_values_and_matches_polyfit() -> None:
    """Extrapolation control matches 10-point OLS and never depends on cycles after end_idx."""
    rng = np.random.default_rng(77)
    obs = rng.uniform(0.1, 0.7, size=65)
    end_idx = np.array([29, 45], dtype=np.int64)
    fc1 = compute_hi_linear_extrapolation_windows(obs, end_idx, lookback=10, horizon=20)

    # Exact OLS check at end_idx=29
    seg = obs[20:30]
    slope, intercept = np.polyfit(np.arange(10, dtype=np.float64), seg, 1)
    expected = slope * np.arange(10, 30, dtype=np.float64) + intercept
    np.testing.assert_allclose(fc1[0], expected, atol=1e-12, rtol=1e-12)

    # Future leak invariance: overwrite everything after cycle 29
    obs_future_poison = obs.copy()
    obs_future_poison[30:] = -99999.0
    fc2 = compute_hi_linear_extrapolation_windows(obs_future_poison, np.array([29], dtype=np.int64), lookback=10, horizon=20)
    np.testing.assert_allclose(fc1[0], fc2[0], atol=1e-12, rtol=1e-12)
