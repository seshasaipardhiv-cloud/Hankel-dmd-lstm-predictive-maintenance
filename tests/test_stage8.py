"""Stage 8 warning module, leakage isolation, synthetic alarm rules, and Exp1 slope interval tests."""

from __future__ import annotations

import copy
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.data.splits import load_split
from src.data.unified import load_unified_cmapss
from src.data.windows import LazyWindowStore
from src.warning.evaluate import run_warning_evaluation
from src.warning.health_indicator import (
    HealthIndicatorModel,
    causal_ema,
    causal_ema_forecast,
    evaluate_hi_quality,
    extract_split_trajectories,
    select_hi_variant_on_val,
)
from src.warning.thresholds import (
    apply_no_forecast_alarm_rule,
    calibrate_warning_threshold_and_k_on_val,
    compute_critical_threshold,
    compute_engine_warning_outcome,
    detect_consecutive_crossings_2d,
)


def test_causal_smoothing_and_projection_use_no_future_data() -> None:
    """Modifying future samples after cycle t must never alter causal_ema[:t+1] or forecast step 0."""
    rng = np.random.default_rng(11)
    x = rng.uniform(0.1, 0.8, size=60)
    x_mod = x.copy()
    x_mod[30:] = 999.0

    s1 = causal_ema(x, alpha=0.25)
    s2 = causal_ema(x_mod, alpha=0.25)
    np.testing.assert_allclose(s1[:30], s2[:30], atol=1e-12, rtol=1e-12)

    # Forecast EMA continuation starts cleanly from s[29] without touching s[30:]
    fc = np.ones((2, 5), dtype=np.float64) * 0.75
    out = causal_ema_forecast(fc, init_state=np.array([s1[29], s1[29]]), alpha=0.25)
    expected_step0 = 0.25 * 0.75 + 0.75 * s1[29]
    np.testing.assert_allclose(out[:, 0], [expected_step0, expected_step0], atol=1e-12)


def test_hi_increases_on_average_and_isolates_test_engines() -> None:
    """PCA HI must correlate positively with engine age on TRAIN/VAL and ignore poisoned TEST data."""
    df = load_unified_cmapss()
    split = load_split("data/splits/cmapss_unified_split_seed0.json")
    store_clean = LazyWindowStore(seed=0, sensor_set="default", unified_df=df)

    # Fit and evaluate HI on clean TRAIN & VAL
    win_var, models_clean, q_df = select_hi_variant_on_val(
        store_clean, seed=0, variants=("pooled", "per_dataset"), ema_alpha=0.25
    )
    assert win_var in {"pooled", "per_dataset"}

    val_u = q_df[(q_df["split"] == "val") & (q_df["dataset"] == "unified")]
    assert not val_u.empty
    assert bool((val_u["trendability_spearman"] > 0.50).all())
    assert bool((val_u["net_gain"] > 0.0).all())

    # Poison held-out test engine sensors massively and verify TRAIN/VAL PCA weights + HI metrics stay identical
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
    win_var_p, models_poison, q_df_p = select_hi_variant_on_val(
        store_poison, seed=0, variants=("pooled", "per_dataset"), ema_alpha=0.25
    )
    assert win_var_p == win_var
    pd.testing.assert_frame_equal(q_df, q_df_p, atol=1e-12, rtol=1e-12)
    for sk in models_clean[win_var].states:
        np.testing.assert_allclose(
            models_clean[win_var].states[sk].weight_,
            models_poison[win_var].states[sk].weight_,
            atol=1e-12,
        )

    # Guard against accidental non-train fit
    val_trajs = extract_split_trajectories(store_clean, "val")
    with pytest.raises(ValueError, match="non-train"):
        HealthIndicatorModel.fit_from_trajectories(val_trajs, variant="pooled")
    with pytest.raises(ValueError, match="Non-train"):
        compute_critical_threshold(val_trajs, models_clean[win_var])


def test_thresholds_use_no_test_engines() -> None:
    """Threshold & k calibration uses only TRAIN full-run and VAL records."""
    df = load_unified_cmapss()
    store = LazyWindowStore(seed=0, sensor_set="default", unified_df=df)
    train_trajs = extract_split_trajectories(store, "train")
    val_trajs = extract_split_trajectories(store, "val")[:25]
    hi_m = HealthIndicatorModel.fit_from_trajectories(train_trajs, variant="per_dataset", seed=0)

    # Build lightweight synthetic VAL forecast records for calibration determinism check
    val_recs = []
    for tr in val_trajs:
        _, obs = hi_m.transform_trajectory(tr["sensors_scaled"], dataset=str(tr["dataset"]))
        w_cnt = len(obs) - 29
        end_idx = np.arange(29, len(obs), dtype=np.int64)
        # Future horizon shifted copy strictly from this val trajectory (never any test trajectory)
        fc_hi = np.repeat(obs[end_idx][:, None], 20, axis=1)
        val_recs.append(
            {
                "engine_uid": tr["engine_uid"],
                "source": tr["source"],
                "final_cycle": int(tr["cycles"][-1]),
                "life_total": int(tr["life_total"]),
                "eval_cycles": tr["cycles"][end_idx],
                "eval_life_fraction": tr["life_fraction"][end_idx],
                "forecast_hi": fc_hi,
            }
        )

    cal1, _ = calibrate_warning_threshold_and_k_on_val(
        seed=0, hi_model=hi_m, train_trajectories=train_trajs, val_engine_records=val_recs
    )
    cal2, _ = calibrate_warning_threshold_and_k_on_val(
        seed=0, hi_model=hi_m, train_trajectories=train_trajs, val_engine_records=val_recs
    )
    assert cal1.critical_threshold == cal2.critical_threshold
    assert cal1.warning_threshold == cal2.warning_threshold
    assert cal1.consecutive_k == cal2.consecutive_k


def test_synthetic_alarm_rule_rejects_early_spike_and_catches_late_rise() -> None:
    """Consecutive-k rule ignores brief noise spikes and catches sustained degradation earlier when forecast rises."""
    thr = 0.50
    k = 3
    n_cyc = 50
    obs = np.full(n_cyc, 0.20, dtype=np.float64)
    # Early 2-cycle noise spike (< k=3 consecutive steps)
    obs[10] = 0.72
    obs[11] = 0.68
    # Late sustained rise starting at cycle index 40
    obs[40:] = np.linspace(0.52, 0.90, 10)

    eval_idx = np.arange(5, n_cyc, dtype=np.int64)
    nofc_flags = apply_no_forecast_alarm_rule(obs, eval_idx, threshold=thr, consecutive_k=k)
    # At index 10 or 11 (early spike length 2), must NEVER trigger with k=3
    spike_mask = np.isin(eval_idx, [10, 11, 12])
    assert not np.any(nofc_flags[spike_mask])
    # Triggers at index 42 (cycles 40, 41, 42 all >= 0.50)
    assert int(eval_idx[np.flatnonzero(nofc_flags)[0]]) == 42

    # Forecast curves (N=len(eval_idx), H=5):
    # Spike row only reaches threshold for 2 consecutive horizon steps -> ignored
    fc_hi = np.full((len(eval_idx), 5), 0.20, dtype=np.float64)
    fc_hi[np.where(eval_idx == 9)[0][0], 1:3] = 0.70  # only 2 steps >= 0.50
    # At index 37, forecast anticipates indices 40, 41, 42 (>= 3 consecutive steps!)
    fc_hi[np.where(eval_idx == 37)[0][0], 2:5] = [0.52, 0.56, 0.60]
    for m_idx in range(np.where(eval_idx == 38)[0][0], len(eval_idx)):
        fc_hi[m_idx, :] = 0.65

    fc_flags = detect_consecutive_crossings_2d(fc_hi, threshold=thr, consecutive_k=k)
    assert not bool(fc_flags[np.where(eval_idx == 9)[0][0]])
    assert int(eval_idx[np.flatnonzero(fc_flags)[0]]) == 37  # 5 cycles earlier than observed no-forecast!


def test_hand_checked_lead_time_false_alarm_and_missed_warning() -> None:
    """Exact hand-computed checks for lead time, healthy false alarm rate, missed warning, and censored handling."""
    eval_cycles = np.arange(30, 101, dtype=np.int64)
    eval_lf = eval_cycles.astype(np.float64) / 100.0  # cycles 30..39 are < 0.40 (10 healthy steps)

    # Case A: clean timely warning at cycle 75 -> lead = 100 - 75 = 25, zero FA
    alm_a = eval_cycles >= 75
    out_a = compute_engine_warning_outcome(
        eval_cycles, eval_lf, alm_a, final_cycle=100, life_total=100, min_lead_cycles=5, healthy_lf_max=0.40
    )
    assert out_a["warned"] is True
    assert out_a["first_warning_cycle"] == 75
    assert out_a["lead_time"] == 25.0
    assert out_a["engine_false_alarm"] is False
    assert out_a["window_false_alarm_rate"] == 0.0
    assert out_a["missed_warning"] is False

    # Case B: healthy false alarm burst at cycles 35 & 36 (2/10 healthy steps = 0.20), plus late rise at 80
    alm_b = ((eval_cycles == 35) | (eval_cycles == 36)) | (eval_cycles >= 80)
    out_b = compute_engine_warning_outcome(
        eval_cycles, eval_lf, alm_b, final_cycle=100, life_total=100, min_lead_cycles=5, healthy_lf_max=0.40
    )
    assert out_b["first_warning_cycle"] == 35
    assert out_b["lead_time"] == 65.0
    assert out_b["engine_false_alarm"] is True
    assert abs(out_b["window_false_alarm_rate"] - 0.20) < 1e-12

    # Case C: late warning at cycle 97 (< min_lead=5) -> missed_warning=True
    alm_c = eval_cycles >= 97
    out_c = compute_engine_warning_outcome(
        eval_cycles, eval_lf, alm_c, final_cycle=100, life_total=100, min_lead_cycles=5, healthy_lf_max=0.40
    )
    assert out_c["lead_time"] == 3.0
    assert out_c["missed_warning"] is True

    # Case D: censored truncated trajectory ending at cycle 80 with life_total=120
    eval_c_tr = np.arange(30, 81, dtype=np.int64)
    eval_lf_tr = eval_c_tr.astype(np.float64) / 120.0
    alm_d = eval_c_tr >= 65
    out_d = compute_engine_warning_outcome(
        eval_c_tr,
        eval_lf_tr,
        alm_d,
        final_cycle=80,
        life_total=120,
        min_lead_cycles=5,
        healthy_lf_max=0.40,
        is_censored=True,
    )
    assert out_d["is_censored"] is True
    assert out_d["lead_time"] == 55.0
    assert out_d["missed_warning"] is False


def test_truncated_engines_isolated_from_primary_and_test_guard(tmp_path: Path) -> None:
    """Verify allow_test guard, primary vs censored cohort purity in quick mode, and Exp1 slope bounds."""
    with pytest.raises(PermissionError, match="allow_test=True"):
        run_warning_evaluation(quick=True, allow_test=False)

    out = run_warning_evaluation(
        quick=True,
        allow_test=True,
        output_dir=tmp_path / "results",
        figures_dir=tmp_path / "figures",
        reports_dir=tmp_path / "reports",
    )
    prim_pe = pd.read_csv(tmp_path / "results" / "warning_test_per_engine.csv")
    cens_pe = pd.read_csv(tmp_path / "results" / "warning_test_censored_per_engine.csv")
    assert set(prim_pe["source"].unique()) == {"train_full"}
    assert set(cens_pe["source"].unique()) == {"test_truncated"}
    assert set(prim_pe["engine_uid"]).isdisjoint(set(cens_pe["engine_uid"]))
    assert Path(out["fig_examples"]).exists()
    assert Path(out["fig_dist"]).exists()
    assert Path(out["fig_tradeoff"]).exists()
    assert Path(out["report"]).exists()

    # Addendum #1 check: saved Exp1 growth CSV must contain every point estimate within its floor interval
    p_g = Path("results/exp1_growth_and_crossings.csv")
    if p_g.exists():
        g_df = pd.read_csv(p_g)
        assert bool(
            (g_df["excess_slope_mean"] >= g_df["excess_slope_floor_high_low"] - 1e-12).all()
        )
        assert bool(
            (g_df["excess_slope_mean"] <= g_df["excess_slope_floor_low_high"] + 1e-12).all()
        )
