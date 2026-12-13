"""Stage 7A unit and end-to-end smoke tests for Experiments 1-4."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from experiments.build_summary_and_report import build_summary_and_report
from experiments.common import NoisyInputIterable, load_experiment_configs
from experiments.exp1_horizon import run_exp1
from experiments.exp2_training_fraction import run_exp2, verify_nested_subsets
from experiments.exp3_noise import run_exp3
from experiments.exp4_stage import assign_degradation_stage, run_exp4
from src.data.splits import load_split
from src.data.unified import load_unified_cmapss
from src.data.windows import LazyWindowStore
from src.eval.harness import run_evaluation
from src.models.baselines import PersistenceForecaster


def test_noise_injection_correctness() -> None:
    rng = np.random.default_rng(7)
    x_clean = rng.uniform(0.2, 0.8, size=(400, 30, 12)).astype(np.float32)
    y_clean = rng.uniform(0.2, 0.8, size=(400, 20, 12)).astype(np.float32)
    reg_dummy = np.zeros((400, 20), dtype=np.int64)

    sigma = 0.05
    stream = NoisyInputIterable([(x_clean, y_clean, reg_dummy)], sigma=sigma, seed=42)
    chunks = list(stream)
    assert len(chunks) == 1
    xb_noisy, yb_out, reg_out = chunks[0]

    # Targets and regimes stay untouched
    np.testing.assert_array_equal(yb_out, y_clean)
    np.testing.assert_array_equal(reg_out, reg_dummy)

    diff = xb_noisy - x_clean
    assert abs(float(diff.std()) - sigma) < 0.002
    assert abs(float(diff.mean())) < 0.002

    # Paired evaluation harness noise keeps targets clean while perturbing inputs reproducibly
    df = load_unified_cmapss()
    store = LazyWindowStore(seed=0, sensor_set="default", unified_df=df)
    m = PersistenceForecaster(max_horizon=20, n_target_features=12)
    s_clean, _ = run_evaluation(
        m, split="test", seed=0, scope="FD001", noise_sigma=0.0, allow_test=True, store=store, horizons=(1, 20)
    )
    s_noisy, _ = run_evaluation(
        m, split="test", seed=0, scope="FD001", noise_sigma=0.10, noise_seed=5000, allow_test=True, store=store, horizons=(1, 20)
    )
    e_c = float(s_clean[(s_clean["metric"] == "rmse") & (s_clean["horizon"] == 20)]["value"].iloc[0])
    e_n = float(s_noisy[(s_noisy["metric"] == "rmse") & (s_noisy["horizon"] == 20)]["value"].iloc[0])
    assert e_n > e_c


def test_stage_stratification_covers_each_window_once() -> None:
    _, _, _, _, exp_cfg = load_experiment_configs()
    e4 = exp_cfg["experiment_4"]
    bins = [float(b) for b in e4["stage_bins"]]
    labels = [str(l) for l in e4["stage_labels"]]
    assert bins == [0.0, 0.33, 0.66, 1.000001]
    assert labels == ["healthy", "early_degradation", "late_degradation"]

    # Boundary precision check
    lf_edge = pd.Series([0.0, 0.329999, 0.33, 0.659999, 0.66, 1.0])
    assigned_edge = assign_degradation_stage(lf_edge, bins=bins, labels=labels)
    assert assigned_edge.tolist() == [
        "healthy",
        "healthy",
        "early_degradation",
        "early_degradation",
        "late_degradation",
        "late_degradation",
    ]

    # Exact coverage on real Seed 0 held-out test index
    store = LazyWindowStore(seed=0, sensor_set="default")
    idx_df = store.build_window_index(horizon=20, split="test")
    stages = assign_degradation_stage(idx_df["life_fraction"], bins=bins, labels=labels)
    assert not stages.isna().any()
    assert set(stages.unique()).issubset(set(labels))
    assert int(stages.value_counts().sum()) == len(idx_df)


def test_nested_fractions_strictly_nested_all_seeds() -> None:
    root, base_cfg, _, _, exp_cfg = load_experiment_configs()
    pct_keys = [str(int(round(float(f) * 100))) for f in exp_cfg["experiment_2"]["fractions"]]
    assert pct_keys == ["5", "10", "25", "50", "75", "100"]

    for seed in [int(s) for s in base_cfg["expanded_split_seeds"]]:
        split_dict = load_split(root / base_cfg["paths"]["splits_dir"] / f"cmapss_unified_split_seed{seed}.json")
        verify_nested_subsets(split_dict, pct_keys)


def test_quick_mode_runs_end_to_end_isolated(tmp_path: Path) -> None:
    res_dir = tmp_path / "results"
    fig_dir = tmp_path / "figures"
    rep_dir = tmp_path / "reports"

    out1 = run_exp1(quick=True, output_dir=res_dir, figures_dir=fig_dir)
    out2 = run_exp2(quick=True, output_dir=res_dir, figures_dir=fig_dir)
    out3 = run_exp3(quick=True, train_noise=False, output_dir=res_dir, figures_dir=fig_dir)
    out4 = run_exp4(quick=True, output_dir=res_dir, figures_dir=fig_dir)

    p_sum, p_rep = build_summary_and_report(
        runtimes_sec={
            "exp1_horizon": float(out1["runtime_sec"]),
            "exp2_training_fraction": float(out2["runtime_sec"]),
            "exp3_noise": float(out3["runtime_sec"]),
            "exp4_stage": float(out4["runtime_sec"]),
        },
        results_dir_override=res_dir,
        reports_dir_override=rep_dir,
    )

    assert p_sum.exists() and p_rep.exists()
    sum_df = pd.read_csv(p_sum)
    expected_cols = {"experiment_id", "model", "condition", "metric", "mean", "std", "git_commit", "config_hash"}
    assert expected_cols.issubset(set(sum_df.columns))
    assert not sum_df.isna().any().any()
    assert set(sum_df["experiment_id"].unique()) == {
        "exp1_horizon",
        "exp2_training_fraction",
        "exp3_noise",
        "exp4_stage",
    }

    for fname in (
        "exp1_horizon_growth.png",
        "exp2_training_fraction.png",
        "exp3_noise_sensitivity.png",
        "exp4_stage_all_test_engines.png",
        "exp4_stage_full_run_only.png",
    ):
        assert (fig_dir / fname).exists()
