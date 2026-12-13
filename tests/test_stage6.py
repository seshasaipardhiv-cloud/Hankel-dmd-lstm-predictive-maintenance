"""Stage 6 tests: zero test leakage, split consistency, Wilcoxon stats, and saved CSV schema."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from scripts.run_core_comparison import (
    CORRELATION_WARNING,
    LegacyFD001WindowStore,
    compute_paired_wilcoxon,
    verify_zero_test_leakage,
)
from src.data.unified import load_unified_cmapss
from src.data.windows import LazyWindowStore
from src.utils.config import get_project_root, load_config


def test_no_test_engines_appear_in_training_or_val_windows_all_seeds() -> None:
    cfg = load_config()
    df = load_unified_cmapss()

    # Unified seeds 0-4
    for seed in [int(s) for s in cfg["expanded_split_seeds"]]:
        store = LazyWindowStore(seed=seed, sensor_set="default", unified_df=df)
        verify_zero_test_leakage(store)

    # Legacy FD001-only seeds 42..404
    for seed in [int(s) for s in cfg["split_seeds"]]:
        leg_store = LegacyFD001WindowStore(seed=seed, sensor_set="default", unified_df=df)
        assert len(leg_store.split_dict["train"]) == 70
        assert len(leg_store.split_dict["val"]) == 15
        assert len(leg_store.split_dict["test"]) == 15
        verify_zero_test_leakage(leg_store)


def test_compute_paired_wilcoxon_direction_and_warning() -> None:
    # Construct deterministic paired per-engine errors where LSTM beats DMD on 9/10 engines
    rows = []
    for seed in (0, 1):
        for i in range(10):
            uid = f"FD001_train_{i + 1}"
            err_dmd = 0.080 + 0.002 * i
            err_lstm = err_dmd - 0.005 if i < 9 else err_dmd + 0.001
            rows.append({"protocol": "unified", "seed": seed, "model": "hankel_dmd_local", "engine_uid": uid, "metric": "rmse", "horizon": 20, "sensor": "mean", "value": err_dmd})
            rows.append({"protocol": "unified", "seed": seed, "model": "lstm", "engine_uid": uid, "metric": "rmse", "horizon": 20, "sensor": "mean", "value": err_lstm})

    df = pd.DataFrame(rows)
    w_df = compute_paired_wilcoxon(df, horizons=(20,), metrics=("rmse",))
    avg_row = w_df[w_df["aggregation"] == "seed_averaged"].iloc[0]

    assert avg_row["n_engines"] == 10
    assert avg_row["lstm_wins"] == 9
    assert avg_row["dmd_wins"] == 1
    assert avg_row["mean_diff_lstm_minus_dmd"] < 0.0
    assert avg_row["rank_biserial_r"] < 0.0
    assert avg_row["correlation_warning"] == CORRELATION_WARNING


def test_core_comparison_outputs_schema_no_nan_and_matches_config() -> None:
    cfg = load_config()
    root = Path(cfg.get("_project_root", get_project_root()))
    results_dir = root / "results"

    p_sum = results_dir / "core_test_summary.csv"
    p_long = results_dir / "core_test_long.csv"
    p_pe = results_dir / "core_test_per_engine.csv"
    p_wil = results_dir / "core_test_wilcoxon.csv"
    assert p_sum.exists() and p_long.exists() and p_pe.exists() and p_wil.exists()

    sum_df = pd.read_csv(p_sum)
    long_df = pd.read_csv(p_long)
    pe_df = pd.read_csv(p_pe)
    wil_df = pd.read_csv(p_wil)

    # Zero NaNs in summary and Wilcoxon outputs
    assert not sum_df.isna().any().any(), f"NaN columns in core_test_summary.csv: {sum_df.isna().sum().to_dict()}"
    assert not wil_df.isna().any().any(), f"NaN columns in core_test_wilcoxon.csv: {wil_df.isna().sum().to_dict()}"

    # Required provenance & columns
    for df_chk in (sum_df, long_df, pe_df, wil_df):
        assert "git_commit" in df_chk.columns and "config_hash" in df_chk.columns
        assert df_chk["git_commit"].nunique() == 1
        assert df_chk["config_hash"].nunique() == 1

    expected_models = {
        "persistence",
        "linear_trend",
        "hankel_dmd_local",
        "hankel_dmd_global_per_dataset",
        "lstm",
    }
    assert set(sum_df["model"].unique()) == expected_models

    # Seeds & splits match config
    u_long = long_df[long_df["protocol"] == "unified"]
    l_long = long_df[long_df["protocol"] == "legacy_fd001"]
    assert sorted(u_long["seed"].unique().tolist()) == sorted([int(s) for s in cfg["expanded_split_seeds"]])
    assert sorted(l_long["seed"].unique().tolist()) == sorted([int(s) for s in cfg["split_seeds"]])
    assert set(u_long["split"].unique()) == {"test"}
    assert set(l_long["split"].unique()) == {"test"}

    # Required unified cohorts present
    assert {"all", "per_dataset", "per_source", "full_run_per_dataset"}.issubset(set(u_long["cohort"].unique()))
    u_sum = sum_df[sum_df["protocol"] == "unified"]
    assert (u_sum["n_seeds"] == len(cfg["expanded_split_seeds"])).all()

    # Required figures & report generated
    for fname in (
        "core_test_horizon.png",
        "core_test_forecast_overlays.png",
        "core_test_runtime_bars.png",
        "core_test_sensor_heatmap.png",
    ):
        assert (root / "reports" / "figures" / fname).exists()
    assert (root / "reports" / "core_comparison.md").exists()
