"""Stage 7B unit and end-to-end smoke tests for Experiments 5-8."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from experiments.build_summary_and_report_5_8 import build_summary_and_report_5_8
from experiments.domain_stores import (
    build_single_dataset_store,
    build_transfer_store,
    build_truncated_ablation_store,
    fit_single_dataset_domain_artifacts,
)
from experiments.exp2_training_fraction import verify_nested_subsets
from experiments.exp5_subsets import run_exp5
from experiments.exp6_transfer import classify_domain_shift, run_exp6
from experiments.exp7_truncated import run_exp7
from experiments.exp8_ncmapss import run_exp8
from src.data.loader import OP_SETTING_COLS, SENSOR_COLS
from src.data.unified import load_unified_cmapss


def test_transfer_never_fits_scalers_or_clusters_on_target() -> None:
    df_clean = load_unified_cmapss()
    df_corrupted = df_clean.copy()
    mask_tgt = df_corrupted["dataset"] == "FD002"
    for col in OP_SETTING_COLS:
        df_corrupted.loc[mask_tgt, col] = df_corrupted.loc[mask_tgt, col] + 999.0
    for col in SENSOR_COLS:
        df_corrupted.loc[mask_tgt, col] = df_corrupted.loc[mask_tgt, col] * 100.0 + 5000.0

    for src in ("FD001", "FD004"):
        art_clean = fit_single_dataset_domain_artifacts(dataset=src, seed=0, unified_df=df_clean)
        art_corrupt = fit_single_dataset_domain_artifacts(dataset=src, seed=0, unified_df=df_corrupted)

        np.testing.assert_allclose(
            art_clean["regime_model"]["ordered_centers"],
            art_corrupt["regime_model"]["ordered_centers"],
            atol=0.0,
        )
        assert art_clean["scaler_params"] == art_corrupt["scaler_params"]

        store_c, _ = build_transfer_store(src, "FD002", seed=0, unified_df=df_clean, source_artifacts=art_clean)
        store_m, _ = build_transfer_store(src, "FD002", seed=0, unified_df=df_corrupted, source_artifacts=art_corrupt)
        # Train trajectories from source must be untouched by target corruption
        for uid in store_c.split_dict["train"]:
            np.testing.assert_array_equal(
                store_c.engines[uid].sensors_scaled,
                store_m.engines[uid].sensors_scaled,
            )


def test_regime_ablation_changes_scaler_and_arrays() -> None:
    df = load_unified_cmapss()
    store_aware, art_aware = build_single_dataset_store(
        dataset="FD002", seed=0, regime_mode="regime_aware", unified_df=df
    )
    store_glob, art_glob = build_single_dataset_store(
        dataset="FD002", seed=0, regime_mode="global_single_regime", unified_df=df
    )

    assert art_aware["scaler_params"]["n_regimes"] == 6
    assert art_glob["scaler_params"]["n_regimes"] == 1
    assert art_aware["scaler_params"] != art_glob["scaler_params"]

    # Global span across all 6 regimes on sensor_2 exceeds within-regime 0 span
    scale_glob_s2 = float(art_glob["scaler_params"]["sensors"]["0"]["sensor_2"]["scale"])
    scale_reg0_s2 = float(art_aware["scaler_params"]["sensors"]["0"]["sensor_2"]["scale"])
    assert scale_glob_s2 > 5.0 * scale_reg0_s2

    uid0 = store_aware.split_dict["test"][0]
    assert not np.allclose(store_aware.engines[uid0].sensors_scaled, store_glob.engines[uid0].sensors_scaled)


def test_truncated_flag_changes_train_not_eval_engines() -> None:
    df = load_unified_cmapss()
    for seed in (0, 1):
        store_w, eval_w = build_truncated_ablation_store(seed=seed, use_truncated=True, unified_df=df)
        store_wo, eval_wo = build_truncated_ablation_store(seed=seed, use_truncated=False, unified_df=df)

        # Identical evaluation engines (full run-to-failure only)
        assert eval_w == eval_wo
        assert len(eval_w) > 0
        assert all("_train_" in u for u in eval_w)

        # Train engine lists differ strictly by truncated engines
        assert any("_test_" in u for u in store_w.split_dict["train"])
        assert not any("_test_" in u for u in store_wo.split_dict["train"])
        assert not any("_test_" in u for u in store_wo.split_dict["val"])
        assert set(store_wo.split_dict["train"]).issubset(set(store_w.split_dict["train"]))

        # Nested fractions remain nested in both modes
        pct_keys = ["5", "10", "25", "50", "75", "100"]
        verify_nested_subsets(store_w.split_dict, pct_keys)
        verify_nested_subsets(store_wo.split_dict, pct_keys)


def test_domain_shift_classification_and_exp8_skip(tmp_path: Path) -> None:
    assert classify_domain_shift("FD001", "FD001") == "same_domain"
    assert classify_domain_shift("FD001", "FD002") == "regime_only"
    assert classify_domain_shift("FD001", "FD003") == "fault_only"
    assert classify_domain_shift("FD001", "FD004") == "regime_and_fault"

    out8 = run_exp8(quick=True, output_dir=tmp_path)
    assert out8["status"] == "skipped"
    st_df = pd.read_csv(out8["status_csv"])
    assert bool(st_df["parquet_exists"].iloc[0]) is False
    assert str(st_df["status"].iloc[0]) == "skipped"


def test_stage7b_quick_mode_runs_end_to_end_isolated(tmp_path: Path) -> None:
    res_dir = tmp_path / "results"
    fig_dir = tmp_path / "figures"
    rep_dir = tmp_path / "reports"

    out5 = run_exp5(quick=True, output_dir=res_dir, figures_dir=fig_dir)
    out6 = run_exp6(quick=True, output_dir=res_dir, figures_dir=fig_dir)
    out7 = run_exp7(quick=True, output_dir=res_dir, figures_dir=fig_dir)
    out8 = run_exp8(quick=True, output_dir=res_dir, figures_dir=fig_dir)

    p_sum, p_rep = build_summary_and_report_5_8(
        runtimes_sec={
            "exp5_subsets": float(out5["runtime_sec"]),
            "exp6_transfer": float(out6["runtime_sec"]),
            "exp7_truncated": float(out7["runtime_sec"]),
            "exp8_ncmapss": float(out8["runtime_sec"]),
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
        "exp5_subsets",
        "exp5_regime_ablation",
        "exp6_transfer",
        "exp7_truncated",
    }

    for fname in (
        "exp5_subsets_and_regimes.png",
        "exp6_transfer_heatmaps.png",
        "exp7_truncated_ablation.png",
    ):
        assert (fig_dir / fname).exists()
