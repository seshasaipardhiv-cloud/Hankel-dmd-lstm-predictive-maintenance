"""Unit and integration tests for the NASA C-MAPSS FD001 data loader."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.data.loader import (
    COLUMN_NAMES,
    attach_test_rul,
    compute_train_rul,
    load_cmapss_file,
    load_fd001_data,
    load_rul_file,
)


def test_fd001_shapes_columns_and_integrity() -> None:
    train_df, test_df = load_fd001_data(with_rul=True)

    assert train_df.shape == (20631, 27)
    assert test_df.shape == (13096, 27)

    expected_cols = [*COLUMN_NAMES, "RUL"]
    assert list(train_df.columns) == expected_cols
    assert list(test_df.columns) == expected_cols
    assert len(COLUMN_NAMES) == 26

    assert not train_df.isna().any().any()
    assert not test_df.isna().any().any()

    assert train_df["engine_id"].nunique() == 100
    assert test_df["engine_id"].nunique() == 100
    assert set(train_df["engine_id"].unique()) == set(range(1, 101))
    assert set(test_df["engine_id"].unique()) == set(range(1, 101))


def test_consecutive_cycles_starting_at_one() -> None:
    train_df, test_df = load_fd001_data(with_rul=False)

    assert list(train_df.columns) == COLUMN_NAMES
    assert list(test_df.columns) == COLUMN_NAMES

    for df in (train_df, test_df):
        for _, group in df.groupby("engine_id", sort=False):
            cycles = group["cycle"].to_numpy()
            assert cycles[0] == 1
            assert np.array_equal(cycles, np.arange(1, len(cycles) + 1))


def test_hand_checked_engine_1_rul_and_no_clipping() -> None:
    train_df, test_df = load_fd001_data(with_rul=True)

    # Hand-checked train engine 1: 192 cycles (1..192)
    tr_e1 = train_df[train_df["engine_id"] == 1].sort_values("cycle")
    assert len(tr_e1) == 192
    assert int(tr_e1.iloc[0]["cycle"]) == 1
    assert int(tr_e1.iloc[0]["RUL"]) == 191
    assert int(tr_e1.loc[tr_e1["cycle"] == 100, "RUL"].iloc[0]) == 92
    assert int(tr_e1.iloc[-1]["cycle"]) == 192
    assert int(tr_e1.iloc[-1]["RUL"]) == 0

    # Verify RUL is NOT clipped across longer-lived engines (max RUL = max_cycle - 1)
    longest_life = int(train_df.groupby("engine_id")["cycle"].max().max())
    assert int(train_df["RUL"].max()) == longest_life - 1
    assert int(train_df["RUL"].max()) > 130

    # Hand-checked test engine 1: 31 cycles (1..31), RUL_FD001[0] == 112
    te_e1 = test_df[test_df["engine_id"] == 1].sort_values("cycle")
    assert len(te_e1) == 31
    assert int(te_e1.iloc[-1]["cycle"]) == 31
    assert int(te_e1.iloc[-1]["RUL"]) == 112
    assert int(te_e1.iloc[0]["cycle"]) == 1
    assert int(te_e1.iloc[0]["RUL"]) == 142


def test_trailing_whitespace_and_validation_errors(tmp_path: Path) -> None:
    good_file = tmp_path / "good.txt"
    vals = " ".join(["0.0"] * 24)
    good_file.write_text(
        f"1 1 {vals}   \n1 2 {vals}  \n",
        encoding="utf-8",
    )
    df = load_cmapss_file(good_file, expected_num_engines=1, dataset_label="mock")
    assert df.shape == (2, 26)
    assert not df.isna().any().any()

    df_rul = compute_train_rul(df)
    assert df_rul["RUL"].tolist() == [1, 0]

    rul_file = tmp_path / "rul.txt"
    rul_file.write_text("45\n\n", encoding="utf-8")
    rul_series = load_rul_file(rul_file, expected_num_engines=1)
    attached = attach_test_rul(df, rul_series)
    assert attached["RUL"].tolist() == [46, 45]

    # Non-consecutive cycle should fail validation
    bad_cycle_file = tmp_path / "bad_cycles.txt"
    bad_cycle_file.write_text(
        f"1 1 {vals}\n1 3 {vals}\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="not consecutive starting at 1"):
        load_cmapss_file(bad_cycle_file, expected_num_engines=1, dataset_label="bad")

    # Wrong column count should fail validation
    bad_cols_file = tmp_path / "bad_cols.txt"
    bad_cols_file.write_text("1 1 0.0 0.0\n", encoding="utf-8")
    with pytest.raises(ValueError, match="expected 26 fields"):
        load_cmapss_file(bad_cols_file, expected_num_engines=1, dataset_label="bad")
