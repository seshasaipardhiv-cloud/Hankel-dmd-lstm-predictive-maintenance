"""Loader and validation utilities for NASA C-MAPSS text files."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from src.utils.config import load_config, resolve_path

OP_SETTING_COLS: list[str] = [f"op_setting_{i}" for i in range(1, 4)]
SENSOR_COLS: list[str] = [f"sensor_{i}" for i in range(1, 22)]
COLUMN_NAMES: list[str] = ["engine_id", "cycle", *OP_SETTING_COLS, *SENSOR_COLS]


def validate_cmapss_df(
    df: pd.DataFrame,
    expected_num_engines: int | None = None,
    dataset_label: str = "C-MAPSS",
) -> None:
    """Validate structure, integrity, engine count, and cycle continuity.

    Checks enforced:
    1. Exactly 26 columns matching ``COLUMN_NAMES``.
    2. Non-empty DataFrame with no NaN or non-finite values.
    3. ``engine_id`` and ``cycle`` are positive integers.
    4. Exact engine count if ``expected_num_engines`` is provided.
    5. Cycles within each engine are consecutive integers starting at 1.
    """
    if list(df.columns) != COLUMN_NAMES:
        raise ValueError(
            f"{dataset_label}: expected 26 columns {COLUMN_NAMES}, "
            f"got {len(df.columns)} columns {list(df.columns)}."
        )
    if df.empty:
        raise ValueError(f"{dataset_label}: DataFrame is empty.")
    if df.isna().any().any():
        nan_cols = df.columns[df.isna().any()].tolist()
        raise ValueError(f"{dataset_label}: NaN values found in columns {nan_cols}.")

    values = df.to_numpy(dtype=np.float64)
    if not np.isfinite(values).all():
        raise ValueError(f"{dataset_label}: non-finite values detected.")

    if not np.issubdtype(df["engine_id"].dtype, np.integer):
        raise ValueError(f"{dataset_label}: 'engine_id' must have integer dtype.")
    if not np.issubdtype(df["cycle"].dtype, np.integer):
        raise ValueError(f"{dataset_label}: 'cycle' must have integer dtype.")
    if (df["engine_id"] < 1).any():
        raise ValueError(f"{dataset_label}: 'engine_id' values must be >= 1.")

    n_engines = int(df["engine_id"].nunique())
    if expected_num_engines is not None and n_engines != expected_num_engines:
        raise ValueError(
            f"{dataset_label}: expected {expected_num_engines} engines, found {n_engines}."
        )

    for engine_id, group in df.groupby("engine_id", sort=False):
        cycles = group["cycle"].to_numpy()
        expected = np.arange(1, len(cycles) + 1, dtype=cycles.dtype)
        if not np.array_equal(cycles, expected):
            raise ValueError(
                f"{dataset_label}: engine {engine_id} cycles are not consecutive "
                f"starting at 1 (first={cycles[0]}, len={len(cycles)})."
            )


def load_cmapss_file(
    file_path: str | Path,
    expected_num_engines: int | None = None,
    dataset_label: str = "C-MAPSS",
) -> pd.DataFrame:
    """Parse a space-separated C-MAPSS data file safely handling trailing spaces."""
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"Data file not found: {path}")

    # Strip trailing/leading whitespace per line and split on runs of whitespace
    # so trailing spaces in NASA raw text files never create phantom NaN columns.
    rows: list[list[str]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_num, raw_line in enumerate(handle, start=1):
            stripped = raw_line.strip()
            if not stripped:
                continue
            tokens = stripped.split()
            if len(tokens) != len(COLUMN_NAMES):
                raise ValueError(
                    f"{dataset_label} ({path.name}:{line_num}): expected "
                    f"{len(COLUMN_NAMES)} fields, got {len(tokens)}."
                )
            rows.append(tokens)

    if not rows:
        raise ValueError(f"{dataset_label}: file {path} contains no data rows.")

    df = pd.DataFrame(rows, columns=COLUMN_NAMES)
    df["engine_id"] = pd.to_numeric(df["engine_id"], errors="raise").astype(np.int64)
    df["cycle"] = pd.to_numeric(df["cycle"], errors="raise").astype(np.int64)
    for col in (*OP_SETTING_COLS, *SENSOR_COLS):
        df[col] = pd.to_numeric(df[col], errors="raise").astype(np.float64)

    validate_cmapss_df(
        df,
        expected_num_engines=expected_num_engines,
        dataset_label=dataset_label,
    )
    return df


def compute_train_rul(df: pd.DataFrame) -> pd.DataFrame:
    """Compute unclipped Remaining Useful Life for each training row.

    RUL is computed per engine as ``max_cycle_of_engine - cycle``, reaching 0 at
    the final observed cycle. No upper clipping is applied.
    """
    validate_cmapss_df(df, expected_num_engines=None, dataset_label="train")
    out = df.copy()
    max_cycle = out.groupby("engine_id")["cycle"].transform("max")
    out["RUL"] = (max_cycle - out["cycle"]).astype(np.int64)
    return out


def load_rul_file(
    rul_path: str | Path,
    expected_num_engines: int | None = None,
) -> pd.Series:
    """Load ``RUL_FDxxx.txt`` as an integer Series indexed by ``engine_id`` (1..N)."""
    path = Path(rul_path)
    if not path.exists():
        raise FileNotFoundError(f"RUL file not found: {path}")

    values: list[int] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_num, raw_line in enumerate(handle, start=1):
            stripped = raw_line.strip()
            if not stripped:
                continue
            tokens = stripped.split()
            if len(tokens) != 1:
                raise ValueError(
                    f"RUL file {path.name}:{line_num} expected 1 value, got {len(tokens)}."
                )
            val = int(tokens[0])
            if val < 0:
                raise ValueError(
                    f"RUL file {path.name}:{line_num} has negative RUL {val}."
                )
            values.append(val)

    if expected_num_engines is not None and len(values) != expected_num_engines:
        raise ValueError(
            f"RUL file {path.name}: expected {expected_num_engines} entries, "
            f"found {len(values)}."
        )

    index = pd.Index(range(1, len(values) + 1), name="engine_id")
    return pd.Series(values, index=index, dtype=np.int64, name="RUL")


def attach_test_rul(test_df: pd.DataFrame, rul_series: pd.Series) -> pd.DataFrame:
    """Attach test RUL values from ``RUL_FDxxx.txt`` to test engine trajectories.

    The value in ``RUL_FDxxx.txt`` gives the remaining cycles after the last
    observed cycle of each test engine. At each row of engine ``e``, the
    unclipped RUL is ``(max_observed_cycle[e] - cycle) + rul_at_last_cycle[e]``,
    so the row at the last observed cycle has ``RUL == rul_series[e]`` and no NaNs
    are introduced.
    """
    validate_cmapss_df(test_df, expected_num_engines=len(rul_series), dataset_label="test")

    engine_ids = set(test_df["engine_id"].unique().tolist())
    rul_ids = set(int(idx) for idx in rul_series.index.tolist())
    if engine_ids != rul_ids:
        raise ValueError(
            "Test engine IDs do not match RUL file engine index: "
            f"missing={sorted(engine_ids - rul_ids)}, extra={sorted(rul_ids - engine_ids)}."
        )

    out = test_df.copy()
    max_cycle = out.groupby("engine_id")["cycle"].transform("max")
    end_rul = out["engine_id"].map(rul_series)
    out["RUL"] = ((max_cycle - out["cycle"]) + end_rul).astype(np.int64)
    return out


def load_fd001_data(
    config_path: str | Path | None = None,
    with_rul: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load and validate FD001 train and test DataFrames using ``configs/base.yaml``."""
    config = load_config(config_path)
    raw_dir = resolve_path(config, "raw_dir")
    ds_cfg = config["dataset"]

    train_df = load_cmapss_file(
        raw_dir / ds_cfg["train_file"],
        expected_num_engines=int(ds_cfg["expected_train_engines"]),
        dataset_label=f"{ds_cfg['name']}_train",
    )
    test_df = load_cmapss_file(
        raw_dir / ds_cfg["test_file"],
        expected_num_engines=int(ds_cfg["expected_test_engines"]),
        dataset_label=f"{ds_cfg['name']}_test",
    )

    if with_rul:
        train_df = compute_train_rul(train_df)
        rul_series = load_rul_file(
            raw_dir / ds_cfg["rul_file"],
            expected_num_engines=int(ds_cfg["expected_test_engines"]),
        )
        test_df = attach_test_rul(test_df, rul_series)

    return train_df, test_df
