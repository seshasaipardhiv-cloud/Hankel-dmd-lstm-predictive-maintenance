"""Unified NASA C-MAPSS (FD001-FD004) loader, validator, and Parquet builder."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.data.loader import (
    OP_SETTING_COLS,
    SENSOR_COLS,
    attach_test_rul,
    compute_train_rul,
    load_cmapss_file,
    load_rul_file,
)
from src.utils.config import load_config, resolve_path

LOGGER = logging.getLogger("hankel_vs_lstm")

UNIFIED_COLUMNS: list[str] = [
    "dataset",
    "engine_uid",
    "engine_id",
    "source",
    "cycle",
    *OP_SETTING_COLS,
    *SENSOR_COLS,
    "regime_id",
    "life_total",
    "life_fraction",
    "RUL",
    "observed",
]


def count_usable_windows(
    df: pd.DataFrame,
    window_len: int = 30,
    horizon: int = 20,
) -> int:
    """Count forecasting windows where both input window and horizon are observed.

    Each engine is treated as an isolated trajectory (rows from different
    engines are never mixed). For an engine with ``L`` consecutive observed
    cycles, the number of valid ``(window_len, horizon)`` samples is
    ``max(0, L - (window_len + horizon) + 1)``.
    """
    if window_len <= 0 or horizon <= 0:
        raise ValueError("window_len and horizon must be positive integers.")
    obs_df = df[df["observed"]]
    if obs_df.empty:
        return 0
    lengths = obs_df.groupby("engine_uid", sort=False)["cycle"].count()
    span = window_len + horizon
    return int(np.maximum(0, lengths.to_numpy() - span + 1).sum())


def _warn_if_row_count_differs(
    actual_rows: int,
    expected_rows: int | None,
    label: str,
) -> None:
    if expected_rows is not None and actual_rows != expected_rows:
        LOGGER.warning(
            "%s: row count %d differs from approximate expected %d.",
            label,
            actual_rows,
            expected_rows,
        )


def build_unified_cmapss(
    config_path: str | Path | None = None,
    save: bool = True,
    use_truncated_override: bool | None = None,
) -> pd.DataFrame:
    """Load, validate, and unify C-MAPSS FD001-FD004 trajectories.

    Parameters
    ----------
    config_path:
        Optional path to YAML config (defaults to ``configs/base.yaml``).
    save:
        Whether to write ``cmapss_unified.parquet`` and
        ``cmapss_unified_summary.csv`` under ``paths.processed_dir``.
    use_truncated_override:
        Optional boolean override for ``data.use_truncated_for_forecasting``.
    """
    config = load_config(config_path)
    raw_dir = resolve_path(config, "raw_dir")
    processed_dir = resolve_path(config, "processed_dir")
    data_cfg = config["data"]
    subsets_cfg: dict[str, dict[str, Any]] = data_cfg["subsets"]
    use_truncated = (
        bool(use_truncated_override)
        if use_truncated_override is not None
        else bool(data_cfg.get("use_truncated_for_forecasting", True))
    )
    window_len = int(config.get("eda", {}).get("window_len_estimate", 30))
    horizon = int(config.get("eda", {}).get("horizon_estimate", 20))

    frames: list[pd.DataFrame] = []
    for dataset_name in ("FD001", "FD002", "FD003", "FD004"):
        scfg = subsets_cfg[dataset_name]
        exp_train_eng = int(scfg["expected_train_engines"])
        exp_test_eng = int(scfg["expected_test_engines"])

        # 1. Full run-to-failure training trajectories
        train_df = load_cmapss_file(
            raw_dir / scfg["train_file"],
            expected_num_engines=exp_train_eng,
            dataset_label=f"{dataset_name}_train",
        )
        _warn_if_row_count_differs(
            len(train_df),
            scfg.get("expected_train_rows"),
            f"{dataset_name}_train",
        )
        train_df = compute_train_rul(train_df)
        train_df["dataset"] = dataset_name
        train_df["source"] = "train_full"
        train_df["engine_uid"] = [
            f"{dataset_name}_train_{eid}" for eid in train_df["engine_id"].tolist()
        ]
        train_max_cycle = train_df.groupby("engine_id")["cycle"].transform("max")
        train_df["life_total"] = train_max_cycle.astype(np.int64)
        train_df["life_fraction"] = (
            train_df["cycle"] / train_df["life_total"]
        ).astype(np.float64)
        train_df["observed"] = True
        train_df["regime_id"] = pd.Series(pd.NA, index=train_df.index, dtype="Int64")
        frames.append(train_df[UNIFIED_COLUMNS])

        # 2. Truncated test trajectories (optional via data.use_truncated_for_forecasting)
        if use_truncated:
            test_df = load_cmapss_file(
                raw_dir / scfg["test_file"],
                expected_num_engines=exp_test_eng,
                dataset_label=f"{dataset_name}_test",
            )
            _warn_if_row_count_differs(
                len(test_df),
                scfg.get("expected_test_rows"),
                f"{dataset_name}_test",
            )
            rul_series = load_rul_file(
                raw_dir / scfg["rul_file"],
                expected_num_engines=exp_test_eng,
            )
            test_df = attach_test_rul(test_df, rul_series)
            test_df["dataset"] = dataset_name
            test_df["source"] = "test_truncated"
            test_df["engine_uid"] = [
                f"{dataset_name}_test_{eid}" for eid in test_df["engine_id"].tolist()
            ]
            last_obs = test_df.groupby("engine_id")["cycle"].transform("max")
            end_rul = test_df["engine_id"].map(rul_series)
            test_df["life_total"] = (last_obs + end_rul).astype(np.int64)
            test_df["life_fraction"] = (
                test_df["cycle"] / test_df["life_total"]
            ).astype(np.float64)
            test_df["observed"] = True
            test_df["regime_id"] = pd.Series(pd.NA, index=test_df.index, dtype="Int64")
            frames.append(test_df[UNIFIED_COLUMNS])

    unified = pd.concat(frames, axis=0, ignore_index=True)

    # Validate global engine_uid uniqueness across datasets and sources
    uid_counts = unified.groupby("engine_uid")[["dataset", "source"]].nunique()
    if (uid_counts["dataset"] != 1).any() or (uid_counts["source"] != 1).any():
        raise ValueError("engine_uid collision detected across dataset or source.")

    if save:
        processed_dir.mkdir(parents=True, exist_ok=True)
        parquet_path = processed_dir / "cmapss_unified.parquet"
        unified.to_parquet(parquet_path, index=False, engine="pyarrow")
        LOGGER.info("Saved unified C-MAPSS table: %s (%d rows)", parquet_path, len(unified))

        summary_df = summarize_unified_cmapss(
            unified,
            window_len=window_len,
            horizon=horizon,
        )
        summary_path = processed_dir / "cmapss_unified_summary.csv"
        summary_df.to_csv(summary_path, index=False)
        LOGGER.info("Saved unified summary CSV: %s", summary_path)

    return unified


def summarize_unified_cmapss(
    unified: pd.DataFrame,
    window_len: int = 30,
    horizon: int = 20,
) -> pd.DataFrame:
    """Build per-(dataset, source) summary statistics and usable window counts."""
    rows: list[dict[str, Any]] = []
    for (dataset, source), grp in unified.groupby(["dataset", "source"], sort=True):
        per_engine = grp.groupby("engine_uid", sort=False).agg(
            obs_cycles=("cycle", "max"),
            life_total=("life_total", "first"),
        )
        usable = count_usable_windows(grp, window_len=window_len, horizon=horizon)
        rows.append(
            {
                "dataset": dataset,
                "source": source,
                "n_engines": int(len(per_engine)),
                "n_rows": int(len(grp)),
                "min_observed_cycles": int(per_engine["obs_cycles"].min()),
                "mean_observed_cycles": round(float(per_engine["obs_cycles"].mean()), 2),
                "max_observed_cycles": int(per_engine["obs_cycles"].max()),
                "min_life_total": int(per_engine["life_total"].min()),
                "mean_life_total": round(float(per_engine["life_total"].mean()), 2),
                "max_life_total": int(per_engine["life_total"].max()),
                f"usable_windows_w{window_len}_h{horizon}": usable,
            }
        )
    return pd.DataFrame(rows)


def load_unified_cmapss(config_path: str | Path | None = None) -> pd.DataFrame:
    """Load persisted ``cmapss_unified.parquet`` using ``configs/base.yaml``."""
    config = load_config(config_path)
    parquet_path = resolve_path(config, "processed_dir") / "cmapss_unified.parquet"
    if not parquet_path.exists():
        return build_unified_cmapss(config_path=config_path, save=True)
    return pd.read_parquet(parquet_path, engine="pyarrow")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
    df = build_unified_cmapss(save=True)
    summary = summarize_unified_cmapss(df)
    print(summary.to_string(index=False))
    print(f"Total engines: {df['engine_uid'].nunique()} | Total rows: {len(df)}")
