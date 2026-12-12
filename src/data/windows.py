"""Lazy, leakage-free window indexing and chunked array slicing for C-MAPSS."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator, Sequence

import numpy as np
import pandas as pd

from src.data.loader import OP_SETTING_COLS
from src.data.regimes import fit_and_assign_regimes
from src.data.scaling import (
    fit_regime_minmax_scaler,
    load_scaler,
    transform_op_settings,
    transform_sensors,
)
from src.data.sensors import load_selected_sensors
from src.data.splits import load_split
from src.data.unified import load_unified_cmapss
from src.utils.config import load_config, resolve_path
from src.utils.seed import set_seed

LOGGER = logging.getLogger("hankel_vs_lstm")

WINDOW_INDEX_COLUMNS: list[str] = [
    "dataset",
    "engine_uid",
    "source",
    "split",
    "window_end_cycle",
    "life_fraction",
    "cycles_to_failure",
    "regime_id",
]


@dataclass(frozen=True)
class EngineTrajectory:
    """In-memory scaled trajectory for a single observed engine."""

    engine_uid: str
    dataset: str
    source: str
    split: str
    cycles: np.ndarray
    sensors_scaled: np.ndarray
    op_scaled: np.ndarray | None
    regime_ids: np.ndarray
    life_total: int
    life_fraction: np.ndarray
    cycles_to_failure: np.ndarray


class LazyWindowStore:
    """Memory-efficient lazy window slicer over per-engine scaled float32 arrays.

    Full ``(X, Y)`` window tensors are never materialized to disk. Instead, only
    the per-engine contiguous trajectories are kept in memory as ``float32``
    arrays, and windows are sliced on demand in chunks using a lightweight
    window index table.

    Note on ``target_regime_ids``:
        ``iter_arrays`` and ``get_arrays`` also return ``target_regime_ids`` of
        shape ``(N, horizon)`` holding the true observed regime ID at each
        target step. These IDs are used **only** for inverse-transforming
        predictions and targets back to the original sensor scale when reporting
        errors; operating regimes are never forecast.
    """

    def __init__(
        self,
        seed: int = 0,
        sensor_set: str = "default",
        config_path: str | Path | None = None,
        unified_df: pd.DataFrame | None = None,
        split_dict: dict[str, Any] | None = None,
        scaler_params: dict[str, Any] | None = None,
        include_op_settings: bool | None = None,
        window_len: int | None = None,
        max_horizon: int | None = None,
    ) -> None:
        self.config = load_config(config_path)
        self.seed = int(seed)
        self.sensor_set = sensor_set

        win_cfg = self.config["windowing"]
        self.window_len = int(window_len if window_len is not None else win_cfg["window_len"])
        self.max_horizon = int(max_horizon if max_horizon is not None else win_cfg["max_horizon"])
        self.stride_train = int(win_cfg.get("stride_train", 1))
        self.stride_eval = int(win_cfg.get("stride_eval", 1))
        self.include_op_settings = (
            bool(include_op_settings)
            if include_op_settings is not None
            else bool(win_cfg.get("include_op_settings", False))
        )
        self.sensor_cols: list[str] = load_selected_sensors(sensor_set=sensor_set)

        splits_dir = resolve_path(self.config, "splits_dir")
        scalers_dir = resolve_path(self.config, "processed_dir") / "scalers"

        if split_dict is None:
            split_dict = load_split(splits_dir / f"cmapss_unified_split_seed{self.seed}.json")
        self.split_dict = split_dict

        uid_to_split: dict[str, str] = {}
        for split_name in ("train", "val", "test"):
            for uid in split_dict[split_name]:
                if uid in uid_to_split:
                    raise ValueError(f"Engine {uid} appears in multiple splits.")
                uid_to_split[uid] = split_name

        df = unified_df if unified_df is not None else load_unified_cmapss(config_path)
        n_regimes = int(self.config["regimes"]["n_regimes"])
        n_init = int(self.config["regimes"].get("n_init", 20))
        eps = float(self.config["scaling"]["eps"])

        df_reg, self.regime_summary = fit_and_assign_regimes(
            df=df,
            train_uids=split_dict["train"],
            seed=self.seed,
            n_regimes=n_regimes,
            n_init=n_init,
        )

        if scaler_params is not None:
            self.scaler_params = scaler_params
        else:
            scaler_path = scalers_dir / f"scaler_seed{self.seed}.json"
            if scaler_path.exists():
                self.scaler_params = load_scaler(scaler_path)
            else:
                self.scaler_params = fit_regime_minmax_scaler(
                    df_with_regimes=df_reg,
                    train_uids=split_dict["train"],
                    seed=self.seed,
                    n_regimes=n_regimes,
                    eps=eps,
                )

        # Restrict strictly to observed cycles and split-covered engines
        df_reg = df_reg[df_reg["observed"] & df_reg["engine_uid"].isin(uid_to_split)].copy()
        df_reg = df_reg.sort_values(["engine_uid", "cycle"], kind="mergesort")

        self.engines: dict[str, EngineTrajectory] = {}
        for uid, grp in df_reg.groupby("engine_uid", sort=False):
            cycles = grp["cycle"].to_numpy(dtype=np.int32)
            expected = np.arange(1, len(cycles) + 1, dtype=np.int32)
            if not np.array_equal(cycles, expected):
                raise ValueError(
                    f"Engine {uid} cycles are not consecutive starting at 1."
                )

            reg_ids = grp["regime_id"].to_numpy(dtype=np.int64)
            raw_sensors = grp[self.sensor_cols].to_numpy(dtype=np.float64)
            scaled_sensors = transform_sensors(
                raw_sensors,
                reg_ids,
                scaler_params=self.scaler_params,
                sensor_cols=self.sensor_cols,
            ).astype(np.float32)

            op_scaled: np.ndarray | None = None
            if self.include_op_settings:
                raw_ops = grp[OP_SETTING_COLS].to_numpy(dtype=np.float64)
                op_scaled = transform_op_settings(
                    raw_ops, scaler_params=self.scaler_params
                ).astype(np.float32)

            life_total = int(grp["life_total"].iloc[0])
            life_frac = grp["life_fraction"].to_numpy(dtype=np.float32)
            ctf = (life_total - cycles).astype(np.int32)

            self.engines[str(uid)] = EngineTrajectory(
                engine_uid=str(uid),
                dataset=str(grp["dataset"].iloc[0]),
                source=str(grp["source"].iloc[0]),
                split=uid_to_split[str(uid)],
                cycles=cycles,
                sensors_scaled=scaled_sensors,
                op_scaled=op_scaled,
                regime_ids=reg_ids.astype(np.int16),
                life_total=life_total,
                life_fraction=life_frac,
                cycles_to_failure=ctf,
            )

        self.skipped_short_engines: dict[int, list[str]] = {}

    @property
    def n_sensor_features(self) -> int:
        return len(self.sensor_cols)

    @property
    def n_input_features(self) -> int:
        return len(self.sensor_cols) + (len(OP_SETTING_COLS) if self.include_op_settings else 0)

    def memory_usage_bytes(self) -> int:
        """Return exact byte footprint of all per-engine NumPy arrays in memory."""
        total = 0
        for traj in self.engines.values():
            total += (
                traj.cycles.nbytes
                + traj.sensors_scaled.nbytes
                + (traj.op_scaled.nbytes if traj.op_scaled is not None else 0)
                + traj.regime_ids.nbytes
                + traj.life_fraction.nbytes
                + traj.cycles_to_failure.nbytes
            )
        return total

    def build_window_index(
        self,
        horizon: int | None = None,
        stride_train: int | None = None,
        stride_eval: int | None = None,
        split: str | None = None,
    ) -> pd.DataFrame:
        """Build chronological per-window metadata index without duplicating data."""
        h = int(horizon if horizon is not None else self.max_horizon)
        if h <= 0 or h > self.max_horizon:
            raise ValueError(f"horizon must lie in [1, {self.max_horizon}], got {h}.")

        s_train = int(stride_train if stride_train is not None else self.stride_train)
        s_eval = int(stride_eval if stride_eval is not None else self.stride_eval)
        if min(s_train, s_eval) <= 0:
            raise ValueError("Strides must be positive integers.")

        min_len = self.window_len + h
        skipped: list[str] = []
        rows: list[dict[str, Any]] = []

        for uid in sorted(self.engines.keys()):
            traj = self.engines[uid]
            if split is not None and traj.split != split:
                continue

            length = len(traj.cycles)
            if length < min_len:
                skipped.append(uid)
                continue

            stride = s_train if traj.split == "train" else s_eval
            # end_pos is 0-based index of window_end_cycle.
            # Input: [end_pos - window_len + 1 .. end_pos] (len = window_len)
            # Target: [end_pos + 1 .. end_pos + h] (len = h, max = length - 1)
            end_positions = range(self.window_len - 1, length - h, stride)
            for end_pos in end_positions:
                rows.append(
                    {
                        "dataset": traj.dataset,
                        "engine_uid": traj.engine_uid,
                        "source": traj.source,
                        "split": traj.split,
                        "window_end_cycle": int(traj.cycles[end_pos]),
                        "life_fraction": float(traj.life_fraction[end_pos]),
                        "cycles_to_failure": int(traj.cycles_to_failure[end_pos]),
                        "regime_id": int(traj.regime_ids[end_pos]),
                    }
                )

        if skipped:
            self.skipped_short_engines[h] = skipped
            LOGGER.info(
                "Seed %d | horizon=%d (min_len=%d): skipped %d short engines (< %d cycles): %s",
                self.seed,
                h,
                min_len,
                len(skipped),
                min_len,
                skipped[:10],
            )

        if not rows:
            return pd.DataFrame(columns=WINDOW_INDEX_COLUMNS)
        return pd.DataFrame(rows, columns=WINDOW_INDEX_COLUMNS)

    def _filter_index(
        self,
        index_df: pd.DataFrame,
        split: str,
        filters: dict[str, Any] | None = None,
    ) -> pd.DataFrame:
        sub = index_df[index_df["split"] == split]
        if not filters:
            return sub.reset_index(drop=True)

        for key, val in filters.items():
            if key == "engine_uids":
                allowed = set(val)
                sub = sub[sub["engine_uid"].isin(allowed)]
            elif key in sub.columns:
                if isinstance(val, (list, tuple, set, frozenset)):
                    sub = sub[sub[key].isin(set(val))]
                else:
                    sub = sub[sub[key] == val]
            else:
                raise KeyError(f"Unsupported filter key: {key!r}")
        return sub.reset_index(drop=True)

    def iter_engine_trajectories(
        self,
        split: str = "train",
    ) -> Iterator[dict[str, Any]]:
        """Yield per-engine scaled arrays sequentially without mixing engines."""
        for uid in sorted(self.engines.keys()):
            traj = self.engines[uid]
            if traj.split != split:
                continue
            yield {
                "engine_uid": traj.engine_uid,
                "dataset": traj.dataset,
                "source": traj.source,
                "sensors_scaled": traj.sensors_scaled,
            }

    def iter_arrays(
        self,
        split: str,
        filters: dict[str, Any] | None = None,
        horizon: int | None = None,
        stride: int | None = None,
        max_windows: int | None = None,
        chunk_size: int = 4096,
        shuffle: bool = False,
        seed: int | None = None,
    ) -> Iterator[tuple[np.ndarray, np.ndarray, np.ndarray]]:
        """Yield ``(X, Y, target_regime_ids)`` chunks built lazily from per-engine arrays."""
        h = int(horizon if horizon is not None else self.max_horizon)
        if stride is not None:
            s_train = s_eval = int(stride)
        else:
            s_train, s_eval = self.stride_train, self.stride_eval

        idx_df = self.build_window_index(
            horizon=h,
            stride_train=s_train,
            stride_eval=s_eval,
            split=split,
        )
        filtered = self._filter_index(idx_df, split=split, filters=filters)
        if filtered.empty:
            return

        order = np.arange(len(filtered))
        if shuffle:
            rng = set_seed(int(self.seed if seed is None else seed), logger=LOGGER)
            order = rng.permutation(order)
        if max_windows is not None and len(order) > int(max_windows):
            order = order[: int(max_windows)]

        uids = filtered["engine_uid"].to_numpy()
        end_cycles = filtered["window_end_cycle"].to_numpy(dtype=np.int64)

        w = self.window_len
        f_in = self.n_input_features
        f_out = self.n_sensor_features

        for start in range(0, len(order), chunk_size):
            batch_idx = order[start : start + chunk_size]
            bsz = len(batch_idx)
            x_batch = np.empty((bsz, w, f_in), dtype=np.float32)
            y_batch = np.empty((bsz, h, f_out), dtype=np.float32)
            reg_batch = np.empty((bsz, h), dtype=np.int64)

            for i, row_i in enumerate(batch_idx):
                traj = self.engines[str(uids[row_i])]
                # cycles start at 1 consecutively -> 0-based end index is cycle - 1
                end_pos = int(end_cycles[row_i]) - 1
                x_start = end_pos - w + 1
                y_start = end_pos + 1
                y_end = y_start + h

                if self.include_op_settings and traj.op_scaled is not None:
                    x_batch[i, :, :f_out] = traj.sensors_scaled[x_start : end_pos + 1]
                    x_batch[i, :, f_out:] = traj.op_scaled[x_start : end_pos + 1]
                else:
                    x_batch[i] = traj.sensors_scaled[x_start : end_pos + 1]

                y_batch[i] = traj.sensors_scaled[y_start:y_end]
                reg_batch[i] = traj.regime_ids[y_start:y_end]

            yield x_batch, y_batch, reg_batch

    def get_arrays(
        self,
        split: str,
        filters: dict[str, Any] | None = None,
        horizon: int | None = None,
        stride: int | None = None,
        max_windows: int | None = None,
        chunk_size: int = 4096,
        shuffle: bool = False,
        seed: int | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Convenience materialization over ``iter_arrays`` for subsets/evaluation."""
        h = int(horizon if horizon is not None else self.max_horizon)
        chunks_x: list[np.ndarray] = []
        chunks_y: list[np.ndarray] = []
        chunks_reg: list[np.ndarray] = []

        for xb, yb, rb in self.iter_arrays(
            split=split,
            filters=filters,
            horizon=h,
            stride=stride,
            max_windows=max_windows,
            chunk_size=chunk_size,
            shuffle=shuffle,
            seed=seed,
        ):
            chunks_x.append(xb)
            chunks_y.append(yb)
            chunks_reg.append(rb)

        if not chunks_x:
            return (
                np.empty((0, self.window_len, self.n_input_features), dtype=np.float32),
                np.empty((0, h, self.n_sensor_features), dtype=np.float32),
                np.empty((0, h), dtype=np.int64),
            )
        return (
            np.concatenate(chunks_x, axis=0),
            np.concatenate(chunks_y, axis=0),
            np.concatenate(chunks_reg, axis=0),
        )


def generate_windows_summary(
    config_path: str | Path | None = None,
    sensor_set: str = "default",
) -> pd.DataFrame:
    """Compute and save ``data/processed/windows_summary.csv`` across seeds 0-4."""
    config = load_config(config_path)
    processed_dir = resolve_path(config, "processed_dir")
    seeds = [int(s) for s in config["expanded_split_seeds"]]
    horizon = int(config["windowing"]["max_horizon"])
    unified_df = load_unified_cmapss(config_path)

    summary_rows: list[dict[str, Any]] = []
    for seed in seeds:
        store = LazyWindowStore(
            seed=seed,
            sensor_set=sensor_set,
            config_path=config_path,
            unified_df=unified_df,
        )
        idx_df = store.build_window_index(horizon=horizon, stride_train=1, stride_eval=1)

        # Count all assigned engines per (dataset, source, split) and eligible window counts
        grouped_wins = (
            idx_df.groupby(["dataset", "source", "split"], sort=True)
            .agg(eligible_engines=("engine_uid", "nunique"), n_windows=("window_end_cycle", "count"))
            .reset_index()
        )
        # Also include total engines assigned in the split (even if < window_len + horizon)
        eng_rows = [
            {"dataset": t.dataset, "source": t.source, "split": t.split, "engine_uid": t.engine_uid}
            for t in store.engines.values()
        ]
        total_eng = (
            pd.DataFrame(eng_rows)
            .groupby(["dataset", "source", "split"], sort=True)["engine_uid"]
            .nunique()
            .rename("n_engines")
            .reset_index()
        )
        merged = total_eng.merge(grouped_wins, on=["dataset", "source", "split"], how="left")
        merged["n_windows"] = merged["n_windows"].fillna(0).astype(int)
        merged["eligible_engines"] = merged["eligible_engines"].fillna(0).astype(int)
        merged.insert(0, "seed", seed)
        summary_rows.append(merged)

        if seed == seeds[0]:
            mem_mb = store.memory_usage_bytes() / (1024.0 * 1024.0)
            LOGGER.info(
                "Seed %d LazyWindowStore in-memory footprint: %.2f MB across %d engines (%d windows)",
                seed,
                mem_mb,
                len(store.engines),
                len(idx_df),
            )

    full_summary = pd.concat(summary_rows, ignore_index=True)
    # Keep exact requested columns first, plus eligible_engines for transparency
    cols = ["seed", "dataset", "source", "split", "n_engines", "n_windows"]
    out_df = full_summary[cols].copy()
    out_path = processed_dir / "windows_summary.csv"
    out_df.to_csv(out_path, index=False)
    LOGGER.info("Saved %s (%d rows)", out_path, len(out_df))
    return out_df


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
    summary = generate_windows_summary()
    print("=== windows_summary.csv (seed 0) ===")
    print(summary[summary["seed"] == 0].to_string(index=False))
    print("\n=== Total windows per seed (horizon=20, stride=1) ===")
    print(summary.groupby("seed")[["n_engines", "n_windows"]].sum().to_string())
