"""Per-(seed, regime, sensor) min-max scaling fit strictly on TRAIN-split engines."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd

from src.data.loader import OP_SETTING_COLS, SENSOR_COLS
from src.data.regimes import fit_and_assign_regimes
from src.data.splits import load_split
from src.data.unified import load_unified_cmapss
from src.utils.config import load_config, resolve_path
from src.utils.seed import set_seed

LOGGER = logging.getLogger("hankel_vs_lstm")


def fit_regime_minmax_scaler(
    df_with_regimes: pd.DataFrame,
    train_uids: set[str] | list[str],
    seed: int,
    n_regimes: int = 6,
    eps: float = 1e-8,
    sensor_cols: Sequence[str] = SENSOR_COLS,
    op_cols: Sequence[str] = OP_SETTING_COLS,
) -> dict[str, Any]:
    """Fit per-(regime, sensor) min-max scaling parameters strictly on TRAIN engines.

    Degenerate ranges (``max - min < eps``) fall back to ``scale = eps`` and are
    logged explicitly. Global TRAIN min-max bounds for ``op_setting_1..3`` are
    also recorded for optional use when ``include_op_settings=True``.
    """
    set_seed(seed, logger=LOGGER)
    train_df = df_with_regimes[df_with_regimes["engine_uid"].isin(set(train_uids))]
    if train_df.empty:
        raise ValueError("No training rows provided to fit_regime_minmax_scaler.")

    sensors_dict: dict[str, dict[str, dict[str, Any]]] = {}
    degenerate_pairs: list[dict[str, Any]] = []

    for r in range(n_regimes):
        reg_df = train_df[train_df["regime_id"] == r]
        if reg_df.empty:
            raise ValueError(f"Seed {seed}: TRAIN split has 0 rows for regime_id={r}.")

        r_key = str(r)
        sensors_dict[r_key] = {}
        for col in sensor_cols:
            vals = reg_df[col].to_numpy(dtype=np.float64)
            v_min = float(vals.min())
            v_max = float(vals.max())
            raw_range = v_max - v_min
            is_deg = bool(raw_range < eps)
            scale = float(eps if is_deg else raw_range)
            if is_deg:
                LOGGER.warning(
                    "Seed %d | Degenerate range for (regime=%d, sensor=%s): "
                    "raw_range=%.3e < eps=%.1e -> using scale=%.1e",
                    seed,
                    r,
                    col,
                    raw_range,
                    eps,
                    scale,
                )
                degenerate_pairs.append(
                    {"regime_id": r, "sensor": col, "raw_range": raw_range, "min": v_min}
                )
            sensors_dict[r_key][col] = {
                "min": v_min,
                "max": v_max,
                "raw_range": raw_range,
                "scale": scale,
                "degenerate": is_deg,
            }

    # Global TRAIN-split min-max for operating settings (if include_op_settings=true)
    op_dict: dict[str, dict[str, Any]] = {}
    for col in op_cols:
        vals = train_df[col].to_numpy(dtype=np.float64)
        v_min = float(vals.min())
        v_max = float(vals.max())
        raw_range = v_max - v_min
        is_deg = bool(raw_range < eps)
        scale = float(eps if is_deg else raw_range)
        op_dict[col] = {
            "min": v_min,
            "max": v_max,
            "raw_range": raw_range,
            "scale": scale,
            "degenerate": is_deg,
        }

    return {
        "seed": int(seed),
        "eps": float(eps),
        "n_regimes": int(n_regimes),
        "sensor_cols": list(sensor_cols),
        "op_cols": list(op_cols),
        "sensors": sensors_dict,
        "degenerate_pairs": degenerate_pairs,
        "op_settings": op_dict,
    }


def save_scaler(scaler_params: dict[str, Any], output_path: str | Path) -> Path:
    """Save fitted scaler parameters to JSON."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(scaler_params, handle, indent=2)
        handle.write("\n")
    return path


def load_scaler(scaler_path: str | Path) -> dict[str, Any]:
    """Load persisted scaler parameters from JSON."""
    path = Path(scaler_path)
    if not path.exists():
        raise FileNotFoundError(f"Scaler file not found: {path}")
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def _build_regime_lookup_arrays(
    scaler_params: dict[str, Any],
    sensor_cols: Sequence[str],
) -> tuple[np.ndarray, np.ndarray]:
    n_regimes = int(scaler_params["n_regimes"])
    n_sensors = len(sensor_cols)
    mins = np.zeros((n_regimes, n_sensors), dtype=np.float64)
    scales = np.zeros((n_regimes, n_sensors), dtype=np.float64)
    for r in range(n_regimes):
        r_map = scaler_params["sensors"][str(r)]
        for j, col in enumerate(sensor_cols):
            mins[r, j] = float(r_map[col]["min"])
            scales[r, j] = float(r_map[col]["scale"])
    return mins, scales


def transform_sensors(
    values: np.ndarray,
    regime_ids: np.ndarray,
    scaler_params: dict[str, Any],
    sensor_cols: Sequence[str] = SENSOR_COLS,
) -> np.ndarray:
    """Apply per-(regime, sensor) min-max transform without clipping.

    Supports ``values`` of shape ``(..., F)`` paired with ``regime_ids`` of
    shape ``(...)``.
    """
    vals = np.asarray(values, dtype=np.float64)
    reg = np.asarray(regime_ids, dtype=np.int64)
    if vals.shape[:-1] != reg.shape:
        raise ValueError(
            f"Shape mismatch: values leading shape {vals.shape[:-1]} != regime_ids shape {reg.shape}."
        )
    if vals.shape[-1] != len(sensor_cols):
        raise ValueError(
            f"Expected {len(sensor_cols)} sensor channels, got {vals.shape[-1]}."
        )

    mins, scales = _build_regime_lookup_arrays(scaler_params, sensor_cols)
    v_min = mins[reg]
    v_scale = scales[reg]
    return (vals - v_min) / v_scale


def inverse_transform_sensors(
    scaled_values: np.ndarray,
    regime_ids: np.ndarray,
    scaler_params: dict[str, Any],
    sensor_cols: Sequence[str] = SENSOR_COLS,
) -> np.ndarray:
    """Invert per-(regime, sensor) min-max scaling without clipping."""
    vals = np.asarray(scaled_values, dtype=np.float64)
    reg = np.asarray(regime_ids, dtype=np.int64)
    if vals.shape[:-1] != reg.shape:
        raise ValueError(
            f"Shape mismatch: scaled_values leading shape {vals.shape[:-1]} != regime_ids shape {reg.shape}."
        )
    if vals.shape[-1] != len(sensor_cols):
        raise ValueError(
            f"Expected {len(sensor_cols)} sensor channels, got {vals.shape[-1]}."
        )

    mins, scales = _build_regime_lookup_arrays(scaler_params, sensor_cols)
    v_min = mins[reg]
    v_scale = scales[reg]
    return vals * v_scale + v_min


def transform_op_settings(
    op_values: np.ndarray,
    scaler_params: dict[str, Any],
    op_cols: Sequence[str] = OP_SETTING_COLS,
) -> np.ndarray:
    """Apply global TRAIN-fitted min-max scaling to operating settings."""
    vals = np.asarray(op_values, dtype=np.float64)
    mins = np.array([float(scaler_params["op_settings"][c]["min"]) for c in op_cols], dtype=np.float64)
    scales = np.array([float(scaler_params["op_settings"][c]["scale"]) for c in op_cols], dtype=np.float64)
    return (vals - mins) / scales


def apply_scaler_to_dataframe(
    df_with_regimes: pd.DataFrame,
    scaler_params: dict[str, Any],
    sensor_cols: Sequence[str] = SENSOR_COLS,
) -> pd.DataFrame:
    """Return a copy of ``df_with_regimes`` with scaled sensor columns (no clipping)."""
    out = df_with_regimes.copy()
    scaled = transform_sensors(
        out[list(sensor_cols)].to_numpy(dtype=np.float64),
        out["regime_id"].to_numpy(dtype=np.int64),
        scaler_params=scaler_params,
        sensor_cols=sensor_cols,
    )
    for j, col in enumerate(sensor_cols):
        out[col] = scaled[:, j]
    return out


def count_out_of_train_range(
    scaled_df: pd.DataFrame,
    split_dict: dict[str, Any],
    sensor_cols: Sequence[str] = SENSOR_COLS,
    tol: float = 1e-12,
) -> pd.DataFrame:
    """Count scaled sensor values outside ``[0, 1]`` (below 0 or above 1) per split."""
    rows: list[dict[str, Any]] = []
    for split_name in ("train", "val", "test"):
        uids = set(split_dict[split_name])
        sub = scaled_df[scaled_df["engine_uid"].isin(uids)]
        arr = sub[list(sensor_cols)].to_numpy(dtype=np.float64)
        n_below = int((arr < -tol).sum())
        n_above = int((arr > 1.0 + tol).sum())
        n_total = int(arr.size)
        n_oor = n_below + n_above
        rows.append(
            {
                "seed": int(split_dict["seed"]),
                "split": split_name,
                "n_engines": len(uids),
                "n_rows": len(sub),
                "total_values": n_total,
                "below_zero": n_below,
                "above_one": n_above,
                "out_of_range_total": n_oor,
                "out_of_range_pct": round(100.0 * n_oor / n_total, 4) if n_total else 0.0,
            }
        )
    return pd.DataFrame(rows)


def run_scaling_for_all_seeds(
    config_path: str | Path | None = None,
) -> pd.DataFrame:
    """Fit, persist, and audit per-(seed, regime, sensor) scalers for seeds 0-4."""
    config = load_config(config_path)
    splits_dir = resolve_path(config, "splits_dir")
    processed_dir = resolve_path(config, "processed_dir")
    scalers_dir = processed_dir / "scalers"
    scalers_dir.mkdir(parents=True, exist_ok=True)

    n_regimes = int(config["regimes"]["n_regimes"])
    n_init = int(config["regimes"].get("n_init", 20))
    eps = float(config["scaling"]["eps"])
    seeds = [int(s) for s in config["expanded_split_seeds"]]

    df = load_unified_cmapss(config_path)
    oor_frames: list[pd.DataFrame] = []

    for seed in seeds:
        split = load_split(splits_dir / f"cmapss_unified_split_seed{seed}.json")
        df_reg, _ = fit_and_assign_regimes(
            df=df,
            train_uids=split["train"],
            seed=seed,
            n_regimes=n_regimes,
            n_init=n_init,
        )
        scaler = fit_regime_minmax_scaler(
            df_with_regimes=df_reg,
            train_uids=split["train"],
            seed=seed,
            n_regimes=n_regimes,
            eps=eps,
        )
        save_scaler(scaler, scalers_dir / f"scaler_seed{seed}.json")

        scaled_df = apply_scaler_to_dataframe(df_reg, scaler)
        oor_df = count_out_of_train_range(scaled_df, split)
        oor_frames.append(oor_df)

        for _, r in oor_df.iterrows():
            LOGGER.info(
                "Seed %d | split=%s | out-of-range=%d/%d (%.4f%%; below_0=%d, above_1=%d)",
                seed,
                r["split"],
                r["out_of_range_total"],
                r["total_values"],
                r["out_of_range_pct"],
                r["below_zero"],
                r["above_one"],
            )

    all_oor = pd.concat(oor_frames, ignore_index=True)
    all_oor.to_csv(scalers_dir / "out_of_range_summary.csv", index=False)
    return all_oor


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
    oor = run_scaling_for_all_seeds()
    print("\n=== Out-of-train-range values per (seed, split) ===")
    print(oor.to_string(index=False))
