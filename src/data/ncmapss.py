"""N-CMAPSS (Dataset-2) variable schema, strict input guardrails, and flight aggregation.

Reference: Arias Chao et al., "Aircraft Engine Run-to-Failure Dataset under
Real Flight Conditions for Prognostics and Diagnostics", Data 2021, 6(1), 5.
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

import h5py
import numpy as np
import pandas as pd

# Operating / scenario descriptors (W): measurable flight conditions.
NCMAPSS_SCENARIO_DESCRIPTORS: tuple[str, ...] = ("alt", "Mach", "TRA", "T2")

# Physical measured sensors (X_s): valid real-machine model inputs.
NCMAPSS_MEASURED_SENSORS: tuple[str, ...] = (
    "T24",
    "T30",
    "T48",
    "T50",
    "P15",
    "P2",
    "P21",
    "P24",
    "Ps30",
    "P40",
    "P50",
    "Nf",
    "Nc",
    "Wf",
)

# Virtual sensors (X_v): unmeasured cycle-model quantities (NEVER valid model inputs).
NCMAPSS_VIRTUAL_SENSORS: tuple[str, ...] = (
    "T40",
    "P30",
    "P45",
    "W21",
    "W22",
    "W25",
    "W31",
    "W32",
    "W48",
    "W50",
    "SmFan",
    "SmLPC",
    "SmHPC",
    "phi",
)

# Hidden health parameters (theta): ground-truth degradation modifiers (NEVER model inputs).
NCMAPSS_HEALTH_PARAMETERS: tuple[str, ...] = (
    "fan_eff_mod",
    "fan_flow_mod",
    "LPC_eff_mod",
    "LPC_flow_mod",
    "HPC_eff_mod",
    "HPC_flow_mod",
    "HPT_eff_mod",
    "HPT_flow_mod",
    "LPT_eff_mod",
    "LPT_flow_mod",
)

NCMAPSS_AUXILIARY: tuple[str, ...] = ("unit", "cycle", "Fc", "hs")

FORBIDDEN_INPUT_VARIABLES: frozenset[str] = frozenset(
    (*NCMAPSS_VIRTUAL_SENSORS, *NCMAPSS_HEALTH_PARAMETERS)
)


def get_ncmapss_model_input_columns(aggregated: bool = True) -> list[str]:
    """Return allowed model input feature names for N-CMAPSS.

    Strictly includes scenario descriptors ``W`` and measured sensors ``X_s``
    (or their per-flight ``_mean`` / ``_std`` aggregations) and forbids all
    virtual sensors ``X_v`` and hidden health parameters ``theta``.
    """
    if not aggregated:
        cols = [*NCMAPSS_SCENARIO_DESCRIPTORS, *NCMAPSS_MEASURED_SENSORS]
    else:
        cols = [
            *(f"{c}_mean" for c in NCMAPSS_SCENARIO_DESCRIPTORS),
            *(f"{c}_mean" for c in NCMAPSS_MEASURED_SENSORS),
            *(f"{c}_std" for c in NCMAPSS_MEASURED_SENSORS),
        ]
    assert_no_forbidden_features(cols)
    return cols


def assert_no_forbidden_features(feature_names: Iterable[str]) -> None:
    """Assert that no virtual sensor (X_v) or health parameter (theta) appears."""
    leaks: list[str] = []
    for name in feature_names:
        base = name.removesuffix("_mean").removesuffix("_std")
        if base in FORBIDDEN_INPUT_VARIABLES or name in FORBIDDEN_INPUT_VARIABLES:
            leaks.append(name)
    if leaks:
        raise ValueError(
            "Forbidden N-CMAPSS virtual sensors or hidden health parameters "
            f"detected in model inputs: {sorted(leaks)}"
        )


def _decode_str_array(arr: np.ndarray) -> list[str]:
    return [
        x.decode("utf-8") if isinstance(x, (bytes, np.bytes_)) else str(x)
        for x in arr
    ]


def aggregate_ncmapss_h5_to_cycles(
    h5_path: str | Path,
    split_group: str = "dev",
) -> pd.DataFrame:
    """Aggregate high-frequency N-CMAPSS flight rows into one row per (unit, cycle).

    Reads only ``A_{split}``, ``W_{split}``, ``X_s_{split}``, and ``Y_{split}``
    (never exposing ``X_v`` or ``theta`` as model inputs) and summarizes each
    flight with per-cycle mean and standard deviation of measured sensors plus
    mean operating scenario descriptors.
    """
    if split_group not in {"dev", "test"}:
        raise ValueError(f"split_group must be 'dev' or 'test', got {split_group!r}.")

    path = Path(h5_path)
    if not path.exists():
        raise FileNotFoundError(f"N-CMAPSS HDF5 file not found: {path}")

    with h5py.File(path, "r") as hf:
        a_arr = hf[f"A_{split_group}"][:]
        w_arr = hf[f"W_{split_group}"][:]
        xs_arr = hf[f"X_s_{split_group}"][:]
        y_arr = hf[f"Y_{split_group}"][:].ravel()

        a_var = _decode_str_array(hf["A_var"][:])
        w_var = _decode_str_array(hf["W_var"][:])
        xs_var = _decode_str_array(hf["X_s_var"][:])

    assert_no_forbidden_features([*w_var, *xs_var])

    df_a = pd.DataFrame(a_arr, columns=a_var)
    df_w = pd.DataFrame(w_arr, columns=w_var)
    df_xs = pd.DataFrame(xs_arr, columns=xs_var)
    df = pd.concat([df_a[["unit", "cycle"]], df_w, df_xs], axis=1)
    df["RUL"] = y_arr.astype(np.int64)
    df["unit"] = df["unit"].astype(np.int64)
    df["cycle"] = df["cycle"].astype(np.int64)

    agg_spec: dict[str, list[str] | str] = {col: "mean" for col in w_var}
    for col in xs_var:
        agg_spec[col] = ["mean", "std"]
    agg_spec["RUL"] = "first"

    grouped = df.groupby(["unit", "cycle"], sort=True).agg(agg_spec)
    flat_cols: list[str] = []
    for col, stat in grouped.columns.to_flat_index():
        if col == "RUL":
            flat_cols.append("RUL")
        else:
            flat_cols.append(f"{col}_{stat}")
    grouped.columns = flat_cols
    grouped = grouped.reset_index()
    grouped["source_file"] = path.name
    grouped["split_group"] = split_group
    return grouped
