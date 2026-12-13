"""Noise floor estimation (TRAIN engines only), excess-error/skill helpers, and Stage 7D split loader."""

from __future__ import annotations

import logging
import sys
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd
from scipy.signal import savgol_filter

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from experiments.common import get_provenance
from src.data.regimes import fit_and_assign_regimes
from src.data.scaling import (
    _build_regime_lookup_arrays,
    fit_regime_minmax_scaler,
    load_scaler,
    save_scaler,
    transform_sensors,
)
from src.data.sensors import load_selected_sensors
from src.data.splits import generate_stratified_split, load_split, save_split
from src.data.unified import load_unified_cmapss
from src.data.windows import LazyWindowStore
from src.utils.config import get_project_root, load_config, resolve_path

LOGGER = logging.getLogger("hankel_vs_lstm")


def load_stage7d_config(config_path: str | Path = "configs/experiments_7d.yaml") -> dict[str, Any]:
    """Load Stage 7D YAML configuration."""
    return load_config(config_path)


def compute_skill_vs_persistence(
    rmse: float | np.ndarray,
    rmse_persistence: float | np.ndarray,
) -> float | np.ndarray:
    """Compute skill score relative to persistence: ``1 - RMSE / RMSE_persistence``."""
    r = np.asarray(rmse, dtype=np.float64)
    rp = np.asarray(rmse_persistence, dtype=np.float64)
    with np.errstate(divide="ignore", invalid="ignore"):
        out = np.where(rp > 0.0, 1.0 - (r / rp), np.nan)
    if np.ndim(rmse) == 0 and np.ndim(rmse_persistence) == 0:
        return float(out)
    return out


def compute_excess_error(
    rmse: float | np.ndarray,
    floor: float | np.ndarray,
    sensitivity_pct: float = 0.10,
) -> tuple[float | np.ndarray, float | np.ndarray, float | np.ndarray]:
    """Compute excess error above noise floor and sensitivity range ``floor +/- pct``.

    Higher floor yields lower excess error, so ``excess_low`` corresponds to
    ``floor * (1 + sensitivity_pct)`` and ``excess_high`` corresponds to
    ``floor * (1 - sensitivity_pct)``.
    """
    r = np.asarray(rmse, dtype=np.float64)
    fl = np.asarray(floor, dtype=np.float64)
    fl_lo = fl * (1.0 - float(sensitivity_pct))
    fl_hi = fl * (1.0 + float(sensitivity_pct))
    excess = np.sqrt(np.maximum(r * r - fl * fl, 0.0))
    excess_lo = np.sqrt(np.maximum(r * r - fl_hi * fl_hi, 0.0))
    excess_hi = np.sqrt(np.maximum(r * r - fl_lo * fl_lo, 0.0))
    if np.ndim(rmse) == 0 and np.ndim(floor) == 0:
        return float(excess), float(excess_lo), float(excess_hi)
    return excess, excess_lo, excess_hi


def ensure_split_and_store_for_seed(
    seed: int,
    base_config_path: str | Path = "configs/base.yaml",
    extra_dir: str | Path = "data/processed/exp2_extra_splits",
    sensor_set: str = "default",
) -> tuple[dict[str, Any], LazyWindowStore, dict[str, Any]]:
    """Load frozen Stage 1B/2 artifacts for seeds 0-4, or generate stratified TRAIN-only splits/scalers for extra seeds."""
    seed = int(seed)
    root = get_project_root()
    base_cfg = load_config(base_config_path)
    frozen_seeds = [int(s) for s in base_cfg.get("expanded_split_seeds", [0, 1, 2, 3, 4])]

    if seed in frozen_seeds:
        split_path = resolve_path(base_cfg, "splits_dir") / f"cmapss_unified_split_seed{seed}.json"
        scaler_path = resolve_path(base_cfg, "processed_dir") / "scalers" / f"scaler_seed{seed}.json"
        split_dict = load_split(split_path)
        scaler_params = load_scaler(scaler_path)
        store = LazyWindowStore(seed=seed, sensor_set=sensor_set, config_path=base_config_path)
        return split_dict, store, scaler_params

    extra_root = Path(extra_dir)
    if not extra_root.is_absolute():
        extra_root = root / extra_root
    extra_root.mkdir(parents=True, exist_ok=True)
    split_path = extra_root / f"cmapss_unified_split_seed{seed}.json"
    regimes_path = extra_root / f"cmapss_unified_regimes_seed{seed}.parquet"
    scaler_path = extra_root / f"scaler_seed{seed}.json"

    unified_df = load_unified_cmapss(base_config_path)

    if split_path.exists():
        split_dict = load_split(split_path)
    else:
        meta = (
            unified_df[["engine_uid", "dataset", "source"]]
            .drop_duplicates("engine_uid")
            .reset_index(drop=True)
        )
        split_cfg = base_cfg["splits"]
        split_dict = generate_stratified_split(
            engine_metadata=meta,
            stratify_cols=("dataset", "source"),
            id_col="engine_uid",
            train_ratio=float(split_cfg["train_ratio"]),
            val_ratio=float(split_cfg["val_ratio"]),
            test_ratio=float(split_cfg["test_ratio"]),
            seed=seed,
            nested_fractions=tuple(float(f) for f in split_cfg["expanded_nested_fractions"]),
            dataset_name="CMAPSS_UNIFIED",
        )
        save_split(split_dict, split_path)

    train_uids = set(str(u) for u in split_dict["train"])
    if regimes_path.exists():
        df_reg = pd.read_parquet(regimes_path)
    else:
        reg_cfg = base_cfg["regimes"]
        df_reg, _ = fit_and_assign_regimes(
            unified_df,
            train_uids=train_uids,
            seed=seed,
            n_regimes=int(reg_cfg["n_regimes"]),
            n_init=int(reg_cfg["n_init"]),
            verify_structure=True,
        )
        df_reg.to_parquet(regimes_path, index=False)

    if scaler_path.exists():
        scaler_params = load_scaler(scaler_path)
    else:
        eps = float(base_cfg["scaling"]["eps"])
        scaler_params = fit_regime_minmax_scaler(
            df_reg,
            train_uids=train_uids,
            seed=seed,
            n_regimes=int(base_cfg["regimes"]["n_regimes"]),
            eps=eps,
        )
        save_scaler(scaler_params, scaler_path)

    store = LazyWindowStore(
        seed=seed,
        sensor_set=sensor_set,
        config_path=base_config_path,
        unified_df=df_reg,
        split_dict=split_dict,
        scaler_params=scaler_params,
    )
    return split_dict, store, scaler_params


def _compute_pooled_train_stds_from_df(
    train_df: pd.DataFrame,
    sensor_cols: Sequence[str],
) -> np.ndarray:
    """Compute pooled original-unit std over observed TRAIN-split rows only."""
    sub = train_df[train_df["observed"]] if "observed" in train_df.columns else train_df
    arr = sub[list(sensor_cols)].to_numpy(dtype=np.float64)
    return np.maximum(np.std(arr, axis=0, ddof=0), 1e-12)


def estimate_noise_floor_from_train_engines(
    config_path: str | Path = "configs/experiments_7d.yaml",
    seeds: Sequence[int] = (0, 1, 2, 3, 4),
    smoother_window: int | None = None,
    smoother_polyorder: int | None = None,
    sensitivity_pct: float | None = None,
    df_override: pd.DataFrame | None = None,
    split_overrides: dict[int, dict[str, Any]] | None = None,
    scaler_overrides: dict[int, dict[str, Any]] | None = None,
    sensor_cols_override: Sequence[str] | None = None,
    save_csv: bool = True,
    output_csv_override: str | Path | None = None,
) -> pd.DataFrame:
    """Estimate 1-step irreducible white-noise RMSE floor on TRAIN engines only.

    Uses two complementary estimators per engine (averaged uniformly across engines):
      1. Local linear smoother (Savitzky-Golay filter with window w, polyorder p=1) on
         interior cycles ``[half : -half]``, DoF-corrected by ``sqrt(w / (w - 1))``:
         ``sigma_smooth = sqrt(w / (w - 1) * mean(r_t^2))``.
      2. First differences ``Delta x_t = x_t - x_{t-1}`` scaled by ``1 / sqrt(2)``:
         ``sigma_diff = sqrt(mean(Delta x_t^2) / 2)``.

    Under additive independent sensor noise ``x_t = s_t + eps_t`` where ``s_t`` is
    locally linear over ``w=7`` cycles, the 1-step irreducible forecast RMSE floor is
    ``sigma_eps`` (whereas Persistence incurs ``sqrt(2) * sigma_eps``).

    Reports both regime-normalized (``rmse``) and common pooled-std (``rmse_common``)
    units, per sensor and averaged across the selected sensors, with +/- sensitivity%.
    Strictly touches ONLY ``train`` engines; val/test rows are discarded before computing
    pooled stds or noise residuals.
    """
    root = get_project_root()
    cfg_path = Path(config_path)
    if not cfg_path.is_absolute():
        cfg_path = root / cfg_path
    cfg7d = load_stage7d_config(cfg_path)
    base_cfg_path = root / str(cfg7d["base_config"])
    base_cfg = load_config(base_cfg_path)
    nf_cfg = cfg7d["noise_floor"]
    w = int(smoother_window if smoother_window is not None else nf_cfg["smoother_window"])
    p = int(smoother_polyorder if smoother_polyorder is not None else nf_cfg["smoother_polyorder"])
    sens = float(sensitivity_pct if sensitivity_pct is not None else nf_cfg["sensitivity_pct"])
    if w % 2 == 0 or w < 5:
        raise ValueError(f"smoother_window must be odd and >= 5, got {w}")
    half = (w - 1) // 2
    dof_factor = np.sqrt(float(w) / float(w - 1))

    sensor_cols = (
        list(sensor_cols_override)
        if sensor_cols_override is not None
        else load_selected_sensors(sensor_set="default")
    )
    unified_base = df_override if df_override is not None else load_unified_cmapss(base_cfg_path)
    commit, cfg_hash = get_provenance(root, "configs/experiments_7d.yaml")

    per_seed_rows: list[dict[str, Any]] = []
    for seed in seeds:
        seed = int(seed)
        if split_overrides is not None and seed in split_overrides:
            split_dict = split_overrides[seed]
        else:
            split_path = resolve_path(base_cfg, "splits_dir") / f"cmapss_unified_split_seed{seed}.json"
            split_dict = load_split(split_path)

        train_uids = set(str(u) for u in split_dict["train"])
        # Filter strictly to TRAIN engines only before regimes/scaling/residuals; val and test rows never enter.
        train_df = unified_base[unified_base["engine_uid"].astype(str).isin(train_uids)].copy()
        if "observed" in train_df.columns:
            train_df = train_df[train_df["observed"]].copy()

        if "regime_id" not in train_df.columns or train_df["regime_id"].isna().any():
            reg_cfg = base_cfg["regimes"]
            n_reg = int(reg_cfg["n_regimes"]) if df_override is None else int(
                min(int(reg_cfg["n_regimes"]), len(train_df))
            )
            train_df, _ = fit_and_assign_regimes(
                train_df,
                train_uids=train_uids,
                seed=seed,
                n_regimes=n_reg,
                n_init=int(reg_cfg["n_init"]),
                verify_structure=(df_override is None),
            )

        if scaler_overrides is not None and seed in scaler_overrides:
            scaler_params = scaler_overrides[seed]
        elif df_override is None:
            scaler_path = resolve_path(base_cfg, "processed_dir") / "scalers" / f"scaler_seed{seed}.json"
            scaler_params = load_scaler(scaler_path)
        else:
            scaler_params = fit_regime_minmax_scaler(
                train_df,
                train_uids=train_uids,
                seed=seed,
                n_regimes=int(train_df["regime_id"].nunique()),
                eps=float(base_cfg["scaling"]["eps"]),
                sensor_cols=sensor_cols,
            )

        train_df = train_df.sort_values(["engine_uid", "cycle"], kind="mergesort").reset_index(drop=True)
        pooled_stds = _compute_pooled_train_stds_from_df(train_df, sensor_cols)
        _, reg_scales = _build_regime_lookup_arrays(scaler_params, sensor_cols)

        eng_records: list[dict[str, Any]] = []
        for uid, grp in train_df.groupby("engine_uid", sort=False):
            raw = grp[sensor_cols].to_numpy(dtype=np.float64)
            regs = grp["regime_id"].to_numpy(dtype=np.int64)
            norm = transform_sensors(raw, regs, scaler_params, sensor_cols=sensor_cols)
            t_len = norm.shape[0]
            if t_len < max(w + 2, int(nf_cfg["min_cycle_length"])):
                continue

            # Savitzky-Golay residual in regime-normalized space (free of regime-switching jumps),
            # then mapped to physical units using each cycle's observed regime scale and normalized
            # by pooled TRAIN sensor std for rmse_common.
            sm_norm = savgol_filter(norm, window_length=w, polyorder=p, axis=0)
            r_norm = norm[half:-half] - sm_norm[half:-half]
            cyc_scales = reg_scales[regs[half:-half]]
            r_comm = (r_norm * cyc_scales) / pooled_stds[None, :]
            sig_smooth_norm = dof_factor * np.sqrt(np.mean(r_norm * r_norm, axis=0))
            sig_smooth_comm = dof_factor * np.sqrt(np.mean(r_comm * r_comm, axis=0))

            # First differences in regime-normalized space, similarly scaled for rmse_common.
            dx_norm = np.diff(norm, axis=0)
            pair_scales = np.sqrt(0.5 * (reg_scales[regs[:-1]] ** 2 + reg_scales[regs[1:]] ** 2))
            dx_comm = (dx_norm * pair_scales) / pooled_stds[None, :]
            sig_diff_norm = np.sqrt(np.mean(dx_norm * dx_norm, axis=0) / 2.0)
            sig_diff_comm = np.sqrt(np.mean(dx_comm * dx_comm, axis=0) / 2.0)

            eng_records.append(
                {
                    "engine_uid": str(uid),
                    "dataset": str(grp["dataset"].iloc[0]),
                    "n_cycles": int(t_len),
                    "smooth_norm": sig_smooth_norm,
                    "smooth_comm": sig_smooth_comm,
                    "diff_norm": sig_diff_norm,
                    "diff_comm": sig_diff_comm,
                }
            )

        for scope in ("unified", "FD001", "FD002", "FD003", "FD004"):
            sub = eng_records if scope == "unified" else [e for e in eng_records if e["dataset"] == scope]
            if not sub:
                continue
            sm_n = np.vstack([e["smooth_norm"] for e in sub]).mean(axis=0)
            sm_c = np.vstack([e["smooth_comm"] for e in sub]).mean(axis=0)
            df_n = np.vstack([e["diff_norm"] for e in sub]).mean(axis=0)
            df_c = np.vstack([e["diff_comm"] for e in sub]).mean(axis=0)

            for unit, sm_vec, df_vec in (("rmse", sm_n, df_n), ("rmse_common", sm_c, df_c)):
                for j, s_col in enumerate(sensor_cols):
                    per_seed_rows.append(
                        {
                            "seed": seed,
                            "dataset": scope,
                            "unit": unit,
                            "sensor": s_col,
                            "n_train_engines": len(sub),
                            "floor_smoother": float(sm_vec[j]),
                            "floor_first_diff": float(df_vec[j]),
                        }
                    )
                per_seed_rows.append(
                    {
                        "seed": seed,
                        "dataset": scope,
                        "unit": unit,
                        "sensor": "mean",
                        "n_train_engines": len(sub),
                        "floor_smoother": float(sm_vec.mean()),
                        "floor_first_diff": float(df_vec.mean()),
                    }
                )

    seed_df = pd.DataFrame(per_seed_rows)
    agg = (
        seed_df.groupby(["dataset", "unit", "sensor"], as_index=False, sort=False)
        .agg(
            n_seeds=("seed", "nunique"),
            n_train_engines_mean=("n_train_engines", "mean"),
            floor_smoother=("floor_smoother", "mean"),
            floor_smoother_seed_std=("floor_smoother", "std"),
            floor_first_diff=("floor_first_diff", "mean"),
            floor_first_diff_seed_std=("floor_first_diff", "std"),
        )
        .fillna(0.0)
    )
    agg["floor_primary"] = agg["floor_smoother"]
    agg["floor_low"] = agg["floor_primary"] * (1.0 - sens)
    agg["floor_high"] = agg["floor_primary"] * (1.0 + sens)
    agg["floor_first_diff_low"] = agg["floor_first_diff"] * (1.0 - sens)
    agg["floor_first_diff_high"] = agg["floor_first_diff"] * (1.0 + sens)
    agg["smoother_method"] = f"savgol(window={w},polyorder={p},dof=sqrt(w/(w-1)))"
    agg["assumption"] = (
        "Additive zero-mean independent white noise eps_t around locally linear signal over w=7 interior cycles; "
        "TRAIN-split engines only; primary floor = floor_smoother with +/-10% sensitivity bounds."
    )
    agg["git_commit"] = commit
    agg["config_hash"] = cfg_hash

    if save_csv:
        out_path = Path(output_csv_override if output_csv_override is not None else root / nf_cfg["output_csv"])
        out_path.parent.mkdir(parents=True, exist_ok=True)
        agg.to_csv(out_path, index=False)
        LOGGER.info("Saved train-only noise floor table to %s (%d rows)", out_path, len(agg))
    return agg


def get_noise_floor_lookup(
    csv_path: str | Path = "results/noise_floor_train.csv",
    sensor: str = "mean",
    estimator: str = "smoother",
) -> dict[tuple[str, str], tuple[float, float, float]]:
    """Return ``(dataset, unit) -> (floor, floor_low, floor_high)`` from saved CSV."""
    p = Path(csv_path)
    if not p.is_absolute():
        p = get_project_root() / p
    df = pd.read_csv(p)
    sub = df[df["sensor"] == sensor]
    col = "floor_smoother" if estimator == "smoother" else "floor_first_diff"
    lo_col = "floor_low" if estimator == "smoother" else "floor_first_diff_low"
    hi_col = "floor_high" if estimator == "smoother" else "floor_first_diff_high"
    return {
        (str(r["dataset"]), str(r["unit"])): (float(r[col]), float(r[lo_col]), float(r[hi_col]))
        for _, r in sub.iterrows()
    }


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    df = estimate_noise_floor_from_train_engines(save_csv=True)
    overall = df[df["sensor"] == "mean"][
        ["dataset", "unit", "n_train_engines_mean", "floor_smoother", "floor_first_diff", "floor_low", "floor_high"]
    ]
    print(overall.to_string(index=False))


if __name__ == "__main__":
    main()
