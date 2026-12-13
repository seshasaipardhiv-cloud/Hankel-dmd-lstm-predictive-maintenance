"""Custom domain/regime/transfer/truncated LazyWindowStore builders for Stage 7B."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd
from scipy.spatial.distance import pdist
from sklearn.cluster import KMeans

from src.data.loader import OP_SETTING_COLS, SENSOR_COLS
from src.data.regimes import fit_and_assign_regimes
from src.data.scaling import (
    apply_scaler_to_dataframe,
    fit_regime_minmax_scaler,
    load_scaler,
    transform_op_settings,
    transform_sensors,
)
from src.data.sensors import load_selected_sensors
from src.data.splits import load_split
from src.data.unified import load_unified_cmapss
from src.data.windows import EngineTrajectory, LazyWindowStore
from src.models.base import Forecaster
from src.utils.config import load_config, resolve_path
from src.utils.seed import set_seed

LOGGER = logging.getLogger("hankel_vs_lstm")

DATASET_META: dict[str, dict[str, int]] = {
    "FD001": {"n_regimes": 1, "n_faults": 1},
    "FD002": {"n_regimes": 6, "n_faults": 1},
    "FD003": {"n_regimes": 1, "n_faults": 2},
    "FD004": {"n_regimes": 6, "n_faults": 2},
}


class CustomArrayWindowStore(LazyWindowStore):
    """Lightweight LazyWindowStore built directly from pre-assigned regimes & scaler."""

    def __init__(
        self,
        df_with_regimes: pd.DataFrame,
        split_dict: dict[str, Any],
        scaler_params: dict[str, Any],
        seed: int,
        sensor_set: str = "default",
        config_path: str | Path | None = None,
    ) -> None:
        self.config = load_config(config_path)
        self.seed = int(seed)
        self.sensor_set = sensor_set

        win_cfg = self.config["windowing"]
        self.window_len = int(win_cfg["window_len"])
        self.max_horizon = int(win_cfg["max_horizon"])
        self.stride_train = int(win_cfg.get("stride_train", 1))
        self.stride_eval = int(win_cfg.get("stride_eval", 1))
        self.include_op_settings = bool(win_cfg.get("include_op_settings", False))
        self.sensor_cols: list[str] = load_selected_sensors(sensor_set=sensor_set)
        self.split_dict = split_dict
        self.scaler_params = scaler_params
        self.regime_summary: dict[str, Any] = {}

        uid_to_split: dict[str, str] = {}
        for split_name in ("train", "val", "test"):
            for uid in split_dict[split_name]:
                uid_s = str(uid)
                if uid_s in uid_to_split:
                    raise ValueError(f"Engine {uid_s} appears in multiple splits.")
                uid_to_split[uid_s] = split_name

        df_sub = df_with_regimes[
            df_with_regimes["observed"] & df_with_regimes["engine_uid"].isin(uid_to_split)
        ].copy()
        df_sub = df_sub.sort_values(["engine_uid", "cycle"], kind="mergesort")

        self.engines: dict[str, EngineTrajectory] = {}
        for uid, grp in df_sub.groupby("engine_uid", sort=False):
            cycles = grp["cycle"].to_numpy(dtype=np.int32)
            expected = np.arange(1, len(cycles) + 1, dtype=np.int32)
            if not np.array_equal(cycles, expected):
                raise ValueError(f"Engine {uid} cycles are not consecutive starting at 1.")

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
                op_scaled = transform_op_settings(
                    grp[OP_SETTING_COLS].to_numpy(dtype=np.float64),
                    scaler_params=self.scaler_params,
                ).astype(np.float32)

            life_total = int(grp["life_total"].iloc[0])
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
                life_fraction=grp["life_fraction"].to_numpy(dtype=np.float32),
                cycles_to_failure=(life_total - cycles).astype(np.int32),
            )
        self.skipped_short_engines: dict[int, list[str]] = {}


def fit_kmeans_regimes_subset(
    train_df: pd.DataFrame,
    seed: int,
    n_regimes: int,
    n_init: int = 20,
    verify_separation: bool = True,
) -> dict[str, Any]:
    """Fit KMeans operating-regime model strictly on TRAIN rows (never val/test/target)."""
    set_seed(seed, logger=LOGGER)
    if train_df.empty:
        raise ValueError("Cannot fit regimes on empty training DataFrame.")
    x_train = train_df[OP_SETTING_COLS].to_numpy(dtype=np.float64)

    if int(n_regimes) == 1:
        centroid = x_train.mean(axis=0, keepdims=True)
        return {
            "n_regimes": 1,
            "kmeans": None,
            "raw_to_canonical": {0: 0},
            "ordered_centers": centroid,
        }

    km = KMeans(n_clusters=int(n_regimes), n_init=n_init, random_state=int(seed))
    km.fit(x_train)
    raw_centers = km.cluster_centers_
    sort_keys = [
        (round(float(c[0]), 2), round(float(c[1]), 3), round(float(c[2]), 1), idx)
        for idx, c in enumerate(raw_centers)
    ]
    sort_keys.sort()
    raw_to_canonical = {old_idx: new_idx for new_idx, (_, _, _, old_idx) in enumerate(sort_keys)}
    ordered_centers = np.vstack([raw_centers[old_idx] for _, _, _, old_idx in sort_keys])

    if verify_separation:
        raw_labels = km.predict(x_train)
        canon_labels = np.array([raw_to_canonical[int(lbl)] for lbl in raw_labels], dtype=np.int64)
        if len(np.unique(canon_labels)) != int(n_regimes):
            raise RuntimeError(f"Expected all {n_regimes} clusters populated on train rows.")
        min_dist = float(pdist(ordered_centers, metric="euclidean").min())
        max_rad = float(np.linalg.norm(x_train - ordered_centers[canon_labels], axis=1).max())
        if min_dist <= 2.0 * max_rad:
            raise RuntimeError(
                f"Weak cluster separation (min_dist={min_dist:.4f}, max_rad={max_rad:.4f})."
            )

    return {
        "n_regimes": int(n_regimes),
        "kmeans": km,
        "raw_to_canonical": raw_to_canonical,
        "ordered_centers": ordered_centers,
    }


def assign_kmeans_regimes(
    df: pd.DataFrame,
    regime_model: dict[str, Any],
) -> pd.DataFrame:
    """Assign canonical regime IDs using a pre-fitted KMeans model (Euclidean nearest centroid)."""
    out = df.copy()
    if int(regime_model["n_regimes"]) == 1 or regime_model["kmeans"] is None:
        out["regime_id"] = np.zeros(len(out), dtype=np.int64)
        return out

    km: KMeans = regime_model["kmeans"]
    rmap: dict[int, int] = regime_model["raw_to_canonical"]
    x = out[OP_SETTING_COLS].to_numpy(dtype=np.float64)
    raw_labels = km.predict(x)
    out["regime_id"] = np.array([rmap[int(lbl)] for lbl in raw_labels], dtype=np.int64)
    return out


def count_out_of_range_subset(
    df_with_regimes: pd.DataFrame,
    scaler_params: dict[str, Any],
    uids: Sequence[str] | set[str],
    sensor_cols: Sequence[str] = SENSOR_COLS,
    tol: float = 1e-12,
) -> dict[str, Any]:
    """Count scaled sensor values outside [0, 1] for a target engine subset."""
    sub = df_with_regimes[df_with_regimes["engine_uid"].isin(set(uids))]
    scaled_df = apply_scaler_to_dataframe(sub, scaler_params, sensor_cols=sensor_cols)
    arr = scaled_df[list(sensor_cols)].to_numpy(dtype=np.float64)
    n_below = int((arr < -tol).sum())
    n_above = int((arr > 1.0 + tol).sum())
    n_total = int(arr.size)
    n_oor = n_below + n_above
    return {
        "n_engines": int(sub["engine_uid"].nunique()),
        "n_rows": int(len(sub)),
        "total_values": n_total,
        "below_zero": n_below,
        "above_one": n_above,
        "out_of_range_total": n_oor,
        "out_of_range_pct": round(100.0 * n_oor / n_total, 4) if n_total else 0.0,
    }


def fit_single_dataset_domain_artifacts(
    dataset: str,
    seed: int,
    regime_mode: str = "regime_aware",
    unified_df: pd.DataFrame | None = None,
    config_path: str | Path | None = None,
) -> dict[str, Any]:
    """Fit KMeans regimes + min-max scaler strictly on dataset's TRAIN split."""
    if regime_mode not in {"regime_aware", "global_single_regime"}:
        raise ValueError(f"Unsupported regime_mode: {regime_mode!r}")

    cfg = load_config(config_path)
    splits_dir = resolve_path(cfg, "splits_dir")
    eps = float(cfg["scaling"]["eps"])
    n_init = int(cfg["regimes"].get("n_init", 20))
    split_dict = load_split(splits_dir / f"{dataset.lower()}_split_seed{seed}.json")

    df = unified_df if unified_df is not None else load_unified_cmapss(config_path)
    ds_df = df[df["dataset"] == dataset].copy()
    train_uids = set(split_dict["train"])
    train_only_df = ds_df[ds_df["engine_uid"].isin(train_uids)]

    if regime_mode == "regime_aware":
        n_regimes = int(DATASET_META[dataset]["n_regimes"])
    else:
        n_regimes = 1

    regime_model = fit_kmeans_regimes_subset(
        train_df=train_only_df,
        seed=seed,
        n_regimes=n_regimes,
        n_init=n_init,
        verify_separation=(n_regimes > 1),
    )
    ds_reg = assign_kmeans_regimes(ds_df, regime_model)
    scaler_params = fit_regime_minmax_scaler(
        df_with_regimes=ds_reg,
        train_uids=train_uids,
        seed=seed,
        n_regimes=n_regimes,
        eps=eps,
    )
    return {
        "dataset": dataset,
        "seed": int(seed),
        "regime_mode": regime_mode,
        "n_regimes": n_regimes,
        "split_dict": split_dict,
        "regime_model": regime_model,
        "scaler_params": scaler_params,
        "ds_with_regimes": ds_reg,
    }


def build_single_dataset_store(
    dataset: str,
    seed: int,
    regime_mode: str = "regime_aware",
    unified_df: pd.DataFrame | None = None,
    config_path: str | Path | None = None,
) -> tuple[CustomArrayWindowStore, dict[str, Any]]:
    """Construct LazyWindowStore restricted to one dataset's per-dataset split."""
    art = fit_single_dataset_domain_artifacts(
        dataset=dataset,
        seed=seed,
        regime_mode=regime_mode,
        unified_df=unified_df,
        config_path=config_path,
    )
    store = CustomArrayWindowStore(
        df_with_regimes=art["ds_with_regimes"],
        split_dict=art["split_dict"],
        scaler_params=art["scaler_params"],
        seed=seed,
        sensor_set="default",
        config_path=config_path,
    )
    return store, art


def build_transfer_store(
    source_dataset: str,
    target_dataset: str,
    seed: int,
    unified_df: pd.DataFrame | None = None,
    config_path: str | Path | None = None,
    source_artifacts: dict[str, Any] | None = None,
) -> tuple[CustomArrayWindowStore, dict[str, Any]]:
    """Build transfer store fitting regimes/scalers ONLY on source_dataset train engines."""
    df = unified_df if unified_df is not None else load_unified_cmapss(config_path)
    src_art = (
        source_artifacts
        if source_artifacts is not None
        else fit_single_dataset_domain_artifacts(
            dataset=source_dataset,
            seed=seed,
            regime_mode="regime_aware",
            unified_df=df,
            config_path=config_path,
        )
    )

    if source_dataset == target_dataset:
        store = CustomArrayWindowStore(
            df_with_regimes=src_art["ds_with_regimes"],
            split_dict=src_art["split_dict"],
            scaler_params=src_art["scaler_params"],
            seed=seed,
            sensor_set="default",
            config_path=config_path,
        )
        oor = count_out_of_range_subset(
            src_art["ds_with_regimes"],
            src_art["scaler_params"],
            src_art["split_dict"]["test"],
            sensor_cols=store.sensor_cols,
        )
        return store, {"source_artifacts": src_art, "target_oor": oor}

    cfg = load_config(config_path)
    splits_dir = resolve_path(cfg, "splits_dir")
    tgt_split = load_split(splits_dir / f"{target_dataset.lower()}_split_seed{seed}.json")
    tgt_test_uids = list(tgt_split["test"])

    # Assign regimes & scale target test engines strictly using source KMeans & source scaler
    tgt_df = df[(df["dataset"] == target_dataset) & (df["engine_uid"].isin(tgt_test_uids))].copy()
    tgt_with_reg = assign_kmeans_regimes(tgt_df, src_art["regime_model"])

    src_train_val_df = src_art["ds_with_regimes"][
        src_art["ds_with_regimes"]["engine_uid"].isin(
            set(src_art["split_dict"]["train"]) | set(src_art["split_dict"]["val"])
        )
    ]
    combined_df = pd.concat([src_train_val_df, tgt_with_reg], axis=0, ignore_index=True)

    transfer_split = {
        "dataset": f"{source_dataset}_to_{target_dataset}",
        "seed": int(seed),
        "train": list(src_art["split_dict"]["train"]),
        "val": list(src_art["split_dict"]["val"]),
        "test": tgt_test_uids,
    }
    store = CustomArrayWindowStore(
        df_with_regimes=combined_df,
        split_dict=transfer_split,
        scaler_params=src_art["scaler_params"],
        seed=seed,
        sensor_set="default",
        config_path=config_path,
    )
    oor = count_out_of_range_subset(
        tgt_with_reg,
        src_art["scaler_params"],
        tgt_test_uids,
        sensor_cols=store.sensor_cols,
    )
    return store, {"source_artifacts": src_art, "target_oor": oor}


class TransferGlobalDMDAdapter(Forecaster):
    """Apply a single source-dataset Global Hankel-DMD operator to target-dataset windows."""

    def __init__(self, base_model: Forecaster, source_dataset: str) -> None:
        super().__init__(name=base_model.name, params=dict(base_model.params))
        self.base_model = base_model
        self.source_dataset = str(source_dataset)
        self.requires_dataset_ids = bool(getattr(base_model, "requires_dataset_ids", False))
        for attr in ("fit_time_sec", "fit_peak_memory_mb"):
            if hasattr(base_model, attr):
                setattr(self, attr, getattr(base_model, attr))

    def n_trainable_params(self) -> int:
        return int(self.base_model.n_trainable_params()) if hasattr(self.base_model, "n_trainable_params") else 0

    def fit(self, train_data: Any, val_data: Any = None) -> "TransferGlobalDMDAdapter":
        return self

    def predict(self, X: np.ndarray, datasets: Sequence[str] | None = None) -> np.ndarray:
        if self.requires_dataset_ids:
            mapped = [self.source_dataset] * len(X)
            return self.base_model.predict(X, datasets=mapped)
        return self.base_model.predict(X)


def build_truncated_ablation_store(
    seed: int,
    use_truncated: bool,
    unified_df: pd.DataFrame | None = None,
    config_path: str | Path | None = None,
) -> tuple[LazyWindowStore, list[str]]:
    """Build unified store with/without truncated engines while holding test eval engines fixed."""
    cfg = load_config(config_path)
    splits_dir = resolve_path(cfg, "splits_dir")
    base_split = load_split(splits_dir / f"cmapss_unified_split_seed{seed}.json")

    df_all = unified_df if unified_df is not None else load_unified_cmapss(config_path)
    full_uids = set(df_all[df_all["source"] == "train_full"]["engine_uid"].unique())
    eval_full_test_uids = sorted([u for u in base_split["test"] if u in full_uids])

    if use_truncated:
        store = LazyWindowStore(seed=seed, sensor_set="default", config_path=config_path, unified_df=df_all)
        return store, eval_full_test_uids

    # Keep ONLY train_full engines across train/val/test and nested subsets
    no_trunc_split: dict[str, Any] = {
        "dataset": "CMAPSS_FULL_ONLY",
        "seed": int(seed),
        "train": [u for u in base_split["train"] if u in full_uids],
        "val": [u for u in base_split["val"] if u in full_uids],
        "test": eval_full_test_uids,
        "train_subsets": {
            k: [u for u in v if u in full_uids]
            for k, v in base_split["train_subsets"].items()
        },
    }
    df_full = df_all[df_all["source"] == "train_full"].copy()
    n_regimes = int(cfg["regimes"]["n_regimes"])
    n_init = int(cfg["regimes"].get("n_init", 20))
    eps = float(cfg["scaling"]["eps"])

    df_reg, reg_summary = fit_and_assign_regimes(
        df=df_full,
        train_uids=no_trunc_split["train"],
        seed=seed,
        n_regimes=n_regimes,
        n_init=n_init,
        verify_structure=True,
    )
    scaler_params = fit_regime_minmax_scaler(
        df_with_regimes=df_reg,
        train_uids=no_trunc_split["train"],
        seed=seed,
        n_regimes=n_regimes,
        eps=eps,
    )
    store = CustomArrayWindowStore(
        df_with_regimes=df_reg,
        split_dict=no_trunc_split,
        scaler_params=scaler_params,
        seed=seed,
        sensor_set="default",
        config_path=config_path,
    )
    store.regime_summary = reg_summary
    return store, eval_full_test_uids


def build_exp7_shared_scaler_stores(
    seed: int,
    unified_df: pd.DataFrame | None = None,
    config_path: str | Path | None = None,
) -> tuple[CustomArrayWindowStore, CustomArrayWindowStore, list[str]]:
    """Build (with_truncated, without_truncated) stores sharing ONE TRAIN-full-only scaler & KMeans."""
    cfg = load_config(config_path)
    splits_dir = resolve_path(cfg, "splits_dir")
    base_split = load_split(splits_dir / f"cmapss_unified_split_seed{seed}.json")

    df_all = unified_df if unified_df is not None else load_unified_cmapss(config_path)
    full_uids = set(df_all[df_all["source"] == "train_full"]["engine_uid"].unique())
    eval_full_test_uids = sorted([u for u in base_split["test"] if u in full_uids])

    no_trunc_split: dict[str, Any] = {
        "dataset": "CMAPSS_FULL_ONLY",
        "seed": int(seed),
        "train": [u for u in base_split["train"] if u in full_uids],
        "val": [u for u in base_split["val"] if u in full_uids],
        "test": eval_full_test_uids,
        "train_subsets": {
            k: [u for u in v if u in full_uids]
            for k, v in base_split["train_subsets"].items()
        },
    }
    with_split: dict[str, Any] = {
        "dataset": "CMAPSS_WITH_TRUNC_SHARED_SCALER",
        "seed": int(seed),
        "train": list(base_split["train"]),
        "val": list(base_split["val"]),
        "test": eval_full_test_uids,
        "train_subsets": {k: list(v) for k, v in base_split["train_subsets"].items()},
    }

    # Fit BOTH regimes and min-max scaler strictly on TRAIN full-run engines ONLY
    n_regimes = int(cfg["regimes"]["n_regimes"])
    n_init = int(cfg["regimes"].get("n_init", 20))
    eps = float(cfg["scaling"]["eps"])
    df_reg, _ = fit_and_assign_regimes(
        df=df_all,
        train_uids=no_trunc_split["train"],
        seed=seed,
        n_regimes=n_regimes,
        n_init=n_init,
        verify_structure=True,
    )
    shared_scaler = fit_regime_minmax_scaler(
        df_with_regimes=df_reg,
        train_uids=no_trunc_split["train"],
        seed=seed,
        n_regimes=n_regimes,
        eps=eps,
    )

    store_with = CustomArrayWindowStore(
        df_with_regimes=df_reg,
        split_dict=with_split,
        scaler_params=shared_scaler,
        seed=seed,
        sensor_set="default",
        config_path=config_path,
    )
    store_without = CustomArrayWindowStore(
        df_with_regimes=df_reg,
        split_dict=no_trunc_split,
        scaler_params=shared_scaler,
        seed=seed,
        sensor_set="default",
        config_path=config_path,
    )
    return store_with, store_without, eval_full_test_uids

