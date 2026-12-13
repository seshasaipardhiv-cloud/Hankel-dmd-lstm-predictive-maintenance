"""Shared frozen-hyperparameter model builders and provenance helpers for Stage 7A."""

from __future__ import annotations

import hashlib
import logging
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import psutil
import torch
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.windows import LazyWindowStore
from src.eval.timing import track_timing_and_memory
from src.models.baselines import LinearTrendForecaster, PersistenceForecaster
from src.models.hankel_dmd import HankelDMDForecaster
from src.models.lstm import LSTMForecaster, StreamedWindowIterable
from src.utils.config import get_project_root, load_config, resolve_path

LOGGER = logging.getLogger("hankel_vs_lstm")

ALL_MODELS_ORDER: list[tuple[str, str, str, str]] = [
    ("persistence", "Persistence", "#718096", ":"),
    ("linear_trend", "LinearTrend (k=30)", "#d69e2e", "--"),
    ("hankel_dmd_local", "Hankel-DMD (Local)", "#2b6cb0", "-."),
    ("hankel_dmd_global_per_dataset", "Hankel-DMD (Global)", "#2f855a", "-"),
    ("lstm", "LSTM (Tuned)", "#c53030", "-"),
]


def load_experiment_configs(
    root: Path | None = None,
    exp_config_name: str = "experiments_1_4.yaml",
) -> tuple[Path, dict[str, Any], dict[str, Any], dict[str, Any], dict[str, Any]]:
    """Load frozen Stage 6 configs alongside a Stage 7 experiment config."""
    proj_root = root if root is not None else get_project_root()
    base_cfg = load_config(proj_root / "configs" / "base.yaml")
    dmd_cfg = yaml.safe_load((proj_root / "configs" / "hankel_dmd_best.yaml").read_text(encoding="utf-8"))
    lstm_cfg = yaml.safe_load((proj_root / "configs" / "lstm_best.yaml").read_text(encoding="utf-8"))
    exp_cfg = yaml.safe_load((proj_root / "configs" / exp_config_name).read_text(encoding="utf-8"))
    return proj_root, base_cfg, dmd_cfg, lstm_cfg, exp_cfg


def get_provenance(
    root: Path,
    exp_config_rel: str = "configs/experiments_1_4.yaml",
) -> tuple[str, str]:
    """Return current git HEAD commit hash and SHA-256 over all frozen configs."""
    commit = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=root, text=True
    ).strip()

    hasher = hashlib.sha256()
    for rel in (
        "configs/base.yaml",
        "configs/sensors_common.yaml",
        "configs/hankel_dmd_best.yaml",
        "configs/lstm_best.yaml",
        exp_config_rel,
    ):
        p = root / rel
        hasher.update(rel.encode("utf-8"))
        hasher.update(p.read_bytes())
    return commit, hasher.hexdigest()


class NoisyInputIterable:
    """Wrap an iterable/stream and add seeded Gaussian noise to X only (Y untouched)."""

    def __init__(
        self,
        base_stream: Any,
        sigma: float,
        seed: int = 0,
    ) -> None:
        self.base_stream = base_stream
        self.sigma = float(sigma)
        self.base_seed = int(seed)
        self._iter_count = 0

    def __call__(self):
        return self.__iter__()

    def __iter__(self):
        rng = np.random.default_rng(self.base_seed + self._iter_count)
        self._iter_count += 1
        for chunk in self.base_stream:
            xb = np.asarray(chunk[0], dtype=np.float32)
            yb = np.asarray(chunk[1], dtype=np.float32)
            if self.sigma > 0.0 and xb.shape[0] > 0:
                noise = rng.normal(0.0, self.sigma, size=xb.shape).astype(np.float32)
                xb_noisy = xb + noise
            else:
                xb_noisy = xb
            if len(chunk) > 2:
                yield (xb_noisy, yb, *chunk[2:])
            else:
                yield (xb_noisy, yb)


def fit_frozen_models(
    store: LazyWindowStore,
    seed: int,
    base_cfg: dict[str, Any],
    dmd_cfg: dict[str, Any],
    lstm_cfg_best: dict[str, Any],
    ckpt_dir: Path,
    tag: str,
    model_names: tuple[str, ...] = (
        "persistence",
        "linear_trend",
        "hankel_dmd_local",
        "hankel_dmd_global_per_dataset",
        "lstm",
    ),
    train_uid_filter: set[str] | None = None,
    train_input_noise_sigma: float = 0.0,
) -> dict[str, Any]:
    """Fit requested frozen models on TRAIN engines only (+ VAL for LSTM early stopping)."""
    max_h = int(base_cfg["windowing"]["max_horizon"])

    # Strictly verify zero test leakage
    test_uids = {str(u) for u in store.split_dict["test"]}
    val_uids = {str(u) for u in store.split_dict["val"]}
    if train_uid_filter is not None:
        if not train_uid_filter.isdisjoint(test_uids) or not train_uid_filter.isdisjoint(val_uids):
            raise AssertionError("train_uid_filter overlaps with val/test engines!")
        train_trajs = [
            t for t in store.iter_engine_trajectories("train") if t["engine_uid"] in train_uid_filter
        ]
        stream_filters = {"engine_uids": sorted(train_uid_filter)}
    else:
        train_trajs = list(store.iter_engine_trajectories("train"))
        stream_filters = None

    if train_input_noise_sigma > 0.0:
        rng_tr = np.random.default_rng(10_000 + int(seed))
        noisy_trajs = []
        for item in train_trajs:
            arr = item["sensors_scaled"].astype(np.float32)
            noisy_arr = arr + rng_tr.normal(0.0, float(train_input_noise_sigma), size=arr.shape).astype(np.float32)
            noisy_trajs.append({**item, "sensors_scaled": noisy_arr})
        dmd_trajs = noisy_trajs
    else:
        dmd_trajs = train_trajs

    fitted: dict[str, Any] = {}

    if "persistence" in model_names:
        m = PersistenceForecaster(max_horizon=max_h, n_target_features=store.n_sensor_features)
        with track_timing_and_memory(f"{tag}_pers") as t:
            m.fit(train_trajs)
        m.fit_time_sec, m.fit_peak_memory_mb = t.wall_time_sec, t.peak_memory_mb
        fitted["persistence"] = m

    if "linear_trend" in model_names:
        m = LinearTrendForecaster(
            k=int(base_cfg["baselines"]["linear_trend_k"]),
            max_horizon=max_h,
            n_target_features=store.n_sensor_features,
        )
        with track_timing_and_memory(f"{tag}_lin") as t:
            m.fit(train_trajs)
        m.fit_time_sec, m.fit_peak_memory_mb = t.wall_time_sec, t.peak_memory_mb
        fitted["linear_trend"] = m

    if "hankel_dmd_local" in model_names:
        lcfg = dmd_cfg["local"]
        m = HankelDMDForecaster(
            q=int(lcfg["q"]),
            rank=lcfg["rank"],
            reg=float(lcfg["reg"]),
            mode="local",
            max_horizon=max_h,
            stabilize=False,
            imag_tol=1e-2,
            n_target_features=store.n_sensor_features,
        )
        with track_timing_and_memory(f"{tag}_dmd_loc") as t:
            m.fit(train_trajs)
        m.fit_time_sec, m.fit_peak_memory_mb = t.wall_time_sec, t.peak_memory_mb
        fitted["hankel_dmd_local"] = m

    if "hankel_dmd_global_per_dataset" in model_names:
        gcfg = dmd_cfg["global"]
        m = HankelDMDForecaster(
            q=int(gcfg["q"]),
            rank=gcfg["rank"],
            reg=float(gcfg["reg"]),
            mode="global",
            global_scope=str(gcfg["global_scope"]),
            max_horizon=max_h,
            stabilize=False,
            imag_tol=1e-2,
            n_target_features=store.n_sensor_features,
        )
        with track_timing_and_memory(f"{tag}_dmd_glo") as t:
            m.fit(dmd_trajs)
        m.fit_time_sec, m.fit_peak_memory_mb = t.wall_time_sec, t.peak_memory_mb
        fitted[m.name] = m

    if "lstm" in model_names:
        hp = lstm_cfg_best["best"]
        tp = lstm_cfg_best["training_params"]
        stride_train = int(lstm_cfg_best["stride_train"])
        base_stream = StreamedWindowIterable(
            store=store,
            split="train",
            horizon=max_h,
            stride=stride_train,
            shuffle=True,
            seed=int(seed),
            chunk_size=16384,
            filters=stream_filters,
        )
        train_stream: Any = (
            NoisyInputIterable(base_stream, sigma=float(train_input_noise_sigma), seed=20_000 + int(seed))
            if float(train_input_noise_sigma) > 0.0
            else base_stream
        )
        val_chunks = list(store.iter_arrays(split="val", horizon=max_h, stride=1, shuffle=False, chunk_size=16384))
        m = LSTMForecaster(
            hidden_size=int(hp["hidden_size"]),
            dropout=float(hp["dropout"]),
            learning_rate=float(hp["learning_rate"]),
            max_horizon=max_h,
            n_input_features=store.n_input_features,
            n_target_features=store.n_sensor_features,
            batch_size=int(tp["batch_size"]),
            eval_batch_size=int(tp["eval_batch_size"]),
            max_epochs=int(tp["max_epochs"]),
            patience=int(tp["patience"]),
            grad_clip_norm=float(tp["grad_clip_norm"]),
            min_delta=float(tp["min_delta"]),
            epoch_budget_sec=float(lstm_cfg_best.get("epoch_budget_sec", 600.0)),
            seed=int(seed),
            checkpoint_path=ckpt_dir / f"{tag}_lstm_seed{seed}.pt",
            stride_train=stride_train,
            deterministic=True,
            name="lstm",
        )
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        rss_before = psutil.Process().memory_info().rss
        m.fit(train_stream, val_chunks)
        rss_after = psutil.Process().memory_info().rss
        cuda_peak_mb = (
            float(torch.cuda.max_memory_allocated() / (1024.0 * 1024.0))
            if torch.cuda.is_available()
            else 0.0
        )
        m.fit_peak_memory_mb = max(
            cuda_peak_mb,
            float(max(0, rss_after - rss_before) / (1024.0 * 1024.0)),
        )
        fitted["lstm"] = m

    return fitted


def append_provenance(df: pd.DataFrame, git_commit: str, config_hash: str) -> pd.DataFrame:
    """Attach git_commit and config_hash provenance columns to an output DataFrame."""
    out = df.copy()
    out["git_commit"] = git_commit
    out["config_hash"] = config_hash
    return out
