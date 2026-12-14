"""Causal PCA-based Health Indicator (HI) for multivariate degradation monitoring.

Note:
    This module implements a maintenance-support health indicator calibrated strictly on
    TRAIN-split regime-normalized sensors (using only past/current samples during
    smoothing). It is NOT a failure-date or RUL predictor.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import logging
from typing import Any, Iterable

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.decomposition import PCA

LOGGER = logging.getLogger("hankel_vs_lstm")

CMAPSS_DATASETS = ("FD001", "FD002", "FD003", "FD004")


def causal_ema(values: np.ndarray, alpha: float = 0.25) -> np.ndarray:
    """Apply strictly causal exponential moving average (depends only on t <= current).

    Parameters
    ----------
    values:
        1D array of shape (T,).
    alpha:
        Smoothing factor in (0, 1]. Higher values track raw signal more closely.
    """
    arr = np.asarray(values, dtype=np.float64)
    if arr.ndim != 1:
        raise ValueError(f"causal_ema expects 1D input, got shape {arr.shape}")
    if not (0.0 < float(alpha) <= 1.0):
        raise ValueError(f"ema alpha must be in (0, 1], got {alpha}")
    if arr.size == 0:
        return arr.copy()
    out = np.empty_like(arr, dtype=np.float64)
    out[0] = arr[0]
    one_minus_a = 1.0 - float(alpha)
    a = float(alpha)
    for t in range(1, arr.shape[0]):
        out[t] = a * arr[t] + one_minus_a * out[t - 1]
    return out


def causal_ema_forecast(
    forecast_raw: np.ndarray,
    init_state: np.ndarray | float,
    alpha: float = 0.25,
) -> np.ndarray:
    """Propagate causal EMA cleanly across H forecast steps initialized at current smoothed HI.

    Parameters
    ----------
    forecast_raw:
        Array of shape (N, H) with raw PCA-projected scalar HI forecasts at t+1..t+H.
    init_state:
        Causal smoothed observed HI at window end cycle t, shape (N,) or scalar.
    alpha:
        Same causal EMA alpha used for observed trajectories.
    """
    fc = np.asarray(forecast_raw, dtype=np.float64)
    if fc.ndim != 2:
        raise ValueError(f"forecast_raw must be 2D (N, H), got shape {fc.shape}")
    s = np.broadcast_to(np.asarray(init_state, dtype=np.float64), (fc.shape[0],)).copy()
    out = np.empty_like(fc, dtype=np.float64)
    a = float(alpha)
    one_minus_a = 1.0 - a
    for h in range(fc.shape[1]):
        s = a * fc[:, h] + one_minus_a * s
        out[:, h] = s
    return out


@dataclass
class _DatasetPCAState:
    """Fitted single-component PCA projection + TRAIN min-max bounds for one scope."""

    scope_key: str
    mean_: np.ndarray
    weight_: np.ndarray
    sign_flipped: bool
    raw_min: float
    raw_max: float
    scale: float
    explained_variance_ratio_pc1: float
    explained_variance_ratio_top3: float
    n_train_rows: int
    n_train_engines: int
    train_cycle_corr: float

    def project_raw_unscaled(self, sensors: np.ndarray) -> np.ndarray:
        x = np.asarray(sensors, dtype=np.float64)
        return (x - self.mean_) @ self.weight_

    def project_scaled(self, sensors: np.ndarray, clip: bool = False) -> np.ndarray:
        raw = self.project_raw_unscaled(sensors)
        scaled = (raw - self.raw_min) / self.scale
        if clip:
            scaled = np.clip(scaled, 0.0, 1.0)
        return scaled


@dataclass
class HealthIndicatorModel:
    """PCA-based Health Indicator supporting 'pooled' and 'per_dataset' TRAIN-only fits."""

    variant: str = "pooled"
    ema_alpha: float = 0.25
    clip_scaled_hi: bool = False
    states: dict[str, _DatasetPCAState] = field(default_factory=dict)
    sensor_cols: list[str] = field(default_factory=list)
    seed: int | None = None

    @staticmethod
    def _fit_single_scope(
        trajs: list[dict[str, Any]],
        scope_key: str,
    ) -> _DatasetPCAState:
        if not trajs:
            raise ValueError(f"Cannot fit HealthIndicator PCA for '{scope_key}' with 0 train trajectories.")
        x_cat = np.vstack([np.asarray(t["sensors_scaled"], dtype=np.float64) for t in trajs])
        n_comp = min(3, x_cat.shape[1], x_cat.shape[0])
        pca = PCA(n_components=n_comp)
        pca.fit(x_cat)

        mean_vec = np.asarray(pca.mean_, dtype=np.float64)
        w = np.asarray(pca.components_[0], dtype=np.float64).copy()
        evr1 = float(pca.explained_variance_ratio_[0])
        evr3 = float(np.sum(pca.explained_variance_ratio_[: min(3, len(pca.explained_variance_ratio_))]))

        # Orient component positively with observed cycle index across TRAIN engines (causal, no test/val, no RUL needed)
        corrs: list[float] = []
        raw_parts: list[np.ndarray] = []
        for tr in trajs:
            xs = np.asarray(tr["sensors_scaled"], dtype=np.float64)
            raw_e = (xs - mean_vec) @ w
            raw_parts.append(raw_e)
            cyc = np.asarray(
                tr["cycles"] if "cycles" in tr else np.arange(1, xs.shape[0] + 1),
                dtype=np.float64,
            )
            if len(cyc) >= 2 and np.std(raw_e) > 1e-12 and np.std(cyc) > 1e-12:
                c = float(np.corrcoef(raw_e, cyc)[0, 1])
                if np.isfinite(c):
                    corrs.append(c)

        mean_corr = float(np.mean(corrs)) if corrs else 0.0
        flipped = False
        if mean_corr < 0.0:
            w = -w
            flipped = True
            mean_corr = -mean_corr
            raw_parts = [-p for p in raw_parts]

        all_raw = np.concatenate(raw_parts)
        raw_min = float(np.min(all_raw))
        raw_max = float(np.max(all_raw))
        scale = max(raw_max - raw_min, 1e-8)

        return _DatasetPCAState(
            scope_key=scope_key,
            mean_=mean_vec,
            weight_=w,
            sign_flipped=flipped,
            raw_min=raw_min,
            raw_max=raw_max,
            scale=scale,
            explained_variance_ratio_pc1=evr1,
            explained_variance_ratio_top3=evr3,
            n_train_rows=int(x_cat.shape[0]),
            n_train_engines=int(len(trajs)),
            train_cycle_corr=mean_corr,
        )

    @classmethod
    def fit_from_trajectories(
        cls,
        train_trajectories: Iterable[dict[str, Any]],
        variant: str = "pooled",
        ema_alpha: float = 0.25,
        clip_scaled_hi: bool = False,
        sensor_cols: list[str] | None = None,
        seed: int | None = None,
    ) -> HealthIndicatorModel:
        """Fit PCA HI strictly on TRAIN-split engine trajectories (never val or test)."""
        trajs = list(train_trajectories)
        if not trajs:
            raise ValueError("train_trajectories must not be empty.")
        for t in trajs:
            if "split" in t and str(t["split"]) != "train":
                raise ValueError(f"HI fit received non-train trajectory: {t.get('engine_uid')} ({t.get('split')})")

        variant_norm = str(variant).lower()
        if variant_norm not in {"pooled", "per_dataset"}:
            raise ValueError(f"Unsupported HI variant '{variant}'; use 'pooled' or 'per_dataset'.")

        states: dict[str, _DatasetPCAState] = {}
        if variant_norm == "pooled":
            states["pooled"] = cls._fit_single_scope(trajs, scope_key="pooled")
        else:
            by_ds: dict[str, list[dict[str, Any]]] = {}
            for t in trajs:
                by_ds.setdefault(str(t["dataset"]), []).append(t)
            for ds, ds_trajs in sorted(by_ds.items()):
                states[ds] = cls._fit_single_scope(ds_trajs, scope_key=ds)

        return cls(
            variant=variant_norm,
            ema_alpha=float(ema_alpha),
            clip_scaled_hi=bool(clip_scaled_hi),
            states=states,
            sensor_cols=list(sensor_cols) if sensor_cols is not None else [],
            seed=seed,
        )

    def _state_for(self, dataset: str | None = None) -> _DatasetPCAState:
        if self.variant == "pooled":
            return self.states["pooled"]
        if dataset is None or str(dataset) not in self.states:
            raise KeyError(f"Dataset '{dataset}' missing from per_dataset HI states: {list(self.states)}")
        return self.states[str(dataset)]

    def transform_trajectory(
        self,
        sensors_scaled: np.ndarray,
        dataset: str | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Project observed engine sensors into (unsmoothed_hi, causal_smoothed_hi) on [0, 1] TRAIN scale."""
        st = self._state_for(dataset)
        hi_raw = st.project_scaled(sensors_scaled, clip=self.clip_scaled_hi)
        hi_smooth = causal_ema(hi_raw, alpha=self.ema_alpha)
        return hi_raw, hi_smooth

    def project_forecast_windows(
        self,
        Y_pred: np.ndarray,
        datasets: Iterable[str] | None,
        init_smoothed_hi: np.ndarray,
    ) -> np.ndarray:
        """Project forecasted sensors (N, H, F) through PCA + TRAIN scaling + causal EMA continuation."""
        y_arr = np.asarray(Y_pred, dtype=np.float64)
        if y_arr.ndim != 3:
            raise ValueError(f"Expected 3D forecast array (N, H, F), got {y_arr.shape}")
        n_win = y_arr.shape[0]
        raw_hi = np.empty((n_win, y_arr.shape[1]), dtype=np.float64)

        if self.variant == "pooled":
            st = self._state_for(None)
            raw_hi = st.project_scaled(y_arr, clip=self.clip_scaled_hi)
        else:
            if datasets is None:
                raise ValueError("datasets must be provided when HI variant is 'per_dataset'.")
            ds_arr = np.asarray(list(datasets))
            if ds_arr.shape[0] != n_win:
                raise ValueError(f"datasets length {ds_arr.shape[0]} != N={n_win}")
            for ds in np.unique(ds_arr):
                mask = ds_arr == ds
                st = self._state_for(str(ds))
                raw_hi[mask] = st.project_scaled(y_arr[mask], clip=self.clip_scaled_hi)

        return causal_ema_forecast(raw_hi, init_state=init_smoothed_hi, alpha=self.ema_alpha)

    def explained_variance_summary(self) -> pd.DataFrame:
        """Return PCA explained variance ratios & TRAIN correlation diagnostics per fitted scope."""
        rows: list[dict[str, Any]] = []
        for sk, st in self.states.items():
            rows.append(
                {
                    "seed": self.seed,
                    "variant": self.variant,
                    "scope_key": sk,
                    "n_train_rows": st.n_train_rows,
                    "n_train_engines": st.n_train_engines,
                    "explained_var_pc1": st.explained_variance_ratio_pc1,
                    "explained_var_top3": st.explained_variance_ratio_top3,
                    "sign_flipped": st.sign_flipped,
                    "train_mean_cycle_corr": st.train_cycle_corr,
                    "raw_min": st.raw_min,
                    "raw_max": st.raw_max,
                }
            )
        return pd.DataFrame(rows)


def trajectory_hi_quality(hi_smooth: np.ndarray, cycles: np.ndarray) -> dict[str, float]:
    """Compute signed/unsigned monotonicity and Spearman trendability on a single smoothed trajectory."""
    y = np.asarray(hi_smooth, dtype=np.float64)
    c = np.asarray(cycles, dtype=np.float64)
    if y.size < 3:
        return {"monotonicity_abs": 0.0, "monotonicity_signed": 0.0, "trendability_spearman": 0.0, "net_gain": 0.0}
    diffs = np.diff(y)
    n_steps = float(len(diffs))
    pos = float(np.sum(diffs > 0.0))
    neg = float(np.sum(diffs < 0.0))
    mono_signed = (pos - neg) / n_steps
    mono_abs = abs(pos - neg) / n_steps

    if np.std(y) <= 1e-12 or np.std(c) <= 1e-12:
        trend = 0.0
    else:
        rho, _ = spearmanr(c, y)
        trend = float(rho) if np.isfinite(rho) else 0.0

    # Net drift end-minus-start normalized per trajectory
    k_edge = min(5, max(1, y.size // 10))
    net_gain = float(np.mean(y[-k_edge:]) - np.mean(y[:k_edge]))
    return {
        "monotonicity_abs": mono_abs,
        "monotonicity_signed": mono_signed,
        "trendability_spearman": trend,
        "net_gain": net_gain,
    }


def extract_split_trajectories(store: Any, split: str) -> list[dict[str, Any]]:
    """Extract sorted EngineTrajectory records from LazyWindowStore without touching other splits."""
    out: list[dict[str, Any]] = []
    for uid in sorted(store.engines.keys()):
        traj = store.engines[uid]
        if str(traj.split) != str(split):
            continue
        out.append(
            {
                "engine_uid": str(traj.engine_uid),
                "dataset": str(traj.dataset),
                "source": str(traj.source),
                "split": str(traj.split),
                "cycles": np.asarray(traj.cycles, dtype=np.int64),
                "sensors_scaled": np.asarray(traj.sensors_scaled, dtype=np.float32),
                "life_total": int(traj.life_total),
                "life_fraction": np.asarray(traj.life_fraction, dtype=np.float64),
            }
        )
    return out


def evaluate_hi_quality(
    hi_model: HealthIndicatorModel,
    trajectories: Iterable[dict[str, Any]],
    split_name: str,
) -> pd.DataFrame:
    """Evaluate HI quality per engine and aggregate overall ('unified') + per dataset."""
    per_eng_rows: list[dict[str, Any]] = []
    for tr in trajectories:
        ds = str(tr["dataset"])
        _, hi_smooth = hi_model.transform_trajectory(tr["sensors_scaled"], dataset=ds)
        cyc = (
            tr["cycles"]
            if "cycles" in tr
            else np.arange(1, len(hi_smooth) + 1, dtype=np.int64)
        )
        q = trajectory_hi_quality(hi_smooth, cyc)
        scope_st = hi_model._state_for(ds)
        per_eng_rows.append(
            {
                "engine_uid": str(tr["engine_uid"]),
                "dataset": ds,
                "source": str(tr["source"]),
                "explained_var_pc1": scope_st.explained_variance_ratio_pc1,
                "explained_var_top3": scope_st.explained_variance_ratio_top3,
                **q,
            }
        )

    pe_df = pd.DataFrame(per_eng_rows)
    if pe_df.empty:
        return pd.DataFrame()

    out_rows: list[dict[str, Any]] = []
    for grp_ds, sub in [("unified", pe_df)] + [(ds, grp) for ds, grp in sorted(pe_df.groupby("dataset"))]:
        mono_s = float(sub["monotonicity_signed"].mean())
        mono_a = float(sub["monotonicity_abs"].mean())
        trend = float(sub["trendability_spearman"].mean())
        evr1 = float(sub["explained_var_pc1"].mean())
        evr3 = float(sub["explained_var_top3"].mean())
        out_rows.append(
            {
                "seed": hi_model.seed,
                "variant": hi_model.variant,
                "split": split_name,
                "dataset": grp_ds,
                "n_engines": int(len(sub)),
                "explained_var_pc1": evr1,
                "explained_var_top3": evr3,
                "monotonicity_abs": mono_a,
                "monotonicity_signed": mono_s,
                "trendability_spearman": trend,
                "net_gain": float(sub["net_gain"].mean()),
                "quality_score": mono_s + trend,
            }
        )
    return pd.DataFrame(out_rows)


def select_hi_variant_on_val(
    store: Any,
    seed: int,
    variants: Iterable[str] = ("pooled", "per_dataset"),
    ema_alpha: float = 0.25,
    clip_scaled_hi: bool = False,
) -> tuple[str, dict[str, HealthIndicatorModel], pd.DataFrame]:
    """Fit candidate HI variants on TRAIN engines only; evaluate & choose strictly on VAL."""
    train_trajs = extract_split_trajectories(store, "train")
    val_trajs = extract_split_trajectories(store, "val")

    models: dict[str, HealthIndicatorModel] = {}
    quality_frames: list[pd.DataFrame] = []

    for var in variants:
        hi_m = HealthIndicatorModel.fit_from_trajectories(
            train_trajectories=train_trajs,
            variant=str(var),
            ema_alpha=ema_alpha,
            clip_scaled_hi=clip_scaled_hi,
            sensor_cols=list(store.sensor_cols),
            seed=seed,
        )
        models[str(var)] = hi_m
        quality_frames.append(evaluate_hi_quality(hi_m, train_trajs, split_name="train"))
        quality_frames.append(evaluate_hi_quality(hi_m, val_trajs, split_name="val"))

    q_df = pd.concat(quality_frames, ignore_index=True)
    val_uni = q_df[(q_df["split"] == "val") & (q_df["dataset"] == "unified")]
    if val_uni.empty:
        raise RuntimeError("No validation trajectories available for HI selection.")
    best_row = val_uni.sort_values("quality_score", ascending=False).iloc[0]
    best_variant = str(best_row["variant"])
    LOGGER.info(
        "Seed %d HI selection (val only) -> winner=%s (val_mono_signed=%.4f, val_spearman=%.4f, pc1_var=%.4f)",
        seed,
        best_variant,
        float(best_row["monotonicity_signed"]),
        float(best_row["trendability_spearman"]),
        float(best_row["explained_var_pc1"]),
    )
    return best_variant, models, q_df
