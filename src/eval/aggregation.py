"""Engine-equal metric aggregation across windows, engines, and subgroups."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Sequence

import numpy as np
import pandas as pd

from src.eval.metrics import to_original_scale


@dataclass
class _EngineStats:
    """Running sums of window-level errors for a single (engine_uid, group) slice."""

    dataset: str
    source: str
    n_windows: int
    se_sum: np.ndarray
    ae_sum: np.ndarray
    mape_pct_sum: np.ndarray
    mape_valid_cnt: np.ndarray
    mape_excl_cnt: np.ndarray
    se_orig_sum: np.ndarray | None = None
    ae_orig_sum: np.ndarray | None = None
    group_values: dict[str, Any] = field(default_factory=dict)


class EngineErrorAccumulator:
    """Streamed accumulator computing engine-equal metrics without storing windows.

    Step 1: Accumulates window-level squared/absolute/percentage errors within
            each ``(engine_uid, group_cols...)``.
    Step 2: Averages across windows within each engine (per sensor, then averaged
            over sensors).
    Step 3: Averages across engines so every engine has equal weight ``1/E``
            regardless of trajectory length.
    """

    def __init__(
        self,
        horizon: int,
        sensor_cols: Sequence[str],
        scaler_params: dict[str, Any] | None = None,
        mape_eps: float = 0.05,
        group_cols: Sequence[str] = (),
    ) -> None:
        self.horizon = int(horizon)
        self.sensor_cols = list(sensor_cols)
        self.n_sensors = len(self.sensor_cols)
        self.scaler_params = scaler_params
        self.mape_eps = float(mape_eps)
        self.group_cols = list(group_cols)
        self._buckets: dict[tuple[Any, ...], _EngineStats] = {}
        self.total_mape_excluded: int = 0
        self.total_mape_points: int = 0

    def update(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        meta_df: pd.DataFrame,
        target_regime_ids: np.ndarray | None = None,
    ) -> None:
        """Update running engine buckets from one batch of windows."""
        yt = np.asarray(y_true, dtype=np.float64)
        yp = np.asarray(y_pred, dtype=np.float64)
        if yt.shape != yp.shape:
            raise ValueError(f"y_true shape {yt.shape} != y_pred shape {yp.shape}.")
        if len(yt) != len(meta_df):
            raise ValueError(f"Batch size {len(yt)} != meta rows {len(meta_df)}.")
        if yt.shape[1] != self.horizon or yt.shape[2] != self.n_sensors:
            raise ValueError(
                f"Expected shape (N, {self.horizon}, {self.n_sensors}), got {yt.shape}."
            )

        diff = yt - yp
        se = diff ** 2
        ae = np.abs(diff)
        valid_mape = np.abs(yt) >= self.mape_eps
        pct_mape = np.where(valid_mape, (ae / np.maximum(np.abs(yt), self.mape_eps)) * 100.0, 0.0)

        self.total_mape_excluded += int((~valid_mape).sum())
        self.total_mape_points += int(yt.size)

        se_orig: np.ndarray | None = None
        ae_orig: np.ndarray | None = None
        if self.scaler_params is not None and target_regime_ids is not None:
            yt_o, yp_o = to_original_scale(
                yt, yp, target_regime_ids, self.scaler_params, self.sensor_cols
            )
            diff_o = yt_o - yp_o
            se_orig = diff_o ** 2
            ae_orig = np.abs(diff_o)

        key_cols = ["engine_uid", *self.group_cols]
        # Group row positions in the chunk cleanly via pandas groupby
        for key_vals, pos_idx in meta_df.groupby(key_cols, sort=False).indices.items():
            if not isinstance(key_vals, tuple):
                key_vals = (key_vals,)
            pos = np.asarray(pos_idx, dtype=np.int64)
            first_row = meta_df.iloc[int(pos[0])]

            if key_vals not in self._buckets:
                g_map = {c: first_row[c] for c in self.group_cols}
                self._buckets[key_vals] = _EngineStats(
                    dataset=str(first_row["dataset"]),
                    source=str(first_row["source"]),
                    n_windows=0,
                    se_sum=np.zeros((self.horizon, self.n_sensors), dtype=np.float64),
                    ae_sum=np.zeros((self.horizon, self.n_sensors), dtype=np.float64),
                    mape_pct_sum=np.zeros((self.horizon, self.n_sensors), dtype=np.float64),
                    mape_valid_cnt=np.zeros((self.horizon, self.n_sensors), dtype=np.int64),
                    mape_excl_cnt=np.zeros((self.horizon, self.n_sensors), dtype=np.int64),
                    se_orig_sum=(
                        np.zeros((self.horizon, self.n_sensors), dtype=np.float64)
                        if se_orig is not None
                        else None
                    ),
                    ae_orig_sum=(
                        np.zeros((self.horizon, self.n_sensors), dtype=np.float64)
                        if ae_orig is not None
                        else None
                    ),
                    group_values=g_map,
                )

            b = self._buckets[key_vals]
            b.n_windows += int(len(pos))
            b.se_sum += se[pos].sum(axis=0)
            b.ae_sum += ae[pos].sum(axis=0)
            b.mape_pct_sum += pct_mape[pos].sum(axis=0)
            v_cnt = valid_mape[pos].sum(axis=0)
            b.mape_valid_cnt += v_cnt
            b.mape_excl_cnt += len(pos) - v_cnt
            if se_orig is not None and ae_orig is not None:
                assert b.se_orig_sum is not None and b.ae_orig_sum is not None
                b.se_orig_sum += se_orig[pos].sum(axis=0)
                b.ae_orig_sum += ae_orig[pos].sum(axis=0)

    def to_tables(
        self,
        horizons_at: Sequence[int] | None = None,
        horizons_cum: Sequence[int] = (1, 5, 10, 20),
        per_engine_horizons: Sequence[int] = (1, 5, 10, 20),
        include_per_sensor: bool = False,
        summary_group_cols: Sequence[str] = (),
    ) -> tuple[pd.DataFrame, pd.DataFrame]:
        """Finalize tidy ``summary_df`` and ``per_engine_df`` using engine-equal weighting."""
        if not self._buckets:
            return pd.DataFrame(), pd.DataFrame()

        h_at = list(horizons_at) if horizons_at is not None else list(range(1, self.horizon + 1))
        h_cum = [int(h) for h in horizons_cum if int(h) <= self.horizon]
        h_pe = [int(h) for h in per_engine_horizons if int(h) <= self.horizon]

        # Build intermediate per-engine metric table (one row per engine_bucket x horizon x metric)
        per_engine_records: list[dict[str, Any]] = []
        engine_curve_rows: list[dict[str, Any]] = []

        for b_key, b in self._buckets.items():
            uid = str(b_key[0])
            rmse_hs = np.sqrt(b.se_sum / b.n_windows)
            mae_hs = b.ae_sum / b.n_windows
            with np.errstate(divide="ignore", invalid="ignore"):
                mape_hs = np.where(
                    b.mape_valid_cnt > 0,
                    b.mape_pct_sum / np.maximum(b.mape_valid_cnt, 1),
                    np.nan,
                )

            rmse_mean_h = rmse_hs.mean(axis=1)
            mae_mean_h = mae_hs.mean(axis=1)
            mape_mean_h = np.array(
                [float(np.nanmean(row)) if np.isfinite(row).any() else np.nan for row in mape_hs],
                dtype=np.float64,
            )

            has_orig = b.se_orig_sum is not None and b.ae_orig_sum is not None
            if has_orig:
                assert b.se_orig_sum is not None and b.ae_orig_sum is not None
                rmse_o_hs = np.sqrt(b.se_orig_sum / b.n_windows)
                mae_o_hs = b.ae_orig_sum / b.n_windows
                rmse_o_mean_h = rmse_o_hs.mean(axis=1)
                mae_o_mean_h = mae_o_hs.mean(axis=1)
            else:
                rmse_o_hs = mae_o_hs = rmse_o_mean_h = mae_o_mean_h = None

            base_meta = {
                "dataset": b.dataset,
                "source": b.source,
                "engine_uid": uid,
                "n_windows": b.n_windows,
                **b.group_values,
            }

            # Store full curve arrays for fast summary aggregation across engines
            engine_curve_rows.append(
                {
                    **base_meta,
                    "rmse_mean_h": rmse_mean_h,
                    "mae_mean_h": mae_mean_h,
                    "mape_mean_h": mape_mean_h,
                    "rmse_orig_mean_h": rmse_o_mean_h,
                    "mae_orig_mean_h": mae_o_mean_h,
                    "rmse_hs": rmse_hs,
                    "mae_hs": mae_hs,
                    "rmse_orig_hs": rmse_o_hs,
                    "mae_orig_hs": mae_o_hs,
                }
            )

            # Emit tidy per-engine rows for requested evaluation horizons
            for h in h_pe:
                idx = h - 1
                per_engine_records.extend(
                    [
                        {**base_meta, "horizon": h, "metric": "rmse", "sensor": "mean", "value": float(rmse_mean_h[idx])},
                        {**base_meta, "horizon": h, "metric": "mae", "sensor": "mean", "value": float(mae_mean_h[idx])},
                        {**base_meta, "horizon": h, "metric": "mape", "sensor": "mean", "value": float(mape_mean_h[idx])},
                    ]
                )
                if has_orig and rmse_o_mean_h is not None and mae_o_mean_h is not None:
                    per_engine_records.extend(
                        [
                            {**base_meta, "horizon": h, "metric": "rmse_orig_scale", "sensor": "mean", "value": float(rmse_o_mean_h[idx])},
                            {**base_meta, "horizon": h, "metric": "mae_orig_scale", "sensor": "mean", "value": float(mae_o_mean_h[idx])},
                        ]
                    )

            for h in h_cum:
                per_engine_records.extend(
                    [
                        {**base_meta, "horizon": h, "metric": "rmse_cum", "sensor": "mean", "value": float(rmse_mean_h[:h].mean())},
                        {**base_meta, "horizon": h, "metric": "mae_cum", "sensor": "mean", "value": float(mae_mean_h[:h].mean())},
                    ]
                )
                if has_orig and rmse_o_mean_h is not None and mae_o_mean_h is not None:
                    per_engine_records.extend(
                        [
                            {**base_meta, "horizon": h, "metric": "rmse_cum_orig_scale", "sensor": "mean", "value": float(rmse_o_mean_h[:h].mean())},
                            {**base_meta, "horizon": h, "metric": "mae_cum_orig_scale", "sensor": "mean", "value": float(mae_o_mean_h[:h].mean())},
                        ]
                    )

        per_engine_df = pd.DataFrame(per_engine_records)

        # Engine-equal summary aggregation
        summary_records: list[dict[str, Any]] = []
        curve_df = pd.DataFrame(engine_curve_rows)
        grp_cols = list(summary_group_cols)

        if grp_cols:
            grouped_iter = list(curve_df.groupby(grp_cols, sort=True))
        else:
            grouped_iter = [((), curve_df)]

        for g_key, g_df in grouped_iter:
            if not isinstance(g_key, tuple):
                g_key = (g_key,)
            g_meta: dict[str, Any] = {
                "dataset": "unified" if "dataset" not in grp_cols else g_df["dataset"].iloc[0],
                "source": "all" if "source" not in grp_cols else g_df["source"].iloc[0],
            }
            for col_name, col_val in zip(grp_cols, g_key):
                g_meta[col_name] = col_val
            g_meta["n_engines"] = int(g_df["engine_uid"].nunique())
            g_meta["n_windows"] = int(g_df["n_windows"].sum())

            # Stack per-engine arrays -> shape (E, H)
            rmse_stack = np.vstack(g_df["rmse_mean_h"].to_list())
            mae_stack = np.vstack(g_df["mae_mean_h"].to_list())
            mape_stack = np.vstack(g_df["mape_mean_h"].to_list())

            rmse_eq = rmse_stack.mean(axis=0)
            mae_eq = mae_stack.mean(axis=0)
            mape_eq = np.array(
                [float(np.nanmean(mape_stack[:, j])) if np.isfinite(mape_stack[:, j]).any() else np.nan for j in range(self.horizon)],
                dtype=np.float64,
            )

            has_orig_grp = g_df["rmse_orig_mean_h"].notna().all()
            if has_orig_grp:
                rmse_o_stack = np.vstack(g_df["rmse_orig_mean_h"].to_list())
                mae_o_stack = np.vstack(g_df["mae_orig_mean_h"].to_list())
                rmse_o_eq = rmse_o_stack.mean(axis=0)
                mae_o_eq = mae_o_stack.mean(axis=0)
            else:
                rmse_o_stack = mae_o_stack = rmse_o_eq = mae_o_eq = None

            for h in h_at:
                idx = h - 1
                summary_records.extend(
                    [
                        {**g_meta, "horizon": h, "metric": "rmse", "sensor": "mean", "value": float(rmse_eq[idx])},
                        {**g_meta, "horizon": h, "metric": "mae", "sensor": "mean", "value": float(mae_eq[idx])},
                        {**g_meta, "horizon": h, "metric": "mape", "sensor": "mean", "value": float(mape_eq[idx])},
                    ]
                )
                if has_orig_grp and rmse_o_eq is not None and mae_o_eq is not None:
                    summary_records.extend(
                        [
                            {**g_meta, "horizon": h, "metric": "rmse_orig_scale", "sensor": "mean", "value": float(rmse_o_eq[idx])},
                            {**g_meta, "horizon": h, "metric": "mae_orig_scale", "sensor": "mean", "value": float(mae_o_eq[idx])},
                        ]
                    )

            for h in h_cum:
                # Mean over first h steps per engine, then average equally across engines
                rmse_c = rmse_stack[:, :h].mean(axis=1).mean()
                mae_c = mae_stack[:, :h].mean(axis=1).mean()
                summary_records.extend(
                    [
                        {**g_meta, "horizon": h, "metric": "rmse_cum", "sensor": "mean", "value": float(rmse_c)},
                        {**g_meta, "horizon": h, "metric": "mae_cum", "sensor": "mean", "value": float(mae_c)},
                    ]
                )
                if has_orig_grp and rmse_o_stack is not None and mae_o_stack is not None:
                    rmse_oc = rmse_o_stack[:, :h].mean(axis=1).mean()
                    mae_oc = mae_o_stack[:, :h].mean(axis=1).mean()
                    summary_records.extend(
                        [
                            {**g_meta, "horizon": h, "metric": "rmse_cum_orig_scale", "sensor": "mean", "value": float(rmse_oc)},
                            {**g_meta, "horizon": h, "metric": "mae_cum_orig_scale", "sensor": "mean", "value": float(mae_oc)},
                        ]
                    )

            if include_per_sensor:
                # Stack shape (E, H, F)
                rmse_hs_stack = np.stack(g_df["rmse_hs"].to_list(), axis=0).mean(axis=0)
                mae_hs_stack = np.stack(g_df["mae_hs"].to_list(), axis=0).mean(axis=0)
                for h in h_pe:
                    idx = h - 1
                    for j, scol in enumerate(self.sensor_cols):
                        summary_records.extend(
                            [
                                {**g_meta, "horizon": h, "metric": "rmse", "sensor": scol, "value": float(rmse_hs_stack[idx, j])},
                                {**g_meta, "horizon": h, "metric": "mae", "sensor": scol, "value": float(mae_hs_stack[idx, j])},
                            ]
                        )

        summary_df = pd.DataFrame(summary_records)
        return summary_df, per_engine_df


def aggregate_engine_equal_scalar(
    window_errors: np.ndarray,
    engine_uids: Sequence[str],
    squared: bool = False,
) -> tuple[float, pd.Series]:
    """Compute engine-equal aggregate over a 1D array of window errors.

    If ``squared=True``, averages squared errors within each engine and takes
    the square root (engine RMSE) before averaging equally across engines.
    """
    errs = np.asarray(window_errors, dtype=np.float64)
    if errs.ndim != 1 or len(errs) != len(engine_uids):
        raise ValueError("window_errors and engine_uids must be aligned 1D sequences.")

    s = pd.Series(errs ** 2 if squared else errs, index=pd.Index(engine_uids, name="engine_uid"))
    per_eng = s.groupby(level=0).mean()
    if squared:
        per_eng = np.sqrt(per_eng)
    return float(per_eng.mean()), per_eng
