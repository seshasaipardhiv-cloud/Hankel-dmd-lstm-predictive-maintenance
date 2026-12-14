"""Measure Stage 4 Hankel-DMD and Stage 3 LinearTrend validation tuning wall time on Seed 0.

Writes strictly a new timing CSV (`results/dmd_tuning_seed0_timed.csv`) without modifying
any frozen configs, Stage 4 tuning CSVs, or Stage 8 artifacts.
"""

from __future__ import annotations

import logging
import sys
import time
from pathlib import Path
from typing import Any

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.unified import load_unified_cmapss
from src.data.windows import LazyWindowStore
from src.eval.harness import run_evaluation
from src.models.baselines import LinearTrendForecaster
from src.models.hankel_dmd import HankelDMDForecaster, build_global_svd_cache
from src.utils.config import load_config

LOGGER = logging.getLogger("hankel_vs_lstm")


def run_seed0_tuning_timing(output_csv: Path | None = None) -> pd.DataFrame:
    """Re-run Stage 4 DMD grid + Stage 3 LinearTrend k-grid on Seed 0 with exact timing."""
    cfg = load_config("configs/base.yaml")
    dmd_cfg = cfg["hankel_dmd"]
    seed = 0
    max_h = int(cfg["windowing"]["max_horizon"])
    stride_tune = int(dmd_cfg.get("stride_eval_tuning", 5))
    df = load_unified_cmapss("configs/base.yaml")
    store = LazyWindowStore(seed=seed, sensor_set="default", unified_df=df)
    train_trajs = list(store.iter_engine_trajectories("train"))

    rows: list[dict[str, Any]] = []

    # 1. Local Hankel-DMD grid (48 configs on Seed 0)
    lgrid = dmd_cfg["local_grid"]
    t_loc0 = time.perf_counter()
    loc_cfg_times: list[float] = []
    for q in [int(x) for x in lgrid["q"]]:
        for rank in lgrid["rank"]:
            for reg in [float(x) for x in lgrid["reg"]]:
                t_c0 = time.perf_counter()
                model = HankelDMDForecaster(
                    q=q,
                    rank=rank,
                    reg=reg,
                    mode="local",
                    max_horizon=max_h,
                    stabilize=False,
                    imag_tol=1e-2,
                    n_target_features=store.n_sensor_features,
                )
                s_df, _ = run_evaluation(
                    model=model,
                    split="val",
                    seed=seed,
                    scope="unified",
                    store=store,
                    stride=stride_tune,
                )
                dt = float(time.perf_counter() - t_c0)
                loc_cfg_times.append(dt)
                c20 = float(s_df[(s_df["metric"] == "rmse_cum") & (s_df["horizon"] == max_h)]["value"].iloc[0])
                rows.append(
                    {
                        "seed": seed,
                        "model": "hankel_dmd_local",
                        "device": "CPU (NumPy)",
                        "global_scope": "none",
                        "q": q,
                        "rank": str(rank),
                        "reg": reg,
                        "val_rmse_cum20": c20,
                        "svd_cache_sec": 0.0,
                        "config_eval_sec": dt,
                    }
                )
    local_total_sec = float(time.perf_counter() - t_loc0)

    # 2. Global Hankel-DMD grid (120 configs on Seed 0, including SVD cache build)
    ggrid = dmd_cfg["global_grid"]
    t_glo0 = time.perf_counter()
    svd_total_sec = 0.0
    glo_eval_sec = 0.0
    for scope in [str(x) for x in ggrid["global_scope"]]:
        for q in [int(x) for x in ggrid["q"]]:
            t_svd0 = time.perf_counter()
            svd_cache, n_feat = build_global_svd_cache(
                train_trajs, q=q, global_scope=scope, n_target_features=store.n_sensor_features
            )
            dt_svd = float(time.perf_counter() - t_svd0)
            svd_total_sec += dt_svd
            first_of_svd = True
            for rank in ggrid["rank"]:
                for reg in [float(x) for x in ggrid["reg"]]:
                    t_c0 = time.perf_counter()
                    model = HankelDMDForecaster(
                        q=q,
                        rank=rank,
                        reg=reg,
                        mode="global",
                        global_scope=scope,
                        max_horizon=max_h,
                        stabilize=False,
                        imag_tol=1e-2,
                        n_target_features=n_feat,
                    )
                    model.fit_from_svd_cache(svd_cache, n_feat)
                    s_df, _ = run_evaluation(
                        model=model,
                        split="val",
                        seed=seed,
                        scope="unified",
                        store=store,
                        stride=stride_tune,
                    )
                    dt = float(time.perf_counter() - t_c0)
                    glo_eval_sec += dt
                    c20 = float(s_df[(s_df["metric"] == "rmse_cum") & (s_df["horizon"] == max_h)]["value"].iloc[0])
                    rows.append(
                        {
                            "seed": seed,
                            "model": "hankel_dmd_global_per_dataset",
                            "device": "CPU (NumPy)",
                            "global_scope": scope,
                            "q": q,
                            "rank": str(rank),
                            "reg": reg,
                            "val_rmse_cum20": c20,
                            "svd_cache_sec": dt_svd if first_of_svd else 0.0,
                            "config_eval_sec": dt,
                        }
                    )
                    first_of_svd = False
    global_total_sec = float(time.perf_counter() - t_glo0)

    # 3. Stage 3 LinearTrend k-grid (6 configs on Seed 0 at full val stride=1)
    t_lin0 = time.perf_counter()
    for k in [int(x) for x in cfg["baselines"]["linear_trend_k_candidates"]]:
        t_c0 = time.perf_counter()
        m_lin = LinearTrendForecaster(k=k, max_horizon=max_h, n_target_features=store.n_sensor_features)
        m_lin.fit(train_trajs)
        s_df, _ = run_evaluation(model=m_lin, split="val", seed=seed, scope="unified", store=store, stride=1)
        dt = float(time.perf_counter() - t_c0)
        c20 = float(s_df[(s_df["metric"] == "rmse_cum") & (s_df["horizon"] == max_h)]["value"].iloc[0])
        rows.append(
            {
                "seed": seed,
                "model": "linear_trend",
                "device": "CPU (NumPy)",
                "global_scope": "none",
                "q": k,
                "rank": "ols",
                "reg": 0.0,
                "val_rmse_cum20": c20,
                "svd_cache_sec": 0.0,
                "config_eval_sec": dt,
            }
        )
    linear_total_sec = float(time.perf_counter() - t_lin0)

    out_df = pd.DataFrame(rows)
    out_path = output_csv if output_csv is not None else (PROJECT_ROOT / "results" / "dmd_tuning_seed0_timed.csv")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(out_path, index=False)

    summary = pd.DataFrame(
        [
            {
                "seed": seed,
                "model": "hankel_dmd_local",
                "n_configs": len(loc_cfg_times),
                "total_tuning_sec_seed0": local_total_sec,
                "est_5seed_tuning_sec": local_total_sec * 5.0,
                "svd_cache_sec_seed0": 0.0,
                "device": "CPU (NumPy)",
            },
            {
                "seed": seed,
                "model": "hankel_dmd_global_per_dataset",
                "n_configs": int((out_df["model"] == "hankel_dmd_global_per_dataset").sum()),
                "total_tuning_sec_seed0": global_total_sec,
                "est_5seed_tuning_sec": global_total_sec * 5.0,
                "svd_cache_sec_seed0": svd_total_sec,
                "device": "CPU (NumPy)",
            },
            {
                "seed": seed,
                "model": "linear_trend",
                "n_configs": int((out_df["model"] == "linear_trend").sum()),
                "total_tuning_sec_seed0": linear_total_sec,
                "est_5seed_tuning_sec": linear_total_sec * 5.0,
                "svd_cache_sec_seed0": 0.0,
                "device": "CPU (NumPy)",
            },
        ]
    )
    sum_path = out_path.parent / "dmd_tuning_timing_summary.csv"
    summary.to_csv(sum_path, index=False)
    LOGGER.info(
        "Timed Seed 0 grids: local=%.2fs (%d cfgs), global=%.2fs (%d cfgs, svd=%.2fs), linear_trend=%.2fs",
        local_total_sec,
        len(loc_cfg_times),
        global_total_sec,
        int((out_df["model"] == "hankel_dmd_global_per_dataset").sum()),
        svd_total_sec,
        linear_total_sec,
    )
    return summary


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    s_df = run_seed0_tuning_timing()
    print(s_df.round(3).to_string(index=False))
