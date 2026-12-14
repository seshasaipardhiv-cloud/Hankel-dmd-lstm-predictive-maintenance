"""Experiment 1 (Stage 7D): Horizon trajectories in rmse_common & excess_error + linear excess slopes."""

from __future__ import annotations

import argparse
import logging
import sys
import time
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from experiments.common import ALL_MODELS_ORDER, append_provenance, get_provenance, load_experiment_configs
from experiments.eval_common import (
    compute_pooled_train_sensor_stds,
    evaluate_with_common_metric,
    load_or_fit_frozen_models,
    paired_bootstrap_ci,
)
from experiments.noise_floor import (
    compute_excess_error,
    compute_skill_vs_persistence,
    get_noise_floor_lookup,
)
from src.data.unified import load_unified_cmapss
from src.data.windows import LazyWindowStore
from src.utils.config import resolve_path

LOGGER = logging.getLogger("hankel_vs_lstm")


def analyze_horizon_growth(
    df_horizon: pd.DataFrame,
    datasets: list[str],
    horizons: list[int],
    floor_lookup: dict[tuple[str, str], tuple[float, float, float]],
    sens_pct: float = 0.10,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compute horizon curve table (skill, excess_error) and primary excess_slope + floor-dependent appendix slopes."""
    h_arr = np.asarray(sorted(horizons), dtype=np.float64)
    curve_df = (
        df_horizon.groupby(["dataset", "model", "metric", "horizon"], as_index=False)
        .agg(
            n_seeds=("seed", "nunique"),
            rmse_mean=("value", "mean"),
            rmse_std=("value", "std"),
        )
        .sort_values(["dataset", "metric", "model", "horizon"])
        .reset_index(drop=True)
    )
    curve_df["rmse_std"] = curve_df["rmse_std"].fillna(0.0)
    curve_df["log_rmse_mean"] = np.log(np.maximum(curve_df["rmse_mean"], 1e-12))

    # Lookup persistence reference per (dataset, metric, horizon)
    pers_ref = (
        curve_df[curve_df["model"] == "persistence"]
        .set_index(["dataset", "metric", "horizon"])["rmse_mean"]
    )
    pers_vals = np.array(
        [float(pers_ref.loc[(r.dataset, r.metric, r.horizon)]) for r in curve_df.itertuples(index=False)],
        dtype=np.float64,
    )
    curve_df["skill_vs_persistence"] = compute_skill_vs_persistence(
        curve_df["rmse_mean"].to_numpy(dtype=np.float64), pers_vals
    )

    floors = np.array(
        [float(floor_lookup[(str(r.dataset), str(r.metric))][0]) for r in curve_df.itertuples(index=False)],
        dtype=np.float64,
    )
    floors_lo = np.array(
        [float(floor_lookup[(str(r.dataset), str(r.metric))][1]) for r in curve_df.itertuples(index=False)],
        dtype=np.float64,
    )
    floors_hi = np.array(
        [float(floor_lookup[(str(r.dataset), str(r.metric))][2]) for r in curve_df.itertuples(index=False)],
        dtype=np.float64,
    )
    ex, ex_lo, ex_hi = compute_excess_error(
        curve_df["rmse_mean"].to_numpy(dtype=np.float64), floors, sensitivity_pct=sens_pct
    )
    curve_df["floor"] = floors
    curve_df["floor_low"] = floors_lo
    curve_df["floor_high"] = floors_hi
    curve_df["excess_error"] = ex
    curve_df["excess_low"] = ex_lo
    curve_df["excess_high"] = ex_hi

    growth_rows: list[dict[str, Any]] = []
    metrics = sorted(curve_df["metric"].unique().tolist())
    for met in metrics:
        for ds in datasets:
            floor_val = float(floor_lookup[(ds, met)][0])
            pers_sub = (
                df_horizon[(df_horizon["dataset"] == ds) & (df_horizon["metric"] == met) & (df_horizon["model"] == "persistence")]
                .groupby("horizon")["value"]
                .mean()
            )
            for m_key, m_lbl, _, _ in ALL_MODELS_ORDER:
                sub_seed = df_horizon[
                    (df_horizon["dataset"] == ds)
                    & (df_horizon["metric"] == met)
                    & (df_horizon["model"] == m_key)
                ]
                sub_curve = curve_df[
                    (curve_df["dataset"] == ds)
                    & (curve_df["metric"] == met)
                    & (curve_df["model"] == m_key)
                ].sort_values("horizon")

                seed_series: list[tuple[np.ndarray, np.ndarray]] = []
                for _, grp in sub_seed.groupby("seed"):
                    g = grp.sort_values("horizon")
                    seed_series.append(
                        (
                            g["horizon"].to_numpy(dtype=np.float64),
                            g["value"].to_numpy(dtype=np.float64),
                        )
                    )

                ex_slopes, log_slopes = [], []
                for hx, yv in seed_series:
                    ex_v, _, _ = compute_excess_error(yv, floor_val, sensitivity_pct=sens_pct)
                    ex_slopes.append(float(np.polyfit(hx, ex_v, 1)[0]))
                    log_slopes.append(float(np.polyfit(hx, np.log(np.maximum(yv, 1e-12)), 1)[0]))

                # Evaluate excess slope across a dense grid over [floor_low, floor_high] including floor_val
                # using the exact same per-seed-averaged slope estimator so the interval strictly contains
                # excess_slope_mean even when RMSE(h) crosses the floor inside the grid and causes a non-monotone peak.
                floor_lo_val = float(floor_lookup[(ds, met)][1])
                floor_hi_val = float(floor_lookup[(ds, met)][2])
                floor_grid = np.unique(
                    np.concatenate([np.linspace(floor_lo_val, floor_hi_val, 81), np.array([floor_val])])
                )
                grid_mean_slopes: list[float] = []
                for f_g in floor_grid:
                    f_slopes = [
                        float(np.polyfit(hx, np.sqrt(np.maximum(yv**2 - float(f_g) ** 2, 0.0)), 1)[0])
                        for hx, yv in seed_series
                    ]
                    grid_mean_slopes.append(float(np.mean(f_slopes)))
                ex_slope_sens_min = float(np.min(grid_mean_slopes))
                ex_slope_sens_max = float(np.max(grid_mean_slopes))

                mean_h = sub_seed.groupby("horizon")["value"].mean()
                first_loss_h = None
                if m_key != "persistence":
                    for h in sorted(horizons):
                        if float(mean_h.loc[h]) > float(pers_sub.loc[h]):
                            first_loss_h = int(h)
                            break

                r1 = sub_curve[sub_curve["horizon"] == 1].iloc[0]
                r20 = sub_curve[sub_curve["horizon"] == max(horizons)].iloc[0]
                ex_slope_mu = float(np.mean(ex_slopes))
                ex_slope_sd = float(np.std(ex_slopes, ddof=1)) if len(ex_slopes) > 1 else 0.0
                log_slope_mu = float(np.mean(log_slopes))
                log_slope_sd = float(np.std(log_slopes, ddof=1)) if len(log_slopes) > 1 else 0.0
                assert ex_slope_sens_min - 1e-12 <= ex_slope_mu <= ex_slope_sens_max + 1e-12, (
                    f"Slope sensitivity interval [{ex_slope_sens_min}, {ex_slope_sens_max}] must contain {ex_slope_mu}"
                )

                growth_rows.append(
                    {
                        "dataset": ds,
                        "metric": met,
                        "model": m_key,
                        "model_label": m_lbl,
                        "rmse_h1": float(r1["rmse_mean"]),
                        "rmse_h20": float(r20["rmse_mean"]),
                        "rmse_h1_std": float(r1["rmse_std"]),
                        "rmse_h20_std": float(r20["rmse_std"]),
                        "skill_h1": float(r1["skill_vs_persistence"]),
                        "skill_h20": float(r20["skill_vs_persistence"]),
                        "excess_h1": float(r1["excess_error"]),
                        "excess_h20": float(r20["excess_error"]),
                        "excess_low_h1": float(r1["excess_low"]),
                        "excess_high_h1": float(r1["excess_high"]),
                        "excess_low_h20": float(r20["excess_low"]),
                        "excess_high_h20": float(r20["excess_high"]),
                        "excess_slope_mean": ex_slope_mu,
                        "excess_slope_std": ex_slope_sd,
                        "excess_slope_floor_high_low": min(ex_slope_sens_min, ex_slope_mu),
                        "excess_slope_floor_low_high": max(ex_slope_sens_max, ex_slope_mu),
                        "floor": floor_val,
                        "floor_dependent_log_slope_mean": log_slope_mu,
                        "floor_dependent_log_slope_std": log_slope_sd,
                        "floor_dependent_pct_growth_per_step": float((np.exp(log_slope_mu) - 1.0) * 100.0),
                        "loses_to_persistence": bool(first_loss_h is not None),
                        "first_loss_horizon_note": (
                            "reference"
                            if m_key == "persistence"
                            else (f"h={first_loss_h}" if first_loss_h is not None else f"never (>{max(horizons)})")
                        ),
                    }
                )

    return curve_df, pd.DataFrame(growth_rows)


def plot_exp1(
    curve_df: pd.DataFrame,
    growth_df: pd.DataFrame,
    bs_df: pd.DataFrame,
    out_path: Path,
) -> Path:
    """Plot headline rmse_common vs horizon, skill vs persistence, and paired bootstrap CI (LSTM - Global DMD)."""
    plt.rcParams.update({
        "figure.dpi": 135,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "font.size": 9.3,
    })
    fig, (ax_rm, ax_sk, ax_ci) = plt.subplots(1, 3, figsize=(17.2, 4.9), gridspec_kw={"width_ratios": [1.1, 1.05, 1.15]})

    u_df = curve_df[(curve_df["dataset"] == "unified") & (curve_df["metric"] == "rmse_common")]
    for m_key, m_lbl, col, ls in ALL_MODELS_ORDER:
        sub = u_df[u_df["model"] == m_key].sort_values("horizon")
        mu = sub["rmse_mean"].to_numpy()
        sd = sub["rmse_std"].to_numpy()
        ax_rm.plot(
            sub["horizon"],
            mu,
            marker="o",
            markersize=2.4,
            linestyle=ls,
            linewidth=1.8,
            color=col,
            label=f"{m_lbl} (h=20: {mu[-1]:.4f})",
        )
        ax_rm.fill_between(sub["horizon"], mu - sd, mu + sd, color=col, alpha=0.12)
    ax_rm.set_title("Exp 1: Engine-Equal rmse_common vs Horizon\n(Unified Test Cohort, Shaded = Seed SD)", fontweight="bold")
    ax_rm.set_xlabel("Forecast horizon h (cycles)")
    ax_rm.set_ylabel("Engine-equal rmse_common (pooled train-std units)")
    ax_rm.set_xticks([1, 5, 10, 15, 20])
    ax_rm.grid(alpha=0.25)
    ax_rm.legend(frameon=False, fontsize=7.6, loc="upper left")

    for m_key, m_lbl, col, ls in ALL_MODELS_ORDER:
        sub = u_df[u_df["model"] == m_key].sort_values("horizon")
        ax_sk.plot(
            sub["horizon"],
            sub["skill_vs_persistence"],
            marker="o",
            markersize=2.4,
            linestyle=ls,
            linewidth=1.8,
            color=col,
            label=m_lbl,
        )
    ax_sk.axhline(0.0, color="#718096", linestyle=":", linewidth=1.0)
    ax_sk.set_title("Skill Score vs Persistence\n(1 − RMSE / RMSE_pers, rmse_common)", fontweight="bold")
    ax_sk.set_xlabel("Forecast horizon h (cycles)")
    ax_sk.set_ylabel("Skill score (higher = better)")
    ax_sk.set_xticks([1, 5, 10, 15, 20])
    ax_sk.grid(alpha=0.25)

    datasets = ["unified", "FD001", "FD002", "FD003", "FD004"]
    x = np.arange(len(datasets))
    bs_sub = bs_df[bs_df["metric"] == "rmse_common"]
    for idx, (h_val, col, mk, offset) in enumerate(((1, "#2b6cb0", "o", -0.14), (20, "#c53030", "s", +0.14))):
        mus, los, his = [], [], []
        for ds in datasets:
            r = bs_sub[(bs_sub["dataset"] == ds) & (bs_sub["horizon"] == h_val)].iloc[0]
            mu = float(r["lstm_minus_dmd_global_mean"]) * 1e3
            mus.append(mu)
            los.append(max(0.0, mu - float(r["ci95_low"]) * 1e3))
            his.append(max(0.0, float(r["ci95_high"]) * 1e3 - mu))
        ax_ci.errorbar(x + offset, mus, yerr=[los, his], fmt=mk, markersize=5.2, capsize=3.2, linewidth=1.7, color=col, label=f"h={h_val} (95% BS CI)")

    ax_ci.axhline(0.0, color="#718096", linestyle="--", linewidth=1.0)
    ax_ci.set_xticks(x)
    ax_ci.set_xticklabels(["Unified", "FD001", "FD002", "FD003", "FD004"], fontweight="bold")
    ax_ci.set_ylabel("LSTM − Global DMD (× 10⁻³ rmse_common)")
    ax_ci.set_title("Paired Engine Bootstrap 95% CI\n(< 0 Favors LSTM Over Global DMD)", fontweight="bold")
    ax_ci.grid(axis="y", alpha=0.25)
    ax_ci.legend(frameon=False, fontsize=8.0, loc="lower left")

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def run_exp1(
    quick: bool = False,
    output_dir: Path | None = None,
    figures_dir: Path | None = None,
) -> dict[str, Any]:
    """Execute Stage 7D Experiment 1 using Stage 6 frozen models over h=1..20 with rmse_common + excess error."""
    t0 = time.perf_counter()
    root, base_cfg, dmd_cfg, lstm_cfg, exp7d = load_experiment_configs(exp_config_name="experiments_7d.yaml")
    git_commit, config_hash = get_provenance(root, exp_config_rel="configs/experiments_7d.yaml")
    results_dir = output_dir if output_dir is not None else (root / "results")
    fig_dir = figures_dir if figures_dir is not None else resolve_path(base_cfg, "figures_dir")
    results_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)
    ckpt_core_dir = resolve_path(base_cfg, "checkpoints_dir") / "core_test"

    e1_cfg = exp7d["exp1_horizon"]
    seeds = [0] if quick else [int(s) for s in e1_cfg["seeds"]]
    horizons = [int(h) for h in e1_cfg["horizons_all"]]
    horizons_table = [int(h) for h in e1_cfg["horizons_table"]]
    datasets = [str(d) for d in e1_cfg["datasets"]]
    sens_pct = float(exp7d["noise_floor"]["sensitivity_pct"])
    bs_cfg = exp7d["bootstrap"]

    floor_lookup = get_noise_floor_lookup(root / exp7d["noise_floor"]["output_csv"], sensor="mean", estimator="smoother")
    df = load_unified_cmapss()

    seed_rows: list[dict[str, Any]] = []
    pe_rows: list[pd.DataFrame] = []

    for seed in seeds:
        store = LazyWindowStore(seed=seed, sensor_set="default", unified_df=df)
        pooled_stds = compute_pooled_train_sensor_stds(seed=seed, sensor_cols=store.sensor_cols, unified_df=df)
        models = load_or_fit_frozen_models(
            store=store,
            seed=seed,
            base_cfg=base_cfg,
            dmd_cfg=dmd_cfg,
            lstm_cfg_best=lstm_cfg,
            ckpt_dir=ckpt_core_dir,
            tag="exp1",
            reuse_lstm_checkpoint=ckpt_core_dir / f"unified_lstm_seed{seed}.pt",
        )

        for m_key, model in models.items():
            _, pe_df = evaluate_with_common_metric(
                model=model,
                store=store,
                pooled_stds=pooled_stds,
                split="test",
                seed=seed,
                scope="unified",
                horizons=horizons,
                allow_test=True,
            )
            pe_sub = pe_df[pe_df["metric"].isin(["rmse", "rmse_common"])].copy()
            pe_rows.append(pe_sub)

            # Unified aggregate (engine-equal across all test engines)
            u_agg = pe_sub.groupby(["metric", "horizon"], as_index=False)["value"].mean()
            for r in u_agg.itertuples(index=False):
                seed_rows.append(
                    {
                        "seed": seed,
                        "dataset": "unified",
                        "model": m_key,
                        "metric": str(r.metric),
                        "horizon": int(r.horizon),
                        "value": float(r.value),
                    }
                )
            # Per-dataset aggregate (engine-equal within each FD00X)
            d_agg = pe_sub.groupby(["dataset", "metric", "horizon"], as_index=False)["value"].mean()
            for r in d_agg.itertuples(index=False):
                seed_rows.append(
                    {
                        "seed": seed,
                        "dataset": str(r.dataset),
                        "model": m_key,
                        "metric": str(r.metric),
                        "horizon": int(r.horizon),
                        "value": float(r.value),
                    }
                )

    df_long = pd.DataFrame(seed_rows)
    curve_df, growth_df = analyze_horizon_growth(
        df_long, datasets=datasets, horizons=horizons, floor_lookup=floor_lookup, sens_pct=sens_pct
    )

    # Paired bootstrap CI of LSTM - Global DMD at horizons_table across unique engines
    pe_all = pd.concat(pe_rows, ignore_index=True)
    bs_rows: list[dict[str, Any]] = []
    for ds in datasets:
        sub_ds = pe_all if ds == "unified" else pe_all[pe_all["dataset"] == ds]
        for met in ("rmse_common", "rmse"):
            for h_val in horizons_table:
                sub_hm = sub_ds[(sub_ds["metric"] == met) & (sub_ds["horizon"] == h_val)]
                avg_eng = sub_hm.groupby(["engine_uid", "model"], as_index=False)["value"].mean()
                piv = avg_eng.pivot(index="engine_uid", columns="model", values="value").dropna(
                    subset=["lstm", "hankel_dmd_global_per_dataset"]
                )
                diffs = (piv["lstm"] - piv["hankel_dmd_global_per_dataset"]).to_numpy(dtype=np.float64)
                mu, lo, hi, excl = paired_bootstrap_ci(
                    diffs,
                    n_resamples=int(bs_cfg["n_resamples"]),
                    seed=int(bs_cfg["seed"]) + h_val,
                    ci_level=float(bs_cfg["ci_level"]),
                )
                n_lstm_wins = int(np.sum(diffs < 0.0))
                bs_rows.append(
                    {
                        "dataset": ds,
                        "metric": met,
                        "horizon": h_val,
                        "n_unique_engines": int(len(diffs)),
                        "lstm_minus_dmd_global_mean": mu,
                        "ci95_low": lo,
                        "ci95_high": hi,
                        "ci_excludes_zero": bool(excl),
                        "n_lstm_wins": n_lstm_wins,
                        "n_dmd_wins": int(len(diffs) - n_lstm_wins),
                    }
                )
    bs_df = pd.DataFrame(bs_rows)

    p_long = results_dir / "exp1_horizon_long.csv"
    p_curve = results_dir / "exp1_horizon.csv"
    p_growth = results_dir / "exp1_growth_and_crossings.csv"
    p_bs = results_dir / "exp1_bootstrap_ci.csv"

    append_provenance(df_long, git_commit, config_hash).to_csv(p_long, index=False)
    append_provenance(curve_df, git_commit, config_hash).to_csv(p_curve, index=False)
    append_provenance(growth_df, git_commit, config_hash).to_csv(p_growth, index=False)
    append_provenance(bs_df, git_commit, config_hash).to_csv(p_bs, index=False)

    p_fig = plot_exp1(curve_df, growth_df, bs_df, fig_dir / "exp1_horizon_growth.png")
    runtime_sec = float(time.perf_counter() - t0)
    LOGGER.info("Exp 1 complete in %.2fs (quick=%s, seeds=%s)", runtime_sec, quick, seeds)
    return {"long": p_long, "curve": p_curve, "growth": p_growth, "bootstrap": p_bs, "figure": p_fig, "runtime_sec": runtime_sec}


def main() -> None:
    parser = argparse.ArgumentParser(description="Experiment 1 (Stage 7D): Forecast Horizon Analysis.")
    parser.add_argument("--quick", action="store_true", help="Smoke test on seed 0.")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    out = run_exp1(quick=args.quick)
    print(f"Exp 1 finished in {out['runtime_sec']:.2f}s -> {out['growth']}")


if __name__ == "__main__":
    main()
