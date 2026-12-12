"""Tune Hankel-DMD (local & global) on val, evaluate 5 seeds, and plot comparisons."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml

from src.data.unified import load_unified_cmapss
from src.data.windows import LazyWindowStore
from src.eval.harness import run_evaluation
from src.eval.timing import track_timing_and_memory
from src.models.hankel_dmd import HankelDMDForecaster, build_global_svd_cache
from src.utils.config import get_project_root, load_config, resolve_path

LOGGER = logging.getLogger("hankel_vs_lstm")


def _extract_val_metrics(summary_df: pd.DataFrame, max_h: int) -> tuple[float, float, float]:
    h1 = float(summary_df[(summary_df["metric"] == "rmse") & (summary_df["horizon"] == 1)]["value"].iloc[0])
    h20 = float(summary_df[(summary_df["metric"] == "rmse") & (summary_df["horizon"] == max_h)]["value"].iloc[0])
    c20 = float(summary_df[(summary_df["metric"] == "rmse_cum") & (summary_df["horizon"] == max_h)]["value"].iloc[0])
    return h1, h20, c20


def tune_hankel_dmd_on_val(
    config_path: str | Path | None = None,
    unified_df: pd.DataFrame | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Grid-search local and global Hankel-DMD strictly on validation splits (seeds 0-4)."""
    cfg = load_config(config_path)
    dmd_cfg = cfg["hankel_dmd"]
    seeds = [int(s) for s in cfg["expanded_split_seeds"]]
    max_h = int(cfg["windowing"]["max_horizon"])
    stride_tune = int(dmd_cfg.get("stride_eval_tuning", 5))
    df = unified_df if unified_df is not None else load_unified_cmapss(config_path)

    rows: list[dict[str, Any]] = []

    for seed in seeds:
        store = LazyWindowStore(seed=seed, sensor_set="default", unified_df=df)
        train_trajs = list(store.iter_engine_trajectories("train"))

        # 1. Tune local Hankel-DMD
        lgrid = dmd_cfg["local_grid"]
        for q in [int(x) for x in lgrid["q"]]:
            for rank in lgrid["rank"]:
                for reg in [float(x) for x in lgrid["reg"]]:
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
                    h1, h20, c20 = _extract_val_metrics(s_df, max_h)
                    rows.append(
                        {
                            "seed": seed,
                            "mode": "local",
                            "global_scope": "none",
                            "q": q,
                            "rank": str(rank),
                            "reg": reg,
                            "val_rmse_h1": h1,
                            "val_rmse_h20": h20,
                            "val_rmse_cum20": c20,
                            "unstable_count": int(model.n_unstable_windows),
                            "predicted_windows": int(model.n_windows_predicted),
                            "max_eig_abs": float(model.max_eig_abs_seen),
                            "max_imag": float(model.max_imag_seen),
                        }
                    )

        # 2. Tune global Hankel-DMD (reusing cached SVD per scope & q)
        ggrid = dmd_cfg["global_grid"]
        for scope in [str(x) for x in ggrid["global_scope"]]:
            for q in [int(x) for x in ggrid["q"]]:
                svd_cache, n_feat = build_global_svd_cache(
                    train_trajs, q=q, global_scope=scope, n_target_features=store.n_sensor_features
                )
                for rank in ggrid["rank"]:
                    for reg in [float(x) for x in ggrid["reg"]]:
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
                        h1, h20, c20 = _extract_val_metrics(s_df, max_h)
                        rows.append(
                            {
                                "seed": seed,
                                "mode": "global",
                                "global_scope": scope,
                                "q": q,
                                "rank": str(rank),
                                "reg": reg,
                                "val_rmse_h1": h1,
                                "val_rmse_h20": h20,
                                "val_rmse_cum20": c20,
                                "unstable_count": int(model.n_unstable_windows),
                                "predicted_windows": int(model.n_windows_predicted),
                                "max_eig_abs": float(model.max_eig_abs_seen),
                                "max_imag": float(model.max_imag_seen),
                            }
                        )

    tuning_df = pd.DataFrame(rows)

    def _parse_rank(val: str) -> int | float:
        return float(val) if "." in val else int(val)

    # Select best overall config per mode (lowest mean val_rmse_cum20 across seeds)
    best_payload: dict[str, Any] = {
        "tuning_criterion": "mean_val_rmse_cum20_engine_equal",
        "stride_eval_tuning": stride_tune,
        "seeds": seeds,
    }
    for mode_name in ("local", "global"):
        m_df = tuning_df[tuning_df["mode"] == mode_name]
        per_seed_best = (
            m_df.sort_values("val_rmse_cum20")
            .groupby("seed", as_index=False)
            .first()[["seed", "global_scope", "q", "rank", "reg", "val_rmse_cum20"]]
        )
        agg = (
            m_df.groupby(["global_scope", "q", "rank", "reg"], as_index=False)
            .agg(
                mean_cum20=("val_rmse_cum20", "mean"),
                std_cum20=("val_rmse_cum20", "std"),
                mean_h1=("val_rmse_h1", "mean"),
                mean_h20=("val_rmse_h20", "mean"),
            )
            .sort_values("mean_cum20")
        )
        winner = agg.iloc[0]
        best_payload[mode_name] = {
            "mode": mode_name,
            "global_scope": None if winner["global_scope"] == "none" else str(winner["global_scope"]),
            "q": int(winner["q"]),
            "rank": _parse_rank(str(winner["rank"])),
            "reg": float(winner["reg"]),
            "mean_val_rmse_cum20": float(winner["mean_cum20"]),
            "std_val_rmse_cum20": float(winner["std_cum20"]),
            "per_seed_winners": per_seed_best.to_dict(orient="records"),
        }

    return tuning_df, best_payload


def plot_dmd_sensitivity(
    tuning_df: pd.DataFrame,
    figures_dir: Path,
) -> tuple[Path, Path]:
    """Generate rank sensitivity and delay-depth sensitivity plots."""
    plt.rcParams.update({
        "figure.dpi": 120,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "font.size": 10,
    })

    # 1. Rank sensitivity (best reg per (mode, q, rank))
    fig_r, (ax_l, ax_g) = plt.subplots(1, 2, figsize=(13, 4.8))

    l_df = tuning_df[tuning_df["mode"] == "local"]
    l_best_reg = l_df.groupby(["q", "rank", "reg"], as_index=False)["val_rmse_cum20"].mean()
    l_best = l_best_reg.sort_values("val_rmse_cum20").groupby(["q", "rank"], as_index=False).first()
    rank_order_l = [str(r) for r in sorted([x for x in l_best["rank"].unique() if "." not in x], key=int)] + ["0.99"]
    for q, grp in l_best.groupby("q"):
        g_map = dict(zip(grp["rank"], grp["val_rmse_cum20"]))
        ys = [g_map.get(r, np.nan) for r in rank_order_l]
        ax_l.plot(rank_order_l, ys, marker="o", linewidth=1.7, label=f"q={q}")
    ax_l.set_title("Local Hankel-DMD: Val RMSE vs Rank r", fontweight="bold")
    ax_l.set_xlabel("SVD rank r (or energy threshold)")
    ax_l.set_ylabel("Mean Val RMSE (h=1..20)")
    ax_l.grid(alpha=0.25)
    ax_l.legend(frameon=False)

    g_df = tuning_df[tuning_df["mode"] == "global"]
    g_best_reg = g_df.groupby(["global_scope", "q", "rank", "reg"], as_index=False)["val_rmse_cum20"].mean()
    # Focus on best scope at each (q, rank) and compare scopes cleanly at best reg
    g_best = g_best_reg.sort_values("val_rmse_cum20").groupby(["global_scope", "q", "rank"], as_index=False).first()
    rank_order_g = [str(r) for r in sorted([x for x in g_best["rank"].unique() if "." not in x], key=int)] + ["0.99"]
    for (scope, q), grp in g_best[g_best["q"].isin([10, 15, 20])].groupby(["global_scope", "q"]):
        g_map = dict(zip(grp["rank"], grp["val_rmse_cum20"]))
        ys = [g_map.get(r, np.nan) for r in rank_order_g]
        ls = "-" if scope == "per_dataset" else "--"
        ax_g.plot(rank_order_g, ys, marker="o", linestyle=ls, linewidth=1.6, label=f"{scope}, q={q}")
    ax_g.set_title("Global Hankel-DMD: Val RMSE vs Rank r", fontweight="bold")
    ax_g.set_xlabel("SVD rank r (or energy threshold)")
    ax_g.set_ylabel("Mean Val RMSE (h=1..20)")
    ax_g.grid(alpha=0.25)
    ax_g.legend(frameon=False, fontsize=8.5, ncol=2)

    fig_r.tight_layout()
    rank_fig = figures_dir / "dmd_rank_sensitivity.png"
    fig_r.savefig(rank_fig, dpi=150)
    plt.close(fig_r)

    # 2. Delay depth q sensitivity (best rank & reg per (mode, scope, q))
    fig_q, ax_q = plt.subplots(figsize=(8.5, 4.6))
    l_q = (
        l_df.groupby(["q", "rank", "reg"], as_index=False)["val_rmse_cum20"]
        .mean()
        .sort_values("val_rmse_cum20")
        .groupby("q", as_index=False)
        .first()
    )
    ax_q.plot(l_q["q"], l_q["val_rmse_cum20"], marker="o", linewidth=2.0, color="#2b6cb0", label="Local DMD (best r, reg)")

    for scope, color in (("pooled", "#dd6b20"), ("per_dataset", "#2f855a")):
        s_q = (
            g_df[g_df["global_scope"] == scope]
            .groupby(["q", "rank", "reg"], as_index=False)["val_rmse_cum20"]
            .mean()
            .sort_values("val_rmse_cum20")
            .groupby("q", as_index=False)
            .first()
        )
        ax_q.plot(s_q["q"], s_q["val_rmse_cum20"], marker="s", linewidth=2.0, color=color, label=f"Global DMD [{scope}] (best r, reg)")

    ax_q.set_title("Hankel-DMD Validation RMSE vs Delay Depth q (Mean over 5 Seeds)", fontweight="bold")
    ax_q.set_xlabel("Delay depth q (cycles)")
    ax_q.set_ylabel("Mean Val RMSE (h=1..20)")
    ax_q.set_xticks(sorted(tuning_df["q"].unique()))
    ax_q.grid(alpha=0.25)
    ax_q.legend(frameon=False)
    fig_q.tight_layout()
    delay_fig = figures_dir / "dmd_delay_sensitivity.png"
    fig_q.savefig(delay_fig, dpi=150)
    plt.close(fig_q)

    return rank_fig, delay_fig


def plot_dmd_vs_baselines(
    baselines_df: pd.DataFrame,
    dmd_df: pd.DataFrame,
    out_path: Path,
) -> Path:
    """Plot RMSE vs horizon comparing Persistence, LinearTrend, Local DMD, and Global DMD."""
    plt.rcParams.update({
        "figure.dpi": 120,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "font.size": 10,
    })

    combined = pd.concat([baselines_df, dmd_df], ignore_index=True)
    rmse_df = combined[(combined["metric"] == "rmse") & (combined["sensor"] == "mean")].copy()

    # Map model keys to clean labels
    global_name = next(m for m in dmd_df["model"].unique() if m.startswith("hankel_dmd_global"))
    styles = [
        ("persistence", "Persistence", "#718096", ":"),
        ("linear_trend", "LinearTrend (k=30)", "#d69e2e", "--"),
        ("hankel_dmd_local", "Hankel-DMD (Local)", "#2b6cb0", "-"),
        (global_name, "Hankel-DMD (Global)", "#2f855a", "-"),
    ]

    panels = ["unified", "FD001", "FD002", "FD003", "FD004"]
    fig, axes = plt.subplots(2, 3, figsize=(15, 8.5), sharex=True)
    axes_flat = axes.ravel()

    for idx, panel_ds in enumerate(panels):
        ax = axes_flat[idx]
        sub = rmse_df[rmse_df["dataset"] == panel_ds]
        for m_key, m_label, color, ls in styles:
            m_sub = sub[sub["model"] == m_key]
            stats = m_sub.groupby("horizon")["value"].agg(["mean", "std"]).reset_index().sort_values("horizon")
            h = stats["horizon"].to_numpy()
            mu = stats["mean"].to_numpy()
            sd = stats["std"].fillna(0.0).to_numpy()
            ax.plot(h, mu, marker="o", markersize=3.0, linestyle=ls, linewidth=1.8, color=color, label=m_label)
            ax.fill_between(h, mu - sd, mu + sd, color=color, alpha=0.14)

        title = "Unified (All 4 Subsets)" if panel_ds == "unified" else panel_ds
        ax.set_title(title, fontweight="bold")
        ax.set_xlabel("Forecast horizon h (cycles)")
        ax.set_ylabel("Engine-equal RMSE (norm)")
        ax.set_xticks([1, 5, 10, 15, 20])
        ax.grid(alpha=0.25)
        if idx == 0:
            ax.legend(frameon=False, fontsize=8.5, loc="upper left")

    axes_flat[5].axis("off")
    fig.suptitle("Stage 4: Hankel-DMD vs Baselines on Validation Splits (Mean ± 1 SD across 5 Seeds)", y=0.995, fontsize=13)
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def run_stage4_dmd(config_path: str | Path | None = None) -> None:
    """Tune, save best config, evaluate 5 val seeds, ablate stabilization, and plot."""
    cfg = load_config(config_path)
    root = Path(cfg.get("_project_root", get_project_root()))
    results_dir = root / "results"
    figures_dir = resolve_path(cfg, "figures_dir")
    results_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    df = load_unified_cmapss(config_path)

    # 1. Tune on val splits across seeds 0-4
    tuning_df, best_payload = tune_hankel_dmd_on_val(config_path=config_path, unified_df=df)
    tuning_df.to_csv(results_dir / "dmd_tuning_val.csv", index=False)

    best_cfg_path = root / "configs" / "hankel_dmd_best.yaml"
    with best_cfg_path.open("w", encoding="utf-8") as handle:
        yaml.safe_dump(best_payload, handle, sort_keys=False)

    plot_dmd_sensitivity(tuning_df, figures_dir)

    # 2. Full evaluation (stride_eval=1) across seeds 0-4 + stabilization ablation
    seeds = [int(s) for s in cfg["expanded_split_seeds"]]
    max_h = int(cfg["windowing"]["max_horizon"])
    local_cfg = best_payload["local"]
    global_cfg = best_payload["global"]

    dmd_summary_parts: list[pd.DataFrame] = []
    local_pe_parts: list[pd.DataFrame] = []
    global_pe_parts: list[pd.DataFrame] = []
    stab_rows: list[dict[str, Any]] = []

    for seed in seeds:
        store = LazyWindowStore(seed=seed, sensor_set="default", unified_df=df)
        train_trajs = list(store.iter_engine_trajectories("train"))

        # Evaluate tuned local and global (stabilize=False default, and stabilize=True ablation)
        for stabilize in (False, True):
            m_local = HankelDMDForecaster(
                q=int(local_cfg["q"]),
                rank=local_cfg["rank"],
                reg=float(local_cfg["reg"]),
                mode="local",
                max_horizon=max_h,
                stabilize=stabilize,
                eig_cap=1.0,
                imag_tol=1e-2,
                n_target_features=store.n_sensor_features,
            )
            with track_timing_and_memory(f"fit_local_s{seed}") as t_fit_l:
                m_local.fit(train_trajs)
            m_local.fit_time_sec = t_fit_l.wall_time_sec
            m_local.fit_peak_memory_mb = t_fit_l.peak_memory_mb

            sum_l, pe_l = run_evaluation(m_local, split="val", seed=seed, scope="unified", store=store, group_by=())
            _, _, c20_l = _extract_val_metrics(sum_l, max_h)
            stab_rows.append(
                {
                    "seed": seed,
                    "mode": "local",
                    "stabilize": stabilize,
                    "val_rmse_cum20": c20_l,
                    "unstable_windows_or_ops": m_local.n_unstable_windows,
                    "total_windows": m_local.n_windows_predicted,
                    "stabilized_eigenvalues": m_local.n_stabilized_eigenvalues,
                    "max_eig_abs": m_local.max_eig_abs_seen,
                    "max_imag": m_local.max_imag_seen,
                    "fit_time_sec": m_local.fit_time_sec,
                    "predict_time_per_1k_sec": float(sum_l["predict_time_per_1k_sec"].iloc[0]),
                }
            )
            if not stabilize:
                m_local.reset_diagnostics()
                sum_l_ds, _ = run_evaluation(
                    m_local, split="val", seed=seed, scope="unified", store=store, group_by=("dataset",)
                )
                dmd_summary_parts.extend([sum_l, sum_l_ds])
                local_pe_parts.append(pe_l)

            m_global = HankelDMDForecaster(
                q=int(global_cfg["q"]),
                rank=global_cfg["rank"],
                reg=float(global_cfg["reg"]),
                mode="global",
                global_scope=str(global_cfg["global_scope"]),
                max_horizon=max_h,
                stabilize=stabilize,
                eig_cap=1.0,
                imag_tol=1e-2,
                n_target_features=store.n_sensor_features,
            )
            with track_timing_and_memory(f"fit_global_s{seed}") as t_fit_g:
                m_global.fit(train_trajs)
            m_global.fit_time_sec = t_fit_g.wall_time_sec
            m_global.fit_peak_memory_mb = t_fit_g.peak_memory_mb

            sum_g, pe_g = run_evaluation(m_global, split="val", seed=seed, scope="unified", store=store, group_by=())
            _, _, c20_g = _extract_val_metrics(sum_g, max_h)
            stab_rows.append(
                {
                    "seed": seed,
                    "mode": "global",
                    "stabilize": stabilize,
                    "val_rmse_cum20": c20_g,
                    "unstable_windows_or_ops": m_global.n_unstable_windows,
                    "total_windows": m_global.n_windows_predicted,
                    "stabilized_eigenvalues": m_global.n_stabilized_eigenvalues,
                    "max_eig_abs": m_global.max_eig_abs_seen,
                    "max_imag": m_global.max_imag_seen,
                    "fit_time_sec": m_global.fit_time_sec,
                    "predict_time_per_1k_sec": float(sum_g["predict_time_per_1k_sec"].iloc[0]),
                }
            )
            if not stabilize:
                sum_g_ds, _ = run_evaluation(
                    m_global, split="val", seed=seed, scope="unified", store=store, group_by=("dataset",)
                )
                dmd_summary_parts.extend([sum_g, sum_g_ds])
                global_pe_parts.append(pe_g)

    dmd_val_df = pd.concat(dmd_summary_parts, ignore_index=True)
    dmd_val_df.to_csv(results_dir / "dmd_val.csv", index=False)
    pd.concat(local_pe_parts, ignore_index=True).to_csv(results_dir / "dmd_local_val_per_engine.csv", index=False)
    pd.concat(global_pe_parts, ignore_index=True).to_csv(results_dir / "dmd_global_val_per_engine.csv", index=False)
    pd.DataFrame(stab_rows).to_csv(results_dir / "dmd_stabilization_ablation_val.csv", index=False)

    baselines_df = pd.read_csv(results_dir / "baselines_val.csv")
    plot_dmd_vs_baselines(baselines_df, dmd_val_df, figures_dir / "dmd_vs_baselines_horizon.png")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
    run_stage4_dmd()

    cfg = load_config()
    root = Path(cfg.get("_project_root", get_project_root()))
    best = yaml.safe_load((root / "configs" / "hankel_dmd_best.yaml").read_text())
    print("=== Best Tuned Configs ===")
    print(yaml.safe_dump(best, sort_keys=False))

    dmd_val = pd.read_csv(root / "results" / "dmd_val.csv")
    base_val = pd.read_csv(root / "results" / "baselines_val.csv")
    comb = pd.concat([base_val, dmd_val], ignore_index=True)
    sub = comb[
        (comb["horizon"].isin([1, 5, 10, 20]))
        & (comb["metric"].isin(["rmse", "rmse_cum", "rmse_orig_scale"]))
        & (comb["sensor"] == "mean")
    ]
    print("=== Val Comparison: DMD vs Baselines (mean over 5 seeds) ===")
    print(sub.groupby(["dataset", "model", "metric", "horizon"])["value"].mean().unstack("horizon").round(4).to_string())

    stab_df = pd.read_csv(root / "results" / "dmd_stabilization_ablation_val.csv")
    print("\n=== Stabilization Ablation & Timing (mean over 5 seeds) ===")
    print(stab_df.groupby(["mode", "stabilize"])[["val_rmse_cum20", "unstable_windows_or_ops", "stabilized_eigenvalues", "max_eig_abs", "fit_time_sec", "predict_time_per_1k_sec"]].mean().round(5).to_string())
