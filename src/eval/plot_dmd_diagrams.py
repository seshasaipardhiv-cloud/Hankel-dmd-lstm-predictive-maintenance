"""Generate diagrammatic summary figures for Stage 4 Hankel-DMD results."""

from __future__ import annotations

import logging
from pathlib import Path

import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml

from src.data.unified import load_unified_cmapss
from src.data.windows import LazyWindowStore
from src.models.baselines import LinearTrendForecaster
from src.models.hankel_dmd import HankelDMDForecaster
from src.utils.config import get_project_root, load_config, resolve_path

LOGGER = logging.getLogger("hankel_vs_lstm")


def _apply_style() -> None:
    plt.rcParams.update({
        "figure.dpi": 150,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "font.size": 9.5,
    })


def _draw_box(
    ax: plt.Axes,
    x: float,
    y: float,
    w: float,
    h: float,
    text: str,
    facecolor: str,
    edgecolor: str = "#2d3748",
    fontsize: float = 8.5,
    bold: bool = False,
) -> None:
    box = patches.FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.015,rounding_size=0.02",
        facecolor=facecolor,
        edgecolor=edgecolor,
        linewidth=1.3,
    )
    ax.add_patch(box)
    ax.text(
        x + w / 2.0,
        y + h / 2.0,
        text,
        ha="center",
        va="center",
        fontsize=fontsize,
        fontweight="bold" if bold else "normal",
        color="#1a202c",
    )


def _draw_arrow(ax: plt.Axes, x1: float, y1: float, x2: float, y2: float, color: str = "#4a5568") -> None:
    ax.annotate(
        "",
        xy=(x2, y2),
        xytext=(x1, y1),
        arrowprops=dict(arrowstyle="-|>", color=color, lw=1.4, shrinkA=2, shrinkB=2),
    )


def plot_architecture_and_summary(
    base_df: pd.DataFrame,
    dmd_df: pd.DataFrame,
    out_path: Path,
) -> Path:
    """Create a combined architecture diagram + overall/per-dataset RMSE summary."""
    _apply_style()
    fig = plt.figure(figsize=(15, 9.2))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.05, 1.15], hspace=0.30, wspace=0.22)

    # Top full-width schematic diagram
    ax_diag = fig.add_subplot(gs[0, :])
    ax_diag.set_xlim(0.0, 1.0)
    ax_diag.set_ylim(0.0, 1.0)
    ax_diag.axis("off")
    ax_diag.set_title(
        "Hankel-DMD Forecasting Architecture & Pipeline (Unified C-MAPSS, 12 Common Sensors)",
        fontsize=12.5,
        fontweight="bold",
        pad=8,
    )

    _draw_box(ax_diag, 0.015, 0.34, 0.145, 0.32, "Input Window X\n(30 cycles × 12 sensors)\nRegime-normalized", "#ebf8ff", "#2b6cb0", bold=True)
    _draw_box(ax_diag, 0.195, 0.34, 0.175, 0.32, "Latest-First Delay State\nz_t = [x_t; x_{t-1}; ...; x_{t-q+1}]\n(first 12 rows = current cycle)", "#f7fafc", "#4a5568")

    # Top branch: Local DMD
    _draw_box(ax_diag, 0.42, 0.58, 0.23, 0.32, "Local Hankel-DMD (q=10, r=3, reg=0.1)\nPer-window SVD on m=21 delay states\nfit() = no-op (0.00s) | 8.9k win/s", "#ebf8ff", "#2b6cb0")
    # Bottom branch: Global DMD
    _draw_box(ax_diag, 0.42, 0.10, 0.23, 0.32, "Global Hankel-DMD (q=15, r=0.99, reg=1.0)\nTrain-only pairs per FD00X (Gram-eigh)\nfit() = 0.59s | 29.1k win/s", "#f0fff4", "#2f855a")

    _draw_box(ax_diag, 0.695, 0.34, 0.14, 0.32, "20-Step Rollout\nz_{m+h} = Re(Φ Λ^h b)\nNo eig stabilization\n(max|λ| ≈ 1.02)", "#fffaf0", "#c05621")
    _draw_box(ax_diag, 0.865, 0.34, 0.12, 0.32, "Forecast Y_hat\n(20 × 12) + Inv-Scale\nEngine-Equal RMSE\n(Val: 0.0758 / 0.0800)", "#faf5ff", "#6b46c1", bold=True)

    _draw_arrow(ax_diag, 0.16, 0.50, 0.195, 0.50)
    _draw_arrow(ax_diag, 0.37, 0.56, 0.42, 0.74, "#2b6cb0")
    _draw_arrow(ax_diag, 0.37, 0.44, 0.42, 0.26, "#2f855a")
    _draw_arrow(ax_diag, 0.65, 0.74, 0.695, 0.56, "#2b6cb0")
    _draw_arrow(ax_diag, 0.65, 0.26, 0.695, 0.44, "#2f855a")
    _draw_arrow(ax_diag, 0.835, 0.50, 0.865, 0.50)

    # Bottom-left: Overall unified cum20 bar chart
    comb = pd.concat([base_df, dmd_df], ignore_index=True)
    cum20 = comb[(comb["metric"] == "rmse_cum") & (comb["horizon"] == 20) & (comb["sensor"] == "mean")]

    order = [
        ("persistence", "Persistence", "#718096"),
        ("linear_trend", "LinearTrend\n(k=30)", "#d69e2e"),
        ("hankel_dmd_local", "Hankel-DMD\n(Local)", "#2b6cb0"),
        ("hankel_dmd_global_per_dataset", "Hankel-DMD\n(Global)", "#2f855a"),
    ]

    ax_uni = fig.add_subplot(gs[1, 0])
    uni_sub = cum20[cum20["dataset"] == "unified"]
    means, stds, labels, colors = [], [], [], []
    for m_key, m_lbl, col in order:
        vals = uni_sub[uni_sub["model"] == m_key]["value"]
        means.append(float(vals.mean()))
        stds.append(float(vals.std(ddof=1)))
        labels.append(m_lbl)
        colors.append(col)

    bars = ax_uni.bar(labels, means, yerr=stds, capsize=4, color=colors, edgecolor="white", width=0.58, alpha=0.92)
    lin_ref = means[1]
    pers_ref = means[0]
    for idx, (bar, mu) in enumerate(zip(bars, means)):
        pct_vs_lin = (mu - lin_ref) / lin_ref * 100.0
        txt = f"{mu:.4f}" if idx <= 1 else f"{mu:.4f}\n({pct_vs_lin:+.1f}% vs Lin)"
        ax_uni.text(bar.get_x() + bar.get_width() / 2.0, mu + stds[idx] + 0.0022, txt, ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    ax_uni.set_ylim(0.0, max(means) * 1.18)
    ax_uni.set_ylabel("Engine-equal RMSE (norm, h=1..20)")
    ax_uni.set_title("Overall Unified Validation Error (5 Seeds ± 1 SD)", fontweight="bold")
    ax_uni.grid(axis="y", alpha=0.25)

    # Bottom-right: Per-dataset grouped bars
    ax_ds = fig.add_subplot(gs[1, 1])
    datasets = ["FD001", "FD002", "FD003", "FD004"]
    x = np.arange(len(datasets))
    width = 0.19
    for m_idx, (m_key, m_lbl, col) in enumerate(order):
        ds_means, ds_stds = [], []
        for ds in datasets:
            vals = cum20[(cum20["dataset"] == ds) & (cum20["model"] == m_key)]["value"]
            ds_means.append(float(vals.mean()))
            ds_stds.append(float(vals.std(ddof=1)))
        offset = (m_idx - 1.5) * width
        ax_ds.bar(x + offset, ds_means, width=width, yerr=ds_stds, capsize=2.5, color=col, label=m_lbl.replace("\n", " "), alpha=0.92)

    ax_ds.set_xticks(x)
    ax_ds.set_xticklabels(datasets, fontweight="bold")
    ax_ds.set_ylabel("Engine-equal RMSE (norm, h=1..20)")
    ax_ds.set_title("Per-Dataset Validation Error Breakdown (5 Seeds)", fontweight="bold")
    ax_ds.grid(axis="y", alpha=0.25)
    ax_ds.legend(frameon=False, fontsize=8.5, ncol=2, loc="upper left")

    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_spectrum_and_stabilization(
    best_cfg: dict,
    stab_df: pd.DataFrame,
    out_path: Path,
) -> Path:
    """Plot fitted Global DMD complex eigenvalue spectra + stabilization ablation."""
    _apply_style()
    store = LazyWindowStore(seed=0, sensor_set="default")
    train_trajs = list(store.iter_engine_trajectories("train"))

    gcfg = best_cfg["global"]
    model = HankelDMDForecaster(
        q=int(gcfg["q"]),
        rank=gcfg["rank"],
        reg=float(gcfg["reg"]),
        mode="global",
        global_scope=str(gcfg["global_scope"]),
        stabilize=False,
        n_target_features=store.n_sensor_features,
    )
    model.fit(train_trajs)

    fig, (ax_spec, ax_zoom, ax_stab) = plt.subplots(1, 3, figsize=(15.5, 4.8))

    theta = np.linspace(0, 2 * np.pi, 400)
    for ax in (ax_spec, ax_zoom):
        ax.plot(np.cos(theta), np.sin(theta), color="#2d3748", linestyle="--", linewidth=1.2, label="|λ| = 1")
        ax.axhline(0.0, color="#cbd5e0", linewidth=0.8)
        ax.axvline(0.0, color="#cbd5e0", linewidth=0.8)

    ds_colors = {"FD001": "#2b6cb0", "FD002": "#dd6b20", "FD003": "#2f855a", "FD004": "#805ad5"}
    ds_markers = {"FD001": "o", "FD002": "s", "FD003": "^", "FD004": "D"}
    for ds_name, op in sorted(model.operators_.items()):
        eigs = op.eigvals
        ax_spec.scatter(eigs.real, eigs.imag, s=28, alpha=0.8, color=ds_colors[ds_name], marker=ds_markers[ds_name], label=f"{ds_name} (r={op.rank_used})")
        ax_zoom.scatter(eigs.real, eigs.imag, s=42, alpha=0.85, color=ds_colors[ds_name], marker=ds_markers[ds_name], label=f"{ds_name} (max|λ|={op.max_eig_abs_raw:.3f})")

    ax_spec.set_aspect("equal")
    ax_spec.set_xlim(-1.24, 1.24)
    ax_spec.set_ylim(-1.18, 1.22)
    ax_spec.set_xlabel("Re(λ)")
    ax_spec.set_ylabel("Im(λ)")
    ax_spec.set_title("Global DMD Eigenvalues (Seed 0)", fontweight="bold")
    ax_spec.legend(frameon=True, facecolor="white", edgecolor="#e2e8f0", framealpha=0.95, fontsize=7.6, loc="upper left")
    ax_spec.grid(alpha=0.2)

    ax_zoom.set_xlim(0.88, 1.045)
    ax_zoom.set_ylim(-0.22, 0.22)
    ax_zoom.set_xlabel("Re(λ)")
    ax_zoom.set_ylabel("Im(λ)")
    ax_zoom.set_title("Zoom Near λ = 1 (Slow Growth Modes)", fontweight="bold")
    ax_zoom.annotate("Mild degradation growth\n(|λ| up to 1.021)", xy=(1.018, 0.01), xytext=(0.90, 0.12),
                     arrowprops=dict(arrowstyle="->", color="#c53030", lw=1.2), fontsize=8.5, color="#c53030", fontweight="bold")
    ax_zoom.legend(frameon=True, facecolor="white", edgecolor="#e2e8f0", framealpha=0.95, fontsize=7.5, loc="lower left")
    ax_zoom.grid(alpha=0.2)

    # Stabilization ablation bars
    agg = stab_df.groupby(["mode", "stabilize"])["val_rmse_cum20"].agg(["mean", "std"]).reset_index()
    modes = ["local", "global"]
    x = np.arange(len(modes))
    width = 0.34
    raw_means = [float(agg[(agg["mode"] == m) & (~agg["stabilize"])]["mean"].iloc[0]) for m in modes]
    raw_stds = [float(agg[(agg["mode"] == m) & (~agg["stabilize"])]["std"].iloc[0]) for m in modes]
    cap_means = [float(agg[(agg["mode"] == m) & (agg["stabilize"])]["mean"].iloc[0]) for m in modes]
    cap_stds = [float(agg[(agg["mode"] == m) & (agg["stabilize"])]["std"].iloc[0]) for m in modes]

    b1 = ax_stab.bar(x - width / 2, raw_means, width, yerr=raw_stds, capsize=3.5, color="#2f855a", label="Raw DMD (default)")
    b2 = ax_stab.bar(x + width / 2, cap_means, width, yerr=cap_stds, capsize=3.5, color="#e53e3e", alpha=0.82, label="Stabilized (|λ| ≤ 1.0)")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax_stab.text(bar.get_x() + bar.get_width() / 2.0, h + 0.0005, f"{h:.4f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold")

    ax_stab.set_xticks(x)
    ax_stab.set_xticklabels(["Local DMD", "Global DMD"], fontweight="bold")
    ax_stab.set_ylim(0.070, 0.084)
    ax_stab.set_ylabel("Mean Val RMSE (h=1..20)")
    ax_stab.set_title("Eigenvalue Stabilization Ablation (5 Seeds)", fontweight="bold")
    ax_stab.legend(frameon=False, fontsize=8.5, loc="upper right")
    ax_stab.grid(axis="y", alpha=0.25)

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def plot_per_engine_and_throughput(
    base_df: pd.DataFrame,
    dmd_df: pd.DataFrame,
    base_pe: pd.DataFrame,
    local_pe: pd.DataFrame,
    global_pe: pd.DataFrame,
    out_path: Path,
) -> Path:
    """Plot per-engine RMSE distributions by subset + accuracy-throughput Pareto chart."""
    _apply_style()
    fig, (ax_box, ax_pareto) = plt.subplots(1, 2, figsize=(14.5, 5.2), gridspec_kw={"width_ratios": [1.35, 1.0]})

    pe_all = pd.concat([base_pe, local_pe, global_pe], ignore_index=True)
    pe_c20 = pe_all[(pe_all["metric"] == "rmse_cum") & (pe_all["horizon"] == 20) & (pe_all["sensor"] == "mean")]

    datasets = ["FD001", "FD002", "FD003", "FD004"]
    model_specs = [
        ("persistence", "Persistence", "#718096"),
        ("linear_trend", "LinearTrend", "#d69e2e"),
        ("hankel_dmd_local", "Local DMD", "#2b6cb0"),
        ("hankel_dmd_global_per_dataset", "Global DMD", "#2f855a"),
    ]

    offsets = [-0.27, -0.09, 0.09, 0.27]
    for m_key, m_lbl, col in model_specs:
        pos = np.arange(len(datasets)) + offsets[model_specs.index((m_key, m_lbl, col))]
        data_per_ds = [pe_c20[(pe_c20["dataset"] == ds) & (pe_c20["model"] == m_key)]["value"].to_numpy() for ds in datasets]
        bp = ax_box.boxplot(
            data_per_ds,
            positions=pos,
            widths=0.15,
            patch_artist=True,
            showfliers=False,
            medianprops=dict(color="#1a202c", linewidth=1.3),
        )
        for patch in bp["boxes"]:
            patch.set_facecolor(col)
            patch.set_alpha(0.78)
        # Dummy handle for legend
        ax_box.plot([], [], color=col, linewidth=6, alpha=0.8, label=m_lbl)

    ax_box.set_xticks(np.arange(len(datasets)))
    ax_box.set_xticklabels(datasets, fontweight="bold")
    ax_box.set_ylim(bottom=0.04, top=0.150)
    ax_box.set_ylabel("Per-Engine RMSE (norm, h=1..20)")
    ax_box.set_title("Per-Engine Val Error Distribution (5 Seeds, Outliers Hidden)", fontweight="bold")
    ax_box.legend(frameon=True, facecolor="white", edgecolor="#e2e8f0", framealpha=0.95, fontsize=8.5, ncol=2, loc="upper left")
    ax_box.grid(axis="y", alpha=0.25)

    # Accuracy vs inference throughput Pareto plot
    comb = pd.concat([base_df, dmd_df], ignore_index=True)
    uni_c20 = comb[
        (comb["dataset"] == "unified")
        & (comb["metric"] == "rmse_cum")
        & (comb["horizon"] == 20)
        & (comb["sensor"] == "mean")
    ]
    summary_stats = uni_c20.groupby("model")[["value", "predict_time_per_1k_sec", "fit_time_sec"]].mean()

    ann_offsets = {
        "persistence": (8, -6),
        "linear_trend": (8, 5),
        "hankel_dmd_local": (8, 5),
        "hankel_dmd_global_per_dataset": (8, -8),
    }
    for m_key, m_lbl, col in model_specs:
        row = summary_stats.loc[m_key]
        t_1k = float(row["predict_time_per_1k_sec"])
        err = float(row["value"])
        fit_t = float(row["fit_time_sec"])
        ax_pareto.scatter(t_1k * 1000.0, err, s=130, color=col, edgecolor="#1a202c", linewidth=1.0, zorder=4)
        dx, dy = ann_offsets[m_key]
        ax_pareto.annotate(
            f"{m_lbl}\n(RMSE={err:.4f}, fit={fit_t:.2f}s)",
            (t_1k * 1000.0, err),
            textcoords="offset points",
            xytext=(dx, dy),
            fontsize=8.2,
            fontweight="bold" if "DMD" in m_lbl else "normal",
        )

    ax_pareto.set_xscale("log")
    ax_pareto.set_xlim(0.2, 2200.0)
    ax_pareto.set_ylim(0.070, 0.112)
    ax_pareto.set_xlabel("Predict latency (ms per 1,000 windows, log scale)")
    ax_pareto.set_ylabel("Unified Val RMSE (norm, h=1..20)")
    ax_pareto.set_title("Accuracy vs Inference Speed Trade-Off", fontweight="bold")
    ax_pareto.grid(True, which="both", alpha=0.22)

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def plot_trajectory_examples(
    best_cfg: dict,
    base_cfg: dict,
    out_path: Path,
) -> Path:
    """Plot real 30-cycle input + 20-cycle forecasts for representative FD001 & FD002 windows."""
    _apply_style()
    store = LazyWindowStore(seed=0, sensor_set="default")
    train_trajs = list(store.iter_engine_trajectories("train"))

    lin_k = int(base_cfg["baselines"]["linear_trend_k"])
    m_lin = LinearTrendForecaster(k=lin_k, max_horizon=20, n_target_features=store.n_sensor_features)

    lcfg = best_cfg["local"]
    m_loc = HankelDMDForecaster(
        q=int(lcfg["q"]), rank=lcfg["rank"], reg=float(lcfg["reg"]),
        mode="local", max_horizon=20, n_target_features=store.n_sensor_features,
    )
    gcfg = best_cfg["global"]
    m_glo = HankelDMDForecaster(
        q=int(gcfg["q"]), rank=gcfg["rank"], reg=float(gcfg["reg"]),
        mode="global", global_scope=str(gcfg["global_scope"]), max_horizon=20,
        n_target_features=store.n_sensor_features,
    ).fit(train_trajs)

    idx_val = store.build_window_index(horizon=20, split="val")
    # Pick one late-mid FD001 train_full val engine and one FD002 train_full val engine
    examples = []
    for ds in ("FD001", "FD002"):
        sub = idx_val[(idx_val["dataset"] == ds) & (idx_val["source"] == "train_full") & (idx_val["life_fraction"].between(0.68, 0.78))]
        row = sub.iloc[len(sub) // 2]
        uid = str(row["engine_uid"])
        end_c = int(row["window_end_cycle"])
        x, y, _ = store.get_arrays(split="val", filters={"engine_uids": [uid]}, horizon=20)
        # Find window matching end_c
        w_pos = end_c - store.window_len
        examples.append((ds, uid, end_c, x[w_pos : w_pos + 1], y[w_pos : w_pos + 1]))

    sensors_to_plot = ["sensor_4", "sensor_11"]
    s_indices = [store.sensor_cols.index(s) for s in sensors_to_plot]

    fig, axes = plt.subplots(2, 2, figsize=(13.5, 7.8), sharex=True)
    t_in = np.arange(-29, 1)
    t_out = np.arange(1, 21)

    for r_i, (ds, uid, end_c, x1, y1) in enumerate(examples):
        p_lin = m_lin.predict(x1)[0]
        p_loc = m_loc.predict(x1)[0]
        p_glo = m_glo.predict(x1, datasets=[ds])[0]

        for c_i, (s_name, s_idx) in enumerate(zip(sensors_to_plot, s_indices)):
            ax = axes[r_i, c_i]
            ax.plot(t_in, x1[0, :, s_idx], color="#4a5568", linewidth=1.6, label="Observed Input (30 cyc)")
            ax.plot(t_out, y1[0, :, s_idx], color="#1a202c", linewidth=2.0, label="Ground Truth (20 cyc)")
            ax.plot(t_out, p_lin[:, s_idx], color="#d69e2e", linestyle="--", linewidth=1.6, label="LinearTrend (k=30)")
            ax.plot(t_out, p_loc[:, s_idx], color="#2b6cb0", linestyle="-.", linewidth=1.7, label="Local DMD")
            ax.plot(t_out, p_glo[:, s_idx], color="#2f855a", linestyle="-", linewidth=1.9, label="Global DMD")
            ax.axvline(0.5, color="#a0aec0", linestyle=":", linewidth=1.2)
            ax.set_title(f"{uid} (end cycle {end_c}) — {s_name}", fontweight="bold")
            ax.set_ylabel("Regime-normalized value")
            if r_i == 1:
                ax.set_xlabel("Relative cycle (0 = window end)")
            ax.grid(alpha=0.22)

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.942), ncol=5, frameon=False, fontsize=9.0)
    fig.suptitle("Sample Seed-0 Validation Forecasts: Input Window (30 cyc) + 20-Step Horizon", y=0.985, fontsize=12.5, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.905])
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def main() -> None:
    cfg = load_config()
    root = Path(cfg.get("_project_root", get_project_root()))
    results_dir = root / "results"
    figures_dir = resolve_path(cfg, "figures_dir")
    figures_dir.mkdir(parents=True, exist_ok=True)

    best_cfg = yaml.safe_load((root / "configs" / "hankel_dmd_best.yaml").read_text(encoding="utf-8"))
    base_df = pd.read_csv(results_dir / "baselines_val.csv")
    dmd_df = pd.read_csv(results_dir / "dmd_val.csv")
    stab_df = pd.read_csv(results_dir / "dmd_stabilization_ablation_val.csv")
    base_pe = pd.read_csv(results_dir / "baselines_val_per_engine.csv")
    local_pe = pd.read_csv(results_dir / "dmd_local_val_per_engine.csv")
    global_pe = pd.read_csv(results_dir / "dmd_global_val_per_engine.csv")

    p1 = plot_architecture_and_summary(base_df, dmd_df, figures_dir / "dmd_architecture_and_summary.png")
    p2 = plot_spectrum_and_stabilization(best_cfg, stab_df, figures_dir / "dmd_spectrum_and_stabilization.png")
    p3 = plot_per_engine_and_throughput(base_df, dmd_df, base_pe, local_pe, global_pe, figures_dir / "dmd_per_engine_and_throughput.png")
    p4 = plot_trajectory_examples(best_cfg, cfg, figures_dir / "dmd_forecast_examples.png")
    for p in (p1, p2, p3, p4):
        print(f"Saved: {p}")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
    main()
