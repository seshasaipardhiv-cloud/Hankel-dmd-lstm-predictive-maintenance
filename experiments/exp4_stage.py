"""Experiment 4 (Stage 7D): Degradation stage stratification (full_run_only primary, all_test_engines appendix)."""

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
    compute_rmse_common_from_orig_errors,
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
from src.eval.metrics import to_original_scale
from src.utils.config import resolve_path

LOGGER = logging.getLogger("hankel_vs_lstm")


def assign_degradation_stage(
    life_fractions: pd.Series,
    bins: list[float],
    labels: list[str],
) -> pd.Series:
    """Assign each window strictly once into healthy / early_degradation / late_degradation."""
    cats = pd.cut(
        life_fractions,
        bins=bins,
        labels=labels,
        right=False,
        include_lowest=True,
    )
    if cats.isna().any():
        bad = life_fractions[cats.isna()].tolist()[:5]
        raise ValueError(f"Unassigned life_fraction values outside stage_bins {bins}: {bad}")
    return cats.astype(str)


def _evaluate_all_stages_single_pass(
    models: dict[str, Any],
    store: LazyWindowStore,
    pooled_stds: dict[str, float],
    seed: int,
    bins: list[float],
    labels: list[str],
    horizons: list[int],
    chunk_size: int = 4096,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Evaluate all models across all 3 stages and both cohorts in ONE chunked pass."""
    max_h = max(horizons)
    idx_df = store.build_window_index(horizon=max_h, split="test").copy()
    idx_df["degradation_stage"] = assign_degradation_stage(idx_df["life_fraction"], bins=bins, labels=labels)
    assert int(idx_df["degradation_stage"].value_counts().sum()) == len(idx_df)

    pooled_vec = np.array([float(pooled_stds[c]) for c in store.sensor_cols], dtype=np.float64)
    uids = idx_df["engine_uid"].to_numpy()
    end_cycles = idx_df["window_end_cycle"].to_numpy(dtype=np.int64)
    w, f_in, f_out = store.window_len, store.n_input_features, store.n_sensor_features
    n_total = len(idx_df)

    # Buckets keyed by (model, stage, engine_uid) -> {"source": ..., "n_win": int, "se_norm": ..., "se_orig": ...}
    buckets: dict[tuple[str, str, str], dict[str, Any]] = {}

    for start in range(0, n_total, chunk_size):
        end = min(start + chunk_size, n_total)
        bsz = end - start
        xb = np.empty((bsz, w, f_in), dtype=np.float32)
        yb = np.empty((bsz, max_h, f_out), dtype=np.float32)
        regb = np.empty((bsz, max_h), dtype=np.int64)

        for i, row_i in enumerate(range(start, end)):
            traj = store.engines[str(uids[row_i])]
            end_pos = int(end_cycles[row_i]) - 1
            x_start, y_start, y_end = end_pos - w + 1, end_pos + 1, end_pos + 1 + max_h
            xb[i] = traj.sensors_scaled[x_start : end_pos + 1]
            yb[i] = traj.sensors_scaled[y_start:y_end]
            regb[i] = traj.regime_ids[y_start:y_end]

        meta_chunk = idx_df.iloc[start:end].reset_index(drop=True)
        ds_list = meta_chunk["dataset"].tolist()
        yt = np.asarray(yb, dtype=np.float64)

        for m_key, model in models.items():
            preds = model.predict(xb, datasets=ds_list) if getattr(model, "requires_dataset_ids", False) else model.predict(xb)
            yp = np.asarray(preds[:, :max_h, :f_out], dtype=np.float64)
            se_norm = (yt - yp) ** 2
            yt_orig, yp_orig = to_original_scale(yt, yp, regb, scaler_params=store.scaler_params, sensor_cols=store.sensor_cols)
            se_orig = (yt_orig - yp_orig) ** 2

            for (st, uid_val), pos_idx in meta_chunk.groupby(["degradation_stage", "engine_uid"], sort=False).indices.items():
                pos = np.asarray(pos_idx, dtype=np.int64)
                key = (m_key, str(st), str(uid_val))
                if key not in buckets:
                    r0 = meta_chunk.iloc[int(pos[0])]
                    buckets[key] = {
                        "source": str(r0["source"]),
                        "n_windows": 0,
                        "se_norm": np.zeros((max_h, f_out), dtype=np.float64),
                        "se_orig": np.zeros((max_h, f_out), dtype=np.float64),
                    }
                b = buckets[key]
                b["n_windows"] += int(len(pos))
                b["se_norm"] += se_norm[pos].sum(axis=0)
                b["se_orig"] += se_orig[pos].sum(axis=0)

    pe_rows: list[dict[str, Any]] = []
    raw_rows: list[dict[str, Any]] = []
    for (m_key, st, uid_val), b in buckets.items():
        nw = b["n_windows"]
        rmse_norm_h = np.sqrt(b["se_norm"] / nw).mean(axis=1)
        rmse_comm_h, _ = compute_rmse_common_from_orig_errors(b["se_orig"], nw, pooled_vec)
        for h_val in horizons:
            idx = h_val - 1
            for met, val in (("rmse_common", float(rmse_comm_h[idx])), ("rmse", float(rmse_norm_h[idx]))):
                pe_rows.append(
                    {
                        "seed": int(seed),
                        "degradation_stage": st,
                        "engine_uid": uid_val,
                        "source": b["source"],
                        "n_windows": nw,
                        "model": m_key,
                        "metric": met,
                        "horizon": h_val,
                        "value": val,
                    }
                )
        pe_rows.append(
            {
                "seed": int(seed),
                "degradation_stage": st,
                "engine_uid": uid_val,
                "source": b["source"],
                "n_windows": nw,
                "model": m_key,
                "metric": "rmse_cum",
                "horizon": max_h,
                "value": float(rmse_norm_h[:max_h].mean()),
            }
        )

    pe_df = pd.DataFrame(pe_rows)
    for variant in ("full_run_only", "all_test_engines"):
        v_sub = pe_df[pe_df["source"] == "train_full"] if variant == "full_run_only" else pe_df
        agg = (
            v_sub.groupby(["degradation_stage", "model", "metric", "horizon"], as_index=False)
            .agg(
                n_engines=("engine_uid", "nunique"),
                n_windows=("n_windows", "sum"),
                value=("value", "mean"),
            )
        )
        for r in agg.itertuples(index=False):
            raw_rows.append(
                {
                    "seed": int(seed),
                    "variant": variant,
                    "degradation_stage": str(r.degradation_stage),
                    "model": str(r.model),
                    "metric": str(r.metric),
                    "horizon": int(r.horizon),
                    "n_engines": int(r.n_engines),
                    "n_windows": int(r.n_windows),
                    "value": float(r.value),
                }
            )
    return raw_rows, pe_rows


def plot_exp4_variant(
    summary_df: pd.DataFrame,
    variant: str,
    stage_labels: list[str],
    out_path: Path,
) -> Path:
    """Create grouped-bar chart across degradation stages for one variant in rmse_common (h=1 & h=20)."""
    plt.rcParams.update({
        "figure.dpi": 135,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "font.size": 9.4,
    })
    v_df = summary_df[(summary_df["variant"] == variant) & (summary_df["metric"] == "rmse_common")]
    fig, axes = plt.subplots(1, 2, figsize=(14.6, 5.2), sharey=False)

    display_map = {
        "healthy": "Healthy\n(<0.33)",
        "early_degradation": "Early Deg.\n(0.33–0.66)",
        "late_degradation": "Late Deg.\n(>=0.66)",
    }

    for ax_idx, h_val in enumerate((1, 20)):
        ax = axes[ax_idx]
        sub_h = v_df[v_df["horizon"] == h_val]
        x = np.arange(len(stage_labels))
        width = 0.155

        for m_idx, (m_key, m_lbl, col, _) in enumerate(ALL_MODELS_ORDER):
            means, stds = [], []
            for st in stage_labels:
                r = sub_h[(sub_h["degradation_stage"] == st) & (sub_h["model"] == m_key)].iloc[0]
                means.append(float(r["rmse_mean"]))
                stds.append(float(r["rmse_std"]))
            offset = (m_idx - 2.0) * width
            ax.bar(x + offset, means, width=width, yerr=stds, capsize=2.0, color=col, alpha=0.92, label=m_lbl)

        x_labels = []
        for st in stage_labels:
            r0 = sub_h[(sub_h["degradation_stage"] == st) & (sub_h["model"] == "lstm")].iloc[0]
            x_labels.append(f"{display_map[st]}\n({int(round(r0['n_engines_mean']))} eng, {int(round(r0['n_windows_mean']))} win)")
        ax.set_xticks(x)
        ax.set_xticklabels(x_labels, fontsize=8.4)
        cohort_tag = "PRIMARY: Full Run-to-Failure Only" if variant == "full_run_only" else "APPENDIX: All Test Engines (Full + Truncated)"
        ax.set_title(f"{cohort_tag} — h={h_val} rmse_common (± Seed SD)", fontweight="bold")
        ax.set_ylabel("Engine-equal rmse_common")
        ax.grid(axis="y", alpha=0.25)
        if ax_idx == 0:
            ax.legend(frameon=False, fontsize=7.9, ncol=2, loc="upper left")

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def run_exp4(
    quick: bool = False,
    output_dir: Path | None = None,
    figures_dir: Path | None = None,
) -> dict[str, Any]:
    """Execute Stage 7D Experiment 4 (full_run_only primary, all_test_engines appendix, + bootstrap CIs)."""
    t0 = time.perf_counter()
    root, base_cfg, dmd_cfg, lstm_cfg, exp7d = load_experiment_configs(exp_config_name="experiments_7d.yaml")
    git_commit, config_hash = get_provenance(root, exp_config_rel="configs/experiments_7d.yaml")
    results_dir = output_dir if output_dir is not None else (root / "results")
    fig_dir = figures_dir if figures_dir is not None else resolve_path(base_cfg, "figures_dir")
    results_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)
    ckpt_core_dir = resolve_path(base_cfg, "checkpoints_dir") / "core_test"

    e4_cfg = exp7d["exp4_stage"]
    seeds = [0] if quick else [int(s) for s in e4_cfg["seeds"]]
    bins = [0.0] + [float(b) for b in e4_cfg["boundaries"]] + [1.000001]
    labels = [str(l) for l in e4_cfg["labels"]]
    horizons = [int(h) for h in e4_cfg["horizons_report"]]
    sens_pct = float(exp7d["noise_floor"]["sensitivity_pct"])
    bs_cfg = exp7d["bootstrap"]
    floor_lookup = get_noise_floor_lookup(root / exp7d["noise_floor"]["output_csv"], sensor="mean", estimator="smoother")

    df = load_unified_cmapss()
    raw_rows: list[dict[str, Any]] = []
    pe_rows: list[dict[str, Any]] = []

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
            tag="stage",
            reuse_lstm_checkpoint=ckpt_core_dir / f"unified_lstm_seed{seed}.pt",
        )
        r_chunk, pe_chunk = _evaluate_all_stages_single_pass(
            models=models,
            store=store,
            pooled_stds=pooled_stds,
            seed=seed,
            bins=bins,
            labels=labels,
            horizons=horizons,
        )
        raw_rows.extend(r_chunk)
        pe_rows.extend(pe_chunk)

    raw_df = pd.DataFrame(raw_rows)
    pe_df = pd.DataFrame(pe_rows)

    sum_df = (
        raw_df.groupby(["variant", "degradation_stage", "model", "metric", "horizon"], as_index=False)
        .agg(
            n_seeds=("seed", "nunique"),
            n_engines_mean=("n_engines", "mean"),
            n_windows_mean=("n_windows", "mean"),
            rmse_mean=("value", "mean"),
            rmse_std=("value", "std"),
        )
        .sort_values(["variant", "metric", "horizon", "degradation_stage", "model"])
        .reset_index(drop=True)
    )
    sum_df["rmse_std"] = sum_df["rmse_std"].fillna(0.0)
    sum_df["cohort_role"] = np.where(sum_df["variant"] == "full_run_only", "primary", "appendix")

    # Skill vs persistence & excess error over unified train floor
    pers_ref = (
        sum_df[sum_df["model"] == "persistence"]
        .set_index(["variant", "degradation_stage", "metric", "horizon"])["rmse_mean"]
    )
    pers_vals = np.array(
        [float(pers_ref.loc[(r.variant, r.degradation_stage, r.metric, r.horizon)]) for r in sum_df.itertuples(index=False)],
        dtype=np.float64,
    )
    sum_df["skill_vs_persistence"] = compute_skill_vs_persistence(
        sum_df["rmse_mean"].to_numpy(dtype=np.float64), pers_vals
    )
    unit_key = lambda m: "rmse" if m in ("rmse", "rmse_cum") else "rmse_common"
    floors = np.array([float(floor_lookup[("unified", unit_key(str(r.metric)))][0]) for r in sum_df.itertuples(index=False)])
    ex, ex_lo, ex_hi = compute_excess_error(sum_df["rmse_mean"].to_numpy(dtype=np.float64), floors, sens_pct)
    sum_df["floor"] = floors
    sum_df["excess_error"] = ex
    sum_df["excess_low"] = ex_lo
    sum_df["excess_high"] = ex_hi

    # Paired bootstrap CIs for LSTM - Global DMD per (variant, stage, metric, horizon)
    bs_rows: list[dict[str, Any]] = []
    for variant in ("full_run_only", "all_test_engines"):
        v_pe = pe_df[pe_df["source"] == "train_full"] if variant == "full_run_only" else pe_df
        for (st, met, h_val), grp in v_pe.groupby(["degradation_stage", "metric", "horizon"]):
            if met not in ("rmse_common", "rmse"):
                continue
            avg_eng = grp.groupby(["engine_uid", "model"], as_index=False)["value"].mean()
            piv = avg_eng.pivot(index="engine_uid", columns="model", values="value").dropna(
                subset=["lstm", "hankel_dmd_global_per_dataset"]
            )
            diffs = (piv["lstm"] - piv["hankel_dmd_global_per_dataset"]).to_numpy(dtype=np.float64)
            mu, lo, hi, excl = paired_bootstrap_ci(
                diffs, n_resamples=int(bs_cfg["n_resamples"]), seed=int(bs_cfg["seed"]) + int(h_val)
            )
            n_lstm_wins = int(np.sum(diffs < 0.0))
            bs_rows.append(
                {
                    "variant": variant,
                    "cohort_role": "primary" if variant == "full_run_only" else "appendix",
                    "degradation_stage": str(st),
                    "metric": str(met),
                    "horizon": int(h_val),
                    "n_unique_engines": int(len(diffs)),
                    "lstm_minus_dmd_global_mean": mu,
                    "ci95_low": lo,
                    "ci95_high": hi,
                    "ci_excludes_zero": bool(excl),
                    "n_lstm_wins": n_lstm_wins,
                    "n_dmd_wins": int(len(diffs) - n_lstm_wins),
                }
            )
    bs_df = pd.DataFrame(bs_rows).sort_values(["variant", "metric", "horizon", "degradation_stage"]).reset_index(drop=True)

    p_raw = results_dir / "exp4_stage_raw.csv"
    p_sum = results_dir / "exp4_stage_summary.csv"
    p_pe = results_dir / "exp4_stage_per_engine.csv"
    p_bs = results_dir / "exp4_bootstrap_ci.csv"
    append_provenance(raw_df, git_commit, config_hash).to_csv(p_raw, index=False)
    append_provenance(sum_df, git_commit, config_hash).to_csv(p_sum, index=False)
    append_provenance(pe_df, git_commit, config_hash).to_csv(p_pe, index=False)
    append_provenance(bs_df, git_commit, config_hash).to_csv(p_bs, index=False)

    p_fig_full = plot_exp4_variant(sum_df, "full_run_only", labels, fig_dir / "exp4_stage_full_run_only.png")
    p_fig_all = plot_exp4_variant(sum_df, "all_test_engines", labels, fig_dir / "exp4_stage_all_test_engines.png")

    runtime_sec = float(time.perf_counter() - t0)
    LOGGER.info("Exp 4 complete in %.2fs (quick=%s, seeds=%s)", runtime_sec, quick, seeds)
    return {
        "raw": p_raw,
        "summary": p_sum,
        "per_engine": p_pe,
        "bootstrap": p_bs,
        "fig_all": p_fig_all,
        "fig_full": p_fig_full,
        "runtime_sec": runtime_sec,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Experiment 4 (Stage 7D): Degradation Stage Breakdown.")
    parser.add_argument("--quick", action="store_true", help="Smoke test on seed 0.")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    out = run_exp4(quick=args.quick)
    print(f"Exp 4 finished in {out['runtime_sec']:.2f}s -> {out['summary']}")


if __name__ == "__main__":
    main()
