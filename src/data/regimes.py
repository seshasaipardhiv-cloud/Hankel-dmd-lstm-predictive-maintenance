"""Operating-regime clustering (KMeans) fitted strictly on TRAIN-split engines."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.spatial.distance import pdist
from sklearn.cluster import KMeans

from src.data.loader import OP_SETTING_COLS
from src.data.splits import load_split
from src.data.unified import load_unified_cmapss
from src.utils.config import load_config, resolve_path
from src.utils.seed import set_seed

LOGGER = logging.getLogger("hankel_vs_lstm")


def fit_and_assign_regimes(
    df: pd.DataFrame,
    train_uids: set[str] | list[str],
    seed: int,
    n_regimes: int = 6,
    n_init: int = 20,
    verify_structure: bool = True,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Fit KMeans on operating settings of TRAIN-split engines only and assign all rows.

    Cluster IDs are canonicalized by sorting fitted centroids lexicographically by
    ``(op_setting_1, op_setting_2, op_setting_3)`` so regime 0 consistently
    corresponds to sea-level operation ``(0, 0, 100)``. Validation and test rows
    are strictly assigned via ``predict`` and never touch fitting.
    """
    set_seed(seed, logger=LOGGER)
    train_set = set(train_uids)
    train_mask = df["engine_uid"].isin(train_set)
    if not train_mask.any():
        raise ValueError("No rows matched train_uids during regime fitting.")

    x_train = df.loc[train_mask, OP_SETTING_COLS].to_numpy(dtype=np.float64)
    x_all = df[OP_SETTING_COLS].to_numpy(dtype=np.float64)

    km = KMeans(n_clusters=n_regimes, n_init=n_init, random_state=int(seed))
    km.fit(x_train)

    # Sort centroids deterministically without touching val/test rows
    raw_centers = km.cluster_centers_
    sort_keys = [
        (round(float(c[0]), 2), round(float(c[1]), 3), round(float(c[2]), 1), idx)
        for idx, c in enumerate(raw_centers)
    ]
    sort_keys.sort()
    raw_to_canonical = {old_idx: new_idx for new_idx, (_, _, _, old_idx) in enumerate(sort_keys)}
    ordered_centers = np.vstack([raw_centers[old_idx] for _, _, _, old_idx in sort_keys])

    raw_labels = km.predict(x_all)
    canonical_labels = np.array([raw_to_canonical[int(lbl)] for lbl in raw_labels], dtype=np.int64)

    out = df.copy()
    out["regime_id"] = canonical_labels

    # Verify structural expectations across the 4 subsets
    counts_by_dataset: dict[str, dict[int, int]] = {}
    for ds_name in ("FD001", "FD002", "FD003", "FD004"):
        ds_sub = out[out["dataset"] == ds_name]
        vc = ds_sub["regime_id"].value_counts().sort_index()
        counts_by_dataset[ds_name] = {int(k): int(v) for k, v in vc.items()}

    n_fd001 = len(counts_by_dataset["FD001"])
    n_fd003 = len(counts_by_dataset["FD003"])
    n_fd002 = len(counts_by_dataset["FD002"])
    n_fd004 = len(counts_by_dataset["FD004"])
    fd001_regimes = set(counts_by_dataset["FD001"].keys())
    fd003_regimes = set(counts_by_dataset["FD003"].keys())

    if verify_structure and (n_fd001 != 1 or n_fd003 != 1 or fd001_regimes != fd003_regimes):
        raise RuntimeError(
            f"Regime structure mismatch for seed {seed}: expected FD001 and FD003 "
            f"in a single shared regime, got FD001={counts_by_dataset['FD001']}, "
            f"FD003={counts_by_dataset['FD003']}."
        )
    if verify_structure and (n_fd002 != n_regimes or n_fd004 != n_regimes):
        raise RuntimeError(
            f"Regime structure mismatch for seed {seed}: expected FD002 and FD004 "
            f"to use all {n_regimes} regimes, got FD002={n_fd002}, FD004={n_fd004}."
        )

    pairwise_dists = pdist(ordered_centers, metric="euclidean")
    min_centroid_dist = float(pairwise_dists.min())
    train_dists = np.linalg.norm(x_train - ordered_centers[canonical_labels[train_mask.to_numpy()]], axis=1)
    max_train_radius = float(train_dists.max())

    if min_centroid_dist <= 2.0 * max_train_radius:
        raise RuntimeError(
            f"Regime centroids are not well separated for seed {seed}: "
            f"min_centroid_dist={min_centroid_dist:.4f}, max_train_radius={max_train_radius:.4f}."
        )

    summary = {
        "seed": int(seed),
        "n_regimes": int(n_regimes),
        "n_train_rows": int(train_mask.sum()),
        "inertia": float(km.inertia_),
        "min_centroid_distance": min_centroid_dist,
        "max_train_within_cluster_radius": max_train_radius,
        "separation_ratio": float(min_centroid_dist / max_train_radius),
        "centroids": [
            {
                "regime_id": i,
                "op_setting_1": float(ordered_centers[i, 0]),
                "op_setting_2": float(ordered_centers[i, 1]),
                "op_setting_3": float(ordered_centers[i, 2]),
            }
            for i in range(n_regimes)
        ],
        "counts_by_dataset": counts_by_dataset,
    }
    return out, summary


def run_regimes_for_all_seeds(
    config_path: str | Path | None = None,
) -> tuple[dict[int, dict[str, Any]], pd.DataFrame]:
    """Fit and verify operating regimes across all configured expanded split seeds."""
    config = load_config(config_path)
    splits_dir = resolve_path(config, "splits_dir")
    processed_dir = resolve_path(config, "processed_dir")
    regimes_dir = processed_dir / "regimes"
    regimes_dir.mkdir(parents=True, exist_ok=True)

    reg_cfg = config["regimes"]
    n_regimes = int(reg_cfg["n_regimes"])
    n_init = int(reg_cfg.get("n_init", 20))
    seeds = [int(s) for s in config["expanded_split_seeds"]]

    df = load_unified_cmapss(config_path)
    summaries: dict[int, dict[str, Any]] = {}
    table_rows: list[dict[str, Any]] = []

    for seed in seeds:
        split = load_split(splits_dir / f"cmapss_unified_split_seed{seed}.json")
        _, summary = fit_and_assign_regimes(
            df=df,
            train_uids=split["train"],
            seed=seed,
            n_regimes=n_regimes,
            n_init=n_init,
        )
        summaries[seed] = summary
        out_path = regimes_dir / f"regimes_seed{seed}.json"
        with out_path.open("w", encoding="utf-8") as handle:
            json.dump(summary, handle, indent=2)
            handle.write("\n")

        for ds_name, rmap in summary["counts_by_dataset"].items():
            row = {"seed": seed, "dataset": ds_name}
            for r in range(n_regimes):
                row[f"regime_{r}"] = rmap.get(r, 0)
            row["total_rows"] = sum(rmap.values())
            table_rows.append(row)

    return summaries, pd.DataFrame(table_rows)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
    summaries, tbl = run_regimes_for_all_seeds()
    print("=== Cluster sizes per dataset (across seeds 0-4) ===")
    print(tbl.to_string(index=False))
    s0 = summaries[0]
    print(
        f"\nSeed 0 separation: min_centroid_dist={s0['min_centroid_distance']:.4f}, "
        f"max_train_radius={s0['max_train_within_cluster_radius']:.4f}, "
        f"ratio={s0['separation_ratio']:.1f}x, inertia={s0['inertia']:.4f}"
    )
    print("Centroids (seed 0):")
    print(pd.DataFrame(s0["centroids"]).to_string(index=False))
