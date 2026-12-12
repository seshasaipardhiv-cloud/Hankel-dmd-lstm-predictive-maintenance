"""Engine-level train/val/test splitting and nested training subsets."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Sequence

import pandas as pd

from src.data.loader import load_cmapss_file
from src.data.unified import build_unified_cmapss
from src.utils.config import load_config, resolve_path
from src.utils.seed import set_seed


def _round_half_up(value: float) -> int:
    return int(math.floor(value + 0.5))


def generate_engine_split(
    engine_ids: Sequence[int],
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = 42,
    nested_fractions: Sequence[float] = (0.25, 0.50, 0.75, 1.00),
    dataset_name: str = "FD001",
) -> dict[str, Any]:
    """Split engine IDs into disjoint train/val/test sets and nested train subsets.

    All splits happen strictly at the engine level so rows from the same engine
    never cross split boundaries. Nested subsets (25/50/75/100%) are formed as
    prefixes of a deterministic permutation of the train engines so each smaller
    subset is guaranteed to be strictly contained in all larger subsets.
    """
    unique_ids = sorted({int(eid) for eid in engine_ids})
    if len(unique_ids) != len(engine_ids):
        raise ValueError("engine_ids contains duplicate entries.")
    if not unique_ids:
        raise ValueError("engine_ids must be non-empty.")

    ratio_sum = train_ratio + val_ratio + test_ratio
    if not math.isclose(ratio_sum, 1.0, rel_tol=1e-9, abs_tol=1e-9):
        raise ValueError(f"Split ratios must sum to 1.0, got {ratio_sum}.")
    if min(train_ratio, val_ratio, test_ratio) <= 0.0:
        raise ValueError("All split ratios must be strictly positive.")

    n_total = len(unique_ids)
    n_train = _round_half_up(n_total * train_ratio)
    n_val = _round_half_up(n_total * val_ratio)
    n_test = n_total - n_train - n_val
    if min(n_train, n_val, n_test) <= 0:
        raise ValueError(
            f"Invalid split counts for {n_total} engines: "
            f"train={n_train}, val={n_val}, test={n_test}."
        )

    rng = set_seed(seed)
    permuted = [int(x) for x in rng.permutation(unique_ids)]

    train_perm = permuted[:n_train]
    val_ids = sorted(permuted[n_train : n_train + n_val])
    test_ids = sorted(permuted[n_train + n_val :])
    train_ids = sorted(train_perm)

    sorted_fracs = sorted(float(f) for f in nested_fractions)
    if any(f <= 0.0 or f > 1.0 for f in sorted_fracs):
        raise ValueError(f"Nested fractions must lie in (0, 1], got {sorted_fracs}.")

    train_subsets: dict[str, list[int]] = {}
    prev_set: set[int] = set()
    for frac in sorted_fracs:
        key = str(int(round(frac * 100)))
        count = n_train if math.isclose(frac, 1.0, abs_tol=1e-9) else max(1, _round_half_up(n_train * frac))
        subset = sorted(train_perm[:count])
        curr_set = set(subset)
        if not prev_set.issubset(curr_set):
            raise RuntimeError("Internal error: generated nested subsets are not nested.")
        prev_set = curr_set
        train_subsets[key] = subset

    return {
        "dataset": dataset_name,
        "seed": int(seed),
        "ratios": {
            "train": float(train_ratio),
            "val": float(val_ratio),
            "test": float(test_ratio),
        },
        "counts": {
            "total": n_total,
            "train": n_train,
            "val": n_val,
            "test": n_test,
            "nested": {k: len(v) for k, v in train_subsets.items()},
        },
        "train": train_ids,
        "val": val_ids,
        "test": test_ids,
        "train_subsets": train_subsets,
    }


def generate_stratified_split(
    engine_metadata: pd.DataFrame,
    stratify_cols: Sequence[str] = ("dataset", "source"),
    id_col: str = "engine_uid",
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = 0,
    nested_fractions: Sequence[float] = (0.05, 0.10, 0.25, 0.50, 0.75, 1.00),
    dataset_name: str = "CMAPSS_UNIFIED",
) -> dict[str, Any]:
    """Stratified engine-level 70/15/15 split and stratified nested train subsets.

    Each stratum (e.g., ``(dataset, source)``) is shuffled independently using
    the seeded RNG and split 70/15/15. Nested training subsets take deterministic
    prefixes within every stratum so both strict nesting (``5% ⊂ 10% ... ⊂ 100%``)
    and dataset/source stratification are preserved at every subset size.
    """
    required = {id_col, *stratify_cols}
    missing = required - set(engine_metadata.columns)
    if missing:
        raise ValueError(f"engine_metadata missing columns: {sorted(missing)}")
    if engine_metadata[id_col].duplicated().any():
        raise ValueError(f"Duplicate identifiers found in column '{id_col}'.")
    if engine_metadata.empty:
        raise ValueError("engine_metadata must be non-empty.")

    ratio_sum = train_ratio + val_ratio + test_ratio
    if not math.isclose(ratio_sum, 1.0, rel_tol=1e-9, abs_tol=1e-9):
        raise ValueError(f"Split ratios must sum to 1.0, got {ratio_sum}.")
    if min(train_ratio, val_ratio, test_ratio) <= 0.0:
        raise ValueError("All split ratios must be strictly positive.")

    sorted_fracs = sorted(float(f) for f in nested_fractions)
    if any(f <= 0.0 or f > 1.0 for f in sorted_fracs):
        raise ValueError(f"Nested fractions must lie in (0, 1], got {sorted_fracs}.")

    rng = set_seed(seed)
    train_ids_all: list[str] = []
    val_ids_all: list[str] = []
    test_ids_all: list[str] = []
    stratum_train_perms: dict[str, list[str]] = {}
    stratum_counts: dict[str, dict[str, int]] = {}

    for key_vals, grp in engine_metadata.groupby(list(stratify_cols), sort=True):
        if not isinstance(key_vals, tuple):
            key_vals = (key_vals,)
        stratum_key = "|".join(str(v) for v in key_vals)
        uids = sorted(str(x) for x in grp[id_col].tolist())
        n_s = len(uids)
        n_tr = _round_half_up(n_s * train_ratio)
        n_va = _round_half_up(n_s * val_ratio)
        n_te = n_s - n_tr - n_va
        if n_s >= 3 and min(n_tr, n_va, n_te) <= 0:
            raise ValueError(
                f"Stratum {stratum_key} ({n_s} engines) produced empty split: "
                f"train={n_tr}, val={n_va}, test={n_te}."
            )

        perm = [str(x) for x in rng.permutation(uids)]
        tr_perm = perm[:n_tr]
        va_list = perm[n_tr : n_tr + n_va]
        te_list = perm[n_tr + n_va :]

        stratum_train_perms[stratum_key] = tr_perm
        train_ids_all.extend(tr_perm)
        val_ids_all.extend(va_list)
        test_ids_all.extend(te_list)
        stratum_counts[stratum_key] = {
            "total": n_s,
            "train": len(tr_perm),
            "val": len(va_list),
            "test": len(te_list),
        }

    train_sorted = sorted(train_ids_all)
    val_sorted = sorted(val_ids_all)
    test_sorted = sorted(test_ids_all)

    train_subsets: dict[str, list[str]] = {}
    nested_stratum_counts: dict[str, dict[str, int]] = {}
    prev_set: set[str] = set()
    for frac in sorted_fracs:
        key = str(int(round(frac * 100)))
        sub_list: list[str] = []
        sub_stratum_counts: dict[str, int] = {}
        for stratum_key, tr_perm in stratum_train_perms.items():
            n_tr = len(tr_perm)
            k = n_tr if math.isclose(frac, 1.0, abs_tol=1e-9) else max(1, _round_half_up(n_tr * frac))
            chosen = tr_perm[:k]
            sub_list.extend(chosen)
            sub_stratum_counts[stratum_key] = len(chosen)

        sub_sorted = sorted(sub_list)
        curr_set = set(sub_sorted)
        if not prev_set.issubset(curr_set):
            raise RuntimeError("Internal error: stratified subsets are not strictly nested.")
        prev_set = curr_set
        train_subsets[key] = sub_sorted
        nested_stratum_counts[key] = sub_stratum_counts

    return {
        "dataset": dataset_name,
        "seed": int(seed),
        "stratify_by": list(stratify_cols),
        "ratios": {
            "train": float(train_ratio),
            "val": float(val_ratio),
            "test": float(test_ratio),
        },
        "counts": {
            "total": len(engine_metadata),
            "train": len(train_sorted),
            "val": len(val_sorted),
            "test": len(test_sorted),
            "by_stratum": stratum_counts,
            "nested": {k: len(v) for k, v in train_subsets.items()},
            "nested_by_stratum": nested_stratum_counts,
        },
        "train": train_sorted,
        "val": val_sorted,
        "test": test_sorted,
        "train_subsets": train_subsets,
    }


def save_split(split_data: dict[str, Any], output_path: str | Path) -> Path:
    """Persist an engine split dictionary to formatted JSON."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(split_data, handle, indent=2)
        handle.write("\n")
    return path


def load_split(split_path: str | Path) -> dict[str, Any]:
    """Load a persisted engine split JSON file."""
    path = Path(split_path)
    if not path.exists():
        raise FileNotFoundError(f"Split file not found: {path}")
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def generate_splits_from_config(
    config_path: str | Path | None = None,
    seeds: Sequence[int] | None = None,
) -> list[Path]:
    """Generate Stage 1 engine-level splits on FD001 training engines."""
    config = load_config(config_path)
    raw_dir = resolve_path(config, "raw_dir")
    splits_dir = resolve_path(config, "splits_dir")
    ds_cfg = config["dataset"]
    split_cfg = config["splits"]

    train_df = load_cmapss_file(
        raw_dir / ds_cfg["train_file"],
        expected_num_engines=int(ds_cfg["expected_train_engines"]),
        dataset_label=f"{ds_cfg['name']}_train",
    )
    engine_ids = sorted(int(x) for x in train_df["engine_id"].unique().tolist())

    seed_list = list(seeds) if seeds is not None else [int(s) for s in config["split_seeds"]]
    ds_prefix = str(ds_cfg["name"]).lower()
    saved_paths: list[Path] = []
    for seed in seed_list:
        split_data = generate_engine_split(
            engine_ids=engine_ids,
            train_ratio=float(split_cfg["train_ratio"]),
            val_ratio=float(split_cfg["val_ratio"]),
            test_ratio=float(split_cfg["test_ratio"]),
            seed=int(seed),
            nested_fractions=[float(f) for f in split_cfg["nested_fractions"]],
            dataset_name=str(ds_cfg["name"]),
        )
        out_path = splits_dir / f"{ds_prefix}_split_seed{int(seed)}.json"
        saved_paths.append(save_split(split_data, out_path))
    return saved_paths


def generate_expanded_splits_from_config(
    config_path: str | Path | None = None,
    seeds: Sequence[int] | None = None,
    unified_df: pd.DataFrame | None = None,
) -> dict[str, list[Path]]:
    """Generate stratified unified and per-dataset splits for Stage 1B seeds 0-4."""
    config = load_config(config_path)
    splits_dir = resolve_path(config, "splits_dir")
    split_cfg = config["splits"]

    df = unified_df if unified_df is not None else build_unified_cmapss(config_path=config_path, save=True)
    engine_meta = (
        df[["engine_uid", "dataset", "source"]]
        .drop_duplicates()
        .sort_values(["dataset", "source", "engine_uid"])
        .reset_index(drop=True)
    )

    seed_list = list(seeds) if seeds is not None else [int(s) for s in config["expanded_split_seeds"]]
    nested_fracs = [float(f) for f in split_cfg["expanded_nested_fractions"]]
    train_r = float(split_cfg["train_ratio"])
    val_r = float(split_cfg["val_ratio"])
    test_r = float(split_cfg["test_ratio"])

    saved: dict[str, list[Path]] = {"unified": [], "per_dataset": []}
    for seed in seed_list:
        unified_split = generate_stratified_split(
            engine_metadata=engine_meta,
            stratify_cols=("dataset", "source"),
            id_col="engine_uid",
            train_ratio=train_r,
            val_ratio=val_r,
            test_ratio=test_r,
            seed=int(seed),
            nested_fractions=nested_fracs,
            dataset_name="CMAPSS_UNIFIED",
        )
        u_path = splits_dir / f"cmapss_unified_split_seed{int(seed)}.json"
        saved["unified"].append(save_split(unified_split, u_path))

        for ds_name in ("FD001", "FD002", "FD003", "FD004"):
            ds_meta = engine_meta[engine_meta["dataset"] == ds_name].reset_index(drop=True)
            ds_split = generate_stratified_split(
                engine_metadata=ds_meta,
                stratify_cols=("source",),
                id_col="engine_uid",
                train_ratio=train_r,
                val_ratio=val_r,
                test_ratio=test_r,
                seed=int(seed),
                nested_fractions=nested_fracs,
                dataset_name=ds_name,
            )
            ds_path = splits_dir / f"{ds_name.lower()}_split_seed{int(seed)}.json"
            saved["per_dataset"].append(save_split(ds_split, ds_path))

    return saved


def summarize_expanded_splits(
    split_paths: Sequence[Path],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Produce engines-per-(dataset, source, split, seed) and nested-count tables."""
    split_rows: list[dict[str, Any]] = []
    nested_rows: list[dict[str, Any]] = []

    for path in split_paths:
        data = load_split(path)
        seed = int(data["seed"])
        for stratum, cnt in data["counts"]["by_stratum"].items():
            dataset, source = stratum.split("|", maxsplit=1)
            split_rows.append(
                {
                    "seed": seed,
                    "dataset": dataset,
                    "source": source,
                    "train": int(cnt["train"]),
                    "val": int(cnt["val"]),
                    "test": int(cnt["test"]),
                    "total": int(cnt["total"]),
                }
            )
        for pct, stratum_map in data["counts"]["nested_by_stratum"].items():
            ds_totals: dict[str, int] = {}
            for stratum, cnt in stratum_map.items():
                dataset, _ = stratum.split("|", maxsplit=1)
                ds_totals[dataset] = ds_totals.get(dataset, 0) + int(cnt)
            nested_rows.append(
                {
                    "seed": seed,
                    "subset_pct": int(pct),
                    **{ds: ds_totals.get(ds, 0) for ds in ("FD001", "FD002", "FD003", "FD004")},
                    "total_train_engines": sum(ds_totals.values()),
                }
            )

    return pd.DataFrame(split_rows), pd.DataFrame(nested_rows)


if __name__ == "__main__":
    stage1_paths = generate_splits_from_config()
    for p in stage1_paths:
        print(f"Saved Stage 1 split: {p}")

    expanded = generate_expanded_splits_from_config()
    split_tbl, nested_tbl = summarize_expanded_splits(expanded["unified"])
    print("\n=== Engines per (seed, dataset, source, split) ===")
    print(split_tbl.to_string(index=False))
    print("\n=== Nested training subset counts (seed 0 representative; identical counts across seeds 0-4) ===")
    print(nested_tbl[nested_tbl["seed"] == 0].to_string(index=False))
