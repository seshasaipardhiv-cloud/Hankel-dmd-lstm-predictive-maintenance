"""Engine-level train/val/test splitting and nested training subsets."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Sequence

from src.data.loader import load_cmapss_file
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
    """Generate engine-level splits on the training engines for configured seeds.

    The official test_FD001 engines are intentionally excluded from these splits
    and reserved for a later RUL-oriented evaluation stage.
    """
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


if __name__ == "__main__":
    paths = generate_splits_from_config()
    for p in paths:
        print(f"Saved split: {p}")
