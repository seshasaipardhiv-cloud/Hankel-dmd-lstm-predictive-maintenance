"""Unit and integration tests for engine-level C-MAPSS data splits."""

from __future__ import annotations

import pytest

from src.data.splits import (
    generate_engine_split,
    generate_splits_from_config,
    load_split,
)
from src.utils.config import load_config, resolve_path


def test_split_disjoint_and_complete() -> None:
    engine_ids = list(range(1, 101))
    split = generate_engine_split(engine_ids=engine_ids, seed=42)

    train_set = set(split["train"])
    val_set = set(split["val"])
    test_set = set(split["test"])

    assert len(split["train"]) == 70
    assert len(split["val"]) == 15
    assert len(split["test"]) == 15

    # Pairwise disjoint
    assert train_set.isdisjoint(val_set)
    assert train_set.isdisjoint(test_set)
    assert val_set.isdisjoint(test_set)

    # Full coverage of all 100 training engines
    assert train_set | val_set | test_set == set(engine_ids)


def test_split_reproducibility_and_seed_variation() -> None:
    engine_ids = list(range(1, 101))
    split_a = generate_engine_split(engine_ids=engine_ids, seed=42)
    split_b = generate_engine_split(engine_ids=list(reversed(engine_ids)), seed=42)
    split_other = generate_engine_split(engine_ids=engine_ids, seed=101)

    assert split_a == split_b
    assert split_a["train"] != split_other["train"]


def test_nested_training_subsets_are_strictly_nested() -> None:
    engine_ids = list(range(1, 101))
    split = generate_engine_split(
        engine_ids=engine_ids,
        seed=42,
        nested_fractions=(0.25, 0.50, 0.75, 1.00),
    )

    subsets = split["train_subsets"]
    assert list(subsets.keys()) == ["25", "50", "75", "100"]

    s25 = set(subsets["25"])
    s50 = set(subsets["50"])
    s75 = set(subsets["75"])
    s100 = set(subsets["100"])

    assert len(s25) == 18
    assert len(s50) == 35
    assert len(s75) == 53
    assert len(s100) == 70

    assert s25.issubset(s50)
    assert s50.issubset(s75)
    assert s75.issubset(s100)
    assert s100 == set(split["train"])


def test_invalid_split_ratios_raise() -> None:
    with pytest.raises(ValueError, match="sum to 1.0"):
        generate_engine_split(list(range(1, 101)), train_ratio=0.7, val_ratio=0.2, test_ratio=0.2)


def test_persisted_config_splits_match_spec() -> None:
    config = load_config()
    splits_dir = resolve_path(config, "splits_dir")
    seeds = [int(s) for s in config["split_seeds"]]
    assert len(seeds) >= 5

    # Generate if not already present, or re-verify generated files on disk
    saved_paths = generate_splits_from_config()
    assert len(saved_paths) == len(seeds)

    for seed in seeds:
        path = splits_dir / f"fd001_split_seed{seed}.json"
        assert path.exists()
        loaded = load_split(path)

        train_set = set(loaded["train"])
        val_set = set(loaded["val"])
        test_set = set(loaded["test"])

        assert len(train_set) == 70
        assert len(val_set) == 15
        assert len(test_set) == 15
        assert train_set.isdisjoint(val_set)
        assert train_set.isdisjoint(test_set)
        assert val_set.isdisjoint(test_set)
        assert train_set | val_set | test_set == set(range(1, 101))

        subs = loaded["train_subsets"]
        assert set(subs["25"]).issubset(set(subs["50"]))
        assert set(subs["50"]).issubset(set(subs["75"]))
        assert set(subs["75"]).issubset(set(subs["100"]))
        assert set(subs["100"]) == train_set
