"""Stage 1B tests for unified C-MAPSS, truncated trajectories, stratified splits, and N-CMAPSS guardrails."""

from __future__ import annotations

import pytest

from src.data.loader import load_rul_file
from src.data.ncmapss import (
    NCMAPSS_HEALTH_PARAMETERS,
    NCMAPSS_VIRTUAL_SENSORS,
    assert_no_forbidden_features,
    get_ncmapss_model_input_columns,
)
from src.data.splits import load_split
from src.data.unified import build_unified_cmapss, count_usable_windows, load_unified_cmapss
from src.utils.config import load_config, resolve_path


def test_unified_engine_counts_and_uid_uniqueness() -> None:
    df = load_unified_cmapss()

    counts = (
        df.groupby(["dataset", "source"])["engine_uid"]
        .nunique()
        .to_dict()
    )
    assert counts == {
        ("FD001", "test_truncated"): 100,
        ("FD001", "train_full"): 100,
        ("FD002", "test_truncated"): 259,
        ("FD002", "train_full"): 260,
        ("FD003", "test_truncated"): 100,
        ("FD003", "train_full"): 100,
        ("FD004", "test_truncated"): 248,
        ("FD004", "train_full"): 249,
    }
    assert df["engine_uid"].nunique() == 1416
    assert len(df) == 265256

    # Every engine_uid maps to a single (dataset, source)
    uid_meta = df.groupby("engine_uid")[["dataset", "source"]].nunique()
    assert (uid_meta["dataset"] == 1).all()
    assert (uid_meta["source"] == 1).all()


def test_use_truncated_flag_false_restores_train_full_only() -> None:
    df_full_only = build_unified_cmapss(save=False, use_truncated_override=False)
    assert set(df_full_only["source"].unique()) == {"train_full"}
    assert df_full_only["engine_uid"].nunique() == 709
    assert len(df_full_only) == 160359


def test_truncated_engines_hand_checked_life_total_and_fraction() -> None:
    cfg = load_config()
    raw_dir = resolve_path(cfg, "raw_dir")
    df = load_unified_cmapss()

    trunc = df[df["source"] == "test_truncated"]
    assert trunc["observed"].all()
    assert (trunc["life_fraction"] > 0.0).all()
    assert (trunc["life_fraction"] <= 1.0).all()

    hand_checks = [
        ("FD001", 1, 31, 112),
        ("FD001", 25, 48, 145),
        ("FD002", 1, 258, 18),
        ("FD002", 100, 149, 14),
        ("FD003", 1, 233, 44),
        ("FD004", 1, 230, 22),
    ]
    for ds, eid, exp_last_obs, exp_rul in hand_checks:
        rul_s = load_rul_file(raw_dir / cfg["data"]["subsets"][ds]["rul_file"])
        assert int(rul_s[eid]) == exp_rul

        uid = f"{ds}_test_{eid}"
        sub = df[df["engine_uid"] == uid].sort_values("cycle")
        assert int(sub["cycle"].max()) == exp_last_obs
        assert int(sub["life_total"].iloc[0]) == exp_last_obs + exp_rul
        assert sub["life_fraction"].iloc[-1] == pytest.approx(
            exp_last_obs / (exp_last_obs + exp_rul), rel=1e-12
        )
        assert count_usable_windows(sub, window_len=30, horizon=20) == max(
            0, exp_last_obs - 50 + 1
        )


def test_expanded_splits_disjoint_stratified_and_nested() -> None:
    cfg = load_config()
    splits_dir = resolve_path(cfg, "splits_dir")
    df = load_unified_cmapss()
    all_uids = set(df["engine_uid"].unique())
    uid_to_stratum = (
        df[["engine_uid", "dataset", "source"]]
        .drop_duplicates()
        .set_index("engine_uid")
    )

    for seed in cfg["expanded_split_seeds"]:
        split = load_split(splits_dir / f"cmapss_unified_split_seed{seed}.json")
        tr, va, te = set(split["train"]), set(split["val"]), set(split["test"])

        assert tr.isdisjoint(va)
        assert tr.isdisjoint(te)
        assert va.isdisjoint(te)
        assert tr | va | te == all_uids

        # Stratification: every (dataset, source) present in expected 70/15/15 proportions
        for (ds, src), grp in uid_to_stratum.groupby(["dataset", "source"]):
            stratum_uids = set(grp.index)
            n_s = len(stratum_uids)
            assert len(tr & stratum_uids) > 0
            assert len(va & stratum_uids) > 0
            assert len(te & stratum_uids) > 0
            assert abs(len(tr & stratum_uids) / n_s - 0.70) < 0.02
            assert abs(len(va & stratum_uids) / n_s - 0.15) < 0.02
            assert abs(len(te & stratum_uids) / n_s - 0.15) < 0.02

        # Nested subsets strictly nested 5 -> 10 -> 25 -> 50 -> 75 -> 100
        pcts = ["5", "10", "25", "50", "75", "100"]
        subs = split["train_subsets"]
        assert list(subs.keys()) == pcts
        for i in range(len(pcts) - 1):
            assert set(subs[pcts[i]]).issubset(set(subs[pcts[i + 1]]))
        assert set(subs["100"]) == tr

        # Per-dataset splits also disjoint & covering
        for ds in ("FD001", "FD002", "FD003", "FD004"):
            ds_split = load_split(splits_dir / f"{ds.lower()}_split_seed{seed}.json")
            ds_tr = set(ds_split["train"])
            ds_va = set(ds_split["val"])
            ds_te = set(ds_split["test"])
            ds_expected = set(uid_to_stratum[uid_to_stratum["dataset"] == ds].index)
            assert ds_tr.isdisjoint(ds_va) and ds_tr.isdisjoint(ds_te) and ds_va.isdisjoint(ds_te)
            assert ds_tr | ds_va | ds_te == ds_expected


def test_ncmapss_feature_list_excludes_virtual_and_theta() -> None:
    agg_cols = get_ncmapss_model_input_columns(aggregated=True)
    raw_cols = get_ncmapss_model_input_columns(aggregated=False)

    forbidden = set(NCMAPSS_VIRTUAL_SENSORS) | set(NCMAPSS_HEALTH_PARAMETERS)
    for col in (*agg_cols, *raw_cols):
        base = col.removesuffix("_mean").removesuffix("_std")
        assert col not in forbidden
        assert base not in forbidden

    with pytest.raises(ValueError, match="Forbidden N-CMAPSS"):
        assert_no_forbidden_features(["T24_mean", "T40_mean"])
    with pytest.raises(ValueError, match="Forbidden N-CMAPSS"):
        assert_no_forbidden_features(["Wf_std", "HPC_eff_mod"])
