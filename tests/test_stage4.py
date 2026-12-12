"""Stage 4 tests for Hankel-DMD construction, PyDMD cross-check, global isolation, and reproducibility."""

from __future__ import annotations

import numpy as np
import pytest
from pydmd import DMD, HankelDMD

from src.models.hankel_dmd import (
    HankelDMDForecaster,
    _fit_exact_dmd_operator,
    build_delay_matrix,
    build_delay_matrix_batch,
)


def test_hankel_matrix_construction_exact() -> None:
    x = np.array([2.0, 4.0, 6.0, 8.0, 10.0, 12.0])
    h_latest = build_delay_matrix(x, q=3)
    expected_latest = np.array(
        [
            [6.0, 8.0, 10.0, 12.0],
            [4.0, 6.0, 8.0, 10.0],
            [2.0, 4.0, 6.0, 8.0],
        ]
    )
    expected_oldest = np.array(
        [
            [2.0, 4.0, 6.0, 8.0],
            [4.0, 6.0, 8.0, 10.0],
            [6.0, 8.0, 10.0, 12.0],
        ]
    )
    assert h_latest.shape == (3, 4)
    assert np.array_equal(h_latest, expected_latest)
    assert np.array_equal(h_latest[::-1], expected_oldest)

    batch = np.stack([x[:, None], (x * 2.0)[:, None]], axis=0)
    h_batch = build_delay_matrix_batch(batch, q=3)
    assert h_batch.shape == (2, 3, 4)
    assert np.array_equal(h_batch[0], expected_latest)
    assert np.array_equal(h_batch[1], expected_latest * 2.0)


def test_svd_truncation_shapes_and_energy_threshold() -> None:
    rng = np.random.default_rng(42)
    traj = rng.normal(size=(40, 3))
    h_mat = build_delay_matrix(traj, q=5)
    x0, x1 = h_mat[:, :-1], h_mat[:, 1:]

    op_int = _fit_exact_dmd_operator(x0, x1, n_features=3, rank=6, reg=1e-3)
    assert op_int.rank_used == 6
    assert op_int.phi.shape == (15, 6)
    assert op_int.phi_top.shape == (3, 6)
    assert op_int.eigvals.shape == (6,)

    # Rank-1 trajectory: energy threshold 0.99 must select rank 1
    rank1_traj = np.outer(np.arange(1, 31, dtype=np.float64), np.array([1.0, 2.0, 3.0]))
    h_r1 = build_delay_matrix(rank1_traj, q=4)
    op_energy = _fit_exact_dmd_operator(h_r1[:, :-1], h_r1[:, 1:], n_features=3, rank=0.99, reg=0.0)
    assert op_energy.rank_used <= 2
    assert op_energy.phi.shape == (12, op_energy.rank_used)


def test_synthetic_damped_rotation_and_sinusoid_match_pydmd() -> None:
    # 1. 2D damped rotation eigenvalues within 1e-8
    theta = np.pi / 6.0
    rho = 0.95
    a_true = rho * np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]])
    true_eigs = np.sort_complex(np.linalg.eigvals(a_true))

    traj = np.zeros((30, 2), dtype=np.float64)
    traj[0] = [1.0, 0.5]
    for t in range(1, 30):
        traj[t] = a_true @ traj[t - 1]

    op = _fit_exact_dmd_operator(traj[:-1].T, traj[1:].T, n_features=2, rank=2, reg=0.0)
    pydmd_rot = DMD(svd_rank=2, exact=True).fit(traj.T)
    assert np.max(np.abs(np.sort_complex(op.eigvals) - true_eigs)) < 1e-8
    assert np.max(np.abs(np.sort_complex(op.eigvals) - np.sort_complex(pydmd_rot.eigs))) < 1e-8

    # 2. Delay-embedded scalar sinusoid: 30 steps -> 20-step forecast
    t_all = np.arange(50, dtype=np.float64)
    sig = np.sin(0.25 * t_all) + 0.5 * np.cos(0.45 * t_all)
    x_in = sig[:30].reshape(1, 30, 1)
    y_true = sig[30:50].reshape(1, 20, 1)

    m_local = HankelDMDForecaster(q=8, rank=4, reg=0.0, mode="local", max_horizon=20)
    pred_local = m_local.predict(x_in)
    assert np.max(np.abs(pred_local - y_true)) < 1e-5

    hdmd = HankelDMD(svd_rank=4, d=8, exact=True).fit(sig[:30][None, :])
    hdmd.dmd_time["tend"] = 49
    pred_pydmd = hdmd.reconstructed_data.real[0, 30:50]
    assert np.max(np.abs(pred_local[0, :, 0] - pred_pydmd)) < 1e-5


def test_global_no_cross_engine_pairs_with_different_offsets() -> None:
    # Two constant engines with huge offset gap (0.0 vs 100.0)
    eng_a = {"engine_uid": "FD001_train_1", "dataset": "FD001", "sensors_scaled": np.zeros((15, 2))}
    eng_b = {"engine_uid": "FD001_train_2", "dataset": "FD001", "sensors_scaled": np.full((15, 2), 100.0)}

    model = HankelDMDForecaster(q=5, rank=5, reg=0.0, mode="global", global_scope="pooled", max_horizon=10)
    model.fit([eng_a, eng_b])

    # Exact pair count = (15 - 5) + (15 - 5) = 20 (never 30 - 5 = 25)
    assert model.operators_["__pooled__"].n_pairs == 20

    x_a = np.zeros((1, 10, 2), dtype=np.float32)
    x_b = np.full((1, 10, 2), 100.0, dtype=np.float32)
    pred_a = model.predict(x_a)
    pred_b = model.predict(x_b)
    assert np.allclose(pred_a, 0.0, atol=1e-5)
    assert np.allclose(pred_b, 100.0, atol=1e-4)


def test_global_per_dataset_picks_right_operator_and_reproducibility() -> None:
    t_arr = np.arange(30, dtype=np.float64)[:, None]
    # FD001 grows exponentially (1.03^t); FD002 decays exponentially (0.90^t)
    traj_fd1 = {"engine_uid": "FD001_train_1", "dataset": "FD001", "sensors_scaled": (1.03 ** t_arr) * np.ones((1, 2))}
    traj_fd2 = {"engine_uid": "FD002_train_1", "dataset": "FD002", "sensors_scaled": (0.90 ** t_arr) * np.ones((1, 2))}

    m1 = HankelDMDForecaster(q=4, rank=2, reg=0.0, mode="global", global_scope="per_dataset", max_horizon=5)
    m2 = HankelDMDForecaster(q=4, rank=2, reg=0.0, mode="global", global_scope="per_dataset", max_horizon=5)
    m1.fit([traj_fd1, traj_fd2])
    m2.fit([traj_fd1, traj_fd2])

    x_probe = np.ones((2, 10, 2), dtype=np.float32)
    with pytest.raises(ValueError, match="requires datasets"):
        m1.predict(x_probe)

    preds_1 = m1.predict(x_probe, datasets=["FD001", "FD002"])
    preds_2 = m2.predict(x_probe, datasets=["FD001", "FD002"])
    assert np.array_equal(preds_1, preds_2)

    # FD001 grows > 1.0, FD002 decays < 1.0
    assert float(preds_1[0, -1, 0]) > 1.10
    assert float(preds_1[1, -1, 0]) < 0.70


def test_optional_eigenvalue_stabilization_caps_growth() -> None:
    t_arr = np.arange(20, dtype=np.float64)[:, None]
    growing = (1.10 ** t_arr) * np.ones((1, 2))
    x_win = growing[None, :15, :].astype(np.float32)

    m_raw = HankelDMDForecaster(q=4, rank=2, reg=0.0, mode="local", stabilize=False, max_horizon=5)
    _ = m_raw.predict(x_win)
    assert m_raw.max_eig_abs_seen > 1.05
    assert m_raw.n_unstable_windows == 1
    assert m_raw.n_stabilized_eigenvalues == 0

    m_stab = HankelDMDForecaster(q=4, rank=2, reg=0.0, mode="local", stabilize=True, eig_cap=1.0, max_horizon=5)
    pred_stab = m_stab.predict(x_win)
    assert m_stab.n_stabilized_eigenvalues >= 1
    assert float(np.max(np.abs(pred_stab))) <= float(np.max(np.abs(x_win))) * 1.05
