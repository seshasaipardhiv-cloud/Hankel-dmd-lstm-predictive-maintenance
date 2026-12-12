"""Hankel Dynamic Mode Decomposition (Hankel-DMD) forecaster in pure NumPy."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any, Iterable, Sequence

import numpy as np

from src.models.base import Forecaster

LOGGER = logging.getLogger("hankel_vs_lstm")


def build_delay_matrix(trajectory: np.ndarray, q: int) -> np.ndarray:
    """Build delay-embedded state matrix with latest-first stacking order.

    For a trajectory ``X`` of shape ``(T, F)`` (or 1D ``(T,)``) and delay
    depth ``q >= 1``, forms ``m = T - q + 1`` delay columns::

        z_t = [x_t; x_{t-1}; ...; x_{t-q+1}] in R^{q*F}

    so the first ``F`` rows correspond to the current time ``t`` and subsequent
    blocks correspond to lags ``1 .. q-1``. Returns shape ``(q * F, m)``.
    """
    arr = np.asarray(trajectory, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr[:, None]
    if arr.ndim != 2:
        raise ValueError(f"Expected 1D or 2D trajectory, got shape {arr.shape}.")
    t_len, n_feat = arr.shape
    if q < 1 or q > t_len:
        raise ValueError(f"Delay depth q={q} must lie in [1, {t_len}].")

    m = t_len - q + 1
    # Build (q, F, m) then reshape to (q * F, m) so block 0 is current time t
    blocks = np.stack([arr[q - 1 - lag : q - 1 - lag + m].T for lag in range(q)], axis=0)
    return blocks.reshape(q * n_feat, m)


def build_delay_matrix_batch(windows: np.ndarray, q: int) -> np.ndarray:
    """Vectorized delay-embedding for a batch of windows ``(N, T, F)``.

    Returns shape ``(N, q * F, m)`` where ``m = T - q + 1`` and block 0 of the
    state dimension holds current time ``t``.
    """
    arr = np.asarray(windows, dtype=np.float64)
    if arr.ndim != 3:
        raise ValueError(f"Expected 3D windows (N, T, F), got shape {arr.shape}.")
    n_win, t_len, n_feat = arr.shape
    if q < 1 or q > t_len:
        raise ValueError(f"Delay depth q={q} must lie in [1, {t_len}].")

    m = t_len - q + 1
    # Stack lags along axis 1: (N, q, F, m) -> (N, q*F, m)
    blocks = np.stack(
        [np.swapaxes(arr[:, q - 1 - lag : q - 1 - lag + m, :], 1, 2) for lag in range(q)],
        axis=1,
    )
    return blocks.reshape(n_win, q * n_feat, m)


def _select_rank(singular_values: np.ndarray, rank: int | float) -> int:
    """Resolve integer rank or cumulative squared-energy threshold ``(0, 1]``."""
    s = np.asarray(singular_values, dtype=np.float64)
    max_rank = len(s)
    if max_rank == 0:
        return 0
    if isinstance(rank, (int, np.integer)):
        if int(rank) < 1:
            raise ValueError(f"Integer rank must be >= 1, got {rank}.")
        return min(int(rank), max_rank)

    thresh = float(rank)
    if not (0.0 < thresh <= 1.0):
        raise ValueError(f"Float energy rank threshold must lie in (0, 1], got {rank}.")
    energy = s ** 2
    total = float(energy.sum())
    if total <= 0.0:
        return 1
    cum_ratio = np.cumsum(energy) / total
    idx = int(np.searchsorted(cum_ratio, thresh, side="left"))
    return min(idx + 1, max_rank)


@dataclass
class _DMDOperator:
    """Fitted global Exact DMD operator and diagnostic metadata."""

    phi: np.ndarray          # (D, r) complex128
    phi_top: np.ndarray      # (F, r) complex128 (current-time block)
    phi_pinv: np.ndarray     # (r, D) complex128
    eigvals: np.ndarray      # (r,) complex128
    rank_used: int
    n_pairs: int
    max_eig_abs_raw: float
    stabilized_count: int


def _fit_exact_dmd_from_svd(
    u: np.ndarray,
    s: np.ndarray,
    x1_v: np.ndarray,
    n_pairs: int,
    n_features: int,
    rank: int | float,
    reg: float = 0.0,
    stabilize: bool = False,
    eig_cap: float = 1.0,
) -> _DMDOperator:
    """Fit Exact DMD operator from precomputed ``(U, s, X1 @ V)``."""
    r = _select_rank(s, rank)
    if reg == 0.0 and len(s) > 0:
        tol = max(1e-12, 1e-11 * float(s[0]))
        eff_r = int((s[:r] > tol).sum())
        r = max(1, eff_r)

    u_r = u[:, :r]
    s_r = s[:r]
    x1_v_r = x1_v[:, :r]

    if float(reg) > 0.0:
        s_inv = s_r / (s_r ** 2 + float(reg))
    else:
        s_inv = np.where(s_r > 1e-12, 1.0 / np.maximum(s_r, 1e-12), 0.0)

    x1_v_sinv = x1_v_r * s_inv[None, :]
    a_tilde = u_r.T @ x1_v_sinv
    eigvals, w = np.linalg.eig(a_tilde)
    phi = x1_v_sinv @ w

    abs_eigs = np.abs(eigvals)
    max_eig_raw = float(abs_eigs.max()) if abs_eigs.size else 0.0
    stabilized_count = 0
    if stabilize and eigvals.size > 0:
        over = abs_eigs > float(eig_cap)
        stabilized_count = int(over.sum())
        if stabilized_count > 0:
            eigvals = np.where(over, eigvals * (float(eig_cap) / np.maximum(abs_eigs, 1e-12)), eigvals)

    phi_pinv = np.linalg.pinv(phi, rcond=1e-10)
    return _DMDOperator(
        phi=phi,
        phi_top=phi[:n_features, :],
        phi_pinv=phi_pinv,
        eigvals=eigvals,
        rank_used=r,
        n_pairs=n_pairs,
        max_eig_abs_raw=max_eig_raw,
        stabilized_count=stabilized_count,
    )


def _decompose_snapshot_pairs(
    x0: np.ndarray,
    x1: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute ``(U, s, X1 @ V)`` via exact SVD or fast Gram-eigh on wide matrices."""
    d_dim, m_pairs = x0.shape
    if m_pairs > 20 * d_dim and d_dim <= 1000:
        g0 = x0 @ x0.T
        evals, u_raw = np.linalg.eigh(g0)
        idx = np.argsort(evals)[::-1]
        evals = np.maximum(evals[idx], 0.0)
        u = u_raw[:, idx]
        s = np.sqrt(evals)
        if len(s) > 0 and s[0] > 0.0 and (s[-1] > 1e-6 * s[0]):
            g1 = x1 @ x0.T
            s_inv = 1.0 / s
            x1_v = (g1 @ u) * s_inv[None, :]
            return u, s, x1_v

    u, s, vt = np.linalg.svd(x0, full_matrices=False)
    x1_v = x1 @ vt.T
    return u, s, x1_v


def _fit_exact_dmd_operator(
    x0: np.ndarray,
    x1: np.ndarray,
    n_features: int,
    rank: int | float,
    reg: float = 0.0,
    stabilize: bool = False,
    eig_cap: float = 1.0,
) -> _DMDOperator:
    """Fit Exact DMD operator from snapshot pairs ``(X0, X1)`` of shape ``(D, M)``."""
    _, m_pairs = x0.shape
    if m_pairs < 2:
        raise ValueError(f"Need at least 2 snapshot pairs for DMD, got {m_pairs}.")

    u, s, x1_v = _decompose_snapshot_pairs(x0, x1)
    return _fit_exact_dmd_from_svd(
        u=u,
        s=s,
        x1_v=x1_v,
        n_pairs=m_pairs,
        n_features=n_features,
        rank=rank,
        reg=reg,
        stabilize=stabilize,
        eig_cap=eig_cap,
    )


def build_global_svd_cache(
    train_trajectories: Iterable[dict[str, Any]],
    q: int,
    global_scope: str = "pooled",
    n_target_features: int | None = None,
) -> tuple[dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, int]], int]:
    """Precompute global SVD ``(U, s, X1 @ V, n_pairs)`` per scope key for fast grid search."""
    x0_by_key: dict[str, list[np.ndarray]] = {}
    x1_by_key: dict[str, list[np.ndarray]] = {}
    n_feat = n_target_features

    for item in train_trajectories:
        arr = np.asarray(item["sensors_scaled"], dtype=np.float64)
        if n_feat is None:
            n_feat = arr.shape[1]
        arr = arr[:, :n_feat]
        if arr.shape[0] < q + 1:
            continue
        h_mat = build_delay_matrix(arr, q)
        key = str(item["dataset"]) if global_scope == "per_dataset" else "__pooled__"
        x0_by_key.setdefault(key, []).append(h_mat[:, :-1])
        x1_by_key.setdefault(key, []).append(h_mat[:, 1:])

    if not x0_by_key or n_feat is None:
        raise ValueError("No valid snapshot pairs found for global SVD cache.")

    cache: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, int]] = {}
    for key in sorted(x0_by_key.keys()):
        x0_all = np.concatenate(x0_by_key[key], axis=1)
        x1_all = np.concatenate(x1_by_key[key], axis=1)
        u, s, x1_v = _decompose_snapshot_pairs(x0_all, x1_all)
        cache[key] = (u, s, x1_v, int(x0_all.shape[1]))
    return cache, int(n_feat)


class HankelDMDForecaster(Forecaster):
    """Hankel-DMD multivariate forecaster supporting ``local`` and ``global`` modes.

    Delay stacking convention:
        For delay depth ``q``, the delay state at cycle ``t`` is stacked latest-first
        as ``z_t = [x_t; x_{t-1}; ...; x_{t-q+1}] in R^{q*F}``. Consequently,
        forecasting from propagated states reads the first ``F`` rows (the
        current-time block).

    Modes:
        - ``mode='local'``: Fits an independent Exact DMD model on each input
          window's ``m = W - q + 1`` delay states (requiring ``m >= 3``) and
          propagates from the final delay state ``z_m``. ``fit()`` is a no-op.
        - ``mode='global'``: Pools consecutive delay snapshot pairs ``(z_t, z_{t+1})``
          from TRAIN-split engines only (never crossing engine boundaries).
          ``global_scope='pooled'`` fits a single operator across all datasets;
          ``global_scope='per_dataset'`` fits one operator per ``FD001..FD004``
          (which assumes dataset identity is known at inference time).
    """

    def __init__(
        self,
        q: int = 10,
        rank: int | float = 10,
        reg: float = 1e-4,
        mode: str = "local",
        global_scope: str = "pooled",
        max_horizon: int = 20,
        stabilize: bool = False,
        eig_cap: float = 1.0,
        n_target_features: int | None = None,
        imag_tol: float = 1e-4,
    ) -> None:
        if mode not in {"local", "global"}:
            raise ValueError(f"mode must be 'local' or 'global', got {mode!r}.")
        if global_scope not in {"pooled", "per_dataset"}:
            raise ValueError(
                f"global_scope must be 'pooled' or 'per_dataset', got {global_scope!r}."
            )
        if int(q) < 1:
            raise ValueError(f"Delay depth q must be >= 1, got {q}.")
        if float(reg) < 0.0:
            raise ValueError(f"Regularization reg must be >= 0, got {reg}.")

        super().__init__(
            name=f"hankel_dmd_{mode}" if mode == "local" else f"hankel_dmd_global_{global_scope}",
            params={
                "q": int(q),
                "rank": rank,
                "reg": float(reg),
                "mode": mode,
                "global_scope": global_scope if mode == "global" else None,
                "max_horizon": int(max_horizon),
                "stabilize": bool(stabilize),
                "eig_cap": float(eig_cap),
                "n_target_features": n_target_features,
            },
        )
        self.q = int(q)
        self.rank = rank
        self.reg = float(reg)
        self.mode = mode
        self.global_scope = global_scope
        self.max_horizon = int(max_horizon)
        self.stabilize = bool(stabilize)
        self.eig_cap = float(eig_cap)
        self.n_target_features = n_target_features
        self.imag_tol = float(imag_tol)

        self.requires_dataset_ids: bool = (self.mode == "global" and self.global_scope == "per_dataset")
        self.operators_: dict[str, _DMDOperator] = {}

        # Diagnostics accumulated across fit / predict calls
        self.n_windows_predicted: int = 0
        self.n_unstable_windows: int = 0
        self.n_stabilized_eigenvalues: int = 0
        self.max_eig_abs_seen: float = 0.0
        self.max_imag_seen: float = 0.0

    def reset_diagnostics(self) -> None:
        self.n_windows_predicted = 0
        self.n_unstable_windows = 0
        self.n_stabilized_eigenvalues = 0
        self.max_eig_abs_seen = 0.0
        self.max_imag_seen = 0.0

    def fit_from_svd_cache(
        self,
        svd_cache: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, int]],
        n_features: int,
    ) -> HankelDMDForecaster:
        """Fit global operators directly from precomputed SVD cache (exact same math as ``fit``)."""
        if self.mode != "global":
            raise ValueError("fit_from_svd_cache only applies to mode='global'.")
        self.operators_.clear()
        self.reset_diagnostics()
        for key, (u, s, x1_v, n_pairs) in sorted(svd_cache.items()):
            op = _fit_exact_dmd_from_svd(
                u=u,
                s=s,
                x1_v=x1_v,
                n_pairs=n_pairs,
                n_features=n_features,
                rank=self.rank,
                reg=self.reg,
                stabilize=self.stabilize,
                eig_cap=self.eig_cap,
            )
            self.operators_[key] = op
            self.max_eig_abs_seen = max(self.max_eig_abs_seen, op.max_eig_abs_raw)
            self.n_stabilized_eigenvalues += op.stabilized_count
            if op.max_eig_abs_raw > self.eig_cap:
                self.n_unstable_windows += 1
        return self

    def fit(
        self,
        train_data: Iterable[Any],
        val_data: Iterable[Any] | None = None,
    ) -> HankelDMDForecaster:
        if self.mode == "local":
            return self

        x0_by_key: dict[str, list[np.ndarray]] = {}
        x1_by_key: dict[str, list[np.ndarray]] = {}
        n_feat: int | None = self.n_target_features

        for item in train_data:
            if isinstance(item, dict) and "sensors_scaled" in item:
                # Single engine trajectory from LazyWindowStore.iter_engine_trajectories()
                arr = np.asarray(item["sensors_scaled"], dtype=np.float64)
                if n_feat is None:
                    n_feat = arr.shape[1]
                arr = arr[:, :n_feat]
                if arr.shape[0] < self.q + 1:
                    continue
                h_mat = build_delay_matrix(arr, self.q)
                key = str(item["dataset"]) if self.global_scope == "per_dataset" else "__pooled__"
                x0_by_key.setdefault(key, []).append(h_mat[:, :-1])
                x1_by_key.setdefault(key, []).append(h_mat[:, 1:])
            elif isinstance(item, (tuple, list)):
                # Window batch (X_batch, ...) from Forecaster.fit window stream
                x_win = np.asarray(item[0], dtype=np.float64)
                if x_win.ndim != 3:
                    raise ValueError(f"Expected 3D window batch, got {x_win.shape}.")
                if n_feat is None:
                    n_feat = x_win.shape[2]
                x_win = x_win[:, :, :n_feat]
                if x_win.shape[1] < self.q + 1:
                    continue
                if self.global_scope == "per_dataset":
                    raise ValueError(
                        "global_scope='per_dataset' requires dataset labels during fit "
                        "(e.g., store.iter_engine_trajectories('train'))."
                    )
                h_batch = build_delay_matrix_batch(x_win, self.q)  # (N, D, m)
                # Flatten (N, D, m-1) -> (D, N*(m-1)) so pairs never cross windows
                x0_batch = np.transpose(h_batch[:, :, :-1], (1, 0, 2)).reshape(h_batch.shape[1], -1)
                x1_batch = np.transpose(h_batch[:, :, 1:], (1, 0, 2)).reshape(h_batch.shape[1], -1)
                x0_by_key.setdefault("__pooled__", []).append(x0_batch)
                x1_by_key.setdefault("__pooled__", []).append(x1_batch)
            else:
                raise TypeError(f"Unsupported item type in HankelDMDForecaster.fit: {type(item)!r}")

        if not x0_by_key or n_feat is None:
            raise ValueError("No valid snapshot pairs found during global Hankel-DMD fit.")

        self.operators_.clear()
        for key in sorted(x0_by_key.keys()):
            x0_all = np.concatenate(x0_by_key[key], axis=1)
            x1_all = np.concatenate(x1_by_key[key], axis=1)
            op = _fit_exact_dmd_operator(
                x0=x0_all,
                x1=x1_all,
                n_features=n_feat,
                rank=self.rank,
                reg=self.reg,
                stabilize=self.stabilize,
                eig_cap=self.eig_cap,
            )
            self.operators_[key] = op
            self.max_eig_abs_seen = max(self.max_eig_abs_seen, op.max_eig_abs_raw)
            self.n_stabilized_eigenvalues += op.stabilized_count
            if op.max_eig_abs_raw > self.eig_cap:
                self.n_unstable_windows += 1
            LOGGER.info(
                "Fitted global Hankel-DMD [%s] | q=%d, rank=%d, reg=%.1e, pairs=%d, max|eig|=%.6f",
                key,
                self.q,
                op.rank_used,
                self.reg,
                op.n_pairs,
                op.max_eig_abs_raw,
            )
        return self

    def _predict_local_fixed_rank(self, x_win: np.ndarray, f_out: int) -> np.ndarray:
        """Vectorized batched Exact DMD over all windows for fixed integer rank."""
        n_win, w_len, _ = x_win.shape
        m = w_len - self.q + 1
        if m < 3:
            raise ValueError(
                f"Need m = window_len - q + 1 >= 3 delay states, got m={m} "
                f"(window_len={w_len}, q={self.q})."
            )

        h_batch = build_delay_matrix_batch(x_win, self.q)  # (N, D, m)
        x0 = h_batch[:, :, :-1]                            # (N, D, m-1)
        x1 = h_batch[:, :, 1:]                             # (N, D, m-1)
        z_last = h_batch[:, :, -1]                         # (N, D)

        u, s, vt = np.linalg.svd(x0, full_matrices=False)  # u:(N,D,k), s:(N,k), vt:(N,k,m-1)
        r_max = min(int(self.rank), s.shape[1])

        # Handle rank-deficient / near-zero singular values cleanly
        u_r = u[:, :, :r_max]                              # (N, D, r)
        s_r = s[:, :r_max]                                 # (N, r)
        v_r = np.swapaxes(vt[:, :r_max, :], 1, 2)          # (N, m-1, r)

        if self.reg > 0.0:
            s_inv = s_r / (s_r ** 2 + self.reg)
        else:
            tol = np.maximum(1e-12, 1e-11 * s_r[:, :1])
            s_inv = np.where(s_r > tol, 1.0 / np.maximum(s_r, 1e-12), 0.0)

        x1_v_sinv = np.matmul(x1, v_r) * s_inv[:, None, :] # (N, D, r)
        a_tilde = np.matmul(np.swapaxes(u_r, 1, 2), x1_v_sinv)  # (N, r, r)

        eigvals, w = np.linalg.eig(a_tilde)                # (N, r), (N, r, r)
        abs_eigs = np.abs(eigvals)
        if abs_eigs.size > 0:
            max_per_win = abs_eigs.max(axis=1)
            self.max_eig_abs_seen = max(self.max_eig_abs_seen, float(max_per_win.max()))
            over_mask = abs_eigs > self.eig_cap
            self.n_unstable_windows += int((max_per_win > self.eig_cap).sum())
            if self.stabilize and over_mask.any():
                self.n_stabilized_eigenvalues += int(over_mask.sum())
                eigvals = np.where(
                    over_mask,
                    eigvals * (self.eig_cap / np.maximum(abs_eigs, 1e-12)),
                    eigvals,
                )

        # Modes Phi = X1 V_r S_inv W -> (N, D, r); current-time block is first F rows
        phi = np.matmul(x1_v_sinv.astype(np.complex128), w)     # (N, D, r)
        phi_top = phi[:, :f_out, :]                             # (N, F, r)

        # Solve amplitudes b via POD-projected or regularized normal equations:
        # (Phi^H Phi + 1e-12 I) b = Phi^H z_last  (batched r x r solve!)
        phi_h = np.swapaxes(phi.conj(), 1, 2)                   # (N, r, D)
        gram = np.matmul(phi_h, phi) + 1e-12 * np.eye(r_max, dtype=np.complex128)[None, :, :]
        rhs = np.matmul(phi_h, z_last[:, :, None].astype(np.complex128))  # (N, r, 1)
        b = np.linalg.solve(gram, rhs)[:, :, 0]                 # (N, r)

        # Fallback to persistence for dead-constant zero windows (s_0 == 0)
        zero_mask = (s_r[:, 0] <= 1e-12)
        if zero_mask.any():
            b[zero_mask] = 0.0

        steps = np.arange(1, self.max_horizon + 1, dtype=np.float64)[None, :, None]  # (1, H, 1)
        eig_pows = eigvals[:, None, :] ** steps                 # (N, H, r)
        # forecast[n, h, f] = sum_r phi_top[n, f, r] * eig_pows[n, h, r] * b[n, r]
        forecast_c = np.einsum("nfr,nhr,nr->nhf", phi_top, eig_pows, b)

        max_imag = float(np.max(np.abs(forecast_c.imag))) if forecast_c.size else 0.0
        self.max_imag_seen = max(self.max_imag_seen, max_imag)
        if max_imag > self.imag_tol:
            raise RuntimeError(
                f"Hankel-DMD forecast has non-negligible imaginary component: {max_imag:.3e}"
            )

        out = forecast_c.real.astype(np.float32)
        if zero_mask.any():
            out[zero_mask] = np.repeat(x_win[zero_mask, -1:, :f_out], self.max_horizon, axis=1).astype(np.float32)
        self.n_windows_predicted += n_win
        return out

    def _predict_local_single_window(self, x_single: np.ndarray, f_out: int) -> np.ndarray:
        """Per-window exact DMD fallback used when rank is a float energy threshold."""
        w_len, _ = x_single.shape
        m = w_len - self.q + 1
        if m < 3:
            raise ValueError(f"Need m = window_len - q + 1 >= 3, got {m}.")

        h_mat = build_delay_matrix(x_single, self.q)
        x0 = h_mat[:, :-1]
        x1 = h_mat[:, 1:]
        z_last = h_mat[:, -1]

        if float(np.linalg.norm(x0)) <= 1e-12:
            self.n_windows_predicted += 1
            return np.repeat(x_single[-1:, :f_out], self.max_horizon, axis=0).astype(np.float32)

        op = _fit_exact_dmd_operator(
            x0=x0,
            x1=x1,
            n_features=f_out,
            rank=self.rank,
            reg=self.reg,
            stabilize=self.stabilize,
            eig_cap=self.eig_cap,
        )
        self.max_eig_abs_seen = max(self.max_eig_abs_seen, op.max_eig_abs_raw)
        self.n_stabilized_eigenvalues += op.stabilized_count
        if op.max_eig_abs_raw > self.eig_cap:
            self.n_unstable_windows += 1

        b = op.phi_pinv @ z_last.astype(np.complex128)
        steps = np.arange(1, self.max_horizon + 1, dtype=np.float64)[:, None]
        eig_pows = op.eigvals[None, :] ** steps
        forecast_c = (eig_pows * b[None, :]) @ op.phi_top.T

        max_imag = float(np.max(np.abs(forecast_c.imag))) if forecast_c.size else 0.0
        self.max_imag_seen = max(self.max_imag_seen, max_imag)
        if max_imag > self.imag_tol:
            raise RuntimeError(
                f"Hankel-DMD forecast has non-negligible imaginary component: {max_imag:.3e}"
            )
        self.n_windows_predicted += 1
        return forecast_c.real.astype(np.float32)

    def _predict_global(self, x_win: np.ndarray, f_out: int, datasets: Sequence[str] | None) -> np.ndarray:
        if not self.operators_:
            raise RuntimeError("Global HankelDMDForecaster must be fit() before predict().")

        n_win, w_len, _ = x_win.shape
        if w_len < self.q:
            raise ValueError(f"window_len={w_len} < q={self.q}.")

        # Extract the last delay state z_m = [x_{W-1}; x_{W-2}; ...; x_{W-q}]
        z_last = build_delay_matrix_batch(x_win[:, -self.q :, :], self.q)[:, :, 0]  # (N, q*F)
        steps = np.arange(1, self.max_horizon + 1, dtype=np.float64)[None, :, None]  # (1, H, 1)
        out = np.empty((n_win, self.max_horizon, f_out), dtype=np.float32)

        if self.global_scope == "pooled":
            op = self.operators_["__pooled__"]
            b = z_last.astype(np.complex128) @ op.phi_pinv.T                      # (N, r)
            eig_pows = op.eigvals[None, None, :] ** steps                         # (1, H, r)
            forecast_c = np.einsum("nr,nhr,fr->nhf", b, eig_pows, op.phi_top)
            max_imag = float(np.max(np.abs(forecast_c.imag))) if forecast_c.size else 0.0
            self.max_imag_seen = max(self.max_imag_seen, max_imag)
            if max_imag > self.imag_tol:
                raise RuntimeError(f"Non-negligible imaginary component: {max_imag:.3e}")
            out[:] = forecast_c.real.astype(np.float32)
        else:
            if datasets is None or len(datasets) != n_win:
                raise ValueError(
                    "global_scope='per_dataset' requires datasets sequence matching batch size N."
                )
            ds_arr = np.asarray(datasets)
            for ds_name in np.unique(ds_arr):
                ds_str = str(ds_name)
                if ds_str not in self.operators_:
                    raise KeyError(f"No fitted global operator for dataset {ds_str!r}.")
                idx = np.where(ds_arr == ds_name)[0]
                op = self.operators_[ds_str]
                b = z_last[idx].astype(np.complex128) @ op.phi_pinv.T
                eig_pows = op.eigvals[None, None, :] ** steps
                forecast_c = np.einsum("nr,nhr,fr->nhf", b, eig_pows, op.phi_top)
                max_imag = float(np.max(np.abs(forecast_c.imag))) if forecast_c.size else 0.0
                self.max_imag_seen = max(self.max_imag_seen, max_imag)
                if max_imag > self.imag_tol:
                    raise RuntimeError(f"Non-negligible imaginary component: {max_imag:.3e}")
                out[idx] = forecast_c.real.astype(np.float32)

        self.n_windows_predicted += n_win
        return out

    def predict(self, X: np.ndarray, datasets: Sequence[str] | None = None) -> np.ndarray:
        arr = np.asarray(X, dtype=np.float64)
        if arr.ndim != 3:
            raise ValueError(f"Expected 3D input (N, W, F), got shape {arr.shape}.")
        f_out = self.n_target_features if self.n_target_features is not None else arr.shape[2]
        x_sensors = arr[:, :, :f_out]

        if self.mode == "global":
            return self._predict_global(x_sensors, f_out=f_out, datasets=datasets)

        if isinstance(self.rank, (int, np.integer)):
            return self._predict_local_fixed_rank(x_sensors, f_out=f_out)

        preds = [self._predict_local_single_window(x_sensors[i], f_out=f_out) for i in range(len(x_sensors))]
        return np.stack(preds, axis=0)
