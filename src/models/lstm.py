"""PyTorch LSTM multi-step degradation forecaster with shared Forecaster API."""

from __future__ import annotations

import copy
import logging
import os
import time
from pathlib import Path
from typing import Any, Callable, Iterable, Iterator

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import torch
import torch.nn as nn

from src.models.base import Forecaster
from src.utils.seed import set_seed

LOGGER = logging.getLogger("hankel_vs_lstm")


def resolve_torch_device(
    device: str | torch.device | None = None,
    logger: logging.Logger | None = None,
) -> torch.device:
    """Resolve compute device (GPU only when available, otherwise CPU) and log it."""
    active_logger = logger or LOGGER
    if device is None or str(device).lower() == "auto":
        chosen = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        chosen = torch.device(device)
        if chosen.type == "cuda" and not torch.cuda.is_available():
            active_logger.warning("Requested CUDA device %s is unavailable; falling back to CPU.", chosen)
            chosen = torch.device("cpu")

    if chosen.type == "cuda":
        idx = chosen.index if chosen.index is not None else torch.cuda.current_device()
        active_logger.info(
            "PyTorch device selected: %s (%s, torch==%s)",
            chosen,
            torch.cuda.get_device_name(idx),
            torch.__version__,
        )
    else:
        active_logger.info(
            "PyTorch device selected: cpu (torch==%s, threads=%d)",
            torch.__version__,
            torch.get_num_threads(),
        )
    return chosen


def set_torch_seed(
    seed: int,
    deterministic: bool = True,
    logger: logging.Logger | None = None,
) -> torch.Generator:
    """Seed Python, NumPy, and PyTorch (CPU + CUDA) and configure deterministic ops."""
    active_logger = logger or LOGGER
    set_seed(seed, logger=active_logger)

    seed_int = int(seed)
    torch.manual_seed(seed_int)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed_int)
        torch.cuda.manual_seed_all(seed_int)
        if hasattr(torch.backends, "cudnn"):
            torch.backends.cudnn.deterministic = bool(deterministic)
            torch.backends.cudnn.benchmark = False

    if deterministic:
        # Use warn_only=True so CUDA builds without CUBLAS workspace config still run while logging non-determinism
        torch.use_deterministic_algorithms(True, warn_only=True)
        active_logger.info(
            "PyTorch deterministic algorithms enabled (seed=%d; warn_only=True for ops without deterministic kernels).",
            seed_int,
        )

    gen = torch.Generator(device="cpu")
    gen.manual_seed(seed_int)
    return gen


class StreamedWindowIterable:
    """Re-iterable lazy window stream backed by ``LazyWindowStore.iter_arrays``.

    Allows PyTorch training to stream shuffled window chunks per epoch without
    pre-materializing duplicate datasets on disk.
    """

    def __init__(
        self,
        store: Any,
        split: str,
        horizon: int,
        stride: int = 1,
        shuffle: bool = False,
        seed: int = 0,
        chunk_size: int = 4096,
        filters: dict[str, Any] | None = None,
    ) -> None:
        self.store = store
        self.split = str(split)
        self.horizon = int(horizon)
        self.stride = int(stride)
        self.shuffle = bool(shuffle)
        self.base_seed = int(seed)
        self.chunk_size = int(chunk_size)
        self.filters = filters
        self._iter_count = 0

    def __iter__(self) -> Iterator[tuple[np.ndarray, np.ndarray, np.ndarray]]:
        epoch_seed = self.base_seed + self._iter_count
        self._iter_count += 1
        return self.store.iter_arrays(
            split=self.split,
            filters=self.filters,
            horizon=self.horizon,
            stride=self.stride,
            chunk_size=self.chunk_size,
            shuffle=self.shuffle,
            seed=epoch_seed,
        )


class _Seq2HorizonLSTM(nn.Module):
    """Single-layer LSTM encoder with dropout and direct linear multi-horizon head."""

    def __init__(
        self,
        n_input_features: int,
        n_target_features: int,
        hidden_size: int = 64,
        dropout: float = 0.2,
        max_horizon: int = 20,
    ) -> None:
        super().__init__()
        self.n_input_features = int(n_input_features)
        self.n_target_features = int(n_target_features)
        self.hidden_size = int(hidden_size)
        self.max_horizon = int(max_horizon)

        self.lstm = nn.LSTM(
            input_size=self.n_input_features,
            hidden_size=self.hidden_size,
            num_layers=1,
            batch_first=True,
        )
        self.dropout = nn.Dropout(p=float(dropout))
        self.head = nn.Linear(self.hidden_size, self.max_horizon * self.n_target_features)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        _, (h_n, _) = self.lstm(x)
        last_hidden = h_n[-1]
        dropped = self.dropout(last_hidden)
        flat = self.head(dropped)
        return flat.view(x.shape[0], self.max_horizon, self.n_target_features)


class LSTMForecaster(Forecaster):
    """PyTorch LSTM multi-step forecaster adhering to the Stage 3 Forecaster API.

    Architecture:
        Input ``(N, window_len, F_in)`` -> ``LSTM(hidden_size, batch_first=True)``
        -> ``Dropout(dropout)`` on final hidden state -> ``Linear(hidden_size,
        max_horizon * F_out)`` -> reshaped to ``(N, max_horizon, F_out)``.
    """

    def __init__(
        self,
        hidden_size: int = 64,
        dropout: float = 0.2,
        learning_rate: float = 1e-3,
        max_horizon: int = 20,
        n_input_features: int | None = None,
        n_target_features: int | None = None,
        batch_size: int = 512,
        eval_batch_size: int = 2048,
        max_epochs: int = 40,
        patience: int = 6,
        grad_clip_norm: float = 1.0,
        min_delta: float = 1e-5,
        epoch_budget_sec: float = 600.0,
        seed: int = 0,
        device: str | torch.device | None = None,
        checkpoint_path: str | Path | None = None,
        stride_train: int = 1,
        deterministic: bool = True,
        name: str = "lstm",
    ) -> None:
        if int(hidden_size) < 1:
            raise ValueError(f"hidden_size must be >= 1, got {hidden_size}.")
        if not (0.0 <= float(dropout) < 1.0):
            raise ValueError(f"dropout must be in [0, 1), got {dropout}.")
        if float(learning_rate) <= 0.0:
            raise ValueError(f"learning_rate must be > 0, got {learning_rate}.")
        if int(max_horizon) < 1:
            raise ValueError(f"max_horizon must be >= 1, got {max_horizon}.")
        if int(batch_size) < 1 or int(eval_batch_size) < 1:
            raise ValueError("batch_size and eval_batch_size must be >= 1.")
        if int(max_epochs) < 1 or int(patience) < 1:
            raise ValueError("max_epochs and patience must be >= 1.")

        super().__init__(
            name=name,
            params={
                "hidden_size": int(hidden_size),
                "dropout": float(dropout),
                "learning_rate": float(learning_rate),
                "max_horizon": int(max_horizon),
                "n_input_features": n_input_features,
                "n_target_features": n_target_features,
                "batch_size": int(batch_size),
                "eval_batch_size": int(eval_batch_size),
                "max_epochs": int(max_epochs),
                "patience": int(patience),
                "grad_clip_norm": float(grad_clip_norm),
                "min_delta": float(min_delta),
                "epoch_budget_sec": float(epoch_budget_sec),
                "seed": int(seed),
                "stride_train": int(stride_train),
            },
        )
        self.hidden_size = int(hidden_size)
        self.dropout = float(dropout)
        self.learning_rate = float(learning_rate)
        self.max_horizon = int(max_horizon)
        self.n_input_features = int(n_input_features) if n_input_features is not None else None
        self.n_target_features = int(n_target_features) if n_target_features is not None else None
        self.batch_size = int(batch_size)
        self.eval_batch_size = int(eval_batch_size)
        self.max_epochs = int(max_epochs)
        self.patience = int(patience)
        self.grad_clip_norm = float(grad_clip_norm)
        self.min_delta = float(min_delta)
        self.epoch_budget_sec = float(epoch_budget_sec)
        self.seed = int(seed)
        self.requested_device = device
        self.checkpoint_path = Path(checkpoint_path) if checkpoint_path is not None else None
        self.stride_train = int(stride_train)
        self.deterministic = bool(deterministic)

        self.device: torch.device | None = None
        self._module: _Seq2HorizonLSTM | None = None
        self.history_: list[dict[str, Any]] = []
        self.epochs_run_: int = 0
        self.best_epoch_: int = 0
        self.best_val_loss_: float = float("inf")
        self.mean_epoch_time_sec_: float = 0.0
        self.exceeded_epoch_budget_: bool = False

        if self.n_input_features is not None and self.n_target_features is not None:
            self._build_module(self.n_input_features, self.n_target_features)

    def _build_module(self, n_input_features: int, n_target_features: int) -> None:
        self.n_input_features = int(n_input_features)
        self.n_target_features = int(n_target_features)
        self.params["n_input_features"] = self.n_input_features
        self.params["n_target_features"] = self.n_target_features

        set_torch_seed(self.seed, deterministic=self.deterministic, logger=LOGGER)
        self.device = resolve_torch_device(self.requested_device, logger=LOGGER)
        self._module = _Seq2HorizonLSTM(
            n_input_features=self.n_input_features,
            n_target_features=self.n_target_features,
            hidden_size=self.hidden_size,
            dropout=self.dropout,
            max_horizon=self.max_horizon,
        ).to(self.device)

    def n_trainable_params(self) -> int:
        if self._module is None:
            return 0
        return int(sum(p.numel() for p in self._module.parameters() if p.requires_grad))

    @staticmethod
    def _iterate_chunks(
        source: Iterable[tuple[np.ndarray, ...]] | Callable[[], Iterator[tuple[np.ndarray, ...]]],
    ) -> Iterator[tuple[np.ndarray, np.ndarray]]:
        iterator = source() if callable(source) else iter(source)
        for chunk in iterator:
            xb = np.asarray(chunk[0], dtype=np.float32)
            yb = np.asarray(chunk[1], dtype=np.float32)
            if xb.shape[0] == 0:
                continue
            yield xb, yb

    def _run_eval_loss(
        self,
        val_chunks: list[tuple[np.ndarray, np.ndarray]] | Iterable[tuple[np.ndarray, ...]] | Callable[[], Iterator[tuple[np.ndarray, ...]]],
    ) -> tuple[float, int]:
        assert self._module is not None and self.device is not None
        self._module.eval()
        total_sq_err = torch.zeros((), dtype=torch.float64, device=self.device)
        total_elems = 0
        total_windows = 0

        with torch.no_grad():
            for xb, yb in self._iterate_chunks(val_chunks):
                xb_in = xb[:, :, : self.n_input_features]
                yb_out = yb[:, : self.max_horizon, : self.n_target_features]
                cx = torch.from_numpy(np.ascontiguousarray(xb_in)).to(self.device)
                cy = torch.from_numpy(np.ascontiguousarray(yb_out)).to(self.device)
                n = cx.shape[0]
                for start in range(0, n, self.eval_batch_size):
                    end = min(start + self.eval_batch_size, n)
                    preds = self._module(cx[start:end])
                    diff = preds - cy[start:end]
                    total_sq_err += torch.sum(diff * diff, dtype=torch.float64)
                    total_elems += int(cy[start:end].numel())
                    total_windows += int(end - start)

        if total_elems == 0:
            return float("nan"), 0
        return float(total_sq_err.item() / total_elems), total_windows

    def fit(
        self,
        train_data: Iterable[tuple[np.ndarray, ...]] | Callable[[], Iterator[tuple[np.ndarray, ...]]],
        val_data: Iterable[tuple[np.ndarray, ...]] | Callable[[], Iterator[tuple[np.ndarray, ...]]] | None = None,
    ) -> LSTMForecaster:
        """Train LSTM with Adam, gradient clipping, and val-based early stopping."""
        t_fit_start = time.perf_counter()

        # Peek/prepare epoch-0 stream and support both reusable streams and one-shot iterators
        train_is_reiterable = callable(train_data) or hasattr(train_data, "__len__") or isinstance(
            train_data, StreamedWindowIterable
        )
        cached_train: list[tuple[np.ndarray, np.ndarray]] | None = None
        if not train_is_reiterable:
            cached_train = [(xb, yb) for xb, yb in self._iterate_chunks(train_data)]
            if not cached_train:
                raise ValueError("train_data yielded zero training windows.")
            first_x, first_y = cached_train[0]
            train_source: Any = cached_train
        else:
            train_source = train_data
            first_chunk = next(self._iterate_chunks(train_source), None)
            if first_chunk is None:
                raise ValueError("train_data yielded zero training windows.")
            first_x, first_y = first_chunk
            # Rebuild reusable iterable from scratch after peeking epoch 0 if StreamedWindowIterable
            if isinstance(train_source, StreamedWindowIterable):
                train_source._iter_count = 0

        val_source: Any = None
        if val_data is not None:
            val_is_reiterable = callable(val_data) or hasattr(val_data, "__len__") or isinstance(
                val_data, StreamedWindowIterable
            )
            if not val_is_reiterable:
                val_source = [(xb, yb) for xb, yb in self._iterate_chunks(val_data)]
                if not val_source:
                    val_source = None
            else:
                val_source = val_data

        f_in = self.n_input_features if self.n_input_features is not None else int(first_x.shape[2])
        f_out = self.n_target_features if self.n_target_features is not None else int(first_y.shape[2])
        if first_y.shape[1] < self.max_horizon:
            raise ValueError(
                f"Target chunks have horizon {first_y.shape[1]} < max_horizon={self.max_horizon}."
            )

        self._build_module(n_input_features=f_in, n_target_features=f_out)
        assert self._module is not None and self.device is not None

        gen = set_torch_seed(self.seed, deterministic=self.deterministic, logger=LOGGER)
        optimizer = torch.optim.Adam(self._module.parameters(), lr=self.learning_rate)
        criterion = nn.MSELoss(reduction="sum")

        self.history_ = []
        self.epochs_run_ = 0
        self.best_epoch_ = 0
        self.best_val_loss_ = float("inf")
        self.exceeded_epoch_budget_ = False

        best_state = copy.deepcopy(self._module.state_dict())
        epochs_no_improve = 0

        for epoch in range(1, self.max_epochs + 1):
            t_ep_start = time.perf_counter()
            self._module.train()

            train_sq_err_t = torch.zeros((), dtype=torch.float64, device=self.device)
            train_elems = 0
            train_windows = 0

            for xb, yb in self._iterate_chunks(train_source):
                xb_in = xb[:, :, :f_in]
                yb_out = yb[:, : self.max_horizon, :f_out]
                n = xb_in.shape[0]
                cx = torch.from_numpy(np.ascontiguousarray(xb_in)).to(self.device)
                cy = torch.from_numpy(np.ascontiguousarray(yb_out)).to(self.device)
                perm = torch.randperm(n, generator=gen).to(self.device)

                for start in range(0, n, self.batch_size):
                    idx = perm[start : min(start + self.batch_size, n)]
                    tx = cx[idx]
                    ty = cy[idx]

                    optimizer.zero_grad(set_to_none=True)
                    preds = self._module(tx)
                    loss_sum = criterion(preds, ty)
                    loss = loss_sum / float(ty.numel())
                    loss.backward()
                    if self.grad_clip_norm > 0.0:
                        torch.nn.utils.clip_grad_norm_(self._module.parameters(), max_norm=self.grad_clip_norm)
                    optimizer.step()

                    train_sq_err_t += loss_sum.detach().to(torch.float64)
                    train_elems += int(ty.numel())
                    train_windows += int(idx.numel())

            train_mse = float(train_sq_err_t.item() / max(train_elems, 1))

            if val_source is not None:
                val_mse, val_windows = self._run_eval_loss(val_source)
                monitored = val_mse
            else:
                val_mse, val_windows = float("nan"), 0
                monitored = train_mse

            epoch_time = float(time.perf_counter() - t_ep_start)
            if epoch == 1 and epoch_time > self.epoch_budget_sec:
                self.exceeded_epoch_budget_ = True
                LOGGER.warning(
                    "Epoch 1 took %.2fs > compute budget %.2fs (stride_train=%d); consider raising stride_train.",
                    epoch_time,
                    self.epoch_budget_sec,
                    self.stride_train,
                )

            improved = np.isfinite(monitored) and (monitored < (self.best_val_loss_ - self.min_delta))
            if improved:
                self.best_val_loss_ = float(monitored)
                self.best_epoch_ = int(epoch)
                best_state = copy.deepcopy(self._module.state_dict())
                epochs_no_improve = 0
                if self.checkpoint_path is not None:
                    self.checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
                    torch.save(
                        {
                            "model_state_dict": best_state,
                            "params": self.params,
                            "best_epoch": self.best_epoch_,
                            "best_val_loss": self.best_val_loss_,
                        },
                        self.checkpoint_path,
                    )
            else:
                epochs_no_improve += 1

            self.history_.append(
                {
                    "epoch": int(epoch),
                    "train_mse": train_mse,
                    "val_mse": val_mse,
                    "epoch_time_sec": epoch_time,
                    "train_windows": int(train_windows),
                    "val_windows": int(val_windows),
                    "is_best": bool(improved),
                    "stride_train": int(self.stride_train),
                    "device": str(self.device),
                }
            )
            self.epochs_run_ = int(epoch)

            LOGGER.info(
                "LSTM seed=%d h=%d lr=%.1e drop=%.2f | ep %02d/%02d | train_mse=%.6f | val_mse=%.6f | %.2fs%s",
                self.seed,
                self.hidden_size,
                self.learning_rate,
                self.dropout,
                epoch,
                self.max_epochs,
                train_mse,
                val_mse,
                epoch_time,
                " *" if improved else "",
            )

            if epochs_no_improve >= self.patience:
                LOGGER.info(
                    "Early stopping triggered at epoch %d (best epoch %d, best loss %.6f).",
                    epoch,
                    self.best_epoch_,
                    self.best_val_loss_,
                )
                break

        # Restore best weights strictly before returning
        self._module.load_state_dict(best_state)
        self._module.eval()
        self.fit_time_sec = float(time.perf_counter() - t_fit_start)
        self.mean_epoch_time_sec_ = float(np.mean([row["epoch_time_sec"] for row in self.history_]))
        return self

    def save_loss_curve(self, out_path: str | Path) -> Path:
        """Persist training and validation epoch history to CSV."""
        import pandas as pd

        target = Path(out_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(self.history_).to_csv(target, index=False)
        return target

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Forecast ``max_horizon`` cycles for batch ``X`` -> ``(N, max_horizon, F_out)``."""
        if self._module is None or self.device is None:
            raise RuntimeError("LSTMForecaster must be fitted before calling predict().")

        arr = np.asarray(X, dtype=np.float32)
        if arr.ndim != 3:
            raise ValueError(f"Expected 3D input (N, W, F), got shape {arr.shape}.")
        if arr.shape[2] < self.n_input_features:
            raise ValueError(
                f"Expected at least {self.n_input_features} input features, got {arr.shape[2]}."
            )

        x_in = np.ascontiguousarray(arr[:, :, : self.n_input_features], dtype=np.float32)
        n = x_in.shape[0]
        if n == 0:
            return np.empty((0, self.max_horizon, self.n_target_features), dtype=np.float32)

        self._module.eval()
        preds_chunks: list[np.ndarray] = []
        with torch.no_grad():
            for start in range(0, n, self.eval_batch_size):
                end = min(start + self.eval_batch_size, n)
                tx = torch.from_numpy(x_in[start:end]).to(self.device)
                ty_hat = self._module(tx).detach().cpu().numpy().astype(np.float32)
                preds_chunks.append(ty_hat)

        return np.concatenate(preds_chunks, axis=0)
