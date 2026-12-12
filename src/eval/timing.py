"""Wall-clock timing, peak memory tracking, and parameter count utilities."""

from __future__ import annotations

import time
import tracemalloc
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any, Iterator


@dataclass
class TimingResult:
    """Measured wall-clock duration and peak Python allocation for a block."""

    label: str = ""
    wall_time_sec: float = 0.0
    peak_memory_mb: float = 0.0


@contextmanager
def track_timing_and_memory(label: str = "") -> Iterator[TimingResult]:
    """Context manager recording wall-clock seconds and peak traced memory (MB)."""
    result = TimingResult(label=label)
    already_tracing = tracemalloc.is_tracing()
    if not already_tracing:
        tracemalloc.start()
    else:
        tracemalloc.reset_peak()

    t0 = time.perf_counter()
    try:
        yield result
    finally:
        result.wall_time_sec = float(time.perf_counter() - t0)
        _, peak_bytes = tracemalloc.get_traced_memory()
        result.peak_memory_mb = float(peak_bytes / (1024.0 * 1024.0))
        if not already_tracing:
            tracemalloc.stop()


def predict_time_per_1k_windows(wall_time_sec: float, n_windows: int) -> float:
    """Normalize prediction runtime to seconds per 1,000 windows."""
    if n_windows <= 0:
        return 0.0
    return float(wall_time_sec * 1000.0 / n_windows)


def count_trainable_params(model: Any) -> int:
    """Extract trainable parameter count from a Forecaster or PyTorch-like model."""
    if hasattr(model, "n_trainable_params"):
        return int(model.n_trainable_params())
    if hasattr(model, "parameters"):
        try:
            return int(sum(p.numel() for p in model.parameters() if getattr(p, "requires_grad", False)))
        except TypeError:
            pass
    return 0
