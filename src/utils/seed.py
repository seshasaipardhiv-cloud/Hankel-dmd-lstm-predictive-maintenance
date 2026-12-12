"""Random seed utilities for reproducible experiments."""

from __future__ import annotations

import logging
import os
import random

import numpy as np

DEFAULT_LOGGER = logging.getLogger("hankel_vs_lstm")


def set_seed(seed: int, logger: logging.Logger | None = None) -> np.random.Generator:
    """Set Python, OS hash, and NumPy random seeds and log the seed value.

    Parameters
    ----------
    seed:
        Non-negative integer random seed.
    logger:
        Optional logger instance. If omitted, uses the project default logger.

    Returns
    -------
    np.random.Generator
        Seeded NumPy random generator for isolated deterministic sampling.
    """
    if not isinstance(seed, (int, np.integer)) or int(seed) < 0:
        raise ValueError(f"Seed must be a non-negative integer, got {seed!r}.")

    seed_int = int(seed)
    os.environ["PYTHONHASHSEED"] = str(seed_int)
    random.seed(seed_int)
    np.random.seed(seed_int)

    active_logger = logger or DEFAULT_LOGGER
    if not active_logger.handlers and not logging.getLogger().handlers:
        logging.basicConfig(
            level=logging.INFO,
            format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        )
    active_logger.info("Random seed set to %d", seed_int)
    return np.random.default_rng(seed_int)
