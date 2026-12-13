"""Experiment 8 (Conditional): N-CMAPSS forecast evaluation if cycle-level parquet exists."""

from __future__ import annotations

import argparse
import logging
import sys
import time
from pathlib import Path
from typing import Any

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from experiments.common import append_provenance, get_provenance, load_experiment_configs

LOGGER = logging.getLogger("hankel_vs_lstm")

SKIP_REASON = (
    "Stage 1B did not produce data/processed/ncmapss_cycle_level.parquet because "
    "official NASA N-CMAPSS archive links returned HTTP 403/404 and external third-party "
    "mirrors lacked verifiable pre-download archive sizes/checksums under Stage 1B safety rules "
    "(see data/raw/SOURCE.md)."
)


def run_exp8(
    quick: bool = False,
    output_dir: Path | None = None,
    figures_dir: Path | None = None,
) -> dict[str, Any]:
    """Check for N-CMAPSS parquet; cleanly record skipped status and exit if absent."""
    t0 = time.perf_counter()
    root, _, _, _, exp_cfg = load_experiment_configs(exp_config_name="experiments_5_8.yaml")
    git_commit, config_hash = get_provenance(root, exp_config_rel="configs/experiments_5_8.yaml")

    results_dir = output_dir if output_dir is not None else (root / "results")
    results_dir.mkdir(parents=True, exist_ok=True)
    parquet_path = root / str(exp_cfg["experiment_8"]["parquet_relpath"])

    if not parquet_path.exists():
        LOGGER.info("Experiment 8 SKIPPED: %s not found. %s", parquet_path, SKIP_REASON)
        status_df = append_provenance(
            pd.DataFrame(
                [
                    {
                        "experiment_id": "exp8_ncmapss",
                        "status": "skipped",
                        "parquet_path": str(parquet_path.relative_to(root)),
                        "parquet_exists": False,
                        "reason": SKIP_REASON,
                    }
                ]
            ),
            git_commit,
            config_hash,
        )
        p_status = results_dir / "exp8_ncmapss_status.csv"
        status_df.to_csv(p_status, index=False)
        return {
            "status": "skipped",
            "status_csv": p_status,
            "runtime_sec": float(time.perf_counter() - t0),
        }

    raise RuntimeError(
        "Unexpected N-CMAPSS parquet found; N-CMAPSS execution pipeline requires explicit Stage 1B Tier B activation."
    )


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
    parser = argparse.ArgumentParser(description="Run Stage 7B Experiment 8 (conditional N-CMAPSS).")
    parser.add_argument("--quick", action="store_true", help="Smoke check flag.")
    args = parser.parse_args()
    out = run_exp8(quick=args.quick)
    print(f"Exp 8 ({out['status']}) finished in {out['runtime_sec']:.2f}s | {out['status_csv']}")


if __name__ == "__main__":
    main()
