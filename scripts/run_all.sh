#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

if [[ -x ".venv/bin/python" ]]; then
  PY=".venv/bin/python"
elif [[ -x ".venv/Scripts/python.exe" ]]; then
  PY=".venv/Scripts/python.exe"
else
  PY="python"
fi

echo "=== Stage 6: Core Held-Out Test Comparison ==="
if [[ "${1:-}" == "--quick" ]]; then
  "$PY" scripts/run_core_comparison.py --quick
else
  "$PY" scripts/run_core_comparison.py
fi

echo "=== Stage 7A: Experiments 1-4 ==="
if [[ "${1:-}" == "--quick" ]]; then
  bash scripts/run_experiments_1_4.sh --quick
  echo "=== Stage 7B: Experiments 5-8 ==="
  bash scripts/run_experiments_5_8.sh --quick
  echo "=== Stage 8: Maintenance Warning Module ==="
  "$PY" -m src.warning.evaluate --quick
  echo "=== Stage 8B: Matched False-Alarm Warning Comparison ==="
  "$PY" -m src.warning.matched_fa --quick
else
  bash scripts/run_experiments_1_4.sh --train_noise
  echo "=== Stage 7B: Experiments 5-8 ==="
  bash scripts/run_experiments_5_8.sh
  echo "=== Stage 8: Maintenance Warning Module ==="
  "$PY" -m src.warning.evaluate
  echo "=== Stage 8B: Matched False-Alarm Warning Comparison ==="
  "$PY" -m src.warning.matched_fa
fi
