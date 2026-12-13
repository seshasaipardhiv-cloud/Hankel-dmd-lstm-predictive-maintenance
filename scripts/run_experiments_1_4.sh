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

QUICK_FLAG=()
NOISE_FLAGS=()
for arg in "$@"; do
  if [[ "$arg" == "--quick" ]]; then
    QUICK_FLAG+=("--quick")
    NOISE_FLAGS+=("--quick")
  elif [[ "$arg" == "--train_noise" ]]; then
    NOISE_FLAGS+=("--train_noise")
  fi
done

"$PY" experiments/exp1_horizon.py "${QUICK_FLAG[@]}"
"$PY" experiments/exp2_training_fraction.py "${QUICK_FLAG[@]}"
"$PY" experiments/exp3_noise.py "${NOISE_FLAGS[@]}"
"$PY" experiments/exp4_stage.py "${QUICK_FLAG[@]}"
"$PY" experiments/build_summary_and_report.py
