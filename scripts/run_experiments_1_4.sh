#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

ARGS=()
if [[ "${1:-}" == "--quick" ]]; then
  ARGS+=(--quick)
fi

python -m experiments.noise_floor

t1_s=$(date +%s)
python experiments/exp1_horizon.py "${ARGS[@]}"
t1_e=$(date +%s)

t2_s=$(date +%s)
python experiments/exp2_training_fraction.py "${ARGS[@]}"
t2_e=$(date +%s)

t3_s=$(date +%s)
python experiments/exp3_noise.py "${ARGS[@]}"
t3_e=$(date +%s)

t4_s=$(date +%s)
python experiments/exp4_stage.py "${ARGS[@]}"
t4_e=$(date +%s)

python experiments/build_summary_and_report.py \
  --rt-exp1 "$((t1_e - t1_s))" \
  --rt-exp2 "$((t2_e - t2_s))" \
  --rt-exp3 "$((t3_e - t3_s))" \
  --rt-exp4 "$((t4_e - t4_s))"
