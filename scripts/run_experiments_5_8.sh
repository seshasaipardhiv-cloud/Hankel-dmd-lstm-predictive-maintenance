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
for arg in "$@"; do
  if [[ "$arg" == "--quick" ]]; then
    QUICK_FLAG+=("--quick")
  fi
done

t0=$(date +%s)
"$PY" experiments/exp5_subsets.py "${QUICK_FLAG[@]}"
t1=$(date +%s)
"$PY" experiments/exp6_transfer.py "${QUICK_FLAG[@]}"
t2=$(date +%s)
"$PY" experiments/exp7_truncated.py "${QUICK_FLAG[@]}"
t3=$(date +%s)
"$PY" experiments/exp8_ncmapss.py "${QUICK_FLAG[@]}"
t4=$(date +%s)

"$PY" -c "from experiments.build_summary_and_report_5_8 import build_summary_and_report_5_8; build_summary_and_report_5_8(runtimes_sec={'exp5_subsets': $((t1-t0)), 'exp6_transfer': $((t2-t1)), 'exp7_truncated': $((t3-t2)), 'exp8_ncmapss': $((t4-t3))})"
