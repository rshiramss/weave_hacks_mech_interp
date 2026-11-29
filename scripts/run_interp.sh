#!/usr/bin/env bash
# One-command mech-interp pipeline (v2 by default).
#   bash scripts/run_interp.sh
#   bash scripts/run_interp.sh --quick
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
MODEL="${MODEL:-Qwen/Qwen2.5-7B-Instruct}"
SEED="${SEED:-1337}"
EXTRA_ARGS=("$@")

echo "[run_interp] building v2 DEV/TEST data"
python scripts/build_interp_data_v2.py --seed "$SEED"

echo "[run_interp] running v2 experiments model=$MODEL"
python scripts/run_interp_v2.py --model "$MODEL" --seed "$SEED" --out-dir results/interp_v2 "${EXTRA_ARGS[@]}"

python scripts/write_results_interp_v2.py --results-dir results/interp_v2 --out RESULTS_INTERP.md
echo "[run_interp] complete -> results/interp_v2 and RESULTS_INTERP.md"
