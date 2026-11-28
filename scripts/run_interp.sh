#!/usr/bin/env bash
# One-command mechanistic-interpretability verification pipeline.
# Usage:
#   bash scripts/run_interp.sh
#   bash scripts/run_interp.sh --quick
#   MODEL=Qwen/Qwen2.5-0.5B-Instruct bash scripts/run_interp.sh --quick
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

MODEL="${MODEL:-Qwen/Qwen2.5-7B-Instruct}"
OUT="${OUT:-results/interp}"
SEED="${SEED:-1337}"
EXTRA_ARGS=("$@")

echo "[run_interp] root=$ROOT"
echo "[run_interp] model=$MODEL out=$OUT seed=$SEED"

python scripts/build_interp_data.py --seed "$SEED"

python scripts/run_interp_experiments.py \
  --model "$MODEL" \
  --out-dir "$OUT" \
  --seed "$SEED" \
  "${EXTRA_ARGS[@]}"

python scripts/write_results_interp_md.py --results-dir "$OUT"

echo "[run_interp] complete"
echo "[run_interp] see $OUT and RESULTS_INTERP.md"
