#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 2 ]]; then
  echo "Usage: $0 MBPP_EVAL_JSONL OUTPUT_DIR"
  exit 2
fi

INPUT=$1
OUTPUT_DIR=$2
WORKERS=${HPFA_EVAL_WORKERS:-8}
mkdir -p "$OUTPUT_DIR"

for METHOD in base hpfa; do
  hpfa-eval \
    --input "$INPUT" \
    --output "$OUTPUT_DIR/mbpp_${METHOD}.jsonl" \
    --method "$METHOD" \
    --protocol task \
    --task code \
    --temperature 0 \
    --max-tokens 8192 \
    --workers "$WORKERS"

  hpfa-score \
    --input "$OUTPUT_DIR/mbpp_${METHOD}.jsonl" \
    --output "$OUTPUT_DIR/mbpp_${METHOD}_metrics.json"
done

echo "MBPP evaluation completed: $OUTPUT_DIR"
