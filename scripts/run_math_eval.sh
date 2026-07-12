#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 2 ]]; then
  echo "Usage: $0 MATH_JSONL OUTPUT_DIR [NAME]"
  exit 2
fi

INPUT=$1
OUTPUT_DIR=$2
NAME=${3:-math}
WORKERS=${HPFA_EVAL_WORKERS:-8}

if [[ ! "$NAME" =~ ^[A-Za-z0-9_-]+$ ]]; then
  echo "NAME must contain only letters, digits, '_' or '-'" >&2
  exit 2
fi

mkdir -p "$OUTPUT_DIR"

for METHOD in base hpfa; do
  hpfa-eval \
    --input "$INPUT" \
    --output "$OUTPUT_DIR/${NAME}_${METHOD}.jsonl" \
    --method "$METHOD" \
    --protocol task \
    --task math \
    --temperature 0 \
    --max-tokens 8192 \
    --workers "$WORKERS"

  hpfa-score \
    --input "$OUTPUT_DIR/${NAME}_${METHOD}.jsonl" \
    --output "$OUTPUT_DIR/${NAME}_${METHOD}_metrics.json"
done

echo "Math evaluation completed: $OUTPUT_DIR"
