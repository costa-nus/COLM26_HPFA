#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 3 ]]; then
  echo "Usage: $0 FAILED_TRAJECTORIES_JSONL OUTPUT_DIR TASK"
  echo "TASK must be 'math' or 'code'."
  exit 2
fi

INPUT=$1
OUTPUT_DIR=$2
TASK=$3
WORKERS=${HPFA_EVAL_WORKERS:-8}

if [[ "$TASK" != "math" && "$TASK" != "code" ]]; then
  echo "TASK must be 'math' or 'code'." >&2
  exit 2
fi

mkdir -p "$OUTPUT_DIR"

hpfa-eval \
  --input "$INPUT" \
  --output "$OUTPUT_DIR/${TASK}_repair.jsonl" \
  --method hpfa \
  --protocol repair \
  --task "$TASK" \
  --max-tokens 8192 \
  --workers "$WORKERS"

hpfa-score \
  --input "$OUTPUT_DIR/${TASK}_repair.jsonl" \
  --output "$OUTPUT_DIR/${TASK}_repair_metrics.json"

echo "Failure-trajectory repair evaluation completed: $OUTPUT_DIR"
