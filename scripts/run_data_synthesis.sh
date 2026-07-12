#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 2 ]]; then
  echo "Usage: $0 INPUT_JSONL OUTPUT_DIR [math|code]"
  exit 2
fi

INPUT=$1
OUTPUT_DIR=$2
TASK=${3:-math}

mkdir -p "$OUTPUT_DIR"

hpfa-collect \
  --input "$INPUT" \
  --output "$OUTPUT_DIR/pairs.jsonl" \
  --task "$TASK" \
  --attempts 8 \
  --temperature 0.7 \
  --max-tokens 8192

hpfa-build-graphs \
  --input "$OUTPUT_DIR/pairs.jsonl" \
  --output "$OUTPUT_DIR/graphs.jsonl" \
  --task "$TASK" \
  --max-tokens 8192

hpfa-localize \
  --input "$OUTPUT_DIR/graphs.jsonl" \
  --output "$OUTPUT_DIR/verified.jsonl" \
  --task "$TASK" \
  --max-candidates 5 \
  --max-tokens 8192

hpfa-score \
  --input "$OUTPUT_DIR/verified.jsonl" \
  --output "$OUTPUT_DIR/verification_metrics.json"

hpfa-build-training \
  --input "$OUTPUT_DIR/verified.jsonl" \
  --output "$OUTPUT_DIR/attributor_sft.jsonl" \
  --format sft

hpfa-build-training \
  --input "$OUTPUT_DIR/verified.jsonl" \
  --output "$OUTPUT_DIR/attributor_grpo.jsonl" \
  --format grpo

echo "Data synthesis completed: $OUTPUT_DIR"
