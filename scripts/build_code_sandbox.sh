#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
docker build \
  --file "$ROOT_DIR/docker/code-sandbox.Dockerfile" \
  --tag hpfa-code-sandbox:latest \
  "$ROOT_DIR"

