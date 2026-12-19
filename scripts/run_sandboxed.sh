#!/usr/bin/env bash
# Independently reproduce an untrusted community proposal.py inside a hardened container:
#   - No network access (--network=none)
#   - Read-only root filesystem (--read-only)
#   - All Linux capabilities dropped (--cap-drop=ALL)
#   - Non-root user, bounded PIDs and memory
#
# Usage:
#   ./scripts/run_sandboxed.sh experiments/20261219_codex_rank128/proposal.py --tier fast --eval-test

set -euo pipefail

if [ $# -lt 1 ]; then
  echo "Usage: $0 <experiments/<id>/proposal.py> [harness.verify args...]"
  exit 2
fi

PROPOSAL="$1"
shift
EXP_DIR="$(dirname "$PROPOSAL")"

docker build -q -f Dockerfile.sandbox -t ocm-sandbox:latest . >/dev/null

docker run --rm \
  --network=none \
  --read-only \
  --cap-drop=ALL \
  --security-opt=no-new-privileges \
  --pids-limit=256 \
  --memory=16g \
  --tmpfs /tmp:size=256m \
  -v "$(pwd)/data:/workspace/data:ro" \
  -v "$(pwd)/$EXP_DIR:/workspace/$EXP_DIR:rw" \
  ocm-sandbox:latest \
  "/workspace/$PROPOSAL" "$@"
