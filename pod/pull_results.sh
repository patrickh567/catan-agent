#!/usr/bin/env bash
# Pull results from object storage — the laptop half of the flow: pods push,
# this machine pulls, and the reports (python -m eval.compare, python -m
# eval.decisions report) run locally. Run from the repo root.
# (Copied from kimi-k3-eval, for this repo's results/.)
#
# Usage:
#   ./pod/pull_results.sh                                # RESULTS_REMOTE into results/
#   ./pod/pull_results.sh <remote:bucket/prefix> [dest]
#
#   RESULTS_REMOTE  default remote when no arg is given
#   DATA_DIR        local tree to pull into (default: results)
#
# Pulls are incremental (identical files skipped) and merge into an existing
# results/: runs on pods and here are named by the time they started.
set -euo pipefail

REMOTE="${1:-${RESULTS_REMOTE:-}}"
DEST="${2:-${DATA_DIR:-results}}"
if [ -z "$REMOTE" ]; then
  echo "usage: $0 <remote:bucket/prefix> [dest]   (or set RESULTS_REMOTE)" >&2
  exit 2
fi
command -v rclone >/dev/null 2>&1 || { echo "rclone not found — see pod/push_results.sh" >&2; exit 1; }

echo "pulling $REMOTE → $DEST"
rclone copy "$REMOTE" "$DEST" --progress --transfers 8 --checkers 16
echo "verifying everything remote is present locally..."
rclone check "$REMOTE" "$DEST" --size-only --one-way
echo "pull complete and verified."
