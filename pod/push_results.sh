#!/usr/bin/env bash
# Push results/ to an rclone remote (object storage), verify, and print the
# pull command. Run on the pod when a job finishes, from the repo root;
# terminate the pod once it reports verified — billing stops, and the
# download home happens later from storage that cannot be preempted.
# (Copied from kimi-k3-eval, for this repo's results/.)
#
# Usage:
#   ./pod/push_results.sh <remote:bucket/prefix> [source_dir]
#   RESULTS_REMOTE=r2:my-bucket/catan-agent ./pod/push_results.sh
#
#   RESULTS_REMOTE  default remote when no arg is given (pod_up.sh injects it;
#                   otherwise it's read from .env)
#   DATA_DIR        the tree to push (default: results)
#
# Result and trace files are named by the time their run started, so
# re-pushes are incremental. `rclone copy` never deletes — safe to re-run
# anytime.
#
# One-time setup on any machine:  rclone config
# Pick Cloudflare R2 or Backblaze B2 (zero/cheap egress). AWS S3 charges
# ~$90/TB to download — the wrong tool for a corpus pulled repeatedly.
set -euo pipefail

# RESULTS_REMOTE from .env when it isn't in the environment: this repo keeps it there (gitignored)
dotenv_remote() { sed -n 's/^RESULTS_REMOTE=//p' .env 2>/dev/null | tail -n 1 | tr -d "\"'" || true; }
DEST="${1:-${RESULTS_REMOTE:-$(dotenv_remote)}}"
SRC="${2:-${DATA_DIR:-results}}"
if [ -z "$DEST" ]; then
  echo "usage: $0 <remote:bucket/prefix> [source_dir]   (or set RESULTS_REMOTE)" >&2
  exit 2
fi
if [ ! -d "$SRC" ]; then
  echo "no such directory: $SRC" >&2
  exit 2
fi

if ! command -v rclone >/dev/null 2>&1; then
  echo "rclone not found — attempting install (needs root; pods usually are)..."
  curl -fsSL https://rclone.org/install.sh | bash || {
    echo "auto-install failed; install manually (https://rclone.org/install/)," >&2
    echo "then run 'rclone config' to define your remote." >&2
    exit 1
  }
fi

echo "pushing $SRC → $DEST"
rclone copy "$SRC" "$DEST" --progress --transfers 8 --checkers 16

echo "verifying source is fully present in destination..."
rclone check "$SRC" "$DEST" --size-only --one-way

echo
echo "push verified — the pod can be terminated now."
echo "pull at home with:"
echo "  ./pod/pull_results.sh \"$DEST\""
