#!/usr/bin/env bash
# Send this repo to a pod: its committed files and .env (the API keys) into
# ~/catan-agent there, and, given a command, start it in the background with
# pod/pod_job.sh, which sets up Python, runs it and pushes results/ to
# RESULTS_REMOTE.
#
#   ./pod/pod_send.sh <podId>                     # send only
#   ./pod/pod_send.sh <podId> python -m eval.run --player baseline agent --games 20
#   ./pod/pod_run.sh <podId> 'tail -n 20 ~/pod_run.log'   # follow the job
#   TESTS=0 ./pod/pod_send.sh <podId> ...         # the job skips the offline tests
#
# Uncommitted changes are not sent: the pod gets HEAD. Sending again replaces
# the files and keeps the pod's results/, .venv and .env, so don't send while
# a job is running.
set -euo pipefail
cd "$(git -C "$(dirname "$0")" rev-parse --show-toplevel)"
POD=${1:?usage: pod_send.sh <podId> [command...]}
shift
[ -f .env ] || { echo "no .env: the pod needs the API keys in it" >&2; exit 1; }
COMMIT=$(git rev-parse --short HEAD)
if [ -n "$(git status --porcelain --untracked-files=no)" ]; then
  echo "note: uncommitted changes stay here; the pod gets commit $COMMIT" >&2
fi

KEEP='! -name results ! -name .venv ! -name .env'
git archive --format=tar HEAD | ./pod/pod_run.sh "$POD" "mkdir -p ~/catan-agent && cd ~/catan-agent &&
  find . -mindepth 1 -maxdepth 1 $KEEP -exec rm -rf {} + && tar xf - && echo $COMMIT > COMMIT"
./pod/pod_run.sh "$POD" '(umask 077 && cat > ~/catan-agent/.env)' < .env
echo "sent commit $COMMIT and .env to ~/catan-agent on pod $POD"

if [ $# -gt 0 ]; then
  ./pod/pod_run.sh -b "$POD" "TESTS=${TESTS:-1} bash ~/catan-agent/pod/pod_job.sh $(printf '%q ' "$@")"
  echo "follow it with: ./pod/pod_run.sh $POD 'tail -n 20 ~/pod_run.log'"
fi
