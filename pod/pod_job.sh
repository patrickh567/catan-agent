#!/usr/bin/env bash
# Pod-side job: set up Python 3.12 and the requirements (once; later jobs
# reuse them), check the setup with the offline tests, run one command from
# the repo root, then push results/ to RESULTS_REMOTE. pod/pod_send.sh copies
# the repo and .env here and starts this script; to start it by hand:
#
#   ./pod/pod_run.sh -b <podId> 'bash ~/catan-agent/pod/pod_job.sh python -m eval.run --player baseline agent --games 20'
#   ./pod/pod_run.sh <podId> 'tail -n 20 ~/pod_run.log'
#
# Run it through pod_run.sh, which exports the pod's environment (the R2
# remote among it). RESULTS_REMOTE comes from that environment or from .env.
# TESTS=0 skips the tests. The results are pushed even when the command fails,
# so a partial run isn't lost; the exit status is the command's.
set -uo pipefail
fail() { echo "== FAILED: $*"; echo "== done $(date -u +%FT%TZ)"; exit 1; }
cd "$(dirname "$0")/.." || exit 1
[ $# -gt 0 ] || fail "usage: pod_job.sh <command...>"

echo "== host $(hostname) $(date -u +%FT%TZ), commit $(cat COMMIT 2>/dev/null || echo unknown)"
[ -f .env ] || fail "no .env here: the API keys come with pod/pod_send.sh"

echo "== python"
export PATH="$HOME/.local/bin:$PATH"
command -v uv >/dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh || fail "could not install uv"
[ -x .venv/bin/python ] || uv venv --quiet .venv --python 3.12 || fail "could not create .venv"
uv pip install --quiet --python .venv -r requirements.txt || fail "could not install the requirements"
export PATH="$PWD/.venv/bin:$PATH"
export CONDA_DEFAULT_ENV=catan-agent  # so the Makefile calls python directly: there is no conda here
python --version
echo "== where each model goes"
python -m catan_agent.models | grep -E '^[a-z]'

if [ "${TESTS:-1}" != 0 ]; then
  echo "== tests $(date -u +%FT%TZ)"
  python -m pytest -q -x -p no:cacheprovider || fail "the offline tests failed"
fi

echo "== job $(date -u +%FT%TZ): $*"
"$@"
status=$?
echo "== job exited with status $status $(date -u +%FT%TZ)"

REMOTE=${RESULTS_REMOTE:-$(sed -n 's/^RESULTS_REMOTE=//p' .env | tail -n 1 | tr -d "\"'")}
if [ -z "$REMOTE" ]; then
  echo "== no RESULTS_REMOTE: the results stay in ~/catan-agent/results on the pod"
elif [ -d results ]; then
  echo "== push results/ to $REMOTE"
  ./pod/push_results.sh "$REMOTE" results || fail "push to $REMOTE (the results are still on the pod)"
fi
echo "== done $(date -u +%FT%TZ), status $status"
exit "$status"
