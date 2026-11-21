#!/usr/bin/env bash
# Terminate (delete) a pod by id. Billing stops; the container disk is gone —
# only terminate after pod/push_results.sh has verified the R2 upload, or the
# results are copied home. (Copied from kimi-k3-eval.)
#
#   ./pod/pod_down.sh <podId>
set -euo pipefail

# REST v2: v1 (rest.runpod.io/v1) was retired on 2026-11-15
API=https://api.runpod.io/v2
KEY=$(cat ~/.config/runpod/api_key)
POD=${1:?usage: pod_down.sh <podId>}

code=$(curl -s -o /dev/null -w '%{http_code}' -X DELETE \
    -H "Authorization: Bearer $KEY" "$API/pods/$POD")
if [[ "$code" = 2?? ]]; then
    echo "pod $POD terminated."
else
    echo "delete failed: HTTP $code" >&2
    exit 1
fi
