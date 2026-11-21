#!/usr/bin/env bash
# Run a command on a pod by id, resolving its ssh endpoint via the API.
#
#   ./pod/pod_run.sh <podId> 'nvidia-smi --query-gpu=name --format=csv,noheader'
#   ./pod/pod_run.sh -b <podId> 'cd ~/catan-agent && python -m eval.decisions run --runs 3'   # background:
#       wraps in nohup + tmux-free survival; output lands in ~/pod_run.log
#   ./pod/pod_run.sh <podId> 'tail -n 20 ~/pod_run.log'
# (Copied from kimi-k3-eval.)
set -euo pipefail

API=https://rest.runpod.io/v1
KEY=$(cat ~/.config/runpod/api_key)

BG=0
if [ "${1:-}" = "-b" ]; then BG=1; shift; fi
POD=${1:?usage: pod_run.sh [-b] <podId> <command>}
shift
CMD=${*:?usage: pod_run.sh [-b] <podId> <command>}

# resolution retries: the REST endpoint intermittently returns an empty
# body under bursts (observed 2026-08-15) — retry before declaring failure
ip="-"; port="-"
for _try in 1 2 3 4; do
    read -r ip port <<< "$(curl -s -H "Authorization: Bearer $KEY" "$API/pods/$POD" | python3 -c '
import json, sys
raw = sys.stdin.read()
try:
    d = json.loads(raw)
except Exception:
    print("- -"); raise SystemExit
pm = d.get("portMappings") or {}
print(d.get("publicIp") or "-", pm.get("22", "-"))')"
    [ "$ip" != "-" ] && [ "$port" != "-" ] && break
    sleep 5
done
if [ "$ip" != "-" ] && [ "$port" != "-" ]; then
    SSH=(ssh -o StrictHostKeyChecking=accept-new -o ConnectTimeout=15 -p "$port" "root@$ip")
else
    # the ssh.runpod.io proxy rejects API-created pods (verified 2026-08-12) —
    # pods must come from pod_up.sh, which guarantees a public IP or dies
    echo "pod $POD has no direct ssh mapping and the proxy is not usable for API-created pods" >&2
    exit 1
fi
# Container env (incl. resolved vault secrets) lives at PID 1; ssh sessions
# see NONE of it (sshd scrubs, login shells skip .bashrc), and the
# /etc/rp_environment mirror is written asynchronously by the start script
# (race observed at 4s uptime). Import PID 1's environ directly — always
# present, no timing, no format assumptions.
WRAP='while IFS= read -r -d "" kv; do case "$kv" in *=*) export "$kv" 2>/dev/null || true;; esac; done < /proc/1/environ; '"$CMD"
if [ "$BG" = 1 ]; then
    "${SSH[@]}" "nohup bash -c $(printf %q "$WRAP") >> ~/pod_run.log 2>&1 & echo started; sleep 1; tail -2 ~/pod_run.log || true"
else
    "${SSH[@]}" "bash -c $(printf %q "$WRAP")"
fi
