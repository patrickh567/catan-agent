#!/usr/bin/env bash
# Create a RunPod GPU pod and wait until direct SSH is reachable. Prints the
# pod id and a ready-to-use ssh command line. Run from the repo root, so the
# pod is named after it. (Copied from kimi-k3-eval.)
#
#   ./pod/pod_up.sh                               # A100-SXM (falls back to PCIe)
#   COMPUTE=CPU ./pod/pod_up.sh                   # CPU only (16 vCPUs): enough for games and decision
#                                                 # tasks, whose models are reached over the API
#   GPU="NVIDIA A100 80GB PCIe" ./pod/pod_up.sh
#   NAME=sweep-128k DISK=200 ./pod/pod_up.sh
#
# Hard-won findings baked in (2026-08-12, ten dry-run cycles):
#   - Create via GraphQL podFindAndDeployOnDemand (the SDK/console path):
#     the REST create lacks startSsh and neither API applies template env or
#     template ports, so everything is passed inline; templateId is useless.
#   - env goes as an inline {key,value} list. {{ RUNPOD_SECRET_* }} vault
#     references DO resolve into the container (verified at /proc/1/environ).
#   - Container env reaches PID 1 but NOT ssh sessions (sshd scrubs; login
#     shells skip .bashrc). Jobs must source /etc/rp_environment — pod_run.sh
#     does this automatically.
#   - PUBLIC_KEY: exactly one key (newline-joined lists get mangled by the
#     env plumbing). Account-registered keys also work for direct ssh.
#   - The ssh.runpod.io proxy never authenticates API-created pods — direct
#     ssh only, so a public IP is required; we terminate and fail if the
#     machine has none (supportPublicIp is only honored on COMMUNITY).
#   - 2026-11-21: REST v1 (rest.runpod.io/v1) was retired on 2026-11-15; the
#     REST calls here use v2 (api.runpod.io/v2), which takes one CPU flavor
#     per request and a nested body. GraphQL is unchanged.
#
# The API key lives in ~/.config/runpod/api_key (chmod 600), never printed.
# The R2 endpoint (it holds the Cloudflare account id) lives beside it in
# ~/.config/runpod/r2_endpoint, or in R2_ENDPOINT, to keep it out of the repo.
set -euo pipefail

GQL=https://api.runpod.io/graphql
REST=https://api.runpod.io/v2
KEY=$(cat ~/.config/runpod/api_key)
export GPU=${GPU:-NVIDIA A100-SXM4-80GB}
export GPU_FALLBACK=${GPU_FALLBACK:-NVIDIA A100 80GB PCIe}
# GPUs per pod
export GPU_COUNT=${GPU_COUNT:-1}
# PROJECT names the pod (default: this repo's directory name)
export PROJECT=${PROJECT:-$(basename "$(pwd)")}
export NAME=${NAME:-${PROJECT}-auto}
export CLOUD=${CLOUD:-SECURE}
# CPU pods (2026-08-13): COMPUTE=CPU creates a CPU-only pod (REST path)
# for batch work — many cores, no GPU premium. Same image (its start script
# owns sshd/env conventions), same inline env. VCPUS (a power of two) and
# CPUFLAVORS (tried in order; ids from GET /v2/catalog/cpus) tune the size.
export COMPUTE=${COMPUTE:-GPU}
export VCPUS=${VCPUS:-16}
export CPUFLAVORS=${CPUFLAVORS:-'["cpu5c","cpu3c"]'}
# Container disk in GB. CPU pods cap it by flavor and size (2026-11-21: at
# most 40 for cpu3c with 4 vCPUs), so theirs defaults to 40.
if [ "$COMPUTE" = CPU ]; then export DISK=${DISK:-40}; else export DISK=${DISK:-200}; fi
# image is fixed — same across projects and pods (its start script owns the
# sshd/env conventions pod_run.sh relies on)
export IMAGE=runpod/pytorch:2.8.0-py3.11-cuda12.8.1-cudnn-devel-ubuntu22.04
# Results bucket the pod pushes to (pod/push_results.sh and pod/pull_results.sh
# read RESULTS_REMOTE). Per-project, so no default here: this repo keeps it in
# .env (gitignored), e.g. RESULTS_REMOTE=r2:my-bucket/catan-agent
export RESULTS_REMOTE=${RESULTS_REMOTE:-$(sed -n 's/^RESULTS_REMOTE=//p' .env 2>/dev/null | tail -n 1 | tr -d "\"'" || true)}
[ -n "$RESULTS_REMOTE" ] || echo "note: RESULTS_REMOTE not set — pod gets no default results bucket (export it, or pass a remote to pod/push_results.sh explicitly)" >&2

# Container env, built ONCE for both create paths (GPU/GraphQL and CPU/REST) —
# the two inline copies this replaces had already drifted once.
ENV_JSON=$(python3 - <<'PY'
import json, os, pathlib, sys
env = {
    "PUBLIC_KEY": (pathlib.Path.home() / ".ssh/id_rsa.pub").read_text().strip(),
    "GIT_TOKEN": "{{ RUNPOD_SECRET_gh_pat }}",
    "HF_TOKEN": "{{ RUNPOD_SECRET_hf_pod }}",
}
# R2 endpoint: account-level, same across projects, kept outside the repo
saved = pathlib.Path.home() / ".config/runpod/r2_endpoint"
endpoint = os.environ.get("R2_ENDPOINT") or (saved.read_text().strip() if saved.exists() else "")
if endpoint:
    env |= {
        "RCLONE_CONFIG_R2_TYPE": "s3",
        "RCLONE_CONFIG_R2_PROVIDER": "Cloudflare",
        # no_check_bucket: rclone otherwise attempts CreateBucket before the
        # first upload, which needs ADMIN R2 permission. The pod token is
        # (correctly) Object Read and Write only, so uploads returned 403
        # whenever the invocation had not listed the bucket first.
        "RCLONE_CONFIG_R2_NO_CHECK_BUCKET": "true",
        "RCLONE_CONFIG_R2_ACCESS_KEY_ID": "{{ RUNPOD_SECRET_r2_pod_key }}",
        "RCLONE_CONFIG_R2_SECRET_ACCESS_KEY": "{{ RUNPOD_SECRET_r2_pod_secret }}",
        "RCLONE_CONFIG_R2_ENDPOINT": endpoint,
    }
else:
    print(f"note: no R2 endpoint (R2_ENDPOINT or {saved}) — the pod gets no r2: remote", file=sys.stderr)
if os.environ.get("RESULTS_REMOTE"):
    env["RESULTS_REMOTE"] = os.environ["RESULTS_REMOTE"]
print(json.dumps(env))
PY
)
export ENV_JSON

gql() { curl -s -X POST "$GQL" -H "Authorization: Bearer $KEY" -H 'Content-Type: application/json' \
    -d "$(python3 -c 'import json,sys; print(json.dumps({"query": sys.argv[1]}))' "$1")"; }

create() {
    local gpu=$1
    local req
    req=$(GPU_TRY="$gpu" python3 - <<'PY'
import json, os
env = json.loads(os.environ["ENV_JSON"])
q = ("mutation($in: PodFindAndDeployOnDemandInput) "
     "{ podFindAndDeployOnDemand(input: $in) { id machineId } }")
inp = {
    "cloudType": os.environ["CLOUD"], "gpuCount": int(os.environ["GPU_COUNT"]), "volumeInGb": 0,
    "containerDiskInGb": int(os.environ["DISK"]),
    "gpuTypeId": os.environ["GPU_TRY"], "name": os.environ["NAME"],
    "imageName": os.environ["IMAGE"],
    "ports": "22/tcp,8888/http", "supportPublicIp": True, "startSsh": True,
    "volumeMountPath": "/workspace", "dockerArgs": "",
    "env": [{"key": k, "value": v} for k, v in env.items()],
}
print(json.dumps({"query": q, "variables": {"in": inp}}))
PY
)
    curl -s -X POST "$GQL" -H "Authorization: Bearer $KEY" -H 'Content-Type: application/json' -d "$req"
}

if [ "$COMPUTE" = "CPU" ]; then
    # REST v2 create for CPU pods, one flavor per request, in CPUFLAVORS order;
    # env delivered inline exactly as the GPU path
    POD=""
    for flavor in $(python3 -c 'import json, os; print(" ".join(json.loads(os.environ["CPUFLAVORS"])))'); do
        body=$(FLAVOR="$flavor" python3 -c '
import json, os
print(json.dumps({
    "name": os.environ["NAME"], "image": os.environ["IMAGE"],
    "cpu": {"id": os.environ["FLAVOR"], "vcpuCount": int(os.environ["VCPUS"])},
    "cloud": os.environ["CLOUD"], "disk": int(os.environ["DISK"]),
    "ports": ["22/tcp", "8888/http"], "startSsh": True,
    "env": json.loads(os.environ["ENV_JSON"]),
}))')
        resp=$(curl -sS -X POST "$REST/pods" -H "Authorization: Bearer $KEY" \
            -H 'Content-Type: application/json' -d "$body" || true)
        POD=$(echo "$resp" | python3 -c 'import json,sys; print(json.load(sys.stdin).get("id",""))' 2>/dev/null || true)
        [ -n "$POD" ] && break
        echo "no $flavor pod: $(echo "$resp" | head -c 300)" >&2
    done
else
    resp=$(create "$GPU")
    POD=$(echo "$resp" | python3 -c 'import json,sys; d=json.load(sys.stdin); print(((d.get("data") or {}).get("podFindAndDeployOnDemand") or {}).get("id",""))')
    if [ -z "$POD" ] && echo "$resp" | grep -q SUPPLY_CONSTRAINT; then
        echo "no $GPU available; trying $GPU_FALLBACK" >&2
        resp=$(create "$GPU_FALLBACK")
        POD=$(echo "$resp" | python3 -c 'import json,sys; d=json.load(sys.stdin); print(((d.get("data") or {}).get("podFindAndDeployOnDemand") or {}).get("id",""))')
    fi
fi
[ -n "$POD" ] || { echo "pod create failed: $(echo "$resp" | head -c 400)" >&2; exit 1; }
echo "pod created: $POD (waiting for RUNNING + public ssh)"

for i in $(seq 1 90); do
    sleep 10
    read -r status up ip port <<< "$(gql "query { pod(input: {podId: \"$POD\"}) { desiredStatus runtime { uptimeInSeconds ports { ip isIpPublic privatePort publicPort } } } }" | python3 -c '
import json, sys
d = ((json.load(sys.stdin).get("data") or {}).get("pod") or {})
rt = d.get("runtime") or {}
ip, port = "-", "-"
for p in (rt.get("ports") or []):
    if p.get("privatePort") == 22 and p.get("isIpPublic"):
        ip, port = p.get("ip", "-"), p.get("publicPort", "-")
print(d.get("desiredStatus", "?"), rt.get("uptimeInSeconds", "-"), ip, port)')"
    echo "  [$i] $status uptime=${up}s ip=$ip ssh_port=$port"
    # a pod that goes EXITED/TERMINATED during bring-up will never serve —
    # the machine failed to start the container (seen 2026-08-14 on a CPU
    # host: image pull failure). Abort fast, clean up, let the caller retry
    # on a fresh machine instead of polling a corpse.
    if [ "$status" = EXITED ] || [ "$status" = TERMINATED ]; then
        echo "pod $POD went $status during bring-up (machine failed to start it); deleting — retry lands elsewhere" >&2
        curl -s -o /dev/null -X DELETE -H "Authorization: Bearer $KEY" "$REST/pods/$POD"
        exit 1
    fi
    if [ "$ip" != "-" ] && [ "$port" != "-" ]; then
        if ssh -o StrictHostKeyChecking=accept-new -o ConnectTimeout=15 -o BatchMode=yes -p "$port" "root@$ip" true 2>/dev/null; then
            echo "POD_ID=$POD"
            echo "SSH: ssh -o StrictHostKeyChecking=accept-new root@$ip -p $port"
            exit 0
        fi
    fi
    # no public 22 mapping after a healthy wait => machine without public IP
    if [ "$i" -ge 18 ] && [ "$ip" = "-" ]; then
        echo "machine has no public IP after 3 min; terminating $POD (direct ssh is required)." >&2
        curl -s -o /dev/null -X DELETE -H "Authorization: Bearer $KEY" "$REST/pods/$POD"
        exit 1
    fi
done
echo "sshd never came up in 15 min; terminating $POD" >&2
curl -s -o /dev/null -X DELETE -H "Authorization: Bearer $KEY" "$REST/pods/$POD"
exit 1
