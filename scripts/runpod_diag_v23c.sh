#!/usr/bin/env bash
set -euo pipefail

# ==============================================================================
# RiX v2.3c Forensic Diagnostic on RunPod (max 30 min, guaranteed self-terminate)
# ==============================================================================

REPO_DIR="/workspace/rix"
OUT_DIR="/workspace/diag_out"
DATA_DIR="/workspace/v4_diag_data"
LOG_FILE="${OUT_DIR}/diag_run.log"
HF_SUBDIR="${HF_SUBDIR:-v2.3c}"
MAX_RUNTIME_SEC="${MAX_RUNTIME_SEC:-1800}"

mkdir -p "$OUT_DIR" "$DATA_DIR"
exec > >(tee -a "$LOG_FILE") 2>&1

echo "=== [BOOT-DIAG] RiX v2.3c Forensic Diagnostic ==="
echo "POD_ID=${RUNPOD_POD_ID:-unknown} | MAX_RUNTIME_SEC=${MAX_RUNTIME_SEC} | HF_SUBDIR=${HF_SUBDIR}"
date -u
nvidia-smi || true
df -h / /workspace

upload_log_to_hf() {
    HF_SUBDIR="$HF_SUBDIR" python3 - <<'PY' || true
import os
from huggingface_hub import HfApi
tok = os.environ.get("HF_TOKEN")
subdir = os.environ.get("HF_SUBDIR", "v2.3c")
if tok and os.path.exists("/workspace/diag_out/diag_run.log"):
    HfApi(token=tok).upload_file(
        path_or_fileobj="/workspace/diag_out/diag_run.log",
        path_in_repo=f"{subdir}/diag_run.log",
        repo_id="PerfectWin/rix-model",
        repo_type="model",
    )
PY
}

terminate_self() {
    local code=$?
    echo "=== [SHUTDOWN-DIAG] exit_code=${code} at $(date -u) ==="
    upload_log_to_hf
    if [ -n "${RUNPOD_POD_ID:-}" ] && [ -n "${RUNPOD_API_KEY:-}" ]; then
        echo "[SELF-TERMINATE] Terminating pod ${RUNPOD_POD_ID} via RunPod GraphQL API..."
        python3 - <<'PY' || true
import json, os, urllib.request
pod_id = os.environ["RUNPOD_POD_ID"]
api_key = os.environ["RUNPOD_API_KEY"]
q = {"query": f'mutation {{ podTerminate(input: {{ podId: "{pod_id}" }}) }}'}
req = urllib.request.Request(
    "https://api.runpod.io/graphql",
    data=json.dumps(q).encode(),
    headers={"Content-Type": "application/json", "Authorization": f"Bearer {api_key}", "User-Agent": "arkheox/1"},
)
try:
    print("[SELF-TERMINATE] response:", urllib.request.urlopen(req, timeout=20).read().decode())
except Exception as e:
    print("[SELF-TERMINATE] err:", e)
PY
    fi
}
trap terminate_self EXIT

(
    sleep "$MAX_RUNTIME_SEC"
    echo "[WATCHDOG] MAX_RUNTIME_SEC=${MAX_RUNTIME_SEC} reached -> forcing stop"
    kill -TERM $$ 2>/dev/null || true
) &
WATCHDOG_PID=$!

echo "=== [1/2] Installing dependencies ==="
apt-get update -qq && apt-get install -y -qq --no-install-recommends libgl1 libglib2.0-0 >/dev/null 2>&1 || true
pip install -q --no-cache-dir \
  segmentation-models-pytorch timm numba pyproj rasterio geopandas shapely pyarrow scikit-image scikit-learn pandas Pillow huggingface_hub scipy opencv-python-headless matplotlib psutil

cd "$REPO_DIR"

echo "=== [2/2] Running training/diag_v23c_brgm.py ==="
python3 -u training/diag_v23c_brgm.py \
  --hf-dataset PerfectWin/rix-dataset-v4 \
  --hf-model-repo PerfectWin/rix-model \
  --data-dir "$DATA_DIR" \
  --out-dir "$OUT_DIR" \
  --train-sample-shards 30 \
  --push-hf PerfectWin/rix-model \
  --hf-subdir "$HF_SUBDIR"

kill "$WATCHDOG_PID" 2>/dev/null || true
echo "=== [DONE-DIAG] Completed successfully ==="
date -u
