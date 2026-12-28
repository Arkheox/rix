#!/usr/bin/env bash
set -euo pipefail

# ==============================================================================
# RiX v2.3 (UnitEmbedHead + Dataset v4 Global 43 040 tuiles)
# Entraînement & Évaluation GPU autonome sur RunPod avec auto-terminaison garantie.
# ==============================================================================

REPO_DIR="/workspace/rix"
OUT_DIR="/workspace/v23_out"
DATA_V4="/workspace/v4_data"
DATA_V3="/workspace/rix_exam_v3"
LOG_FILE="${OUT_DIR}/run.log"
HF_SUBDIR="${HF_SUBDIR:-v2.3d}"
INIT_CKPT_FILE="${INIT_CKPT_FILE:-v2.2-proof/best_fp16.pt}"
MAX_RUNTIME_SEC="${MAX_RUNTIME_SEC:-10800}"
STEPS="${STEPS:-8000}"
EVAL_EVERY="${EVAL_EVERY:-1000}"
BATCH="${BATCH:-4}"
GRAD_ACCUM="${GRAD_ACCUM:-2}"
SHARDS_PER_POOL="${SHARDS_PER_POOL:-12}"
ROTATE_EVERY="${ROTATE_EVERY:-320}"
LR="${LR:-5e-5}"
W_FAULT="${W_FAULT:-0.40}"
FAULT_POS_WEIGHT="${FAULT_POS_WEIGHT:-12.0}"
REAL_FAULT_BOOST="${REAL_FAULT_BOOST:-1.25}"
EARLY_STOP_START="${EARLY_STOP_START:-2000}"
ALSO_EVAL_V4_TEST="${ALSO_EVAL_V4_TEST:-400}"
EXTRA_ARGS="${EXTRA_ARGS:-}"

mkdir -p "$OUT_DIR" "$DATA_V4" "$DATA_V3"
exec > >(tee -a "$LOG_FILE") 2>&1

echo "=== [BOOT-V23B] RiX ${HF_SUBDIR} on PerfectWin/rix-dataset-v4 ==="
echo "POD_ID=${RUNPOD_POD_ID:-unknown} | MAX_RUNTIME_SEC=${MAX_RUNTIME_SEC} | STEPS=${STEPS} | POOL=${SHARDS_PER_POOL}/${ROTATE_EVERY}"
date -u
nvidia-smi || true
python3 -c "import torch; assert torch.cuda.is_available(), 'FATAL: CUDA not available in PyTorch on this host!'; print('[GPU OK]', torch.cuda.get_device_name(0))"
df -h / /workspace

export KAGGLE_USERNAME="${KAGGLE_USERNAME:-${KAGGLE_USER_NAME:-tonywinter}}"

upload_log_to_hf() {
    HF_SUBDIR="$HF_SUBDIR" python3 - <<'PY' || true
import os
from huggingface_hub import HfApi
tok = os.environ.get("HF_TOKEN")
subdir = os.environ.get("HF_SUBDIR", "v2.3b")
if tok and os.path.exists("/workspace/v23_out/run.log"):
    HfApi(token=tok).upload_file(
        path_or_fileobj="/workspace/v23_out/run.log",
        path_in_repo=f"{subdir}/run.log",
        repo_id="PerfectWin/rix-model",
        repo_type="model",
    )
PY
}

terminate_self() {
    local code=$?
    echo "=== [SHUTDOWN-V23B] exit_code=${code} at $(date -u) ==="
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

# Independent watchdog guarantees pod termination even on network hang
(
    sleep "$MAX_RUNTIME_SEC"
    echo "[WATCHDOG] MAX_RUNTIME_SEC=${MAX_RUNTIME_SEC} reached -> forcing stop"
    kill -TERM $$ 2>/dev/null || true
) &
WATCHDOG_PID=$!

echo "=== [1/4] Python/GIS Dependencies ==="
apt-get update -qq && apt-get install -y -qq --no-install-recommends unzip libgl1 libglib2.0-0 >/dev/null 2>&1 || true
pip install -q --no-cache-dir \
  segmentation-models-pytorch timm numba pyproj rasterio geopandas shapely pyarrow scikit-image scikit-learn pandas Pillow huggingface_hub scipy kaggle opencv-python-headless matplotlib psutil

cd "$REPO_DIR"

echo "=== [2/4] Download frozen exam tonywinter/rix-exam-v3 (367 tiles) ==="
if [[ "${KAGGLE_KEY:-}" == KGAT_* ]]; then
  export KAGGLE_API_TOKEN="$KAGGLE_KEY"
  unset KAGGLE_KEY
fi
if [ -n "${KAGGLE_API_TOKEN:-}" ] || [ -n "${KAGGLE_KEY:-}" ]; then
  kaggle datasets download -d tonywinter/rix-exam-v3 -f test-00000.parquet -p "$DATA_V3" --force
  if [ -f "$DATA_V3/test-00000.parquet.zip" ]; then
    unzip -o "$DATA_V3/test-00000.parquet.zip" -d "$DATA_V3"
    rm -f "$DATA_V3/test-00000.parquet.zip"
  fi
  ls -lh "$DATA_V3"
fi
if [ ! -f "$DATA_V3/test-00000.parquet" ]; then
  echo "[FATAL] Frozen exam $DATA_V3/test-00000.parquet is missing! Aborting."
  exit 1
fi

echo "=== [3/4] Training & Evaluation RiX ${HF_SUBDIR} (${STEPS} steps, lr=${LR}, w_fault=${W_FAULT}, real_fault_boost=${REAL_FAULT_BOOST}) ==="
python3 -u training/train_v23_v4.py \
  --hf-dataset PerfectWin/rix-dataset-v4 \
  --data-dir "$DATA_V4" \
  --v3-test-dir "$DATA_V3" \
  --out-dir "$OUT_DIR" \
  --init-ckpt-file "$INIT_CKPT_FILE" \
  --steps "$STEPS" \
  --eval-every "$EVAL_EVERY" \
  --log-every 100 \
  --batch "$BATCH" \
  --grad-accum "$GRAD_ACCUM" \
  --crop 448 \
  --lr "$LR" \
  --fault-pos-weight "$FAULT_POS_WEIGHT" \
  --w-fault "$W_FAULT" \
  --w-cldice 0.35 \
  --real-fault-boost "$REAL_FAULT_BOOST" \
  --early-stop-start "$EARLY_STOP_START" \
  --also-eval-v4-test "$ALSO_EVAL_V4_TEST" \
  --no-unit-embed \
  --max-real-anchor 4000 \
  --shards-per-pool "$SHARDS_PER_POOL" \
  --rotate-every "$ROTATE_EVERY" \
  --val-max 120 \
  --push-hf PerfectWin/rix-model \
  --hf-subdir "$HF_SUBDIR" \
  $EXTRA_ARGS

kill "$WATCHDOG_PID" 2>/dev/null || true
echo "=== [4/4] DONE RiX ${HF_SUBDIR} completed ==="
date -u
