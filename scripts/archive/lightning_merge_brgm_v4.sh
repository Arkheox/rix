#!/usr/bin/env bash
echo "Script archivé : il écraserait ou viserait des données qui ont changé. Voir scripts/archive/README.md" >&2; exit 1
set -euo pipefail
export HF_TOKEN="${HF_TOKEN:-${HUGGING_FACE_WRITE_TOKEN:-}}"
python3 -m pip install -q --no-cache-dir pandas pyarrow Pillow huggingface_hub
git clone --depth 1 -b dev https://github.com/PerfectWin7777/rix.git /tmp/rix
python3 -u /tmp/rix/dataset/merge_brgm_into_v4.py \
  --v4-repo PerfectWin/rix-dataset-v4 \
  --staging-repo PerfectWin/georas2vec-real-brgm \
  --delete-staging
