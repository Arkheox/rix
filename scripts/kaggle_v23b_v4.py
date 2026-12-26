"""Autonomous Kaggle T4 kernel for RiX v2.3b on PerfectWin/rix-dataset-v4.

Settings:
- Warm-start from PerfectWin/rix-model -> v2.2-proof/best_fp16.pt (--no-unit-embed)
- 12,000 steps, 12 shards/pool, rotate every 480 steps (100% of 296 train shards)
- Validation & periodic HF checkpoint sync every 2,000 steps -> PerfectWin/rix-model/v2.3b/
- Frozen 367-tile exam from tonywinter/rix-exam-v3 (test-00000.parquet)
- Live run.log upload to PerfectWin/rix-model/v2.3b/run.log at boot and every 3 min
"""

import os
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

WORK_DIR = Path("/kaggle/working")
REPO_DIR = Path("/tmp/rix")
DATA_DIR = Path("/tmp/v4_data")
LOG_PATH = WORK_DIR / "run.log"
MIN_FREE_GB = 50.0


def _load_hf_token():
    tok = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_WRITE_TOKEN") or ""
    if tok:
        return tok
    try:
        from kaggle_secrets import UserSecretsClient
        sc = UserSecretsClient()
        for name in ("HF_TOKEN", "HUGGING_FACE_WRITE_TOKEN"):
            try:
                v = sc.get_secret(name)
                if v:
                    return v
            except Exception:
                pass
    except Exception:
        pass
    return ""


def _upload_log(tok: str, hf_subdir: str):
    if not tok or not LOG_PATH.exists():
        return
    try:
        from huggingface_hub import HfApi
        HfApi(token=tok).upload_file(
            path_or_fileobj=str(LOG_PATH),
            path_in_repo=f"{hf_subdir}/run.log",
            repo_id="PerfectWin/rix-model",
            repo_type="model",
        )
    except Exception:
        pass


def _find_frozen_exam() -> Path:
    root = Path("/kaggle/input")
    if root.exists():
        matches = sorted(root.rglob("test-00000.parquet"))
        if matches:
            return matches[0]
    found = [str(p) for p in root.iterdir()] if root.exists() else []
    raise RuntimeError(
        "FATAL: test-00000.parquet not found anywhere under /kaggle/input! "
        f"Attach dataset `tonywinter/rix-exam-v3` to this kernel. (Found in /kaggle/input: {found})"
    )


def _check_gpu() -> str:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
            text=True,
            stderr=subprocess.STDOUT,
            timeout=15,
        ).strip()
        if out:
            return out
    except Exception:
        pass
    raise RuntimeError(
        "FATAL: No NVIDIA GPU detected (nvidia-smi failed or empty)! "
        "Enable GPU T4 accelerator on this Kaggle kernel."
    )


def _check_disk(path: Path, min_gb: float = MIN_FREE_GB) -> float:
    path.mkdir(parents=True, exist_ok=True)
    free_gb = shutil.disk_usage(str(path)).free / (1024 ** 3)
    if free_gb < min_gb:
        raise RuntimeError(
            f"FATAL: Only {free_gb:.1f} GB free in {path} (< {min_gb:.0f} GB required for PerfectWin/rix-dataset-v4)!"
        )
    return free_gb


def run_cmd(cmd, env=None, cwd=None, log_fh=None, check=True):
    header = f"\n$ {' '.join(cmd)}\n"
    print(header, end="", flush=True)
    if log_fh is not None:
        log_fh.write(header)
        log_fh.flush()
    proc = subprocess.Popen(
        cmd,
        cwd=str(cwd) if cwd else None,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )
    assert proc.stdout is not None
    for line in proc.stdout:
        print(line, end="", flush=True)
        if log_fh is not None:
            log_fh.write(line)
            log_fh.flush()
    rc = proc.wait()
    if check and rc != 0:
        raise RuntimeError(f"Command failed (rc={rc}): {' '.join(cmd)}")
    return rc


def main():
    WORK_DIR.mkdir(parents=True, exist_ok=True)
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    hf_subdir = os.environ.get("HF_SUBDIR", "v2.3b")
    steps = os.environ.get("STEPS", "12000")
    eval_every = os.environ.get("EVAL_EVERY", "2000")
    shards_per_pool = os.environ.get("SHARDS_PER_POOL", "12")
    rotate_every = os.environ.get("ROTATE_EVERY", "480")

    stop_sync = threading.Event()
    tok = ""

    with open(LOG_PATH, "w", encoding="utf-8") as log_fh:
        def log(msg):
            print(msg, flush=True)
            log_fh.write(msg + "\n")
            log_fh.flush()

        try:
            log(f"=== [BOOT] RiX {hf_subdir} Training on PerfectWin/rix-dataset-v4 (Kaggle T4) ===")
            run_cmd(["date", "-u"], log_fh=log_fh, check=False)

            # 1. Fail-fast startup checks
            tok = _load_hf_token()
            if not tok:
                raise RuntimeError(
                    "FATAL: HF_TOKEN secret is missing! "
                    "Attach `HF_TOKEN` under Kaggle Add-ons -> Secrets and restart."
                )
            log("[CHECK OK] HF_TOKEN secret loaded.")

            gpu_info = _check_gpu()
            log(f"[CHECK OK] GPU detected:\n{gpu_info}")

            free_gb = _check_disk(DATA_DIR, MIN_FREE_GB)
            log(f"[CHECK OK] Free disk in {DATA_DIR}: {free_gb:.1f} GB (>= {MIN_FREE_GB:.0f} GB required).")

            exam_pq = _find_frozen_exam()
            v3_test_dir = exam_pq.parent
            log(f"[CHECK OK] Frozen exam found: {exam_pq} ({exam_pq.stat().st_size / 1e6:.1f} MB)")

            env = os.environ.copy()
            env["HF_TOKEN"] = tok

            run_cmd(["nvidia-smi"], env=env, log_fh=log_fh, check=False)
            run_cmd(["df", "-h", "/tmp", "/kaggle/working"], env=env, log_fh=log_fh, check=False)

            # Upload boot log immediately and start background periodic log sync (every 3 min)
            _upload_log(tok, hf_subdir)
            log(f"[HF-LOG] Boot run.log uploaded to PerfectWin/rix-model/{hf_subdir}/run.log")

            def _log_sync_loop():
                while not stop_sync.wait(180.0):
                    _upload_log(tok, hf_subdir)

            sync_thread = threading.Thread(target=_log_sync_loop, daemon=True)
            sync_thread.start()

            log("\n=== [1/3] Installing Python/GIS dependencies ===")
            run_cmd(
                [
                    sys.executable, "-m", "pip", "install", "-q", "--no-cache-dir",
                    "segmentation-models-pytorch", "timm", "numba", "pyproj",
                    "rasterio", "geopandas", "shapely", "pyarrow", "scikit-image",
                    "scikit-learn", "pandas", "Pillow", "huggingface_hub", "scipy",
                    "matplotlib", "psutil",
                ],
                env=env, log_fh=log_fh,
            )

            log("\n=== [2/3] Cloning PerfectWin7777/rix (branch dev) ===")
            if REPO_DIR.exists():
                run_cmd(["rm", "-rf", str(REPO_DIR)], env=env, log_fh=log_fh)
            run_cmd(
                ["git", "clone", "--depth", "1", "-b", "dev", "https://github.com/PerfectWin7777/rix.git", str(REPO_DIR)],
                env=env, log_fh=log_fh,
            )

            log(f"\n=== [3/3] Training {hf_subdir} ({steps} steps, pool={shards_per_pool}/{rotate_every}, eval={eval_every}, --no-unit-embed) ===")
            cmd = [
                sys.executable, "-u", "training/train_v23_v4.py",
                "--hf-dataset", "PerfectWin/rix-dataset-v4",
                "--data-dir", str(DATA_DIR),
                "--out-dir", str(WORK_DIR),
                "--init-ckpt-repo", "PerfectWin/rix-model",
                "--init-ckpt-file", "v2.2-proof/best_fp16.pt",
                "--steps", steps,
                "--eval-every", eval_every,
                "--log-every", "100",
                "--batch", "4",
                "--grad-accum", "2",
                "--crop", "448",
                "--lr", "1.2e-4",
                "--no-unit-embed",
                "--max-real-anchor", "4000",
                "--shards-per-pool", shards_per_pool,
                "--rotate-every", rotate_every,
                "--val-max", "120",
                "--v3-test-dir", str(v3_test_dir),
                "--push-hf", "PerfectWin/rix-model",
                "--hf-subdir", hf_subdir,
            ]

            run_cmd(cmd, env=env, cwd=REPO_DIR, log_fh=log_fh)
            log(f"\n=== [DONE] {hf_subdir} completed in {(time.time()-t0)/60.0:.1f} min ===")
        except Exception as exc:
            log(f"\n=== [FAILED] {type(exc).__name__}: {exc} ===")
            raise
        finally:
            stop_sync.set()
            _upload_log(tok, hf_subdir)


if __name__ == "__main__":
    main()
