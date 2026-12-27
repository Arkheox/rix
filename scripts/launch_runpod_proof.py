"""Lanceur sécurisé RunPod utilisant les RunPod Secrets ({{ RUNPOD_SECRET_* }}).

Modes :
  --mode selftest : lance un pod max 3 min qui vérifie HF/Kaggle/RunPod puis S'AUTO-DÉTRUIT.
  --mode v22      : lance le fine-tuning RiX v2.2 (2 500 pas depuis v2.1) + eval 367 tuiles + auto-destruction.
"""
import argparse
import json
import os
import sys
import urllib.request

GPU_CANDIDATES_FAST = [
    ("NVIDIA RTX A4500", "SECURE", 0.25),
    ("NVIDIA RTX A5000", "SECURE", 0.27),
    ("NVIDIA RTX 4000 Ada Generation", "SECURE", 0.28),
    ("Tesla V100-SXM2-16GB", "COMMUNITY", 0.23),
    ("NVIDIA RTX A5000", "COMMUNITY", 0.16),
    ("NVIDIA GeForce RTX 4090", "COMMUNITY", 0.34),
    ("NVIDIA A40", "COMMUNITY", 0.35),
    ("NVIDIA L4", "SECURE", 0.44),
    ("NVIDIA A40", "SECURE", 0.59),
    ("NVIDIA GeForce RTX 4090", "SECURE", 0.59),
]

GPU_CANDIDATES_CHEAP = [
    ("NVIDIA RTX A5000", "COMMUNITY", 0.16),
    ("NVIDIA RTX A4000", "COMMUNITY", 0.17),
    ("NVIDIA GeForce RTX 3090", "COMMUNITY", 0.22),
    ("Tesla V100-SXM2-16GB", "COMMUNITY", 0.23),
    ("NVIDIA RTX A4500", "SECURE", 0.25),
    ("NVIDIA RTX A5000", "SECURE", 0.27),
    ("NVIDIA RTX 4000 Ada Generation", "SECURE", 0.28),
    ("NVIDIA GeForce RTX 4090", "COMMUNITY", 0.34),
    ("NVIDIA A40", "COMMUNITY", 0.35),
    ("NVIDIA L4", "SECURE", 0.44),
    ("NVIDIA A40", "SECURE", 0.59),
    ("NVIDIA GeForce RTX 4090", "SECURE", 0.59),
]

IMAGE_NAME = "pytorch/pytorch:2.4.1-cuda12.1-cudnn9-runtime"

MUTATION = """
mutation($input: PodFindAndDeployOnDemandInput!) {
  podFindAndDeployOnDemand(input: $input) {
    id
    name
    desiredStatus
    costPerHr
    machine { gpuDisplayName podHostId }
  }
}
"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["selftest", "v22", "v23", "bench200", "darpa", "diag", "polish"], default="selftest")
    ap.add_argument("--branch", default="dev")
    ap.add_argument("--max-sec", type=int, default=14400)
    ap.add_argument("--hf-subdir", default="v2.3b")
    ap.add_argument("--steps", type=int, default=12000)
    ap.add_argument("--eval-every", type=int, default=2000)
    ap.add_argument("--shards-per-pool", type=int, default=12)
    ap.add_argument("--rotate-every", type=int, default=480)
    args = ap.parse_args()

    rp_key = os.environ.get("RUNPOD_API_KEY")
    if not rp_key:
        raise SystemExit("RUNPOD_API_KEY must be set in environment to launch the pod.")

    script_map = {
        "selftest": "scripts/runpod_selftest.sh",
        "v22": "scripts/runpod_v22.sh",
        "v23": "scripts/runpod_v23_v4.sh",
        "bench200": "scripts/runpod_v23_v4.sh",
        "darpa": "scripts/runpod_darpa_bench.sh",
        "diag": "scripts/runpod_diag_v23c.sh",
        "polish": "scripts/runpod_v23_v4.sh",
    }
    name_map = {
        "selftest": "rix-selftest-3m",
        "v22": "rix-v22-train",
        "v23": f"rix-{args.hf_subdir}-v4-train",
        "bench200": "rix-bench200-v4",
        "darpa": "rix-darpa-bench",
        "diag": "rix-diag-v23c",
        "polish": f"rix-{args.hf_subdir}-polish",
    }
    script_rel = script_map[args.mode]
    pod_name = name_map[args.mode]
    if args.mode == "polish":
        candidates = [g for g in GPU_CANDIDATES_FAST if "V100" not in g[0] and "A4000" not in g[0]]
    else:
        candidates = GPU_CANDIDATES_CHEAP if args.mode in ("selftest", "diag") else GPU_CANDIDATES_FAST

    docker_args = (
        f'bash -c "apt-get update -qq && apt-get install -y -qq git ca-certificates '
        f'&& mkdir -p /workspace && rm -rf /workspace/rix '
        f'&& git clone --depth 1 -b {args.branch} https://github.com/PerfectWin7777/rix.git /workspace/rix '
        f'&& bash /workspace/rix/{script_rel}"'
    )

    env_list = [
        {"key": "HF_TOKEN", "value": "{{ RUNPOD_SECRET_HF_TOKEN }}"},
        {"key": "RUNPOD_API_KEY", "value": "{{ RUNPOD_SECRET_RP_API_KEY }}"},
        {"key": "KAGGLE_KEY", "value": "{{ RUNPOD_SECRET_KAGGLE_KEY }}"},
        {"key": "KAGGLE_USER_NAME", "value": "{{ RUNPOD_SECRET_KAGGLE_USER_NAME }}"},
        {"key": "MAX_RUNTIME_SEC", "value": str(900 if args.mode == "bench200" else (1800 if args.mode == "diag" else (2700 if args.mode == "polish" else args.max_sec)))},
        {"key": "HF_SUBDIR", "value": args.hf_subdir},
        {"key": "STEPS", "value": str(200 if args.mode == "bench200" else (1500 if args.mode == "polish" else args.steps))},
        {"key": "EVAL_EVERY", "value": str(200 if args.mode == "bench200" else (500 if args.mode == "polish" else args.eval_every))},
        {"key": "SHARDS_PER_POOL", "value": str(args.shards_per_pool)},
        {"key": "ROTATE_EVERY", "value": str(100 if args.mode == "bench200" else (250 if args.mode == "polish" else args.rotate_every))},
    ]
    if args.mode == "bench200":
        env_list.append({"key": "EXTRA_ARGS", "value": "--max-train-shards 36 --skip-final-test"})
    if args.mode == "polish":
        env_list.extend([
            {"key": "INIT_CKPT_FILE", "value": "v2.3d/best_fp16.pt"},
            {"key": "BATCH", "value": "8"},
            {"key": "GRAD_ACCUM", "value": "1"},
            {"key": "LR", "value": "1.5e-5"},
            {"key": "W_FAULT", "value": "0.25"},
            {"key": "REAL_FAULT_BOOST", "value": "1.0"},
            {"key": "EARLY_STOP_START", "value": "1000"},
        ])

    errors = []
    for gpu_id, cloud_type, est_price in candidates:
        disk_gb = 65 if args.mode in ("v23", "polish") else (25 if args.mode == "diag" else (45 if args.mode in ("bench200", "v22", "darpa") else 30))
        min_cpu = 4
        min_mem = 16
        inp = {
            "cloudType": cloud_type,
            "gpuCount": 1,
            "volumeInGb": 0,
            "containerDiskInGb": disk_gb,
            "minVcpuCount": min_cpu,
            "minMemoryInGb": min_mem,
            "gpuTypeId": gpu_id,
            "name": pod_name,
            "imageName": IMAGE_NAME,
            "dockerArgs": docker_args,
            "env": env_list,
        }
        req = urllib.request.Request(
            "https://api.runpod.io/graphql",
            data=json.dumps({"query": MUTATION, "variables": {"input": inp}}).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {rp_key}",
                "User-Agent": "Mozilla/5.0",
            },
        )
        try:
            with urllib.request.urlopen(req, timeout=30) as r:
                resp = json.loads(r.read().decode("utf-8"))
        except Exception as e:
            errors.append(f"{gpu_id} ({cloud_type}): HTTP/network error: {e}")
            continue

        if resp.get("errors"):
            msg = "; ".join(str(er.get("message", er)) for er in resp["errors"])
            errors.append(f"{gpu_id} ({cloud_type}): {msg}")
            continue

        pod = (resp.get("data") or {}).get("podFindAndDeployOnDemand")
        if pod and pod.get("id"):
            cost = float(pod.get("costPerHr") or est_price)
            machine = pod.get("machine") or {}
            print(json.dumps({
                "pod_id": pod["id"],
                "name": pod["name"],
                "mode": args.mode,
                "status": pod["desiredStatus"],
                "gpu_type": gpu_id,
                "cloud_type": cloud_type,
                "host_id": machine.get("podHostId"),
                "cost_per_hr": cost,
                "console_url": "https://www.runpod.io/console/pods",
            }, indent=2))
            return

        errors.append(f"{gpu_id} ({cloud_type}): empty pod response")

    print("FAILED to deploy on all GPU candidates:", file=sys.stderr)
    for err in errors:
        print("  -", err, file=sys.stderr)
    raise SystemExit(1)


if __name__ == "__main__":
    main()
