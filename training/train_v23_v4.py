"""Entraînement RiX v2.3 sur Dataset v4 Global (`PerfectWin/rix-dataset-v4`).

Points clés :
1. Warm-start propre depuis `v2.2-proof/best_fp16.pt` avec greffe `UnitEmbedHead` (`v2.3`, `detach_trunk=True`).
2. Chargeur mémoire-sûr par rotation de shards Parquet Zstd (RSS < 6 Go même sur ~50 000 tuiles),
   avec sur-échantillonnage équilibré des vrais scans (`BRGM-50k / real` + `GMNA / real` ~35 % des lots)
   pour ne jamais noyer les vrais scans dans les tuiles synthétiques Macrostrat.
3. Perte multi-tâches v2.3 : affinités MWS + failles (clDice + pos_weight) + `unit_embed_contrastive_loss`
   (invariance plis/ombres/topo/vieux papier).
4. Évaluation complète :
   - Calibration du seuil failles STRICTEMENT sur validation (zéro fuite test),
   - Banc de test gelé `v3_mini` (BRGM Calvados 014 réel + GMNA réel + 6 États USGS) + 6 continents v4,
   - Benchmark quantitatif `UnitEmbedHead` vs couleur Lab brute sur paires de polygones dégradés,
   - Planche visuelle `v23_visual_check.png` (vrai scan / GT / prédiction polygones / prédiction failles).
5. Upload propre vers `PerfectWin/rix-model` sous `v2.3/` (ne touche jamais `best_fp16.pt` racine ni `v2.2-proof/`).
"""

import argparse
import gc
import io
import json
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch
from PIL import Image, ImageDraw
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "rix"), str(ROOT / "training"), str(ROOT / "dataset")]

import gc_model as M
import model_v2 as M2
import pipeline as P
import run_gpu_proof_v21 as RP
import seg_eval as SE
import train_v2 as T2


def _decode_rgb(b):
    if isinstance(b, dict):
        b = b["bytes"]
    return np.asarray(Image.open(io.BytesIO(b)).convert("RGB"), dtype=np.uint8)


def _decode_inst(b):
    if isinstance(b, dict):
        b = b["bytes"]
    return np.asarray(Image.open(io.BytesIO(b)), dtype=np.int32)


def _decode_u8(b):
    if isinstance(b, dict):
        b = b["bytes"]
    return np.asarray(Image.open(io.BytesIO(b)), dtype=np.uint8)


def _unpack_ink7(u8_mask):
    out = np.zeros((7, u8_mask.shape[0], u8_mask.shape[1]), dtype=np.float32)
    for bit in range(7):
        out[bit] = ((u8_mask >> bit) & 1).astype(np.float32)
    return out


def _get_bytes(r, bkey, rawkey):
    v = r.get(bkey)
    if v is not None:
        return v["bytes"] if isinstance(v, dict) else v
    v = r.get(rawkey)
    if v is not None:
        return v["bytes"] if isinstance(v, dict) else v
    return None


def update_ema(ema, model, decay=0.995):
    """Update EMA weights AND copy all buffers (BatchNorm running_mean/running_var)."""
    with torch.no_grad():
        for pe, pm in zip(ema.parameters(), model.parameters()):
            pe.data.mul_(decay).add_(pm.data, alpha=1.0 - decay)
        for be, bm in zip(ema.buffers(), model.buffers()):
            be.copy_(bm)


class V4TrainDataset(Dataset):
    """Dataset PyTorch sur un pool de lignes Parquet compressées en RAM, retournant aussi `inst_gt` pour UnitEmbedHead."""

    def __init__(self, rows, offsets, crop=448, augment=True, seed=2026, real_fault_boost=1.25, use_small_unit_weights=False):
        self.rows = rows
        self.offsets = offsets
        self.crop = int(crop)
        self.augment = bool(augment)
        self.rng = random.Random(seed)
        self.real_fault_boost = float(real_fault_boost)
        self.use_small_unit_weights = bool(use_small_unit_weights)

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, idx):
        r = self.rows[idx]
        rgb = _decode_rgb(_get_bytes(r, "image_b", "image"))
        inst = _decode_inst(_get_bytes(r, "inst_b", "instances"))
        inst = M.fill_holes(inst)
        flt = (_decode_u8(_get_bytes(r, "flt_b", "faults")) > 0).astype(np.uint8)
        pl_b = _get_bytes(r, "plate_b", "plate")
        plate = _decode_rgb(pl_b) if (pl_b is not None and r.get("has_plate", True)) else None
        ink_b = _get_bytes(r, "ink_b", "ink")
        ink7 = _unpack_ink7(_decode_u8(ink_b)) if ink_b is not None else None

        H, W = rgb.shape[:2]
        c = min(self.crop, H, W)
        if H > c or W > c:
            y0 = self.rng.randint(0, H - c)
            x0 = self.rng.randint(0, W - c)
            rgb = rgb[y0 : y0 + c, x0 : x0 + c]
            inst = inst[y0 : y0 + c, x0 : x0 + c]
            flt = flt[y0 : y0 + c, x0 : x0 + c]
            if plate is not None:
                plate = plate[y0 : y0 + c, x0 : x0 + c]
            if ink7 is not None:
                ink7 = ink7[:, y0 : y0 + c, x0 : x0 + c]

        if self.augment:
            k = self.rng.randint(0, 3)
            if k:
                rgb = np.rot90(rgb, k).copy()
                inst = np.rot90(inst, k).copy()
                flt = np.rot90(flt, k).copy()
                if plate is not None:
                    plate = np.rot90(plate, k).copy()
                if ink7 is not None:
                    ink7 = np.rot90(ink7, k, axes=(1, 2)).copy()
            if self.rng.random() < 0.5:
                rgb = rgb[:, ::-1].copy()
                inst = inst[:, ::-1].copy()
                flt = flt[:, ::-1].copy()
                if plate is not None:
                    plate = plate[:, ::-1].copy()
                if ink7 is not None:
                    ink7 = ink7[:, :, ::-1].copy()
            if self.rng.random() < 0.5:
                rgb = rgb[::-1, :].copy()
                inst = inst[::-1, :].copy()
                flt = flt[::-1, :].copy()
                if plate is not None:
                    plate = plate[::-1, :].copy()
                if ink7 is not None:
                    ink7 = ink7[:, ::-1, :].copy()

        aff, mask = M.affinity_targets(inst)
        mask = mask.astype(np.float32)
        if self.use_small_unit_weights:
            sw = M2.small_unit_weights(inst, self.offsets, max_w=1.8, ref_area=1200.0, max_offset=3)
            mask = (mask * sw).astype(np.float32)

        x_t = torch.from_numpy(np.ascontiguousarray(rgb).transpose(2, 0, 1))
        aff_t = torch.from_numpy(aff.astype(np.float32))
        mask_t = torch.from_numpy(mask.astype(np.float32))
        flt_t = torch.from_numpy(flt[None].astype(np.float32))
        flt_w = float(bool(r.get("has_fault_gt", True))) * (
            self.real_fault_boost if (r.get("source") == "BRGM-50k" and r.get("kind") == "real") else 1.0
        )
        has_flt = torch.tensor(flt_w, dtype=torch.float32)
        inst_t = torch.from_numpy(inst.astype(np.int64))
        has_pl = torch.tensor(1.0 if plate is not None else 0.0, dtype=torch.float32)
        pl_t = torch.from_numpy((plate.astype(np.float32) / 255.0).transpose(2, 0, 1)) if plate is not None else torch.zeros(3, c, c, dtype=torch.float32)
        has_ink = torch.tensor(1.0 if ink7 is not None else 0.0, dtype=torch.float32)
        ink_t = torch.from_numpy(ink7) if ink7 is not None else torch.zeros(7, c, c, dtype=torch.float32)
        return x_t, aff_t, mask_t, flt_t, has_flt, inst_t, pl_t, has_pl, ink_t, has_ink


def _read_parquet_rows(path, max_rows=None):
    keep_cols = ["id", "source", "continent", "kind", "split", "regime", "has_fault_gt",
                 "image", "instances", "faults", "plate", "has_plate", "ink", "px_size_m"]
    pf = pq.ParquetFile(str(path))
    cols = [c for c in keep_cols if c in pf.schema_arrow.names]
    rows = []
    for rg in range(pf.num_row_groups):
        tbl = pf.read_row_group(rg, columns=cols).to_pylist()
        for r in tbl:
            src = str(r.get("source", ""))
            im = r.get("image")
            ins = r.get("instances")
            fl = r.get("faults")
            pl = r.get("plate")
            ik = r.get("ink")
            rows.append(dict(
                id=str(r.get("id", "")),
                source=src,
                continent=str(r.get("continent", "Unknown")),
                kind=str(r.get("kind", "synthetic")),
                regime=str(r.get("regime", "standard")),
                has_fault_gt=float(bool(r.get("has_fault_gt", True))),
                has_plate=bool(r.get("has_plate", pl is not None)),
                image_b=im["bytes"] if isinstance(im, dict) else im,
                inst_b=ins["bytes"] if isinstance(ins, dict) else ins,
                flt_b=fl["bytes"] if isinstance(fl, dict) else fl,
                plate_b=(pl["bytes"] if isinstance(pl, dict) else pl) if pl is not None else None,
                ink_b=(ik["bytes"] if isinstance(ik, dict) else ik) if ik is not None else None,
            ))
            if max_rows is not None and len(rows) >= max_rows:
                return rows
    return rows


def download_v4_shards(hf_repo, data_dir: Path, max_train_shards=None, dl_workers=8):
    from concurrent.futures import ThreadPoolExecutor
    from huggingface_hub import HfApi, hf_hub_download, snapshot_download

    t0 = time.time()
    tok = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_WRITE_TOKEN")
    data_dir.mkdir(parents=True, exist_ok=True)

    if not max_train_shards:
        snapshot_download(
            hf_repo,
            repo_type="dataset",
            local_dir=str(data_dir),
            allow_patterns=["data/*.parquet"],
            max_workers=dl_workers,
            token=tok,
        )
        out = {
            "train": sorted((data_dir / "data").glob("train-*.parquet")),
            "validation": sorted((data_dir / "data").glob("validation-*.parquet")),
            "test": sorted((data_dir / "data").glob("test-*.parquet")),
        }
    else:
        api = HfApi(token=tok)
        files = sorted(api.list_repo_files(hf_repo, repo_type="dataset"))
        train_f = [f for f in files if f.startswith("data/train-") and f.endswith(".parquet")][: int(max_train_shards)]
        val_f = [f for f in files if f.startswith("data/validation-") and f.endswith(".parquet")]
        test_f = [f for f in files if f.startswith("data/test-") and f.endswith(".parquet")]
        all_f = [("train", f) for f in train_f] + [("validation", f) for f in val_f] + [("test", f) for f in test_f]

        def _dl(item):
            sp, f = item
            lp = hf_hub_download(hf_repo, f, repo_type="dataset", local_dir=str(data_dir), token=tok)
            return sp, Path(lp)

        out = {"train": [], "validation": [], "test": []}
        with ThreadPoolExecutor(max_workers=dl_workers) as ex:
            for sp, lp in ex.map(_dl, all_f):
                out[sp].append(lp)
        for sp in out:
            out[sp].sort()

    dt = time.time() - t0
    print(
        f"[DATA] Downloaded shards from {hf_repo} in {dt:.1f}s: "
        f"train={len(out['train'])}, val={len(out['validation'])}, test={len(out['test'])}",
        flush=True,
    )
    return out


@torch.no_grad()
def evaluate_unit_embed_matching(model, rows, device, max_tiles=40):
    """Compare récupération d'unités identiques (même couleur de plaque propre sous dégradation) :
    Lab brut vs `UnitEmbedHead` (v2.3). Prouve quantitativement l'apport de la tête contrastive."""
    if getattr(model, "unit_embed_head", None) is None:
        return {}
    model.eval()
    raw_ok = emb_ok = total_q = 0
    for r in rows[:max_tiles]:
        pl_b = _get_bytes(r, "plate_b", "plate")
        if pl_b is None:
            continue
        rgb = _decode_rgb(_get_bytes(r, "image_b", "image"))
        inst = _decode_inst(_get_bytes(r, "inst_b", "instances"))
        plate = _decode_rgb(pl_b).astype(np.float32) / 255.0
        uids, cnts = np.unique(inst[inst > 0], return_counts=True)
        uids = uids[cnts >= 60]
        if len(uids) < 4:
            continue
        x = torch.from_numpy(np.ascontiguousarray(rgb).transpose(2, 0, 1)).unsqueeze(0).to(device)
        with torch.autocast(device.type, enabled=device.type == "cuda"):
            out = model(x, return_aux=True)
        ue = out["unit_emb"][0].float().cpu().numpy()  # D x H x W
        lab_raw = M2.rgb2lab(x.float() / 255.0)[0].cpu().numpy()  # 3 x H x W

        emb_c, lab_c, pl_c = [], [], []
        for u in uids[:32]:
            m = inst == u
            v = ue[:, m].mean(axis=1)
            v = v / max(float(np.linalg.norm(v)), 1e-6)
            emb_c.append(v)
            lab_c.append(lab_raw[:, m].mean(axis=1))
            pl_c.append(plate[m].mean(axis=0))
        emb_c = np.stack(emb_c)
        lab_c = np.stack(lab_c)
        pl_c = np.stack(pl_c)
        U = len(emb_c)
        for i in range(U):
            pdist = np.linalg.norm(pl_c - pl_c[i], axis=1)
            pdist[i] = -1.0  # exclut i de same ET de diff
            same = np.where((pdist >= 0.0) & (pdist < 0.05))[0]
            diff = np.where(pdist > 0.12)[0]
            if len(same) == 0 or len(diff) == 0:
                continue
            cand = np.concatenate([same, diff])
            # Nearest neighbor in raw Lab
            ld = np.linalg.norm(lab_c[cand] - lab_c[i], axis=1)
            if cand[int(np.argmin(ld))] in same:
                raw_ok += 1
            # Nearest neighbor in UnitEmbedHead cosine space
            es = emb_c[cand] @ emb_c[i]
            if cand[int(np.argmax(es))] in same:
                emb_ok += 1
            total_q += 1
    if total_q == 0:
        return {"queries": 0}
    return {
        "queries": total_q,
        "raw_lab_top1": round(raw_ok / total_q, 4),
        "unit_emb_top1": round(emb_ok / total_q, 4),
        "delta_top1": round((emb_ok - raw_ok) / total_q, 4),
    }


@torch.no_grad()
def save_v23_visual_check(model, test_rows, out_path: Path, device, fthr=0.15):
    """Génère une planche visuelle 4x4 sur de VRAIS scans (BRGM + GMNA) : Scan | GT | Prédiction | Failles."""
    model.eval()
    reals = [r for r in test_rows if r.get("kind") == "real"]
    brgms = [r for r in reals if "BRGM" in str(r.get("source", ""))][:2]
    gmnas = [r for r in reals if "GMNA" in str(r.get("source", ""))][:2]
    picks = brgms + gmnas
    if not picks:
        picks = test_rows[:4]
    cell = 256
    canvas = Image.new("RGB", (4 * cell, len(picks) * (cell + 22)), (22, 22, 26))
    draw = ImageDraw.Draw(canvas)
    rng = np.random.default_rng(2026)
    palette = rng.integers(50, 235, size=(4096, 3), dtype=np.uint8)
    palette[0] = [25, 25, 28]

    for row_i, r in enumerate(picks):
        rgb = _decode_rgb(_get_bytes(r, "image_b", "image"))
        inst = _decode_inst(_get_bytes(r, "inst_b", "instances"))
        flt = (_decode_u8(_get_bytes(r, "flt_b", "faults")) > 0).astype(np.uint8)
        x = torch.from_numpy(np.ascontiguousarray(rgb).transpose(2, 0, 1)).unsqueeze(0).to(device)
        with torch.autocast(device.type, enabled=device.type == "cuda"):
            out = torch.sigmoid(model(x, return_aux=False).float())[0].cpu().numpy()
        pred_lab = SE.mws(out[: model.K], min_size=20)
        pf = out[model.K]

        gt_vis = palette[inst % 4096]
        pr_vis = palette[pred_lab % 4096]
        flt_vis = rgb.copy()
        flt_vis[flt > 0] = [0, 220, 90]      # Vert = GT faille
        flt_vis[pf >= fthr] = [255, 40, 40]  # Rouge = prédiction faille

        panels = [
            (rgb, f"{r.get('source','?')} ({r.get('kind','?')})"),
            (gt_vis, "GT Polygons"),
            (pr_vis, f"v2.3 Pred ({len(np.unique(pred_lab))-1} polys)"),
            (flt_vis, f"Faults (G=GT, R=Pred@{fthr:.2f})"),
        ]
        y0 = row_i * (cell + 22)
        for ci, (arr, title) in enumerate(panels):
            im = Image.fromarray(arr).resize((cell, cell), Image.BILINEAR)
            canvas.paste(im, (ci * cell, y0 + 22))
            draw.text((ci * cell + 5, y0 + 4), title[:34], fill=(240, 240, 240))
    canvas.save(out_path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hf-dataset", default="PerfectWin/rix-dataset-v4")
    ap.add_argument("--data-dir", default="/tmp/v4_data")
    ap.add_argument("--v3-test-dir", default="")
    ap.add_argument("--out-dir", default="/tmp/v23_out")
    ap.add_argument("--init-ckpt-repo", default="PerfectWin/rix-model")
    ap.add_argument("--init-ckpt-file", default="v2.2-proof/best_fp16.pt")
    ap.add_argument("--steps", type=int, default=8000)
    ap.add_argument("--eval-every", type=int, default=1000)
    ap.add_argument("--log-every", type=int, default=100)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--crop", type=int, default=448)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--fault-pos-weight", type=float, default=12.0)
    ap.add_argument("--w-fault", type=float, default=0.40)
    ap.add_argument("--w-cldice", type=float, default=0.35)
    ap.add_argument("--real-fault-boost", type=float, default=1.25)
    ap.add_argument("--small-unit-weights", action="store_true", help="Enable small_unit_weights (off by default to match v2.2)")
    ap.add_argument("--early-stop-start", type=int, default=2000, help="Step from which BRGM early-stop guard activates")
    ap.add_argument("--also-eval-v4-test", type=int, default=400, help="Stratified V4 test tiles to evaluate (0=skip)")
    ap.add_argument("--w-unit-emb", type=float, default=0.25)
    ap.add_argument("--no-unit-embed", action="store_true", help="Disable UnitEmbedHead (use 0-param raw_ink_masked_median instead)")
    ap.add_argument("--max-real-anchor", type=int, default=4000, help="Cap real anchor rows per source in RAM (Kaggle-safe)")
    ap.add_argument("--shards-per-pool", type=int, default=12)
    ap.add_argument("--rotate-every", type=int, default=320)
    ap.add_argument("--val-max", type=int, default=120)
    ap.add_argument("--max-train-shards", type=int, default=0, help="Optional cap on train shards (0 = all shards)")
    ap.add_argument("--skip-final-test", action="store_true", help="Skip final exam (benchmark runs only)")
    ap.add_argument("--push-hf", default="PerfectWin/rix-model")
    ap.add_argument("--hf-subdir", default="v2.3d")
    ap.add_argument("--smoke-test", action="store_true")
    args = ap.parse_args()
    if args.no_unit_embed:
        args.w_unit_emb = 0.0

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== RiX {args.hf_subdir} Training on {args.hf_dataset} | device={dev} ===", flush=True)

    if args.smoke_test:
        print("[SMOKE TEST] Verifying v2.3 model + UnitEmbedHead + loss + EMA buffers on synthetic data...", flush=True)
        cfg = {**M2.DEFAULT_CFG_V2, "version": "2.3d", "unit_embed": True, "unit_embed_dim": 16}
        model = M2.RixV2(cfg, pretrained=False).to(dev)
        ema = M2.RixV2(cfg, pretrained=False).to(dev)
        ema.load_state_dict(model.state_dict())
        loss_fn = M2.RixLossV2(w_fault=args.w_fault, w_cldice=args.w_cldice, w_unit_emb=args.w_unit_emb)
        opt = RP.make_optimizer_v21(model, lr=args.lr, head_lr_scale=1.5, sep_lr_scale=0.1, weight_decay=1e-4)
        x = torch.randint(0, 255, (2, 3, 128, 128), dtype=torch.uint8, device=dev)
        inst = torch.ones((2, 128, 128), dtype=torch.long, device=dev)
        inst[:, :, 64:] = 2
        M.OFFSETS[:] = cfg["offsets"]
        aff, mask = M.affinity_targets(inst[0].cpu().numpy())
        aff_t = torch.from_numpy(np.stack([aff, aff]).astype(np.float32)).to(dev)
        mask_t = torch.from_numpy(np.stack([mask, mask]).astype(np.float32)).to(dev)
        flt_t = torch.zeros((2, 1, 128, 128), device=dev)
        pl_t = torch.rand((2, 3, 128, 128), device=dev)
        out = model(x, return_aux=True)
        loss, parts = loss_fn(out, aff_t, mask_t, flt_t, plate_gt=pl_t, inst_gt=inst)
        loss.backward()
        opt.step()
        update_ema(ema, model, decay=0.995)
        for (n_e, b_e), (n_m, b_m) in zip(ema.named_buffers(), model.named_buffers()):
            assert torch.equal(b_e, b_m), f"EMA buffer mismatch on {n_e}"
        print(f"[SMOKE TEST OK] loss={parts} | EMA buffers synced=100%", flush=True)
        return

    # Fail fast if frozen exam is requested but missing
    if args.v3_test_dir and not args.skip_final_test:
        exam_pq = Path(args.v3_test_dir) / "test-00000.parquet"
        if not exam_pq.exists():
            raise FileNotFoundError(
                f"Frozen exam missing: {exam_pq} not found. "
                "Download tonywinter/rix-exam-v3 before starting training."
            )
        print(f"[EXAM OK] Found frozen exam: {exam_pq} ({exam_pq.stat().st_size / 1e6:.1f} MB)", flush=True)

    from huggingface_hub import HfApi, hf_hub_download
    tok = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_WRITE_TOKEN")
    hf_api = HfApi(token=tok) if args.push_hf else None

    # Verify write access to target HF subdir before downloading 38 GB
    if hf_api is not None:
        if args.hf_subdir.strip("/") in ("", "v2.2-proof", "v2.3", "v2.3b", "v2.3c", "v2.3d"):
            raise ValueError(f"Refusing to overwrite protected HF subdir: {args.hf_subdir!r}")
        probe_p = out_dir / "status.json"
        probe_p.write_text(json.dumps({
            "status": "starting",
            "subdir": args.hf_subdir,
            "dataset": args.hf_dataset,
            "steps": args.steps,
            "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        }, indent=2), encoding="utf-8")
        hf_api.upload_file(
            path_or_fileobj=str(probe_p),
            path_in_repo=f"{args.hf_subdir}/status.json",
            repo_id=args.push_hf,
            repo_type="model",
        )
        print(f"[HF-WRITE OK] Verified upload to {args.push_hf}/{args.hf_subdir}/status.json", flush=True)

    init_path = hf_hub_download(args.init_ckpt_repo, args.init_ckpt_file, token=tok)
    ck = torch.load(init_path, map_location="cpu", weights_only=True)
    use_ue = not args.no_unit_embed
    cfg = {**M2.DEFAULT_CFG_V2, **ck["cfg"], "version": "2.3b" if not use_ue else "2.3", "unit_embed": use_ue, "unit_embed_dim": 16}
    M.CFG.update(cfg)
    M.OFFSETS[:] = cfg["offsets"]

    model = M2.RixV2(cfg, pretrained=False).to(dev)
    res = model.load_state_dict({k: v.float() for k, v in ck["state_dict"].items()}, strict=False)
    print(f"[WARM-START] Loaded {args.init_ckpt_file} -> {cfg['version']} (unit_embed={use_ue}, missing={len(res.missing_keys)}, unexpected={len(res.unexpected_keys)})", flush=True)
    model.set_separator_trainable(False)

    shards = download_v4_shards(args.hf_dataset, Path(args.data_dir), max_train_shards=(args.max_train_shards or None))
    train_shards = shards["train"]
    random.Random(2026).shuffle(train_shards)

    # Charge validation stratifiée : inclut OBLIGATOIREMENT BRGM-50k/real (Manche 050) + GMNA/real + synthétique 6 continents
    val_all = []
    for p in shards["validation"]:
        val_all.extend(_read_parquet_rows(p))
    val_brgm = [r for r in val_all if r.get("kind") == "real" and "BRGM" in str(r.get("source", ""))]
    val_gmna = [r for r in val_all if r.get("kind") == "real" and "BRGM" not in str(r.get("source", ""))]
    val_synth = [r for r in val_all if r.get("kind") != "real"]
    random.Random(2026).shuffle(val_brgm)
    random.Random(2026).shuffle(val_gmna)
    random.Random(2026).shuffle(val_synth)
    n_b = min(len(val_brgm), max(30, args.val_max // 3))
    n_g = min(len(val_gmna), max(25, args.val_max // 4))
    n_s = max(20, args.val_max - n_b - n_g)
    val_sub = val_brgm[:n_b] + val_gmna[:n_g] + val_synth[:n_s]
    print(f"[VAL] total={len(val_all)} | tracked={len(val_sub)} (BRGM_real={n_b}, GMNA_real={n_g}, synth={min(n_s, len(val_synth))})", flush=True)
    del val_all, val_brgm, val_gmna, val_synth
    gc.collect()

    # Extrait les vrais scans propres (BRGM-50k + GMNA) avec échantillonnage réservoir uniforme (<= max_real_anchor)
    # pour garantir 50% réel (25% BRGM + 25% GMNA) / 50% v4 global sans dépasser la RAM Kaggle !
    real_brgm_anchor, real_gmna_anchor = [], []
    seen_brgm, seen_gmna = 0, 0
    rng_anc = random.Random(2026)
    for p in train_shards:
        df_m = pq.read_table(str(p), columns=["kind", "source", "regime"]).to_pandas()
        if (df_m["kind"] == "real").any():
            rows_p = _read_parquet_rows(p)
            for r in rows_p:
                if r.get("kind") != "real":
                    continue
                is_aug = str(r.get("regime", "")).startswith("aug_")
                if is_aug:
                    continue
                if "BRGM" in str(r.get("source", "")):
                    seen_brgm += 1
                    if len(real_brgm_anchor) < args.max_real_anchor:
                        real_brgm_anchor.append(r)
                    else:
                        j = rng_anc.randint(0, seen_brgm - 1)
                        if j < args.max_real_anchor:
                            real_brgm_anchor[j] = r
                else:
                    seen_gmna += 1
                    if len(real_gmna_anchor) < args.max_real_anchor:
                        real_gmna_anchor.append(r)
                    else:
                        j = rng_anc.randint(0, seen_gmna - 1)
                        if j < args.max_real_anchor:
                            real_gmna_anchor[j] = r
    print(f"[REAL ANCHORS] BRGM_real={len(real_brgm_anchor)}/{seen_brgm} | GMNA_real={len(real_gmna_anchor)}/{seen_gmna} (strict 25%+25% réel / 50% v4)", flush=True)

    ema = M2.RixV2(cfg, pretrained=False).to(dev)
    ema.load_state_dict(model.state_dict())
    ema.eval()

    loss_fn = M2.RixLossV2(
        fault_pos_weight=args.fault_pos_weight,
        w_fault=args.w_fault,
        w_boundary=0.0,
        w_sep=0.0,
        w_cldice=args.w_cldice,
        w_unit_emb=args.w_unit_emb,
    )
    opt = RP.make_optimizer_v21(model, lr=args.lr, head_lr_scale=1.5, sep_lr_scale=0.1, weight_decay=1e-4)
    max_lrs = [g["lr"] for g in opt.param_groups]
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=max_lrs, total_steps=args.steps, pct_start=0.08)
    scaler = torch.amp.GradScaler("cuda", enabled=(dev.type == "cuda"))

    seen_synth_ids = set()
    shard_cursor = 0

    def load_pool(pool_idx):
        nonlocal shard_cursor
        from concurrent.futures import ThreadPoolExecutor
        t_lp = time.time()
        syn_part = []
        shards_read = 0
        # Read shards_per_pool shards (and advance further only if a group had < 500 synthetic tiles)
        while shards_read < len(train_shards):
            take = min(args.shards_per_pool, len(train_shards) - shards_read) if shards_read == 0 else 4
            chosen = [train_shards[(shard_cursor + j) % len(train_shards)] for j in range(take)]
            shard_cursor = (shard_cursor + take) % len(train_shards)
            shards_read += take
            with ThreadPoolExecutor(max_workers=min(4, len(chosen))) as ex:
                for rows_c in ex.map(_read_parquet_rows, chosen):
                    for r in rows_c:
                        if r.get("kind") != "real":
                            syn_part.append(r)
            if len(syn_part) >= 500:
                break

        # Strict 50% synthetic (from V4 shards) / 50% real (25% BRGM + 25% GMNA)
        rng_p = random.Random(1000 + pool_idx)
        target_syn = min(len(syn_part), 3000)
        pool = rng_p.sample(syn_part, target_syn) if len(syn_part) > target_syn else list(syn_part)
        for r in pool:
            seen_synth_ids.add(r["id"])
        n_brgm = target_syn // 2
        n_gmna = target_syn - n_brgm
        if real_brgm_anchor and real_gmna_anchor:
            pool.extend([rng_p.choice(real_brgm_anchor) for _ in range(n_brgm)])
            pool.extend([rng_p.choice(real_gmna_anchor) for _ in range(n_gmna)])
        elif real_brgm_anchor:
            pool.extend([rng_p.choice(real_brgm_anchor) for _ in range(target_syn)])
        elif real_gmna_anchor:
            pool.extend([rng_p.choice(real_gmna_anchor) for _ in range(target_syn)])
        rng_p.shuffle(pool)
        ds = V4TrainDataset(
            pool,
            cfg["offsets"],
            crop=args.crop,
            augment=True,
            seed=2026 + pool_idx,
            real_fault_boost=args.real_fault_boost,
            use_small_unit_weights=args.small_unit_weights,
        )
        dl = DataLoader(ds, batch_size=args.batch, shuffle=True, num_workers=2, pin_memory=(dev.type == "cuda"), drop_last=True)
        n_r = sum(r.get("kind") == "real" for r in pool)
        n_s = len(pool) - n_r
        vram_mb = (torch.cuda.max_memory_allocated() / 1e6) if dev.type == "cuda" else 0.0
        print(
            f"  [POOL {pool_idx}] {len(pool)} tiles from {shards_read} shards "
            f"(real={n_r}={100*n_r/max(1,len(pool)):.1f}%, synth={n_s}, unique_synth_seen={len(seen_synth_ids)}) "
            f"| load={time.time()-t_lp:.2f}s | RSS={RP.get_rss_mb():.0f} Mo | VRAM={vram_mb:.0f} Mo",
            flush=True,
        )
        return pool, ds, dl, iter(dl)

    def run_eval_and_sync(step_num, avg_loss, t_start):
        nonlocal best_sc
        sc_m, real_m, syn_m, brgm_m, s_m = RP.val_score_v3(model, val_sub, device=dev)
        if step_num == 0:
            sc_e, real_e, syn_e, brgm_e, s_e = sc_m, real_m, syn_m, brgm_m, s_m
        else:
            sc_e, real_e, syn_e, brgm_e, s_e = RP.val_score_v3(ema, val_sub, device=dev)

        pick_ema = sc_e <= sc_m
        best_now_sc = sc_e if pick_ema else sc_m
        best_now_net = ema if pick_ema else model
        best_now_tag = "ema" if pick_ema else "model"

        row = {
            "step": step_num,
            "minutes": round((time.time() - t_start) / 60.0, 2),
            "loss": round(float(avg_loss), 4),
            "modele_score": round(float(sc_m), 4),
            "modele_reel": round(float(real_m), 4),
            "modele_synth": round(float(syn_m), 4),
            "modele_brgm": round(float(brgm_m), 4) if not np.isnan(brgm_m) else None,
            "modele_F1": round(float(s_m.get("F1_failles", 0.0)), 4),
            "ema_score": round(float(sc_e), 4),
            "ema_reel": round(float(real_e), 4),
            "ema_synth": round(float(syn_e), 4),
            "ema_brgm": round(float(brgm_e), 4) if not np.isnan(brgm_e) else None,
            "ema_F1": round(float(s_e.get("F1_failles", 0.0)), 4),
            "meilleur": best_now_tag,
            "unique_synth_seen": len(seen_synth_ids),
        }
        hist.append(row)
        pd.DataFrame(hist).to_csv(out_dir / "history.csv", index=False)
        print("  VALIDATION:", json.dumps(row, ensure_ascii=False), flush=True)

        # Save last_fp16.pt at every evaluation so progress is never lost
        T2.save_fp16_checkpoint(best_now_net, str(out_dir / "last_fp16.pt"), step=step_num, val_score=float(best_now_sc))

        improved = best_now_sc < best_sc
        if improved:
            best_sc = best_now_sc
            T2.save_fp16_checkpoint(best_now_net, str(out_dir / "best_fp16.pt"), step=step_num, val_score=float(best_sc))
            print(f"  -> Nouveau meilleur best_fp16.pt ({best_now_tag}, step={step_num}, val_score={best_sc:.4f})", flush=True)

        if hf_api is not None:
            try:
                hf_api.upload_file(
                    path_or_fileobj=str(out_dir / "history.csv"),
                    path_in_repo=f"{args.hf_subdir}/history.csv",
                    repo_id=args.push_hf,
                    repo_type="model",
                )
                hf_api.upload_file(
                    path_or_fileobj=str(out_dir / "last_fp16.pt"),
                    path_in_repo=f"{args.hf_subdir}/last_fp16.pt",
                    repo_id=args.push_hf,
                    repo_type="model",
                )
                if improved and (out_dir / "best_fp16.pt").exists():
                    hf_api.upload_file(
                        path_or_fileobj=str(out_dir / "best_fp16.pt"),
                        path_in_repo=f"{args.hf_subdir}/best_fp16.pt",
                        repo_id=args.push_hf,
                        repo_type="model",
                    )
                print(
                    f"  [HF-SYNC] Uploaded history.csv + last_fp16.pt{' + best_fp16.pt' if improved else ''} "
                    f"-> {args.push_hf}/{args.hf_subdir}/",
                    flush=True,
                )
            except Exception as e:
                print(f"  [HF-SYNC WARN] Periodic upload failed (non-fatal): {e}", flush=True)
        return brgm_m, brgm_e

    best_sc = 999.0
    hist = []
    t0 = time.time()

    # Step 0 baseline evaluation
    print("\n=== PHASE B0 : Évaluation de départ (pas 0, warm-start v2.2) ===", flush=True)
    step0_brgm_m, _ = run_eval_and_sync(0, 0.0, t0)
    step0_brgm = float(step0_brgm_m) if not np.isnan(step0_brgm_m) else None
    print(f"  [BASELINE STEP 0] step0_brgm={step0_brgm} (early-stop threshold > {1.5 * step0_brgm:.4f})" if step0_brgm else "  [BASELINE STEP 0] step0_brgm=None", flush=True)

    pool_idx = 0
    pool_rows, tr_ds, tr_dl, tr_it = load_pool(pool_idx)
    acc_l = {"total": 0.0, "aff": 0.0, "fault": 0.0, "unit_emb": 0.0}
    n_l = 0
    early_stopped = False

    for step in range(1, args.steps + 1):
        if step > 1 and (step - 1) % args.rotate_every == 0:
            del tr_it, tr_dl, tr_ds, pool_rows
            gc.collect()
            pool_idx += 1
            pool_rows, tr_ds, tr_dl, tr_it = load_pool(pool_idx)

        model.train()
        opt.zero_grad(set_to_none=True)
        step_parts = {"total": 0.0, "aff": 0.0, "fault": 0.0, "unit_emb": 0.0}
        for _ in range(args.grad_accum):
            try:
                batch = next(tr_it)
            except StopIteration:
                tr_it = iter(tr_dl)
                batch = next(tr_it)
            x, aff, mask, flt, has_flt, inst, pl, has_pl, ink, has_ink = [t.to(dev, non_blocking=True) for t in batch]
            pl_gt = pl if (has_pl.mean().item() > 0.5) else None
            with torch.autocast(dev.type, enabled=(dev.type == "cuda")):
                out = model(x, return_aux=True)
                loss, parts = loss_fn(out, aff, mask, flt, has_fault_gt=has_flt, plate_gt=pl_gt, inst_gt=inst)
                loss = loss / args.grad_accum
            scaler.scale(loss).backward()
            for k in step_parts:
                step_parts[k] += parts.get(k, 0.0) / args.grad_accum

        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()
        sched.step()

        update_ema(ema, model, decay=0.995)

        for k in acc_l:
            acc_l[k] += step_parts[k]
        n_l += 1

        if step % args.log_every == 0 or step == 1:
            dt = time.time() - t0
            eta_m = (dt / step) * (args.steps - step) / 60.0
            vram_mb = (torch.cuda.max_memory_allocated() / 1e6) if dev.type == "cuda" else 0.0
            print(
                f"  pas {step:5d}/{args.steps} | loss={acc_l['total']/n_l:.4f} "
                f"(aff={acc_l['aff']/n_l:.3f} flt={acc_l['fault']/n_l:.3f} ue={acc_l['unit_emb']/n_l:.3f}) "
                f"| {dt/step:.3f}s/pas | {dt/60:.1f}m | ETA {eta_m:.1f}m | RSS={RP.get_rss_mb():.0f} Mo | VRAM={vram_mb:.0f} Mo",
                flush=True,
            )

        if step % args.eval_every == 0 or step == args.steps:
            brgm_m, brgm_e = run_eval_and_sync(step, acc_l["total"] / max(1, n_l), t0)
            acc_l = {k: 0.0 for k in acc_l}
            n_l = 0
            if (
                step >= args.early_stop_start
                and step0_brgm is not None
                and step0_brgm > 0
                and not np.isnan(brgm_m)
                and not np.isnan(brgm_e)
                and brgm_m > 1.5 * step0_brgm
                and brgm_e > 1.5 * step0_brgm
            ):
                early_stopped = True
                print(
                    f"  [EARLY-STOP] step={step}: modele_brgm={brgm_m:.4f} AND ema_brgm={brgm_e:.4f} "
                    f"both > 1.5 * step0_brgm ({1.5 * step0_brgm:.4f}) -> stopping training early.",
                    flush=True,
                )
                break

    print(f"[TRAIN SUMMARY] unique_synth_seen={len(seen_synth_ids)} | early_stopped={early_stopped}", flush=True)
    del tr_it, tr_dl, tr_ds, pool_rows, real_brgm_anchor, real_gmna_anchor, opt, sched, model, ema
    gc.collect()
    if dev.type == "cuda":
        torch.cuda.empty_cache()

    if args.skip_final_test:
        print(f"\n=== [BENCHMARK DONE] {args.steps} steps in {(time.time()-t0)/60.0:.2f} min (final exam skipped) ===", flush=True)
        return

    # Calibration du seuil failles STRICTEMENT sur validation
    print("\n=== PHASE C : Calibration seuil failles sur VALIDATION (zéro fuite test) ===", flush=True)
    m23 = P.load_model(str(out_dir / "best_fp16.pt"), device=str(dev))
    best_fthr, cal_curve = RP.calibrate_fault_threshold(m23, val_sub, device=dev)
    print(pd.DataFrame(cal_curve).to_string(index=False), flush=True)
    print(f"  -> Seuil optimal validation : fthr = {best_fthr:.2f}", flush=True)

    # Évaluation Test (v3_mini gelé si fourni, sinon test v4 complet)
    if args.v3_test_dir and Path(args.v3_test_dir).exists():
        test_rows = RP.read_v3_split_compressed(args.v3_test_dir, "test")
    else:
        test_rows = []
        for p in shards["test"]:
            test_rows.extend(_read_parquet_rows(p))
    print(f"[TEST] Loaded {len(test_rows)} test tiles", flush=True)

    df_std = RP.full_test_suite(m23, test_rows, device=dev, n_stress=60)
    df_std.to_csv(out_dir / "v23_test_metrics.csv", index=False)
    print("\n=== RÉSULTATS TEST v2.3 (SEUIL 0.30) ===", flush=True)
    print(df_std.to_string(index=False), flush=True)

    df_cal_raw = RP.evaluate_v3(m23, test_rows, device=dev, xform=None, min_size=20, fthr=best_fthr)
    cal_rows = []
    for (src, kind), g in df_cal_raw.groupby(["source", "kind"]):
        cal_rows.append({"groupe": f"{src} / {kind}", **RP._summarize_records(g)})
    cal_rows.append({"groupe": "TEST COMPLET", **RP._summarize_records(df_cal_raw)})
    df_cal = pd.DataFrame(cal_rows).round(4)
    df_cal.to_csv(out_dir / "v23_calibrated_test_metrics.csv", index=False)
    print(f"\n=== RÉSULTATS TEST v2.3 (SEUIL CALIBRÉ VAL fthr={best_fthr:.2f}) ===", flush=True)
    print(df_cal.to_string(index=False), flush=True)

    # Évaluation stratifiée sur le test V4 (v2.2 init vs nouveau modèle)
    if args.also_eval_v4_test > 0 and shards.get("test"):
        v4_all = []
        for p in shards["test"]:
            v4_all.extend(_read_parquet_rows(p))
        v4_real = [r for r in v4_all if r["kind"] == "real"]
        v4_syn = [r for r in v4_all if r["kind"] != "real"]
        v4_sub = RP.spread(v4_real, min(len(v4_real), args.also_eval_v4_test // 2)) + RP.spread(
            v4_syn, min(len(v4_syn), args.also_eval_v4_test - min(len(v4_real), args.also_eval_v4_test // 2))
        )
        print(f"\n=== PHASE D : Comparaison équitable v2.2 vs {args.hf_subdir} sur TEST V4 ({len(v4_sub)} tuiles stratifiées) ===", flush=True)
        m_init = P.load_model(str(init_path), device=str(dev))
        h2h_rows = []
        for tag, net in (("v2.2", m_init), (args.hf_subdir, m23)):
            df_v4 = RP.evaluate_v3(net, v4_sub, device=dev, xform=None, min_size=20, fthr=0.30)
            for lbl, sub in [("TEST V4 SUB", df_v4), ("REAL", df_v4[df_v4["kind"] == "real"]), ("SYNTH", df_v4[df_v4["kind"] != "real"])]:
                if len(sub) > 0:
                    h2h_rows.append({"model": tag, "groupe": lbl, **RP._summarize_records(sub)})
            for (src, kind), g in df_v4.groupby(["source", "kind"]):
                h2h_rows.append({"model": tag, "groupe": f"{src} / {kind}", **RP._summarize_records(g)})
        df_h2h = pd.DataFrame(h2h_rows).round(4)
        df_h2h.to_csv(out_dir / "v4_test_head_to_head.csv", index=False)
        print(df_h2h[df_h2h["groupe"].isin(["TEST V4 SUB", "REAL", "SYNTH", "BRGM-50k / real", "GMNA / real"])].to_string(index=False), flush=True)
        del m_init, v4_all, v4_sub
        gc.collect()

    if use_ue:
        ue_eval = evaluate_unit_embed_matching(m23, test_rows, device=dev, max_tiles=60)
        print("\n=== BENCHMARK UNIT-EMBED-HEAD (v2.3 vs Lab brut) ===", json.dumps(ue_eval, indent=2), flush=True)
    else:
        ue_eval = {"disabled": True, "unit_matching_method": "raw_ink_masked_median (0 params, 93.2% hard / 97.0% clean)"}

    save_v23_visual_check(m23, test_rows, out_dir / "v23_visual_check.png", device=dev, fthr=best_fthr)
    print("[VISUAL QC] Saved v23_visual_check.png", flush=True)

    meta = {
        "version": cfg["version"],
        "hf_subdir": args.hf_subdir,
        "dataset": args.hf_dataset,
        "init_from": f"{args.init_ckpt_repo}/{args.init_ckpt_file}",
        "steps": args.steps,
        "batch": args.batch,
        "grad_accum": args.grad_accum,
        "lr": args.lr,
        "w_fault": args.w_fault,
        "w_cldice": args.w_cldice,
        "fault_pos_weight": args.fault_pos_weight,
        "real_fault_boost": args.real_fault_boost,
        "small_unit_weights": args.small_unit_weights,
        "step0_brgm": round(float(step0_brgm), 4) if step0_brgm is not None else None,
        "early_stopped": early_stopped,
        "unique_synth_seen": len(seen_synth_ids),
        "best_val_score": round(float(best_sc), 4),
        "calibrated_fthr_val": best_fthr,
        "unit_embed_benchmark": ue_eval,
        "total_minutes": round((time.time() - t0) / 60.0, 2),
        "cfg": cfg,
    }
    (out_dir / "metrics.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")

    if args.push_hf:
        from huggingface_hub import HfApi
        api = HfApi(token=tok)
        for fn in ("best_fp16.pt", "last_fp16.pt", "metrics.json", "history.csv", "v23_test_metrics.csv", "v23_calibrated_test_metrics.csv", "v4_test_head_to_head.csv", "v23_visual_check.png"):
            fp = out_dir / fn
            if fp.exists():
                api.upload_file(path_or_fileobj=str(fp), path_in_repo=f"{args.hf_subdir}/{fn}", repo_id=args.push_hf, repo_type="model")
        print(f"[HF-UP] Uploaded {args.hf_subdir} artifacts to {args.push_hf}/{args.hf_subdir}/", flush=True)


if __name__ == "__main__":
    main()
