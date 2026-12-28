"""Diagnostic forensic script for RiX v2.3c:
1. Autopsy of BRGM real validation collapse at step 4000 (v2.2 vs v2.3c@2000 vs v2.3c@4000):
   - ARAND, bord_F, petites, grandes, surface, F1_failles
   - Over-segmentation vs under-segmentation (pred_n_units / gt_n_units, VI split vs merge)
   - Affinity distribution (short-range vs long-range mean)
   - Visual 4-tile comparison grid (Input | GT | v2.2 | v2.3c@2000 | v2.3c@4000)
2. Audit of BRGM real training tiles in PerfectWin/rix-dataset-v4:
   - White margin fraction, black border fraction, unlabeled bg fraction,
     polygon count, polygon median area, and boundary-to-image edge alignment.
3. Fair head-to-head evaluation of v2.2 vs v2.3c on the full V4 test split
   (1,852 tiles: 6 continents + new realistic synthetics + real scans) at fthr=0.30 and fthr=0.15.
"""

import argparse
import gc
import io
import json
import os
import random
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch
from PIL import Image
from scipy.ndimage import binary_dilation, sobel
from skimage.metrics import variation_of_information

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "rix"), str(ROOT / "training"), str(ROOT / "dataset")]

import gc_model as M
import model_v2 as M2
import pipeline as P
import run_gpu_proof_v21 as RP
import seg_eval as SE
import train_v23_v4 as T23


def _decode_row(r):
    rgb = T23._decode_rgb(T23._get_bytes(r, "image_b", "image"))
    inst = T23._decode_inst(T23._get_bytes(r, "inst_b", "instances"))
    flt = (T23._decode_u8(T23._get_bytes(r, "flt_b", "faults")) > 0).astype(np.uint8)
    return rgb, inst, flt


def _boundary_map(lbl):
    b = np.zeros(lbl.shape, dtype=bool)
    b[:-1, :] |= lbl[:-1, :] != lbl[1:, :]
    b[:, :-1] |= lbl[:, :-1] != lbl[:, 1:]
    return b


def _count_units_and_median_area(lbl, min_area=20):
    ids, cnts = np.unique(lbl[lbl > 0], return_counts=True)
    keep = cnts[cnts >= min_area]
    if len(keep) == 0:
        return 0, 0.0
    return int(len(keep)), float(np.median(keep))


@torch.no_grad()
def autopsy_models_on_rows(models_dict, rows, device, fthr=0.30):
    """Run detailed segmentation autopsy on a list of rows for each model."""
    K = len(M.OFFSETS)
    results = {}
    vis_cache = {}  # model_name -> list of (pred, pf) for first 4 rows

    for name, model in models_dict.items():
        model.eval()
        recs = []
        vis_cache[name] = []
        for idx, r in enumerate(rows):
            rgb, inst, flt = _decode_row(r)
            inst_gt = M.fill_holes(inst)
            x = torch.from_numpy(np.ascontiguousarray(rgb).transpose(2, 0, 1).copy())[None].to(device)
            with torch.autocast(device.type, enabled=(device.type == "cuda")):
                logits = model(x)
            probs = torch.sigmoid(logits.float())[0].cpu().numpy()
            aff, pf = probs[:K], probs[K]
            pred = SE.mws(aff, min_size=20)
            m = SE.metrics(pred, pf, inst, flt, fthr=fthr)
            m50 = SE.metrics(pred, pf, inst, flt, fthr=0.5)

            # VI: (H(GT|Pred) = under-segmentation / merge, H(Pred|GT) = over-segmentation / split)
            vi_merge, vi_split = variation_of_information(inst_gt.astype(np.int32), pred.astype(np.int32))
            gt_n, gt_med = _count_units_and_median_area(inst_gt)
            pr_n, pr_med = _count_units_and_median_area(pred)

            m.update(
                tp50=m50["tp"],
                fp50=m50["fp"],
                fn50=m50["fn"],
                vi_merge=float(vi_merge),
                vi_split=float(vi_split),
                gt_n_units=gt_n,
                pred_n_units=pr_n,
                unit_ratio=float(pr_n / max(gt_n, 1)),
                gt_med_area=gt_med,
                pred_med_area=pr_med,
                aff_short_mean=float(aff[:4].mean()),
                aff_long_mean=float(aff[4:].mean()),
                aff_short_low_frac=float((aff[:4] < 0.5).mean()),
                pf_mean=float(pf.mean()),
                source=r["source"],
                kind=r["kind"],
                continent=r["continent"],
                id=r["id"],
            )
            recs.append(m)
            if idx < 4:
                vis_cache[name].append((pred, pf, float(m["ARAND"]), pr_n, gt_n))

        df = pd.DataFrame(recs)
        summary = RP._summarize_records(df)
        summary.update(
            vi_merge=round(float(df["vi_merge"].mean()), 4),
            vi_split=round(float(df["vi_split"].mean()), 4),
            gt_n_units=round(float(df["gt_n_units"].mean()), 2),
            pred_n_units=round(float(df["pred_n_units"].mean()), 2),
            unit_ratio=round(float(df["unit_ratio"].mean()), 3),
            gt_med_area=round(float(df["gt_med_area"].median()), 1),
            pred_med_area=round(float(df["pred_med_area"].median()), 1),
            aff_short_mean=round(float(df["aff_short_mean"].mean()), 4),
            aff_long_mean=round(float(df["aff_long_mean"].mean()), 4),
            aff_short_low_frac=round(float(df["aff_short_low_frac"].mean()), 4),
            pf_mean=round(float(df["pf_mean"].mean()), 4),
            worst_tiles=df.sort_values("ARAND", ascending=False)[
                ["id", "ARAND", "gt_n_units", "pred_n_units", "vi_merge", "vi_split"]
            ]
            .head(5)
            .to_dict("records"),
        )
        results[name] = summary
    return results, vis_cache


def save_autopsy_figure(rows, vis_cache, out_path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    model_names = list(vis_cache.keys())
    n_rows = min(4, len(rows))
    n_cols = 2 + len(model_names)
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(4.0 * n_cols, 3.8 * n_rows))
    if n_rows == 1:
        axes = axes[None, :]

    for i in range(n_rows):
        rgb, inst, _ = _decode_row(rows[i])
        gt_n, _ = _count_units_and_median_area(M.fill_holes(inst))
        axes[i, 0].imshow(rgb)
        axes[i, 0].set_title(f"BRGM real: {rows[i]['id'][:28]}", fontsize=8)
        axes[i, 1].imshow((M.fill_holes(inst) % 20), cmap="tab20", interpolation="nearest")
        axes[i, 1].set_title(f"GT ({gt_n} units)", fontsize=8)
        for j, mname in enumerate(model_names):
            pred, pf, ar, pr_n, _ = vis_cache[mname][i]
            axes[i, 2 + j].imshow((pred % 20), cmap="tab20", interpolation="nearest")
            axes[i, 2 + j].imshow(np.ma.masked_less(pf, 0.30), cmap="gray_r", interpolation="nearest", alpha=0.8)
            axes[i, 2 + j].set_title(f"{mname}\nARAND={ar:.3f} | {pr_n} units", fontsize=8)
        for c in range(n_cols):
            axes[i, c].axis("off")

    plt.tight_layout()
    plt.savefig(out_path, dpi=110)
    plt.close(fig)


def audit_brgm_real_tiles(rows, max_tiles=600):
    """Audit quality of BRGM real training tiles (margins, unlabeled bg, edge alignment)."""
    rng = random.Random(2026)
    sample = rng.sample(rows, min(max_tiles, len(rows))) if len(rows) > max_tiles else list(rows)
    recs = []
    for r in sample:
        rgb, inst, flt = _decode_row(r)
        gray = rgb.mean(axis=2).astype(np.float32)
        white_frac = float(((rgb[:, :, 0] > 245) & (rgb[:, :, 1] > 245) & (rgb[:, :, 2] > 245)).mean())
        black_frac = float(((rgb[:, :, 0] < 15) & (rgb[:, :, 1] < 15) & (rgb[:, :, 2] < 15)).mean())
        bg_frac = float((inst == 0).mean())
        n_units, med_area = _count_units_and_median_area(M.fill_holes(inst))

        # Edge alignment: fraction of GT polygon boundary pixels within 3 px of a strong RGB gradient
        bmap = _boundary_map(M.fill_holes(inst))
        n_b = int(bmap.sum())
        if n_b > 10:
            gx = sobel(gray, axis=1)
            gy = sobel(gray, axis=0)
            gmag = np.hypot(gx, gy)
            thr = max(25.0, float(np.percentile(gmag, 80)))
            strong_edges = binary_dilation(gmag > thr, iterations=3)
            edge_align = float((bmap & strong_edges).sum() / n_b)
        else:
            edge_align = np.nan

        tid = str(r.get("id", ""))
        dept = tid.split("_")[1] if tid.startswith("brgm_") and len(tid.split("_")) > 1 else tid[:8]
        recs.append(
            dict(
                id=tid,
                dept=dept,
                white_frac=white_frac,
                black_frac=black_frac,
                bg_frac=bg_frac,
                n_units=n_units,
                med_area=med_area,
                edge_align=edge_align,
                fault_px_frac=float(flt.mean()),
            )
        )

    df = pd.DataFrame(recs)
    ea = df["edge_align"].dropna()
    summary = {
        "n_audited": int(len(df)),
        "white_gt_20pct": round(float((df["white_frac"] > 0.20).mean()), 4),
        "white_gt_50pct": round(float((df["white_frac"] > 0.50).mean()), 4),
        "black_gt_10pct": round(float((df["black_frac"] > 0.10).mean()), 4),
        "bg_gt_10pct": round(float((df["bg_frac"] > 0.10).mean()), 4),
        "bg_gt_30pct": round(float((df["bg_frac"] > 0.30).mean()), 4),
        "single_unit_frac": round(float((df["n_units"] <= 1).mean()), 4),
        "n_units_median": round(float(df["n_units"].median()), 1),
        "med_area_median": round(float(df["med_area"].median()), 1),
        "edge_align_p10": round(float(np.percentile(ea, 10)), 4) if len(ea) else None,
        "edge_align_p25": round(float(np.percentile(ea, 25)), 4) if len(ea) else None,
        "edge_align_p50": round(float(np.percentile(ea, 50)), 4) if len(ea) else None,
        "edge_align_lt_040": round(float((ea < 0.40).mean()), 4) if len(ea) else None,
        "edge_align_lt_055": round(float((ea < 0.55).mean()), 4) if len(ea) else None,
        "worst_depts_by_align": (
            df.groupby("dept")
            .agg(n=("id", "count"), align_med=("edge_align", "median"), white_mean=("white_frac", "mean"), bg_mean=("bg_frac", "mean"))
            .query("n >= 5")
            .sort_values("align_med")
            .head(10)
            .round(4)
            .reset_index()
            .to_dict("records")
        ),
    }
    return summary


def evaluate_v4_test_head_to_head(models_dict, test_rows, device):
    """Evaluate models on the full V4 test split at fthr=0.30 and fthr=0.15."""
    rows_out = []
    for mname, model in models_dict.items():
        for fthr in (0.30, 0.15):
            df = RP.evaluate_v3(model, test_rows, device=device, xform=None, min_size=20, fthr=fthr)
            for label, sub in [
                ("TEST V4 COMPLET", df),
                ("REAL (all)", df[df["kind"] == "real"]),
                ("SYNTH (all)", df[df["kind"] != "real"]),
            ]:
                if len(sub) > 0:
                    rows_out.append({"model": mname, "fthr": fthr, "groupe": label, **RP._summarize_records(sub)})
            for (src, kind), g in df.groupby(["source", "kind"]):
                rows_out.append({"model": mname, "fthr": fthr, "groupe": f"{src} / {kind}", **RP._summarize_records(g)})
            for cont, g in df.groupby("continent"):
                rows_out.append({"model": mname, "fthr": fthr, "groupe": f"CONT: {cont}", **RP._summarize_records(g)})
    return pd.DataFrame(rows_out).round(4)


def run_smoke_test():
    """Fast local CPU smoke test using synthetic dummy rows and an untrained tiny model."""
    print("=== [SMOKE TEST] diag_v23c_brgm.py ===", flush=True)
    dev = torch.device("cpu")
    cfg = {**M2.DEFAULT_CFG_V2, "version": "2.3b", "unit_embed": False}
    m1 = M2.RixV2(cfg, pretrained=False).to(dev)
    m2 = M2.RixV2(cfg, pretrained=False).to(dev)

    def _mk_row(i, source="BRGM-50k", kind="real", cont="Europe"):
        rng = np.random.default_rng(i)
        rgb = rng.integers(40, 220, size=(128, 128, 3), dtype=np.uint8)
        inst = np.ones((128, 128), dtype=np.int32)
        inst[64:, :] = 2
        inst[:, 64:] += 2
        flt = np.zeros((128, 128), dtype=np.uint8)
        flt[63:65, :] = 255
        b_im, b_in, b_fl = io.BytesIO(), io.BytesIO(), io.BytesIO()
        Image.fromarray(rgb).save(b_im, format="PNG")
        Image.fromarray(inst.astype(np.uint16)).save(b_in, format="PNG")
        Image.fromarray(flt).save(b_fl, format="PNG")
        return dict(
            id=f"brgm_014_tile_{i}",
            source=source,
            continent=cont,
            kind=kind,
            regime="standard",
            has_fault_gt=1.0,
            has_plate=False,
            image_b=b_im.getvalue(),
            inst_b=b_in.getvalue(),
            flt_b=b_fl.getvalue(),
            plate_b=None,
            ink_b=None,
        )

    rows = [_mk_row(i) for i in range(4)] + [_mk_row(i + 10, source="Macrostrat", kind="synthetic", cont="Africa") for i in range(2)]
    aut, vis = autopsy_models_on_rows({"m1": m1, "m2": m2}, rows[:4], dev)
    assert "m1" in aut and "vi_split" in aut["m1"] and "unit_ratio" in aut["m1"]
    audit = audit_brgm_real_tiles(rows[:4], max_tiles=4)
    assert audit["n_audited"] == 4 and "edge_align_p50" in audit
    df_h2h = evaluate_v4_test_head_to_head({"m1": m1}, rows, dev)
    assert len(df_h2h) > 0
    tmp_png = Path("/tmp/diag_smoke_test.png")
    save_autopsy_figure(rows[:4], vis, tmp_png)
    assert tmp_png.exists() and tmp_png.stat().st_size > 1000
    tmp_png.unlink(missing_ok=True)
    print("[SMOKE TEST OK] All 3 diagnostic modules + visual figure verified!", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke-test", action="store_true")
    ap.add_argument("--hf-dataset", default="PerfectWin/rix-dataset-v4")
    ap.add_argument("--hf-model-repo", default="PerfectWin/rix-model")
    ap.add_argument("--data-dir", default="/workspace/v4_diag_data")
    ap.add_argument("--out-dir", default="/workspace/diag_out")
    ap.add_argument("--train-sample-shards", type=int, default=30)
    ap.add_argument("--push-hf", default="PerfectWin/rix-model")
    ap.add_argument("--hf-subdir", default="v2.3c")
    args = ap.parse_args()

    if args.smoke_test:
        run_smoke_test()
        return

    from huggingface_hub import HfApi, hf_hub_download, snapshot_download

    t0 = time.time()
    tok = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_WRITE_TOKEN")
    if not tok:
        raise SystemExit("[FATAL] HF_TOKEN is required.")

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = Path(args.out_dir)
    data_dir = Path(args.data_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    data_dir.mkdir(parents=True, exist_ok=True)
    print(f"=== RiX v2.3c Forensic Diagnostic | device={dev} ===", flush=True)

    # 1. Download validation + test shards (fast: ~34 files)
    t_dl = time.time()
    snapshot_download(
        args.hf_dataset,
        repo_type="dataset",
        local_dir=str(data_dir),
        allow_patterns=["data/validation-*.parquet", "data/test-*.parquet"],
        max_workers=8,
        token=tok,
    )
    val_shards = sorted((data_dir / "data").glob("validation-*.parquet"))
    test_shards = sorted((data_dir / "data").glob("test-*.parquet"))
    print(f"[DL val+test] {len(val_shards)} val + {len(test_shards)} test shards in {time.time()-t_dl:.1f}s", flush=True)

    # 2. Download evenly-spaced sample of train shards to audit BRGM real tiles
    api = HfApi(token=tok)
    all_files = sorted(api.list_repo_files(args.hf_dataset, repo_type="dataset"))
    train_files = [f for f in all_files if f.startswith("data/train-") and f.endswith(".parquet")]
    step = max(1, len(train_files) // max(1, args.train_sample_shards))
    sampled_train = train_files[::step][: args.train_sample_shards]
    t_tr = time.time()
    with ThreadPoolExecutor(max_workers=8) as ex:
        train_paths = list(
            ex.map(
                lambda f: Path(hf_hub_download(args.hf_dataset, f, repo_type="dataset", local_dir=str(data_dir), token=tok)),
                sampled_train,
            )
        )
    print(f"[DL train sample] {len(train_paths)}/{len(train_files)} train shards in {time.time()-t_tr:.1f}s", flush=True)

    # 3. Load validation BRGM real tiles (exact 40 tiles from val_sub)
    val_brgm = []
    for p in val_shards:
        for r in T23._read_parquet_rows(p):
            if r["kind"] == "real" and "BRGM" in r["source"]:
                val_brgm.append(r)
    val_brgm = val_brgm[:40]
    print(f"[VAL BRGM] Loaded {len(val_brgm)} BRGM real validation tiles", flush=True)

    # 4. Download the 3 checkpoints: v2.2, v2.3c@2000 (best), v2.3c@4000 (last)
    ck_v22 = hf_hub_download(args.hf_model_repo, "v2.2-proof/best_fp16.pt", token=tok)
    ck_23c_best = hf_hub_download(args.hf_model_repo, "v2.3c/best_fp16.pt", token=tok)
    ck_23c_last = hf_hub_download(args.hf_model_repo, "v2.3c/last_fp16.pt", token=tok)
    m_v22 = P.load_model(ck_v22, device=str(dev))
    m_23c_2000 = P.load_model(ck_23c_best, device=str(dev))
    m_23c_4000 = P.load_model(ck_23c_last, device=str(dev))
    print("[MODELS] Loaded v2.2, v2.3c@2000 (best_fp16.pt), v2.3c@4000 (last_fp16.pt)", flush=True)

    # 5. Autopsy on BRGM real validation tiles
    print("\n=== [1/3] AUTOPSY ON BRGM REAL VALIDATION (40 tiles) ===", flush=True)
    autopsy_res, vis_cache = autopsy_models_on_rows(
        {"v2.2": m_v22, "v2.3c_step2000": m_23c_2000, "v2.3c_step4000": m_23c_4000},
        val_brgm,
        dev,
        fthr=0.30,
    )
    for k, v in autopsy_res.items():
        v_short = {kk: vv for kk, vv in v.items() if kk != "worst_tiles"}
        print(f"  {k}: {json.dumps(v_short, ensure_ascii=False)}", flush=True)
    save_autopsy_figure(val_brgm, vis_cache, out_dir / "diag_step4000_brgm.png")
    print("[FIG] Saved diag_step4000_brgm.png", flush=True)

    del m_23c_4000, vis_cache
    gc.collect()

    # 6. Audit BRGM real training tiles
    print("\n=== [2/3] AUDIT OF BRGM REAL TRAINING TILES ===", flush=True)
    brgm_train_rows = []
    for p in train_paths:
        df_m = pq.read_table(str(p), columns=["kind", "source", "regime"]).to_pandas()
        if ((df_m["kind"] == "real") & (df_m["source"].str.contains("BRGM", na=False))).any():
            for r in T23._read_parquet_rows(p):
                if r["kind"] == "real" and "BRGM" in r["source"] and not str(r.get("regime", "")).startswith("aug_"):
                    brgm_train_rows.append(r)
    print(f"[AUDIT] Found {len(brgm_train_rows)} clean BRGM real tiles in {len(train_paths)} sampled train shards", flush=True)
    audit_res = audit_brgm_real_tiles(brgm_train_rows, max_tiles=600)
    print("  AUDIT SUMMARY:", json.dumps(audit_res, indent=2, ensure_ascii=False), flush=True)
    del brgm_train_rows
    gc.collect()

    # 7. Fair head-to-head on full V4 test split (1,852 tiles)
    print("\n=== [3/3] FAIR HEAD-TO-HEAD: v2.2 vs v2.3c ON FULL V4 TEST ===", flush=True)
    test_rows = []
    for p in test_shards:
        test_rows.extend(T23._read_parquet_rows(p))
    print(f"[V4 TEST] Loaded {len(test_rows)} tiles", flush=True)
    df_h2h = evaluate_v4_test_head_to_head({"v2.2": m_v22, "v2.3c": m_23c_2000}, test_rows, dev)
    df_h2h.to_csv(out_dir / "v4_test_v22_vs_v23c.csv", index=False)
    print("\n--- V4 TEST SUMMARY (fthr=0.30) ---", flush=True)
    print(df_h2h[(df_h2h["fthr"] == 0.30) & (~df_h2h["groupe"].str.startswith("CONT:"))].to_string(index=False), flush=True)
    print("\n--- V4 TEST BY CONTINENT (fthr=0.30) ---", flush=True)
    print(df_h2h[(df_h2h["fthr"] == 0.30) & (df_h2h["groupe"].str.startswith("CONT:"))].to_string(index=False), flush=True)

    report = {
        "elapsed_minutes": round((time.time() - t0) / 60.0, 2),
        "autopsy_val_brgm_40": autopsy_res,
        "audit_train_brgm_real": audit_res,
        "v4_test_tiles": len(test_rows),
        "v4_test_summary_030": df_h2h[
            (df_h2h["fthr"] == 0.30) & (df_h2h["groupe"].isin(["TEST V4 COMPLET", "REAL (all)", "SYNTH (all)", "BRGM-50k / real", "GMNA / real"]))
        ].to_dict("records"),
        "v4_test_summary_015": df_h2h[
            (df_h2h["fthr"] == 0.15) & (df_h2h["groupe"].isin(["TEST V4 COMPLET", "REAL (all)", "SYNTH (all)", "BRGM-50k / real", "GMNA / real"]))
        ].to_dict("records"),
    }
    (out_dir / "diag_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    if args.push_hf:
        for fn in ("diag_report.json", "v4_test_v22_vs_v23c.csv", "diag_step4000_brgm.png"):
            fp = out_dir / fn
            if fp.exists():
                api.upload_file(
                    path_or_fileobj=str(fp),
                    path_in_repo=f"{args.hf_subdir}/{fn}",
                    repo_id=args.push_hf,
                    repo_type="model",
                )
        print(f"[HF-UP] Uploaded diagnostic artifacts to {args.push_hf}/{args.hf_subdir}/", flush=True)

    print(f"=== [DONE] Diagnostic completed in {(time.time()-t0)/60.0:.2f} min ===", flush=True)


if __name__ == "__main__":
    main()
