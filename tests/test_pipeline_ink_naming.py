"""Unit tests for raw_ink_masked_median unit propagation and minimal GeoPackage attribute export."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from rasterio.transform import from_origin

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "rix")]

import pipeline as P


def test_poly_ink_masked_lab_resists_heavy_black_ink():
    H, W = 96, 96
    rgb = np.zeros((H, W, 3), dtype=np.uint8)
    lab = np.zeros((H, W), dtype=np.int32)
    ink = np.zeros((H, W), dtype=np.float32)

    # Polygon 1: clean pale yellow geological unit
    lab[:48, :48] = 1
    rgb[:48, :48] = [235, 220, 140]

    # Polygon 2: SAME pale yellow unit, heavily contaminated by 35% black topo/text ink
    lab[:48, 48:] = 2
    rgb[:48, 48:] = [235, 220, 140]
    rng = np.random.default_rng(0)
    ink_mask = rng.random((48, 48)) < 0.35
    rgb[:48, 48:][ink_mask] = [20, 20, 20]
    ink[:48, 48:][ink_mask] = 0.95

    # Polygon 3: completely different blue geological unit
    lab[48:, :] = 3
    rgb[48:, :] = [110, 165, 225]

    meds = P.poly_ink_masked_lab(rgb, lab, ink_prob=ink, keep_frac=0.60)
    de_same = float(np.linalg.norm(meds[1] - meds[2]))
    de_diff = float(np.linalg.norm(meds[1] - meds[3]))
    assert de_same < 1.5, f"Expected ink-masked Lab distance < 1.5 for same unit, got {de_same}"
    assert de_diff > 25.0, f"Expected large Lab distance for different unit, got {de_diff}"


def test_propagate_codes_ink_masked_propagates_safely():
    H, W = 96, 96
    rgb = np.zeros((H, W, 3), dtype=np.uint8)
    lab = np.zeros((H, W), dtype=np.int32)
    ink = np.zeros((H, W), dtype=np.float32)

    lab[:48, :48] = 1
    rgb[:48, :48] = [235, 220, 140]
    lab[:48, 48:] = 2
    rgb[:48, 48:] = [235, 220, 140]
    rgb[:48, 48:][::3, :] = [15, 15, 15]
    ink[:48, 48:][::3, :] = 0.95
    lab[48:, :] = 3
    rgb[48:, :] = [110, 165, 225]

    N = pd.DataFrame(
        [
            {"code": "Qv", "source_nom": "code lu sur la carte", "confiance": 0.95, "texte_lu": "Qv", "suggestions": "Qv (95%)"},
            {"code": "", "source_nom": "non identifiée", "confiance": 0.0, "texte_lu": "", "suggestions": ""},
            {"code": "", "source_nom": "non identifiée", "confiance": 0.0, "texte_lu": "", "suggestions": ""},
        ],
        index=[1, 2, 3],
    )
    out = P.propagate_codes_ink_masked(rgb, lab, N, ink_prob=ink)
    assert out.loc[2, "code"] == "Qv"
    assert out.loc[3, "code"] == ""


def test_finish_minimal_vs_debug_attrs(tmp_path):
    H, W = 64, 64
    rgb = np.full((H, W, 3), 200, dtype=np.uint8)
    lab = np.ones((H, W), dtype=np.int32)
    lab[:, 32:] = 2
    pf = np.zeros((H, W), dtype=np.float32)
    N = pd.DataFrame(
        [
            {"code": "Qv", "source_nom": "code lu sur la carte", "confiance": 0.95, "texte_lu": "Qv", "suggestions": "Qv (95%)"},
            {"code": "", "source_nom": "non identifiée", "confiance": 0.0, "texte_lu": "", "suggestions": ""},
        ],
        index=[1, 2],
    )
    legend = pd.DataFrame(
        [{"nom": "Quaternary alluvium", "age": "Quaternary", "lithologie": "Alluvium", "couleur_hex": "#efe08c"}],
        index=pd.Index(["Qv"], name="code"),
    )
    tr = from_origin(0.0, 640.0, 10.0, 10.0)

    gpkg_min = tmp_path / "min.gpkg"
    P_min, _ = P.finish(rgb, lab, pf, N, tr, "EPSG:3857", legend, str(gpkg_min), lang="en", debug_attrs=False)
    assert list(P_min.columns) == ["id", "code", "name", "age", "lithology", "legend_colour", "geometry"]

    gpkg_dbg = tmp_path / "dbg.gpkg"
    P_dbg, _ = P.finish(rgb, lab, pf, N, tr, "EPSG:3857", legend, str(gpkg_dbg), lang="en", debug_attrs=True)
    assert "source" in P_dbg.columns and "confidence" in P_dbg.columns and "suggestions" in P_dbg.columns


def test_infer_ink_prob_passes_raw_uint8_not_double_scaled():
    import torch
    import torch.nn as nn

    class _DummySepV2(nn.Module):
        def __init__(self):
            super().__init__()
            self.multi_label = True
            self.p = nn.Parameter(torch.zeros(1))
            self.seen_max = 0.0

        def ink_probs(self, logits):
            return torch.sigmoid(logits.float())

        def forward(self, x8):
            # Exact same scaling contract as SeparatorV2.forward: x8 in [0, 255]
            self.seen_max = max(self.seen_max, float(x8.float().max().item()))
            x = x8.float() / 255.0
            b, _, h, w = x.shape
            logits = torch.full((b, 7, h, w), -6.0, device=x.device)
            # Mark genuinely dark pixels (x < 0.25) as ink class 4 (text)
            dark = x.mean(dim=1) < 0.25
            logits[:, 4][dark] = 6.0
            return x, logits

    class _DummyModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.sep = _DummySepV2()

    rgb = np.full((64, 64, 3), 230, dtype=np.uint8)
    rgb[16:32, 16:32] = 15  # dark ink square
    model = _DummyModel()
    ink_prob = P.infer_ink_prob(model, rgb, tile=64, stride=64)

    assert model.sep.seen_max > 200.0, f"Separator received pre-divided input (max={model.sep.seen_max})!"
    assert float(ink_prob[24, 24]) > 0.95, f"Dark ink should have high prob, got {ink_prob[24, 24]}"
    assert float(ink_prob[4, 4]) < 0.05, f"Bright background should have low prob, got {ink_prob[4, 4]}"


def test_seg_eval_fault_f1_not_inflated_by_thick_predictions():
    import seg_eval as SE

    H, W = 64, 64
    inst = np.ones((H, W), dtype=np.int32)
    gt_flt = np.zeros((H, W), dtype=np.uint8)
    gt_flt[32, 10:50] = 1  # 40 px thin GT line

    # Predict a THICK 5-px line covering ONLY the left half (20 of 40 GT px) -> true Recall = 0.50, Precision = 1.00, F1 = 2/3
    pf = np.zeros((H, W), dtype=np.float32)
    pf[30:35, 10:30] = 0.9  # 5x20 = 100 predicted pixels, all within 2px of GT

    m = SE.metrics(inst, pf, inst, gt_flt, fthr=0.5)
    s = SE.summarize(pd.DataFrame([m]))
    # Note: 2-px dilation extends ~2 px past x=29, so recall is ~22/40 = 0.55 and true F1 ~0.71,
    # whereas the old biased formula 2*tp/(2*tp+fp+fn) gave 200/(200+18) = 0.917!
    assert s["F1_failles"] < 0.78, f"Thick prediction inflated F1_failles to {s['F1_failles']:.4f}"
    assert s["F1_failles"] > 0.65, f"Unexpectedly low F1_failles: {s['F1_failles']:.4f}"


def test_analyse_blocks_uses_fault_thr_constant():
    src = (ROOT / "rix" / "pipeline.py").read_text(encoding="utf-8")
    assert "flt=(p > FAULT_THR).astype(np.uint8)" in src
    assert "flt=(p > 0.5).astype(np.uint8)" not in src


def test_code_reader_unconstrained_conf_ignores_blank_padding():
    import torch
    import code_reader as CR

    # T=48 steps, C=len(CHARS)+1. First 3 steps are uncertain character (prob 0.35), steps 3..47 are blank (prob 0.999)
    T, C = CR.WMAX // 4, len(CR.CHARS) + 1
    probs = torch.full((T, C), 0.001 / (C - 1))
    probs[:, 0] = 0.999
    # Step 1 predicts char index 1 with weak probability 0.35 (rest spread across other classes)
    probs[1, :] = 0.65 / (C - 1)
    probs[1, 1] = 0.35
    conf = CR._unconstrained_char_conf(probs, valid_t=4)
    assert abs(conf - 0.35) < 1e-4, f"Expected ~0.35 (not diluted by blank tail), got {conf}"


def test_affine_calibration_handles_contrast_shift_and_outliers():
    rng = np.random.default_rng(123)
    U = 20
    leg_lab = rng.uniform([35, -30, -30], [88, 35, 35], size=(U, 3))
    Fm = np.hstack([leg_lab, leg_lab + 2.0, leg_lab - 2.0, np.ones((U, 3))])
    gain = np.array([0.80, 0.75, 0.80])
    bias = np.array([9.0, 2.0, 6.0])
    map_lab = leg_lab * gain + bias
    feats = np.hstack([map_lab, map_lab + 2.0, map_lab - 2.0, np.ones((U, 3))])
    ids = np.arange(1, U + 1)
    areas = np.full(U, 800)
    codes = np.array([f"U{i}" for i in range(U)])
    # 10 anchors, including 2 severely corrupted OCR outliers
    ch = {(0, i): ("carte", int(ids[i]), codes[(i + 10) % U if i < 2 else i], 0.95) for i in range(10)}
    Fm_cal = P.calibrate_legend_feats(ids, feats, areas, codes, Fm, ch)
    err = np.linalg.norm(Fm_cal[10:, :3] - feats[10:, :3], axis=1).mean()
    assert err < 2.0, f"Affine calibration failed under 20% outliers: mean dE={err:.2f}"


def test_propagate_codes_ink_masked_legend_veto_blocks_cascade_and_no_chaining():
    from skimage.color import rgb2lab as sk_rgb2lab

    H, W = 128, 192
    rgb = np.full((H, W, 3), 245, dtype=np.uint8)
    lab = np.zeros((H, W), dtype=np.int32)
    ink = np.zeros((H, W), dtype=np.float32)

    # 3 yellow J2 polygons (1 poisoned as Q, 1 clean J2, 1 unnamed) + 1 grey Q polygon
    lab[4:60, 4:60] = 1
    rgb[4:60, 4:60] = [235, 220, 140]
    lab[4:60, 64:120] = 2
    rgb[4:60, 64:120] = [233, 218, 138]
    lab[4:60, 124:180] = 3
    rgb[4:60, 124:180] = [236, 221, 142]
    lab[64:120, 4:60] = 4
    rgb[64:120, 4:60] = [180, 185, 190]

    legend = pd.DataFrame(
        [
            {"nom": "J2", "couleur_hex": "#ebdc8c", "feat": P.swatch_features(sk_rgb2lab(np.full((1, 50, 3), [235, 220, 140], np.uint8))[0])},
            {"nom": "Q", "couleur_hex": "#b4b9be", "feat": P.swatch_features(sk_rgb2lab(np.full((1, 50, 3), [180, 185, 190], np.uint8))[0])},
        ],
        index=["J2", "Q"],
    )
    N = pd.DataFrame(
        [
            {"code": "Q", "source_nom": "code lu sur la carte", "confiance": 0.92, "texte_lu": "Q", "suggestions": "Q (92%)"},
            {"code": "J2", "source_nom": "code lu sur la carte", "confiance": 0.94, "texte_lu": "J2", "suggestions": "J2 (94%)"},
            {"code": "", "source_nom": "non identifiée", "confiance": 0.0, "texte_lu": "", "suggestions": ""},
            {"code": "Q", "source_nom": "code lu sur la carte", "confiance": 0.95, "texte_lu": "Q", "suggestions": "Q (95%)"},
        ],
        index=[1, 2, 3, 4],
    )
    out = P.propagate_codes_ink_masked(rgb, lab, N, ink_prob=ink, legend=legend)
    # Poisoned yellow poly 1 must be vetoed and corrected to J2; unnamed yellow poly 3 must become J2; grey poly 4 stays Q
    assert out.loc[1, "code"] == "J2", f"Expected poisoned poly 1 to be corrected to J2, got {out.loc[1, 'code']!r}"
    assert out.loc[3, "code"] == "J2", f"Expected unnamed yellow poly 3 to become J2, got {out.loc[3, 'code']!r}"
    assert out.loc[4, "code"] == "Q"

    # Anti-chaining check: 3 points at Lab (50,0,0), (50,7,0), (50,14,0) -> distance 14 > 8 must NOT all merge in one cluster
    clusters = P._cluster_polygons_lab([1, 2, 3], np.array([[50.0, 0.0, 0.0], [50.0, 7.0, 0.0], [50.0, 14.0, 0.0]]), cluster_de=8.0)
    assert len(clusters) >= 2, f"Single-linkage chaining occurred: {clusters}"


def test_code_reader_frame_crop_adds_clean_margin_and_brightens_dark_bg():
    from PIL import Image
    import code_reader as CR

    # Dark green polygon background (80, 110, 80) with dark letter strokes (15, 15, 15)
    arr = np.full((12, 24, 3), [80, 110, 80], dtype=np.uint8)
    arr[2:10, 4:8] = [15, 15, 15]
    im = Image.fromarray(arr)
    framed = CR._frame_crop(im, margin_y=0.30, margin_x=0.40, normalize_dark_bg=True)
    assert framed.height > im.height and framed.width > im.width
    fa = np.asarray(framed)
    # Border background should have been brightened toward ~220 while letter remains dark
    assert float(fa[0, 0].mean()) > 160.0
    assert float(fa.min()) < 60.0


def test_swatch_image_preserves_black_hatching_and_dots():
    from PIL import Image, ImageDraw
    import swatch_match as SM

    H, W = 44, 88
    bg = (235, 220, 140)
    im_flat = Image.new("RGB", (W, H), bg)
    im_hatch = Image.new("RGB", (W, H), bg)
    d = ImageDraw.Draw(im_hatch)
    for x in range(-H, W + H, 8):
        d.line([(x, 0), (x + H, H)], fill=(20, 20, 20), width=1)
    # Draw centered black text block in both
    tmask = np.zeros((H, W), dtype=bool)
    tmask[14:30, 34:54] = True
    a_flat = np.asarray(im_flat).copy()
    a_hatch = np.asarray(im_hatch).copy()
    a_flat[tmask] = (15, 15, 15)
    a_hatch[tmask] = (15, 15, 15)

    out_flat_auto = SM.swatch_image(a_flat)
    out_hatch_auto = SM.swatch_image(a_hatch)
    out_hatch_mask = SM.swatch_image(a_hatch, text_mask=tmask)
    diff_auto = float(np.abs(out_flat_auto.astype(float) - out_hatch_auto.astype(float)).mean())
    diff_mask = float(np.abs(out_flat_auto.astype(float) - out_hatch_mask.astype(float)).mean())
    assert diff_auto > 10.0, f"Standalone swatch_image wiped hatching (diff={diff_auto:.2f})"
    assert diff_mask > 10.0, f"Masked swatch_image wiped hatching (diff={diff_mask:.2f})"


def test_leader_trace_detects_antialiased_leader_with_gap_and_rejects_passing_line():
    import leader as LD

    H, W = 128, 128
    rgb = np.full((H, W, 3), [230, 225, 195], dtype=np.uint8)
    inst = np.ones((H, W), dtype=np.int32)
    # Small target polygon 2 on the right (x in 80..115, y in 40..75)
    inst[40:75, 80:115] = 2
    rgb[40:75, 80:115] = [180, 215, 175]
    # Anti-aliased leader line (lum ~125, which old leader.py <100 completely missed!)
    # Leaves a 3-px gap from text box [20..44, 48..60] and ends at (x=92, y=54) inside poly 2
    rgb[54, 48:92] = [125, 125, 125]
    # Passing topo line running straight through another interior box [20..44, 96..108] on BOTH sides
    rgb[102, 4:120] = [90, 90, 90]

    lum = rgb.astype(np.float32) @ np.array([0.299, 0.587, 0.114], np.float32)
    reg = dict(rgb=rgb, inst=inst, lum=lum)

    class _W:
        def __init__(self, x0, y0, x1, y1):
            self.x0, self.y0, self.x1, self.y1 = x0, y0, x1, y1

    tips_leader = LD.trace(reg, _W(20, 48, 44, 60))
    assert tips_leader, "Expected rebuilt leader.trace to detect anti-aliased leader with 3px gap"
    assert any(int(inst[ty, tx]) == 2 for ty, tx, _ in tips_leader), f"Leader missed target poly 2: {tips_leader}"

    tips_topo = LD.trace(reg, _W(20, 96, 44, 108))
    assert not tips_topo, f"Expected passing topo line to be rejected, got {tips_topo}"


def test_detect_text_from_sep_groups_baseline_glyphs_and_merges():
    H, W = 128, 128
    p_text = np.zeros((H, W), dtype=np.float32)
    # Word 1: 3 adjacent glyphs ('J', '2', subscript 'a') on same baseline
    p_text[20:32, 20:26] = 0.92
    p_text[22:32, 28:34] = 0.88
    p_text[26:34, 36:41] = 0.85
    # Thin long leader stroke (should be rejected by low fill ratio)
    for k in range(30):
        p_text[70 + k, 20 + k] = 0.90

    df = P.detect_text_from_sep(p_text)
    assert len(df) == 1, f"Expected 1 grouped word box (and leader rejected), got {len(df)}: {df}"
    row = df.iloc[0]
    assert row.x0 <= 20 and row.x1 >= 41 and row.y0 <= 20 and row.y1 >= 34

    # Merge deduplication check
    extra = pd.DataFrame([
        dict(text="", conf=0.9, cx=30.0, cy=27.0, x0=20.0, x1=41.0, y0=20.0, y1=34.0),  # duplicate
        dict(text="", conf=0.9, cx=90.0, cy=90.0, x0=80.0, x1=100.0, y0=84.0, y1=96.0),  # new
    ])
    merged = P._merge_text_boxes(df, extra)
    assert len(merged) == 2



