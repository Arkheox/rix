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


