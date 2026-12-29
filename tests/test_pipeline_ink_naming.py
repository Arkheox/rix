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

