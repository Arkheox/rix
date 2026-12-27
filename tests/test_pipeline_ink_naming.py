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
