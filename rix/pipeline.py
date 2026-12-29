# =====================================================================================
#  RIX – PIPELINE COMPLET : raster de carte géologique -> GeoPackage QGIS / ArcGIS
#   1. modèle (affinités + failles) par fenêtres glissantes   2. mutex watershed -> polygones
#   3. vectorisation (unités + failles)                      4. OCR des textes de la carte
#   5. nommage : code écrit (module appris) > case de légende (si sûr) > "Unité non identifiée" + 3 suggestions
#   6. export GeoPackage (couches unites_geologiques, failles, table legende + styles QGIS par défaut)
# =====================================================================================
import os, sys, re, sqlite3, pickle, time
import numpy as np, pandas as pd, torch, geopandas as gpd
from scipy import ndimage as ndi
from rasterio.features import shapes
from rasterio.transform import Affine
from shapely.geometry import shape, LineString
from skimage.color import rgb2lab as sk_rgb2lab
from skimage.morphology import skeletonize

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import gc_model as M


# ------------------------------------------------------------------ 1. modèle
def load_model(path, device=None):
    if device is None:
        env = os.environ.get("RIX_DEVICE", "cpu").lower()
        device = ("cuda" if torch.cuda.is_available() else "cpu") if env == "auto" else env
    ck = torch.load(path, map_location="cpu", weights_only=True)
    cfg = ck["cfg"]
    M.CFG.update(cfg); M.OFFSETS[:] = cfg["offsets"]
    if (
        str(cfg.get("version", "")).startswith("2")
        or cfg.get("sep_global_context")
        or cfg.get("sep_ctx_type")
        or cfg.get("relational_lab")
        or cfg.get("relational_emb")
        or cfg.get("relational_barrier")
        or cfg.get("relational_ink_barrier")
        or cfg.get("fault_strip")
        or cfg.get("seg_coord_att")
    ):
        import model_v2 as M2
        model = M2.RixV2(cfg, pretrained=False)
        model.mws_beta = MWS_BETA_V2
    else:
        model = M.RixNet(cfg, pretrained=False)
    model.load_state_dict({k: v.float() for k, v in ck["state_dict"].items()})
    return model.to(device).eval()


@torch.no_grad()
def _run_batch(model, ims):
    dev = next(model.parameters()).device
    arr = np.stack([np.ascontiguousarray(im).transpose(2, 0, 1) for im in ims])
    x = torch.from_numpy(arr).to(dev)
    with torch.autocast(dev.type, enabled=dev.type == "cuda"):
        out = model(x)
    return torch.sigmoid(out.float()).cpu().numpy()


def _run(model, im):
    return _run_batch(model, [im])[0]


def _tta(model, im, offsets):
    """Moyenne sur 4 miroirs ; chaque décalage est ramené dans le repère d'origine (testé : exact)."""
    H, W = im.shape[:2]
    Y, X = np.mgrid[:H, :W]
    idx = {tuple(o): k for k, o in enumerate(offsets)}
    K = len(offsets)
    flips = [(fy, fx) for fy in (0, 1) for fx in (0, 1)]
    views = []
    for fy, fx in flips:
        v = im[::-1] if fy else im
        v = v[:, ::-1] if fx else v
        views.append(v)
    outs = _run_batch(model, views)
    acc = 0
    for (fy, fx), o in zip(flips, outs):
        A, pf = o[:K], o[K]
        py, px = (H - 1 - Y) if fy else Y, (W - 1 - X) if fx else X
        out = np.empty_like(o)
        for k, (dy, dx) in enumerate(offsets):
            t = (-dy if fy else dy, -dx if fx else dx)
            if t in idx:
                out[k] = A[idx[t]][py, px]
            else:
                out[k] = A[idx[(-t[0], -t[1])]][np.clip(py + t[0], 0, H - 1), np.clip(px + t[1], 0, W - 1)]
        out[K] = pf[py, px]
        acc = acc + out
    return acc / 4


def infer(model, rgb, tile=512, stride=384, tta=False, batch_size=None):
    """Fenêtres glissantes avec pondération de Hann -> affinités (K x H x W) + probabilité de faille."""
    H, W = rgb.shape[:2]
    ph, pw = max(tile - H, 0), max(tile - W, 0)
    img = np.pad(rgb, ((0, ph), (0, pw), (0, 0)), mode="edge")
    Hp, Wp = img.shape[:2]
    K = len(M.OFFSETS)
    acc = np.zeros((K + 1, Hp, Wp), np.float32); ws = np.zeros((Hp, Wp), np.float32)
    hw = np.maximum(np.outer(np.hanning(tile), np.hanning(tile)), 1e-3).astype(np.float32)
    pos = lambda n: sorted(set(list(range(0, n - tile + 1, stride)) + [n - tile]))
    coords = [(y, x) for y in pos(Hp) for x in pos(Wp)]
    if batch_size is None:
        env_bs = os.environ.get("RIX_INFER_BATCH")
        if env_bs:
            batch_size = max(1, int(env_bs))
        else:
            dev = next(model.parameters()).device
            batch_size = 8 if dev.type == "cuda" else 1
    if tta or batch_size <= 1:
        for y, x in coords:
            im = img[y:y + tile, x:x + tile]
            o = _tta(model, im, M.OFFSETS) if tta else _run(model, im)
            acc[:, y:y + tile, x:x + tile] += o * hw; ws[y:y + tile, x:x + tile] += hw
    else:
        for s in range(0, len(coords), batch_size):
            chunk = coords[s:s + batch_size]
            outs = _run_batch(model, [img[y:y + tile, x:x + tile] for y, x in chunk])
            for (y, x), o in zip(chunk, outs):
                acc[:, y:y + tile, x:x + tile] += o * hw; ws[y:y + tile, x:x + tile] += hw
    o = acc / ws
    return o[:K, :H, :W], o[K, :H, :W]


# ------------------------------------------------------------------ 3. vectorisation
def mws(aff, min_size=20, beta=1.0):
    """Mutex watershed ; beta > 1 renforce la séparation (utile sur scans réels : petites +4 pts, mais grandes synthétiques -1,6 pt)."""
    import seg_eval as SE
    return SE.mws(aff, min_size=min_size, beta=beta)


SMOOTH_PX = 1.0   # validé : -54 % de sommets, fidélité des limites à 2 px inchangée, couverture sans trou ni chevauchement


def vectorize_units(lab, transform, crs, smooth_px=None):
    """Polygones des régions, lissés ENSEMBLE (limites communes simplifiées une seule fois : aucun vide ni chevauchement)."""
    import shapely
    from shapely.affinity import affine_transform
    smooth_px = SMOOTH_PX if smooth_px is None else smooth_px
    geoms = [shape(g) for g, v in shapes(lab.astype(np.int32), mask=lab > 0)]
    lines = shapely.node(shapely.union_all(shapely.boundary(np.array(geoms, dtype=object))))
    faces = shapely.get_parts(shapely.polygonize(shapely.get_parts(lines)))
    xy = shapely.get_coordinates(shapely.point_on_surface(faces))
    vals = lab[np.clip(xy[:, 1].astype(int), 0, lab.shape[0] - 1), np.clip(xy[:, 0].astype(int), 0, lab.shape[1] - 1)]
    keep = vals > 0; faces, vals = faces[keep], vals[keep]
    if smooth_px > 0:
        faces = shapely.coverage_simplify(faces, smooth_px, simplify_boundary=False)
    m = [transform.a, transform.b, transform.d, transform.e, transform.c, transform.f]
    G = gpd.GeoDataFrame({"pid": vals.astype(int)}, geometry=[affine_transform(f, m) for f in faces], crs=crs)
    P = G.dissolve("pid").reset_index()
    P["geometry"] = P.geometry.make_valid()
    return P


# réglages validés (banc de validation, confirmés sur le test) : seuil failles 0.2 (F1 réel 0.63 -> 0.76), région minimale 20 px
FAULT_THR, MWS_MIN, MWS_BETA = 0.2, 20, 1.0
# Modèles v2 : poids des répulsions légèrement relevé. À 1,00 une seule brèche dans un contact pâle fait fusionner deux
# grandes unités ; choisi sur la validation BRGM (ARAND 0,101 -> 0,083), voir docs/EXPERIMENTS_V2.md §19.
MWS_BETA_V2 = 1.01

INFER_SCALE = float(os.environ.get("RIX_SCALE", 1.5))    # échelle d'agrandissement (petits polygones) ; 1.5 depuis v0.8
INFER_FUSE = os.environ.get("RIX_FUSE", "1") == "1"         # fusion échelle 1 + échelle agrandie (voir JOURNAL v0.4)


def segment(model, rgb, tta=False, scale=None, fuse=None):
    """Segmentation finale. Par défaut : intersection des régions de l'échelle 1 (sépare mieux les grandes unités) et de
    l'échelle agrandie (trouve les petites), éclats < MWS_MIN px rattachés au voisin. Probabilité de faille : échelle 1.
    Test officiel, scans réels : grandes 93,4 -> 94,5 %, petites 74,8 -> 77,0 %, surface 98,3 -> 98,5 %."""
    import seg_eval as SE
    fuse = INFER_FUSE if fuse is None else fuse
    s = INFER_SCALE if scale is None else scale
    if not fuse or s == 1:
        return segment_scale(model, rgb, tta, s)
    a, pf = segment_scale(model, rgb, tta, 1.0)
    b, _ = segment_scale(model, rgb, tta, s)
    _, inv = np.unique(a.astype(np.int64) * (int(b.max()) + 1) + b, return_inverse=True)
    return SE.remove_small(inv.reshape(a.shape).astype(np.int32) + 1, MWS_MIN), pf


def segment_scale(model, rgb, tta=False, scale=None):
    """Affinités sur l'image agrandie x scale -> MWS -> retour à la résolution d'origine (plus proche voisin).
    La probabilité de faille est ramenée à la résolution d'origine par moyenne (interpolation linéaire anti-crénelage)."""
    from skimage.transform import resize
    import seg_eval as SE
    s = INFER_SCALE if scale is None else scale
    H, W = rgb.shape[:2]
    if s == 1:
        aff, pf = infer(model, rgb, tta=tta)
        return mws(aff, MWS_MIN, getattr(model, "mws_beta", MWS_BETA)), pf
    big = (resize(rgb, (round(H * s), round(W * s)), order=1, anti_aliasing=False, preserve_range=True)).astype(np.uint8)
    aff, pf = infer(model, big, tta=tta); del big
    lab = mws(aff, int(MWS_MIN * s * s), getattr(model, "mws_beta", MWS_BETA)); del aff
    yi = np.minimum((np.arange(H) * s + s / 2).astype(int), lab.shape[0] - 1)
    xi = np.minimum((np.arange(W) * s + s / 2).astype(int), lab.shape[1] - 1)
    lab = SE.remove_small(lab[yi][:, xi], MWS_MIN)
    pf = resize(pf, (H, W), order=1, anti_aliasing=True).astype(np.float32)
    return lab, pf


FAULT_LINE_THR = 0.05   # choisi sur la validation (scans réels F1 0.75 ; test 0.80 ; synthétique 0.88)


def _crs_to_meters_factor(crs):
    """Facteur de conversion vers le mètre pour un SCR projeté (None si géographique ou inconnu)."""
    if crs is None:
        return 1.0
    try:
        from pyproj import CRS
        c = CRS.from_user_input(crs)
        if c.is_geographic:
            return None
        return float(c.axis_info[0].unit_conversion_factor or 1.0)
    except Exception:
        return 1.0


def _geom_lengths_km(gdf):
    """Longueurs en km, exactes sur l'ellipsoïde WGS84 si le SCR est géographique."""
    if not len(gdf):
        return pd.Series([], dtype=float, index=gdf.index)
    fac = _crs_to_meters_factor(gdf.crs)
    if fac is None:
        from pyproj import Geod
        geod = Geod(ellps="WGS84")
        return pd.Series([abs(geod.geometry_length(g)) / 1000.0 for g in gdf.geometry], index=gdf.index).round(2)
    return (gdf.length * fac / 1000.0).round(2)


def _geom_areas_km2(gdf):
    """Surfaces en km², exactes sur l'ellipsoïde WGS84 si le SCR est géographique."""
    if not len(gdf):
        return pd.Series([], dtype=float, index=gdf.index)
    fac = _crs_to_meters_factor(gdf.crs)
    if fac is None:
        from pyproj import Geod
        geod = Geod(ellps="WGS84")
        return pd.Series([abs(geod.geometry_area_perimeter(g)[0]) / 1e6 for g in gdf.geometry], index=gdf.index).round(3)
    return (gdf.area * (fac ** 2) / 1e6).round(3)


def vectorize_faults(pf, transform, crs, thr=None, min_px=8):
    """Failles : squelette de la carte de probabilité (petites coupures refermées), découpé aux jonctions,
    chaque tronçon ordonné puis raccroché à ses jonctions."""
    import fault_seg as FS
    thr = FAULT_LINE_THR if thr is None else thr
    lines = []
    for path in FS.segments(pf, thr=thr, close=1, min_px=min_px):
        if len(path) >= 2:
            lines.append(LineString([transform * (x + 0.5, y + 0.5) for y, x in path]).simplify(abs(transform.a)))
    F = gpd.GeoDataFrame({"type": ["indéterminée"] * len(lines)}, geometry=lines, crs=crs)
    F["longueur_km"] = _geom_lengths_km(F)
    return F


# ------------------------------------------------------------------ 4. OCR
OCR_ALLOW = os.environ.get("RIX_OCR_ALLOW", "1") == "1"   # lecture limitée aux caractères des codes de la légende


def code_alphabet(codes):
    import naming_model as NM
    return "".join(sorted({ch for c in codes for ch in str(c).translate(NM.SUP) if ch.isalnum()}))


def detect_text_from_sep(p_text, thr=0.35, min_h=5, max_h=44, min_w=4, max_w=130):
    """Détecteur de boîtes de texte intégré à coût nul (0 modèle externe) depuis le canal 4 (`text`) de `SeparatorV2`.

    Regroupe les glyphes sur une même ligne de base (tolère indices/exposants) tout en écartant les traits fins
    allongés (traits de rappel, contacts) et les gros blocs fusionnés (re-seuillés à `max(thr+0.25, 0.60)`).
    """
    cols = ["text", "conf", "cx", "cy", "x0", "x1", "y0", "y1"]
    if p_text is None:
        return pd.DataFrame(columns=cols)
    mask = p_text >= thr
    lbl, n = ndi.label(mask, structure=np.ones((3, 3), dtype=np.int8))
    if n == 0:
        return pd.DataFrame(columns=cols)
    objs = ndi.find_objects(lbl)
    glyphs = []
    for k, sl in enumerate(objs, 1):
        if sl is None:
            continue
        y0, y1 = sl[0].start, sl[0].stop
        x0, x1 = sl[1].start, sl[1].stop
        h, w = y1 - y0, x1 - x0
        comp = lbl[sl] == k
        area = int(comp.sum())
        if area < 4 or h < 3 or w < 2:
            continue
        if h > max_h or w > max_w:
            sub_m = (p_text[sl] >= max(thr + 0.25, 0.60)) & comp
            slbl, sn = ndi.label(sub_m)
            for sk, ssl in enumerate(ndi.find_objects(slbl), 1):
                if ssl is None:
                    continue
                sy0, sy1 = y0 + ssl[0].start, y0 + ssl[0].stop
                sx0, sx1 = x0 + ssl[1].start, x0 + ssl[1].stop
                sh, sw = sy1 - sy0, sx1 - sx0
                sa = int((slbl[ssl] == sk).sum())
                if sa >= 5 and 3 <= sh <= max_h and 2 <= sw <= max_w:
                    glyphs.append([sx0, sy0, sx1, sy1, sa])
            continue
        fill = area / max(1, w * h)
        if max(w, h) >= 18 and fill < 0.18:
            continue
        glyphs.append([x0, y0, x1, y1, area])

    if not glyphs:
        return pd.DataFrame(columns=cols)

    m = len(glyphs)
    par = list(range(m))
    def find(a):
        while par[a] != a:
            par[a] = par[par[a]]
            a = par[a]
        return a

    glyphs.sort(key=lambda g: g[0])
    for i in range(m):
        x0, y0, x1, y1, _ = glyphs[i]
        hi = y1 - y0
        for j in range(i + 1, m):
            bx0, by0, bx1, by1, _ = glyphs[j]
            if bx0 - x1 > max(6, int(0.70 * hi)):
                break
            hj = by1 - by0
            ov_y = min(y1, by1) - max(y0, by0)
            min_hp, max_hp = min(hi, hj), max(hi, hj)
            if max(0, bx0 - x1) > max(4.5, 0.50 * max_hp):
                continue
            if ov_y >= 0.25 * min_hp and max_hp <= 2.4 * max(min_hp, 3):
                ri, rj = find(i), find(j)
                if ri != rj:
                    par[rj] = ri

    groups = {}
    for i, g in enumerate(glyphs):
        groups.setdefault(find(i), []).append(g)

    rows = []
    for gs in groups.values():
        x0 = min(g[0] for g in gs)
        y0 = min(g[1] for g in gs)
        x1 = max(g[2] for g in gs)
        y1 = max(g[3] for g in gs)
        bw, bh = x1 - x0, y1 - y0
        if bh < min_h or bh > max_h or bw < min_w or bw > max_w:
            continue
        if sum(g[4] for g in gs) < 10:
            continue
        peak = float(p_text[y0:y1, x0:x1].max())
        rows.append(dict(text="", conf=round(peak, 3), cx=0.5 * (x0 + x1), cy=0.5 * (y0 + y1),
                         x0=float(x0), x1=float(x1), y0=float(y0), y1=float(y1)))
    return pd.DataFrame(rows, columns=cols)


def _merge_text_boxes(primary, extra, iou_thr=0.25):
    """Ajoute les boîtes de `extra` (ex. SeparatorV2) qui ne recouvrent aucune boîte déjà détectée dans `primary`."""
    if not len(extra):
        return primary
    if not len(primary):
        return extra.reset_index(drop=True)
    p_boxes = primary[["x0", "y0", "x1", "y1"]].values
    p_areas = np.maximum(1.0, (p_boxes[:, 2] - p_boxes[:, 0]) * (p_boxes[:, 3] - p_boxes[:, 1]))
    keep = []
    for r in extra.itertuples():
        ix0 = np.maximum(p_boxes[:, 0], r.x0)
        iy0 = np.maximum(p_boxes[:, 1], r.y0)
        ix1 = np.minimum(p_boxes[:, 2], r.x1)
        iy1 = np.minimum(p_boxes[:, 3], r.y1)
        inter = np.maximum(0.0, ix1 - ix0) * np.maximum(0.0, iy1 - iy0)
        ea = max(1.0, (r.x1 - r.x0) * (r.y1 - r.y0))
        iou = inter / (p_areas + ea - inter + 1e-6)
        if float(iou.max()) < iou_thr:
            keep.append(r.Index)
    if not keep:
        return primary
    return pd.concat([primary, extra.loc[keep]], ignore_index=True)


def read_text(rgb, reader, B=1024, OV=96, allow=None, sep_probs=None):
    """Détecte les boîtes de texte via `reader` (ex. EasyOCR) et/ou le canal `text` de `SeparatorV2` (hors-ligne léger).
    Si `reader` est None, fonctionne 100 % hors-ligne sans EasyOCR grâce à `SeparatorV2`."""
    cols = ["text", "conf", "cx", "cy", "x0", "x1", "y0", "y1"]
    words = []
    if reader is not None:
        kw = dict(allowlist=allow) if allow else {}
        H, W = rgb.shape[:2]
        for y in range(0, H, B - OV):
            for x in range(0, W, B - OV):
                for box, txt, conf in reader.readtext(rgb[y:y + B, x:x + B], mag_ratio=2.0, text_threshold=0.6, low_text=0.3, **kw):
                    b = np.array(box) + [x, y]; cx, cy = b.mean(0)
                    if (x > 0 and cx < x + OV / 2) or (y > 0 and cy < y + OV / 2):
                        continue
                    words.append(dict(text=txt, conf=conf, cx=cx, cy=cy, x0=b[:, 0].min(), x1=b[:, 0].max(), y0=b[:, 1].min(), y1=b[:, 1].max()))
    df = pd.DataFrame(words, columns=cols)
    if sep_probs is not None and len(sep_probs) > 4:
        sep_df = detect_text_from_sep(sep_probs[4])
        df = _merge_text_boxes(df, sep_df)
    return df


READ_CONF = 0.6
SWATCH_ENC = None   # comparateur de cases appris (swatch_match.Enc) ; nécessite legend['swatch'] (images des cases)
CODE_READER = None   # lecteur de codes géologiques entraîné (code_reader.Reader) ; None = OCR générique seul


def reread_codes(rgb, words, reader=None, pad=2, vocab=None):
    """Relit chaque texte détecté avec le lecteur de codes géologiques (Є, Ʀ, exposants, petites capitales) :
    ajoute 'code_lu' (code exact de la légende ou canonique) et 'code_conf'.
    Si `vocab` (codes de la légende) est fourni, active le décodage CTC contraint au dictionnaire."""
    reader = reader or CODE_READER
    if reader is None or not len(words):
        return words
    from PIL import Image
    H, W = rgb.shape[:2]; ims = []
    for w in words.itertuples():
        x0, x1 = int(max(0, w.x0 - pad)), int(min(W, w.x1 + pad)); y0, y1 = int(max(0, w.y0 - pad)), int(min(H, w.y1 + pad))
        ims.append(Image.fromarray(rgb[y0:max(y1, y0 + 4), x0:max(x1, x0 + 4)]))
    import inspect
    use_vocab = vocab is not None and "vocab" in inspect.signature(reader.read).parameters
    out = []
    for i in range(0, len(ims), 256):
        chunk = ims[i:i + 256]
        out += reader.read(chunk, vocab=vocab) if use_vocab else reader.read(chunk)
    words = words.copy(); words["code_lu"] = [o[0] for o in out]; words["code_conf"] = [o[1] for o in out]
    # Si une boîte provient de SeparatorV2 (text=="") et est relue sûrement, renseigne aussi `text` pour les attributs
    if "text" in words.columns:
        empty_t = words["text"].fillna("").astype(str) == ""
        sure_r = words["code_conf"] >= READ_CONF
        words.loc[empty_t & sure_r, "text"] = words.loc[empty_t & sure_r, "code_lu"]
    return words


# ------------------------------------------------------------------ 5. nommage
def swatch_features(lab_pixels):
    """Signature d'une case de légende / d'un polygone : couleur dominante, couleurs claire et foncée du motif, texture."""
    px = lab_pixels[lab_pixels[:, 0] > 45]
    if len(px) < 20:
        px = lab_pixels
    L = px[:, 0]; med = np.percentile(L, 50)
    return np.concatenate([np.median(px, 0), np.median(px[L >= med], 0), np.median(px[L <= med], 0), px.std(0) / 4])


def ocr_candidates(rgb, lab, words, vocab, naming_pkl, flt=None, sep_probs=None):
    """Toutes les paires (code lu, polygone candidat) avec leur score appris ; et l'affectation un code -> un polygone."""
    import naming_model as NM
    NM.set_vocab(vocab)
    mdl = pickle.load(open(naming_pkl, "rb"))
    reg = dict(inst=lab, rgb=rgb, lum=rgb.astype(np.float32) @ np.array([0.299, 0.587, 0.114], np.float32),
               area=np.bincount(lab.ravel()), flt=flt, sep_probs=sep_probs)
    rows = []
    for k, wd in enumerate(words.itertuples()):
        cq = NM.to_codes(wd.text)
        cl = getattr(wd, "code_lu", None)
        if cl and getattr(wd, "code_conf", 0) >= READ_CONF:          # lecture du lecteur spécialisé : prioritaire si le code existe
            exact = NM.canon_lookup(cl)
            if exact:
                cq = [(exact, 1.0)] + [x for x in cq if x[0] != exact]
        if not cq:
            continue
        class _W: pass
        w = _W(); w.__dict__.update(wd._asdict()); w.q = cq[0][1]
        cand = NM.candidates(reg, w)
        for code, q in cq:      # un mot ambigu (exposant perdu) donne une ligne par code possible
            for r in cand:
                r = dict(r, qualite_code=q); r.update(region="carte", word=k, code=code, lu=wd.text); rows.append(r)
    if not rows:
        return pd.DataFrame(columns=["word", "code", "s"]), {}
    D = pd.DataFrame(rows)
    D["s"] = mdl["model"].predict_proba(D[mdl["features"]])[:, 1]
    return D, NM.assign(D, D["s"].values)

INSIDE_FEATS = ["n_in", "din", "n_in_other"]
INK_FEATS = ["ink_L", "ink_C", "ink_h", "ink_dark", "txt_h"]   # encre et taille du texte lu (v0.7)   # lectures du code À L'INTÉRIEUR du polygone (v0.6)
RANK_FEATS = ["d_norm", "d_rel", "rang", "gap12", "d_ratio", "ocr", "ocr_assigne", "ocr_rel", "lu", "n_lu", "dist_lu", "log_aire",
              "q_code", "n_alt"]

def word_ink(rgb, words):
    """Couleur de l'encre et taille de chaque texte lu : les codes d'unités sont imprimés en noir, les âges de croûte
    océanique en rose, les toponymes en bleu/brun. Ajoute ink_L, ink_C, ink_h (teinte), ink_dark (part de pixels sombres), txt_h."""
    lab = sk_rgb2lab(rgb) if len(words) else None
    H, W = rgb.shape[:2]; out = []
    for w in words.itertuples():
        y0, y1 = int(max(0, w.y0)), int(min(H, max(w.y1, w.y0 + 1))); x0, x1 = int(max(0, w.x0)), int(min(W, max(w.x1, w.x0 + 1)))
        px = lab[y0:y1, x0:x1].reshape(-1, 3)
        if len(px) < 4:
            out.append((50.0, 0.0, 0.0, 0.0, float(y1 - y0))); continue
        L = px[:, 0]; ink = px[L <= np.percentile(L, 20)]
        a, b = np.median(ink[:, 1]), np.median(ink[:, 2])
        out.append((float(np.median(ink[:, 0])), float(np.hypot(a, b)), float(np.arctan2(b, a)), float((L < 35).mean()), float(y1 - y0)))
    W_ = words.copy()
    W_[["ink_L", "ink_C", "ink_h", "ink_dark", "txt_h"]] = np.array(out) if out else np.zeros((0, 5))
    return W_


def inside_reads(lab, words, D):
    """Codes lus DANS chaque polygone : (poly, code) -> nombre de lectures et distance max au bord du polygone.
    Une étiquette d'une petite unité voisine est collée à cette unité (près d'un bord) ; l'étiquette d'une grande unité
    (ex. Q sur la mer) est imprimée en plein milieu."""
    if lab is None or not len(D):
        return {}, {}
    e = np.zeros(lab.shape, bool); e[:, :-1] |= lab[:, :-1] != lab[:, 1:]; e[:-1, :] |= lab[:-1, :] != lab[1:, :]
    dt = ndi.distance_transform_edt(~e)
    H, W = lab.shape; cnt, dmax, tot = {}, {}, {}
    for w, c in D[["word", "code"]].drop_duplicates().values:
        r = words.iloc[w]; y, x = int(np.clip(r.cy, 0, H - 1)), int(np.clip(r.cx, 0, W - 1)); p = lab[y, x]
        if p == 0:
            continue
        cnt[(p, c)] = cnt.get((p, c), 0) + 1; dmax[(p, c)] = max(dmax.get((p, c), 0.0), float(dt[y, x]))
    for w in D.word.unique():
        r = words.iloc[w]; p = lab[int(np.clip(r.cy, 0, H - 1)), int(np.clip(r.cx, 0, W - 1))]
        tot[p] = tot.get(p, 0) + 1
    return {k: (v, dmax[k]) for k, v in cnt.items()}, tot


def rank_pairs(pids, feats, areas, cents, codes, Fm, D, ch, words, K=12, lab=None):
    """Paires (polygone, code candidat) et leurs indices. Candidats = K cases de légende les plus proches + codes lus par l'OCR.
    Indices : uniquement le texte lu sur la carte et la légende (pas de propagation d'apparence entre polygones)."""
    cidx = {c: i for i, c in enumerate(codes)}
    d = np.linalg.norm(feats[:, None, :] - Fm[None], axis=2)
    E, lu_pos, asg = {}, {}, {}
    if len(D):
        for (p, c), s in D.groupby(["poly", "code"]).s.max().items():
            E[(p, c)] = s
        for w, c in D[["word", "code"]].drop_duplicates().values:
            lu_pos.setdefault(c, []).append((words.iloc[w].cy, words.iloc[w].cx))
    for (_, w), (_, p, c, s) in ch.items():
        asg[(p, c)] = max(asg.get((p, c), 0), s)
        if len(D):   # mot ambigu : tous ses codes possibles sur ce polygone sont "affectés"
            for c2 in D.loc[(D.word == w) & (D.poly == p), "code"].unique():
                asg[(p, c2)] = max(asg.get((p, c2), 0), s)
    Ep = {}
    for (p, c), s in E.items():
        Ep.setdefault(p, []).append(c)
    lu_pos = {c: np.array(v) for c, v in lu_pos.items()}
    INS, TOT = inside_reads(lab, words, D)
    for (p, c) in INS:
        Ep.setdefault(p, []).append(c)
    rows = []
    for i, p in enumerate(pids):
        o = np.argsort(d[i]); rank = np.empty(len(codes), int); rank[o] = np.arange(len(codes))
        cand = list(dict.fromkeys(list(codes[o[:K]]) + [c for c in Ep.get(p, []) if c in cidx]))
        emax = max([E[(p, c)] for c in Ep.get(p, [])] + [0]); gap = d[i, o[1]] - d[i, o[0]] if len(o) > 1 else 0
        for c in cand:
            j = cidx[c]; pos = lu_pos.get(c)
            rows.append(dict(poly=p, code=c, d=d[i, j], d_rel=d[i, j] - d[i, o[0]], rang=rank[j], gap12=gap,
                             ocr=E.get((p, c), 0), ocr_assigne=asg.get((p, c), 0), ocr_max_poly=emax,
                             lu=int(pos is not None), n_lu=0 if pos is None else len(pos),
                             dist_lu=5000 if pos is None else np.hypot(pos[:, 0] - cents[i][0], pos[:, 1] - cents[i][1]).min(),
                             log_aire=np.log(areas[i]),
                             n_in=INS.get((p, c), (0, 0))[0], din=INS.get((p, c), (0, 0.0))[1],
                             n_in_other=TOT.get(p, 0) - INS.get((p, c), (0, 0))[0]))
    X = pd.DataFrame(rows)
    INK = ["ink_L", "ink_C", "ink_h", "ink_dark", "txt_h"]
    if len(D) and all(c in words for c in INK):
        best = D.sort_values("s", ascending=False).drop_duplicates(["poly", "code"])[["poly", "code", "word"]]
        best[INK] = words.iloc[best.word.values][INK].values
        X = X.merge(best.drop(columns="word"), on=["poly", "code"], how="left")
        # encre du code le plus lu sur la carte (même s'il n'est pas lu près de ce polygone)
    for c in INK:
        X[c] = X[c].fillna(-1.0) if c in X else -1.0
    X["d_ratio"] = X.d_rel / (X.gap12 + 1); X["d_norm"] = X.d / X.d.median(); X["ocr_rel"] = X.ocr - X.ocr_max_poly
    # ambiguïté de lecture : qualité de la correspondance texte -> code, nombre de codes possibles pour le mot (exposant perdu)
    if len(D) and "qualite_code" in D:
        nalt = D.groupby("word").code.nunique().rename("nalt")
        a = D.join(nalt, on="word").groupby(["poly", "code"]).agg(q_code=("qualite_code", "max"), n_alt=("nalt", "min")).reset_index()
        X = X.merge(a, on=["poly", "code"], how="left")
    for c in ("q_code", "n_alt"):
        X[c] = X[c].fillna(0) if c in X else 0.0
    return X

def add_swatch_feats(X, rgb, lab, ids, legend):
    """Ressemblance couleur + motif (comparateur appris) entre chaque polygone et la case de chaque code candidat."""
    import swatch_match as SM
    has = SWATCH_ENC is not None and "swatch" in legend and legend.swatch.notna().any()
    if not has:
        X["sw_sim"], X["sw_rank"], X["sw_gap"] = -1.0, 999, 2.0
        return X
    L = legend[legend.swatch.notna()]
    ES = SM.embed_images(SWATCH_ENC, list(L.swatch.values)); EP = SM.poly_embeddings(SWATCH_ENC, rgb, lab, ids)
    S = EP @ ES.T; rank = np.argsort(np.argsort(-S, 1), 1); best = S.max(1)
    pi = {p_: k for k, p_ in enumerate(ids)}; ci = {c: j for j, c in enumerate(L.index)}
    k = X.poly.map(pi).values; j = X.code.map(lambda c: ci.get(c, -1)).values; jj = np.maximum(j, 0)
    X["sw_sim"] = np.where(j >= 0, S[k, jj], -1.0); X["sw_rank"] = np.where(j >= 0, rank[k, jj], 999)
    X["sw_gap"] = np.where(j >= 0, best[k] - S[k, jj], 2.0)
    return X


CALIB_LEGEND = os.environ.get("RIX_CALIB_LEGEND", "1") == "1"
RESPLIT_CONFLICTS = os.environ.get("RIX_RESPLIT", "1") == "1"


def calibrate_legend_feats(ids, feats, areas, codes, Fm, ch, min_anchors=5, min_score=0.85, min_area=200, max_shift=15.0, reg_lam=8.0):
    """Corrige un décalage colorimétrique (contraste, luminosité, jaunissement de scan) entre la planche de légende
    et la carte par régression affine régularisée robuste (gain + biais par canal Lab) avec rejet des ancres OCR fausses."""
    if not len(ch) or len(codes) == 0:
        return Fm
    pi = {int(p): k for k, p in enumerate(ids)}
    ci = {c: j for j, c in enumerate(codes)}
    by_code = {}
    for (_, _), (_, p, c, s) in ch.items():
        if s < min_score or p not in pi or c not in ci:
            continue
        k = pi[p]
        if areas[k] < min_area:
            continue
        prev = by_code.get(c)
        if prev is None or areas[k] > prev[0]:
            by_code[c] = (areas[k], Fm[ci[c], :9], feats[k, :9])
    if len(by_code) < min_anchors:
        return Fm
    X = np.stack([v[1] for v in by_code.values()], axis=0).astype(np.float64)
    Y = np.stack([v[2] for v in by_code.values()], axis=0).astype(np.float64)
    # 1. Rejet robuste des ancres OCR corrompues (filtre médian sur les écarts Lab)
    diff = Y - X
    med_d = np.median(diff, axis=0)
    res = np.linalg.norm(diff[:, :3] - med_d[None, :3], axis=1)
    med_res = float(np.median(res))
    inliers = res <= max(12.0, 3.0 * med_res)
    if int(inliers.sum()) < min_anchors:
        inliers = np.ones(len(X), dtype=bool)
    Xi, Yi = X[inliers], Y[inliers]
    # 2. Ajustement affine centré par canal (régularisation douce vers gain=1, zéro biais sur décalage additif pur)
    out = Fm.copy()
    max_tot = max_shift * 2.0
    for j in range(9):
        if float(np.std(Xi[:, j])) < 2.5:
            sh = float(np.clip(np.median(Yi[:, j] - Xi[:, j]), -max_shift, max_shift))
            out[:, j] = Fm[:, j] + sh
        else:
            mx, my = float(Xi[:, j].mean()), float(Yi[:, j].mean())
            xc, yc = Xi[:, j] - mx, Yi[:, j] - my
            g = float(np.clip((np.dot(xc, yc) + reg_lam) / (np.dot(xc, xc) + reg_lam), 0.55, 1.45))
            b = my - g * mx
            # 2e passe robuste sur les résidus affines (rejette un outlier masqué par la translation)
            r_aff = np.abs(Yi[:, j] - (g * Xi[:, j] + b))
            m_aff = float(np.median(r_aff))
            keep2 = r_aff <= max(6.0, 3.0 * m_aff)
            if int(keep2.sum()) >= min_anchors and int(keep2.sum()) < len(Xi):
                mx2, my2 = float(Xi[keep2, j].mean()), float(Yi[keep2, j].mean())
                xc2, yc2 = Xi[keep2, j] - mx2, Yi[keep2, j] - my2
                g = float(np.clip((np.dot(xc2, yc2) + reg_lam) / (np.dot(xc2, xc2) + reg_lam), 0.55, 1.45))
                b = my2 - g * mx2
            pred = g * Fm[:, j] + b
            delta = np.clip(pred - Fm[:, j], -max_tot, max_tot)
            out[:, j] = Fm[:, j] + delta
    for j in (0, 3, 6):
        out[:, j] = np.clip(out[:, j], 0.0, 100.0)
    return out


def resplit_conflicting_polygons(rgb, lab, words, D, min_score=0.85, min_dist_px=20.0, min_dE=8.0, min_size=None):
    """Rétroaction sémantique OCR -> segmentation : si un polygone contient >= 2 étiquettes OCR sûres de codes
    différents et de couleurs locales distinctes, le re-découpe par watershed sur le gradient Lab lissé."""
    if not len(D) or not len(words):
        return lab, False
    from skimage.segmentation import watershed
    min_size = MWS_MIN if min_size is None else min_size
    H, W = lab.shape
    high = D[D["s"] >= min_score]
    if not len(high):
        return lab, False
    # regroupe par polygone les mots dont le centre tombe dans le polygone
    by_poly = {}
    for r in high.sort_values("s", ascending=False).drop_duplicates(["word", "poly"]).itertuples():
        w = words.iloc[int(r.word)]
        wy, wx = int(np.clip(round(w.cy), 0, H - 1)), int(np.clip(round(w.cx), 0, W - 1))
        if int(lab[wy, wx]) == int(r.poly):
            by_poly.setdefault(int(r.poly), []).append((str(r.code), wy, wx, float(r.s)))
    conflicts = {p: v for p, v in by_poly.items() if len({x[0] for x in v}) >= 2}
    if not conflicts:
        return lab, False
    lab_img = sk_rgb2lab(rgb)
    out = lab.copy()
    nxt = int(out.max()) + 1
    changed = False
    objs = ndi.find_objects(out)
    for p, entries in conflicts.items():
        if p <= 0 or p > len(objs) or objs[p - 1] is None:
            continue
        # garde la meilleure étiquette par code distinct, séparée d'au moins min_dist_px
        seeds = []
        for code, wy, wx, s in entries:
            if any(sc == code for sc, _, _ in seeds):
                continue
            if all(np.hypot(wy - sy, wx - sx) >= min_dist_px for _, sy, sx in seeds):
                seeds.append((code, wy, wx))
        if len(seeds) < 2:
            continue
        sl = objs[p - 1]
        y0, x0 = sl[0].start, sl[1].start
        mask = out[sl] == p
        Lsub = lab_img[sl]
        # vérifie que les couleurs locales autour des graines diffèrent vraiment (évite de couper sur erreur OCR)
        cols = []
        for _, wy, wx in seeds:
            ry, rx = wy - y0, wx - x0
            win_m = mask[max(0, ry - 12):ry + 13, max(0, rx - 12):rx + 13]
            win_L = Lsub[max(0, ry - 12):ry + 13, max(0, rx - 12):rx + 13]
            px = win_L[win_m]
            px = px[px[:, 0] > 35] if (px[:, 0] > 35).sum() >= 10 else px
            cols.append(np.median(px, 0) if len(px) else np.zeros(3))
        max_de = max(float(np.linalg.norm(cols[i] - cols[j])) for i in range(len(cols)) for j in range(i + 1, len(cols)))
        if max_de < min_dE:
            continue
        # watershed sur le gradient couleur Lab lissé (ignore l'encre fine et les motifs)
        smooth = ndi.gaussian_filter(Lsub, sigma=(2.0, 2.0, 0.0))
        grad = sum(np.hypot(ndi.sobel(smooth[..., c], 0), ndi.sobel(smooth[..., c], 1)) for c in range(3))
        markers = np.zeros(mask.shape, np.int32)
        for k, (_, wy, wx) in enumerate(seeds, 1):
            markers[wy - y0, wx - x0] = k
        ws = watershed(grad, markers=markers, mask=mask)
        counts = [int((ws == k).sum()) for k in range(1, len(seeds) + 1)]
        if min(counts) < min_size:
            continue
        # remplace le polygone p par les sous-régions (la 1re garde l'id p)
        sub_out = out[sl]
        for k in range(2, len(seeds) + 1):
            sub_out[ws == k] = nxt
            nxt += 1
        out[sl] = sub_out
        changed = True
    return out, changed


def name_polygons(rgb, lab, words, legend, naming_pkl, flt=None, ranker_pkl="legend_ranker.pkl", sure=None, check=0.5,
                  resplit=False, calibrate=None, sep_probs=None):
    """legend : DataFrame index=code, colonnes nom, age, lithologie, couleur_hex, feat (signature de la case).
    Retourne par polygone : code, source_nom, confiance, texte_lu, suggestions.
    source_nom : 'code lu sur la carte' / 'légende' (confiance >= sure), '… – à vérifier' (check <= confiance < sure), 'non identifiée'."""
    D, ch = ocr_candidates(rgb, lab, words, legend.index, naming_pkl, flt, sep_probs=sep_probs)
    if resplit:
        new_lab, did_split = resplit_conflicting_polygons(rgb, lab, words, D)
        if did_split:
            lab[:] = new_lab
            D, ch = ocr_candidates(rgb, lab, words, legend.index, naming_pkl, flt, sep_probs=sep_probs)
    R = pickle.load(open(ranker_pkl, "rb"))
    sure = sure if sure is not None else R.get("sure", 0.8)
    labc = sk_rgb2lab(rgb).reshape(-1, 3)
    ids = np.unique(lab[lab > 0])
    order = np.argsort(lab.ravel(), kind="stable"); sl = lab.ravel()[order]
    starts = np.searchsorted(sl, ids); ends = np.searchsorted(sl, ids, side="right")
    areas = ends - starts
    feats = np.stack([swatch_features(labc[order[a:b]]) for a, b in zip(starts, ends)])
    cents = ndi.center_of_mass(np.ones_like(lab), lab, ids)
    codes = np.array(legend.index); Fm = np.stack(legend.feat.values)
    do_calib = CALIB_LEGEND if calibrate is None else calibrate
    if do_calib:
        Fm = calibrate_legend_feats(ids, feats, areas, codes, Fm, ch)
    if any(f in R["features"] for f in INK_FEATS):
        words = word_ink(rgb, words)
    X = rank_pairs(ids, feats, areas, cents, codes, Fm, D, ch, words, K=R.get("K", 12), lab=lab)
    if "sw_sim" in R["features"]:
        X = add_swatch_feats(X, rgb, lab, ids, legend)
    X["p"] = R["model"].predict_proba(X[R["features"]])[:, 1]
    X = X.sort_values(["poly", "p"], ascending=[True, False])
    lu_txt = {}
    for (_, w), (_, p, c, s) in ch.items():
        lu_txt[(p, c)] = words.iloc[w].text
    out = {}
    for p, g in X.groupby("poly", sort=False):
        top = g.head(3); c, pr = top.code.iloc[0], float(top.p.iloc[0])
        sug = ", ".join(f"{a} ({b:.0%})" for a, b in zip(top.code, top.p))
        ocr = top.ocr.iloc[0] > 0
        src = "code lu sur la carte" if ocr else "couleur de la légende"
        if pr >= sure:
            out[p] = dict(code=c, source_nom=src, confiance=round(pr, 2), texte_lu=lu_txt.get((p, c), ""), suggestions=sug)
        elif pr >= check:   # trop peu fiable sur cartes réelles (31-64 % juste) : pas de nom, mais suggestion classée en tête
            out[p] = dict(code="", source_nom="non identifiée – suggestion probable", confiance=round(pr, 2), texte_lu=lu_txt.get((p, c), ""), suggestions=sug)
        else:
            out[p] = dict(code="", source_nom="non identifiée", confiance=round(pr, 2), texte_lu="", suggestions=sug)
    return pd.DataFrame.from_dict(out, orient="index")


def poly_signatures(rgb, lab):
    """Par polygone : aire, centre (y, x) et signature couleur/motif (swatch_features)."""
    labc = sk_rgb2lab(rgb).reshape(-1, 3)
    ids = np.unique(lab[lab > 0]); order = np.argsort(lab.ravel(), kind="stable"); sl = lab.ravel()[order]
    st, en = np.searchsorted(sl, ids), np.searchsorted(sl, ids, side="right")
    F = np.stack([swatch_features(labc[order[a:b]]) for a, b in zip(st, en)])
    cy, cx = np.array(ndi.center_of_mass(np.ones_like(lab), lab, ids)).reshape(-1, 2).T
    return pd.DataFrame(dict(aire=en - st, cy=cy, cx=cx), index=ids), F


PROP_PKL = os.path.join(HERE, "prop_model.pkl")


def propagate_codes(rgb, lab, N, prop_pkl=None, legend=None):
    """Piste 1 : les codes lus avec certitude sont propagés aux polygones de même couleur/motif sur TOUTE la carte."""
    import propagate as PR
    prop_pkl = PROP_PKL if prop_pkl is None else prop_pkl
    if not prop_pkl or not os.path.exists(prop_pkl):
        return N
    S, F = poly_signatures(rgb, lab)
    P = S.join(N)
    P["code"] = P.code.fillna(""); P["source_nom"] = P.source_nom.fillna("non identifiée")
    water = P.source_nom.values == "eau ou hors carte"
    lf = dict(zip(legend.index, legend.feat.values)) if legend is not None and "feat" in legend else None
    Q = PR.propagate(P.assign(source_nom=np.where(water, "eau", P.source_nom)), F, pickle.load(open(prop_pkl, "rb")), legend_feats=lf)
    Q["source_nom"] = np.where(water, "eau ou hors carte", Q.source_nom)
    return Q[N.columns]


def propagate_codes_with_embeddings(lab, N, unit_emb, cos_thr=0.88, margin=0.06):
    """Propagation par empreinte d'unité apprise (`UnitEmbedHead` v2.3) pour les polygones encore non identifiés.

    Chaque polygone est représenté par le centroïde L2-normalisé de ses pixels `unit_emb` (invariant aux plis,
    ombres, fond topo et papier jauni). Un polygone non nommé hérite du code le plus proche ssi la similarité
    cosinus dépasse `cos_thr` avec une marge >= `margin` sur le deuxième meilleur code.
    """
    if unit_emb is None or not len(N):
        return N
    N = N.copy()
    D, H, W = unit_emb.shape
    flat_lab = lab.reshape(-1)
    flat_emb = unit_emb.reshape(D, -1)
    ids = np.unique(flat_lab[flat_lab > 0])
    if len(ids) < 2:
        return N
    order = np.argsort(flat_lab, kind="stable")
    sl = flat_lab[order]
    st, en = np.searchsorted(sl, ids), np.searchsorted(sl, ids, side="right")
    cents = {}
    for pid, a, b in zip(ids, st, en):
        if b - a < 10:
            continue
        v = flat_emb[:, order[a:b]].mean(axis=1)
        nrm = float(np.linalg.norm(v))
        if nrm > 1e-6:
            cents[int(pid)] = v / nrm

    code_vecs = {}
    for pid, row in N.iterrows():
        c = str(row.get("code", "") or "")
        if c and int(pid) in cents:
            code_vecs.setdefault(c, []).append(cents[int(pid)])
    if not code_vecs:
        return N
    codes = list(code_vecs.keys())
    protos = np.stack([
        (np.mean(code_vecs[c], axis=0) / max(float(np.linalg.norm(np.mean(code_vecs[c], axis=0))), 1e-6))
        for c in codes
    ], axis=0)

    for pid, row in N.iterrows():
        c = str(row.get("code", "") or "")
        src = str(row.get("source_nom", "") or "")
        if c or src == "eau ou hors carte" or int(pid) not in cents:
            continue
        sims = protos @ cents[int(pid)]
        top_i = int(np.argmax(sims))
        best = float(sims[top_i])
        second = float(np.partition(sims, -2)[-2]) if len(sims) > 1 else -1.0
        if best >= cos_thr and (best - second) >= margin:
            N.at[pid, "code"] = codes[top_i]
            N.at[pid, "source_nom"] = "même couleur qu'une unité lue sur la carte"
            N.at[pid, "confiance"] = round(best, 2)
    return N


@torch.no_grad()
def infer_sep_probs(model, rgb, tile=512, stride=384):
    """Retourne les 7 canaux de probabilités de `SeparatorV2` (7 x H x W : fond, contact, côte, faille, texte, autre, topo),
    ou None si le modèle n'a pas de séparateur."""
    sep = getattr(model, "sep", None)
    if sep is None:
        return None
    dev = next(model.parameters()).device
    H, W = rgb.shape[:2]
    ph, pw = max(tile - H, 0), max(tile - W, 0)
    img = np.pad(rgb, ((0, ph), (0, pw), (0, 0)), mode="edge")
    Hp, Wp = img.shape[:2]
    acc = np.zeros((7, Hp, Wp), np.float32)
    ws = np.zeros((Hp, Wp), np.float32)
    hw = np.maximum(np.outer(np.hanning(tile), np.hanning(tile)), 1e-3).astype(np.float32)
    pos = lambda n: sorted(set(list(range(0, n - tile + 1, stride)) + [n - tile]))
    sep.eval()
    for y in pos(Hp):
        for x in pos(Wp):
            im = img[y:y + tile, x:x + tile]
            t = torch.from_numpy(np.ascontiguousarray(im).transpose(2, 0, 1))[None].to(dev)
            with torch.autocast(dev.type, enabled=False):
                _, ink_logits = sep(t)
            if hasattr(sep, "ink_probs"):
                probs = sep.ink_probs(ink_logits)[0].cpu().numpy()
            else:
                probs = torch.softmax(ink_logits.float(), dim=1)[0].cpu().numpy()
            acc[:, y:y + tile, x:x + tile] += probs * hw[None, :, :]
            ws[y:y + tile, x:x + tile] += hw
    return (acc / np.maximum(ws[None, :, :], 1e-6))[:, :H, :W]


@torch.no_grad()
def infer_ink_prob(model, rgb, tile=512, stride=384):
    """Retourne la carte H x W de probabilité d'encre (canaux 1..6 de SeparatorV2), ou None si le modèle n'a pas de séparateur."""
    sep = getattr(model, "sep", None)
    if sep is None:
        return None
    dev = next(model.parameters()).device
    H, W = rgb.shape[:2]
    ph, pw = max(tile - H, 0), max(tile - W, 0)
    img = np.pad(rgb, ((0, ph), (0, pw), (0, 0)), mode="edge")
    Hp, Wp = img.shape[:2]
    acc = np.zeros((Hp, Wp), np.float32)
    ws = np.zeros((Hp, Wp), np.float32)
    hw = np.maximum(np.outer(np.hanning(tile), np.hanning(tile)), 1e-3).astype(np.float32)
    pos = lambda n: sorted(set(list(range(0, n - tile + 1, stride)) + [n - tile]))
    sep.eval()
    for y in pos(Hp):
        for x in pos(Wp):
            im = img[y:y + tile, x:x + tile]
            t = torch.from_numpy(np.ascontiguousarray(im).transpose(2, 0, 1))[None].to(dev)
            with torch.autocast(dev.type, enabled=False):
                _, ink_logits = sep(t)
            # Canaux 1..6 = toute encre (contacts, failles, textes, topo, hachures)
            if hasattr(sep, "ink_probs"):
                probs = sep.ink_probs(ink_logits)[0]
                p_ink = (
                    probs[1:].max(dim=0).values.cpu().numpy()
                    if getattr(sep, "multi_label", True)
                    else (1.0 - probs[0]).cpu().numpy()
                )
            else:
                p_ink = (1.0 - torch.softmax(ink_logits.float(), dim=1)[0, 0]).cpu().numpy()
            acc[y:y + tile, x:x + tile] += p_ink * hw
            ws[y:y + tile, x:x + tile] += hw
    return (acc / np.maximum(ws, 1e-6))[:H, :W]


def poly_ink_masked_lab(rgb, lab, ink_prob=None, keep_frac=0.60, min_px=15):
    """Signature chromatique `raw_ink_masked_median` (0 paramètre, 93,2 % dégradé / 97,0 % propre) :
    médiane CIE-Lab sur les `keep_frac` (60 %) pixels les moins encrés de chaque polygone."""
    labc = sk_rgb2lab(rgb).reshape(-1, 3)
    flat_lab = lab.reshape(-1)
    flat_ink = ink_prob.reshape(-1) if ink_prob is not None else None
    ids = np.unique(flat_lab[flat_lab > 0])
    if len(ids) == 0:
        return {}
    order = np.argsort(flat_lab, kind="stable")
    sl = flat_lab[order]
    st, en = np.searchsorted(sl, ids), np.searchsorted(sl, ids, side="right")
    out = {}
    for pid, a, b in zip(ids, st, en):
        if b - a < min_px:
            continue
        idx = order[a:b]
        if flat_ink is not None and len(idx) >= 20:
            ink_v = flat_ink[idx]
            thr = float(np.quantile(ink_v, keep_frac))
            clean = idx[ink_v <= thr]
            if len(clean) >= 8:
                idx = clean
        out[int(pid)] = np.median(labc[idx], axis=0).astype(np.float32)
    return out


def _extract_legend_lab_map(legend):
    """Extrait {code: Lab (3,)} depuis le DataFrame de légende (`lab_med`, `feat[:3]`, ou `couleur_hex`)."""
    if legend is None or not len(legend):
        return {}
    out = {}
    has_lm = "lab_med" in legend.columns
    has_ft = "feat" in legend.columns
    has_hx = "couleur_hex" in legend.columns
    for code, row in legend.iterrows():
        c = str(code)
        if has_lm and row["lab_med"] is not None:
            v = np.asarray(row["lab_med"], dtype=np.float64)
            if v.shape == (3,) and np.isfinite(v).all():
                out[c] = v
                continue
        if has_ft and row["feat"] is not None:
            v = np.asarray(row["feat"], dtype=np.float64)
            if v.size >= 3 and np.isfinite(v[:3]).all():
                out[c] = v[:3]
                continue
        if has_hx and str(row["couleur_hex"] or "").strip():
            hx = str(row["couleur_hex"]).strip().lstrip("#")
            if len(hx) == 6:
                rgb1 = np.array([[[int(hx[0:2], 16), int(hx[2:4], 16), int(hx[4:6], 16)]]], dtype=np.uint8)
                out[c] = sk_rgb2lab(rgb1)[0, 0].astype(np.float64)
    return out


def _cluster_polygons_lab(pids, labs, cluster_de=8.0, max_hier=2500):
    """Regroupe les polygones par couleur propre sans effet de chaînage (lien moyen hiérarchique <= cluster_de)."""
    n = len(pids)
    if n == 0:
        return []
    if n == 1:
        return [[pids[0]]]
    if n <= max_hier:
        from scipy.cluster.hierarchy import fcluster, linkage
        from scipy.spatial.distance import pdist
        Z = linkage(pdist(labs, metric="euclidean"), method="average")
        labels = fcluster(Z, t=cluster_de, criterion="distance")
        groups = {}
        for p, g in zip(pids, labels):
            groups.setdefault(int(g), []).append(p)
        return list(groups.values())
    # Repli O(N*K) pour très grandes cartes (> 2500 polygones) : regroupement glouton par centroïde
    centers, groups = [], []
    for p, v in zip(pids, labs):
        if not centers:
            centers.append(v.copy())
            groups.append([p])
            continue
        d = np.linalg.norm(np.stack(centers) - v[None, :], axis=1)
        j = int(np.argmin(d))
        if float(d[j]) <= cluster_de:
            groups[j].append(p)
            k = len(groups[j])
            centers[j] = centers[j] + (v - centers[j]) / k
        else:
            centers.append(v.copy())
            groups.append([p])
    return groups


def propagate_codes_ink_masked(
    rgb,
    lab,
    N,
    ink_prob=None,
    legend=None,
    max_de=10.0,
    margin_de=3.0,
    keep_frac=0.60,
    cluster_de=8.0,
    veto_de=22.0,
    veto_gap=12.0,
    prop_leg_max_de=20.0,
    prop_leg_gap=10.0,
    leg_ambig_de=6.0,
    nn_weight=0.7,
):
    """Option A (v3) : nettoyage d'ancres sur Lab propre + regroupement sans chaînage + vote global + garde-fou légende.

    - Calibre les couleurs de légende de façon affine (robuste aux outliers) et applique un veto dur sur les ancres OCR
      manifestement contraires à la légende (`veto_de`/`veto_gap`), complété par un contrôle croisé inter-ancres sur
      Lab propre (filtré par encre).
    - Conserve les propagations sûres déjà validées par `prop_model` (12D + proximité spatiale) tant que leur code
      conserve au moins une ancre OCR valide et ne contredit pas la légende.
    - Regroupe les polygones par couleur propre sans effet de chaînage (`average` linkage <= `cluster_de`), fait voter
      les ancres pondérées par confiance × aire × accord légende, puis compare en distance hybride
      `nn_weight * d_nn + (1 - nn_weight) * d_med` tout en empêchant d'écraser une unité sœur non ancrée de la légende.
    """
    if not len(N):
        return N
    import propagate as PR
    N = N.copy()
    meds = poly_ink_masked_lab(rgb, lab, ink_prob=ink_prob, keep_frac=keep_frac)
    if len(meds) < 2:
        return N

    areas = np.bincount(lab.ravel())
    is_white = lambda v: (float(v[0]) > PR.WHITE_L) and (float(np.hypot(v[1], v[2])) < PR.WHITE_C)

    # 1. Ancres OCR uniquement (hors eau / blanc)
    ocr_anchors = {}
    for pid, row in N.iterrows():
        p = int(pid)
        c = str(row.get("code", "") or "")
        src = str(row.get("source_nom", "") or "")
        if c and src == PR.ANCHOR_SRC and p in meds and not is_white(meds[p]):
            ocr_anchors[p] = (c, float(row.get("confiance", 0.9) or 0.9))
    if not ocr_anchors:
        return N

    # 2. Calibration affine légende + veto dur sur ancres OCR (si légende disponible)
    leg_map = _extract_legend_lab_map(legend)
    leg_codes = sorted(leg_map.keys())
    lidx = {c: i for i, c in enumerate(leg_codes)}
    leg_lab_cal = None
    if leg_codes:
        leg_lab = np.stack([leg_map[c] for c in leg_codes], axis=0)
        xs, ys = [], []
        for p, (c, _) in ocr_anchors.items():
            if c in lidx:
                xs.append(leg_lab[lidx[c]])
                ys.append(meds[p])
        if len(xs) >= 5:
            g, b = PR._fit_affine_lab(xs, ys)
            leg_lab_cal = leg_lab * g[None, :] + b[None, :]
            leg_lab_cal[:, 0] = np.clip(leg_lab_cal[:, 0], 0.0, 100.0)
        else:
            leg_lab_cal = leg_lab

        # Veto dur sur ancres OCR contraires à la légende
        for p in list(ocr_anchors.keys()):
            c, _ = ocr_anchors[p]
            if c not in lidx:
                continue
            d_all = np.linalg.norm(leg_lab_cal - meds[p][None, :], axis=1)
            d_own = float(d_all[lidx[c]])
            d_min = float(d_all.min())
            if d_own > veto_de and (d_own - d_min) > veto_gap:
                del ocr_anchors[p]
                N.at[p, "code"] = ""
                N.at[p, "source_nom"] = "non identifiée – conflit légende"
                N.at[p, "confiance"] = 0.0

    # 2b. Contrôle croisé inter-ancres sur Lab propre (rattrape les erreurs OCR sous veto_de confirmées par la légende)
    if len(ocr_anchors) >= 4:
        apids = list(ocr_anchors.keys())
        acodes = np.array([ocr_anchors[p][0] for p in apids], dtype=object)
        alabs = np.stack([meds[p] for p in apids], axis=0)
        D_anc = np.linalg.norm(alabs[:, None, :] - alabs[None, :, :], axis=2)
        np.fill_diagonal(D_anc, np.inf)
        to_drop = []
        for k, p in enumerate(apids):
            c = acodes[k]
            same = acodes == c
            d_s = float(D_anc[k, same].min()) if same.sum() > 1 else np.inf
            other = ~same
            if not other.any():
                continue
            j = int(np.argmin(np.where(other, D_anc[k], np.inf)))
            c2 = acodes[j]
            sup = int(((acodes == c2) & (D_anc[k] < min(d_s, 8.0))).sum())
            if float(D_anc[k, j]) < 0.5 * d_s and sup >= 2:
                leg_confirms = True
                if leg_lab_cal is not None and c in lidx and c2 in lidx:
                    d_c = float(np.linalg.norm(leg_lab_cal[lidx[c]] - alabs[k]))
                    d_c2 = float(np.linalg.norm(leg_lab_cal[lidx[c2]] - alabs[k]))
                    leg_confirms = (d_c2 + 3.0 < d_c)
                if leg_confirms:
                    to_drop.append(p)
        for p in to_drop:
            del ocr_anchors[p]
            N.at[p, "code"] = ""
            N.at[p, "source_nom"] = "non identifiée – conflit ancres"
            N.at[p, "confiance"] = 0.0

    if not ocr_anchors:
        return N

    # Nettoie les propagations antérieures uniquement si leur code n'a plus d'ancre OCR valide ou contredit la légende
    # (préserve les attributions directes `couleur de la légende` tant qu'elles ne contredisent pas la légende calibrée)
    valid_anchor_codes = {c for c, _ in ocr_anchors.values()}
    prop_src = "même couleur qu'une unité lue sur la carte"
    for pid, row in N.iterrows():
        p = int(pid)
        c = str(row.get("code", "") or "")
        src = str(row.get("source_nom", "") or "")
        if not c or src == PR.ANCHOR_SRC or p not in meds:
            continue
        if src == prop_src and c not in valid_anchor_codes:
            N.at[p, "code"] = ""
            N.at[p, "source_nom"] = "non identifiée"
        elif leg_lab_cal is not None and c in lidx:
            d_all = np.linalg.norm(leg_lab_cal - meds[p][None, :], axis=1)
            d_own = float(d_all[lidx[c]])
            d_min = float(d_all.min())
            if d_own > veto_de and (d_own - d_min) > veto_gap:
                N.at[p, "code"] = ""
                N.at[p, "source_nom"] = "non identifiée"

    unanc_mask = np.array([lc not in valid_anchor_codes for lc in leg_codes], dtype=bool) if leg_codes else None

    def _passes_full_legend_prop_guard(v_lab, cand_code):
        """Empêche d'assigner un code chromatiquement contraire à la légende ou d'écraser une unité sœur non ancrée."""
        if leg_lab_cal is None or cand_code not in lidx:
            return True
        d_all = np.linalg.norm(leg_lab_cal - v_lab[None, :], axis=1)
        d_own = float(d_all[lidx[cand_code]])
        d_min = float(d_all.min())
        if d_own > prop_leg_max_de and (d_own - d_min) > prop_leg_gap:
            return False
        if leg_ambig_de is not None and unanc_mask is not None and unanc_mask.any():
            d_unanc_min = float(d_all[unanc_mask].min())
            if d_unanc_min + leg_ambig_de < d_own:
                return False
        return True

    # Prototypes par code à partir des ancres OCR validées + propagations N1 validées (même codes)
    code_vecs = {}
    for pid, row in N.iterrows():
        p = int(pid)
        c = str(row.get("code", "") or "")
        src = str(row.get("source_nom", "") or "")
        if not c or p not in meds or is_white(meds[p]):
            continue
        if src == PR.ANCHOR_SRC or c in valid_anchor_codes:
            code_vecs.setdefault(c, []).append(meds[p])
    codes = sorted(code_vecs.keys())
    protos = np.stack([np.median(code_vecs[c], axis=0) for c in codes], axis=0)
    code_arrs = [np.stack(code_vecs[c], axis=0) for c in codes]
    pidx = {c: i for i, c in enumerate(codes)}

    def _proto_dists(v_lab):
        d_med = np.linalg.norm(protos - v_lab[None, :], axis=1)
        if nn_weight <= 0.0:
            return d_med
        d_nn = np.array([float(np.linalg.norm(arr - v_lab[None, :], axis=1).min()) for arr in code_arrs], dtype=np.float64)
        return nn_weight * d_nn + (1.0 - nn_weight) * d_med

    # 3. Clustering visuel sans chaînage (tous polygones valides hors blanc/eau) + vote global par cluster
    eligible_pids = [
        int(pid) for pid, row in N.iterrows()
        if int(pid) in meds
        and str(row.get("source_nom", "") or "") != "eau ou hors carte"
        and not is_white(meds[int(pid)])
    ]
    if len(eligible_pids) >= 2:
        labs_el = np.stack([meds[p] for p in eligible_pids], axis=0)
        clusters = _cluster_polygons_lab(eligible_pids, labs_el, cluster_de=cluster_de)
        for members in clusters:
            c_lab = np.median([meds[p] for p in members], axis=0)
            d_leg_c = np.linalg.norm(leg_lab_cal - c_lab[None, :], axis=1) if leg_lab_cal is not None else None
            votes = {}
            for p in members:
                if p in ocr_anchors:
                    c, cf = ocr_anchors[p]
                else:
                    c_n1 = str(N.at[p, "code"] or "")
                    if not c_n1 or c_n1 not in valid_anchor_codes:
                        continue
                    c, cf = c_n1, 0.65 * float(N.at[p, "confiance"] or 0.8)
                a_w = float(np.sqrt(min(float(areas[p]) if p < len(areas) else 500.0, 50000.0) / 500.0))
                leg_w = float(np.exp(-float(d_leg_c[lidx[c]]) / 15.0)) if (d_leg_c is not None and c in lidx) else 1.0
                votes[c] = votes.get(c, 0.0) + max(cf, 0.5) * max(a_w, 0.5) * leg_w
            if not votes:
                continue
            ranked = sorted(votes.items(), key=lambda kv: -kv[1])
            win_c, win_w = ranked[0]
            sec_w = ranked[1][1] if len(ranked) > 1 else 0.0
            if sec_w > 0.0 and win_w < 1.5 * sec_w:
                continue
            if not _passes_full_legend_prop_guard(c_lab, win_c):
                continue
            for p in members:
                cur_c = str(N.at[p, "code"] or "")
                if cur_c:
                    continue
                if not _passes_full_legend_prop_guard(meds[p], win_c):
                    continue
                dists = _proto_dists(meds[p])
                d_win_p = float(dists[pidx[win_c]])
                other_min = float(np.min(np.delete(dists, pidx[win_c]))) if len(dists) > 1 else 999.0
                if d_win_p <= max_de and (other_min - d_win_p) >= margin_de:
                    conf = float(np.clip(1.0 - d_win_p / max(max_de * 2.0, 1e-6), 0.55, 0.99))
                    N.at[p, "code"] = win_c
                    N.at[p, "source_nom"] = "même couleur qu'une unité lue sur la carte"
                    N.at[p, "confiance"] = round(conf, 2)

    # 4. Repli prototype strict (polygones restants hors cluster, protégé par marge + garde-fou légende complète)
    for pid, row in N.iterrows():
        p = int(pid)
        c = str(row.get("code", "") or "")
        src = str(row.get("source_nom", "") or "")
        if c or src == "eau ou hors carte" or p not in meds or is_white(meds[p]):
            continue
        dists = _proto_dists(meds[p])
        order = np.argsort(dists)
        best_de = float(dists[order[0]])
        second_de = float(dists[order[1]]) if len(order) > 1 else 999.0
        cand_c = codes[int(order[0])]
        if best_de <= max_de and (second_de - best_de) >= margin_de and _passes_full_legend_prop_guard(meds[p], cand_c):
            conf = float(np.clip(1.0 - best_de / max(max_de * 2.0, 1e-6), 0.50, 0.99))
            N.at[p, "code"] = cand_c
            N.at[p, "source_nom"] = "même couleur qu'une unité lue sur la carte"
            N.at[p, "confiance"] = round(conf, 2)
    return N


def merge_same_code(lab, N):
    """Fusionne les polygones VOISINS portant le même code (un polygone par unité continue)."""
    code = N.code.reindex(np.arange(lab.max() + 1)).fillna("").values
    par = np.arange(lab.max() + 1)
    def find(a):
        while par[a] != a:
            par[a] = par[par[a]]; a = par[a]
        return a
    for a, b in ((lab[:, :-1], lab[:, 1:]), (lab[:-1, :], lab[1:, :])):
        m = a != b
        pr = np.unique(np.stack([a[m], b[m]], 1), axis=0)
        for x, y in pr:
            if code[x] != "" and code[x] == code[y]:
                rx, ry = find(x), find(y)
                if rx != ry:
                    par[max(rx, ry)] = min(rx, ry)
    root = np.array([find(i) for i in range(len(par))])
    if (root == np.arange(len(par))).all():
        return lab, N
    rank = {"code lu sur la carte": 0, "même couleur qu'une unité lue sur la carte": 1}
    M = N.copy(); M["root"] = root[M.index]; M["_r"] = M.source_nom.map(rank).fillna(9); M["_a"] = np.bincount(lab.ravel(), minlength=len(par))[M.index]
    M = M.sort_values(["root", "_r", "_a"], ascending=[True, True, False])
    G = M.groupby("root").first()
    G["texte_lu"] = M.groupby("root").texte_lu.apply(lambda s: ", ".join(dict.fromkeys(t for t in s.fillna("") if t)))
    G["confiance"] = M.groupby("root").confiance.max()
    return root[lab], G.drop(columns=["_r", "_a"])


SLIVER_PX = 200   # éclats non nommés laissés par la fusion des échelles


def merge_slivers(lab, N, max_px=None, passes=3):
    """Éclats NON nommés (< max_px) : fusionnés avec le voisin qui partage la plus longue frontière (ce sont des débris de la
    fusion des deux échelles, pas des unités : ils encombraient la table attributaire)."""
    max_px = SLIVER_PX if max_px is None else max_px
    for _ in range(passes):
        n = lab.max() + 1
        area = np.bincount(lab.ravel(), minlength=n)
        code = N.code.reindex(np.arange(n)).fillna("").values
        src = N.source_nom.reindex(np.arange(n)).fillna("").values
        small = (area < max_px) & (area > 0) & (code == "") & (src != "eau ou hors carte"); small[0] = False
        if not small.any():
            break
        pr = []
        for a, b in ((lab[:, :-1], lab[:, 1:]), (lab[:-1, :], lab[1:, :])):
            m = (a != b) & (a > 0) & (b > 0)
            pr += [np.stack([a[m], b[m]], 1), np.stack([b[m], a[m]], 1)]
        E = pd.DataFrame(np.concatenate(pr), columns=["a", "b"])
        E = E[small[E.a.values]].value_counts().rename("n").reset_index()
        E["big"] = area[E.b.values]
        E = E.sort_values(["a", "n", "big"], ascending=[True, False, False]).drop_duplicates("a")
        if not len(E):
            break
        mp = np.arange(n); mp[E.a.values] = E.b.values
        mp = mp[mp]                                   # chaînes courtes (éclat -> éclat -> gros polygone)
        lab = mp[lab]; N = N.drop(index=E.a.values, errors="ignore")
    return lab, N


def absorb_slivers(rgb, lab, N, max_px=200, max_dist=25.0, passes=3):
    """Éclats NON nommés (< max_px) laissés par la fusion des échelles : absorbés par le voisin avec lequel ils partagent la plus
    longue frontière, si ce voisin est nommé et de couleur proche (distance des signatures <= max_dist)."""
    for _ in range(passes):
        S, F = poly_signatures(rgb, lab)
        code = N.code.reindex(S.index).fillna("").values; src = N.source_nom.reindex(S.index).fillna("").values
        small = (S.aire.values < max_px) & (code == "") & (src != "eau ou hors carte")
        if not small.any():
            break
        pos = pd.Series(np.arange(len(S)), index=S.index)
        pairs = []
        for a, b in ((lab[:, :-1], lab[:, 1:]), (lab[:-1, :], lab[1:, :])):
            m = (a != b) & (a > 0) & (b > 0)
            pairs.append(np.stack([a[m], b[m]], 1)); pairs.append(np.stack([b[m], a[m]], 1))
        E = pd.DataFrame(np.concatenate(pairs), columns=["a", "b"]).value_counts().rename("n").reset_index()
        ia, ib = pos[E.a].values, pos[E.b].values
        E = E[small[ia] & (code[ib] != "")]
        ia, ib = pos[E.a].values, pos[E.b].values
        E["d"] = np.sqrt(((F[ia] - F[ib]) ** 2).sum(1))
        E = E[E.d <= max_dist].sort_values(["a", "n"], ascending=[True, False]).drop_duplicates("a")
        if not len(E):
            break
        mp = np.arange(lab.max() + 1); mp[E.a.values] = E.b.values
        lab = mp[lab]; N = N.drop(index=E.a.values, errors="ignore")
    return lab, N


WATER_THR = 0.9
LAST = {}   # état intermédiaire du dernier run (évaluation : nommage avant propagation / fusion)

def mark_water(rgb, lab, words, N, water_pkl):
    """Régions sans unité géologique (lac, mer, hors carte) : seulement si AUCUN code sûr n'a été donné par le texte ou la légende
    (ex. la calotte glaciaire 'Ice', blanche comme la mer, reste une unité si la légende la nomme)."""
    if not water_pkl or not os.path.exists(water_pkl):
        return N
    import water as WB
    Wm = pickle.load(open(water_pkl, "rb"))
    F = WB.region_feats(rgb, lab, words).set_index("poly")
    pw = pd.Series(Wm["model"].predict_proba(F[Wm["features"]])[:, 1], index=F.index)
    N = N.copy()
    m = (N.code == "") & (pw.reindex(N.index).fillna(0) >= WATER_THR)
    N.loc[m, "source_nom"] = "eau ou hors carte"; N.loc[m, "confiance"] = pw.reindex(N.index)[m].round(2)
    return N

# ------------------------------------------------------------------ 6. export
QML_UNITS = open(os.path.join(HERE, "qml_units.xml")).read() if os.path.exists(os.path.join(HERE, "qml_units.xml")) else None
QML_FAULTS = open(os.path.join(HERE, "qml_faults.xml")).read() if os.path.exists(os.path.join(HERE, "qml_faults.xml")) else None


LANG = os.environ.get("RIX_LANG", "en")
OUT_NAMES = {
    "fr": dict(layers=("geologie", "geologie_failles", "geologie_legende"), cols={}, src={}, legend_cols={},
               fault_cols={}, fault_type={},
               unnamed="Unité non identifiée", water="Eau, glace ou hors carte (pas d'unité géologique visible)"),
    "en": dict(layers=("geology", "geology_faults", "geology_legend"),
               cols={"nom": "name", "lithologie": "lithology", "source_nom": "source", "confiance": "confidence",
                     "texte_lu": "text_read", "couleur_hex": "legend_colour", "couleur_carte": "map_colour", "surface_km2": "area_km2"},
               src={"code lu sur la carte": "read on the map", "même couleur qu'une unité lue sur la carte": "same colour as a unit read on the map",
                    "couleur de la légende": "legend colour", "non identifiée": "unidentified",
                    "non identifiée – suggestion probable": "unidentified (probable suggestion)", "eau ou hors carte": "water / outside the map"},
               legend_cols={"nom": "name", "lithologie": "lithology", "couleur_hex": "legend_colour"},
               fault_cols={"longueur_km": "length_km"}, fault_type={"indéterminée": "undetermined"},
               unnamed="Unidentified unit", water="Water, ice or outside the map (no geological unit)"),
}


def clean_age(a):
    """'Miocene – Miocene' -> 'Miocene' ; 'Age unknown – Age unknown' -> '' ; garde un intervalle réel 'A – B'."""
    parts = [p.strip() for p in str(a or "").replace(" / ", " – ").split("–")]
    parts = [p for p in dict.fromkeys(parts) if p and p.lower() != "age unknown"]
    return " – ".join(parts)


def export_gpkg(path, P, F, legend, lang=None):
    lang = lang or LANG; O = OUT_NAMES[lang]; L_UNITS, L_FAULTS, L_LEG = O["layers"]
    if os.path.exists(path):
        os.remove(path)
    P.to_file(path, layer=L_UNITS, driver="GPKG")
    # couche failles toujours présente (même vide) : l'utilisateur la retrouve dans QGIS et peut y dessiner
    F.to_file(path, layer=L_FAULTS, driver="GPKG", geometry_type="LineString")
    con = sqlite3.connect(path)
    lg = legend.drop(columns=[c for c in ("feat", "swatch", "conf", "x0", "y0", "x1", "y1") if c in legend]).reset_index()
    lg = lg.rename(columns={lg.columns[0]: "code"})
    if "age" in lg:
        lg["age"] = lg.age.map(clean_age)
    lg.rename(columns=O["legend_cols"]).to_sql(L_LEG, con, index=False, if_exists="replace")
    con.execute("""CREATE TABLE IF NOT EXISTS layer_styles (id INTEGER PRIMARY KEY AUTOINCREMENT, f_table_catalog TEXT(256),
      f_table_schema TEXT(256), f_table_name TEXT(256), f_geometry_column TEXT(256), styleName TEXT(30), styleQML TEXT,
      styleSLD TEXT, useAsDefault BOOLEAN, description TEXT, owner TEXT(30), ui TEXT(30), update_time DATETIME DEFAULT CURRENT_TIMESTAMP)""")
    qml_u = QML_UNITS.replace('couleur_hex', 'legend_colour') if (QML_UNITS and lang == 'en') else QML_UNITS   # le style lit la couleur par nom de champ
    for tbl, qml in ((L_UNITS, qml_u), (L_FAULTS, QML_FAULTS)):
        if qml:
            con.execute("INSERT INTO layer_styles (f_table_catalog,f_table_schema,f_table_name,f_geometry_column,styleName,styleQML,styleSLD,useAsDefault,description,owner,update_time) "
                        "VALUES ('','',?,'geom',?,?,'',1,'style RiX','',strftime('%Y-%m-%dT%H:%M:%fZ','now'))", (tbl, tbl, qml))
    con.execute("INSERT INTO gpkg_contents (table_name, data_type, identifier) SELECT 'layer_styles','attributes','layer_styles' "
                "WHERE NOT EXISTS (SELECT 1 FROM gpkg_contents WHERE table_name='layer_styles')")
    con.execute("INSERT INTO gpkg_contents (table_name, data_type, identifier) SELECT ?,'attributes',? "
                "WHERE NOT EXISTS (SELECT 1 FROM gpkg_contents WHERE table_name=?)", (L_LEG, L_LEG, L_LEG))
    con.commit(); con.close()


BLOCK = int(os.environ.get("RIX_BLOCK", 2048))   # grandes cartes : découpage, lecture et nommage par blocs (mémoire)
BLOCK_OV = int(os.environ.get("RIX_BLOCK_OVERLAP", 256))


def _block_starts(total, size, overlap):
    """Positions de départ des blocs couvrant [0, total) avec recouvrement >= overlap."""
    if total <= size:
        return [0]
    step = max(size - overlap, 1)
    pts = list(range(0, total - size + 1, step))
    if pts[-1] + size < total:
        pts.append(total - size)
    return pts


def _collect_seam_merges(prev_ids, cur_ids, same_mask, min_px=3, min_frac=0.5):
    """Détecte les paires (id_bloc_voisin, id_bloc_courant) représentant une même unité coupée par une couture."""
    valid = (prev_ids > 0) & (cur_ids > 0)
    if not valid.any():
        return []
    u, v, s = prev_ids[valid], cur_ids[valid], same_mask[valid]
    df = pd.DataFrame({"u": u, "v": v, "s": s.astype(np.int32)})
    g = df.groupby(["u", "v"], sort=False)["s"].agg(["sum", "count"])
    keep = g[(g["sum"] >= min_px) & (g["sum"] / g["count"] >= min_frac)]
    return [(int(a), int(b)) for a, b in keep.index]


def _merge_by_pairs(lab, N, pairs):
    """Fusionne les polygones reliés par une liste de paires (Union-Find) et agrège leurs attributs N."""
    if not pairs:
        return lab, N
    n = int(lab.max()) + 1
    par = np.arange(n)
    def find(a):
        while par[a] != a:
            par[a] = par[par[a]]; a = par[a]
        return a
    for x, y in pairs:
        if 0 < x < n and 0 < y < n:
            rx, ry = find(x), find(y)
            if rx != ry:
                par[max(rx, ry)] = min(rx, ry)
    root = np.array([find(i) for i in range(n)], dtype=np.int32)
    if (root == np.arange(n)).all():
        return lab, N
    lab = root[lab]
    rank = {"code lu sur la carte": 0, "même couleur qu'une unité lue sur la carte": 1, "couleur de la légende": 2}
    area = np.bincount(lab.ravel(), minlength=n)
    M = N.copy()
    valid_idx = M.index[(M.index > 0) & (M.index < n)]
    M = M.loc[valid_idx]
    M["root"] = root[M.index]
    M["_r"] = M.source_nom.map(rank).fillna(9)
    M["_c"] = M.confiance.fillna(0.0)
    M["_a"] = area[M["root"].values]
    M = M.sort_values(["root", "_r", "_c", "_a"], ascending=[True, True, False, False])
    G = M.groupby("root").first()
    G["texte_lu"] = M.groupby("root").texte_lu.apply(lambda s: ", ".join(dict.fromkeys(t for t in s.fillna("") if t)))
    G["confiance"] = M.groupby("root").confiance.max()
    return lab, G.drop(columns=["_r", "_c", "_a"])


def analyse_blocks(rgb, model, legend, reader, naming_pkl, ranker_pkl, water_pkl, tta=False, log=print, B=None, overlap=None):
    """Segmentation + OCR + nommage + eau, bloc par bloc avec recouvrement ; les unités traversant une couture
    sont recollées par consensus de recouvrement et la carte de failles est fondue sans discontinuité."""
    B = B or BLOCK; H, W = rgb.shape[:2]; t = time.time()
    ov = BLOCK_OV if overlap is None else overlap
    ov = 0 if (H <= B and W <= B) else max(0, min(int(ov), B // 2))
    ov -= ov % 2
    ys = _block_starts(H, B, ov)
    xs = _block_starts(W, B, ov)
    lab = np.zeros((H, W), np.int32)
    pf_acc = np.zeros((H, W), np.float32); pf_w = np.zeros((H, W), np.float32)
    Ns = []; seam_merges = []; off = 0
    allow = code_alphabet(legend.index) if OCR_ALLOW else None
    for iy, y0 in enumerate(ys):
        y1 = min(y0 + B, H)
        cy0 = 0 if iy == 0 else (ys[iy - 1] + B + y0) // 2
        cy1 = H if iy == len(ys) - 1 else (y0 + B + ys[iy + 1]) // 2
        for ix, x0 in enumerate(xs):
            x1 = min(x0 + B, W)
            cx0 = 0 if ix == 0 else (xs[ix - 1] + B + x0) // 2
            cx1 = W if ix == len(xs) - 1 else (x0 + B + xs[ix + 1]) // 2
            sub = np.ascontiguousarray(rgb[y0:y1, x0:x1])
            l, p = segment(model, sub, tta=tta)
            sep_p = infer_sep_probs(model, sub)
            words = read_text(sub, reader, allow=allow, sep_probs=sep_p)
            if CODE_READER is not None and "code_lu" not in words:
                words = reread_codes(sub, words, vocab=list(legend.index))
            N = name_polygons(sub, l, words, legend, naming_pkl, flt=(p > FAULT_THR).astype(np.uint8),
                              ranker_pkl=ranker_pkl, resplit=RESPLIT_CONFLICTS, sep_probs=sep_p)
            N = mark_water(sub, l, words, N, water_pkl)
            lg = np.where(l > 0, l + off, 0).astype(np.int32)
            N.index = N.index + off
            # détection des coutures (polygones continus à travers le bord de recouvrement)
            ly0, ly1, lx0, lx1 = cy0 - y0, cy1 - y0, cx0 - x0, cx1 - x0
            if iy > 0 and ly0 > 0:
                seam_merges += _collect_seam_merges(
                    lab[cy0 - 1, cx0:cx1], lg[ly0, lx0:lx1], l[ly0 - 1, lx0:lx1] == l[ly0, lx0:lx1]
                )
            if ix > 0 and lx0 > 0:
                seam_merges += _collect_seam_merges(
                    lab[cy0:cy1, cx0 - 1], lg[ly0:ly1, lx0], l[ly0:ly1, lx0 - 1] == l[ly0:ly1, lx0]
                )
            core = lg[ly0:ly1, lx0:lx1]
            lab[cy0:cy1, cx0:cx1] = core
            # fondu linéaire des probabilités de failles sur la zone de recouvrement
            bh, bw = y1 - y0, x1 - x0
            wy = np.ones(bh, np.float32); wx = np.ones(bw, np.float32)
            if ov > 0:
                ramp = np.linspace(1e-3, 1.0, ov, dtype=np.float32)
                if iy > 0: wy[:ov] = np.minimum(wy[:ov], ramp)
                if iy < len(ys) - 1: wy[-ov:] = np.minimum(wy[-ov:], ramp[::-1])
                if ix > 0: wx[:ov] = np.minimum(wx[:ov], ramp)
                if ix < len(xs) - 1: wx[-ov:] = np.minimum(wx[-ov:], ramp[::-1])
            w2 = wy[:, None] * wx[None, :]
            pf_acc[y0:y1, x0:x1] += p * w2; pf_w[y0:y1, x0:x1] += w2
            keep_ids = np.unique(core[core > 0])
            Ns.append(N.loc[N.index.isin(keep_ids)])
            off = max(off, int(lg.max()))
            log(f"bloc ({y0}, {x0}) : {len(keep_ids)} polygones, {len(words)} textes ({time.time() - t:.0f} s)")
    pf = pf_acc / np.maximum(pf_w, 1e-6)
    N_all = pd.concat(Ns) if Ns else pd.DataFrame(columns=["code", "source_nom", "confiance", "texte_lu", "suggestions"])
    lab, N_all = _merge_by_pairs(lab, N_all, seam_merges)
    return lab, pf, N_all


DEBUG_ATTRS = os.environ.get("RIX_DEBUG_ATTRS", "0") == "1"


def finish(rgb, lab, pf, N, transform, crs, legend, out_gpkg, lang=None, debug_attrs=None):
    """Vectorisation + table attributaire épurée par défaut + failles + export GeoPackage.

    Par défaut (`debug_attrs=False`), n'exporte que les champs géologiques essentiels
    (`id`, `code`, `nom`/`name`, `age`, `lithologie`/`lithology`, `couleur_hex`/`legend_colour`, `geometry`).
    Passer `debug_attrs=True` (ou `RIX_DEBUG_ATTRS=1`) pour inclure les champs de diagnostic
    (`source_nom`, `confiance`, `texte_lu`, `suggestions`, `couleur_carte`, `surface_km2`).
    """
    use_debug = DEBUG_ATTRS if debug_attrs is None else bool(debug_attrs)
    P = vectorize_units(lab, transform, crs)
    P = P.join(N, on="pid")
    P["code"] = P.code.fillna(""); P["source_nom"] = P.source_nom.fillna("non identifiée")
    lg = legend.reindex(P.code)
    lg_nom = lg["nom"].fillna("").astype(str).values if "nom" in lg else np.full(len(P), "")
    lg_lith = lg["lithologie"].fillna("").astype(str).values if "lithologie" in lg else np.full(len(P), "")
    has_custom_nom = (lg_nom != "") & (lg_nom != P.code.values)
    fallback_nom = (P.code + " – " + lg_lith).str.strip(" –")
    P["nom"] = np.where(P.code != "", np.where(has_custom_nom, lg_nom, fallback_nom), "Unité non identifiée")
    P["nom"] = np.where(P.source_nom == "eau ou hors carte", "Eau, glace ou hors carte (pas d'unité géologique visible)", P.nom)
    P["age"] = [clean_age(a) for a in lg.age.fillna("").values]; P["lithologie"] = lg_lith
    med = [ndi.median(rgb[..., c], lab, P.pid.values) for c in range(3)]
    P["couleur_carte"] = ["#%02x%02x%02x" % tuple(int(v) for v in x) for x in zip(*med)]
    P["couleur_hex"] = np.where(P.code != "", lg.couleur_hex.fillna("").values, P.couleur_carte)
    P["couleur_hex"] = np.where(P.couleur_hex == "", P.couleur_carte, P.couleur_hex)
    P["id"] = np.arange(1, len(P) + 1)
    if use_debug:
        P["surface_km2"] = _geom_areas_km2(P)
        cols = ["id", "code", "nom", "age", "lithologie", "source_nom", "confiance", "texte_lu", "suggestions",
                "couleur_hex", "couleur_carte", "surface_km2", "geometry"]
    else:
        cols = ["id", "code", "nom", "age", "lithologie", "couleur_hex", "geometry"]
    P = P[cols]
    F = vectorize_faults(pf, transform, crs)
    lang = lang or LANG; O = OUT_NAMES[lang]
    if lang != "fr":
        P["nom"] = np.where(P.nom == OUT_NAMES["fr"]["unnamed"], O["unnamed"], np.where(P.nom == OUT_NAMES["fr"]["water"], O["water"], P.nom))
        if "source_nom" in P.columns:
            P["source_nom"] = P.source_nom.map(lambda v: O["src"].get(v, v))
        P = P.rename(columns=O["cols"])
        F["type"] = F["type"].map(lambda v: O["fault_type"].get(v, v))
        F = F.rename(columns=O["fault_cols"])
    used_leg = legend.loc[legend.index.isin(P.code)]
    export_gpkg(out_gpkg, P, F, used_leg if len(used_leg) else legend, lang)
    return P, F


def run(rgb, transform, crs, model, legend, reader, naming_pkl, out_gpkg, tta=False, log=print, ranker_pkl="legend_ranker.pkl",
        water_pkl=os.path.join(HERE, "water_model.pkl"), prop_pkl=None, lang=None, debug_attrs=None):
    t = time.time()
    lab, pf, N = analyse_blocks(rgb, model, legend, reader, naming_pkl, ranker_pkl, water_pkl, tta=tta, log=log)
    LAST.update(lab0=lab, N0=N.copy())
    N = propagate_codes(rgb, lab, N, prop_pkl, legend); log(f"propagation par la couleur ({time.time() - t:.0f} s)")
    ink_prob = infer_ink_prob(model, rgb)
    if ink_prob is not None:
        N = propagate_codes_ink_masked(rgb, lab, N, ink_prob=ink_prob, legend=legend)
        log(f"propagation filtrée par encre ({time.time() - t:.0f} s)")
    LAST.update(N_prop=N.copy())
    lab, N = merge_same_code(lab, N)
    lab, N = absorb_slivers(rgb, lab, N, max_px=SLIVER_PX, max_dist=25.0)
    lab, N = merge_slivers(lab, N, max_px=40)
    LAST.update(lab1=lab, N1=N.copy())
    P, F = finish(rgb, lab, pf, N, transform, crs, legend, out_gpkg, lang, debug_attrs=debug_attrs)
    log(f"export : {out_gpkg} | {len(P)} unités, {len(F)} failles ({time.time() - t:.0f} s)")
    return P, F, lab, pf
