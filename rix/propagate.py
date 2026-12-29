# Propagation des codes par la couleur / texture de la carte.
# Les polygones dont le code a été LU avec certitude sont des ancres ; chaque autre polygone reçoit le code de l'ancre
# la plus semblable (signature couleur + motif), si un petit modèle appris juge l'attribution sûre.
# Les mêmes caractéristiques servent à l'entraînement (prop_train.py) et dans la chaîne (pipeline.name_polygons).
import numpy as np, pandas as pd

PFEATS = ["d1", "d2", "ratio", "n_anc1", "log_aire", "dist_xy1", "dist_xy_c1", "rank_top_eq", "rank_conf", "dL", "dab", "n_near_c1"]
PFEATS_LEG = PFEATS + ["d_leg1", "leg_gap", "leg_rank"]   # + ressemblance à la case de légende du code proposé
WHITE_L, WHITE_C = 94.0, 4.0
ANCHOR_SRC = "code lu sur la carte"
RADIUS = 2048.0   # px (scans 300 dpi) : échelle des distances et rayon du voisinage


def features(P, F, anchor, exclude=None, min_area=40, chunk=1500, legend_feats=None):
    """P : DataFrame (aire, cy, cx, suggestions, confiance), F : signatures (n x d), anchor : codes des ancres ('' sinon).
    exclude(I, A) -> masque booléen (len(I) x len(A)) d'ancres interdites (tests). Retourne une ligne par polygone candidat."""
    anchor = np.asarray(anchor, dtype=object)
    A = np.nonzero(anchor != "")[0]
    if len(A) == 0:
        return pd.DataFrame(columns=["i", "c1"] + PFEATS)
    codes = anchor[A]; uc = np.unique(codes)
    yx = P[["cy", "cx"]].values.astype(float)
    I_all = np.nonzero(P.aire.values >= min_area)[0]
    out = []
    for s in range(0, len(I_all), chunk):
        I = I_all[s:s + chunk]
        D = np.sqrt(((F[I, None, :] - F[None, A, :]) ** 2).sum(-1))
        D[I[:, None] == A[None, :]] = np.inf
        if exclude is not None:
            D[exclude(I, A)] = np.inf
        Dc = np.full((len(I), len(uc)), np.inf)
        for j, c in enumerate(uc):
            Dc[:, j] = D[:, codes == c].min(1)
        o = np.argsort(Dc, 1)
        for k, i in enumerate(I):
            j1 = o[k, 0]; d1 = Dc[k, j1]
            if not np.isfinite(d1):
                continue
            d2 = Dc[k, o[k, 1]] if len(uc) > 1 else 99.0
            d2 = d2 if np.isfinite(d2) else 99.0
            c1 = uc[j1]; m = codes == c1; ok = np.isfinite(D[k, m])
            Am = A[m][ok]; ba = Am[np.argmin(D[k, m][ok])]
            dd = np.hypot(*(yx[Am] - yx[i]).T)
            out.append((i, c1, d1, d2, d1 / max(d2, 1e-3), len(Am), np.log(P.aire.values[i]),
                        np.hypot(*(yx[ba] - yx[i])) / RADIUS, dd.min() / RADIUS,
                        abs(F[i, 0] - F[ba, 0]), np.hypot(*(F[i, 1:3] - F[ba, 1:3])), int((dd <= RADIUS).sum())))
    X = pd.DataFrame(out, columns=["i", "c1", "d1", "d2", "ratio", "n_anc1", "log_aire", "dist_xy1", "dist_xy_c1", "dL", "dab", "n_near_c1"])
    if len(X):
        top = P.suggestions.fillna("").astype(str).str.split(" ").str[0].values[X.i.values]
        X["rank_top_eq"] = (top == X.c1.values).astype(int)
        X["rank_conf"] = P.confiance.fillna(0).values[X.i.values].astype(float)
        if legend_feats is not None:
            L = {c: np.asarray(v, float) for c, v in legend_feats.items()}
            ucs = [c for c in uc if c in L]; LM = np.stack([L[c] for c in ucs]) if ucs else np.zeros((0, F.shape[1]))
            dl = np.sqrt(((F[X.i.values][:, None, :] - LM[None]) ** 2).sum(-1)) if len(ucs) else np.full((len(X), 1), 99.)
            idx = {c: k for k, c in enumerate(ucs)}
            d1l = np.array([dl[r, idx[c]] if c in idx else 99. for r, c in enumerate(X.c1.values)])
            X["d_leg1"] = d1l; X["leg_gap"] = d1l - dl.min(1)
            X["leg_rank"] = [(dl[r] < d1l[r]).sum() for r in range(len(X))]
    return X


def _fit_affine_lab(X, Y, lam=8.0, min_anchors=5):
    """Ajustement affine robuste (gain + biais par canal Lab) légende X -> carte Y, résistant aux ancres OCR fausses."""
    X = np.asarray(X, dtype=np.float64)
    Y = np.asarray(Y, dtype=np.float64)
    if len(X) < min_anchors:
        return np.ones(3, dtype=np.float64), np.zeros(3, dtype=np.float64)
    diff = Y - X
    med = np.median(diff, axis=0)
    res = np.linalg.norm(diff - med[None, :], axis=1)
    med_res = float(np.median(res))
    inliers = res <= max(12.0, 3.0 * med_res)
    if inliers.sum() < min_anchors:
        inliers = np.ones(len(X), dtype=bool)
    Xi, Yi = X[inliers], Y[inliers]
    gain = np.ones(3, dtype=np.float64)
    bias = np.zeros(3, dtype=np.float64)
    for c in range(3):
        if np.std(Xi[:, c]) < 2.5:
            bias[c] = float(np.median(Yi[:, c] - Xi[:, c]))
        else:
            mx, my = float(Xi[:, c].mean()), float(Yi[:, c].mean())
            xc, yc = Xi[:, c] - mx, Yi[:, c] - my
            g = float((np.dot(xc, yc) + lam) / (np.dot(xc, xc) + lam))
            g = float(np.clip(g, 0.55, 1.45))
            gain[c] = g
            bias[c] = my - g * mx
    return gain, bias


def _legend_veto_table(F_lab, anchor, legend_feats, veto_de=16.0, veto_gap=8.0):
    """Calibre les couleurs de légende sur la carte et identifie les ancres OCR manifestement contraires à la légende."""
    if not legend_feats:
        return None, None, set()
    leg_codes = sorted(legend_feats.keys())
    leg_lab = np.stack([np.asarray(legend_feats[c], dtype=np.float64)[:3] for c in leg_codes], axis=0)
    lidx = {c: j for j, c in enumerate(leg_codes)}
    # Calibre la légende sur la carte avec les ancres existantes (filtrage robuste des outliers inclus)
    xs, ys = [], []
    for i, c in enumerate(anchor):
        if c and c in lidx:
            xs.append(leg_lab[lidx[c]])
            ys.append(F_lab[i])
    if len(xs) >= 5:
        g, b = _fit_affine_lab(xs, ys)
        leg_lab_cal = leg_lab * g[None, :] + b[None, :]
        leg_lab_cal[:, 0] = np.clip(leg_lab_cal[:, 0], 0.0, 100.0)
    else:
        leg_lab_cal = leg_lab
    bad_anchors = set()
    for i, c in enumerate(anchor):
        if not c or c not in lidx:
            continue
        dists = np.linalg.norm(leg_lab_cal - F_lab[i][None, :], axis=1)
        d_own = float(dists[lidx[c]])
        d_min = float(dists.min())
        if d_own > veto_de and (d_own - d_min) > veto_gap:
            bad_anchors.add(i)
    return leg_lab_cal, lidx, bad_anchors


def propagate(P, F, model, thr=None, legend_feats=None, clean=True, veto_de=24.0, veto_gap=14.0):
    """P doit contenir code, source_nom, confiance, suggestions, aire, cy, cx. Les polygones non nommés (et ceux nommés
    seulement par la couleur de la légende, peu fiables sur scan) reçoivent le code propagé si p >= thr.
    Si `legend_feats` est fourni, applique un veto de cohérence légende sur les ancres OCR (calibré sur scans réels)
    et empêche la propagation d'écraser une unité voisine de la légende."""
    thr = model.get("thr", 0.8) if thr is None else thr
    P = P.copy()
    white = (F[:, 0] > WHITE_L) & (np.hypot(F[:, 1], F[:, 2]) < WHITE_C)   # papier / glace : jamais propagé
    anchor = np.where((P.source_nom.values == ANCHOR_SRC) & (P.code.values != "") & ~white, P.code.values, "")
    leg_lab_cal, lidx, bad_anchors = _legend_veto_table(F[:, :3], anchor, legend_feats, veto_de=veto_de, veto_gap=veto_gap)
    if bad_anchors:
        for i in bad_anchors:
            # Bloque l'ancre pour la propagation ; ne l'efface définitivement ici que si contradiction extrême
            # (la passe ink-masked tranchera plus finement sur les pixels propres sans encre)
            anchor[i] = ""
            if leg_lab_cal is not None and P.code.values[i] in lidx:
                dists = np.linalg.norm(leg_lab_cal - F[i, :3][None, :], axis=1)
                d_own = float(dists[lidx[P.code.values[i]]])
                d_min = float(dists.min())
                if d_own > (veto_de + 6.0) and (d_own - d_min) > (veto_gap + 4.0):
                    j = P.index[i]
                    P.at[j, "code"] = ""
                    P.at[j, "source_nom"] = "non identifiée – conflit légende"
    if clean:
        anchor, _ = clean_anchors(F, anchor)
    X = features(P, F, anchor, legend_feats=legend_feats if "d_leg1" in model["features"] else None)
    if not len(X):
        return P
    X["p"] = model["model"].predict_proba(X[model["features"]])[:, 1]
    water = np.isin(P.source_nom.values, ["eau", "eau ou hors carte"])
    weak = (((P.code.values == "") & ~water) | (P.source_nom.values == "couleur de la légende")) & ~white
    for r in X.itertuples():
        if weak[r.i] and r.p >= thr:
            # Garde-fou légende (contradiction extrême uniquement sur Lab brut ; la passe ink-masked affine ensuite)
            if leg_lab_cal is not None and r.c1 in lidx:
                dists = np.linalg.norm(leg_lab_cal - F[r.i, :3][None, :], axis=1)
                d_own = float(dists[lidx[r.c1]])
                d_min = float(dists.min())
                if d_own > veto_de and (d_own - d_min) > veto_gap:
                    continue
            j = P.index[r.i]
            P.at[j, "code"] = r.c1; P.at[j, "source_nom"] = "même couleur qu'une unité lue sur la carte"
            P.at[j, "confiance"] = round(float(r.p), 2)
        elif P.source_nom.values[r.i] == "couleur de la légende" and r.p < thr:
            # Ne supprime une attribution légende que si elle contredit manifestement la légende calibrée
            if leg_lab_cal is not None and P.code.values[r.i] in lidx:
                dists = np.linalg.norm(leg_lab_cal - F[r.i, :3][None, :], axis=1)
                d_own = float(dists[lidx[P.code.values[r.i]]])
                d_min = float(dists.min())
                if d_own > veto_de and (d_own - d_min) > veto_gap:
                    j = P.index[r.i]
                    P.at[j, "code"] = ""; P.at[j, "source_nom"] = "non identifiée – suggestion probable"
    return P


def clean_anchors(F, anchor, ratio=0.5, min_support=3):
    """Ancres incohérentes : couleur bien plus proche des ancres d'un AUTRE code que des siennes.
    Variante de préfixe d'âge (K vs lK, eKg vs Kg : préfixe perdu à l'OCR) -> code corrigé ; autre code -> ancre retirée.
    Retourne (ancres nettoyées, dict index -> code corrigé)."""
    anchor = np.asarray(anchor, dtype=object).copy()
    A = np.nonzero(anchor != "")[0]
    if len(A) < 3:
        return anchor, {}
    codes = anchor[A]; D = np.sqrt(((F[A, None, :] - F[None, A, :]) ** 2).sum(-1)); np.fill_diagonal(D, np.inf)
    cnt = pd.Series(codes).value_counts()
    fixes, drop = {}, []
    variant = lambda a, b: a != b and (a.endswith(b) or b.endswith(a)) and abs(len(a) - len(b)) <= 2 and min(len(a), len(b)) >= 1
    for k, i in enumerate(A):
        c = codes[k]; same = codes == c
        d_s = D[k, same].min() if same.sum() > 1 else np.inf
        o = ~same
        if not o.any():
            continue
        j = np.argmin(np.where(o, D[k], np.inf)); c2 = codes[j]
        # soutien : nombre d'ancres de c2 plus proches que la plus proche ancre de c
        sup = int(((codes == c2) & (D[k] < d_s)).sum())
        if D[k, j] < ratio * d_s and sup >= min_support:
            if variant(c, c2):
                fixes[i] = c2; anchor[i] = c2
            else:
                drop.append(i)
    anchor[drop] = ""
    return anchor, fixes
