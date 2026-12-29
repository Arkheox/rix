# Détection des traits de rappel : trait sombre fin qui part du bord d'une étiquette et se termine DANS un autre polygone.
import math
import numpy as np
from scipy import ndimage as ndi
from skimage.segmentation import find_boundaries


def prepare(reg):
    """Construit le masque des traits candidats (contraste local adaptatif + suppression topo optionnelle via SeparatorV2).
    Calculé une seule fois par zone."""
    if "lead_mask" in reg:
        return
    lum = reg["lum"].astype(np.float32)
    rgb = reg["rgb"].astype(np.int16)
    inst = reg["inst"]
    bd = find_boundaries(inst, mode="thick")
    flt = reg.get("flt")
    nf = ndi.binary_dilation(flt > 0, iterations=2) if flt is not None else np.zeros_like(bd)
    # Fond local par fermeture morphologique 9x9 : révèle les traits fins anti-aliasés (lum 100..175) sur fonds colorés
    bg = ndi.grey_closing(lum, size=(9, 9))
    contrast = np.clip(bg - lum, 0.0, 255.0)
    sat = (rgb.max(-1) - rgb.min(-1)).astype(np.float32)
    dark = ((contrast >= 38.0) & (lum < 175.0) & (sat < 85.0)) | ((lum < 115.0) & (sat < 70.0))
    sp = reg.get("sep_probs")
    if sp is not None and sp.shape[0] >= 7:
        # Exclut les courbes topographiques pures (canal 6) des graines sans couper les traits de rappel
        pure_topo = (sp[6] > 0.50) & (sp[4] < 0.25)
        seed_dark = dark & ~nf & ~pure_topo
    else:
        seed_dark = dark & ~nf
    reg["lead_dark"] = dark & ~nf
    reg["lead_mask"] = seed_dark & ~bd
    reg["lead_bd"] = bd


def trace(reg, wd, max_len=90, min_len=9, gap=1, min_density=0.88, max_flank_any=0.25, max_bd_frac=0.35):
    """Renvoie la liste des extrémités `(y, x, longueur)` des traits de rappel partant de la boîte du mot.

    Principe : lancer de rayons polaires depuis la couronne `[1,5 ; 6,0]` px autour de la boîte (tolère la marge
    typographique autour des lettres), suivi continu à travers les contacts, filtrage par flancs propres (rejette
    les blocs de texte/hachures), vérification de terminaison réelle et d'asymétrie (rejette les courbes de niveau
    traversantes), et exigence d'aboutir dans un polygone DISTINCT de celui sous l'étiquette.
    """
    prepare(reg)
    D, S, BD, inst = reg["lead_dark"], reg["lead_mask"], reg["lead_bd"], reg["inst"]
    H, W = inst.shape
    x0, y0 = float(max(wd.x0, 0)), float(max(wd.y0, 0))
    x1, y1 = float(min(wd.x1, W - 1)), float(min(wd.y1, H - 1))
    cx, cy = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
    under = int(inst[int(np.clip(round(cy), 0, H - 1)), int(np.clip(round(cx), 0, W - 1))])

    R = 7
    Y0, X0 = max(0, int(math.floor(y0)) - R), max(0, int(math.floor(x0)) - R)
    Y1, X1 = min(H - 1, int(math.ceil(y1)) + R), min(W - 1, int(math.ceil(x1)) + R)
    ys, xs = np.nonzero(S[Y0:Y1 + 1, X0:X1 + 1])
    if not len(ys):
        return []
    gy, gx = (ys + Y0).astype(np.float64), (xs + X0).astype(np.float64)
    qy = np.clip(gy, y0, y1)
    qx = np.clip(gx, x0, x1)
    dy, dx = gy - qy, gx - qx
    dist = np.hypot(dy, dx)
    m = (dist >= 1.5) & (dist <= 6.0)
    if not m.any():
        return []
    gy, gx, qy, qx, dy, dx = gy[m], gx[m], qy[m], qx[m], dy[m], dx[m]

    seen_bins = set()
    cands = []
    for k in range(len(gy)):
        base_ang = math.atan2(dy[k], dx[k])
        bkey = (int(round(qx[k] / 3.0)), int(round(qy[k] / 3.0)), int(round(math.degrees(base_ang) / 6.0)))
        if bkey in seen_bins:
            continue
        seen_bins.add(bkey)

        best_local = None
        for d_ang in (0.0, -0.07, 0.07, -0.14, 0.14):
            ang = base_ang + d_ang
            vy, vx = math.sin(ang), math.cos(ang)
            py, px = -vx, vy
            sy0, sx0 = qy[k] + 1.5 * vy, qx[k] + 1.5 * vx
            ey, ex = sy0, sx0
            hits = steps = miss = on_bd = flank_any = started = 0
            for s in range(1, max_len + 1):
                ny, nx = sy0 + s * vy, sx0 + s * vx
                iy, ix = int(round(ny)), int(round(nx))
                if not (0 <= iy < H and 0 <= ix < W):
                    break
                hit = False
                for off in (0.0, -0.8, 0.8):
                    ty, tx = int(round(ny + off * py)), int(round(nx + off * px))
                    if 0 <= ty < H and 0 <= tx < W and D[ty, tx]:
                        hit = True
                        break
                if not started:
                    if hit:
                        started = s
                        hits = steps = 1
                        ey, ex = ny, nx
                        if BD[iy, ix]:
                            on_bd += 1
                    elif s > 5:
                        break
                    continue
                steps += 1
                if hit:
                    hits += 1
                    miss = 0
                    ey, ex = ny, nx
                    if BD[iy, ix]:
                        on_bd += 1
                    fy1, fx1 = int(round(ny + 2.5 * py)), int(round(nx + 2.5 * px))
                    fy2, fx2 = int(round(ny - 2.5 * py)), int(round(nx - 2.5 * px))
                    f1 = (0 <= fy1 < H and 0 <= fx1 < W and D[fy1, fx1])
                    f2 = (0 <= fy2 < H and 0 <= fx2 < W and D[fy2, fx2])
                    if f1 or f2:
                        flank_any += 1
                else:
                    miss += 1
                    if miss > gap:
                        break

            if not started:
                continue
            L = float(np.hypot(ey - (sy0 + started * vy), ex - (sx0 + started * vx)))
            if L < min_len:
                continue
            eff_steps = max(1, steps - miss)
            dens = hits / eff_steps
            bd_frac = on_bd / max(hits, 1)
            flk_frac = flank_any / max(hits, 1)
            if dens < min_density or bd_frac > max_bd_frac or flk_frac > max_flank_any:
                continue

            tip_y = int(np.clip(round(ey + 2.0 * vy), 0, H - 1))
            tip_x = int(np.clip(round(ex + 2.0 * vx), 0, W - 1))
            tip_p = int(inst[tip_y, tip_x])
            if tip_p <= 0 or tip_p == under:
                continue

            # Vérifie que le trait s'arrête réellement dans la cible (rejette une courbe de niveau incurvée)
            cont_dark = 0
            for s_ahead in (3.0, 5.0, 7.0):
                for a_off in (-0.45, -0.22, 0.0, 0.22, 0.45):
                    ay, ax = math.sin(ang + a_off), math.cos(ang + a_off)
                    cy_, cx_ = int(round(ey + s_ahead * ay)), int(round(ex + s_ahead * ax))
                    if 0 <= cy_ < H and 0 <= cx_ < W and D[cy_, cx_] and not BD[cy_, cx_]:
                        cont_dark += 1
                        break
            if cont_dark >= 2:
                continue

            # Vérifie que le trait ne traverse pas le côté opposé de la boîte (courbe de niveau / grille traversante)
            t_opp = 0.0
            for t_s in range(2, int(max(x1 - x0, y1 - y0)) + 16):
                oy, ox = qy[k] - t_s * vy, qx[k] - t_s * vx
                if ox < x0 - 1 or ox > x1 + 1 or oy < y0 - 1 or oy > y1 + 1:
                    t_opp = t_s
                    break
            opp_hits = 0
            if t_opp > 0:
                for s2 in range(1, 9):
                    oy, ox = int(round(qy[k] - (t_opp + s2) * vy)), int(round(qx[k] - (t_opp + s2) * vx))
                    if 0 <= oy < H and 0 <= ox < W and D[oy, ox] and not BD[oy, ox]:
                        opp_hits += 1
            if opp_hits >= 4:
                continue

            sc = L * dens * (1.0 - 0.5 * bd_frac) * (1.0 - 0.8 * flk_frac)
            if best_local is None or sc > best_local[0]:
                best_local = (sc, tip_y, tip_x, L, ang)
        if best_local is not None:
            cands.append(best_local)

    cands.sort(reverse=True)
    out, used = [], []
    for _, ty, tx, L, ang in cands:
        if any(abs(math.atan2(math.sin(ang - ua), math.cos(ang - ua))) < math.radians(25) for ua in used):
            continue
        used.append(ang)
        out.append((ty, tx, L))
        if len(out) >= 1:
            break
    return out
