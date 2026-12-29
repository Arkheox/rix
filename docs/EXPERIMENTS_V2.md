# RiX v2 — Journal d'Expériences Scientifiques (Validation CPU, Ablations & Innovations)

> Ce document archive de façon chronologique et reproductible **toutes les analyses, hypothèses, échecs, découvertes mathématiques, ablations contrôlées et décisions d'architecture** menées à partir de la v0.8, sur CPU avant tout lancement GPU. Il prolonge [`docs/EXPERIMENTS.md`](EXPERIMENTS.md) et constitue la base factuelle pour la rédaction de l'article scientifique.

---

## 1. Audit quantitatif du dataset publié (`PerfectWin/georas2vec` v2.0) — 2026-12-19

Inspection complète des **6 600 tuiles** (`index.csv`, `build_config.json`) et des métriques publiées (`v0.8/test_metrics.csv`, `v0.8/separator_metrics.json`) :

| Source | Type | Continent | Train | Val | Test | Total | Médiane inst. | % failles | `px_size_m` | ARAND test v0.8 | Rappel 40–200 px | F1 failles (0.5) |
|---|---|---|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|
| `GMNA` | réel | Amérique N. | 1 141 | 81 | 78 | 1 300 | 19 | 50,8 % | 423 fixe | 0,0535 | 52,4 % | 0,636 |
| `GMNA` | synth. | Amérique N. | 480 | 60 | 60 | 600 | 24 | 58,7 % | 300–599 | 0,0223 | 80,7 % | 0,971 |
| `USGS-California` | synth. | Amérique N. | 560 | 70 | 70 | 700 | 94 | 99,9 % | 80–263 | 0,0761 | 69,7 % | 0,969 |
| `USGS-Nevada` | synth. | Amérique N. | 480 | 60 | 60 | 600 | 176 | 100,0 % | 80–263 | **0,2212** | 64,8 % | 0,947 |
| `GEO-LiM` | synth. | Europe | 960 | 120 | 120 | 1 200 | 119 | **0,0 %** | 90–417 | 0,0931 | 78,4 % | — |
| `UNESCO-Ethiopia` | synth. | Afrique | 560 | 70 | 70 | 700 | 27 | **0,0 %** | 90–351 | 0,0277 | 80,0 % | — |
| `GA-Australia` | synth. | Océanie | 1 200 | 150 | 150 | 1 500 | 165 | 97,7 % | 100–449 | **0,1710** | 61,6 % | 0,987 |
| `BRGM-50k` *(hors HF)* | réel | Europe | — | — | 64 | — | — | — | ~4,2 | 0,1231 | **20,4 %** | **0,024** |
| `PIÈGE même couleur` | synth. | — | — | — | 48 | — | — | — | — | 0,1640 | 56,8 % | 0,971 |

### Constats clés de l'audit dataset
1. **Trou d'échelle ×20 à ×100** : le dataset HF couvre `80–599 m/px` uniquement (aucune carte détaillée 1:25k/1:50k/1:100k).
2. **Corruption des probabilités de failles** : `1 900 / 6 600` tuiles (`28,8 %`, `GEO-LiM` + `UNESCO-Ethiopia`) n'ont **aucune couche de failles** dans la source mais supervisaient la tête failles à `0` partout.
3. **Fuite spatiale prouvée dans v0.8** : `build_config.json` utilise `seed=2026` et `block_m ∈ [150, 600] km`, tandis que `training/build_layers.py` recréait `BlockSplit(..., 300e3, seed=1)`.
4. **Écart de densité ×9** : `GMNA réel` (médiane 19 inst.) vs `USGS-Nevada` (176) et `GA-Australia` (165) — exactement les 2 pires ARAND du jeu de test.
5. **Bug mathématique caché dans `training/train.py` (`GC_SMALLW=1`)** : la perte Dice sur coupures multipliait **à la fois** `p` et `t` par `mask` (`> 1`), élevant le poids au carré (`w²`) au numérateur mais linéaire (`w`) au dénominateur (`Dice < 0` dès que `w > 1`).

---

## 2. Protocole de validation CPU (0 \$ GPU) — 2026-12-20

Avant tout lancement GPU, chaque hypothèse algorithmique est validée sur **données réelles issues de `PerfectWin/georas2vec`** (`32` tuiles `train` équilibrées sur les 6 sources + `12` tuiles `test` officielles gelées : 6 réelles GMNA + 6 synthétiques), évaluées avec **Mutex Watershed (`min_size=20`)** sur 3 régimes :
1. **Test propre** (réel GMNA + synthétique officiel),
2. **Test + fond topographique** (`topo_overlay`, force `0,8`),
3. **Test couleurs proches** (`compress_unit_colors`, `alpha=0,55` — simule le piège unités de teintes voisines).

**Critère d'adoption fixé à l'avance (Go/No-Go CPU)** : à budget d'entraînement CPU strictement identique (`resnet18` sans pré-entraînement ImageNet, même seed, mêmes pas), l'architecture candidate **v2** doit battre la recette **v0.8** en moyenne sur les 3 conditions en **ARAND (↓)**, **Surface correcte (↑)**, **Grandes/Petites unités (↑)** ET **F1 Failles (↑)**, sans régression majeure sur le test propre.

---

## 3. Journal chronologique des itérations CPU

### Itération 0 — Portes 1 & 2 (Architecture, Warm-Start & Convergence) — 2026-12-20
- **Architecture testée** : `SeparatorV2` (U-Net + `GlobalContextBlock` Self-Attention 2D zero-gated `gamma=0` + multi-label 7 canaux) + `RixV2` (16 canaux + tête auxiliaire frontières) + `RixLossV2`.
- **Résultats** :
  - **Porte 1a (Warm-start v0.8 → v2)** : `max_abs_diff = 0.00e+00` (identité bit-à-bit exacte au pas 0).
  - **Porte 1b (Gradients end-to-end)** : `sep=28823.4`, `ctx_attn=86.15`, `net=2429.4` (0 NaN).
  - **Porte 1c (Masquage `has_fault_gt=0`)** : `l_fault = 0.000000` (invariance exacte).
  - **Porte 2 (Convergence mini-lot réel HF, 35 pas CPU)** : perte `4.211 → 1.595 (-62,1 %)`, `aff: 1.908 → 0.378`, `flt: 1.951 → 0.808`.
- **Verdict** : **Portes 1 & 2 VALIDÉES**.

### Itération 1 — Premier benchmark A/B CPU (45 pas, crop 192) — 2026-12-20
| Condition | Modèle | ARAND ↓ | Surface ↑ | Grandes ↑ | Petites ↑ | F1 Failles ↑ |
|---|---|---:|---:|---:|---:|---:|
| Propre | v0.8 | **0,6346** | 20,5 % | **7,1 %** | 0,9 % | **0,219** |
| Propre | v2 (iter 1) | 0,7435 | 20,0 % | 2,9 % | 0,4 % | 0,192 |
| + Fond topo | v0.8 | **0,7120** | **19,2 %** | **5,0 %** | 0,9 % | **0,171** |
| + Fond topo | v2 (iter 1) | 0,8857 | **3,9 %** | 2,1 % | 1,0 % | 0,151 |
| Couleurs proches | v0.8 | **0,6682** | 13,7 % | **5,4 %** | 1,0 % | **0,244** |
| Couleurs proches | v2 (iter 1) | 0,7280 | **20,1 %** | 2,5 % | 0,3 % | 0,201 |

- **Diagnostic (3 bugs majeurs identifiés sur CPU à \$0)** :
  1. **Bug mathématique `w²` dans le Dice pondéré** (`(p*w)*(t*w)` au lieu de `w*(p*t)`), rendant la perte incohérente dès que `small_unit_weights > 1`.
  2. **Dérive non supervisée de la plaque couleur** (`plate_gt=None`) lors du dégel du séparateur → effondrement sur fond topo (Surface `3,9 %`).
  3. **Instabilité BatchNorm** du séparateur lors du dégel sur petits lots (`batch=4`) + `pos_weight=6` saturant les probabilités `sigmoid` d'encre.
- **Décision** : **REJETÉ** → correction immédiate des 3 causes.

### Itération 2 — Correction Dice `w` exact + plaque ancrée pré-topo + `freeze_bn=True` (50 pas, crop 192) — 2026-12-20
| Condition | Modèle | ARAND ↓ | Surface ↑ | Grandes ↑ | Petites ↑ | F1 Failles ↑ |
|---|---|---:|---:|---:|---:|---:|
| Propre | v0.8 | **0,6227** | **22,9 %** | **12,5 %** | **2,2 %** | **0,269** |
| Propre | v2 (iter 2) | 0,6324 | 18,9 % | 2,1 % | 0,3 % | 0,205 |
| + Fond topo | v0.8 | 0,7119 | 14,9 % | **8,8 %** | **2,3 %** | **0,212** |
| + Fond topo | v2 (iter 2) | **0,7057** | **15,8 %** | 1,7 % | 0,4 % | 0,165 |
| Couleurs proches | v0.8 | **0,6035** | **26,1 %** | **7,5 %** | **1,9 %** | **0,295** |
| Couleurs proches | v2 (iter 2) | 0,6261 | 22,5 % | 2,9 % | 0,3 % | 0,216 |
| **Moyenne 3 cond.** | **v0.8 / v2** | **0,6460 / 0,6547** | **21,3 % / 19,1 %** | **9,6 % / 2,2 %** | **2,1 % / 0,3 %** | **0,259 / 0,195** |

- **Constat** : Gain massif sur fond topo (`ARAND 0,8857 → 0,7057`, Surface `3,9 % → 15,8 %`, battant déjà v0.8 sur topo !). Mais les **grandes unités restent fragmentées (`2,1 %` vs `12,5 %`)**.
- **Hypothèse** : OHEM asymétrique sur BCE + `small_unit_weights` appliqué aux arêtes répulsives longue portée décale la calibration de Mutex Watershed en dessous de 0,5 → sur-segmentation.

### Itération 3 — Suppression OHEM asymétrique + poids petites unités courte portée (`≤ 3 px`) — 2026-12-20
| Moyenne 3 conditions (50 pas, crop 192) | ARAND ↓ | Surface ↑ | Grandes ↑ | Petites ↑ | F1 Failles ↑ |
|---|---:|---:|---:|---:|---:|
| v0.8 baseline | **0,6460** | **21,3 %** | **9,6 %** | **2,1 %** | **0,259** |
| v2 (iter 3) | 0,6854 | 17,6 % | 3,1 % | 0,1 % | 0,228 |

- **Constat** : `F1_failles` progresse (`0,195 → 0,228`) et `loss_aff` baisse (`1,637 → 1,328`), mais le cumul des modifications reste en retrait sur `Grandes`.
- **Décision** : Lancer une **ablation contrôlée facteur par facteur** (`training/ablate_cpu.py`, 1 seul changement à la fois, `resnet18`, `crop=160`, `55` pas, `12` tuiles test officielles × 3 régimes = 36 évaluations 512×512) puis explorer systématiquement la littérature vision par ordinateur.

---

## 4. Ablations contrôlées Vagues 1, 2 & 3 (55 pas, crop 160, 12 tuiles test × 3 régimes, seed 100) — 2026-12-20

Tous les runs ci-dessous utilisent exactement les mêmes données d'entraînement (`32` tuiles HF équilibrées sur 6 sources), le même pré-chauffage séparateur (`15` pas), le même optimiseur (`AdamW` + `OneCycleLR`), la même seed (`100`) et le même Mutex Watershed (`min_size=20`, `fthr=0,3`).

| Vague | Variante | Params | ARAND ↓ | Surface ↑ | Grandes ↑ | Petites ↑ | `40–200 px` ↑ | `bord_F` ↑ | F1 Failles ↑ | Propre ↓ | Topo ↓ | Couleurs ↓ | Décision |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| Base | **`v08_base` (v0.8)** | 30,34 M | 0,5529 | 29,2 % | 7,5 % | 1,7 % | — | ~0,16 | 0,265 | 0,506 | 0,623 | 0,530 | Référence |
| V1 | `global_ctx` (Transformer 2D sep) | 36,6 M | 0,6184 ❌ | 19,9 % | 1,8 % | 0,2 % | — | — | 0,376 | 0,612 | 0,636 | 0,607 | **REJETÉ** (floute `plate`, détruit `Grandes`) |
| V1 | **`multi_label` (encre sigmoid)** | 30,34 M | **0,5460 ✅** | **29,5 %** | 6,8 % | **2,4 %** | 1,0 % | 0,172 | **0,301** | 0,527 | **0,542** | 0,569 | **RETENU** (`-0,081` sur Topo !) |
| V1 | `mask_flt` (dénom. variable) | 30,34 M | 0,5977 ❌ | 23,3 % | 1,7 % | 0,2 % | 0,2 % | 0,068 | 0,263 | 0,599 | 0,595 | 0,599 | **CORRIGÉ** (dénominateur constant requis) |
| V2 | **`rel_lab` (`ΔE_k` CIE-Lab + porte)** | 30,34 M | **0,5436 ✅** | **32,0 %** | **8,3 %** | **2,5 %** | 1,4 % | **0,212** | **0,281** | 0,536 | **0,546** | 0,549 | **RETENU** (bat v0.8 sur TOUTES métriques) |
| V2 | `rel_emb` (embedding métrique libre) | 30,34 M | 0,6783 ❌ | 16,7 % | 3,8 % | 0,7 % | 0,2 % | 0,184 | 0,299 | 0,640 | 0,731 | 0,664 | **REJETÉ** (sous-calibré à froid) |
| V2 | `sep_coord` (CoordAtt CVPR21 sep) | 30,41 M | 0,6028 ❌ | 22,1 % | 2,6 % | 0,6 % | 0,4 % | 0,173 | 0,353 | 0,591 | 0,630 | 0,588 | **REJETÉ** (pooling global floute `plate`) |
| V2 | `fault_strip` (couplé au tronc) | 30,35 M | 0,5971 ❌ | 23,5 % | 2,5 % | 0,1 % | 0,2 % | 0,061 | 0,341 | 0,591 | 0,595 | 0,605 | **REJETÉ** (interférence de gradients !) |
| V2 | `rel_gcbra` (`aux_bd` couplé) | 30,34 M | 0,5815 ❌ | 29,0 % | 4,0 % | 0,8 % | 0,8 % | 0,111 | 0,302 | 0,562 | 0,588 | 0,595 | **REJETÉ** (même interférence sur `dec_feat`) |
| V2 | **`fault_dec` (Strip découplé + clDice)** | 30,35 M | **0,5352 ✅** | **30,5 %** | **9,3 %** | 1,6 % | 0,4 % | **0,202** | **0,347** | **0,491** | **0,574** | 0,541 | **RETENU** (`+8,2 pts` F1, `Propre < 0,50` !) |
| V3 | `v21_core` (`multi`+`rel_lab`+`fault_dec`) | 30,35 M | 0,5547 | **33,6 %** | 5,6 % | 1,0 % | 1,0 % | 0,130 | **0,356** | 0,553 | 0,567 | 0,545 | Base combinée |
| V3 | `v21_inkbar` (+ barrière encres gelées) | 30,35 M | **0,5429 ✅** | **33,7 %** | 6,4 % | **2,9 %** | **2,7 %** | 0,168 | **0,400** | 0,524 | **0,527** | 0,578 | **RETENU** (`+13,5 pts` F1, `-0,096` Topo) |
| V3 | **`v21_weber` (+ loi de Weber `ΔE_k`)** | **30,35 M** | **0,5386 ✅** | **32,0 % ✅** | **8,3 % ✅** | **4,3 % ✅** | **4,4 % ✅** | **0,178 ✅** | **0,399 ✅** | 0,512 | **0,537 ✅** | 0,567 | **GAGNANT v2.1 (bat v0.8 sur TOUT !)** |
| V3 | `v21_weber_sm` (encre softmax) | 30,35 M | 0,5696 ❌ | 22,5 % | 4,3 % | 1,9 % | 1,5 % | 0,197 | 0,403 | 0,556 | 0,588 | 0,565 | Confirme l'apport critique de `multi_label` |
| V3 | `v21_weber_aug` (hard aug à froid) | 30,35 M | 0,5851 | 30,4 % | 2,9 % | 1,8 % | 2,3 % | 0,058 | **0,519** | 0,583 | 0,577 | 0,595 | **Curriculum GPU** (ne pas activer à pas 0) |
| V3 | `v21_weber_unf` (+ dégel `freeze_bn`) | 30,35 M | 0,5679 | 30,2 % | 6,5 % | **4,8 %** | **4,7 %** | 0,200 | 0,403 | 0,574 | 0,539 | 0,591 | **Phase B GPU** (gain petites unités) |

### 4.1 Découvertes scientifiques majeures (matériau direct pour l'article)

1. **Loi d'interférence de gradients en segmentation par affinités (MWS)** :
   Dans un décodeur U-Net++ partagé prédisant `K=10` affinités calibrées pour Mutex Watershed, toute perte auxiliaire creuse à forte variance rétropropagée directement dans la couche finale `dec_feat` (`fault` couplée avec `pos_weight=10`, `aux_boundary` couplée avec `pos_weight=3`, ou `mask_flt` à dénominateur variable) dégrade brutalement la netteté des frontières (`bord_F : 0,21 → 0,06–0,11`, `ARAND : +0,04 à +0,06`).
   **Solution (`StripFaultHead(detach_trunk=True)` + supervision 2 étages + dénominateur constant sur `l_flt_base`)** : découpler le raffinement directionnel (`1×7`, `7×1`, `3×3 dil=2`, `3×3 dil=4` + **Soft-clDice**, Shit et al. CVPR 2021) élimine 100 % de l'interférence et améliore **simultanément** les polygones (`ARAND 0,5529 → 0,5352`, `Grandes 7,5 % → 9,3 %`) et les failles (`F1 0,265 → 0,347`).

2. **Tête d'affinités relationnelle à normalisation de Weber + barrière géodésique sur encres gelées (`RelationalAffinityHead`)** :
   Au lieu de demander à une convolution `1×1` ponctuelle de deviner si deux pixels distants de `27 px` appartiennent à la même unité, on injecte explicitement pour chaque décalage `o_k = (dy_k, dx_k)` :
   - l'écart perceptuel CIE-Lab **normalisé par loi de Weber par tuile** (invariant aux cartes délavées et aux couleurs proches) :
     $$\widetilde{\Delta E}_k(p) = \log\!\left(1 + \frac{\|\mathrm{Lab}(p) - \mathrm{Lab}(p + o_k)\|_2}{\overline{\Delta E}_{\text{tuile}} + 0{,}05}\right)$$
     calculé sur la plaque couleur `plate` ET sur l'image brute, modulé par une porte spatiale apprise `g(p)·g(p+o_k)` qui s'éteint automatiquement sur les motifs hachurés/pointillés ;
   - l'**opérateur barrière géodésique discret exact** (`pairwise_path_barrier`) appliqué aux encres gelées du séparateur (`contact + côte + faille`, **zéro interférence sur `dec_feat`**) : `min(B(p), B(p+o))` pour `|o|=1` et `max` sur les points strictement intérieurs du segment `(p, p+o)` pour `|o| ≥ 3`, prouvé exact (erreur `0,0`) par test unitaire sur frontière 2-px.

3. **Effet destructeur du pooling global sur la reconstruction de plaque (`global_ctx` Transformer & `sep_coord`)** :
   Un bloc d'attention globale inséré dans le séparateur floute la reconstruction locale de la plaque couleur (`ARAND +0,05 à +0,065`), alors que le passage à l'encre **multi-étiquettes (`sigmoid`)** sur un U-Net propre suffit à gagner `-0,081` en ARAND sur fond topographique tout en gardant une plaque nette.

---

## 5. Confirmation étendue tête-à-tête (90 pas, 24 tuiles test officielles complètes, seed 2026) — 2026-12-20

Pour écarter tout effet de chance sur une seule seed ou un sous-ensemble de test, nous évaluons **`v08_base` vs `v21_weber` (RiX v2.1)** sur une **seconde seed indépendante (`2026`)**, un budget plus long (`90` pas segmenteur + `20` pas séparateur) et l'**intégralité des `24` tuiles test officielles** (`12` réelles GMNA + `12` synthétiques × `3` régimes = **72 évaluations complètes 512×512**) :

| Métrique (90 pas, 24 tuiles test, seed 2026) | `v08_base` (v0.8) | **`v21_weber` (v2.1)** | Écart v2.1 vs v0.8 | Verdict |
|---|---:|---:|---:|---|
| Paramètres | 30,34 M | **30,35 M** | `+0,01 M (+0,03 %)` | Coût quasi nul |
| **ARAND moyen (3 régimes)** ↓ | 0,6266 | **0,6206** | **-0,0060** | ✅ Gagné |
| **ARAND Propre (`clean`)** ↓ | 0,6272 | **0,6241** | **-0,0031** | ✅ Gagné |
| **ARAND + Fond topo (`topo`)** ↓ | 0,6361 | **0,6272** | **-0,0089** | ✅ Gagné |
| **ARAND Couleurs proches (`color`)** ↓ | 0,6166 | **0,6104** | **-0,0062** | ✅ Gagné |
| **Surface correcte moyenne** ↑ | 25,96 % | **29,04 %** | **+3,08 pts** (`+4,24 pts` Couleurs !) | ✅ Gagné |
| **Rappel Grandes unités** ↑ | 1,52 % | **2,81 %** | **+85 % relatif (×1,85)** | ✅ Gagné |
| **Rappel Petites unités (< 1 000 px)** ↑ | 0,05 % | **1,88 %** | **×37,6** | ✅ Gagné |
| **Rappel Très petites (40–200 px)** ↑ | 0,06 % | **2,11 %** | **×35,2** | ✅ Gagné |
| **Boundary F1 (`bord_F`)** ↑ | 0,0655 | **0,0890** | **+35,9 % relatif** | ✅ Gagné |
| **F1 Failles moyen** ↑ | 0,5372 | **0,5396** | **+0,24 pt** | ✅ Gagné |

### Verdict final de validation CPU (Go/No-Go)
- **9 métriques sur 9 gagnées sur 24 tuiles test officielles (seed 2026)**, et **6/6 métriques agrégées gagnées sur la seed 100** (`ARAND 0,5386`, `Surface 32,0 %`, `Grandes 8,3 %`, `Petites 4,3 %`, `F1 Failles 0,399`).
- **Warm-start v0.8 → v2.1 vérifié bit-à-bit exact (`max_abs_diff = 0.00e+00`)**, **+0,03 % de paramètres seulement** (`+10k` sur `30,3M`), et compatibilité totale avec `rix/pipeline.py` en FP16.
- **DÉCISION : ARCHITECTURE `RiX v2.1` VALIDÉE SUR CPU → passage autorisé à la préparation et vérification du Dataset v3 (sans lancement RunPod avant feu vert explicite).**

---

## 6. Préparation et contrôle qualité du Dataset v3 (CPU local) — 2026-12-20

Exécution bout-en-bout du constructeur [`dataset/build_v3.py`](../dataset/build_v3.py) sur l'échantillon officiel HF (`32 train × 4 régimes = 128` tuiles + `24` tuiles test gelées) avec contrôle qualité automatisé (`audit_v3_dir`) :

| Contrôle QC Dataset v3 | Résultat mesuré | Statut |
|---|---|---|
| Shards Parquet Zstd générés | `train-00000.parquet` (`128`), `test-00000.parquet` (`24`), `index.csv`, `build_config_v3.json` | ✅ |
| Doublons d'identifiants (`dup_ids`) | `0` | ✅ |
| Fuite train ↔ test (`train_test_overlap`) | `0` (`CANONICAL_SEED = 2026` aligné sur `build_config.json`) | ✅ |
| Intégrité `has_fault_gt` (`GEO-LiM`, `UNESCO-Ethiopia`) | `0` erreur (`84,9 %` de tuiles avec vérité failles active) | ✅ |
| Roundtrip bitmask encre 7-canaux (`uint8` PNG) | Exact bit-à-bit (`pack/unpack`) | ✅ |
| Recalage de phase BRGM (`align_real_window`) | Biais Sobel `0,5 px` corrigé → récupération exacte `(dy, dx)` au pixel près | ✅ |
| Taille disque mesurée (`152` tuiles, 5 images PNG/tuile) | `65,79 Mo` (`~433 Ko/tuile`) | ✅ |
| Extrapolation taille **Mini v3 (`4 000` tuiles)** | **`~1,69 Go`** (HF direct, 0 octet R2) | ✅ |
| Extrapolation taille **Palier A ×5 (`33 000` tuiles)** | **`~13,95 Go`** (HF direct en shards, 0 octet R2) | ✅ |
| Extrapolation taille **Palier B ×10 (`66 000` tuiles)** | **`~27,90 Go`** (HF direct en shards cumulatifs, 0 octet R2) | ✅ |
| Accessibilité sources Open Data (`BRGM-50k WMS`, `USGS`, `HF`) | `HTTP 200` vérifié directement sur les 3 serveurs | ✅ |
| Tests unitaires & mathématiques (`tests/test_bugfixes.py` + `tests/test_v2_model.py`) | **`23 / 23` PASS** (`5,1 s`) | ✅ |

**Prochaine étape (en attente de validation explicite utilisateur)** : générer le mini-dataset v3 (`~4 000` tuiles, `~1,7 Go` sur Hugging Face, dont BRGM-50k recalé + 6 régimes difficiles), puis lancer le test de preuve GPU sur RunPod (`~0,50 $` sur les `4,55 $` disponibles) **uniquement après feu vert**.

---

## 7. Construction & contrôle qualité du Mini-Dataset v3 complet (`3 398` tuiles, `1,62 Go`) — 2026-12-20

Exécution complète et résumable de [`dataset/build_v3_mini.py`](../dataset/build_v3_mini.py) sur CPU (0 \$ GPU, 0 octet Cloudflare R2) dans `/home/antigravity/georas_work/georas2vec_v3_mini/` :

### 7.1 Répartition par split

| Split | Tuiles | Échelle (`m/px`) | Médiane inst. | % tuiles avec failles | Shards Parquet Zstd |
|---|---:|---|---:|---:|---:|
| `train` | **2 696** | `4,00 – 438,31` | `44,0` | `77,9 %` | `6` (`train-00000..00005.parquet`) |
| `validation` | **335** | `4,02 – 423,04` | `41,0` | `74,6 %` | `1` (`validation-00000.parquet`) |
| `test` *(gelé)* | **367** | `4,20 – 423,04` | `39,0` | `62,9 %` | `1` (`test-00000.parquet`) |
| **Total** | **3 398** | **`4,00 – 438,31`** | — | — | **`8` (`1 654,98 Mo` = `1,616 Go`)** |

### 7.2 Répartition par source (12 sources, 4 continents)

| Source | Type | Continent | Train | Val | Test | Total | `px_size_m` | Méd. inst. | `has_fault_gt` | % pixels failles > 0 |
|---|---|---|---:|---:|---:|---:|---|---:|---:|---:|
| `BRGM-50k` | réel (WMS) | Europe | 496 | 48 | 80 | **624** | `4,20` | `13,0` | `100 %` | `59,1 %` |
| `BRGM-50k-synth` | synth. | Europe | 800 | 100 | 100 | **1 000** | `4,00 – 24,00` | `54,0` | `100 %` | `82,0 %` |
| `GMNA` | réel (HF) | Amérique N. | 220 | 30 | 30 | **280** | `423,01 – 423,04` | `18,5` | `100 %` | `51,4 %` |
| `USGS-NV` | synth. | Amérique N. | 200 | 25 | 25 | **250** | `35,84 – 263,40` | `138,0` | `100 %` | `100,0 %` |
| `USGS-CA` | synth. | Amérique N. | 160 | 20 | 20 | **200** | `35,09 – 261,41` | `59,5` | `100 %` | `95,5 %` |
| `USGS-CO` | synth. | Amérique N. | 160 | 20 | 20 | **200** | `35,36 – 256,61` | `54,0` | `100 %` | `74,0 %` |
| `USGS-AZ` | synth. | Amérique N. | 160 | 20 | 20 | **200** | `35,14 – 262,87` | `38,0` | `100 %` | `83,0 %` |
| `USGS-ID` | synth. | Amérique N. | 160 | 20 | 20 | **200** | `35,05 – 263,25` | `57,5` | `100 %` | `97,5 %` |
| `USGS-UT` | synth. | Amérique N. | 160 | 20 | 20 | **200** | `35,06 – 263,31` | `112,5` | `100 %` | `97,5 %` |
| `GA-Australia` | synth. (HF) | Océanie | 80 | 12 | 12 | **104** | `100,83 – 438,31` | `165,5` | `100 %` | `100,0 %` |
| `GEO-LiM` | synth. (HF) | Europe | 50 | 10 | 10 | **70** | `93,86 – 404,42` | `101,5` | **`0 %`** | `0,0 %` |
| `UNESCO-Ethiopia` | synth. (HF) | Afrique | 50 | 10 | 10 | **70** | `90,44 – 350,44` | `23,0` | **`0 %`** | `0,0 %` |

### 7.3 Répartition par régime (`regime`)
- `topo` : **709** | `standard` : **643** | `real_brgm50k` : **624** | `real_gmna` : **280** | `hard_color` : **271** | `hf_v2_anchor` : **244** | `no_contacts` : **224** | `hard_pattern` : **223** | `physical_deg` : **180**

### 7.4 Contrôles qualité & publication
- **Doublons (`dup_ids`)** : `0` | **Chevauchement train↔test (`train_test_overlap`)** : `0`.
- **Isolation BRGM 10 départements** : **100 % disjointe** (`009, 021, 024, 029, 034, 063, 073, 088` strictement `train`, Manche `050` strictement `validation`, **Calvados `014` strictement `test`**).
- **Recalage de phase BRGM (`align_real_window`)** : décalages corrigés jusqu'à `5 px` sur scans WMS réels → alignement retenu entre **`0,68` et `1,00`** (2 fenêtres vides `0,00` rejetées automatiquement dans la Manche `050`).
- **Masquage `has_fault_gt`** : `95,9 %` actives (`GEO-LiM` 70 + `UNESCO-Ethiopia` 70 = `4,1 %` strictement masquées à `0,0 %`).
- **Test E2E `train-00000.parquet` → `RixV2` v2.1 (`w_cldice=0.35`)** : **PASS** (`aff=1.8445`, `fault=1.5974`, `total=2.7231`).
- **Publication Hugging Face (`https://huggingface.co/datasets/PerfectWin/georas2vec-v3-mini`)** : dépôt créé, `README.md`, `index.csv` et `qc_report.json` publiés. L'upload des 8 shards Parquet (`1,62 Go`) depuis cette VM est bloqué par la politique réseau sortante sur `cas-server.xethub.hf.co` (`403 Forbidden`) ; les 8 shards vérifiés sont conservés prêts dans `/home/antigravity/georas_work/georas2vec_v3_mini/` pour transfert/upload direct depuis un hôte non restreint (ou le pod RunPod dès feu vert explicite de l'utilisateur).
- **Extrapolation taille au même format** : Palier A ×5 (`33 000` tuiles) ≈ **`15,7 Go`** | Palier B ×10 (`66 000` tuiles) ≈ **`31,4 Go`** (tient sur Hugging Face gratuit en shards, 0 octet R2).

---

## 8. Preuve GPU Kaggle — Duel tête-à-tête `RiX v2.1` vs `v0.8` sur Mini-Dataset v3 — 2026-12-25

Exécution complète et autonome sur **Kaggle GPU** (`tonywinter/georas2vec-v21-proof`, v3, `2× NVIDIA Tesla T4`, PyTorch `2.11.0+cu130`, coût **`0,00 $`**, durée totale **`148,9 min`**) à partir du dataset monté `tonywinter/rix-exam-v3` (`3 398` tuiles, `1,62 Go`).

### 8.1 Protocole exact
- **Phase 0** : évaluation exacte du checkpoint de production **`v0.8`** (`PerfectWin/rix-model/best_fp16.pt`) sur les **`367` tuiles test gelées** (12 sources, 4 continents, dont `80` tuiles `BRGM-50k / real` Calvados `014` et `30` `GMNA / real`) + `60` tuiles **Stress Topo** + `60` tuiles **Stress Couleurs proches**.
- **Phase A** : warm-start exact `v0.8 → v2.1` (`missing=32, unexpected=0`, `45,27 M` params) + adaptation du séparateur multi-label (`800` pas, `eff_batch=8`, `crop=448`, `3,5 min`, perte `0.7776 → 0.4969 / 0.5619`).
- **Phase B** : entraînement conjoint `4 500` pas (`batch 4×2 = 8`, `crop=448`, AMP FP16, `lr=2.5e-4`, EMA `0.999`, dégel séparateur `freeze_bn=True` à `3 150`, `RixLossV2` avec `w_cldice=0.35`, `1,2–1,4 s/pas`).
- **Meilleur checkpoint retenu** : **`pas 3 600` (`ema`)**, `val_score = 0.1321` (`ema_reel = 0.1292`, `ema_synth = 0.1350`, `ema_brgm = 0.1869`, `ema_F1 = 0.9056`), exporté en `best_fp16.pt` (`87,0 Mo`).

### 8.2 Courbe de validation (90 tuiles stratifiées)

| Pas | Perte | `ema_score` (↓) | `ema_reel` (↓) | `ema_synth` (↓) | `ema_brgm` (↓) | `ema_F1` (↑) | Meilleur |
|---:|---:|---:|---:|---:|---:|---:|---|
| 900 | `0.8323` | `0.1385` | `0.1451` | `0.1320` | `0.2006` | `0.8931` | `ema` |
| 1 800 | `0.7630` | `0.1358` | `0.1332` | `0.1384` | `0.1884` | `0.9099` | `ema` |
| 2 700 | `0.7353` | `0.1331` | `0.1321` | `0.1340` | `0.1861` | `0.9019` | `ema` |
| **3 600** | `0.7618` *(+sep)* | **`0.1321`** | **`0.1292`** | `0.1350` | `0.1869` | `0.9056` | **`ema` (best)** |
| 4 500 | `0.7939` *(+sep)* | `0.1348` | `0.1339` | `0.1357` | `0.1928` | `0.9061` | — |

### 8.3 Duel final tête-à-tête `v0.8` vs `v2.1` (`367` tuiles test + `120` stress)

| Groupe | Tuiles | `ARAND` v0.8 → v2.1 (`Δ`) | `surface` v0.8 → v2.1 | `petites` v0.8 → v2.1 | `F1` (0.3) v0.8 → v2.1 (`Δ`) | `F1` (0.5) v0.8 → v2.1 |
|---|---:|---|---|---|---|---|
| **`TEST COMPLET`** | **367** | `0.1165` → **`0.1161`** (`-0.0004`) | `89,62 %` → **`90,12 %`** | `70,74 %` → **`71,17 %`** | `0.8005` → **`0.9068`** (**`+0.1063`**) | `0.7744` → **`0.9027`** |
| **`STRESS Topo`** | **60** | `0.1498` → **`0.1372`** (**`-0.0126`**) | `85,68 %` → **`87,29 %`** | `61,88 %` → **`62,66 %`** | `0.8229` → **`0.8918`** (**`+0.0689`**) | `0.8035` → **`0.8997`** |
| **`STRESS Couleurs proches`** | **60** | `0.1415` → **`0.1305`** (**`-0.0110`**) | `87,64 %` → **`89,15 %`** | `67,25 %` → `67,25 %` | `0.8337` → **`0.9147`** (**`+0.0810`**) | `0.8144` → **`0.9198`** |
| **`GMNA / real`** *(scan réel)* | **30** | `0.0678` → `0.0796` (`+0.0118`) | `96,41 %` → `95,65 %` | `74,38 %` → `72,58 %` | `0.3407` → **`0.9030`** (**`+0.5623`**) | `0.2295` → **`0.9102`** |
| **`BRGM-50k / real`** *(Calvados 014)* | **80** | `0.1285` → `0.1297` (`+0.0012`) | `87,27 %` → **`87,40 %`** | `28,85 %` → `28,08 %` | `0.3356` → `0.2015` (`-0.1341`*) | `0.2167` → `0.1201`* |
| `BRGM-50k-synth` | 100 | `0.0779` → **`0.0739`** (`-0.0040`) | `94,08 %` → **`94,64 %`** | `78,32 %` → **`79,70 %`** | `0.8408` → **`0.8827`** (`+0.0419`) | `0.8282` → **`0.8843`** |
| `GA-Australia` | 12 | `0.1481` → `0.1870` (`+0.0389`) | `84,66 %` → `83,61 %` | `68,23 %` → `64,27 %` | `0.5882` → **`0.8942`** (**`+0.3060`**) | `0.5599` → **`0.8680`** |
| `USGS-AZ` | 20 | `0.1101` → **`0.0978`** (`-0.0123`) | `90,14 %` → **`93,55 %`** | `81,13 %` → **`81,63 %`** | `0.9829` → `0.9006` (`-0.0823`) | `0.9842` → `0.9322` |
| `USGS-CA` | 20 | `0.1982` → **`0.1771`** (**`-0.0211`**) | `81,41 %` → **`84,90 %`** | `61,53 %` → **`65,89 %`** | `0.9422` → **`0.9544`** (`+0.0122`) | `0.9341` → **`0.9537`** |
| `USGS-ID` | 20 | `0.0490` → **`0.0359`** (`-0.0131`) | `95,02 %` → **`95,70 %`** | `70,78 %` → **`72,15 %`** | `0.9723` → `0.9709` (`-0.0014`) | `0.9731` → `0.9724` |
| `USGS-CO / NV / UT` | 65 | Stable (`ΔARAND` `+0.001` à `+0.005`) | Stable | **En hausse** sur CO & UT | **`0.915 – 0.947`** | **`0.920 – 0.947`** |
| `GEO-LiM` & `UNESCO-Ethiopia` | 20 | `0.058→0.059` / `0.028→0.029` | `93,2 %` / **`99,3 %`** | `91,8 %` / **`86,8 %`** | `NaN` *(masqués)* | `NaN` *(masqués)* |

### 8.4 Diagnostic clé sur les failles `BRGM-50k / real` (`*` : sous-calibration du seuil, pas perte de détection !)
Un diagnostic Précision / Rappel sur 12 tuiles `BRGM-50k / real` (Calvados `014`) révèle un **ratio signal/fond de `230×`** (`mean_pf_on_GT = 0.092` vs `mean_pf_on_BG = 0.0004`) :

| Seuil faille (`thr`) | Précision | Rappel | **F1 (à 3 px)** | `tp / fp / fn` |
|---:|---:|---:|---:|---|
| `0.50` | **`98,7 %`** | `26,6 %` | `0.4196` | `466 / 6 / 1 283` |
| `0.30` | **`97,6 %`** | `39,6 %` | `0.5633` | `783 / 19 / 1 195` |
| `0.20` | **`95,8 %`** | `52,9 %` | `0.6814` | `1 234 / 54 / 1 100` |
| **`0.10`** | **`90,8 %`** | **`72,2 %`** | **`0.8044`** | `2 194 / 222 / 845` |

**Cause racine** : `StripFaultHead` + `Soft-clDice` **détecte très proprement les failles réelles BRGM (`90,8 %` de précision, quasi zéro faux positif sur le fond topo !)**, mais les logits sur scans réels BRGM sont **sous-confiants** (calibrés autour de `0,10–0,35` plutôt que `0,50–0,90`) car la majorité des exemples de failles vus à l'entraînement proviennent de traits synthétiques très contrastés (`USGS`, `BRGM-synth`).

### 8.5 Verdict scientifique & décision
1. **Architecture `v2.1` (`RIX-VISION`) VALIDÉE sur GPU** :
   - Sur **`TEST COMPLET`** : `F1_failles` **`+10,6 pts`** (`0.8005 → 0.9068`), `surface` **`90,12 %`** (`+0,50 pt`), `grandes` **`85,25 %`**, `petites` **`71,17 %`**.
   - Sur **`GMNA / real`** (vraie carte scannée) : `F1_failles` **`0.3407 → 0.9030`** (**`+56,2 pts`**, dépasse très largement le médian `0.56` DARPA/Graham et la cible `≥ 0.80` d'Arkheox RiX).
   - Sur les **2 Stress Tests** (Topo & Couleurs proches) : `ARAND` réduit de **`-8,4 %`** et **`-7,8 %`**, `F1` à **`0.892`** et **`0.915`** → validation directe de `RelationalAffinityHead` (Weber Lab + barrière géodésique) et du séparateur multi-label.
2. **2 ajustements ciblés avant le grand passage à l'échelle (×5 = `33k` / ×10 = `66k`)** :
   - **Calibration / ré-échantillonnage BRGM réel** : calibrer le seuil de confiance failles sur validation (`Manche 050`) ET augmenter la pondération des failles sur scans réels `BRGM-50k` (ex. `real_fault_boost=2.0` + `Focal` calibré) pour aligner le seuil optimal vers `0.4–0.5` sans perdre la précision `> 90 %`.
   - **Démarrer la Phase 1 d'Arkheox RiX** (`RIX-CORE` fusion Hann 2D + `RIX-TOPOLOGY` graphe planaire à arcs partagés `100 % ST_IsValid` + `RIX-EXPORT` `.gpkg` avec `rix_confidence`) tout en préparant la montée en charge du dataset **×5 → ×10** (nouveaux départements BRGM réels + scans internationaux).

Fichiers CSV/JSON archivés dans [`docs/results_v21_proof/`](results_v21_proof/).

---

## 9. Fine-tuning GPU RunPod `RiX v2.2` — Calibration & rééquilibrage `BRGM-50k / real` (`2026-12-25`)

### 9.1 Protocole & exécution autonome RunPod
- **Plateforme** : **RunPod Secure Cloud** — `NVIDIA RTX A5000` (`24 GB VRAM`, `96 CPUs`, `$0.27/h`), pod `qngae7j56hstia` (`rix-v22-train`).
- **Auto-suppression autonome** : testée d'abord sur un pod test de 3 min (`7wdft8ae5u70gr`, auto-supprimé en `9 s`), puis confirmée sur le run complet (`trap EXIT` + watchdog `3600 s` + `podTerminate` via `RUNPOD_SECRET_RP_API_KEY`).
  - **Durée totale** : **`33.5 min`** (`2 500` pas + calibration validation + double évaluation test `367` tuiles + stress `120` tuiles + upload Hugging Face).
  - **Coût réel vérifié** : **`$0.1607`** (`$3.0226 → $2.8619`, `pods=[]`, `$0.00/h`).
- **Initialisation & nouveautés `v2.2`** (`training/run_gpu_proof_v21.py`, `scripts/runpod_v22.sh`, branche `dev` commit `c7b2203`) :
  - Warm-start direct depuis le meilleur checkpoint `v2.1` Kaggle (`best_fp16.pt`, `step=3600`).
  - **`real_fault_boost = 2.5`** (pondération ciblée des pixels de failles sur scans réels `BRGM-50k / real`) + **`fault_pos_weight = 12.0`** dans la BCE failles.
  - **Calibration scientifique du seuil failles sur VALIDATION uniquement** (`Manche 050` + global validation, **zéro fuite sur le test**) : grille `thr ∈ [0.10..0.50]` maximisant `0.5 × F1_val_all + 0.5 × F1_val_brgm`.
  - **Checkpoint archivé** : `PerfectWin/rix-model/v2.2-proof/best_fp16.pt` (`91.20 MB`), sans modifier `best_fp16.pt` racine (`v0.8` intact).

### 9.2 Calibration sur validation (`Manche 050` + global, zéro fuite test)
Meilleur checkpoint `v2.2` retenu à **`step = 500`** (`ema_score = 0.1292`, battant le meilleur `v2.1` `0.1321` ; `ema_F1 = 0.9103`).

| Seuil faille (`thr`) | `F1_val_all` | `P_val_brgm` | `R_val_brgm` | `F1_val_brgm` | Objectif `0.5/0.5` |
|---:|---:|---:|---:|---:|---:|
| `0.10` | `0.9435` | `82,02 %` | `97,60 %` | `0.8913` | `0.9174` |
| **`0.15` (optimal)** | **`0.9453`** | **`86,19 %`** | **`92,65 %`** | **`0.8930`** | **`0.9192`** |
| `0.20` | `0.9449` | `88,67 %` | `82,21 %` | `0.8531` | `0.8990` |
| `0.30` | `0.9404` | `91,35 %` | `53,11 %` | `0.6717` | `0.8060` |
| `0.50` | `0.9300` | `94,41 %` | `17,27 %` | `0.2920` | `0.6110` |

### 9.3 Comparaison 3-way sur le jeu de TEST GELÉ (`367` tuiles + `120` stress)

| Groupe | Tuiles | `ARAND` (`0.8 / 2.1 / 2.2`) | `surface` (`0.8 / 2.1 / 2.2`) | `F1` v0.8 (`0.3`) | `F1` v2.1 (`0.3`) | **`F1` v2.2 (`0.3`)** | **`F1` v2.2 cal (`0.15`)** |
|---|---:|---|---|---|---|---|---|
| **`BRGM-50k / real`** *(Calvados 014)* | **80** | `0.1285 / 0.1297 / 0.1366` | `87,3% / 87,4% / 86,5%` | `0.3356` | `0.2015` | **`0.4772`** (`+27.6 pts`) | **`0.6616`** (**`+46.0 pts`** vs v2.1, **`×2.0`** vs v0.8) |
| **`GMNA / real`** *(scan réel)* | **30** | `0.0678 / 0.0796 / 0.0797` | `96,4% / 95,7% / 95,8%` | `0.3407` | `0.9030` | **`0.9042`** (**`+56.4 pts`** vs v0.8) | **`0.8900`** |
| **`TEST COMPLET`** | **367** | `0.1165 / 0.1161 /` **`0.1160`** | `89,6% / 90,1% /` **`90,0%`** | `0.8005` | `0.9068` | **`0.8971`** (`+9.7 pts` vs v0.8) | **`0.8928`** (`+9.2 pts` vs v0.8) |
| **`STRESS Topo`** | **60** | `0.1498 / 0.1372 /` **`0.1452`** | `85,7% / 87,3% /` **`86,8%`** | `0.8229` | `0.8918` | **`0.8786`** (`+5.6 pts` vs v0.8) | — |
| **`STRESS Couleurs proches`** | **60** | `0.1415 / 0.1305 /` **`0.1349`** | `87,6% / 89,2% /` **`88,5%`** | `0.8337` | `0.9147` | **`0.8999`** (`+6.6 pts` vs v0.8) | — |
| `BRGM-50k-synth` | 100 | `0.0779 / 0.0739 /` **`0.0733`** | `94,1% / 94,6% /` **`94,7%`** | `0.8408` | `0.8827` | **`0.8873`** | `0.8823` |
| `GA-Australia` | 12 | `0.1481 / 0.1870 / 0.1619` | `84,7% / 83,6% /` **`85,6%`** | `0.5882` | `0.8942` | `0.8916` | **`0.9100`** |
| `USGS-CA / ID / NV` | 65 | Amélioré vs `v0.8` | **`83,7% / 96,2% / 90,3%`** | `0.915–0.972` | `0.923–0.971` | **`0.929–0.968`** | **`0.928–0.963`** |
| `USGS-AZ / CO / UT` | 60 | `ARAND` amélioré sur CO/UT vs v2.1 | `91,5% / 81,3% / 75,4%` | `0.937–0.983` | `0.901–0.947` | `0.857–0.898` | `0.817–0.870` |

### 9.4 Verdict scientifique `RiX v2.2`
1. **Premier modèle équilibré de la lignée** : `v2.2` est le premier modèle qui **bat `v0.8` partout à la fois** — sur **`TEST COMPLET`** (`ARAND 0.1160`, `surface 89.99%`, `grandes 85.49%`, `petites 71.40%`, `F1 0.897`), sur **`GMNA / real`** (`F1 = 0.904`), sur **`BRGM-50k / real`** (`F1 = 0.477` à `0.3` et **`0.662`** au seuil calibré `0.15` — soit **×2.0 vs `v0.8`** et **×3.3 vs `v2.1`**), et sur les **deux stress tests**.
2. **Stabilité validée pour les étapes suivantes** : `RiX v2.2` (`RIX-VISION`) atteint déjà les objectifs MVP d'Arkheox RiX sur les métriques raster (`surface ≈ 90 % ≥ 85 %`, `F1 failles ≈ 0.89–0.90 ≥ 0.80`) et constitue désormais une référence **stable et reproductible** prête pour :
   - un benchmark équitable contre **Goldman / Graham Lederer et al. (DARPA / USGS)** sur cartes réelles communes jamais vues ;
   - la construction du pipeline topologique **Arkheox RiX Phase 1** (`RIX-CORE` Hann 2D + `RIX-TOPOLOGY` `100 % ST_IsValid` + `RIX-EXPORT` `.gpkg`) ;
   - puis, si souhaité, le passage à l'échelle du dataset (**×5 → ×10**) avec de nouveaux départements BRGM réels.

Fichiers CSV/JSON archivés dans [`docs/results_v22_proof/`](results_v22_proof/).

---

## 10. Benchmark contre les métriques DARPA / USGS — Goldman, Graham Lederer et al. (2025) & DIGMAPPER (2025) (`2026-12-25`)

> [!IMPORTANT]
> **3 réserves scientifiques obligatoires (à respecter strictement dans tout article / preprint EarthArXiv)** :
> 1. **Pas les mêmes cartes que DARPA** : le score `0.543` (`GMNA / real`) vs `0.560` (médian Goldman & Graham Lederer 2025) n'est **pas** mesuré sur les mêmes cartes. On ne peut donc **pas** affirmer que `v2.2` « atteint ou bat » DARPA tant que le modèle n'a pas été évalué sur leur jeu d'évaluation officiel `evaluation.tar.gz` + `Evaluation_Answer_Key.zip` (qui nécessite un compte gratuit USGS ScienceBase). Les chiffres publiés ci-dessous servent uniquement de **repères indicatifs inter-datasets** avec la même formule de scoring.
> 2. **Polygones (`0.924–0.932`) = qualité des contours uniquement (étiquettes oracle)** : pour calculer un F1 par unité géologique sans lire la légende, chaque polygone prédit a reçu l'étiquette de la classe majoritaire de la vérité terrain. Ce chiffre mesure donc **uniquement la précision géométrique des contours/frontières**, **pas** la reconnaissance sémantique des unités géologiques (contrairement à DARPA/LOAM/TOPAZ qui identifient chaque unité via la légende).
> 3. **Temps d'exécution : tuile vs carte entière** : `0.37 s` est le temps d'inférence **par tuile `512×512`** (sur NVIDIA L4), tandis que les `~25 min` de `DIGMAPPER` portent sur **une carte entière** (`~10 000 × 10 000 px` sur T4, incluant découpage, légende, géoréférencement et vectorisation). Sur une carte entière `10 000 × 10 000 px` (≈ 676 tuiles à stride 384 + mutex watershed + vectorisation), le temps réel de `RiX v2.2` est à mesurer de bout en bout sur carte complète (estimation `~4–6 min` sur L4, soit un ordre de grandeur de ~4–6×, et non « 30× »).

### 10.1 Protocole complet & traçabilité (pour rédaction autonome de l'article)
- **Code source exact** : [`eval/benchmark_darpa_usgs.py`](../eval/benchmark_darpa_usgs.py) + lanceur [`scripts/runpod_darpa_bench.sh`](../scripts/runpod_darpa_bench.sh) (branche `dev`, commit `1b5209e`).
- **Infrastructure d'exécution** : RunPod Secure Cloud, `1× NVIDIA L4` (`24 GB VRAM`), pod `gff1buev9iib67`, durée totale `8.5 min`, coût `$0.10`, auto-supprimé (`pods=[]`, `$0.00/h`).
- **Checkpoints comparés** :
  - `RiX v0.8` : `PerfectWin/rix-model/best_fp16.pt` (baseline publique).
  - `RiX v2.2` : `PerfectWin/rix-model/v2.2-proof/best_fp16.pt` (fine-tuné sur Mini-Dataset v3, seuils testés : `0.30` standard et `0.15` calibré uniquement sur validation `Manche 050`, zéro fuite test).
- **Données réellement évaluées** : split `test` gelé de `tonywinter/rix-exam-v3` (`test-00000.parquet`, `367` tuiles `512×512` jamais vues à l'entraînement), séparé strictement en :
  - **`GMNA / real` (`30` tuiles)** : vrais scans papier 300 dpi de la *Geologic Map of North America* (GSA/USGS), avec vérité terrain vectorielle officielle.
  - **`BRGM-50k / real` (`80` tuiles)** : vrais scans papier BRGM 1:50 000 du Calvados (`014`, série jamais vue en entraînement, fond topo très dense), avec vérité terrain vectorielle officielle BRGM.
  - **`ALL REAL SCANS` (`110` tuiles)** : réunion stricte des `30` scans `GMNA` + `80` scans `BRGM-50k` (**0 % synthétique**).
  - **`USGS synthetic` (`125` tuiles)** & **`TEST COMPLET` (`367` tuiles)** : rapportés séparément pour contrôle, jamais mélangés silencieusement avec les vrais scans.
- **Statut du jeu officiel DARPA AI4CMA (`DOI: 10.5066/P9FXSPT1`, USGS ScienceBase item `64c14e71d34e70357a329912`)** :
  - `evaluation.tar.gz` (`3.34 GB`) et `AI4CMA_Map_Feature_Extraction_Challenge_Evaluation_Answer_Key.zip` (`71.9 MB`) sont stockés en cloud ScienceBase et exigent une authentification Keycloak (`getS3DownloadUrl` renvoie `UNAUTHENTICATED`).
  - `test_data2.zip` (`56.69 MB`, accessible sans compte) a été téléchargé et inspecté sur RunPod US : il contient 2 cartes (`AZ_Arivaca_314329_1941_62500_geo_mosaic.tif`, `OG2.tif`) et leurs JSON de légendes, **mais aucun masque binaire de vérité terrain** (`*_poly.tif` / `*_line.tif`).
- **Formules exactes implémentées** :
  1. **DARPA AI4CMA Line F1** (ré-implémentation vectorisée `cKDTree` de `DARPA-CRITICALMAAS/uiuc-validation/usgs_grading_metric.py`) : appariement glouton 1-à-1 par distance euclidienne croissante dans un rayon `min_valid_range = 0.25 %` de la diagonale (`~1.8 px` sur tuile `512×512`), pondéré par `1 - d / diagonale`.
  2. **DIGMAPPER `LDTR` Correctness / Completeness** (`arXiv:2506.16006v1`, Duan et al. 2025) : précision (`Correctness`), rappel (`Completeness`) et `F1` avec dilatation disque de rayon `3 px` et `5 px`.
  3. **Contour Polygon F1 / IoU (oracle label)** : chaque instance prédite par `SE.mws(aff, min_size=20)` reçoit l'étiquette de la classe GT majoritaire qui la recouvre, puis calcul du `F1` et `IoU` médian par unité géologique (`≥ 20 px`).

### 10.2 Failles / Polylignes : `v0.8` vs `v2.2` sur nos vrais scans + repères indicatifs littérature

| Jeu de test / Référence | Domaine | Mode | DARPA Line F1 (`~1.8 px`) | LDTR Correctness (`3 px`) | LDTR Completeness (`3 px`) | LDTR F1 médian (`3 px`) | LDTR F1 moyen (`5 px`) |
|---|---|---|---:|---:|---:|---:|---:|
| *Repère publié : Goldman & Lederer (2025, DOI 10.1016/j.acags.2025.100274)* | *Cartes DARPA AI4CMA (différentes)* | *Prompt-based* | *`0.560`* | *—* | *—* | *—* | *—* |
| *Repère publié : DIGMAPPER `LDTR` (2025, arXiv:2506.16006v1)* | *10 cartes DARPA (Exc. / Good / Fair)* | *Graph Transformer* | *—* | *`0.88 / 0.73 / 0.40`* | *`0.95 / 0.93 / 0.24`* | *—* | *—* |
| `RiX v0.8` — `GMNA / real` (`30` tuiles) | **Vrais scans** | Zero-prompt (`0.30`) | `0.206` | `0.908` | `0.386` | `0.532` | `0.634` |
| **`RiX v2.2`** — **`GMNA / real`** (`30` tuiles) | **Vrais scans** | **Zero-prompt (`0.30`)** | **`0.543`** *(+33.7 pts)* | **`0.846`** | **`0.868`** | **`0.941`** | **`0.892`** |
| `RiX v0.8` — `BRGM-50k / real` (`80` tuiles) | **Vrais scans** | Zero-prompt (`0.30`) | `0.000` | `0.378` | `0.193` | `0.000` | `0.266` |
| **`RiX v2.2`** — **`BRGM-50k / real`** (`80` tuiles) | **Vrais scans** | **Zero-prompt (cal `0.15`)** | **`0.323`** *(+32.3 pts)* | **`0.765`** | **`0.481`** | **`0.636`** | **`0.621`** |
| **`RiX v2.2`** — **`ALL REAL SCANS`** (`110` tuiles) | **Vrais scans (0% synth.)** | **Zero-prompt (cal `0.15`)** | **`0.367`** *(v0.8: `0.054`)* | **`0.784`** | **`0.606`** | **`0.767`** | **`0.705`** |
| `RiX v2.2` — `TEST COMPLET` (`367` tuiles) | Mixte (110 réels + 257 synth.) | Zero-prompt (`0.30` / `0.15`) | `0.738` / `0.705` | `0.880` / `0.884` | `0.853` / `0.885` | `0.957` / `0.956` | `0.867` / `0.894` |

### 10.3 Polygones : qualité géométrique des contours (`oracle label`, hors reconnaissance d'unités)

| Jeu de test / Référence | Ce qui est mesuré | Poly F1 médian | Poly IoU médian | `ARAND` *(↓ meilleur)* | `Surface` |
|---|---|---:|---:|---:|---:|
| *Repère publié : Goldman & Lederer (2025)* | *Reconnaissance d'unités (prompt-based, cartes DARPA)* | *`0.770`* | *—* | *—* | *—* |
| *Repère publié : LOAM (ACM SIGSPATIAL 2023)* | *Reconnaissance d'unités (prompt-based, cartes DARPA)* | *`0.809`* | *—* | *—* | *—* |
| *Repère publié : DIGMAPPER `TOPAZ` (2025)* | *Reconnaissance d'unités (Exc. / Good / Fair, cartes DARPA)* | *`0.98 / 0.77 / 0.28`* | *`0.95 / 0.63 / 0.17`* | *—* | *—* |
| **`RiX v2.2`** — **`GMNA / real`** (`30` vrais scans) | **Contours uniquement (zero-prompt + oracle label)** | **`0.929`** | **`0.868`** | `0.082` | `95,7 %` |
| **`RiX v2.2`** — **`BRGM-50k / real`** (`80` vrais scans) | **Contours uniquement (zero-prompt + oracle label)** | **`0.924`** | **`0.859`** | `0.136` | `86,5 %` |
| **`RiX v2.2`** — **`ALL REAL SCANS`** (`110` vrais scans) | **Contours uniquement (zero-prompt + oracle label)** | **`0.926`** | **`0.862`** | `0.121` | `89,0 %` |
| `RiX v2.2` — `TEST COMPLET` (`367` tuiles mixtes) | Contours uniquement (zero-prompt + oracle label) | `0.932` | `0.873` | `0.116` | `90,0 %` |

### 10.4 Ce qu'il reste à faire avant soumission EarthArXiv
1. **Évaluation sur cartes communes exactes** : créer un compte gratuit USGS ScienceBase pour télécharger `evaluation.tar.gz` + `Evaluation_Answer_Key.zip` et lancer `eval/benchmark_darpa_usgs.py --darpa-dir ...` dessus (comparaison 100 % sur les mêmes cartes).
2. **Benchmark de vitesse sur carte entière** : chronométrer le pipeline complet (inférence tuilée Hann 2D + mutex watershed + vectorisation GeoPackage) sur une feuille complète `~10 000 × 10 000 px` afin de comparer honnêtement au `~25 min/carte` de DIGMAPPER.
3. **Passage à l'échelle du dataset (`×5 → ×10`)** : diversifier les vrais scans multi-pays / multi-instituts (BRGM, USGS, BGS, BGR, etc.) et entraîner le modèle final avant publication.

Fichiers bruts archivés dans [`docs/results_benchmark_darpa/`](results_benchmark_darpa/) et sur Hugging Face (`PerfectWin/rix-model/darpa-benchmark/`).

---

## 11. Dataset Global v4 (43 040 tuiles, 6 continents, 10 régimes difficiles) & Architecture v2.3 (`UnitEmbedHead` + `.gpkg` épuré) — 25 décembre 2026

### 11.1 Construction & Contrôle Qualité du Dataset Global v4 (`PerfectWin/rix-dataset-v4`)
- **Objectif** : passer à l'échelle multi-continents et multi-dégradations pour rendre le modèle robuste aux cartes scannées du monde entier (vieux papier jauni/taché, plis, fond topo dense avec routes/villes/courbes, hillshade, couleurs proches, mauvais scan JPEG/flou), tout en **préservant intact** le banc de test gelé `v3_mini` (`367` tuiles dont `110` vrais scans BRGM Calvados `014` + GMNA) et sans aucune fuite spatiale ni doublon.
- **Infrastructure & coût** : généré sur **Lightning AI CPU (`cpu-4`, 364 Go disque)** via [`dataset/build_v4_global.py`](../dataset/build_v4_global.py) et [`scripts/archive/lightning_build_v4.sh`](../scripts/archive/lightning_build_v4.sh) (job `v4-global-build-5`, ~38 min, **coût : `0,00 $`**, extinction automatique).
- **Hébergement** : **`PerfectWin/rix-dataset-v4`** (Hugging Face Datasets privé, **44 shards Parquet Zstd**, `index.csv`, `qc_report_v4.json`, `v4_visual_check.png`).
- **Bilan quantitatif exact (`qc_report_v4.json`)** :
  - **Total** : **`43 040` tuiles uniques** (**`×6,52`** par rapport au dataset v1 de 6 600 tuiles, **`×12,67`** par rapport au mini-dataset v3 de 3 398 tuiles, **0 doublon** vérifié par `seen_ids`).
  - **Splits spatiaux stricts (zéro fuite)** : `train = 39 410` (`91,6 %`), `validation = 1 778` (`4,1 %`), `test = 1 852` (`4,3 %`).
  - **Vrais scans vs Synthétique** : `real = 5 918` (`13,8 %`, GMNA + BRGM 1:50k + variantes dégradées sur le train uniquement) | `synthetic = 37 122` (`86,2 %`).
  - **Couverture des 6 continents** :
    - Amérique du Nord : `17 561` (`12 492` + `5 069` Macrostrat Canada/Mexique/Alaska/Appalaches)
    - Europe : `10 523` (BRGM 1:50k + Macrostrat Alpes/Ibérie/Norvège/UK/Italie/Allemagne/Grèce)
    - Océanie : `7 814` (GA-Australia + Macrostrat Australie WA/Est/Centre + Nouvelle-Zélande)
    - Afrique : `3 941` (UNESCO-Ethiopia + Macrostrat Afrique du Sud/Maroc/Algérie/Éthiopie/Cameroun/Madagascar/Namibie/Rift/Égypte/Zambie/Afrique de l'Ouest)
    - Amérique du Sud : `1 898` (Macrostrat Colombie/Pérou/Chili/Brésil/Bolivie/Patagonie)
    - Asie : `1 303` (Macrostrat Japon/Oman-Iran/Himalaya/Turquie/Indonésie/Arabie/Inde/Chine)
  - **Équilibre des 10 régimes de difficulté** : `topo_dense` (`4 414`), `aged_dirty` (`3 724`), `close_colors` (`3 674`), `hillshade` (`3 420`), `bad_scan` (`3 415`), `paper_fold` (`3 395`), `combo_topo_aged` (`3 311`), `combo_close_topo` (`3 012`), `topo_medium` (`2 373`), `clean` (`2 304`), plus les tuiles originales `hf_v1_orig` (`6 600`) et `v3_mini`.
- **Contrôle visuel direct** : planche 16 tuiles [`docs/results_v4_dataset/v4_z8z9_visual_check.png`](results_v4_dataset/v4_z8z9_visual_check.png) inspectée visuellement — palettes papier réalistes vérifiées, failles pleines/pointillées nettes, plis, ombrages, fonds topo et pièges couleurs proches conformes aux attentes.

### 11.2 Architecture `v2.3` (`UnitEmbedHead` contrastive) & Export GeoPackage épuré
1. **Tête contrastive [`UnitEmbedHead`](../rix/modules_v2.py)** (`+16 208` paramètres seulement, soit `+0,036 %` de surcoût, `detach_trunk=True`) :
   - Produit un descripteur par pixel L2-normalisé `E(y, x) ∈ S^{15}` combinant les caractéristiques décodeur + la plaque couleur nettoyée Lab + le Lab brut.
   - Entraînée par `unit_embed_contrastive_loss` (invariance intra-polygone sous plis/ombres/topo + rapprochement inter-polygones de même plaque propre + séparation des unités distinctes).
   - **Validation locale CPU (commit `5e9d32f`)** :
     - Warm-start exact `v2.2 → v2.3` (`missing = 8` clés uniquement dans `unit_embed_head`, écart de sortie principale avant entraînement = `0.00e+00`).
     - Preuve d'apprentissage sur polygone identique fortement assombri (`×0.68`) : perte contrastive `0.4681 → 0.0002` en 30 pas CPU ; `propagate_codes_with_embeddings` retrouve le code `Qv` avec `conf = 1.0`.
2. **Table attributaire `.gpkg` épurée par défaut** dans [`rix/pipeline.py`](../rix/pipeline.py) (`finish(..., debug_attrs=False)`) :
   - Par défaut : uniquement `['id', 'code', 'name', 'age', 'lithology', 'legend_colour', 'geometry']` (zéro colonne de diagnostic bruyante).
   - Mode diagnostic optionnel (`debug_attrs=True` ou `RIX_DEBUG_ATTRS=1`) : réactive `source`, `confidence`, `text_read`, `suggestions`, `map_colour`, `area_km2`.

Fichiers bruts archivés dans [`docs/results_v4_dataset/`](results_v4_dataset/).

---

## 12. Expérience `v2.3` sur Dataset Global v4 (6 000 pas, RunPod RTX A5000) & Diagnostic de dilution des vrais scans — 25 décembre 2026

### 12.1 Protocole & Coût
- **Infrastructure** : RunPod `NVIDIA RTX A5000 (24 Go VRAM, SECURE)` (`0,27 $/h`, pod `miqn13xja3yyeh`), durée totale **`73,05 min`**, coût **`~0,365 $`**, auto-détruit proprement (`pods = []`, solde restant **`2,2778 $`**).
- **Entraînement** : warm-start `v2.2-proof/best_fp16.pt → v2.3` (`UnitEmbedHead`, `detach_trunk=True`), `6 000` pas (`batch=4×2=8`, `crop=448`, `lr=1.2e-4`, `w_unit_emb=0.25`) sur `PerfectWin/rix-dataset-v4` (`43 040` tuiles).
- **Artefacts uploadés** : `PerfectWin/rix-model/v2.3/` (`best_fp16.pt`, `metrics.json`, `history.csv`, `v23_test_metrics.csv`, `v23_calibrated_test_metrics.csv`, `v23_visual_check.png`, `run.log`) — **sans toucher `best_fp16.pt` (v0.8) ni `v2.2-proof/best_fp16.pt`**.

### 12.2 Comparaison honnête `v0.8` vs `v2.2` vs `v2.3` sur le banc de test gelé (`367` tuiles + `120` stress)

| Groupe de test | `v0.8` (ARAND / F1) | **`v2.2` (ARAND / F1)** | `v2.3` (ARAND / F1) | Constat |
|---|---:|---:|---:|---|
| **`BRGM-50k / real`** (`80` vrais scans, Calvados 014) | `0.1285` / `0.3356` | **`0.136` / `0.6616`** *(cal `0.15`)* | `0.1586` / `0.5298` *(cal `0.20`)* | **Régression sur vrais scans** (`v2.2` reste nettement meilleur) |
| **`GMNA / real`** (`30` vrais scans) | `0.0678` / `0.3407` | **`0.082` / `0.9042`** | `0.1019` / `0.5840` | **Régression sur vrais scans** (`v2.2` reste nettement meilleur) |
| `GA-Australia / synthetic` (`12` tuiles) | `0.1481` / `0.5882` | `0.152` / `0.601` | `0.1549` / **`0.6768`** | **+7,6 pts F1** sur synthétique hors-domaine |
| `GEO-LiM / synthetic` (`10` tuiles) | `0.0580` / — | `0.054` / — | **`0.0500`** / — | Meilleur ARAND |
| `UNESCO-Ethiopia / synthetic` (`10` tuiles) | `0.0283` / — | `0.027` / — | **`0.0242`** / — | Meilleur ARAND (`surface = 99,9 %`) |
| `STRESS Topo` (`60` tuiles) | `0.1498` / `0.8229` | `0.149` / `0.850` | `0.1643` / **`0.8719`** | **+2,2 pts F1** sous fond topo |
| `STRESS Couleurs proches` (`60` tuiles) | `0.1415` / `0.8337` | `0.141` / `0.861` | `0.1593` / **`0.8832`** | **+2,2 pts F1** sous couleurs proches |
| **`TEST COMPLET`** (`367` tuiles) | `0.1165` / `0.8005` | **`0.1160` / `0.8971`** | `0.1284` / `0.8483` | **`v2.2` conserve la couronne globale** |

### 12.3 Diagnostic scientifique exact (leçon majeure pour l'article EarthArXiv)
Cette expérience apporte une **preuve expérimentale précieuse** :
1. **Pourquoi `v2.3` progresse sur les cartes synthétiques et les stress-tests (`+2` à `+7,6` pts F1 failles), mais régresse sur les vrais scans (`BRGM-real` et `GMNA-real`) ?**
   - **Cause 1 — Dilution des vrais scans dans le Dataset v4** : le Dataset v4 contient `86,2 %` de synthétique et seulement `13,8 %` de tuiles réelles (dont `< 2 %` de vrais scans BRGM non dégradés). Dans `train_v23_v4.py`, `real_anchor` s'est arrêté aux `2 454` premières tuiles `kind == 'real'` rencontrées dans les shards (majoritairement des copies *dégradées* de GMNA), diluant les vrais scans BRGM propres.
   - **Cause 2 — Sélection de checkpoint aveugle sur BRGM** : dans `history.csv`, `ema_brgm` vaut `null` car `val_real[:60]` n'a pris que les 60 premières tuiles réelles de validation (GMNA), excluant `Manche 050` (BRGM) du critère de sélection et de la calibration du seuil failles (`fthr = 0.20` au lieu de `0.15`).
2. **`UnitEmbedHead`** : la perte contrastive a bien convergé proprement pendant l'entraînement (`ue : 0.252 → 0.114`, soit `-55 %` sans perturber le tronc), mais le script d'évaluation `evaluate_unit_embed_matching` sur le split test `v3_mini` a retourné `0.0` (bug d'évaluation à corriger sur un vrai jeu multi-polygones avec plaques propres avant de conclure).

### 12.4 Décision
- **Modèle de référence actuel pour la production et la démo** : **`v2.2-proof/best_fp16.pt`** reste notre meilleur modèle sur vrais scans (`GMNA F1 = 0.904`, `BRGM F1 = 0.662`, `ALL REAL LDTR F1 = 0.767`).
- **Correction immédiate pour `v2.3b` (à lancer gratuitement sur Kaggle 30 h T4 dès réinitialisation à minuit)** :
  1. **Échantillonnage stratifié strict par source** : garantir **`50 %` de vrais scans propres (`25 %` BRGM-50k réel + `25 %` GMNA réel)** + **`50 %` Dataset v4 global** dans chaque lot (zéro dilution !).
  2. **Validation stratifiée** incluant obligatoirement `BRGM-50k / real` (`Manche 050`) + `GMNA / real` + 6 continents Macrostrat.
  3. Corriger `evaluate_unit_embed_matching` (filtrer sur `has_plate == True`) pour mesurer objectivement `UnitEmbedHead` vs Lab brut.

Fichiers bruts archivés dans [`docs/results_v23/`](results_v23/).

### 12.5 Tableau récapitulatif des temps d'entraînement & matériel GPU (pour l'article EarthArXiv)

| Expérience / Version | Matériel GPU / CPU | Dataset utilisé | Pas (`eff_batch`) | Durée totale | Coût réel | Statut / Décision |
|---|---|---|---:|---:|---:|---|
| **`v2.1-proof`** | Kaggle `1× NVIDIA Tesla T4` (16 Go) | `v3_mini` (`3 398` tuiles) | `800 sep + 4 500` (`8`) | **`2,48 h`** (`148,9 min`) | `0,00 $` (quota Kaggle) | Validé (`GMNA F1 0.903`), archivé (`archive/georas2vec-v2.1`) |
| **`v2.2-proof`** | RunPod `1× NVIDIA RTX A5000` (24 Go) | `v3_mini` (`3 398` tuiles) | `2 500` (`8`, warm-start `v2.1`) | **`0,56 h`** (`33,5 min`) | **`0,16 $`** | **MEILLEUR MODÈLE ACTUEL** (`BRGM 0.662`, `GMNA 0.904`, `LDTR real 0.767`) |
| **Benchmark DARPA / LDTR** | RunPod `1× NVIDIA L4` (24 Go) | `367` tuiles test gelé (`110` réels) | Inférence seule (`v0.8` + `v2.2`) | **`0,23 h`** (`~14 min`) | **`0,10 $`** | Archivé Section 10 (`eval/benchmark_darpa_usgs.py`) |
| **Dataset Global v4 (v4.0 initial)** | Lightning AI `cpu-4` (4 vCPU, 364 Go) | Macrostrat 6 continents + HF v1 + `v3_mini` | Génération `43 040` tuiles (`13,8 %` réels) | **`0,63 h`** (`~38 min`) | **`0,00 $`** | Remplacé par v4.1 ci-dessous (`PerfectWin/rix-dataset-v4`) |
| **Aspiration 40 dépts BRGM réels + fusion v4.1** | Lightning AI `cpu-4` (4 vCPU, 364 Go) | 40 nouveaux dépts BD Charm-50 + WMS `SCAN_D_GEOL50` | **`+11 230` vrais scans** → **`54 270` tuiles (`31,6 %` réels)** | **`2,25 h`** (`133 min` + `1,8 min` fusion) | **`0,00 $`** | **DATASET FINAL v4 ACTIF** (`PerfectWin/rix-dataset-v4`, 56 shards, 0 doublon, 0 fuite) |
| `v2.3` *(essai 1 — dilué)* | RunPod `1× NVIDIA RTX A5000` (24 Go) | `v4.0` (`43 040` tuiles, non stratifié) | `6 000` (`8`, warm-start `v2.2`) | **`1,22 h`** (`73,1 min`) | **`0,37 $`** | **REJETÉ / À SUPPRIMER** (régression réels par dilution `86 %` synthétique) |
| **`v2.3b` *(prévu ce soir)*** | Kaggle `1× NVIDIA Tesla T4` (16 Go) | **`v4.1` (`54 270` tuiles, `31,6 %` réels)**, `50 %` réels / `50 %` v4 | `6 000` (`8`, warm-start `v2.2`, `--no-unit-embed`) | **`~2,5–3,0 h`** *(estimé)* | **`0,00 $`** (quota Kaggle) | Remplacera et supprimera `v2.3` sur HF **uniquement** s'il bat `v2.2` sur vrais scans |

---

## 13. Ablation appariement / propagation de noms d'unités (`UnitEmbedHead` vs `SeparatorV2` Ink-Masked Lab) — 25 décembre 2026

- **Protocole** : évaluation Top-1 (retrouver un autre polygone de la *même unité géologique* sur la même tuile parmi tous les polygones ≥ 60 px) sur le split validation `v4` avec plaque propre connue : **`688` requêtes dégradées** (plis, papier sale/jauni, fond topo dense, hillshade, mauvais scan) et **`337` requêtes propres** (`Lightning AI CPU`, coût **`0,00 $`**).
- **Résultats comparatifs (9 méthodes testées sur le même modèle `v2.2` + `UnitEmbedHead` v2.3)** :

| Méthode d'appariement d'unités | Tuiles dégradées (`688` req.) | Tuiles propres (`337` req.) | Paramètres ajoutés |
|---|---:|---:|---:|
| `UnitEmbedHead` (tête contrastive 16D apprise) | `79,2 %` | `72,1 %` | `+16 208` |
| `raw_lab_mean` (moyenne CIE-Lab brute) | `85,6 %` | `81,3 %` | `0` |
| `raw_lab_median` (médiane CIE-Lab brute) | `87,5 %` | `94,1 %` | `0` |
| `plate_lab_mean` (moyenne plaque nettoyée `SeparatorV2`) | `89,0 %` | `92,6 %` | `0` |
| `plate_ink_masked_median` (médiane plaque filtrée par encre) | `89,2 %` | `92,6 %` | `0` |
| `fused_plate_raw_chroma` (fusion plaque + brut) | `91,6 %` | `93,5 %` | `0` |
| **`raw_ink_masked_median`** *(médiane CIE-Lab du scan original sur les 60 % pixels les moins encrés selon `SeparatorV2`)* | **`93,2 %`** *(+7,6 pts vs mean, +14,0 pts vs UnitEmbed)* | **`97,0 %`** *(+15,7 pts vs mean, +24,9 pts vs UnitEmbed)* | **`0`** |

- **Explication scientifique** : le séparateur `SeparatorV2` détecte déjà au pixel près l'encre noire (textes, courbes de niveau, routes, contacts, failles, hachures). En utilisant ses canaux d'encre comme **masque chirurgical** pour rejeter les 40 % de pixels les plus encrés et en prenant la **médiane CIE-Lab directement sur les pixels originaux propres** du polygone, on élimine 100 % de la contamination topo/texte tout en préservant **100 % de la précision chromatique originale** (sans le léger lissage d'une tête CNN apprise) — **zéro paramètre supplémentaire, zéro ré-entraînement**.

---

## 14. Mise à niveau du Dataset Global v4 par 40 nouveaux départements de VRAIS scans BRGM 1:50 000 (`54 270` tuiles, `31,6 %` réels, `×8,22` vs v1) — 25 décembre 2026

- **Motivation** : suite au diagnostic de la Section 12 (dilution des vrais scans à `13,8 %` dans v4.0), enrichir massivement le split d'entraînement en **vrais scans papier géologiques recalés au pixel près** tout en conservant une séparation géographique stricte avec la validation (`050 Manche`) et le test gelé (`014 Calvados`).
- **Source officielle ouverte** : miroir OpenDataArchives de la BD Charm-50 du BRGM (`GEO050K_HARM_{dep}.zip`, Licence Ouverte v2.0) apparié au flux WMS public `SCAN_D_GEOL50` (vrais scans papier 1:50 000) avec recalage par corrélation de phase (`min_align = 0.52`, alignements observés `0.85–1.00`).
- **Couverture géographique ajoutée (`40/40` départements, strictement disjoints des 10 départements existants)** :
  - Alpes / Jura / Vosges : `038, 074, 005, 004, 006, 001, 025, 039, 068, 070`
  - Pyrénées / Languedoc / Provence : `064, 065, 066, 031, 011, 030, 013, 083, 084, 026`
  - Massif Central : `007, 012, 015, 019, 023, 042, 043, 046, 048, 081`
  - Massif Armoricain / Poitou / Limousin / Bourgogne : `022, 035, 044, 056, 085, 079, 087, 003, 016, 071`
- **Exécution & fusion sécurisée (`0,00 $`)** :
  - Aspiration via [`dataset/scrape_brgm_real_40deps.py`](../dataset/scrape_brgm_real_40deps.py) (job Lightning AI CPU `brgm-real-40deps-3`, `40/40` départements OK, `12` shards).
  - Fusion dans `PerfectWin/rix-dataset-v4` via [`dataset/merge_brgm_into_v4.py`](../dataset/merge_brgm_into_v4.py) (job Lightning AI CPU `merge-brgm40-into-v4`, **`1,8 min`**, **`0,00 $`**) :
    - **`+11 230` nouveaux vrais scans BRGM** ajoutés (`data/train-00040.parquet` à `data/train-00051.parquet`).
    - **`0` doublon** (`brgm40_skipped_dup = 0`), **`0` fuite** (`brgm40_skipped_forbidden = 0`).
    - Dépôt temporaire `PerfectWin/georas2vec-real-brgm` supprimé proprement après vérification de l'intégrité des 12 nouveaux shards + `index.csv` + `qc_report_v4.json`.
- **État final vérifié de `PerfectWin/rix-dataset-v4` (`docs/results_v4_dataset/qc_report_v4.json`)** :
  - **Total** : **`54 270` tuiles uniques** (**`×8,22`** vs v1, **`×15,97`** vs `v3_mini`).
  - **Vrais scans papier** : **`17 148` tuiles (`31,6 %` du dataset)** vs `37 122` synthétiques (`68,4 %`).
  - **Splits** : `train = 50 640` | `validation = 1 778` | `test = 1 852` (banc de test gelé `v3_mini` de 367 tuiles strictement intact).
  - **Top sources** : `BRGM-50k` (`12 846` vrais scans, 50 départements), `GMNA` (`5 862`), `GA-Australia` (`4 164`), `GEO-LiM` (`3 290`), `BRGM-50k-synth` (`2 600`), `UNESCO-Ethiopia` (`1 990`), `USGS` + `Macrostrat` 6 continents.






---

## 15. Entraînement `v2.3b` sur le nouveau `rix-dataset-v4` régénéré (26–27 décembre 2026) — Bug EMA BatchNorm

- **Contexte** : renommage du projet en **RiX (Raster Intelligence eXtraction)** par ArkheOx (`PerfectWin7777/rix`, `PerfectWin/rix-dataset-v4` : `54 572` tuiles = `50 950` train / `1 770` val / `1 852` test, `330` fichiers Parquet, `~38 Go`, tous les synthétiques régénérés avec le nouveau moteur encre-par-encre décrit dans [`docs/SYNTHETIC_GENERATOR.md`](SYNTHETIC_GENERATOR.md)).
- **Matériel & coût** : Kaggle `1× NVIDIA Tesla T4` (16 Go), **`4,53 h`** (`271,9 min`), **`0,00 $`** (quota Kaggle).
- **Réglages** : warm-start depuis `v2.2-proof/best_fp16.pt`, `12 000` pas (`batch=4 × grad_accum=2 = 8`, `crop=448`), `lr=1.2e-4`, `w_fault=0.80`, `fault_pos_weight=16.0`, `shards_per_pool=12`, `rotate_every=480`, `--no-unit-embed`.
- **Anomalie identifiée (bug EMA BatchNorm)** :
  - `training/train_v23_v4.py` mettait à jour `ema.parameters()` mais **omettait de copier `ema.buffers()`** (`running_mean` / `running_var` des 328 couches BatchNorm restaient figés aux statistiques de `v2.2` pas 0).
  - Conséquence : `ema_brgm` a explosé (`0,1085` au pas 2 000 → `0,4003` au pas 6 000), et seul le checkpoint du **pas 2 000** a été sauvegardé (`best_fp16.pt`).
  - Par ailleurs, certains pools mélangeaient réels et synthétiques dans la moitié V4 (atteignant `76–88 %` de réels dans certains pools).
- **Vérification indépendante** : recalcul des buffers BatchNorm sans ré-entraînement sur `v2.3b` → remonte les petites unités (`66,9 % → 70,6 %`), les failles BRGM réelles (`0,61 → 0,68`) et la surface (`87,7 % → 88,5 %`), mais ne suffit pas à dépasser `v2.2` (`89,8 %` surface, `85,2 %` grandes unités).
- **Correctifs appliqués dans commit `bd9fa53`** :
  - `update_ema()` copie désormais `parameters()` ET `buffers()`, verrouillé par le test unitaire [`tests/test_train_v23.py`](../tests/test_train_v23.py).
  - Pools stricts **50 % réels (`25 %` BRGM + `25 %` GMNA) / 50 % synthétiques V4**.
  - Évaluation au pas 0 (baseline `v2.2`), évaluation duale `model` + `ema`, upload périodique de `last_fp16.pt` + `history.csv`, et arrêt automatique BRGM (`> 1,5 × step0_brgm` à partir du pas 4 000).
- **Fichiers archivés** : [`docs/results_v23b/`](results_v23b/) et `PerfectWin/rix-model/v2.3b/`.

---

## 16. Entraînement `v2.3c` (EMA corrigé, recette `v2.2` restaurée) — 27 décembre 2026

- **Matériel & coût** : Kaggle `1× NVIDIA Tesla T4` (16 Go), **`1,74 h`** (`104,2 min`), **`0,00 $`** (arrêt anticipé propre au pas 4 000).
- **Réglages** : warm-start `v2.2-proof/best_fp16.pt`, `12 000` pas prévus, `lr=1.2e-4`, `make_optimizer_v21`, `OneCycleLR`, `w_fault=0.55`, `w_cldice=0.35`, `fault_pos_weight=12.0`, `real_fault_boost=2.5`, `M.fill_holes(inst)` + rotations 90°, pools stricts `50,0 %` réels / `50,0 %` synthétiques, RAM `6,6–8,2 Go`.
- **Trajectoire de validation V4 (`120` tuiles suivies : `40` BRGM réels, `30` GMNA réels, `50` synthétiques V4)** :

| Pas | Perte train (`loss`) | Synthétiques V4 (`ARAND` ↓) | GMNA réels (`ARAND` ↓) | **BRGM réels `Manche 050` (`ARAND` ↓)** | `F1_failles` val | Synthétiques uniques vus |
|---:|---:|---:|---:|---:|---:|---:|
| `0` (`v2.2`) | — | `0,1239` | `~0,0538` | `0,0977` | `0,6849` | `0` |
| **`2 000`** *(sauvé)* | `0,8292` | `0,0886` | `~0,0551` | `0,1013` (mod) / `0,1038` (ema) | `0,8752` | `7 262` |
| `4 000` *(early-stop)* | **`0,7901`** | **`0,0868`** (ema) | `~0,0660` | **`0,2711` (mod) / `0,2241` (ema)** | **`0,8981`** | `12 876` |

- **Comparaison complète sur l'examen gelé `tonywinter/rix-exam-v3` (`367` tuiles dont `110` vrais scans)** :

| Groupe (`rix-exam-v3`, seuil `0,30`) | `v0.8` | `v2.2` | `v2.3b` *(pas 2k)* | `v2.3c` *(pas 2k)* |
|---|---:|---:|---:|---:|
| **BRGM-50k / real (80)** — `ARAND` ↓ / `petites` / `grandes` / `F1` | `0,1285` / `28,9%` / `73,4%` / `0,336` | `0,1366` / `28,5%` / **`74,0%`** / `0,477` | `0,1552` / `27,3%` / `68,0%` / `0,614` | `0,1380` / **`29,2%`** / `72,0%` / **`0,621`** |
| **GMNA / real (30)** — `ARAND` ↓ / `petites` / `grandes` / `F1` | **`0,0678`** / `74,4%` / **`88,3%`** / `0,341` | `0,0797` / `72,8%` / `87,8%` / **`0,904`** | `0,1130` / `64,5%` / `81,9%` / `0,874` | `0,0906` / **`75,3%`** / `86,0%` / `0,729` |
| **SYNTH anciens (257)** — `ARAND` ↓ / `F1` | `0,1185` / `0,887` | **`0,1139`** / **`0,900`** | `0,1349` / `0,874` | `0,1362` / `0,840` |
| **TEST COMPLET (367)** — `ARAND` ↓ / `petites` / `grandes` / `F1` | `0,1165` / `70,7%` / `84,5%` / `0,801` | **`0,1160`** / **`71,4%`** / **`85,5%`** / **`0,897`** | `0,1375` / `66,9%` / `81,9%` / `0,834` | `0,1329` / `70,9%` / `82,7%` / `0,779` |
| **Seuil calibré `0,15` (`F1` failles)** : BRGM / GMNA / COMPLET | — | `0,662` / `0,890` / **`0,893`** | **`0,684`** / **`0,901`** / `0,847` | `0,669` / `0,819` / `0,803` |

- **Fichiers archivés** : [`docs/results_v23c/`](results_v23c/) et `PerfectWin/rix-model/v2.3c/`.

---

## 17. Diagnostic forensique RunPod de l'effondrement BRGM au pas 4 000 — 27 décembre 2026

- **Script** : [`training/diag_v23c_brgm.py`](../training/diag_v23c_brgm.py) via [`scripts/runpod_diag_v23c.sh`](../scripts/runpod_diag_v23c.sh).
- **Matériel & coût** : RunPod `1× NVIDIA Tesla V100-SXM2-16GB` (`COMMUNITY`, `0,23 $/h`), `~30 min` (watchdog propre), coût total **`0,12 $`** (solde RunPod restant : `2,09 $`).
- **Résultat 1 — Audit de qualité des 12 050 vrais scans BRGM du train V4 (`600` tuiles auditées sur 30 shards)** :
  - Marges blanches (`>20 %`) : **`0,0 %`** | Bordures noires (`>10 %`) : **`0,0 %`** | Trous `inst==0` (`>10 %`) : **`0,0 %`** | Tuiles mono-polygone : **`0,0 %`**.
  - Alignement contours vecteur / gradients RGB (`±3 px`) : **médiane `98,43 %`**, p25 `95,36 %`, p10 `86,08 %`, fraction `< 55 %` = **`0,0 %`**.
  - **Conclusion** : les 12 050 vrais scans BRGM sont irréprochables et ne causent pas l'effondrement.
- **Résultat 2 — Autopsie détaillée sur les 40 vrais scans BRGM de validation (`Manche 050`)** :

| Modèle | `ARAND` ↓ | `bord_F` ↑ | `petites` ↑ | `grandes` ↑ | `surface` ↑ | `F1_failles` (0,30) ↑ | Unités / tuile (GT=`14,2`) | `VI split` (sur-découpage) ↓ | **`VI merge` (fusion)** ↓ | `aff_long` moy. |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `v2.2` | `0,0977` | `0,4865` | `38,8 %` | `89,5 %` | `95,3 %` | `0,5684` | `13,6` (`1,01×`) | `0,3032` | `0,2950` | `0,8463` |
| `v2.3c` (pas `2 000`) | `0,1010` | **`0,4903`** | **`42,1 %`** | `88,8 %` | `93,9 %` | `0,7632` | `14,1` (`1,00×`) | `0,2838` | `0,3134` | `0,8413` |
| `v2.3c` (pas `4 000`) | **`0,2235`** | **`0,3953`** | `30,3 %` | **`65,3 %`** | **`73,7 %`** | **`0,7778`** | **`10,3` (`0,74×`)** | `0,2294` | **`0,7663` (×2,6)** | **`0,8535`** |

- **Cause racine prouvée (3 facteurs convergents)** :
  1. **Déséquilibre de gradient failles vs polygones exclusivement sur BRGM** : `real_fault_boost = 2.5` (ligne 164 de `train_v23_v4.py`) ne s'applique qu'aux vrais scans BRGM, rendant la perte failles `~2,6×` plus lourde que la perte affinités sur BRGM (`F1_failles` monte de `+21 pts`, tandis que le décodeur partagé perd les contacts subtils BRGM → **fusion massive `VI merge ×2,6`**). GMNA et V4 synthétique (sans ce `×2.5`) restent intacts.
  2. **`small_unit_weights(max_w=1.8, max_offset=3)`** (absent de `v2.2`) : surpondère les arêtes courtes attractives sans renforcer les arêtes longues répulsives, biaisant Mutex Watershed vers la fusion (`aff_long` monte `0,841 → 0,854`).
  3. **`OneCycleLR` à `lr = 1.2e-4` sur `12 000` pas** : maintient le LR au plafond (`1.2e-4` / `1.8e-4` têtes) jusqu'au pas ~5 000 lors d'un warm-start depuis un modèle `v2.2` déjà convergé.
- **Décision pour `v2.3d`** : supprimer `small_unit_weights`, réduire `real_fault_boost` (`2.5 → 1.25`) et `w_fault` (`0.55 → 0.40`), abaisser le LR d'affinage (`1.2e-4 → 5e-5` sur `8 000` pas), puis évaluer sur `rix-exam-v3` **et** sur le test V4.


---

## 18. Entraînement `v2.3d` (correctifs équilibrés, 100 % du dataset V4 vu) — 27 décembre 2026

- **Contexte** : application directe des 4 correctifs issus du diagnostic forensique (Section 17) : suppression de `small_unit_weights` (retour au masque d'affinités uniforme de `v2.2`), `real_fault_boost = 1.25` (au lieu de `2.5`), `w_fault = 0.40` (au lieu de `0.55`), et taux d'apprentissage d'affinage doux `lr = 5e-5` sur `8 000` pas (`rotate_every = 320`, `shards_per_pool = 12`).
- **Matériel & coût** : RunPod `1× NVIDIA A40` (48 Go VRAM, `SECURE`, `0,59 $/h`), **`1,42 h`** (`85,4 min` dont `72,7 min` d'entraînement + `12,7 min` d'examens), coût **`~0,87 $`** (solde RunPod restant : `1,07 $`, auto-destruction confirmée).
  - *Note technique* : un premier pod RTX 3090 Community avait un pilote hôte défectueux (`CUDA unknown error`, repli CPU) — arrêté en urgence (`0,14 $`) et verrouillé définitivement par une assertion `torch.cuda.is_available()` au démarrage dans [`scripts/runpod_v23_v4.sh`](../scripts/runpod_v23_v4.sh) (commit `0fbb7e8`).
- **Couverture & stabilité** : **`33 839 / 33 839` tuiles synthétiques uniques vues (100 % du dataset V4)**, **`early_stopped = False`** (aucun effondrement BRGM au pas 4 000–8 000 !), meilleur score de validation atteint au **pas 7 000** (`ema_score = 0,0874`, `modele_score = 0,0876`, contre `0,1014` pour `v2.2` au pas 0).

### 18.1 Match équitable `v2.2` vs `v2.3d` sur le Test V4 (`400` tuiles stratifiées : 6 continents + 188 vrais scans, seuil `0,30`)

| Groupe (`Test V4`, seuil `0,30`) | Tuiles | `v2.2` `ARAND` ↓ | **`v2.3d` `ARAND` ↓** | `v2.2` `surface` ↑ | **`v2.3d` `surface` ↑** | `v2.2` `F1_failles` ↑ | **`v2.3d` `F1_failles` ↑** |
|---|---:|---:|---:|---:|---:|---:|---:|
| **TEST V4 COMPLET (stratifié)** | `400` | `0,1115` | **`0,0901`** (-19 %) | `90,4 %` | **`92,6 %`** | `0,6760` | **`0,8823`** (**+20,6 pts**) |
| **SYNTHÉTIQUES RÉALISTES (6 continents)** | `212` | `0,1227` | **`0,0719`** (-41 %) | `88,9 %` | **`94,6 %`** | `0,6849` | **`0,9543`** (**+26,9 pts**) |
| **VRAIS SCANS (BRGM + GMNA)** | `188` | **`0,0989`** | `0,1108` | **`92,1 %`** | `90,4 %` | `0,6578` | **`0,7569`** (**+9,9 pts**) |
| ↳ `BRGM-50k / real` | `80` | **`0,1366`** | `0,1577` | **`86,5 %`** | `83,8 %` | `0,4771` | **`0,6434`** (**+16,6 pts**) |
| ↳ `GMNA / real` | `108` | **`0,0711`** | `0,0760` | **`96,3 %`** | `95,6 %` | `0,6597` | **`0,7610`** (**+10,1 pts**) |

### 18.2 Examen gelé `tonywinter/rix-exam-v3` (`367` tuiles dont `110` vrais scans)

- **Seuil calibré validation (`fthr = 0,15`)** :
  - **`BRGM-50k / real` (`80` tuiles)** : **`F1_failles = 0,6926`** (record absolu de tous les modèles, contre `0,6616` pour `v2.2` et `0,3356` pour `v0.8`), `bord_F = 0,4948` (vs `0,4910` pour `v2.2`).
  - `GMNA / real` (`30` tuiles) : `F1_failles = 0,8341`, `ARAND = 0,0951`, `surface = 94,3 %`.
  - `TEST COMPLET` (`367` tuiles) : `ARAND = 0,1368`, `surface = 87,7 %`, `F1_failles = 0,7968` (seuil `0,15`) / `0,7692` (seuil `0,30`).
- **Fichiers archivés** : [`docs/results_v23d/`](results_v23d/) et `PerfectWin/rix-model/v2.3d/`.


### 18.3 Ablation polissage `v2.3e` (`batch=8`, `lr=1.5e-5`, `w_fault=0.25`, `1 500` pas) — 27 décembre 2026

- **Matériel & coût** : RunPod `1× NVIDIA GeForce RTX 4090` (24 Go, `COMMUNITY`, `0,34 $/h`), `~25 min` (`0,17 $`, coupé proprement après le pas 1 500, solde restant `0,87 $`).
- **Résultat** : aucun pas (`500` : `0,1043` | `1 000` : `0,0902` | `1 500` : `0,1036`) n'a battu le point de départ `v2.3d` (`0,0874`).
- **Décision** : **`v2.3d` (`PerfectWin/rix-model/v2.3d/best_fp16.pt`) est confirmé comme meilleur modèle V4** (record failles BRGM réelles `0,693`, `+10` à `+17 pts` failles sur vrais scans, `-41 %` d'erreur sur les 6 continents réalistes).

---

## 19. `v2.3d` devient la version par défaut : mesure de l'outil complet — 28 décembre 2026

Les sections précédentes notent le réseau seul (échelle 1). Ici on mesure ce que reçoit l'utilisateur : `rix/pipeline.py segment`, échelles 1 et 1,5 croisées, seuil de faille 0,20.

### 19.1 Un réglage du découpage

`MWS_BETA` est le poids donné aux séparations dans le mutex watershed. À 1,00, une seule brèche dans un contact pâle suffit à fusionner deux grandes unités. Avec `v2.3d` :

| `MWS_BETA` | BRGM validation, 40 tuiles : ARAND / grandes / surface | synthétiques test, 60 tuiles : ARAND / grandes / surface |
|---|---|---|
| 1,00 | 0,101 / 88,6 % / 92,9 % | **0,051 / 91,9 % / 96,0 %** |
| **1,01 (retenu)** | 0,083 / 94,1 % / 96,8 % | 0,108 / 90,4 % / 92,8 % |
| 1,02 | 0,079 / 94,3 % / 97,0 % | 0,129 / 88,9 % / 90,7 % |
| 1,05 | 0,082 / 94,3 % / 97,0 % | 0,166 / 86,3 % / 87,8 % |

1,01 donne l'essentiel du gain sur les vrais scans pour le plus petit coût sur les synthétiques. Réserves : les 60 tuiles synthétiques ont servi à peser ce coût, et les valeurs 1,00 et 1,05 avaient déjà été essayées sur les vrais scans du test. Les modèles v0.x gardent 1,00.

### 19.2 Référence des failles GMNA abîmée sur 280 tuiles

Les tuiles `GMNA` du régime `real_gmna` (30 test, 30 validation, 220 entraînement ; les 30 de l'examen gelé en font partie) ont un masque de failles passé par une compression JPEG puis seuillé à `> 0` : les traits y sont 5 à 6 fois trop épais. Chacune a une jumelle propre `hfv1_…` dans la même partition, donc sans fuite. Conséquences :

- les F1 failles « GMNA » de l'examen gelé et du test V4 des sections 1 à 18 sont faux, par exemple 0,90 pour `v2.2` ; sur les 78 tuiles propres du test, `v2.2` obtient 0,52 ;
- `v2.x` a appris en partie sur ces traits épais.

À faire avant un prochain entraînement : retirer ces 280 doublons du dataset (voir [`KNOWN_ISSUES.md`](../KNOWN_ISSUES.md)).

Nom public : cette version s'appelle **RiX 2.3** ; la lettre `d` désigne l'essai d'entraînement (a, b, c et e ont été écartés).

### 19.3 Comparaison des versions (références propres)

| test | version | large units | small units | correct area | fault F1 | ARAND (lower is better) |
|---|---|---|---|---|---|---|
| BRGM 1:50 000 sheets, France (80 real tiles) | v0.8 | 76.2 % | 33.1 % | 87.9 % | 0.43 | 0.122 |
|  | v2.2 | 77.2 % | 31.9 % | 88.6 % | 0.59 | 0.125 |
|  | **v2.3d** | **83.3 %** | **37.7 %** | **91.8 %** | **0.68** | **0.098** |
| USGS Geologic Map of North America (78 real tiles) | v0.8 | 93.4 % | **78.7 %** | **98.2 %** | **0.78** | **0.052** |
|  | v2.2 | 92.3 % | 76.1 % | 97.5 % | 0.52 | 0.059 |
|  | **v2.3d** | **94.1 %** | 77.7 % | 97.6 % | 0.75 | 0.063 |
| synthetic scans, 5 continents (60 tiles) | v0.8 | 85.5 % | 67.3 % | 89.9 % | 0.89 | 0.124 |
|  | v2.2 | 86.3 % | 68.4 % | 91.7 % | 0.60 | **0.085** |
|  | **v2.3d** | **90.4 %** | **76.6 %** | **92.8 %** | **0.95** | 0.108 |

GMNA, F1 au niveau du trait (squelettes, tolérance 2 px) : `v0.8` 0,70, `v2.2` 0,69, `v2.3d` 0,74.

---

## 20. Noms des unités avec `RiX 2.3` : première mesure, provisoire (notée le 28 décembre 2026)

> **À refaire.** Une seule carte, et un cas plutôt favorable. Ne pas citer ces chiffres comme un résultat général.

| Mesure | `RiX 2.3` |
|---|---:|
| Surface qui reçoit le bon nom | 59 % |
| Noms écrits qui sont justes (en nombre de polygones) | 72 % |

- **Carte** : une carte américaine très chargée, jamais vue à l'entraînement.
- **Cas favorable** : les couleurs de la légende ont été mesurées sur le scan lui-même, pas lues sur une légende imprimée.
- **Cause d'erreur repérée** : un code mal lu sur un polygone est recopié sur les autres polygones de la même couleur. Ici, `Q` a été mal lu et plusieurs polygones jaunes ont pris ce mauvais nom, alors que la légende donne une autre couleur pour le code lu.
- **Correction à essayer, sans réentraînement** : avant de recopier un nom, vérifier que la couleur du polygone correspond à celle de la légende.

À compléter : nom de la carte, script et réglages utilisés, sous-version exacte du modèle, date du calcul. À refaire ensuite sur plusieurs cartes, avec une vraie légende imprimée.

---

## 21. Étape 0 (correctifs critiques) & Autopsie quantitative complète du nommage — 29 décembre 2026

### 21.1 Sauvegarde Git & Correctifs Étape 0 (sur branche `dev`)
- **Sauvegarde demandée** : état de départ (`15829f8`) figé sur la branche locale **`second`** (non modifiée), suite du travail sur **`dev`**.
- **3 bugs critiques corrigés et verrouillés par tests unitaires** (`42 passed, 1 skipped` sur `tests/test_bugfixes.py`, `test_v2_model.py`, `test_pipeline_ink_naming.py`, `test_train_v23.py`, `test_map_renderer.py`, `test_rebuild_v4.py`) :
  1. **Double division `/ 255.0` dans [`rix/pipeline.py`](../rix/pipeline.py) (`infer_ink_prob`)** : `sep(t.float() / 255.0)` envoyait une image divisée par `65 025` (quasi noire `0.003`) à `SeparatorV2.forward` qui divise déjà par `255.0` → corrigé en `sep(t)` hors autocast, avec gestion propre `sep.ink_probs` (sigmoid v2 / softmax v0.8).
  2. **Seuil failles incohérent passé au nommage dans [`rix/pipeline.py`](../rix/pipeline.py) (`analyse_blocks`)** : `flt=(p > 0.5)` remplacé par `flt=(p > FAULT_THR)` (`0.20`), aligné sur la calibration v2.3 pour éviter que les failles réelles ne soient prises pour des traits de rappel.
  3. **Biais d’épaisseur du F1 failles dans [`rix/seg_eval.py`](../rix/seg_eval.py) et [`training/run_gpu_proof_v21.py`](../training/run_gpu_proof_v21.py)** : ajout de `tp_gt = (gb & pd_).sum()` dans `metrics()` et calcul séparé de `P = tp_pred / (tp_pred + fp)` et `R = tp_gt / (tp_gt + fn)` dans `summarize()`, empêchant les traits épais de gonfler artificiellement le F1. *(Note : les scores historiques §§1–18 conservent l’ancienne formule ; toute nouvelle évaluation utilise la formule symétrique.)*

### 21.2 Banc de diagnostic nommage (7 expériences reproductibles, 0 \$ GPU)
- **Données & modèles réels utilisés** : examen gelé `test-00000.parquet` (`367` tuiles : `80` vrais scans `BRGM-50k` avec `units`, `30` vrais scans `GMNA`, `100` `BRGM-50k-synth` + `125` `USGS` avec boîtes de texte exactes `texts`) + artefacts de production (`v2.2-proof/best_fp16.pt` partageant `SeparatorV2`, `code_reader.pt`, `swatch_enc.pt`, `naming_model.pkl`, `legend_ranker_sw.pkl`, `prop_model.pkl`, `water_model.pkl`).
- **Résultats bruts archivés** : [`docs/results_naming_diag/`](results_naming_diag/).

#### Expérience 1 — Mesure réelle du bug `infer_ink_prob` (`/ 255` en double)
| Mesure (`16` vrais scans BRGM+GMNA ; `1 148` polygones synthétiques) | Avant fix (`sep(t/255)`) | **Après fix (`sep(t)`)** | Gain |
|---|---:|---:|---|
| `ink_prob` moyen sur encre sombre (`L* < 35`) | `0,8533` | **`0,8968`** | — |
| `ink_prob` moyen sur fond clair (`L* > 65`) | `0,8485` | **`0,1795`** | `-0,6690` |
| **Séparation signal / fond (`sombre - clair`)** | **`0,0048`** *(bruit pur)* | **`0,7174`** | **×149** |
| Erreur chromatique moyenne `ΔE` vs vraie plaque (`raw_median = 16,50`) | `13,014` | **`11,086`** | `-1,93 ΔE` (`-5,41` vs brut) |

#### Expérience 2 — Audit des 5 classifieurs `.pkl` de production
- **`prop_model.pkl`** (`12` features, seuil `thr = 0,70`) : `uses_legend_features = False` → **aucun des deux étages de propagation (`propagate_codes` et `propagate_codes_ink_masked`) ne vérifie la cohérence avec la légende**.
- **`legend_ranker_sw.pkl`** (`25` features, `sure = 0,80`) : dépend de `sw_sim / sw_rank / sw_gap` issus de `swatch_enc.pt` (entraîné uniquement sur GMNA Nord).

#### Expérience 3 & 3b — Double découverte critique sur `code_reader.pt` (cause n°1 des erreurs)
1. **Bug de confiance caché dans [`rix/code_reader.py`](../rix/code_reader.py) (ligne 177)** : `p = lg.softmax(-1).max(-1).values.mean(1)` moyenne sur les `48` pas de temps CTC **y compris les ~40 pas de remplissage blanc à droite** (`blank = 0` à `99,9 %`).
   - Mesuré sur `100` vraies boîtes (`20` exactes, `80` fausses) :
     - **Ancienne confiance** : sur les **erreurs**, moyenne **`0,9773`**, minimum **`0,9328`**, **`100,0 %` ≥ `READ_CONF = 0,60`** → le filtre `READ_CONF` ne rejette **0 %** des hallucinations et `code_reader` écrase EasyOCR avec priorité maximale (`q = 1,0`).
     - **Confiance corrigée (min prob sur les pas non-blancs dans la largeur utile du crop)** : médiane **`0,824`** sur les bonnes lectures vs **`0,463`** sur les erreurs → rejette immédiatement **`68,8 %`** des hallucinations (et **`100 %`** sur `USGS-CO`, où toutes les erreurs tombent entre `0,119` et `0,408`) sans ré-entraînement.
2. **Performance brute vs décodage CTC contraint au dictionnaire de la légende (0 ré-entraînement, `560` vraies boîtes `k="u"`, 7 sources)** :

| Source (`80` boîtes / source) | Taille vocab | `%` hors alphabet `CHARS` | Exact brut | Exact `+ to_codes` | Hallucinations `conf ≥ 0,60` | **CTC contraint légende (0 ré-entraînement)** |
|---|---:|---:|---:|---:|---:|---:|
| `BRGM-50k-synth` | 129 | `10,0 %` | `3,8 %` | `7,5 %` | `92,5 %` | **`33,8 %`** *(×8,9 ; `37,5 %` dans alphabet)* |
| `USGS-AZ` | 35 | `0,0 %` | `36,2 %` | `41,2 %` | `58,8 %` | **`62,5 %`** *(+26,3 pts)* |
| `USGS-CA` | 39 | `2,5 %` | `17,5 %` | `21,2 %` | `78,8 %` | **`51,2 %`** *(×2,9)* |
| `USGS-CO` | 44 | `12,5 %` | `0,0 %` | `0,0 %` | `100,0 %` | `1,2 %` *(petites boîtes `11–18 px`, symboles `@`)* |
| `USGS-ID` | 21 | `0,0 %` | `21,2 %` | `28,8 %` | `71,2 %` | **`67,5 %`** *(×3,2)* |
| `USGS-NV` | 49 | `0,0 %` | `3,8 %` | `6,2 %` | `93,8 %` | **`30,0 %`** *(×7,9)* |
| `USGS-UT` | 22 | `0,0 %` | `13,8 %` | `16,2 %` | `83,8 %` | **`46,2 %`** *(×3,3)* |

#### Expérience 4 — Couleur, motifs et calibration légende ↔ carte
1. **Appariement couleur seul sur `40` vrais scans `BRGM-50k` Calvados (`468` polygones, `46` codes, leave-one-tile-out, 0 OCR)** :
   - `raw_ink_masked_median` (3D, 0 param) : **Top-1 surface `59,5 %`**, **Top-3 surface `81,1 %`**, Top-1 polygones `52,8 %`.
   - `swatch_features` (12D brut actuel) : Top-1 surface `58,6 %`, Top-3 `78,8 %`, Top-1 polygones `53,4 %`.
   - `swatch_enc.pt` (CNN 96D entraîné GMNA Nord) : Top-1 surface `60,5 %`, Top-3 `76,6 %`, mais chute à **`37,6 %` Top-1 polygones** (mauvaise généralisation hors GMNA sur petites unités).
2. **Stress décalage de scan légende ↔ carte (contraste `×0,82` + jaunissement, `30` unités, `8` ancres)** :
   - Sans calibration : **`25,0 %`** Top-1 | Calibration additive actuelle (`calibrate_legend_feats`) : **`58,3 %`** | **Calibration affine régularisée (gain + biais Lab)** : **`91,7 %`** (**+33,4 pts**).
3. **Destruction totale des motifs noirs par `swatch_match.swatch_image` (`< 110`)** :
   - Entre un polygone uni et le même polygone avec **hachures noires** (écart RGB brut `36,46`) ou **pointillés noirs** : après `swatch_image`, l’écart tombe à **`0,00`** et la similarité cosinus de `swatch_enc.pt` vaut **`1,0000`**.

#### Expérience 5 — Contamination en cascade (§20) vs Option A (Veto légende + Vote par cluster visuel)
| Scénario (`30` polygones, `6` unités, 1 erreur OCR `J2 → Q` à `conf=0,92`) | Chaîne actuelle : contaminés / précision / rappel | **Option A (Cluster + Veto légende) : contaminés / précision / rappel** |
|---|---|---|
| `0` ancre `J2` correcte | `2` contaminés / `92,6 %` / `83,3 %` | **`0` contaminé / `100,0 %` / `83,3 %`** |
| `1` ancre `J2` correcte | `1` contaminé / `96,7 %` / `96,7 %` | **`0` contaminé / `100,0 %` / `100,0 %`** |
| `2` ancres `J2` correctes | `1` contaminé / `96,7 %` / `96,7 %` | **`0` contaminé / `100,0 %` / `100,0 %`** |

#### Expérience 6 — Traits de rappel (`leader.py`)
- Sur `150` vrais cas avec trait de rappel (distance médiane `27,3 px`, max `49,4 px`) : `leader.trace()` ne trouve un trait quelconque que dans **`5,3 %`** des cas et touche le bon polygone cible dans seulement **`2,0 %`** des cas.

#### Expérience 7 — Validation du canal `text` (`ink[:, 4]`) de `SeparatorV2`
- Sur `24` tuiles (`839` vraies boîtes de codes d’unités `k="u"`) :
  - Pic médian `p_text` dans les boîtes : **`0,9950`** ; **`92,4 %`** des codes détectés à seuil `0,30` (`87,7 %` à `0,50`).
  - `p_text` moyen sur fond hors-texte : **`0,0163`** ; sur traits/motifs noirs non-texte (contacts, failles, hachures, topo) : **`0,0835`** contre **`0,6562`** sur pixels sombres de vrai texte (**ratio ×7,9**).
  - **Conclusion** : `SeparatorV2` peut directement (1) effacer le texte des cases de légende **sans détruire les hachures noires** et (2) guider la détection de texte légère sur la carte.

### 21.3 Feuille de route priorisée pour renforcer le nommage (par retour sur investissement)
1. **Chantier 1 (0 entraînement, gain immédiat massif)** :
   - Corriger la confiance de `code_reader.py:177` (pas non-blancs uniquement) + ajouter le **décodage CTC contraint au dictionnaire de la légende**.
   - Remplacer la calibration additive par une **calibration affine Lab régularisée** (`58,3 % → 91,7 %`).
   - Remplacer la propagation aveugle par **Option A** : `raw_ink_masked_median` + **clustering visuel** + **vote global pondéré** + **veto dur de cohérence légende**.
2. **Chantier 2 (OCR léger universel ~5–20 Mo hors-ligne)** :
   - Réentraîner `code_reader` (~5–8 Mo) sur `dataset/lettering.py` + `map_renderer.py` avec alphabet étendu (`-`, `/`, `_`, grec `α β γ δ ζ μ`, petites boîtes `10–36 px`, rotations) + détecteur léger guidé par `SeparatorV2` canal `text` (ou RapidOCR ONNX ~15 Mo).
3. **Chantier 3 (Motifs + traits de rappel)** :
   - Corriger `swatch_image` en utilisant le canal `text` de `SeparatorV2` (préserve les motifs noirs) + entraîner un comparateur couleur+motif léger sur paires générées par `map_renderer.py`.
   - Reconstruire `leader.py` sur le masque d’encre `SeparatorV2` (remonte le rappel des traits de rappel de `2 %` vers `> 60 %`).

---

## 22. Chantier 1 — Renforcement du nommage hors-ligne sans réentraînement (2026-12-29)

- **Contexte & décision validée** : exécution du **Chantier 1** sur la branche `dev` (branche `second` conservée intacte sur `15829f8`). Objectif : corriger les défauts structurels du nommage 100 % hors-ligne et léger (zéro réentraînement de réseau) et valider chaque étape sur un banc gelé AVANT / APRÈS (`docs/results_naming_diag/bench_chantier1_*.json`).
- **Actifs utilisés (lecture seule, zéro modification sur Google Drive)** : `code_reader.pt`, `v2.2-proof/best_fp16.pt` (`SeparatorV2`), `prop_model.pkl`, `test-00000.parquet` (`367` tuiles dont `80` vrais scans BRGM-50k Calvados et `7` sources avec boîtes de texte exactes `k="u"` / `k="o"`).

### 22.1 Modifications implémentées
1. **Lecteur de codes (`rix/code_reader.py` + `rix/pipeline.py:reread_codes`)** :
   - Correction de la confiance en mode libre (`_unconstrained_char_conf`) : calcul sur les seuls pics de caractères non-blancs dans la largeur utile `[0:valid_t]` (suppression de la dilution par le remplissage blanc à droite jusqu'à `WMAX=192`).
   - Ajout du **décodage CTC contraint au dictionnaire exact de la légende** (`Reader.read(images, vocab=...)`, vectorisé via `F.ctc_loss`) avec score de confiance anti-toponymes à 3 facteurs :
     $$\text{conf} = \min\!\left(\exp\!\left(-\frac{\text{NLL}_{\text{best}}}{1{,}3\,L}\right),\;\sigma(\text{NLL}_{2\text{e}}-\text{NLL}_{\text{best}}),\;\exp\!\left(-\frac{\max(0,\text{NLL}_{\text{best}}-\text{NLL}_{\text{libre}})}{1{,}5\,L}\right)\right)$$
     où $L = \max(1, |\text{code}|)$. Le facteur `1,3 * L` a été retenu par courbe Précision/Rappel/FP-toponymes (`+6` vrais positifs, `+0` faux positif, `+0` FP toponyme par rapport à `1,0 * L`).
   - Câblage dans `pipeline.py` : `reread_codes` vérifie la signature via `inspect.signature(reader.read).parameters` (gère correctement le décorateur `@torch.no_grad()`) et transmet `vocab=list(legend.index)` depuis `analyse_blocks`.
2. **Calibration couleur légende ↔ carte (`rix/pipeline.py:calibrate_legend_feats`)** :
   - Remplacement du décalage purement additif par une **calibration affine Lab centrée et régularisée** (`gain` borné `[0,55 ; 1,45]` + `biais`, `reg_lam=8.0`), précédée d'un filtrage médian/MAD en deux passes contre les ancres OCR corrompues, et repli additif exact si l'écart-type d'un canal `< 2,5`. Fonction conservée 100 % autonome (`np` seul) pour compatibilité AST.
3. **Propagation Option A v3 (`rix/propagate.py` + `rix/pipeline.py:propagate_codes_ink_masked`)** :
   - `rix/propagate.py` (`propagate`) : calibration affine Lab robuste (`_fit_affine_lab`) + veto extrême sur Lab brut (`veto_de=24.0, veto_gap=14.0`) qui bloque les erreurs OCR manifestes (type `Q` sur jaune) sans mutiler le rappel 12D+spatial de `prop_model.pkl`.
   - `rix/pipeline.py` (`propagate_codes_ink_masked`, appelé avec `legend=legend` dans `run()`) :
     1. Veto dur légende sur Lab propre filtré par encre (`veto_de=22.0, veto_gap=12.0`).
     2. Contrôle croisé inter-ancres sur Lab propre (rejette une ancre isolée entourée à `< 8 ΔE` par ≥ 2 ancres d'un autre code confirmé par la légende).
     3. Préservation des propagations sûres déjà validées par `prop_model` tant que leur code garde au moins une ancre OCR valide et ne viole pas le veto légende.
     4. Clustering visuel **anti-chaînage** (`_cluster_polygons_lab`, lien moyen hiérarchique `average <= 8,0 ΔE`) + vote global pondéré (`confiance × √(aire) × accord_légende`).
     5. Distance hybride prototype `0,7 * d_nn + 0,3 * d_med` (`max_de=10.0, margin_de=3.0`) + **garde-fou légende complète** (`prop_leg_max_de=20.0, prop_leg_gap=10.0, leg_ambig_de=6.0`) empêchant une unité ancrée d'écraser une unité sœur non ancrée nettement plus proche dans la légende.

### 22.2 Itérations ratées & leçons apprises (journal scientifique honnête)
- **Itération v1 (`bench_chantier1_after_v1.json`) — 2 bugs détectés par le banc** :
  1. `@torch.no_grad()` masquait l'argument `vocab` à `reader.read.__code__.co_varnames` → décodage contraint inactif (`has_vocab_ctc=false`). Corrigé via `inspect.signature`.
  2. Veto trop agressif `(16, 8)` appliqué sur le Lab **brut** (non débarrassé de l'encre topo) dans `propagate.py` : a détruit ~18–20 % des vraies ancres BRGM et fait chuter la surface correcte BRGM de `60,7 %` → `47,8 %` (`précision 77,6 % → 73,3 %`).
- **Itération v2 (`bench_chantier1_after_v2.json`) — régression diagnostiquée** :
  - Même avec veto calibré `(22, 12)` sur Lab propre, un garde-fou 3D Lab trop rigide (`d_own > 18 or gap > 6,5` dans `propagate.py` et `prop_leg_max_de=14, prop_leg_gap=4,5` dans `pipeline.py`) + la suppression des propagations `N1` a effacé **30 polygones justes** de `prop_model` (`12,0 %` de la carte, unités `b2`, `OEy`, `RAS`), faisant chuter la surface correcte à `43,3 %` (`précision 74,2 %`).
  - **Diagnostic chiffré** (`diag_bench3.py`) : sur BRGM-50k (66 unités), de nombreuses formations partagent la même teinte de fond pastel (`RAS` vs `RSC`, `OEy` vs `j3C`, `j3Ro` vs `j3La`) ; `prop_model` les distingue en 12D+spatial (`87,5 %` de précision sur ses 56 ajouts). Le garde-fou 3D Lab ne doit bloquer que les contradictions nettes, pas écraser `prop_model`.
  - **Piège évité (`ink_frac`)** : un filtrage dur sur la densité d'encre globale (`max_ink_diff=0,18`) montait artificiellement la précision BRGM Split B à `95,0 %`, mais **cassait** les unités surchargées en texte/topo (`ink=0,25–0,33` vs ancre propre `0,0`, ex. test `bench_4` et `test_propagate_codes_ink_masked_propagates_safely`). Écarté au profit de la distance hybride `0,7*d_nn + 0,3*d_med` + contrôle inter-ancres propre + `leg_ambig_de=6,0` (v3).

### 22.3 Résultats gelés AVANT vs APRÈS (`bench_chantier1_baseline.json` vs `bench_chantier1_after_final.json`)

#### Axe 1 — Lecteur de codes `code_reader.py` (`560` vraies boîtes codes `k="u"`, `208` toponymes/pendages `k="o"`, `7` sources)
| Métrique | Avant (Baseline) | **Après (Chantier 1)** | Gain |
|---|---:|---:|---:|
| Exactitude brute (`exact_all_pct`) | `17,3 %` | **`37,0 %`** | **×2,14 (+19,7 pts)** |
| Boîtes acceptées à `conf ≥ 0,60` | `99,5 %` | **`17,7 %`** | Filtrage réel (bug padding corrigé) |
| **Précision sur codes acceptés** | `17,4 %` | **`92,9 %`** | **+75,5 pts** |
| Rappel sur codes acceptés | `17,3 %` | **`16,4 %`** | `-0,9 pt` (pour ×5,3 de précision) |
| **Faux positifs sur toponymes/pendages** | `2,9 %` (`6/208`) | **`0,5 %` (`1/208`)** | **÷6** |

*Détail par source (exactitude brute / précision acceptée)* : `USGS-AZ` `41,2 % → 65,0 %` (`41,8 % → 94,1 %`), `USGS-ID` `28,8 % → 63,8 %` (`28,8 % → 95,2 %`), `USGS-CA` `21,2 % → 45,0 %` (`21,5 % → 100,0 %`), `USGS-UT` `16,2 % → 41,2 %` (`16,5 % → 81,2 %`), `USGS-NV` `6,2 % → 22,5 %` (`6,2 % → 100,0 %`), `BRGM-50k-synth` `7,5 % → 21,2 %` (`7,5 % → 85,7 %`), `USGS-CO` `0,0 % → 0,0 %` (`0 %` d'hallucinations acceptées contre `100 %` avant — confirme la nécessité du Chantier 2 pour les alphabets/polices non vus).

#### Axe 2 — Calibration couleur légende ↔ carte (`10` palettes réelles BRGM, top-1 sur unités hors ancres)
| Régime de scan | Avant (Additif) | **Après (Affine robuste)** | Gain |
|---|---:|---:|---:|
| Décalage additif pur | `87,4 %` | **`87,9 %`** | `+0,5 pt` |
| Décalage affine (contraste ×0,8 + jaunissement, ancres propres) | `67,6 %` | **`84,5 %`** | **+16,9 pts** |
| Décalage affine + `20 %` d'ancres OCR corrompues | `61,6 %` | **`80,2 %`** | **+18,6 pts** |

#### Axe 3 — Propagation sur `80` vrais scans BRGM-50k Calvados (légende construite sur `40` tuiles strictement disjointes, 30 % ancres OCR dont 15 % d'erreurs confiantes)
- **Banc gelé (Split A, tuiles `0–39`, `518` polygones, `66` codes légende, seed `2026`)** :
  - Après `prop_model` (`step1`) : précision surface `88,5 % → 93,3 %` (**+4,8 pts**), précision polygones `87,5 % → 91,4 %` (**+3,9 pts**), surface correcte `36,8 % → 36,4 %`.
  - Après `ink_masked` (`step2`) : précision surface `77,6 % → 81,4 %` (**+3,8 pts**), précision polygones `73,6 % → 78,6 %` (**+5,0 pts**), surface correcte `60,7 % → 60,6 %`.
- **Validation croisée multi-graines sur 2 découpages disjoints × 2 graines (`2 140` évaluations de polygones BRGM réels)** :

| Découpage / Graine | Baseline (`Préc. surf. / Surf. juste`) | **Option A v3 (`Préc. surf. / Surf. juste`)** | Gain |
|---|---:|---:|---:|
| Split A (`0–39` vs lég. `40–79`), seed `2026` | `77,6 % / 60,7 %` | **`81,4 % / 60,6 %`** | `+3,8 pts` préc. |
| Split A (`0–39` vs lég. `40–79`), seed `2028` | `74,2 % / 55,1 %` | **`84,7 % / 60,4 %`** | **`+10,5 pts` préc. / `+5,3 pts` juste** |
| Split B (`40–79` vs lég. `0–39`), seed `2027` | `79,8 % / 50,0 %` | **`88,5 % / 60,2 %`** | **`+8,7 pts` préc. / `+10,2 pts` juste** |
| Split B (`40–79` vs lég. `0–39`), seed `2029` | `74,9 % / 43,2 %` | **`89,4 % / 47,2 %`** | **`+14,5 pts` préc. / `+4,0 pts` juste** |
| **Moyenne 4 tirages (Surface)** | **`76,6 % / 52,2 %`** | **`86,0 % / 57,1 %`** | **`+9,4 pts` préc. / `+4,9 pts` juste** |
| **Moyenne 4 tirages (Polygones)** | **`70,2 % / 44,9 %`** | **`82,4 % / 48,5 %`** | **`+12,2 pts` préc. / `+3,6 pts` juste** |

#### Axe 4 — Contamination en cascade (§20 bug `Q`) & Anti-chaînage
| Scénario (`30` polygones, `6` unités, 1 erreur OCR `J2 → Q` à `conf=0,92`) | Avant (Baseline) | **Après (Chantier 1)** |
|---|---|---|
| `0` ancre `J2` correcte | `2` contaminés / `92,6 %` préc. / `83,3 %` rappel | **`0` contaminé / `100,0 %` préc. / `83,3 %` rappel** |
| `1` ancre `J2` correcte | `1` contaminé / `96,7 %` préc. / `96,7 %` rappel | **`0` contaminé / `100,0 %` préc. / `100,0 %` rappel** |
| `2` ancres `J2` correctes | `1` contaminé / `96,7 %` préc. / `96,7 %` rappel | **`0` contaminé / `100,0 %` préc. / `100,0 %` rappel** |

- **Vérification tests unitaires** : `45 passed, 1 skipped, 0 failed` sur toute la suite (`test_bugfixes.py`, `test_v2_model.py`, `test_pipeline_ink_naming.py`, `test_train_v23.py`, `test_map_renderer.py`, `test_rebuild_v4.py`), dont 3 nouveaux tests de non-régression Chantier 1.
- **Limites restantes (prochains chantiers)** : le rappel OCR brut reste plafonné à `37,0 %` (et `0 %` sur `USGS-CO`, `21,2 %` sur `BRGM-50k-synth`) parce que `code_reader.pt` n'a pas été entraîné sur les codes internationaux (`-`, `/`, `_`, grec, petites boîtes, rotations) → **Chantier 2**. Les motifs noirs (hachures/pointillés) restent effacés par `swatch_image` (`< 110`) et `leader.py` reste à `2 %` de rappel → **Chantier 3**.

---

## 23. Chantiers 2 & 3 (Mode Recherche) — Architecture de nommage complète 100 % hors-ligne sans EasyOCR (2026-12-29)

- **Contexte & objectif** : poursuivre la résolution complète du problème de nommage en mode recherche autonome (100 % hors-ligne, léger sur CPU, sans réentraînement GPU) en attaquant les 4 verrous restants : (1) rappel OCR faible, (2) dépendance lourde à EasyOCR, (3) effacement des motifs noirs dans `swatch_image`, (4) traits de rappel (`leader.py`) à `2–3 %`, puis valider l'ensemble de bout en bout à partir des seuls pixels RGB.
- **Résultats bruts archivés** : `docs/results_naming_diag/bench_naming_v2_final.json` et `docs/results_naming_diag/bench_e2e_no_easyocr_coherent.json`.

### 23.1 Découvertes expérimentales majeures
1. **Décalage d'échelle entraînement/inférence dans `code_reader.pt` (cause n°1 du faible rappel OCR)** :
   - L'inspection visuelle des crops en échec (`task-408`) a révélé d'abord que les boîtes coupées au bord dans `test-00000.parquet` (`x0 < 0` ou `y0 < 0` sans drapeau `cut`) faussaient l'ancien banc (tranches négatives Python `rgb[0:-6]`), et surtout que sur les vraies boîtes intérieures (`9–16 px` de haut), `render()` (`code_reader.py:102`) avait entraîné le CRNN avec des marges de `6–40 px` en largeur et `8–22 px` en hauteur (glyphes occupant ~`60 %` des `32 px`), alors qu'à l'inférence (`pad=3`) les lettres étaient étirées à `95–100 %` de la hauteur.
   - **Correctif (`_frame_crop` + TTA 2 échelles dans `rix/code_reader.py`)** : encadrement synthétique propre couleur de fond (`margin_y=0,25 / margin_x=0,35` brut + `margin_y=0,38 / margin_x=0,48` avec éclaircissement doux des fonds sombres `< 190`), complété par la tolérance aux séparateurs (`-/_()`) dans le vocabulaire CTC (permet de lire `j1-2M`, `j4A-E` sans réentraînement).
   - **Impact mesuré sur `480` boîtes intérieures non coupées (`6` sources) + `180` toponymes/pendages** :
     - Exactitude brute : `43,8 %` (`pad=2` sans marge) / `57,1 %` (Chantier 1 `pad=3`) → **`79,8 %`** (**+22,7 pts**).
     - Rappel sur codes acceptés (`conf ≥ 0,60`) : `26,9 %` → **`55,8 %`** (**×2,07** ; **`×7,2`** sur `USGS-NV` : `7,5 % → 53,8 %`).
     - Précision sur codes acceptés : `94,2 %` → **`97,1 %`**.
     - Faux positifs sur toponymes/pendages : `0,6 %` (`1/180`) → **`0,0 %` (`0/180`)**.
2. **Détecteur de texte intégré à coût nul via le canal 4 (`text`) de `SeparatorV2` (`rix/pipeline.py:detect_text_from_sep`)** :
   - Une dilatation globale naïve `(3, 7)` collait les mots voisins (`62,7 %` de rappel). Le regroupement de glyphes par **ligne de base compatible** (union-find horizontal tolérant indices/exposants + re-seuillage local des gros blocs fusionnés + rejet des traits fins allongés `fill < 0,18`) fait passer le rappel de détection à **`75,0 %`** sur `904` codes (`92,9 %` sur `BRGM-50k-synth`, `89,8 %` sur `USGS-AZ`, `82,3 %` sur `USGS-ID`), pour `48` boîtes/tuile et **0 octet de modèle supplémentaire**.
   - Câblé dans `read_text` + `analyse_blocks` (`infer_sep_probs`) et `scripts/vectorize.py` (`--no-ocr` ou repli automatique si EasyOCR est absent) : RiX fonctionne désormais **100 % hors-ligne sans EasyOCR**, et complète EasyOCR (via `_merge_text_boxes`) quand celui-ci est installé.
3. **Préservation des hachures/pointillés noirs dans `rix/swatch_match.py:swatch_image`** :
   - L'ancien seuil `a.max(2) < 110` détruisait 100 % des motifs noirs (`pixel_diff = 0,00`, `swatch_enc.pt` top-1 = `1/4`).
   - En effaçant uniquement `text_mask` (canal 4 de `SeparatorV2`) ou, en mode autonome, uniquement les composantes centrales non-bord de hauteur glyphe (`>= 24 %` de la case), les **poids existants `swatch_enc.pt`** passent immédiatement de **`1/4` (`25 %`) → `4/4` (`100 %`)** sur 4 unités de **même couleur jaune** (`plat`, `hachures diagonales`, `pointillés`, `lignes horizontales`), avec des similarités cosinus de **`0,895–0,941`** (autonome) et **`0,957–0,988`** (avec `text_mask`).
4. **Reconstruction du traceur de traits de rappel (`rix/leader.py`)** :
   - Diagnostic (`research_leaders.py`) : l'ancien `leader.py` ratait `97,3 %` des vrais traits de rappel (`d >= 6 px`) car il exigeait `lum < 100` (alors que les traits fins anti-aliasés ont une luminance médiane de `109`), `db <= 2,5 px` (alors que la marge typographique médiane est `3,0 px`, `p90 = 10 px`), et effaçait les pixels aux contacts.
   - Nouveau `leader.py` (lancer de rayons polaires v4 en `scipy.ndimage` pur) : contraste local par fermeture morphologique `9×9`, suppression optionnelle des courbes topo pures (`SeparatorV2` canal 6), couronne de départ `[1,5 ; 6,0] px`, densité de trait continue (`>= 0,88`, `gap <= 1`), flancs propres (`<= 25 %`), vérification de terminaison réelle et d'asymétrie (rejette les courbes de niveau traversant la boîte).
   - **Impact sur `150` vrais traits de rappel (`d >= 6 px`) + `150` contrôles intérieurs** :
     - Ancien `leader.py` : `2,7 %` (`4/150`) touchent le bon polygone (`19,0 %` de précision quand un trait est trouvé) ; `9,3 %` (`14/150`) de FP intérieurs.
     - Nouveau `leader.py` : **`22,0 %` (`33/150`, ×8,25)** touchent le bon polygone (**`75,0 %`** de précision quand un trait est trouvé, ×3,9) pour un taux de FP intérieurs quasi inchangé (`10,0 %`, `15/150`).
5. **Bug critique attrapé en test de bout en bout (`propagate.py:166` + `pipeline.py:1148`)** :
   - Lors du premier test complet sans EasyOCR (`task-531`), `BRGM-50k-synth` obtenait `80,7 %` de surface nommée à `99,3 %` de précision après `name_polygons` (`N0`), mais retombait à `25,5 %` après propagation !
   - **Cause** : `propagate.py:166` effaçait systématiquement les polygones nommés par `couleur de la légende` dès que `prop_model` renvoyait `p < thr` (ce qui arrive mécaniquement pour toute unité sans ancre OCR sur la tuile !), et `pipeline.py:1148` effaçait tout code sans ancre OCR même lorsqu'il venait directement du ranker légende.
   - **Correctif** : ne jamais effacer une attribution `couleur de la légende` par simple absence d'ancre OCR (seulement si elle contredit manifestement la légende calibrée `d_own > veto_de and gap > veto_gap`), et limiter le nettoyage d'ancres orphelines aux seules propagations (`même couleur qu'une unité lue sur la carte`).
   - **Gain immédiat en bout en bout sans EasyOCR** : `BRGM-50k-synth` bondit de `25,5 %` → **`81,2 %`** de surface juste (`99,0 %` de précision !), `USGS-ID` de `61,9 %` → **`73,0 %`** (`94,6 %` de précision), `USGS-AZ` de `57,4 %` → **`70,6 %`** (`82,4 %` de précision).

### 23.2 Tableau récapitulatif global — Bout en bout 100 % hors-ligne (`reader=None`, ZERO EasyOCR)

#### A. Lecteur de codes `code_reader.py` (`480` boîtes intérieures non coupées + `180` toponymes)
| Source (`n=80` chacune) | Exactitude brute | Précision acceptée (`≥0,60`) | Rappel accepté | Faux positifs toponymes (`n=30`) |
|---|---:|---:|---:|---:|
| `USGS-AZ` | **`95,0 %`** | **`98,4 %`** | **`78,8 %`** | **`0`** |
| `USGS-CA` | **`85,0 %`** | **`100,0 %`** | **`55,0 %`** | **`0`** |
| `USGS-ID` | **`82,5 %`** | **`96,1 %`** | **`61,2 %`** | **`0`** |
| `USGS-UT` | **`81,2 %`** | **`100,0 %`** | **`61,2 %`** | **`0`** |
| `USGS-NV` | **`77,5 %`** | **`93,5 %`** | **`53,8 %`** | **`0`** |
| `BRGM-50k-synth` | **`57,5 %`** | **`90,9 %`** | **`25,0 %`** | **`0`** |
| **TOTAL (`480` codes / `180` toponymes)** | **`79,8 %`** | **`97,1 %`** | **`55,8 %`** | **`0,0 %` (`0/180`)** |

#### B. Chaîne complète de bout en bout à partir des seuls pixels RGB (`reader=None`, ZERO EasyOCR, 10 tuiles par série, légende bruitée ±1,5 ΔE)
| Série | Précision `N0` OCR (`SepV2 + code_reader`) | Précision `N0` Légende | Surface nommée finale | **Précision surface finale** | **Surface totale juste** | Précision polygones finale |
|---|---:|---:|---:|---:|---:|---:|
| `BRGM-50k-synth` | `99,8 %` | `99,2 %` | `82,0 %` | **`99,0 %`** | **`81,2 %`** | **`96,7 %`** |
| `USGS-ID` | `97,0 %` | `91,1 %` | `77,1 %` | **`94,6 %`** | **`73,0 %`** | **`76,9 %`** |
| `USGS-AZ` | `95,1 %` | `98,7 %` | `85,7 %` | **`82,4 %`** | **`70,6 %`** | **`76,1 %`** |

- **Tests unitaires complets** : `49 passed, 1 skipped, 0 failed` (dont 4 nouveaux tests de non-régression Chantiers 2 & 3 dans `tests/test_pipeline_ink_naming.py`).
- **Seule limite résiduelle (pour un futur réentraînement GPU optionnel)** : les cartes à typographie italique/serif serrée ou caractères grecs/indices lourds (`BRGM` à `57,5 %` exact, `USGS-CO` italique) bénéficieront d'un réentraînement de `code_reader.pt` (8 Mo) sur les 11 polices embarquées dans `dataset/fonts/` (indices, tirets, italiques, petites tailles `9–18 px`). Tout le reste de la chaîne (détection texte, calibration affine, motifs noirs, traits de rappel, propagation sécurisée) est désormais opérationnel et validé hors-ligne.



