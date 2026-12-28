<div align="center">

<img src="docs/img/rix_banner.png" alt="RiX, Raster Intelligence eXtraction, by ArkheOx" width="100%">

# RiX

**Raster Intelligence eXtraction**, by ArkheOx. Formerly GeoRas2Vec.

### Scanned geological map → GIS vector map. Units, faults and names, in one command.

**Raster in, GeoPackage out** (QGIS / ArcGIS): polygons of geological units, fault lines, and unit names read
**only from the map itself and its legend**.

[![Model](https://img.shields.io/badge/🤗%20Model-rix--model-yellow)](https://huggingface.co/PerfectWin/rix-model)
[![Dataset](https://img.shields.io/badge/🤗%20Dataset-rix--dataset--v4-yellow)](https://huggingface.co/datasets/PerfectWin/rix-dataset-v4)
![QGIS](https://img.shields.io/badge/QGIS-3.34%2B-green)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![Version](https://img.shields.io/badge/version-2.3d-informational)
[![License](https://img.shields.io/badge/code-Apache--2.0-blue)](LICENSE)

</div>

![Real scanned maps: input, official vector map, RiX output](docs/img/results_real_scans.png)

<sub>Maps: USGS Geologic Map of North America; BRGM 1:50 000, © BRGM.</sub>

---

## Why

Millions of geological maps exist only as paper sheets or scans. Turning one of them into a GIS layer is still
done **by hand**: digitising every contact and every fault, then typing every unit code. That takes days to weeks per sheet.
RiX does it automatically. It writes a unit code only when it was read on the map or matched to a unit read there,
and it can show **where each name comes from and how sure it is**.

## What you get

One **GeoPackage** that opens directly in QGIS, with styles already applied:

| layer | content |
|---|---|
| `geology` | one polygon per unit, with its attributes (below) |
| `geology_faults` | fault traces as lines (shown above the units in QGIS) |
| `geology_legend` | table (no geometry) with the legend entries used |

Attributes of `geology` (clean minimal geological table by default):

| column | meaning |
|---|---|
| `id` | sequential polygon identifier |
| `code` | unit code as printed on the map (empty when not identified) |
| `name`, `age`, `lithology` | copied from **your legend** for that code. RiX finds the code; it never guesses an age or a lithology |
| `legend_colour` | colour of the legend swatch (falls back to scan colour if unidentified) |

Set `RIX_DEBUG_ATTRS=1` (or pass `debug_attrs=True`) to include diagnostic columns (`source`, `confidence`, `text_read`, `suggestions`, `map_colour`, `area_km2`).
Use `--lang fr` for French layer and column names (`geologie`, `nom`, `lithologie`…).

> **Tip, map looks rotated in QGIS?** The GeoPackage keeps the projection of the input raster. If your QGIS project
> uses another CRS (often WGS 84), QGIS reprojects on the fly and an oblique map projection looks tilted. Right-click
> the `geology` layer → *Layer CRS* → *Set Project CRS from Layer* to see it exactly like the scan.

Geometries are valid, polygons have **no gaps and no overlaps** (shared boundaries are simplified once,
topologically), small fragments left by the segmentation are merged into their neighbours, and the QGIS styles are
embedded in the file.

## Results

Every number below is measured on maps **never seen during training**, from regions kept apart from the training
regions.

### Polygons and faults

Complete tool, default settings, the three versions on the same tiles:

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

<sub>A unit is recovered when a predicted polygon matches it with IoU ≥ 0.5; small = &lt; 1000 px. Correct area: share
of the map lying in a recovered unit. Fault F1: per pixel, 2 px tolerance (1 = perfect). The GMNA rows of
earlier reports used thickened fault references for 30 tiles; clean references are used here. Every run, including the
failed ones: [`docs/EXPERIMENTS_V2.md`](docs/EXPERIMENTS_V2.md) and, up to v0.8,
[`docs/EXPERIMENTS.md`](docs/EXPERIMENTS.md).</sub>

![Version comparison](docs/img/results_test_scores.png)

**In short.** On the detailed French sheets v2.3d is ahead on every measure, and faults improve most (F1 0.43 → 0.68). On
the American scans it is level with v0.8: slightly better on large units, slightly lower on small units, area and
faults. On synthetic maps it finds clearly more small units (67 → 77 %).

![Five continents](docs/img/results_continents.png)

<sub>The training data cover six continents. The test set covers five: no South American region was set aside for
it.</sub>

### What is new in v2

- **Reading the map as it was printed.** A detailed sheet prints the geology over a full topographic map: contour lines,
  roads, villages, place names. A *layer separator* first recovers the colour plate, as if no ink had been printed,
  and the kind of ink on every pixel. The segmentation network reads the image together with these layers, which
  helps it tell a road from a unit boundary.
- **Comparing colours, not only looking at lines.** A relational head compares the colour of each pixel with that of its
  neighbours (Weber contrast in CIE-Lab) and checks whether an ink line stands between them.
- **A dedicated fault head.** It looks along long, narrow strips, the shape of a fault, and is trained to keep the
  traces continuous.
- **Eight times more training maps.** 54 572 tiles instead of 6 600, thanks to the
  [synthetic map generator](#synthetic-map-generator-near-real-scanned-maps).

![Layer separation on a BRGM sheet](docs/img/layers_brgm.png)

<sub>A black fault runs from north to south among black roads, hatching and place names. The separator isolates it, together
with the contacts; it calls the rest of the black ink "text", roads included. Scan © BRGM.</sub>

### Names

End to end on a held-out 6144 × 6144 px region of the USGS *Geologic Map of North America*
(polygons and names both predicted). **The tables of this section were measured with the v0.7 segmentation
network and have not been measured again with v2.3d**:

| | area named | names correct | area correctly named |
|---|---|---|---|
| names from text only | 65.9 % | 94.1 % | 62.0 % |
| **+ colour propagation (RiX)** | **74.7 %** | **93.7 %** | **69.9 %** |

> **Important — idealised legend.** In this experiment the legend colours were measured on the scan itself (median
> colour of each unit's polygons elsewhere on the same map series), which is close to a perfect legend.

**Realistic setting** — the printed legend (USGS explanation sheet) is read automatically: swatch boxes,
codes read by our geological code reader, colours; polygons predicted; 4 held-out zones of the southern sheet; the
naming models and the swatch comparator were trained on the northern sheet only:

| | text + legend | + colour propagation | names correct |
|---|---|---|---|
| real legend, colour signatures only | 17.2 % | 23.6 % | 90.1 % |
| **real legend + learned swatch comparator** | **31.8 %** | **37.5 %** | **87.6 %** |

<sub>Area correctly named, mean of 4 zones of 2048 × 2048 px; per zone 11.6 %–69.0 %. Telling apart
hundreds of similar legend swatches remains the main limit; the first suggestion is often right, so a quick
validation step by the user recovers more.</sub>

![Where do the names come from](docs/img/naming_region.png)

![Zoom with unit codes](docs/img/naming_zoom.png)

## How it works

![From pixels to geometry](docs/img/method_geometry.png)

1. **Layer separation and segmentation**: a U-Net (ResNet-34) separates the printed layers: colour plate and seven
   kinds of ink. A U-Net++ (EfficientNet-B4) reads RGB + CIE-Lab + these layers. For every pixel it predicts whether
   the pixel belongs to the same unit as its neighbours at 10 offsets (1–27 px). A second head predicts a fault
   probability map.
2. **Polygons**: a mutex watershed turns the affinities into regions. It runs twice, at scale 1 and on the image
   enlarged ×1.5, and the two partitions are intersected. Scale 1 separates large units; the enlarged scale finds
   small ones.
3. **Faults**: the fault map is skeletonised, split at junctions and traced into ordered lines.
4. **Vectorisation**: shared boundaries are noded and simplified once for the whole map, so there are no gaps
   and no overlaps.

![From text to names](docs/img/method_naming.png)

5. **Reading the map**: OCR is restricted to the characters of the legend codes. Codes are decoded with the
   conventions of geological maps: small-capital age prefixes ʟ/ᴇ, Triassic Ʀ, Cambrian Є and superscripts.
6. **Naming**: a gradient-boosting ranker links each code to its polygon from distance, leader lines and the
   colour of the legend swatch. A name is written only when confidence is ≥ 0.8.
7. **Colour propagation**: a unit is usually labelled on only a few of its polygons. Codes read with certainty
   become *anchors*. A polygon with the same colour and pattern anywhere on the map receives that code when a
   second learned model judges the match safe. The polygons still unnamed are then compared on the colour of
   their least inked pixels, so that hatching and text do not distort it.
8. **Export**: the result is a GeoPackage with embedded QGIS styles. Polygons that cannot be named keep an empty
   code. With `RIX_DEBUG_ATTRS=1`, each polygon also records how its name was found, the confidence and 3 suggestions.
   **RiX never writes a code that is not printed on the map or its legend.**

Large maps are processed in blocks of 2048 px that overlap by 256 px, so memory stays bounded. Propagation and the merging of
neighbouring polygons with the same code run over the whole map at once.

## Quick start

```bash
git clone https://github.com/PerfectWin7777/rix.git
cd rix
pip install -r requirements.txt
python scripts/vectorize.py my_map.tif my_legend.csv my_map.gpkg            # add --lang fr for French names
```

No legend CSV? Give an **image of the printed legend** (or a rectangle of the map) and RiX reads it
automatically: swatch boxes, unit codes (with a reader trained for geological codes: Є, Ʀ, superscripts, small capitals)
and colours. Review the legend it read with `--save-legend`:

```bash
python scripts/vectorize.py my_map.tif legend_scan.png my_map.gpkg --save-legend legend_read.csv
python scripts/vectorize.py my_map.tif my_legend.csv my_map.gpkg --legend-box 120,8400,2600,11000
```

- `my_map.tif` must be georeferenced (any CRS).
- `my_legend.csv` has one row per legend entry: `code` (as printed on the map), optional `nom`, `age`,
  `lithologie`, and either the pixel box of the legend swatch (`x0,y0,x1,y1`, recommended) or its colour
  (`couleur_hex`). See [`examples/legende_exemple.csv`](examples/legende_exemple.csv).
- The model files (≈ 100 MB) are downloaded once from
  [Hugging Face](https://huggingface.co/PerfectWin/rix-model). To work offline, put them in a folder and
  pass `--assets that_folder`.
- An earlier model can be brought back with `RIX_REVISION=v0.8` (or `v0.7`).
- `tests/qgis_check.py out.gpkg render.png` checks a GeoPackage with PyQGIS: layers, styles, geometry validity,
  overlaps and rendering.

A 2048 × 2048 px map takes about 3 minutes on a 4-core CPU.

## Training data

![World map of the 54,572 tiles of the dataset, real and synthetic, with tiles per source, tiles per split and polygon sizes](docs/img/dataset_world.png)

[PerfectWin/rix-dataset-v4](https://huggingface.co/datasets/PerfectWin/rix-dataset-v4) contains 54 572 tiles of
512 × 512 px. Each tile has pixel-exact unit instances and faults. Two kinds of tiles are mixed:

- 17 450 real tiles, from BRGM 1:50 000 sheets and the USGS *Geologic Map of North America* (3 700 of them are
  degraded copies);
- 37 122 synthetic tiles: vector maps rendered as realistic printed-and-scanned geological maps by the generator
  described below.

It is split by geographic area into train (50 950), validation (1 770) and test (1 852). RiX v2.3d was trained on it.

The code that builds the tiles is in [`dataset/`](dataset/).

## Synthetic map generator: near-real scanned maps

Real scans with a matching official vector map are rare. RiX includes its own generator: it takes **any
geological vector map** and produces the scan a paper copy of it would have given, with pixel-exact ground truth.

![Real BRGM scan, new generator, previous generator](docs/img/synthetic_vs_real.jpg)

<sub>Calvados, 1:50 000. Left: the real BRGM scan. Centre: the new generator, from the official vector data of the
same place. Right: the previous generator. Colours differ on purpose: every tile is a new "edition" of the map. Scans © BRGM.</sub>

The map is not drawn and then filtered. It is **printed ink by ink, then scanned**:

- **printing**: translucent inks, halftone screens, slight misregistration between plates, paper grain, ageing, folds;
- **geology**: unit colours measured on 201 real sheets of the training split, patterns, contacts, faults with teeth,
  unit codes with leader lines, dips;
- **topographic base**: real IGN data in France, real terrain elsewhere, procedural relief when offline;
- **scanner**: blur, sharpening, correlated noise, 8-bit palettes, JPEG;
- **ground truth**: unit instances, faults, clean colour plate, seven ink masks, position of every printed text. The
  black plate is never shifted, and a boundary that cannot be seen by its colours always gets a printed line.

How close is it? Measured on 64 tiles of the Calvados sheets never looked at before the measurement. The renderer was
tuned on two other departments; an earlier, separate Calvados batch had revealed three defects, fixed beforehand.

| | real vs real | **new generator** | previous generator |
|---|---|---|---|
| distance to real scans (KID, 0 = same distribution) | 0.36 | **2.8** | 115.8 |
| mean gap over 19 physical statistics (in real IQR) | – | **0.38** | 3.26 |
| classifier on physical statistics (50 % = cannot tell) | 46 % | **85 %** | 100 % |
| classifier on deep features (50 % = cannot tell) | 50 % | **98 %** | 100 % |

**Not identical yet**: a classifier trained for this task still recognises the synthetic tiles, mostly from the
content of the topographic base. RiX v2.3d was trained on these maps together with real scans; how much each part
brings has not been measured separately.

```python
import sys; sys.path.insert(0, "dataset")
import geopandas as gpd, numpy as np, build_tiles as G

g = gpd.read_file("units.gpkg").to_crs("EPSG:3857")                  # any polygons with a code, an age and a lithology
units, table = G.build_units(g, "code", "code", "age", "lithology")
src = G.Source("my-map", "Europe", units, table, faults=None, px_range=(50, 50))
x0, y0, x1, y1 = g.total_bounds
image, instances, unit_ids, faults, meta = G.tile_from_window(src, x0, y1, px=50, rng=np.random.default_rng(0))
```

`image` is a 512 × 512 scan and `instances` its ground truth; another seed gives another edition. Allow a few seconds
per tile and per core. Compare your own tiles with real scans using `dataset/verify_realism.py`. Method, measurements
and limits: [`docs/SYNTHETIC_GENERATOR.md`](docs/SYNTHETIC_GENERATOR.md) (in French).

## Repository layout

| folder | content |
|---|---|
| `rix/` | the pipeline: network, mutex watershed, vectorisation, OCR and naming, propagation, GeoPackage export |
| `scripts/vectorize.py` | command-line tool |
| `tests/` | PyQGIS check of a produced GeoPackage |
| `dataset/` | builds the training tiles (real scans and synthetic rendering, see [`docs/SYNTHETIC_GENERATOR.md`](docs/SYNTHETIC_GENERATOR.md)) |
| `training/` | network training (`train.py`) and every evaluation used for the numbers above (`eval/`) |
| `docs/img/` | figures |

## Limitations

- **Names**: a unit whose code is never printed (or never readable) on the map stays unnamed.
- **Large background units**: on sea and ice areas the map prints many texts that are not the unit's code (seamount
  labels, ages of the oceanic crust). RiX does not guess there: the right code is usually the first
  `suggestion` (e.g. `Q (50 %)` for the sea floor; shown with `RIX_DEBUG_ATTRS=1`), to be confirmed by the user.
- **Real printed legends**: matching a printed legend swatch to its polygons on the scan by colour is unreliable
  when the legend has hundreds of similar entries; pattern-aware matching is work in progress.
- **Similar colours**: sibling units with almost the same colour are hard to separate without text, for example
  `lK` and `K`, or the pale yellows of Quaternary and Tertiary. Most propagation errors come from such pairs.
- **Slivers**: very small polygons (&lt; ~40 px) and thin slivers along boundaries.
- **Coverage**: real scans were tested on two series only, the French 1:50 000 sheets and the *Geologic Map of North
  America*. Other continents were tested on synthetic scans. Other map series may need a legend CSV with swatch
  boxes.
- **Detailed maps with a topographic background** (e.g. BRGM 1:50 000): small units are still often missed, 38 % are
  recovered on the French test sheets. Two neighbouring units printed in almost the same colour can be merged.
- **Large plain units** can be cut in two by a road or a river (see Colorado and Australia in the figure above).

## Citation

```bibtex
@misc{tony2026rix,
  title  = {RiX: from scanned geological maps to vector units, faults and names},
  author = {Winter Tony},
  year   = {2026},
  url    = {https://github.com/PerfectWin7777/rix}
}
```

## Licence

Code: [Apache-2.0](LICENSE). Model weights and dataset (Hugging Face): CC BY-SA 4.0, because the training data include
CC BY-SA sources.

## Author

**Winter Tony**
