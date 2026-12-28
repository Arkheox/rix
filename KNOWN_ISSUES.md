# Known issues and to-do list

## Open

### 1. Damaged fault references on 280 American tiles (dataset)

- **What**: in `rix-dataset-v4`, 280 real tiles of the USGS *Geologic Map of North America* (`regime = real_gmna`: 220 train,
  30 validation, 30 test) have fault lines 5 to 6 times too thick. The fault mask had been saved as JPEG, then every
  non-zero pixel was read as a fault. The 30 test tiles are also in the frozen exam `rix-exam-v3`.
- **Effect on scores**: earlier fault scores on these tiles are wrong. Same 30 tiles, fault F1 with the damaged, then
  the clean reference: v2.2 0.90 → 0.51, v0.8 0.45 → 0.80, v2.3 0.80 → 0.75. The scores in the README use clean references.
- **Effect on training**: the 2.x networks partly learned to draw thick faults.
- **Fix, before the next training**: remove these 280 tiles. Nothing is lost: each one already has a clean copy
  (`hfv1_` + the same id) in the same split. Replace the 30 exam tiles by their clean copies.

### 2. Names not measured again

The unit-name scores in the README come from an earlier segmentation network. They must be measured again with RiX 2.3,
on real maps.

A first, provisional measurement with RiX 2.3 exists, on one map only: see `docs/EXPERIMENTS_V2.md`, section 20. It must be
redone on several maps.

### 3. Small units on detailed sheets

Only 38 % of the small units are found on the French 1:50 000 test sheets.

### 4. Large units cut or merged

One gap in a pale contact can merge two large units; a road or a river can cut one in two. The polygon step
(mutex watershed) is sensitive to its `MWS_BETA` setting: see `docs/EXPERIMENTS_V2.md`, section 19.

### 5. No South American test region

The training data cover six continents, the test set only five.
