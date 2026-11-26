# Plan: visualising retinal cells, mitochondria and layers

Working document, not an experiment log. Keep it short: update the status, add a dated line to the decisions,
record what was tried in Section 5, and move answered questions out of Section 6.
All coordinates are mag-1 voxels (x, y, z), 16 × 16 × 35 nm, unless stated otherwise.

## 1. Goal and deliverables

Visualise retinal cells in the macaque retina mSEM volume by combining existing data: EM, skeleton annotations,
the `mutex_watershed_1_1_1` oversegmentation, mitochondria predictions (from `~/gits/organelles`) and the retinal
layers v4. This means getting visualisations working for data that already exists, not developing new segmentation.

Deliverables: **open** (see Section 6). Candidates are still renders, rotating or fly-through movies, interactive
3D views and WebKnossos datasets or annotations for viewing.

## 2. Data inventory

| Source | Location | Status / notes |
|---|---|---|
| EM | `/data/inputs/Retina_macaque_MEA_REIMAGE-ufine-dev/color` | uint8, all mags |
| Tissue mask | `/data/inputs/Retina_macaque_MEA_REIMAGE-masks` (layer `masks`) | Own voxel size of 256 × 256 × 280 nm (its mag 1 = EM mag 16-16-8). See CLAUDE.md Section 2. |
| Oversegmentation | `/data/inputs/Retina_macaque_MEA_REIMAGE-ufine-dev-JELLI-20250904_1_mea_baseline__test1_fold4-1480`, layer `mutex_watershed_1_1_1` | uint64, all mags, largestSegmentId 63587090779. **The segmentation to use** (user, 2026-11-26). |
| Precomputed meshes | `…/mutex_watershed_1_1_1/meshes/meshfile` | Voxelytics `MeshfileArtifact`, Draco, mag 4-4-2, 1 LOD, no mapping; also a `neuroglancer/` subfolder. Reader not yet checked. |
| Skeleton annotations | `outputs/annotations/` (gitignored, supplied by the user) | **Pending:** the user adds the files. |
| Skeleton–segment table (candidate) | `…/mutex_watershed_1_1_1/6a968a50d1dad71c15786d8d_nodes_with_labels.pkl` | Pickled pandas DataFrame (structure inspected without loading). The `skeleton_metrics_6a968a50….json` next to it gives annotation `6a968a50…`: 1,057 trees, 1.88 M nodes, split error ratio 0.21, 1,062 label mergers. Its relation to the user's annotations is unconfirmed. |
| Mitochondria | Model and how to run it: `~/gits/organelles/docs/mito_model.md` | **No whole-volume prediction exists.** The whole-IPL export is planned at `/data/outputs/2026-11-25-mito-ipl-export-v11` (~20 h, cluster) but has not been run. Existing outputs: 4-tile test `/data/outputs/2026-11-25-ipl-export-test/dataset` and the eval boxes. The model is trained and evaluated in the IPL only. Box inference takes minutes per 1024² box (option A in `mito_model.md`). |
| Retinal layers v4 | `/data/outputs/2026-11-24-retina-layers-volume/retina_layers_v4` | Reference ground truth for layer membership. Reader `~/gits/organelles/src/organelles/retina_layers.py`; docs `~/gits/organelles/docs/retina_layers.md`. Finest mag 16-16-8. |

## 3. Pipeline stages

Status: todo / working / done. Entry points go under `src/`.

| # | Stage | Status | Entry point | Notes |
|---|---|---|---|---|
| 0 | Environment: `pyproject.toml`, importing `organelles`, headless rendering | todo | – | VTK, PyVista, DracoPy and `ffmpeg` are not installed in any venv (checked 2026-11-26). pandas is only in `~/venvs/cnedl`. |
| 1 | Load skeletons; map tree nodes to `mutex_watershed_1_1_1` segment IDs | todo | – | Look up the segment ID at each node, then join the IDs per tree. Mergers mean a segment can belong to several trees: decide a rule. |
| 2 | Cell geometry: meshes per cell | todo | – | First try the existing meshfile (per segment, mag 4-4-2) and merge per cell. Fallback: marching cubes at a coarse mag. |
| 3 | Mitochondria per cell | todo | – | Box inference around the cells of interest (organelles option A), then assign mitos to cells by overlap with the cell's segments. Outside the IPL: check visually first. |
| 4 | Layer context | todo | – | Layer boundary surfaces or a coloured EM slice behind the cells, from v4. |
| 5 | Rendering: stills, then movies or interactive views | todo | – | Claude can look at rendered PNGs itself. WebKnossos views need user screenshots. |

## 4. Decisions

- 2026-11-26: `mutex_watershed_1_1_1` is the segmentation to use. Do not use the `_mergecorr_261116` or `-split-by-…` layers unless asked.
- 2026-11-26: the tissue mask comes from `/data/inputs/Retina_macaque_MEA_REIMAGE-masks`.
- 2026-11-26: skeleton annotations go in `outputs/annotations/`, not tracked in git.
- 2026-11-26: no experiment notes per run. Visualisation trials are recorded in Section 5.
- 2026-11-25 (inherited from organelles): retinal layers v4 is the reference for layer membership.

## 5. Visualisation options tried

One row per approach. Record the packages and versions used.

| Date | Method / packages (versions) | Data and ROI | Result, problems | Output (`outputs/…`) |
|---|---|---|---|---|
| – | – | – | – | – |

## 6. Open questions

Raise these when they become relevant. Move answered ones to Section 4 with a date.

- **Deliverables:** stills, movies, interactive 3D (which viewer?), WebKnossos datasets, or a mix?
- **Which cells:** specific skeleton trees or cell types, how many, and which retinal layers?
- **Skeleton source:** which files will be in `outputs/annotations/` (NML, zip, other)? Is the `nodes_with_labels.pkl` table the same annotation?
- **Merger handling:** how to treat segments shared by several trees (drop, give to the tree with the most nodes, flag).
- **Mitochondria outside the IPL:** the model is not validated there. Is visual plausibility enough for visualisation?
- **Large mito runs:** if many cells or whole layers are needed, run the whole-IPL export on the cluster (user-run).
- **Referencing the full EM in WebKnossos:** how output datasets should reference the full EM `color` layer (a small crop is allowed).
- **Output directory naming in `/data/outputs`:** shared with organelles. Currently `YYYY-MM-DD-<short-description>`, checked for clashes.
