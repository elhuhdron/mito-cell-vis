# Plan: visualising retinal cells, mitochondria and layers

Working document, not an experiment log. Keep it short: update the status, add a dated line to the decisions,
record what was tried in Section 5, and move answered questions out of Section 6. The rules are in `CLAUDE.md`.
This file holds the facts and the state.
All coordinates are mag-1 voxels (x, y, z), 16 × 16 × 35 nm, unless stated otherwise.

## 1. Goal and deliverables

Visualise retinal cells in the macaque retina mSEM volume by combining existing data: EM, skeleton annotations,
the `mutex_watershed_1_1_1` oversegmentation, mitochondria predictions (from `~/gits/organelles`) and the retinal
layers v4. This means getting visualisations working for data that already exists, not developing new segmentation.

Deliverables: **open** (see Section 6). Candidates are still renders, rotating or fly-through movies, interactive
3D views and WebKnossos datasets or annotations for viewing.

## 2. Data

### Dataset facts

The tissue is a portion of a macaque retina, imaged as serial sections with a Zeiss multi-beam SEM (mSEM), not
FIB-SEM (user, 2026-11-16). Expect section-level artefacts (thickness variation, alignment errors, damaged or
missing sections). Facts below were read from `datasource-properties.json` and `zarr.json` (2026-11-16, re-checked
2026-11-26):

- **EM and segmentation datasets** (same coordinate space): voxel size 16 × 16 × 35 nm. Bounding box topLeft
  (0, 0, 0), size 51062 × 66359 × 5714 (≈ 817 × 1062 × 200 µm). Array axis order `c, x, y, z`, single channel.
- **Mags:** 1-1-1, 2-2-1, 4-4-2, 8-8-4, … 1024-1024-512 (z is not downsampled at the first step). Mag 1 is stored
  in directory `1`; coarser mags in `x-y-z` directories.
- **Storage:** Zarr v3, `sharding_indexed`, 1024³ shards with 32³ inner chunks at mag 1. Arrays are padded to whole
  shards (mag-1 shape `[1, 51200, 66560, 6144]`).
- **`Retina_macaque_MEA_REIMAGE-ufine-dev`:** `color` uint8 EM, all mags. `masks` uint8 binary tissue mask
  (1 = tissue, user 2026-11-16), mags 16-16-8 and coarser; its mag directories are relative symlinks into
  `Retina_macaque_MEA_REIMAGE-masks/masks/{1,2,…,64}`.
- **`Retina_macaque_MEA_REIMAGE-masks`:** standalone dataset with its own voxel size **256 × 256 × 280 nm**, size
  3192 × 4148 × 715. Its mags `1, 2-2-2, … 64-64-64` (directories `1`, `2`, … `64`) equal EM mags
  `16-16-8 … 1024-1024-512`.
- **JELLI dataset** (`…-JELLI-20250904_1_mea_baseline__test1_fold4-1480`): `mutex_watershed_1_1_1` uint64, all
  mags, largestSegmentId 63,587,090,779, meshfile attachment. `mutex_watershed_1_1_1_mergecorr_261116` (same
  largestSegmentId) and `mutex_watershed_1_1_1-split-by-6afad4c8fae4b717c234dd2d` (mag 1 only). Its `color` and
  `masks` layers point to `/gpfs/soma_fs/cne-mSEM/webknossos/…` (not reachable from the sandbox).
- **EM on GPFS** (for links in viewing copies only, inferred from the JELLI metadata, never accessed):
  `/gpfs/soma_fs/cne-mSEM/webknossos/Retina_macaque_MEA_REIMAGE-ufine-dev/color/{1,2-2-1,4-4-2,…}`.
- Mounts: all three `/data/inputs` datasets are apptainer read-only binds (`/proc/mounts`, 2026-11-26).

### Inventory

| Source | Location | Status / notes |
|---|---|---|
| EM | `/data/inputs/Retina_macaque_MEA_REIMAGE-ufine-dev/color` | uint8, all mags |
| Tissue mask | `/data/inputs/Retina_macaque_MEA_REIMAGE-masks` (layer `masks`) | Own voxel grid (see above). |
| Oversegmentation | JELLI dataset, layer `mutex_watershed_1_1_1` | **The segmentation to use** (user, 2026-11-26). |
| Precomputed meshes | `…/mutex_watershed_1_1_1/meshes/meshfile` | Voxelytics `MeshfileArtifact` (zarr3), Draco, mag 4-4-2, 1 LOD, no mapping. **Reader: `mito_cell_vis.meshfile`** (format notes in its docstring; the bucket hash convention was found empirically, see `tests/test_meshfile.py`). All 697 segments of GC5521 found; ~1 s for all. Meshes are cut at 512-voxel block faces where the segmentation is (see stage 2). |
| Skeleton annotations | `outputs/annotations/` (gitignored, supplied by the user) | `GC5521.nml` (2026-11-26): 1 tree `GC5521_dsx_nodecorr_CPv2` (group GC5521 / Midgets / ON Midget), 977 nodes, 995 edges, x 25840–34429, y 9282–38068, z 89–2931 (≈ 137 × 461 × 99 µm, dendrites + soma + long axon). 715 nodes have `RAG manual: seg=<id>` comments (segment ids in `mutex_watershed_1_1_1`). |
| Skeleton–segment table (candidate) | `…/mutex_watershed_1_1_1/6a968a50d1dad71c15786d8d_nodes_with_labels.pkl` | Pickled pandas DataFrame (structure inspected without loading). `skeleton_metrics_6a968a50….json` next to it: annotation `6a968a50…`, 1,057 trees, 1.88 M nodes, split error ratio 0.21, 1,062 label mergers. Relation to the user's annotations unconfirmed. |
| Mitochondria | Model: `~/gits/organelles/docs/mito_model.md`, **v11 se2, mean of 4 seeds**, geodesic watershed | No whole-volume or whole-IPL prediction exists, and the whole-IPL export (`/data/outputs/2026-11-25-mito-ipl-export-v11`) is not run and not planned: mitos are exported per cell in this repo instead (stage 3). That directory only holds a 10-min pilot fragment (19 of 9,444 sub-tiles), not usable as data. Other existing outputs: the organelles eval boxes and the 4-tile test `/data/outputs/2026-11-25-ipl-export-test/dataset`. Trained and evaluated in the IPL only. |
| Retinal layers v4 | `/data/outputs/2026-11-24-retina-layers-volume/retina_layers_v4` | Reference for layer membership. Reader `organelles.retina_layers`; docs `~/gits/organelles/docs/retina_layers.md`. Finest mag 16-16-8. Viewing copy with GPFS-linked EM: `…/Retina_macaque_MEA_REIMAGE-ufine-layers`. |

### Output directories in `/data/outputs` (this project)

Named `YYYY-MM-DD-mcv-<description>` (`mito_cell_vis.paths.new_output_dir`). None yet.

## 3. Pipeline stages

Status: todo / working / done. Package code in `src/mito_cell_vis/`, entry points in `src/scripts/`, tests in `tests/`.

| # | Stage | Status | Entry point | Notes |
|---|---|---|---|---|
| 0 | Environment, package layout, headless rendering | done | `src/scripts/setup_env.sh` | See "Stage 0" below. |
| 1 | Load skeletons; map tree nodes to `mutex_watershed_1_1_1` segment IDs | done (single-tree) | `src/scripts/cell_segments.py` | `mito_cell_vis.skeletons`. Rule in Section 4. GC5521: 142 of 977 nodes on id 0 (boundary voxels, all snapped); comment ids agree with the voxel lookup at 693 of 715 nodes, the 22 others are neighbouring ids; 675 ids from nodes + 22 from comments only = 697 segments. Multi-tree merger rule still open. |
| 2 | Cell geometry: meshes per cell | working | `src/scripts/cell_segments.py`, `src/scripts/cell_cleanup.py` | From the meshfile, per segment, combined per tree (`outputs/<nml>/<tree>_segments*.vtp` in µm + `_segment_id_lut*.npy`). The segmentation is blockwise (512³ mag-1 voxels): large objects are cut at block faces. `cell_cleanup.py`: block-face check (`qc.py`), `--exclude` ids, soma fill (`fill.py`). See "Stage 2" below. |
| 3 | Mitochondria per cell | todo | – | Per-cell export from the user's NMLs, run on this node. See "Stage 3" below. |
| 4 | Layer context | todo | – | Layer boundary surfaces or a coloured EM slice behind the cells, from v4. |
| 5 | Rendering: stills, then movies or interactive views | working | – | PyVista/VTK offscreen (OSMesa). Claude can look at rendered PNGs itself. WebKnossos views need user screenshots. |

### Stage 0: environment (done 2026-11-26)

- Venv `~/venvs/mito-cell-vis` (Python 3.11.2), built by `src/scripts/setup_env.sh`, exact versions in
  `requirements.lock.txt`. Shared libraries pinned to `~/venvs/organelles`: numpy 2.4.6, scipy 1.17.1,
  tensorstore 0.1.86, webknossos 4.3.3, scikit-image 0.26.0, imageio 2.38.2, matplotlib 3.11.2. Added: pandas
  3.1.1, pyvista 0.49.3, vtk-osmesa 9.3.1, DracoPy 2.2.0, trimesh 5.2.2, imageio-ffmpeg 0.8.1 (bundles ffmpeg
  9.0.2), pytest 9.2.0.
- `organelles` is importable through a `.pth` file pointing at `~/gits/organelles/src` (no `pip install -e`, so
  nothing is written into that repo). This repo is installed editable.
- **Headless rendering:** the default `vtk` 9.7.2 wheel segfaults without a display (X11), and its EGL backend
  segfaults on somagpu096 (probably because MIG slices do not support graphics APIs). `vtk-osmesa` 9.3.1 from
  wheels.vtk.org renders on the CPU (`vtkOSOpenGLRenderWindow`), checked with a test PNG. This works on any node,
  GPU or not. pyvista declares a dependency on `vtk`, so `pip check` warns and a later `pip install` may pull
  `vtk` back in: uninstall it again if so. If CPU rendering becomes too slow for large scenes, retry EGL on a
  non-MIG GPU node.

### Stage 2: cleanup of GC5521 (2026-11-26)

- **Flat squares at the soma were not missing soma pieces** but pieces of neighbouring objects, cut at block faces.
  Found by the exposed block-face area (block-face area against non-zero segments not in the set;
  `outputs/GC5521/block_faces.csv`, with a mag-1 position inside each segment). Four stand out, all
  comment-only ids (the node's voxel has a different, neighbouring id): 31245769801 (88 µm²), 29523465207 (82),
  35455036978 (24), 33728769449 (20). Next: 31243868246 (9, main soma piece, looks right), 35514397619 (8).
  **Pending the user's check in WebKnossos**; until then renders exist with (`_filled_excl4`) and without
  (`_filled`) the four excluded.
- **Soma fill** (mag 4-4-2, box ±16 µm around the largest segment; closing 0.5 µm, opening 2.5 µm): soma
  1,547 µm³; 3,151 interior non-cell segments (≥ 70 % inside the soma; organelle-like fragments, 71 µm³) added
  (`soma_fill_segments_<tag>.csv`); leftover interior voxels (mostly id 0, 20 µm³, inset 0.3 µm from the soma
  surface) meshed by marching cubes as label 0 ("fill"). ~2 min per run, mostly distance transforms.

### Stage 3: per-cell mito export (plan)

Mitos are predicted only where the cells of interest are, one export per cell (or per NML), run on this node
instead of the whole-IPL cluster export.

1. Read the cell's skeleton nodes from its NML in `outputs/annotations/`.
2. Covering boxes: the 1024³ mag-1 shards that contain nodes (`coords.shards_for_points`), plus neighbours where
   nodes lie near a shard face, clipped to the dataset bounding box.
3. Write the boxes as named user bounding boxes into an NML (derived file under `outputs/`) and run organelles'
   stages directly: `src/cnedl_runs/predict_boxes.py` (in `~/venvs/cnedl`, one MIG slice per model × box, the
   four `se2_s{1..4}` runs) and `src/scripts/instance_labels.py` with the settings in `export_large_pred.sh`
   (`lt_ws_geo`, floor 0.54, peak 0.6, …). Do not call `export_large_pred.sh` itself: it `cd`s into the
   organelles checkout and its annotation-zip step needs a template that exists only in organelles' gitignored
   `outputs/`. Watch the axis orders: `pred_*` are (x, y, z), `labels_*` are (z, y, x).
4. Merge objects cut by box faces (as `ipl_export.py` does), then assign mitos to the cell by overlap with its
   `mutex_watershed_1_1_1` segments (stage 1). Optionally report the layer per mito from v4.
5. Write a WebKnossos dataset `/data/outputs/YYYY-MM-DD-mcv-mito-<cell>` (self-contained; optional viewing copy
   with GPFS-linked EM) and record it in Section 2.

Timing: organelles measured 1.5–6 min of inference and 4–7 min of watershed per 1024² × ~400 box on this node.
A full 1024³ shard is about 2.5× that volume, so run a timing test on one shard first, then decide how many shards
fit within 30 min with the 32 MIG slices in parallel. Outside the IPL the model is not validated (Section 6).

## 4. Decisions

- 2026-11-26 (user): soma holes are filled by adding interior segments; a 3D voxel fill is also acceptable.
- 2026-11-26 (confirmed by the user): segments of a tree = id at each node ∪ ids from `RAG manual:`/`RAG root: seg=<numeric>` comments. Nodes on id 0 take the nearest non-zero voxel within ±(4, 4, 1) voxels, preferring ids already hit by the tree.
- 2026-11-26: mitos are exported per cell in this repo (shards around skeleton nodes), not by the whole-IPL export.
- 2026-11-26: mito model is v11 se2 (4-seed mean) as in `mito_model.md`. The `ign_s*` models are not used (not fully tested).
- 2026-11-26: viewing copies may link the full EM through absolute GPFS paths (precedent: retina-layers viewing copy). Claude writes inferred `/gpfs` paths into metadata but never accesses them.
- 2026-11-26: output directories in `/data/outputs` are named `YYYY-MM-DD-mcv-<description>`.
- 2026-11-26: project venv `~/venvs/mito-cell-vis`; rendering with vtk-osmesa (CPU).
- 2026-11-26: `CLAUDE.md` holds rules, this file holds dataset facts and state.
- 2026-11-26: `mutex_watershed_1_1_1` is the segmentation to use. Do not use the `_mergecorr_261116` or `-split-by-…` layers unless asked.
- 2026-11-26: the tissue mask comes from `/data/inputs/Retina_macaque_MEA_REIMAGE-masks`.
- 2026-11-26: skeleton annotations go in `outputs/annotations/`, not tracked in git.
- 2026-11-26: no experiment notes per run. Visualisation trials are recorded in Section 5.
- 2026-11-25 (inherited from organelles): retinal layers v4 is the reference for layer membership.

## 5. Visualisation options tried

One row per approach. Record the packages and versions used.

| Date | Method / packages (versions) | Data and ROI | Result, problems | Output (`outputs/…`) |
|---|---|---|---|---|
| 2026-11-26 | PyVista 0.49.3 offscreen; vtk 9.7.2 (X11, EGL) vs vtk-osmesa 9.3.1 | Test sphere only | vtk 9.7.2 segfaults (X11 no display; EGL on MIG). vtk-osmesa works on the CPU, 0.5 s for a 1600 × 1200 smooth-shaded sphere. | (smoke test, deleted) |
| 2026-11-26 | Meshfile meshes (DracoPy 2.2.0, mmh3 5.3.1) → PyVista 0.49.3 / vtk-osmesa 9.3.1, flat shading, orthographic xy/xz/yz + oblique, per-segment random colours or uniform, skeleton overlay | GC5521, 697 segments, 2.65 M faces | Whole run 11 s (renders ~0.5 s each at 2400 × 1800). Clear picture of dendrites, soma and axon. Oversegmentation visible as colour patches; block-cut soma pieces and missing pieces show as flat squares. | `outputs/GC5521/*.png` |
| 2026-11-26 | As above + soma fill (scipy 1.17.1 EDT morphology, scikit-image 0.26.0 marching cubes) and soma close-ups (`clip_box`) | GC5521 soma, before / filled / filled without the 4 suspected mergers | Excluding the suspects removes the box-shaped pieces; the fill shows through the surface unless kept 0.3 µm inside. Close-ups 5 µm scale bar. | `outputs/GC5521/*_filled*.png`, `*_soma_*.png` |

## 6. Open questions

Raise these when they become relevant. Move answered ones to Section 4 with a date.

- **Deliverables:** stills, movies, interactive 3D (which viewer?), WebKnossos datasets, or a mix?
- **Which cells:** specific skeleton trees or cell types, how many, and which retinal layers?
- **Skeleton source:** which NMLs will be in `outputs/annotations/`? Is the `nodes_with_labels.pkl` table the same annotation, and were `_mergecorr_261116` / `-split-by-6afad4c8…` made from these skeletons?
- **Merger handling:** how to treat segments shared by several trees (drop, give to the tree with the most nodes, flag).
- **Mitochondria outside the IPL:** the model is not validated there. Is visual plausibility enough for visualisation?
- **Segment ID handling for rendering and export:** relabel per cell (compact ids + lookup table) or keep the original uint64 ids where the tool allows it.
