# Plan: visualising retinal cells, mitochondria and layers

Working document, not an experiment log. Keep it short: update the status, add a dated line to the decisions,
record what was tried in Section 5, and move answered questions out of Section 6. The rules are in `CLAUDE.md`.
This file holds the facts and the state.
`docs/summary.md` summarises the project for presentations (workflow, steps with Claude, figures, results).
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
- **GPFS locations of all three inputs** (user's apptainer binds, 2026-11-27): `/data/inputs/<name>` is bound
  read-only from `/gpfs/soma_fs/cne-mSEM/webknossos/<name>`. Segmentation meshfile on GPFS:
  `…/Retina_macaque_MEA_REIMAGE-ufine-dev-JELLI-20250904_1_mea_baseline__test1_fold4-1480/mutex_watershed_1_1_1/meshes/meshfile`
  (`paths.GPFS_SEG_DATASET`; written into viewing copies, never accessed).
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

Named `YYYY-MM-DD-mcv-<description>` (`mito_cell_vis.paths.new_output_dir`).

| Directory | Contents |
|---|---|
| `2026-11-27-mcv-mito-GC5521` | Per-cell mito export of GC5521 (675-segment set, IPL boxes): `work/` (pred, inst, stats, merge, logs), `objects.csv`, dataset `GC5521_mito`, viewing copy `GC5521_mito_view` (GPFS EM link). |
| `2026-11-27-mcv-mito-AC10061` | Per-cell mito export of AC10061 (final procedure): dataset `AC10061_mito`, viewing copy `AC10061_mito_view`, `objects.csv`, `work/` (stats, merge, logs; pred + inst, 539 GB, deleted 2026-11-27 after the user's check). |
| `2026-11-27-mcv-mito-GC5521-all-layers` | GC5521, variant without the IPL restriction (`MITO_REGION=all`): dataset `GC5521_mito_all_layers` (+ `_view`), combined cell + mito dataset `GC5521_cell_mito` (+ `_view`, 418 MB each), `objects.csv`, `work/` (stats, merge, logs; pred + inst, 284 GB, deleted 2026-11-27 after the user's check). |
| `2026-11-27-mcv-mito-AC10061-all-layers` | AC10061, same variant: dataset `AC10061_mito_all_layers` (+ `_view`), combined dataset `AC10061_cell_mito` (+ `_view`, 951 MB each), `objects.csv`, `work/` (stats, merge, logs; pred + inst, 539 GB, deleted 2026-11-27 after the user's check). |
| `2026-11-27-mcv-mito-GC5521-timing` | Timing test (stage 3). **Deleted 2026-11-27** (user). |

## 3. Pipeline stages

Status: todo / working / done. Package code in `src/mito_cell_vis/`, entry points in `src/scripts/`, tests in `tests/`.

| # | Stage | Status | Entry point | Notes |
|---|---|---|---|---|
| 0 | Environment, package layout, headless rendering | done | `src/scripts/setup_env.sh` | See "Stage 0" below. |
| 1 | Load skeletons; map tree nodes to `mutex_watershed_1_1_1` segment IDs | done (single-tree) | `src/scripts/cell_segments.py` | `mito_cell_vis.skeletons`. Rule in Section 4. GC5521: 142 of 977 nodes on id 0 (boundary voxels, all snapped); comment ids agree with the voxel lookup at 693 of 715 nodes, the 22 others are neighbouring ids. Since 2026-11-27 only the node ids are used: **675 segments** (comment-only ids listed in `comment_only_segments.csv`; old 697-segment outputs in `outputs/GC5521/v1_nodes_plus_comments/`). Multi-tree merger rule still open. |
| 2 | Cell geometry: meshes per cell | working | `src/scripts/cell_segments.py`, `src/scripts/cell_cleanup.py` | From the meshfile, per segment, combined per tree (`outputs/<nml>/<tree>_segments*.vtp` in µm + `_segment_id_lut*.npy`). The segmentation is blockwise (512³ mag-1 voxels): large objects are cut at block faces. `cell_cleanup.py`: block-face check (`qc.py`), `--exclude` ids, soma fill (`fill.py`). See "Stage 2" below. |
| 3 | Mitochondria per cell | done (GC5521) | `mito_boxes.py`, `predict_boxes.py` (organelles), `mito_instances.py`, `mito_assemble.py`, `mito_meshes.py` | Per-cell export from the user's NMLs, run on this node. See "Stage 3" below. |
| 4 | Layer context | todo | – | Layer boundary surfaces or a coloured EM slice behind the cells, from v4. |
| 5 | Rendering: stills, then movies or interactive views | working | `src/scripts/deck_media.py` | PyVista/VTK offscreen (OSMesa). Claude can look at rendered PNGs itself. WebKnossos views need user screenshots. Deck movies and stills: see "Deck media" below. |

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
  Resolved 2026-11-27 by the node-only rule (Section 4), which drops all 22 comment-only ids including these four.
  With the 675 node segments, only the main soma piece has > 5 µm² of exposed block face
  (`block_faces_nodeonly.csv`); soma fill is identical to the run with the four excluded (renders `_nodeonly`).
- **Soma fill** (mag 4-4-2, box ±16 µm around the largest segment; closing 0.5 µm, opening 2.5 µm): soma
  1,547 µm³; 3,151 interior non-cell segments (≥ 70 % inside the soma; organelle-like fragments, 71 µm³) added
  (`soma_fill_segments_<tag>.csv`); leftover interior voxels (mostly id 0, 20 µm³, inset 0.3 µm from the soma
  surface) meshed by marching cubes as label 0 ("fill"). ~2 min per run, mostly distance transforms.

### Stage 3: per-cell mito export (working)

Mitos are predicted only near the cell, restricted to the IPL (user decision 2026-11-27), one export per cell,
run on this node.

1. **Region and boxes** (`src/scripts/mito_boxes.py`, `mito_cell_vis.mito_boxes`): on the mag 16-16-8 grid of
   retinal layers v4, region = dilate(cell, 1 µm) ∩ dilate(IPL, 2 µm). The cell mask is read at mag 4-4-2 from
   the shards its meshes touch (only shards within 3 µm of the IPL), holes filled. One grid-aligned box per
   1024³ shard = bounding box of the region in that shard. Output `outputs/<cell>/mito/`: `region_IPL.npz`,
   `boxes_IPL.json` (mag-1 x y z offset, size), `boxes_IPL.zip` (WebKnossos annotation with named boxes),
   `boxes_IPL.png`. ~100 s.
   GC5521 (675 segments): cell 3,668 µm³ on the grid, 56 % in the IPL; region 15,589 µm³; **68 boxes,
   11.6 G mag-1 voxels** (median 107 M, max 537 M; 19 boxes < 20 M). Some boxes lie on the axon where it runs
   within the 2 µm layer margin of the IPL.
2. **Inference**: organelles' `src/cnedl_runs/predict_boxes.py` in `~/venvs/cnedl` (`PYTHONDONTWRITEBYTECODE=1`),
   one MIG slice per model × box, four `se2_s{1..4}` runs. Windows 96 × 96 × 24, overlap 48/48/12; reads context
   beyond the box, so box edges are not degraded.
3. **Mean + watershed** (`src/scripts/mito_instances.py`, cnedl venv): mean of the 4 models, set to 0 outside the
   region, `instance_methods.segment("lt_ws_geo", …)` with the `mito_model.md` settings, piece_min_size 10;
   writes `<box>_mean.npy` (float16) and `<box>_labels.npy` (uint32, **x y z**) per box.
   `--watch --workers 24`: runs next to the inference and starts each box when its 4 predictions exist.
4. **Assemble** (`src/scripts/mito_assemble.py`, `mito_cell_vis.mito_objects`, project venv):
   `stats` per box in parallel (32 processes): voxels, IPL / uncertain voxels (region grid), overlap with the cell's
   segments (675 + soma-fill ids) and a shell of 3 × 3 × 1 voxels around each object; `merge`: union across
   touching box faces (contact ≥ 50 % of the smaller cross-section), then **keep mitos with ≥ 50 voxels and
   ≥ 10 % of their voxels in the IPL** (user, 2026-11-27; the rule applies to mitos only, the cell is kept whole;
   uncertain voxels reported, not excluded); **in the cell** if ≥ 50 % of the mito's voxels lie on the cell's
   segments or ≥ 60 % of its shell's non-boundary voxels do. `write`: WebKnossos dataset with layers `mito` and
   `mito_<cell>`, mags 1 to 16-16-8, plus a viewing copy linking the EM on GPFS.
5. Mito meshes (`src/scripts/mito_meshes.py`): per in-cell mito, crop of `mito_<cell>`, Gaussian-smoothed mask,
   marching cubes, 80 % decimation; renders with the see-through cell; mitos added to the HTML viewer
   (`cell_web_viewer.py --mitos`).

**GC5521 run (2026-11-27, `/data/outputs/2026-11-27-mcv-mito-GC5521`):** 68 boxes, 11.6 G voxels. Inference
272 jobs on 32 MIG slices, 614 s, none failed. Watershed with 24 processes alongside the inference: finished
123 s after the last prediction (2,565 CPU-s in total, ≤ 17 GB per process). Stats 29 s (32 processes),
merge 1 s, dataset write 37 s (32 processes). Storage: `work/pred` 186 GB (float32, 4 models), `work/inst`
70 GB (means + labels); dataset 121 MB.
Result: 31,345 pieces, 1,771 face pairs, 29,583 objects; 3,071 below 50 voxels, 2,320 below 10 % IPL;
**24,192 mitos kept, 2,761 in GC5521 (178.8 µm³)**. The cell assignment is bimodal: in-cell mitos lie
entirely on the cell's segments (`mutex_watershed_1_1_1` includes mitos in the neurite segments), the others
not at all; the shell criterion adds none. 49 in-cell mitos have 10–50 % of their voxels in the IPL.
**Soma caveat (v1):** the soma is in the GCL, but its IPL-side part lies inside the region; 857 objects within
~6 µm of the soma centre, median 0.010 µm³ (dendrite mitos: 0.074 µm³), probably fragmentation or false positives
in soma cytoplasm, where the model was never trained. Objects at the region boundary are truncated there.
**v2 (current, user 2026-11-27): soma mitos omitted.** A mito is dropped (from both layers) when ≥ 50 % of its
voxels lie in the soma mask of the soma fill (`outputs/<cell>/soma_mask_<tag>.npz`, closing 0.5 µm + opening
2.5 µm, so dendrite trunks are not soma; `mito_assemble.py merge --soma-frac`). GC5521: 1,099 dropped (22.1 µm³,
all in the cell); **23,093 kept, 1,662 in GC5521 (156.7 µm³, median 0.060 µm³)**; 38 in-cell mitos touch the soma
mask with < 50 %. v1 outputs kept: `GC5521_mito_v1`, `GC5521_mito_v1_view`, `objects_v1.csv`, `work/stats_v1`,
`work/merge_v1`, renders in `outputs/GC5521/mito/v1/`. Intermediate files (`work/pred`, `work/inst`, 239 GB) deleted
2026-11-27 (user).

**Timing test (2026-11-27, somagpu096, 2 boxes of the 697-segment box set, `/data/outputs/2026-11-27-mcv-mito-GC5521-timing`):**

| Box | Size (mag 1) | Inference per model (wall / loop) | Mean | Watershed | Total ws step | Objects | Peak RSS |
|---|---|---|---|---|---|---|---|
| b_25872_9216_64 | 368 × 1024 × 296 (112 M, region 16 %) | 54 s / 34 s | 3.6 s | 10 s | 15 s | 239 | 3.8 GB |
| b_31744_34816_2480 | 1024 × 1024 × 560 (587 M, region 24 %) | 167 s / 134 s | 15 s | 156 s | 176 s | 2,128 | 18.7 GB |

Inference ≈ 19 s fixed per job + windows / 190 it/s, windows ≈ ∏(size / [48, 48, 12] + 2). Projection for the
68 boxes (11.6 G voxels): 272 inference jobs = 282 slice-min, **≈ 9 min on 32 slices**; watershed ≤ 58 CPU-min
(rate of the big box), ≈ 4 min with 16 in parallel (≤ 17 GB each). Full run ≈ 15 min including I/O: fits the
30-min limit on this node. Outside the IPL the model is not validated (Section 6).

### Final per-cell procedure (user, 2026-11-27)

Accepted by the user after GC5521 ("everything looks great"). Run every new cell **exactly** this way with
`src/scripts/process_cell.sh <cell>` (NML `outputs/annotations/<cell>.nml`, one tree), step by step or all at once:

| Step | What | Settings |
|---|---|---|
| `segments` | `cell_segments.py`: segment id at each node; id-0 nodes snapped to the nearest non-zero voxel within ±(4, 4, 1); comment ids reported only; ids in `outputs/<cell>/exclude_segments.txt` removed | node-only rule (Section 4); exclusions only after the user's check |
| `cleanup` | `cell_cleanup.py --tag nodeonly`: block-face check (report > 5 µm² for the user), soma fill, soma mask, renders | closing 0.5 µm, opening 2.5 µm, interior ≥ 70 %, box ±16 µm |
| `boxes` | `mito_boxes.py --layers IPL` | region = cell ⊕ 1 µm ∩ IPL ⊕ 2 µm (v4, 16-16-8 grid); one box per 1024³ shard |
| `infer` | organelles `predict_boxes.py` (v11 se2 s1–s4, all 32 MIG slices, largest boxes first) + `mito_instances.py --watch --workers 24` | mean of 4, masked to region, `lt_ws_geo` (floor 0.54, peak 0.6, min_distance 3,3,1, spacing 128, geo_dist 2048, geo_factor 1.2), piece_min_size 10; aborts if projected inference > 25 min |
| `assemble` | `mito_assemble.py` stats (32 procs) → merge → write | face contact ≥ 50 %; keep ≥ 50 voxels, ≥ 10 % in IPL, < 50 % in the soma mask; in cell if ≥ 50 % on cell segments (incl. soma-fill ids) or shell ≥ 60 %; dataset `<cell>_mito` (layers `mito`, `mito_<cell>`) + `<cell>_mito_view` (GPFS EM) |
| `render` | `mito_meshes.py` (renders) + `cell_web_viewer.py` twice | pages `outputs/<cell>/<cell>_surface.html` and `<cell>_cell_mitos.html`, published as private artifacts |
| `cleanup_tmp` | delete `work/pred` and `work/inst` | only after the user has checked the results |

Claude checks the renders (PNG) and the block-face report before reporting. Run directory:
`/data/outputs/<date>-mcv-mito-<cell>`, recorded in `outputs/<cell>/mito/run_dir.txt` and in Section 2.

### AC10061 (2026-11-27, final procedure)

`AC10061.nml`, tree `AC10061_CPv2 (copy)`: 1,091 nodes, none on id 0; all 995 comment ids agree with the voxel
lookup; **1,043 segments** (1 without a mesh: 33643260807). Block-face check: two segments > 5 µm², both with
nodes on them (kept by the node-only rule, listed for the user in `outputs/AC10061/segments_to_check.md`):
25965641721 (58 µm², 160 µm³, 6 nodes, block-shaped piece in the IPL) and 23745145913 (46 µm², 32 µm³, 4 nodes);
together they carry 18 of the cell's mitos (0.2 µm³). Soma fill 464 µm³, 400 interior segments.
IPL region 24,377 µm³, cell 77 % in the IPL; **230 boxes, 26.3 G voxels** (box planning 354 s). Projected
inference 23.6 min in one batch, so `process_cell.sh` split it into 2 batches (12.0 / 11.9 min projected; 880 /
899 s actual incl. watershed), 920 jobs, none failed. Stats 68 s, merge 3 s, write 81 s.
Result: 48,998 pieces → 46,408 objects; 38,970 kept, 445 soma objects omitted (9.2 µm³); **1,315 mitos in
AC10061 (60.5 µm³, median 0.040 µm³)** (v1).
**Exclusions (user, 2026-11-27):** the user confirmed in the 3D view that both block-shaped segments are wrong.
No neighbouring supervoxel touched the cell segments on both sides (25965641721) or at the branch point
(23745145913), so they were removed as mergers in the segmentation, not shifted:
`outputs/AC10061/exclude_segments.txt` → `cell_segments.py --exclude` (excluded_segments.csv). Leaves a ~2 µm gap
in one dendrite and loses one branch tip. Inference was not rerun: the boxes and predictions of v1 cover a
superset of the new region (the `mito` layer therefore still covers the old region around the removed blob).
**Current: 1,040 segments with meshes (1,041 ids), 1,297 mitos in AC10061 (60.3 µm³).** v1 outputs:
`outputs/AC10061/v1_before_exclusion/`, `AC10061_mito_v1(_view)`, `objects_v1.csv`, `work/{stats,merge}_v1`.
Pages `outputs/AC10061/AC10061_{surface,cell_mitos}.html`. Temporary files (`work/pred`, `work/inst`) deleted 2026-11-27 (`process_cell.sh AC10061 cleanup_tmp`).

### Variant: all layers, soma mitos omitted (2026-11-27)

User request: "re-exporting the two visualizations but this time only excluding mitochondria from the soma but not
restricting to the IPL". Same procedure and settings, except region = cell ⊕ 1 µm in all layers
(`mito_boxes.py --no-layer-restrict`, files `region_all.npz` / `boxes_all.*`; the IPL is still stored for
`ipl_frac`) and no IPL keep rule (`merge --layer-frac 0`); the soma rule (< 50 % in the soma mask) is unchanged.
Run with `MITO_REGION=all src/scripts/process_cell.sh <cell> boxes infer assemble render` (segments and cleanup are
shared with the IPL version). Outputs are separate, so the IPL version is kept untouched: repo
`outputs/<cell>/mito_all_layers/` (boxes, renders, meshes, `run_dir.txt`, logs), page
`outputs/<cell>/<cell>_cell_mitos_all_layers.html`, run dir `/data/outputs/2026-11-27-mcv-mito-<cell>-all-layers`.
The model is not validated outside the IPL (Section 6); the user asked for these mitos anyway.

| | GC5521 | AC10061 |
|---|---|---|
| Boxes / voxels | 84 / 13.8 G (IPL: 68 / 11.6 G); planning 78 s | 230 / 26.3 G (IPL: 230 / 26.3 G); planning 262 s |
| Inference + watershed | 1 batch, 336 jobs, 912 s, none failed | 2 batches, 920 jobs, 968 + 858 s, none failed |
| Objects | 38,675 pieces → 36,471; 4,379 < 50 voxels; 4,026 soma objects omitted (81.0 µm³) | 49,544 → 46,963; 4,653 < 50 voxels; 1,078 soma (30.7 µm³) |
| Kept / **in cell** | 28,066 / **2,376 (189.6 µm³, median 0.046 µm³)** | 41,232 / **1,378 (62.6 µm³, median 0.039 µm³)** |
| of these ≥ 10 % in IPL | 1,660 (IPL version: 1,662) | 1,298 (IPL version: 1,297) |
| new, < 10 % in IPL | 716 (33.0 µm³, median 0.024 µm³): axon and dendrites outside the IPL | 80 (2.3 µm³, median 0.021 µm³) |

The in-cell mitos with ≥ 10 % in the IPL match the IPL version, as expected. GC5521: 10 in-cell mitos have their
centre in the soma mask but only 37–50 % of their voxels in it (kept by the 50 % rule, 0.16 µm³). The "dendrites"
close-up of `mito_meshes.py` (5th–95th percentile of mito centres) now includes most of the GC5521 axon, so it is not
a close-up for that cell.
Pages (private artifacts): GC5521 https://claude.ai/artifact/Kb1CYWBMoeNvUNicfHeYCH, AC10061
https://claude.ai/artifact/PSA9TsPQW4smbKojmGWf28. Temporary files (`work/pred`, `work/inst`, 823 GB) deleted
2026-11-27 after the user's check (`MITO_REGION=all process_cell.sh <cell> cleanup_tmp`).

### Combined cell + mito WebKnossos dataset (2026-11-27)

WebKnossos shows one segmentation layer at a time, so `src/scripts/cell_mito_dataset.py` writes the cell and its
mitos both as tinted color masks and as segmentation layers (user chose this, "option 4", over an annotation zip or
a dataset linking the full segmentation). Dataset `<cell>_cell_mito` in the all-layers run dir (mito version: all
layers, soma mitos omitted; user):

| Kind | Layer | Content |
|---|---|---|
| color | `cell_<cell>_mask` (uint8) | 255 on the cell's supervoxels + soma-fill segments (fill voxels not included; user); default on, tint (0, 200, 255), alpha 35 |
| color | `mito_<cell>_mask` (uint8) | 255 on the cell's mitos; default off, tint magenta, alpha 70 |
| segmentation | `cell_<cell>` (uint64) | the cell's voxels with their original `mutex_watershed_1_1_1` ids; default off |
| segmentation | `cell_<cell>_whole` (uint8) | whole cell = id 1, for a one-click ad-hoc mesh of the whole cell; default off |
| segmentation | `mito`, `mito_<cell>` | copies from `<cell>_mito_all_layers`; `mito_<cell>` default on |

Written over the mito run's boxes, mags 1 to 16-16-8 by striding. `_view` copy: EM linked from GPFS, and for
`cell_<cell>` the segmentation's meshfile linked from GPFS (precomputed per-supervoxel meshes; valid because the ids are
the original ones; untested whether WebKnossos accepts the absolute attachment path). Checks: no cell voxel on a box
face without a neighbouring box (both cells), read-back equal to the source segmentation on a test slice
(`outputs/GC5521/mito_all_layers/cell_mito_dataset_check.png`), cell-mito volume equal to the export.
GC5521: 3,826 ids, cell 2,681 µm³, 62 s; 0.65 µm³ of the cell's mitos lie outside the cell mask (edges on neighbouring
supervoxels). AC10061: 1,441 ids, cell 1,353 µm³, 126 s. User check (2026-11-27): ad-hoc mesh of `cell_<cell>_whole`
takes "a few minutes max, all good".

**Precomputed whole-cell mesh (2026-11-28, user request):** `src/scripts/whole_cell_meshfile.py`
(`mito_cell_vis.meshfile_write`) writes meshfile `whole_cell` for `cell_<cell>_whole` (id 1) in both copies,
`./cell_<cell>_whole/meshes/whole_cell` (attachment in `datasource-properties.json`). No remeshing: the Draco
fragments of the cell's ids in the `mutex_watershed_1_1_1` meshfile are decoded, merged per fragment position (all
segments share one grid: chunks of 1024 model units at mag 4-4-2, origin 0, 1 LOD) and re-encoded (16-bit
quantisation over the chunk, as in the source; ~1 nm), stored under id 1 with `n_buckets` = 1, same codecs and
attributes as the source. Internal faces between supervoxels and the soma-fill segments' meshes are kept.
GC5521: 3,826 ids, 20 fragments, 2.43 M faces, 6.6 MB, 5 s. AC10061: 1,440 of 1,441 ids (1 has no mesh),
31 fragments, 1.82 M faces, 5.7 MB, 2 s. Checked by decoding with `mito_cell_vis.meshfile` (face counts equal, bounds
within 0.4 nm) and renders `outputs/<cell>/mito_all_layers/<cell>_whole_cell_meshfile.png`. User check (2026-11-28):
the precomputed meshes work in WebKnossos ("looks great").

### Deck media (2026-11-30, request `~/gits/mito-slides/docs/media-request.md`)

Movies and stills for the group-meeting deck, from the existing meshes (IPL mitos, soma mitos omitted), in
`outputs/deck_media/` with a `README.md` (one line per file, for captions and caveats). `src/scripts/deck_media.py`
(`mito_cell_vis.movie`, tests `tests/test_movie.py`): orthographic camera along the oblique direction, z down on
screen; turntable = one turn about z at a close shot (first frame = poster = oblique view), then zoom out to the whole
cell, hold, zoom back in (20 s, loops; first version 30 s, user asked for faster). Rendered at 3840 × 2160 and box-filtered to 1920 × 1080, scale bar drawn with
Pillow (dynamic, from the parallel scale), H.264 two-pass at 2.5 Mb/s. 16 worker processes × 8 llvmpipe threads:
600 frames in 22–35 s, encoding 4 s.

| File | Shot | Size |
|---|---|---|
| `V1_GC5521_turntable_ipl.mp4` (+ `_poster.png`) | arbor (5th–95th percentile box of mito centres + 5 µm, framed for all angles, 94 µm high) → whole cell (209 µm) | 6.2 MB |
| `V2_AC10061_turntable_ipl.mp4` (+ `_poster.png`) | primary dendrites at (20900, 30600, 3100), 44 µm high → whole cell (249 µm); scale bar lower right | 6.2 MB |
| `V3_AC10061_flight_ipl.mp4` (+ `_poster.png`; extra, user 2026-11-30) | orthographic flight along the dendrite from end node 472556 (11806, 35205, 3024) to the soma, 228.5 µm, 20 s (16 s travel, 4 s zoom out), field 20 µm high | 6.4 MB |
| `V3b_AC10061_flight_60fps_ipl.mp4` (+ `_poster.png`; extra, user) | as V3 at 60 fps, field 26 µm high | 6.4 MB |
| `V4_AC10061_flight_first_person_ipl.mp4` (+ `_poster.png`; extra, user) | first-person (perspective) flight along the same path, 5 µm above the dendrite, climbing over crossing branches; rises at the soma; no scale bar | 6.4 MB |
| `S1_GC5521_dendrites.png` | arbor 36 µm from the soma, centre (32044, 34614, 2644), field 22 µm high, **not clipped**, 5 µm bar | 1.3 MB |
| `S1_GC5521_whole.png`, `S1_AC10061_whole.png` | whole cell, oblique, 50 µm bar | 0.2 MB each |

The U2 WebKnossos captures are the user's. Frame-to-frame differences show no popping from the unsorted translucent
cell surface (no depth peeling). Frames kept in `outputs/deck_media/work/<name>/frames/` (0.5 GB) for re-encoding.
**Flight** (`deck_media.py flight`, `movie.flight_path`): skeleton path from the leaf nearest `--tip-vox` to the node
nearest the soma centre (shortest path along the NML edges, scipy dijkstra), resampled at 0.25 µm. Orthographic
tracking shot: focal point = path smoothed with σ = 4 µm; view 35° off the layer normal (PCA of the skeleton nodes
within 200 µm of the soma; ≈ z for AC10061), screen-right = travel direction projected into the layer and smoothed
with σ = 35 µm (σ = 15 µm turned the view at up to 50°/s; 35 µm keeps it ≤ 18°/s). Chosen path: of AC10061's long
tip-to-soma paths, 228 µm, flat (16 µm change in depth) and with the most mitos within 1.5 µm (~200); the longest
paths (545 µm) belong to the process that dives ~120 µm in depth to the volume edge.
Fixes after the user's check ("a pause and then a jump in the very beginning"): no hold; camera parameters interpolated
continuously along the path (snapping to 0.25 µm samples made slow moves stutter); smoothing pads the path by point
reflection, so the camera does not slow down near the ends.
**First person** (`--mode first_person`, `movie.first_person_path`): perspective camera 5 µm above the smoothed path
(σ = 6 µm) on the side of the orthographic views' camera, looking 10 µm ahead, screen-up = that side (no roll); stops
30 µm before the soma centre (flying on went through the thick primary dendrite and its mitos), then rises 20 µm and
pulls back 10 µm while turning to the soma. A branch crossing 5 µm above the path filled the screen for ~5 frames
(frame-difference spike 10× the median): the camera now keeps ≥ 2 µm from the cell's mesh vertices (lowest allowed
height per sample, max filter ±8 µm, Gaussian σ 2 µm; up to 8.8 µm here). No scale bar in perspective.
**Smoothness (user: V3 looks "slightly blurry and flashy", V4 not):** measured with optical flow (scikit-image
`optical_flow_ilk`) and PSNR against the rendered frames. Not compression (V3 44.8 dB, V4 39.2, V1 36.6; edges kept),
but uniform on-screen motion: in V3, 97 % of the content moves together at a median 27 px/frame (crosses the frame in
2.4 s; rule of thumb ≥ 5–7 s), which smears on a sample-and-hold display when the eye tracks it and strobes for thin
lines on white. V4 moves 21 px/frame but radially, slowly where the viewer looks; V1 6 px/frame. Fix **V3b**: 60 fps
+ field 26 µm → 10 px/frame at the same 2.5 Mb/s (6.4 MB, PSNR 43.6 dB; 1080p60 needs H.264 level 4.2). Motion blur
(mean of frame pairs) gained only 0.9 dB at equal size, not used. Guideline for orthographic pans: ≲ 10 px/frame.
**Playback (2026-11-30):** V3b showed irregular jumps (every 0.5–2 s) in Ubuntu's "Videos" (Totem/GStreamer) but
played smoothly in Windows Media Player. The file was checked: 1200 frames at even 1/60 s timestamps, keyframes every
4.2 s, decoded frames match the rendered frames 1:1 (PSNR 41–51 dB, no quality pulses), and on-screen motion
10.1 ± 0.6 px/frame with no spikes. So the jumps are dropped frames in that player (likely software decoding of
1080p60), not the file. Before the talk, test 60 fps movies in PowerPoint on the presentation laptop with the projector
attached (60 Hz; a 50 Hz or mirrored display can judder); fall back to the 30 fps V3 if needed.
Clipping a close-up to a cube (first `S1_GC5521_dendrites`, 25 µm cube at (31718, 33572, 2638)) leaves floating pieces
where branches leave and re-enter the cube; the user disliked them, so close-ups are framed without clipping
(`--size-um 0 --half-h-um`). Superseded files in `outputs/deck_media/previous/`.

## 4. Decisions

- 2026-11-26 (user): soma holes are filled by adding interior segments; a 3D voxel fill is also acceptable.
- 2026-11-27 (user): combined WebKnossos dataset per cell (`cell_mito_dataset.py`): cell and cell mitos each as a color mask and a segmentation layer, all-layer mitos only, soma-fill segments in the cell mask but not the fill voxels, a whole-cell single-id layer for meshing, meshfile linked from GPFS in the viewing copy.
- 2026-11-27 (user): additional export of both cells without the IPL restriction, soma mitos still omitted (variant `MITO_REGION=all`, stage 3). The IPL exports are kept unchanged next to it.
- 2026-11-27 (user): mito export restricted to the IPL using retinal layers v4 (region and object rule in stage 3); storage for tight boxes is acceptable. Object rule: a mito is kept if ≥ 10 % of its voxels are in the IPL (user, changed from 50 %); this applies to mitos only, the cell is always shown whole.
- 2026-11-27 (user): segments of a tree = the id at each node only. The `RAG manual:`/`RAG root: seg=` comment ids come from a supervoxel-merging script that may be buggy (all 22 disagreeing ids in GC5521 name neighbouring segments, incl. 4 block-cut neighbour pieces); they are reported, not used (`cell_segments.py --add-comment-ids` restores the old rule). Nodes on id 0 take the nearest non-zero voxel within ±(4, 4, 1) voxels, preferring ids already hit by the tree. Replaces the 2026-11-26 rule (node ids ∪ comment ids).
- 2026-11-26: mitos are exported per cell in this repo, not by the whole-IPL export (boxes refined 2026-11-27, stage 3).
- 2026-11-26: mito model is v11 se2 (4-seed mean) as in `mito_model.md`. The `ign_s*` models are not used (not fully tested).
- 2026-11-26: viewing copies may link the full EM through absolute GPFS paths (precedent: retina-layers viewing copy). Claude writes inferred `/gpfs` paths into metadata but never accesses them.
- 2026-11-26: output directories in `/data/outputs` are named `YYYY-MM-DD-mcv-<description>`.
- 2026-11-26: project venv `~/venvs/mito-cell-vis`; rendering with vtk-osmesa (CPU).
- 2026-11-26: `CLAUDE.md` holds rules, this file holds dataset facts and state.
- 2026-11-26: `mutex_watershed_1_1_1` is the segmentation to use. Do not use the `_mergecorr_261116` or `-split-by-…` layers unless asked.
- 2026-11-26: the tissue mask comes from `/data/inputs/Retina_macaque_MEA_REIMAGE-masks`.
- 2026-11-26: skeleton annotations go in `outputs/annotations/`, not tracked in git.
- 2026-11-26: no experiment notes per run. Visualisation trials are recorded in Section 5.
- 2026-11-27 (user): segments confirmed wrong by the user are shifted to a neighbouring supervoxel if one plausibly continues the neurite, otherwise removed (mergers in the segmentation); per cell in `outputs/<cell>/exclude_segments.txt`.
- 2026-11-25 (inherited from organelles): retinal layers v4 is the reference for layer membership.

## 5. Visualisation options tried

One row per approach. Record the packages and versions used.

| Date | Method / packages (versions) | Data and ROI | Result, problems | Output (`outputs/…`) |
|---|---|---|---|---|
| 2026-11-26 | PyVista 0.49.3 offscreen; vtk 9.7.2 (X11, EGL) vs vtk-osmesa 9.3.1 | Test sphere only | vtk 9.7.2 segfaults (X11 no display; EGL on MIG). vtk-osmesa works on the CPU, 0.5 s for a 1600 × 1200 smooth-shaded sphere. | (smoke test, deleted) |
| 2026-11-26 | Meshfile meshes (DracoPy 2.2.0, mmh3 5.3.1) → PyVista 0.49.3 / vtk-osmesa 9.3.1, flat shading, orthographic xy/xz/yz + oblique, per-segment random colours or uniform, skeleton overlay | GC5521, 697 segments, 2.65 M faces | Whole run 11 s (renders ~0.5 s each at 2400 × 1800). Clear picture of dendrites, soma and axon. Oversegmentation visible as colour patches; block-cut soma pieces and missing pieces show as flat squares. | `outputs/GC5521/*.png` |
| 2026-11-26 | As above + soma fill (scipy 1.17.1 EDT morphology, scikit-image 0.26.0 marching cubes) and soma close-ups (`clip_box`) | GC5521 soma, before / filled / filled without the 4 suspected mergers | Excluding the suspects removes the box-shaped pieces; the fill shows through the surface unless kept 0.3 µm inside. Close-ups 5 µm scale bar. | `outputs/GC5521/*_filled*.png`, `*_soma_*.png` |
| 2026-11-27 | As above, node-only segment set (675 segments) + soma fill | GC5521 | No box-shaped neighbour pieces left; dendrites and axon continuous at full-cell scale. | `outputs/GC5521/*_nodeonly.png` |
| 2026-11-27 | Interactive HTML page: three.js 0.160.0 (jsDelivr, ES modules), orthographic camera + TrackballControls; meshes decimated per segment with VTK quadric decimation (pyvista 0.49.3), uint16-quantised, gzip + base64 inline, decoded with `DecompressionStream` | GC5521, 675 segments, 2.03 M → 0.50 M faces | 4.1 MB self-contained page (needs internet for three.js). Segment / uniform colours, skeleton overlay, xy/xz/yz/oblique presets, scale bar, axis triad, click → segment id + mag-1 position. Built in ~10 s. Not checked in a browser by Claude (no headless browser on the node); JS syntax checked with node. | `outputs/GC5521/GC5521_surface.html` (`src/scripts/cell_web_viewer.py`) |
| 2026-11-27 | Mitos + see-through cell: scikit-image 0.26.0 marching cubes of Gaussian-smoothed masks (mag 1), VTK quadric decimation 80 %; PyVista 0.49.3 / vtk-osmesa 9.3.1, cell opacity 0.22 | GC5521, 2,761 mitos (4.2 M faces), full cell and dendrite close-up | **Depth peeling with vtk-osmesa drops translucent geometry entirely** (0 pixels): render without it (opaque first, VTK default ordering). Renders ~30 s. | `outputs/GC5521/mito/GC5521_mitos_*.png` (`src/scripts/mito_meshes.py`) |
| 2026-11-27 | WebKnossos dataset with cell + mitos together (`cell_mito_dataset.py`; webknossos 4.3.3, zarr3): uint8 color masks with `defaultViewConfiguration` tints next to segmentation layers, since WebKnossos shows one segmentation layer at a time | GC5521, AC10061 (all-layer mitos) | Written and checked numerically and on a matplotlib preview slice; user: whole-cell ad-hoc mesh in a few minutes, "all good". | `/data/outputs/2026-11-27-mcv-mito-<cell>-all-layers/<cell>_cell_mito(_view)`, `outputs/GC5521/mito_all_layers/cell_mito_dataset_check.png` |
| 2026-11-27 | HTML viewer with mitos (`cell_web_viewer.py --mitos`), mitos decimated further (85 %) | GC5521: cell 0.50 M + mitos 0.63 M faces | 9.4 MB page; cell solid / see-through / hidden, mitos toggle, click → mito id (layer `mito_GC5521`), volume, position. JS syntax checked with node; not opened in a browser by Claude. | `outputs/GC5521/GC5521_cell_mitos.html` |
| 2026-11-30 | Movies for the deck (30 s, then 20 s on request; plus a flight along an AC10061 dendrite): PyVista 0.49.3 / vtk-osmesa 9.3.1 frames (orthographic, 2× supersampled, numpy box filter), Pillow 13.0.0 scale bar, ffmpeg 9.0.2 (imageio-ffmpeg 0.8.1) libx264 two-pass | GC5521, AC10061 (IPL mitos): turntable + zoom out/in, 30 s, 1080p; 3 stills | ~1 s per 4K frame per worker; a movie in < 1 min with 16 workers; 20 s at 2.5 Mb/s = 6.2 MB, compression artefacts not visible on decoded frames. AC10061 mitos are thin and show as streaks even at a 44 µm field. A close-up clipped to a cube shows floating crop pieces; unclipped orthographic close-ups at the arbor periphery do not. | `outputs/deck_media/` (`src/scripts/deck_media.py`) |

## 6. Open questions

Raise these when they become relevant. Move answered ones to Section 4 with a date.

- **Deliverables:** stills, movies, interactive 3D (which viewer?), WebKnossos datasets, or a mix?
- **Which cells:** specific skeleton trees or cell types, how many, and which retinal layers?
- **Skeleton source:** which NMLs will be in `outputs/annotations/`? Is the `nodes_with_labels.pkl` table the same annotation, and were `_mergecorr_261116` / `-split-by-6afad4c8…` made from these skeletons?
- **Merger handling:** how to treat segments shared by several trees (drop, give to the tree with the most nodes, flag).
- **Mitochondria outside the IPL:** the model is not validated there. The user asked for the all-layer variant (2026-11-27); the outside-IPL mitos (mostly the GC5521 axon) have not been checked against the EM yet.
- **Segment ID handling for rendering and export:** relabel per cell (compact ids + lookup table) or keep the original uint64 ids where the tool allows it.
