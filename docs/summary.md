# Summary for presentations

A summary of this project for slide decks and talks, written for a separate presentation repo that refers to
this repo and to `~/gits/organelles`. It covers the story, the workflow, the steps with Claude, and the
final products with their file locations.

How this file relates to the others:
- `docs/plan.md` holds the full facts and the current state.
- `CLAUDE.md` holds the rules Claude works under.
- This file only picks out what a talk needs. Update it when a new cell is finished or the workflow changes.

State as of 2026-11-27: two cells finished, GC5521 (ON midget ganglion cell) and AC10061 (amacrine cell, NML group "Stellate Wavy"), each in two versions: mitos restricted to the IPL, and mitos in all layers (soma mitos omitted in both).

## 1. One-slide pitch

Macaque retina, serial-section multi-beam SEM (16 × 16 × 35 nm voxels, ≈ 817 × 1062 × 200 µm). The work started
from five existing resources:
- the EM itself
- skeletons traced by the user in WebKnossos
- an automatic oversegmentation (`mutex_watershed_1_1_1`, uint64 supervoxels)
- a mitochondria model from the organelles project
- a retinal-layer segmentation, also from the organelles project

This project combines them into per-cell visualisations: the cell's surface built from supervoxels, its
mitochondria restricted to the IPL, and the mitochondria assigned to the cell. The outputs are renders,
interactive 3D web pages and WebKnossos datasets, including one per cell where the cell, its mitochondria and
the EM can be viewed together.

There is no new model training. This is integration and visualisation of existing data, done in about two
days (2026-11-26 to 27) with Claude Code working inside a sandbox on an HPC GPU node. Once the procedure was
fixed, a new cell is processed with one command (`src/scripts/process_cell.sh <cell>`, about 45–60 min of
jobs).

## 2. How the repos fit together

```
organelles (dependency, not modified)            mito-cell-vis (this repo)
-------------------------------------            ---------------------------------------------
mito model v11 se2 (4 seeds)    ───────────────► per-cell inference on tight IPL boxes
  predict_boxes.py, instance_methods (lt_ws_geo)   (mito_boxes, mito_instances, mito_assemble)
retinal layers v4 (organelles.retina_layers) ──► IPL restriction of boxes and mito keep rule
wk_read, paths.check_output_path            ───► read-only input access, output path guard

/data/inputs (read-only): EM, mutex_watershed_1_1_1 + meshfile, tissue mask
outputs/annotations/*.nml (user skeletons, untracked)
```

- **organelles** trained and validated the mito model (IPL only) and produced the retinal layers. See
  `~/gits/organelles/docs/mito_model.md` and `~/gits/organelles/docs/retina_layers.md`.
- This repo uses organelles' code from its own venv (`~/venvs/mito-cell-vis`) and organelles' inference
  scripts from `~/venvs/cnedl`. Nothing is installed into or written into organelles.
- An earlier plan was to export mitos for the whole IPL. It was replaced by per-cell exports, which need much
  less inference: 11.6 G voxels for GC5521 versus the whole IPL.

## 3. Workflow (final per-cell procedure)

`src/scripts/process_cell.sh <cell> [steps]`. Each step is a separate job under the 30-minute limit on the node.

| Step | What happens | GC5521 | AC10061 |
|---|---|---|---|
| 1 `segments` | Read the NML. The supervoxel id at each node defines the cell (nodes on boundary voxels are snapped to the nearest non-zero voxel). Precomputed meshes come from the meshfile (custom reader, Draco). The first renders are made. | 977 nodes → 675 segments | 1,091 nodes → 1,041 segments |
| 2 `cleanup` | The block-face check flags suspected mergers for the user. The soma is filled (interior organelle segments + voxel fill) and a soma mask is saved. | soma 1,547 µm³ | 2 suspects; soma 464 µm³ |
| 3 `boxes` | Region = cell ⊕ 1 µm ∩ IPL ⊕ 2 µm (retinal layers v4), with one tight box per 1024³ shard. | 68 boxes, 11.6 G voxels | 230 boxes, 26.3 G voxels |
| 4 `infer` | 4 models × boxes on 32 MIG slices (8 × RTX PRO 6000 Blackwell). A mean + geodesic watershed per box starts as soon as its predictions exist (24 CPU processes). Large cells are split into batches of about 15 min. | 272 jobs, 10 min + 2 min | 920 jobs, 2 batches × ~15 min |
| 5 `assemble` | Per-box stats (32 processes). Pieces are merged across box faces. A mito is kept if it has ≥ 50 voxels, ≥ 10 % in the IPL and < 50 % in the soma. It is assigned to the cell if it lies on the cell's segments. The step writes a WebKnossos dataset. | 23,093 kept, **1,662 in cell (156.7 µm³)** | 38,970 kept, **1,297 in cell (60.3 µm³)** |
| 6 `render` | Mito meshes and renders, plus two interactive HTML pages. | | |
| 7 `cleanup_tmp` | Deletes the predictions and watershed intermediates after the user's check. | 239 GB freed | 539 GB freed |
| + `cell_mito_dataset.py` | Optional, run separately: a WebKnossos dataset with the cell and its mitos viewable together (Section 5). Done for the all-layer variant. | 62 s | 126 s |

The user checks the results between steps. Claude reports suspected mergers with WebKnossos positions. The user
confirms or rejects each one. Confirmed wrong segments go into `outputs/<cell>/exclude_segments.txt` and the
pipeline is rerun from `segments`. Reruns skip inference whenever the old region covers the new one.

Diagram-friendly view:

```
NML skeleton ─► node supervoxel ids ─► cell meshes ─► merger check ◄──► user (WebKnossos / 3D page)
                                          │
                                          ├─► soma fill + soma mask
                                          ▼
retinal layers v4 ─► IPL region ─► tight boxes ─► 4-model inference (32 MIG) ─► mean ─► watershed
                                                                                          │
                       face merge ─► keep rules (size, IPL ≥ 10 %, not soma) ─► assign to cell
                                                                                          │
                       WebKnossos dataset   ◄─────────────┬──────────────►  renders + HTML viewer
```

## 4. Working with Claude: steps worth showing

User prompts below are quoted verbatim from the session transcripts in
`~/.claude/projects/-claude-home-gits-mito-cell-vis/*.jsonl`:
- `88fa90df…` and `a781cd0c…`: setup on 2026-11-26.
- `a603a2cf…`: the main session, 2026-11-26 to 27.

### 4.1 Setting the rules first (2026-11-26)

> "Can you analyze `CLAUDE.md` and the referred repos / directories / instructions and find any issues with
> `CLAUDE.md` or suggest any layout or plan changes?"

- Claude checked every referenced path and dataset against the metadata. It found wrong paths, section
  numbering issues and an unrun whole-IPL export.
- It proposed splitting the files: `CLAUDE.md` holds the rules, `docs/plan.md` holds the facts and the state.
- The user answered in short numbered replies (for example "5. Yes, this is the precedent…"), and each answer
  became a rule or a decision in the plan.
- Rules that shaped the later work:
  - `/data/inputs` is read-only, and every output path is checked in code.
  - Jobs stay under 30 min, and Claude never uses Slurm.
  - Claude never accesses `/gpfs`, but may write inferred GPFS paths into viewing copies.
  - Segment ids are uint64 (never cast to float or uint32), so ids are relabelled before VTK.
  - Claude cannot see WebKnossos, so it asks for screenshots.
  - Claude may commit, but never pushes.

### 4.2 First renders (2026-11-26)

> "Can you start by ingesting the nml in annotations and try rendering a 3D view (plus some static image views)
> of all the segments from the segmentation that intersect those nodes?"

- Claude looked for an existing tool before building one, as `CLAUDE.md` asks: the segmentation's precomputed
  meshfile. It wrote a reader for it. The bucket hash convention was not documented, so Claude found it
  empirically and pinned it with a test.
- Headless rendering crashed with the standard vtk wheel (no X11; EGL fails on MIG slices). Claude switched to
  `vtk-osmesa` on the CPU. A full-cell render takes about 0.5 s.
- Claude looks at its own PNGs before reporting. In the first GC5521 renders it noticed flat squares at the
  soma.

### 4.3 Finding mergers and changing the rule (2026-11-26 to 27)

- Claude traced the flat squares to the blockwise segmentation (512³ blocks). It built a detector, "exposed
  block-face area", and wrote the suspects with WebKnossos positions to a markdown file at the user's request
  (`outputs/GC5521/merger_check.md`).
- The user then questioned the underlying rule:
  > "I don't understand, for example, why 31245769801 is included, when the node is placed over 31245769806.
  > The comments are based on a supervoxel merging script that may have had bugs. Is there a problem if we only
  > use the supervoxel id at the exact node location?"
- Claude analysed the comment ids. All 22 that disagreed with the node's own voxel named neighbouring
  segments, including the 4 suspects. It switched to the node-only rule, and the suspects disappeared.
  Before/after figures are listed in Section 5.

### 4.4 Making inference cheap (2026-11-27)

> "…maybe there is a way to create smaller bounding boxes or masks so that inference is only run over tighter
> bounding boxes around the cell segments?"

- Claude proposed tight per-shard boxes around the dilated cell.
- The user added: "let's restrict the export to the IPL using the retinal layers… please run the timing test".
- Claude timed 2 boxes, fitted a cost model (19 s per job + windows / 190 it/s) and projected the full run at
  about 9 min on 32 MIG slices. The actual run took 10 min, with no failed jobs.
- The cost model later split AC10061 into 2 batches automatically. A single batch would have exceeded the
  30-min limit.

### 4.5 An interactive viewer on request (2026-11-27)

> "Before we proceed, is there a way you can build a 3D visualization of just the cell surface that I can
> interact with (like an html static page)?"

- Claude built a self-contained three.js page (4 MB) and published it as a private Claude artifact.
- The page decimates the meshes and embeds them as compressed uint16 data. It offers view presets, colour
  modes and skeleton overlay, and a click shows the segment id and the mag-1 position.
- The same generator later added mitochondria and see-through and hidden modes for the cell.
- A bug report from the user: "there's text in the middle 'Loading cell surface...' that never goes away". The
  page relied on a CSS rule that only the artifact host provides. Claude fixed it in the page itself.

### 4.6 Scientific judgement calls stay with the user

- **Rules the user changed:**
  - The IPL keep rule went from 50 % to 10 % ("this is only for the mitochondria, I want to keep the whole
    cell").
  - Soma mitos are omitted. Claude had flagged about 850 tiny objects in the soma, where the model was never
    trained, and offered to drop them.
  - Temporary files are deleted only after the user's check: "Wait on deleting the temp files".
- **Locking the procedure:** "Everything looks great. Please update the plan that this is the 'final
  procedure'… Then process another cell… the same exact way." Claude wrote `process_cell.sh` and ran AC10061
  with it end to end.
- **AC10061 mergers:**
  - Claude flagged 2 block-shaped segments. Both had nodes on them, so the node-only rule did not catch them.
  - The user confirmed them in the 3D page: "If you think they might belong in a neighboring supervoxel, then
    shift there. Otherwise… just remove them."
  - Claude checked whether any neighbouring supervoxel continued the neurite. None did, so it removed both and
    added the per-cell exclusion file. The procedure did not otherwise change.

### 4.7 A second export variant (2026-11-27)

> "I had a request for re-exporting the two visualizations but this time only excluding mitochondria from the
> soma but not restricting to the IPL. If everything is clear, please proceed with the exports exactly like last
> time for the two provided annotations. Please either backup or rename the previous exports so that both version
> are kept."

- Claude added the variant as a switch (`MITO_REGION=all`) rather than a new procedure: region = cell ⊕ 1 µm in
  all layers, no IPL keep rule, same soma rule. The defaults still give the IPL procedure.
- Both versions are kept: the new outputs have their own names (`mito_all_layers/`, `*_all_layers`), and the IPL
  outputs were not touched.
- Both cells ran end to end in about 1 h (3 inference batches, none failed). Mitos with ≥ 10 % in the IPL matched
  the IPL version to within 2 objects. GC5521 gained 716 mitos, mostly in its axon; AC10061 gained 80.

### 4.8 Cell, mitos and EM together in WebKnossos (2026-11-27)

> "Can you remind me if there is a webknossos version that I could view the segmentation and mitos together in?
> If not, can you enumerate options and suggest a best method for this? […] The most ideal version would have
> either the cell and the mitochondria viewable at the same time (as well as the raw EM color layer) meaning one
> of them would have to be another color layer (for the cell, or for all mitos in the cell). If this is not
> available, do not do anything yet, but list options and give your suggestion for the best option."

- The problem: WebKnossos shows only one segmentation layer at a time, and the cell existed only as supervoxel ids
  inside the full oversegmentation. No existing dataset showed the cell and its mitos together.
- Claude checked what existed, built nothing, and listed four options:
  1. a loadable annotation zip, as for the mito evals
  2. separate datasets, as before
  3. a new dataset linking the full segmentation
  4. a new per-cell dataset with extra layers (recommended)

  The user chose option 4 ("option 4 is perfect").
- The user then asked: "Could the mesh be rendered for the whole cell (all the supervoxels) in the 3D view, or
  would this require remeshing?"
  - Claude's answer: no remeshing is needed. The segmentation's existing meshfile stays valid if the original ids
    are kept, but WebKnossos loads meshes one segment at a time, and the cell has hundreds of supervoxels plus
    thousands of soma-fill segments.
  - So Claude proposed an extra layer with the whole cell as a single id, for one-click ad-hoc meshing.
  - The user pasted the apptainer bind lines, which gave the segmentation's GPFS location for linking its
    meshfile.
- **Result** (`src/scripts/cell_mito_dataset.py`, about 1–2 min per cell): the cell and its mitos are each written
  as a tinted color mask and as a segmentation layer. The dataset opens as EM + cyan cell overlay + clickable mitos.
  The user reported that the whole-cell ad-hoc mesh took "a few minutes max, all good".
- Follow-up (2026-11-28): "I had a request for the pre-computed meshes […] Can you add these for both cells and
  I'll test that they work in webknossos?" Claude wrote a precomputed meshfile `whole_cell` for
  `cell_<cell>_whole` by merging the existing per-supervoxel Draco meshes into one segment (no remeshing;
  `src/scripts/whole_cell_meshfile.py`, a few seconds and ~6 MB per cell). Decoded and rendered for checking:
  `outputs/<cell>/mito_all_layers/<cell>_whole_cell_meshfile.png`. The user confirmed they work in WebKnossos
  ("looks great").
- Claude checked the dataset itself before the user saw it:
  - no cell voxel lies outside the written boxes
  - read-back on a test slice equals the source segmentation (uint64 ids kept)
  - the cell-mito volume equals the export
  - a matplotlib preview of the default view (`outputs/GC5521/mito_all_layers/cell_mito_dataset_check.png`)

### 4.10 Movies for the deck (2026-11-30)

- The deck project wrote a media request with specs; the user's prompt: "Please refer to
  ~/gits/mito-slides/docs/media-request.md for a prompt and request for media for a presentation covering this
  project. If there are questions or unclarities, please ask before proceeding. Otherwise generate all of them except
  the U2_* as I understand these are screen captures that I need to generated."
- Claude chose a turntable at the dendritic arbor followed by a zoom out to the whole cell, since at whole-cell scale
  (GC5521 axon, AC10061 400 µm arbor) the mitos are too small to see. It checked test frames, timed the render
  (~1 s per 4K frame on the CPU, < 1 min per movie with 16 workers) and checked decoded frames for compression
  artefacts and frame-to-frame jumps before reporting.
- First feedback from the user: "Can we speed the turntables up, maybe shorten to about 20 s each? [...] I don't like
  the location for `S1_GC5521_dendrites.png` mostly because there are some floating supervoxels in the top left."
  Claude re-rendered the movies 1.5× faster (20 s). It showed that the floating pieces came from clipping to a cube:
  the same view without the clip has them joined to their branches. The new close-up is a different, less crowded
  spot (36 µm from the soma) framed without clipping.
- Result: two 20 s 1080p movies (6.2 MB each) and three stills, `outputs/deck_media/` (Section 5).
- An extra movie, not requested by the deck: "Can you pick one of the longer neurite segments for AC10061 and make a
  move that flies along the segment from the end up to the soma? Again time should be 20 seconds or less." Claude
  ranked the skeleton's tip-to-soma paths, took a flat 228 µm dendrite with ~200 mitos along it (the longest path
  dives 120 µm in depth to the volume edge) and made a tracking shot along it: 20 s, field 20 µm high, ending in a
  zoom out at the soma. It measured the camera's turning rate and smoothed the direction until the view turned at
  most 18°/s.
- Follow-up: "there's a pause and then a jump in the very beginning. Can you fix that? Can you try another version
  that's done in full flight mode, i.e., from a first person point of view flying along the top of the neurite and
  seeing it come towards the camera and then pass below?" Claude found the cause in the frame-to-frame differences
  (the camera snapped to 0.25 µm path samples, so at low speed it moved every other frame) and made the camera move
  continuously from the first frame. For the first-person version, the same check showed the camera flying through a
  branch that crosses above the path; the camera now climbs over anything closer than 2 µm, and the flight ends
  30 µm before the soma with a rise to look down at it.
- The user found V4 "spectacular" and V3 "slightly blurry and flashy" and asked for a diagnosis. Claude measured
  on-screen motion and encoding quality: not compression, but the whole picture sliding at 27 px per frame. A 60 fps
  version with a slightly wider field (V3b, 10 px per frame) has the same file size (6.4 MB).

### 4.9 Honest limits and mistakes (good for a "what to watch for" slide)

- **What Claude cannot see:**
  - It cannot see WebKnossos, so the user did all WebKnossos checks.
  - It did not open the HTML pages in a browser (there is none on the node); it only checked the JavaScript
    syntax with node. The user found the stuck loading text.
- **Problems that came up and were fixed:**
  - Depth peeling in OSMesa silently dropped all translucent geometry, and the renders came out blank. Claude
    caught it by checking its own PNGs.
  - Clipping 21 M-face mito meshes was too slow, so Claude switched to per-mito decimation.
  - The first dendrite close-up crop included the axon.
  - Writing shard-unaligned zarr chunks needed `allow_unaligned=True`; this is safe here because each shard has
    one writer.
- The rules held in every step: no writes to inputs, no jobs over 30 min, no Slurm, no pushes.

## 5. Final products and figures

`outputs/` is gitignored. The images and pages exist only on disk under `~/gits/mito-cell-vis/outputs/`; copy
them into the deck repo rather than linking.

### Figures by slide topic

| Topic | GC5521 | AC10061 |
|---|---|---|
| Skeleton (input) | `outputs/GC5521/GC5521_dsx_nodecorr_CPv2_xy_skeleton.png` | `outputs/AC10061/AC10061_CPv2__copy__xy_skeleton.png` |
| Oversegmentation (colour per supervoxel) | `…_oblique_segments_nodeonly.png` (also `_xy_`, `_xz_`, `_yz_`) | `…_oblique_segments_nodeonly.png` |
| Uniform cell surface | `…_oblique_uniform_nodeonly.png` | `…_oblique_uniform_nodeonly.png` |
| Merger problem: before → after | `v1_nodes_plus_comments/…_oblique_segments.png` → `…_oblique_segments_nodeonly.png`; soma `…_soma_oblique_before.png` → `…_soma_oblique_nodeonly.png` | `v1_before_exclusion/…_oblique_segments_nodeonly.png` → `…_oblique_segments_nodeonly.png` |
| Merger evidence in EM | `outputs/GC5521/merger_candidates_em_slices.png` | — |
| Soma fill | `…_soma_xy_before.png`, `…_soma_xy_nodeonly.png` | same names |
| Inference boxes (IPL-restricted) | `outputs/GC5521/mito/boxes_IPL.png` | `outputs/AC10061/mito/boxes_IPL.png` |
| Mitos in the see-through cell | `outputs/GC5521/mito/GC5521_mitos_{oblique,xy,xz}.png` | `outputs/AC10061/mito/AC10061_mitos_{oblique,xy,xz}.png` |
| Mito close-up, dendrites | `…/mito/*_mitos_{oblique,xy,xz}_dendrites.png` | same |
| Mitos in all layers (variant) | `outputs/GC5521/mito_all_layers/GC5521_mitos_{oblique,xy,xz}.png` (axon mitos visible) | `outputs/AC10061/mito_all_layers/AC10061_mitos_{oblique,xy,xz}.png` |
| Inference boxes, all layers | `outputs/GC5521/mito_all_layers/boxes_all.png` | `outputs/AC10061/mito_all_layers/boxes_all.png` |
| Whole-cell mesh (precomputed meshfile, decoded) | `outputs/GC5521/mito_all_layers/GC5521_whole_cell_meshfile.png` | `outputs/AC10061/mito_all_layers/AC10061_whole_cell_meshfile.png` |
| Cell + mitos layers on EM (preview of the WebKnossos default view) | `outputs/GC5521/mito_all_layers/cell_mito_dataset_check.png` | — |
| Soma mitos: before → after | `outputs/GC5521/mito/v1/GC5521_mitos_oblique.png` → `outputs/GC5521/mito/GC5521_mitos_oblique.png` | — |
| **Deck media** (movies + stills, 1080p, white background, IPL mitos; captions in `outputs/deck_media/README.md`) | `outputs/deck_media/V1_GC5521_turntable_ipl.mp4` (+ `_poster.png`), `S1_GC5521_dendrites.png`, `S1_GC5521_whole.png` | `outputs/deck_media/V2_AC10061_turntable_ipl.mp4` (+ `_poster.png`), `S1_AC10061_whole.png`; extra: `V3_AC10061_flight_ipl.mp4` (flight along a dendrite to the soma), `V3b_AC10061_flight_60fps_ipl.mp4` (60 fps), `V4_AC10061_flight_first_person_ipl.mp4` (first person) |

### Interactive pages

The pages are self-contained HTML. They need internet access for three.js and open from a plain file. The
Claude artifacts are private until the user shares them.

| Page | File | Artifact |
|---|---|---|
| GC5521 surface | `outputs/GC5521/GC5521_surface.html` (4.1 MB) | https://claude.ai/artifact/7EpXd3uMj9LhYbE7iNeNMu |
| GC5521 + mitos | `outputs/GC5521/GC5521_cell_mitos.html` (8.4 MB) | https://claude.ai/artifact/Ba1HanK7DL86TaZWGDAf5F |
| AC10061 surface | `outputs/AC10061/AC10061_surface.html` (4.0 MB) | https://claude.ai/artifact/1kn2vJ32yjZPjSJ7vQZ56y |
| AC10061 + mitos | `outputs/AC10061/AC10061_cell_mitos.html` (6.5 MB) | https://claude.ai/artifact/CRnEW1Ktefnu9DsXiExtDo |
| GC5521 + mitos, all layers | `outputs/GC5521/GC5521_cell_mitos_all_layers.html` (9.6 MB) | https://claude.ai/artifact/Kb1CYWBMoeNvUNicfHeYCH |
| AC10061 + mitos, all layers | `outputs/AC10061/AC10061_cell_mitos_all_layers.html` (6.6 MB) | https://claude.ai/artifact/PSA9TsPQW4smbKojmGWf28 |

### WebKnossos datasets (`/data/outputs`)

| Dataset | Layers | Size |
|---|---|---|
| `2026-11-27-mcv-mito-GC5521/GC5521_mito` (+ `_view` with the EM linked from GPFS) | `mito` (all kept IPL mitos near the cell), `mito_GC5521` (cell's mitos) | 116 MB |
| `2026-11-27-mcv-mito-AC10061/AC10061_mito` (+ `_view`) | `mito`, `mito_AC10061` | 332 MB |
| `2026-11-27-mcv-mito-GC5521-all-layers/GC5521_mito_all_layers` (+ `_view`) | `mito`, `mito_GC5521` (all layers, soma omitted) | 156 MB |
| `2026-11-27-mcv-mito-AC10061-all-layers/AC10061_mito_all_layers` (+ `_view`) | `mito`, `mito_AC10061` (all layers, soma omitted) | 338 MB |
| `2026-11-27-mcv-mito-GC5521-all-layers/GC5521_cell_mito` (+ `_view`: EM and meshfile linked from GPFS) | **cell and mitos together**: color masks `cell_GC5521_mask`, `mito_GC5521_mask`; segmentations `cell_GC5521` (supervoxel ids), `cell_GC5521_whole`, `mito`, `mito_GC5521` | 418 MB |
| `2026-11-27-mcv-mito-AC10061-all-layers/AC10061_cell_mito` (+ `_view`) | same layers for AC10061 | 951 MB |

**Viewing the cell and its mitos together** (`<cell>_cell_mito_view`):
- **Default view:** EM + cell as a cyan color overlay (`cell_<cell>_mask`) + the cell's mitos as a clickable
  segmentation (`mito_<cell>`, ids as in `objects.csv`).
- **Swapped view:** switch on `mito_<cell>_mask` (magenta) and `cell_<cell>`, which gives clickable supervoxel ids
  and precomputed per-supervoxel meshes from the linked meshfile.
- **Whole-cell 3D mesh:** switch on `cell_<cell>_whole` and either load the precomputed mesh (meshfile
  `whole_cell`, id 1) or compute an ad-hoc mesh (a few minutes, user).
- **Why two forms of each:** WebKnossos shows only one segmentation layer at a time, so the cell and its mitos are
  each stored both as a color mask and as a segmentation layer.

Each run directory also holds `objects.csv`, with one row per kept mito: volume, IPL fraction, soma fraction,
cell assignment and centre.

### Numbers at a glance

| | GC5521 | AC10061 |
|---|---|---|
| Cell type (NML group) | ON midget ganglion cell (Midgets / ON Midget) | amacrine cell ("AC" prefix), group Stellate Wavy |
| Skeleton nodes | 977 | 1,091 |
| Supervoxels in the cell | 675 | 1,041 (2 removed as mergers) |
| Soma volume (filled) | 1,547 µm³ | 464 µm³ |
| IPL boxes / voxels | 68 / 11.6 G | 230 / 26.3 G |
| Inference jobs (4 models) | 272, 10 min on 32 MIG slices | 920, 2 × ~15 min |
| Mitos kept near the cell (IPL) | 23,093 | 38,970 |
| Mitos in the cell | 1,662 (156.7 µm³, median 0.060 µm³) | 1,297 (60.3 µm³, median ≈ 0.04 µm³) |
| Mitos in the cell, all layers | 2,376 (189.6 µm³) | 1,378 (62.6 µm³) |
| Intermediate storage, deleted after the check | 239 GB | 539 GB |

Project size: 24 commits, about 3,100 lines (package, scripts, viewer template, tests), 18 tests.

## 6. Caveats to mention

- The mito model was trained and validated in the IPL only, so the main export keeps only mitos there (plus a
  margin for objects that are ≥ 10 % in the IPL). The all-layer variant includes unvalidated predictions outside
  the IPL (mostly the GC5521 axon).
- `mutex_watershed_1_1_1` includes mitos inside the neurite supervoxels, so mito-to-cell assignment is clear-cut:
  a mito lies either fully on the cell's segments or not at all.
- Removing merger segments leaves small gaps in the cell surface: about 2 µm in one AC10061 dendrite, and one
  branch tip is separated.
- Soma mitos are omitted on purpose, because the soma is outside the model's training domain.
- Not done yet: layer context in renders (stage 4 in the plan) and a rule for multi-cell mergers.
- The movies are rendered offline from the meshes (`src/scripts/deck_media.py`), not recorded from the interactive page.
