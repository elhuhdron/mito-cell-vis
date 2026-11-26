# Project: Visualising retinal cells in an EM volume

## 1. Project objective

The objective for this project is to create visualizations of retinal cells in an electron microscopy (EM) volume dataset based on (1) raw EM data (2) existing skeleton-node annotations (3) existing sharded and oversegmented neurite and cell segments (4) an existing model for segmenting mitochondria in the same dataset (5) an existing semantic segmentation of the retinal layers.

### Project plan

Read `docs/plan.md` before planning or starting new work. It holds the data inventory, pipeline status, decisions, visualisation options tried and open questions. Update it when a stage, decision or key finding changes. There are no per-experiment notes files: record visualisation trials (including packages and versions) in its "Visualisation options tried" table.

## 2. Data locations

### Existing mitochondria segmentation model

Several approaches have been investigated in another Claude-assisted project, `~/gits/organelles`. Refer to it for running mitochondria segmentation and for the retinal layers:

- Current best mito model and how to run it at specific locations: `~/gits/organelles/docs/mito_model.md`. It was trained and evaluated in the IPL only. No whole-volume mito prediction exists yet.
- Retinal layers: `~/gits/organelles/docs/retina_layers.md` (see "Retinal layers" below).
- Environments: `~/venvs/organelles` (webknossos-libs, TensorStore; `source ~/gits/organelles/src/env.sh`) and `~/venvs/cnedl` (cne-dl, label-tools, pandas; inference and instances).

Treat `~/gits/organelles` as a dependency: use its code and outputs, but do not modify it unless the user asks.

### Input datasets

The primary EM input dataset is located at:

`/data/inputs/Retina_macaque_MEA_REIMAGE-ufine-dev`

The best current oversegmentation of the raw EM data is located at:

`/data/inputs/Retina_macaque_MEA_REIMAGE-ufine-dev-JELLI-20250904_1_mea_baseline__test1_fold4-1480`

Both datasets are WebKnossos datasets (`datasource-properties.json` + Zarr v3), readable with webknossos-libs or TensorStore.

### Dataset facts

The tissue is a portion of a macaque retina, imaged as serial sections with a Zeiss multi-beam SEM (mSEM), not FIB-SEM (stated by the user on 2026-11-16). Expect section-level artefacts (thickness variation, alignment errors, damaged or missing sections). The facts below were read from the dataset metadata (`datasource-properties.json` and `zarr.json`) on 2026-11-16:

- Voxel size (mag 1): 16 × 16 × 35 nm (x, y, z).
- Bounding box (mag 1, voxels): topLeft (0, 0, 0), size 51062 × 66359 × 5714 (x, y, z). The physical extent is approximately 817 × 1062 × 200 µm.
- Array axis order: `c, x, y, z` (single channel).
- Mags: 1-1-1, 2-2-1, 4-4-2, 8-8-4, … up to 1024-1024-512. Note that z is not downsampled at the first step.
- Mag directory names: mag 1 is stored in a directory named `1`, **not** `1-1-1`; coarser mags use `x-y-z` names (`2-2-1`, `4-4-2`, …). Take mag paths from the metadata (`datasource-properties.json` or the OME-NGFF `datasets[].path`), never build them from the mag tuple.
- Arrays are padded to whole shards: the mag-1 array shape is `[1, 51200, 66560, 6144]`, larger than the bounding box. Use the bounding box as the valid extent.
- Storage: Zarr v3, sharded (`sharding_indexed`), with 1024³ shards and 32³ inner chunks at mag 1.

`Retina_macaque_MEA_REIMAGE-ufine-dev` layers:
- `color`: uint8 EM, all mags. This is the EM source to use.
- `masks`: uint8 segmentation, mags 16-16-8 and coarser. Its mag directories are symlinks into `/data/inputs/Retina_macaque_MEA_REIMAGE-masks` (see below). It is a binary tissue mask: label value 1 inside tissue, 0 outside (stated by the user on 2026-11-16).

**Tissue mask source:** the tissue mask data lives in `/data/inputs/Retina_macaque_MEA_REIMAGE-masks`, layer `masks` (user, 2026-11-26). That dataset is bound into the sandbox and is covered by the same read-only rules as all other inputs. It is a standalone WebKnossos dataset with its **own voxel size, 256 × 256 × 280 nm**. Its mag `1` therefore equals EM mag 16-16-8, and its mags `1, 2, 4, … 64` (directories `1`, `2`, `4`, …) equal EM mags `16-16-8 … 1024-1024-512` (read from its metadata on 2026-11-26). Read it either through the `-dev` dataset's `masks` layer, which uses EM mag numbering, or directly, converting coordinates to that coarser grid in code. Do not use the `masks` layer of the JELLI dataset: it references `/gpfs/...` paths.

`Retina_macaque_MEA_REIMAGE-ufine-dev-JELLI-20250904_1_mea_baseline__test1_fold4-1480` layers:
- `mutex_watershed_1_1_1`: uint64 sharded oversegmentation of the EM data, all mags. **This is the segmentation to use (user decision, 2026-11-26).** It has a precomputed meshfile attachment (`mutex_watershed_1_1_1/meshes/meshfile`, Draco, mag 4-4-2).
- `mutex_watershed_1_1_1_mergecorr_261116` and `mutex_watershed_1_1_1-split-by-6afad4c8fae4b717c234dd2d`: other segmentation variants. Do not use them unless the user asks.
- `color` and `masks`: these reference absolute `/gpfs/...` paths that do not resolve in this environment. Always read the EM from `Retina_macaque_MEA_REIMAGE-ufine-dev/color` and the tissue mask as described above. The datasets share the same coordinate space.

Re-check these facts against the metadata if anything appears inconsistent.

### Skeleton annotations

The user supplies the skeleton annotations in this repository under `outputs/annotations/`. That directory is gitignored and must stay untracked (user decision, 2026-11-26). Treat its files as user-provided inputs: read them, but do not modify or overwrite them. Write derived files elsewhere under `outputs/`.

### Retinal layers (derived reference)

Whole-volume retinal layers (GCL, IPL, INL, OPL, ONL, IS, OS, RPE, plus an uncertain mask) are at `/data/outputs/2026-11-24-retina-layers-volume/retina_layers_v4`. **v4 is the reference ground truth for layer membership (user decision, 2026-11-25).** For any request restricted to a layer (e.g. "only IPL mitochondria"), use it as given via `~/gits/organelles/src/organelles/retina_layers.py`, and read `~/gits/organelles/docs/retina_layers.md` first.

### Coordinate conventions

WebKnossos uses `(x, y, z)` order and voxel coordinates, while many other tools use `(z, y, x)` order, nanometres, or both. To avoid silent axis or unit mix-ups:

- Record every ROI as **mag-1 voxel coordinates in `(x, y, z)` order**: offset + size, matching what WebKnossos displays. Optionally add the nm equivalent alongside, but the voxel form is canonical.
- When passing ROIs to tools that use another convention, convert explicitly in code (never by hand) and state the conversion in the code or in `docs/plan.md`.
- Known traps:
  - organelles' `labels_<box>/<box>.npy` instance files are in **(z, y, x)** order, while its `pred_<box>` probability files are in (x, y, z).
  - Mesh vertices are in nanometres.
  - The tissue mask dataset uses its own coarser voxel grid (see above).
  - In 3D renders, apply the anisotropic voxel size (16 × 16 × 35 nm) so that z is not squashed.

### Input data protection — ABSOLUTE REQUIREMENT

**Everything under `/data/inputs` is strictly read-only.**

The input datasets are now mounted (via apptainer bind) read-only. Nonetheless Claude should take precautions, including in generated code, to prevent accidental writes to this folder. Never test the mount by attempting a write; check the mount flags (e.g. `/proc/mounts`) instead.

Under no circumstances may Claude, generated code, scripts, tools, or other processes initiated as part of this project modify anything under `/data/inputs`.

This prohibition includes, but is not limited to:
- Modifying, deleting, moving, or renaming files or directories.
- Overwriting existing data.
- Modifying Zarr arrays, chunks, metadata, attributes, or group structures.
- Creating files, directories, temporary files, or caches.
- Changing permissions, ownership, timestamps, or other filesystem metadata.
- Performing in-place operations or using tools that may modify source data as a side effect.
- Writing through symbolic links or other indirect paths into `/data/inputs`.

This restriction applies to all input datasets, including:
- `/data/inputs/Retina_macaque_MEA_REIMAGE-ufine-dev`
- `/data/inputs/Retina_macaque_MEA_REIMAGE-ufine-dev-JELLI-20250904_1_mea_baseline__test1_fold4-1480`
- `/data/inputs/Retina_macaque_MEA_REIMAGE-masks`

All operations involving these datasets must be read-only.

**Requirements for generated code:**
- Never open input datasets in write or read/write mode. For TensorStore, explicitly use `read=True` and do not set `write=True`. For webknossos-libs, open datasets read-only.
- Never use input paths as output destinations.
- Never perform in-place transformations on input data.
- Never assume that a library's default behaviour is read-only.
- Ensure that all output paths resolve outside `/data/inputs`, including when symbolic links are involved.
- Use explicit output destinations rather than deriving output paths from input paths without validation.

If an operation might modify input data, do not execute it. Find a safe alternative or ask first.

## 3. Code and output organisation

### Source code

All project-specific generated code must be saved in this repository under:

`src/`

Do not scatter project-specific scripts throughout the repository or save them in arbitrary working directories.

Prefer reusable, understandable scripts and modules over one-off commands when a step is likely to be repeated.

### Segmentation datasets and other large data products

Write segmentation datasets and other substantial data products to:

`/data/outputs`

`/data/outputs` is shared with the organelles project. Name new output directories `YYYY-MM-DD-<short-description>`, check that the name is not already taken, and record each one in `docs/plan.md`.

Write segmentation datasets in **WebKnossos dataset format**: Zarr v3 layers plus `datasource-properties.json`, written with webknossos-libs where practical. Use the same voxel size (16 × 16 × 35 nm) and coordinate space as the input data so that the outputs align with the EM.

The user moves output datasets to a location where they can be viewed in WebKnossos from a web browser. Therefore:
- Make output datasets self-contained and relocatable. Do not use absolute paths or symlinks into `/data/inputs`.
- Do not duplicate the full EM `color` layer. A small EM crop covering only the output's ROI may be included as a layer in an output dataset (copied data, not a link). How to reference the full EM layer for viewing is an open question (see `docs/plan.md`, "Open questions"); ask the user until it is resolved.
- Claude cannot see the WebKnossos view directly. When visual inspection matters, ask the user for screenshots, specifying the layer, position, and zoom to look at. Do not describe how results look in WebKnossos without having seen them.

Never write output datasets to `/data/inputs` or modify existing input datasets.

Avoid overwriting existing output datasets. Use distinct names or directories unless an overwrite has been explicitly requested.

### Plots and graphics

Save requested plots, visualisations, renders and movies within this repository under:

`outputs/`

Do not confuse this repository directory with `/data/outputs`, which is reserved for datasets and other data products.

`outputs/` is listed in `.gitignore`. Do not commit plots, graphics or annotations.

### Git

Claude may commit to this repository freely, using clear and descriptive commit messages. Only the user pushes. Never run `git push`.

## 4. Computational environment and HPC resources

Claude runs inside an Apptainer sandbox on an HPC compute node.

Documentation concerning HPC resources, available hardware, and usage is available at:

`~/gits/mpinb-ai-docs`

Consult this documentation when determining available resources or recommending HPC execution workflows.

### Python environment

Any Python environment may be used, and Claude may install packages as needed. Favour NumPy and SciPy for general array and image processing, but other packages are fine when they are the appropriate tool. Record the packages and versions used for each visualisation approach in `docs/plan.md`.

### GPUs

The node changes between sessions. Check it with `hostname` and `nvidia-smi -L` at the start of GPU work, and do not assume a particular GPU. Nodes seen so far:
- `somagpu201`: 1 × RTX 2080 Ti, 11 GB (seen on 2026-11-16, 2026-11-25 and 2026-11-26).
- `somagpu096`: 8 × NVIDIA RTX PRO 6000 Blackwell (96 GB each), each split into 4 MIG `1g.24gb` slices, giving **32 slices of ~24 GB** (driver 580.126.09, CUDA 13.0; used 2026-11-18 to 2026-11-24). Default enumeration shows only 8 slices. To use all 32, pass MIG UUIDs (`nvidia-smi -L`) in `CUDA_VISIBLE_DEVICES`, one per process. With many runs in parallel, cap CPU threads (e.g. `OMP_NUM_THREADS=4`; see `~/gits/organelles/experiments/2026-11-18-mig-timing.md`).

The sandbox must be launched with `--nv` for the GPUs to be visible. If GPUs are not visible (`nvidia-smi` fails), report this to the user rather than silently running GPU-scale work on the CPU.

Mito inference with the organelles model uses one GPU (or MIG slice) per model and box. Workloads that need more than the local GPU memory should go to the larger HPC infrastructure (see `~/gits/mpinb-ai-docs`).

### Permitted execution

Claude and generated code may make full use of the computational resources available on the node hosting the Apptainer sandbox.

This includes using available CPU cores, GPUs, memory, and other resources, subject to the environment's actual capabilities and allocated resources.

Claude may execute code within the Apptainer environment on this node.

The user can also launch the sandbox on other compute nodes (for example, nodes with larger GPUs; see `~/gits/mpinb-ai-docs`). If a task would fit within the runtime limit on a different node, suggest that the user relaunch the sandbox there. Claude never launches or moves the sandbox itself.

**Runtime limit:** jobs run on this node should take **under about 30 minutes** (raised from 10 to 20 min on 2026-11-19, and to 30 min on 2026-11-23; user decisions). Set job timeouts just under this (about 1790 s). If a job is expected to take longer, do not run it here. Instead, propose running it on the larger HPC infrastructure and prepare the script and commands for the user (see below). When the runtime is uncertain, first run a small timing test on a subset, then extrapolate. This applies to long renders and movie encoding too.

### Prohibited execution

Claude must not:
- Submit HPC jobs.
- Execute code on other HPC nodes.
- Initiate remote execution outside the node hosting the Apptainer sandbox.
- Use job schedulers to launch work, including Slurm submission commands.
- Circumvent the execution restrictions through SSH, remote execution, or other mechanisms.

When a task requires resources or execution outside the current node, provide the user with the necessary commands and instructions to run it themselves.

Claude may prepare job scripts and execution commands for the user, but must not submit or execute those jobs.

Clearly distinguish between commands that Claude has actually executed and commands that are provided for the user to execute.

## 5. Visualisation approach

Claude is free to suggest visualization methods, for example `vtk`, but the method of rendering in particular 3D outputs or movies is exploratory.

Installing ordinary Python packages is fine (see Section 4). Do not introduce new frameworks, model architectures, or substantial infrastructure without a clear justification.

When an existing tool appears suitable, investigate its capabilities and limitations before attempting to recreate its functionality. For example, check the precomputed `mutex_watershed_1_1_1` meshfile before computing meshes from voxels.

Rendering runs headless on the node (no display), so use offscreen rendering. Claude can look at rendered images it saves (PNG) and should check them before reporting a result. For views in WebKnossos, ask the user for screenshots (see Section 3).
