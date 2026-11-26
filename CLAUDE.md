# Project: Exploratory EM Volume Segmentation

## 1. Project objective

The objective for this project is to create visualizations of retinal cells in an electron microscopy (EM) volume dataset based on (1) raw EM data (2) existing skeleton-node annotations (3) existing sharded and oversegmented neurite and cell segments (4) an existing model for segmenting mitochondria in the same dataset (5) an existing semantic segmentation of the retinal layers.

### Project plan

Read `docs/plan.md` before planning or starting new work. Update it when a phase, decision or key finding changes.
## 2. Data locations

### Existing mitochondria segmentation model

Several approaches have been investigated in another claude-assisted project available in `~/gits/organelles`. Please refer to this project for details on running mitochondria segmentations and identifying retinal cell layers using the semantic segmentation.

### Input datasets

The primary EM input dataset is located at:

`/data/inputs/Retina_macaque_MEA_REIMAGE-ufine-dev`

The best current oversegmentation of the raw EM data is located at:

`/data/inputs/Retina_macaque_MEA_REIMAGE-ufine-dev-JELLI-20250904_1_mea_baseline__test1_fold4-1480`

Both datasets are WebKnossos datasets (`datasource-properties.json` + Zarr v3), readable with webknossos-libs or TensorStore.

### Dataset facts

The tissue is a portion of a macaque retina, imaged as serial sections with a Zeiss multi-beam SEM (mSEM), not FIB-SEM (stated by the user on 2026-11-16). Expect section-level artefacts (thickness variation, alignment errors, damaged or missing sections) and contrast that differs from FIB-SEM training data. The facts below were read from the dataset metadata (`datasource-properties.json` and `zarr.json`) on 2026-11-16:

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

### Retinal layers (derived reference)

Whole-volume retinal layers (GCL, IPL, INL, OPL, ONL, IS, OS, RPE, plus an uncertain mask) are at `/data/outputs/2026-11-24-retina-layers-volume/retina_layers_v4`. **v4 is the reference ground truth for layer membership (user decision, 2026-11-25).** For any request restricted to a layer (e.g. "only IPL mitochondria"), use it as given via `src/organelles/retina_layers.py`, and read `docs/retina_layers.md` first.

### Coordinate conventions

WebKnossos uses `(x, y, z)` order and voxel coordinates, while CellMap Flow and funlib typically use `(z, y, x)` order and nanometres. To avoid silent axis or unit mix-ups:

- Record every ROI as **mag-1 voxel coordinates in `(x, y, z)` order**: offset + size, matching what WebKnossos displays. Optionally add the nm equivalent alongside, but the voxel form is canonical.
- When passing ROIs to tools that use another convention, convert explicitly in code (never by hand) and state the conversion in the experiment notes.

### Input data protection — ABSOLUTE REQUIREMENT

**Everything under `/data/inputs` is strictly read-only.**

The input datasets are now mounted (via apptainer bind) read-only. Nonetheless Claude should take precautions, including in generated code, to prevent accidental writes to this folder.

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

Prefer reusable, understandable scripts and modules over one-off commands when an experiment is likely to be repeated.

### Segmentation datasets and other large data products

Write segmentation datasets and other substantial data products to:

`/data/outputs`

Write segmentation datasets in **WebKnossos dataset format**: Zarr v3 layers plus `datasource-properties.json`, written with webknossos-libs where practical. Use the same voxel size (16 × 16 × 35 nm) and coordinate space as the input data so that the outputs align with the EM.

The user moves output datasets to a location where they can be viewed in WebKnossos from a web browser. Therefore:
- Make output datasets self-contained and relocatable. Do not use absolute paths or symlinks into `/data/inputs`.
- Do not duplicate the full EM `color` layer. A small EM crop covering only the output's ROI may be included as a layer in an output dataset (copied data, not a link). How to reference the full EM layer for viewing is an open question (see Section 8); ask the user until it is resolved.
- Claude cannot see the WebKnossos view directly. When visual inspection matters, ask the user for screenshots, specifying the layer, position, and zoom to look at. Do not describe how results look in WebKnossos without having seen them.

Never write experimental datasets to `/data/inputs` or modify existing input datasets.

Avoid overwriting existing output datasets. Use distinct experiment names or directories unless an overwrite has been explicitly requested.

### Plots and graphics

Save requested plots, visualisations, and graphics within this repository under:

`outputs/`

Do not confuse this repository directory with `/data/outputs`, which is reserved for datasets and other data products.

`outputs/` is listed in `.gitignore`. Do not commit plots or graphics.

### Git

Claude may commit to this repository freely, using clear and descriptive commit messages. Only the user pushes. Never run `git push`.

## 4. Computational environment and HPC resources

Claude runs inside an Apptainer sandbox on an HPC compute node.

Documentation concerning HPC resources, available hardware, and usage is available at:

`~/gits/mpinb-ai-docs`

Consult this documentation when determining available resources or recommending HPC execution workflows.

### Python environment

Any Python environment may be used, and Claude may install packages as needed. Favour NumPy and SciPy for general array and image processing, but other packages are fine when they are the appropriate tool. Record the packages and versions used for each experiment.

### GPUs

The sandbox node (confirmed 2026-11-23: `somagpu096`) has **8 × NVIDIA RTX PRO 6000 Blackwell (96 GB each)**, each split into 4 MIG `1g.24gb` slices: **32 slices of ~24 GB** (driver 580.126.09, CUDA 13.0). The sandbox must be launched with `--nv` for the GPUs to be visible. (On 2026-11-16 the sandbox ran on `somagpu201`, 1 × RTX 2080 Ti with 11 GB; `somagpu096` has been used since at least 2026-11-18.)

- Default enumeration shows only 8 slices. To use all 32, pass MIG UUIDs (`nvidia-smi -L`) in `CUDA_VISIBLE_DEVICES`, one per process.
- With many runs in parallel, cap CPU threads (e.g. `OMP_NUM_THREADS=4`). See `experiments/2026-11-18-mig-timing.md`.
- The current cne-dl mito recipe trains on 1 slice (batch 8); grids use one slice per run.

If GPUs are not visible (`nvidia-smi` fails), report this to the user rather than silently running GPU-scale work on the CPU.

The node may change between sessions. Re-check with `hostname` and `nvidia-smi -L` at the start of GPU work. Workloads that need more than ~24 GB on one device should go to the larger HPC infrastructure (see `~/gits/mpinb-ai-docs`).

### Permitted execution

Claude and generated code may make full use of the computational resources available on the node hosting the Apptainer sandbox.

This includes using available CPU cores, GPUs, memory, and other resources, subject to the environment's actual capabilities and allocated resources.

Claude may execute code within the Apptainer environment on this node.

The user can also launch the sandbox on other compute nodes (for example, nodes with larger GPUs; see `~/gits/mpinb-ai-docs`). If a task would fit within the runtime limit on a different node, suggest that the user relaunch the sandbox there. Claude never launches or moves the sandbox itself.

**Runtime limit:** jobs run on this node should take **under about 30 minutes** (raised from 10 to 20 min on 2026-11-19, and to 30 min on 2026-11-23; user decisions). Set training timeouts just under this (about 1790 s). If a job is expected to take longer, do not run it here. Instead, propose running it on the larger HPC infrastructure and prepare the script and commands for the user (see below). When the runtime is uncertain, first run a small timing test on a subset, then extrapolate.

### Prohibited execution

Claude must not:
- Submit HPC jobs.
- Execute code on other HPC nodes.
- Initiate remote execution outside the node hosting the Apptainer sandbox.
- Use job schedulers to launch work, including Slurm submission commands.
- Circumvent the execution restrictions through SSH, remote execution, or other mechanisms.

When an experiment requires resources or execution outside the current node, provide the user with the necessary commands and instructions to run it themselves.

Claude may prepare job scripts and execution commands for the user, but must not submit or execute those jobs.

Clearly distinguish between commands that Claude has actually executed and commands that are provided for the user to execute.

## 5. Research visualization project

Claude is free to suggest visualization methods, for example `vtk`, but the method of rendering in particular 3D outputs or movies is exploratory.

Installing ordinary Python packages is fine (see Section 4). Do not introduce new frameworks, model architectures, or substantial infrastructure without a clear justification.

When an existing tool appears suitable, investigate its capabilities and limitations before attempting to recreate its functionality.

