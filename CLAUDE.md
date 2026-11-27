# Project: Visualising retinal cells in an EM volume

## 1. Project objective

The objective for this project is to create visualizations of retinal cells in an electron microscopy (EM) volume dataset based on (1) raw EM data (2) existing skeleton-node annotations (3) existing sharded and oversegmented neurite and cell segments (4) an existing model for segmenting mitochondria in the same dataset (5) an existing semantic segmentation of the retinal layers.

### Project plan

Read `docs/plan.md` before planning or starting new work. This file (`CLAUDE.md`) holds the rules. `docs/plan.md` holds the facts and the state: dataset facts and inventory, pipeline status, decisions, visualisation options tried and open questions. Do not copy dataset facts into this file. Update the plan when a stage, decision or key finding changes. There are no per-experiment notes files: record visualisation trials (including packages and versions) in its "Visualisation options tried" table.

`docs/summary.md` is a summary for slide decks and talks (story, workflow, steps with Claude, final products and figure paths), used by a separate presentation repo. Keep it short and consistent with the plan: update it when a cell is finished, the per-cell procedure changes, or a notable step with Claude happens (quote the user's prompt verbatim).

## 2. Data

### Which data to use

The facts about each dataset (voxel sizes, extents, mags, layers, storage) are in `docs/plan.md`, Section 2. Re-check them against the metadata if anything appears inconsistent. The rules:

- **EM:** `/data/inputs/Retina_macaque_MEA_REIMAGE-ufine-dev`, layer `color`.
- **Segmentation:** `/data/inputs/Retina_macaque_MEA_REIMAGE-ufine-dev-JELLI-20250904_1_mea_baseline__test1_fold4-1480`, layer `mutex_watershed_1_1_1` (user decision, 2026-11-26). Do not use the `_mergecorr_261116` or `-split-by-…` layers unless the user asks.
- **Tissue mask:** `/data/inputs/Retina_macaque_MEA_REIMAGE-masks`, layer `masks` (user, 2026-11-26), either directly (its own, coarser voxel grid) or through the `-dev` dataset's `masks` layer (EM mag numbering).
- **Never read** the JELLI dataset's `color` or `masks` layers: they point to absolute `/gpfs/...` paths that do not resolve in the sandbox.
- **Retinal layers:** v4 at `/data/outputs/2026-11-24-retina-layers-volume/retina_layers_v4` is the reference ground truth for layer membership (user decision, 2026-11-25). For any request restricted to a layer (e.g. "only IPL mitochondria"), use it as given via `~/gits/organelles/src/organelles/retina_layers.py`, and read `~/gits/organelles/docs/retina_layers.md` first.
- **Mag paths:** take them from the metadata (`datasource-properties.json` or the OME-NGFF `datasets[].path`), never build them from the mag tuple (mag 1 is stored in `1`, not `1-1-1`). `organelles.wk_read.open_layer` does this.
- **Valid extent:** arrays are padded to whole shards. Use the layer bounding box, not the array shape.

### Mitochondria model (dependency: `~/gits/organelles`)

Treat `~/gits/organelles` as a dependency: use its code and outputs, but do not modify it unless the user asks. This includes not installing packages into its venvs and not running `pip install -e` on it (that writes into the repository).

- Current best mito model and how to run it at specific locations: `~/gits/organelles/docs/mito_model.md`. Use the **v11 se2 4-seed mean** with the geodesic-watershed settings given there. Do not use the `ign_s*` models (not fully tested; user, 2026-11-26). The model was trained and evaluated in the IPL only.
- Mito exports in this project are per cell, from the user's skeletons, run here (see `docs/plan.md`, stage 3).

### Skeleton annotations

The user supplies the skeleton annotations in this repository under `outputs/annotations/`. That directory is gitignored and must stay untracked (user decision, 2026-11-26). Treat its files as user-provided inputs: read them, but do not modify or overwrite them. Write derived files elsewhere under `outputs/`.

### Coordinate conventions

WebKnossos uses `(x, y, z)` order and voxel coordinates, while many other tools use `(z, y, x)` order, nanometres, or both. To avoid silent axis or unit mix-ups:

- Record every ROI as **mag-1 voxel coordinates in `(x, y, z)` order**: offset + size, matching what WebKnossos displays. Optionally add the nm equivalent alongside, but the voxel form is canonical.
- When passing ROIs to tools that use another convention, convert explicitly in code (never by hand; `src/mito_cell_vis/coords.py`) and state the conversion in the code or in `docs/plan.md`.
- Known traps:
  - organelles' `labels_<box>/<box>.npy` instance files are in **(z, y, x)** order, while its `pred_<box>` probability files are in (x, y, z).
  - Mesh vertices are in nanometres.
  - The tissue mask dataset uses its own coarser voxel grid (see `docs/plan.md`).
  - In 3D renders, apply the anisotropic voxel size (16 × 16 × 35 nm) so that z is not squashed.
  - **Segment IDs are uint64 and exceed 2³²** (largest ≈ 6.4 × 10¹⁰). Never cast them to uint32, int32 or float (float32 is exact only up to 2²⁴, float64 up to 2⁵³). VTK/PyVista scalars, colormaps and some mesh or image writers do this silently. Relabel to compact ids before rendering (`coords.relabel_sequential_u64`) and keep the lookup table back to the original ids.

### Input data protection — ABSOLUTE REQUIREMENT

**Everything under `/data/inputs` is strictly read-only.**

The input datasets are mounted (via apptainer bind) read-only. Nonetheless Claude should take precautions, including in generated code, to prevent accidental writes to this folder. Never test the mount by attempting a write; check the mount flags (e.g. `/proc/mounts`) instead.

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
- Ensure that all output paths resolve outside `/data/inputs`, including when symbolic links are involved: **pass every output path through `mito_cell_vis.paths.check_output_path`** (a wrapper of `organelles.paths.check_output_path`, which also resolves symlinks) before writing. Use `must_not_exist=True` for new datasets.
- Use explicit output destinations rather than deriving output paths from input paths without validation.

If an operation might modify input data, do not execute it. Find a safe alternative or ask first.

## 3. Code and output organisation

### Source code

All project-specific generated code goes in this repository:

- `src/mito_cell_vis/`: the importable package (reusable functions: paths, coordinates, skeletons, meshes, mitos, rendering).
- `src/scripts/`: command-line entry points that use the package.
- `tests/`: pytest tests, especially for coordinate, axis and id conversions.

Do not scatter project-specific scripts throughout the repository or save them in arbitrary working directories. Prefer reusable, understandable scripts and modules over one-off commands when a step is likely to be repeated.

### Segmentation datasets and other large data products

Write segmentation datasets and other substantial data products to `/data/outputs`.

`/data/outputs` is shared with the organelles project. Name new output directories **`YYYY-MM-DD-mcv-<short-description>`** (`mito_cell_vis.paths.new_output_dir`), check that the name is not already taken, and record each one in `docs/plan.md`.

Write segmentation datasets in **WebKnossos dataset format**: Zarr v3 layers plus `datasource-properties.json`, written with webknossos-libs where practical. Use the same voxel size (16 × 16 × 35 nm) and coordinate space as the input data so that the outputs align with the EM.

The user moves output datasets to a location where they can be viewed in WebKnossos from a web browser. Therefore:
- Make output datasets self-contained and relocatable. Do not use absolute paths (except the GPFS EM link in a viewing copy, below) or symlinks into `/data/inputs`.
- Do not duplicate the full EM `color` layer. A small EM crop covering only the output's ROI may be included as a layer (copied data, not a link).
- **Linking the full EM (user decision, 2026-11-26):** a viewing copy may reference the EM `color` layer through absolute GPFS mag paths, as in `/data/outputs/2026-11-24-retina-layers-volume/Retina_macaque_MEA_REIMAGE-ufine-layers`. The GPFS location is `/gpfs/soma_fs/cne-mSEM/webknossos/Retina_macaque_MEA_REIMAGE-ufine-dev` (`paths.GPFS_EM_DATASET`). Claude may write such inferred `/gpfs` paths into metadata, but must **never try to access `/gpfs` paths from the sandbox** (no reads, listings or existence checks). Keep the self-contained dataset as the primary output and the linked one as an extra viewing copy.
- Claude cannot see the WebKnossos view directly. When visual inspection matters, ask the user for screenshots, specifying the layer, position, and zoom to look at. Do not describe how results look in WebKnossos without having seen them.

Never write output datasets to `/data/inputs` or modify existing input datasets.

Avoid overwriting existing output datasets. Use distinct names or directories unless an overwrite has been explicitly requested.

### Plots and graphics

Save requested plots, visualisations, renders and movies within this repository under `outputs/`. Do not confuse this repository directory with `/data/outputs`, which is reserved for datasets and other data products.

`outputs/` is listed in `.gitignore`. Do not commit plots, graphics or annotations.

### Git

Claude may commit to this repository freely, using clear and descriptive commit messages. Only the user pushes. Never run `git push`.

## 4. Computational environment and HPC resources

Claude runs inside an Apptainer sandbox on an HPC compute node.

Documentation concerning HPC resources, available hardware, and usage is available at:

`~/gits/mpinb-ai-docs`

Consult this documentation when determining available resources or recommending HPC execution workflows.

### Python environment

Use the project venv **`~/venvs/mito-cell-vis`** (created by `src/scripts/setup_env.sh`; exact versions in `requirements.lock.txt`). It has this repo installed editable and `organelles` importable. Use `~/venvs/cnedl` only to run organelles' cne-dl inference and instance scripts. Install further packages into `~/venvs/mito-cell-vis` as needed and update the lock file. Favour NumPy and SciPy for general array and image processing, but other packages are fine when they are the appropriate tool. Record the packages and versions used for each visualisation approach in `docs/plan.md`.

### GPUs

The node can change between sessions. Check it with `hostname` and `nvidia-smi -L` at the start of GPU work, and do not assume a particular GPU. Typical nodes (hardware details in `~/gits/mpinb-ai-docs`):
- `somagpu096` (current as of 2026-11-26): 8 × RTX PRO 6000 Blackwell, each split into 4 MIG `1g.24gb` slices, giving **32 slices of ~24 GB**. Default enumeration shows only 8 slices. To use all 32, pass MIG UUIDs (`nvidia-smi -L`) in `CUDA_VISIBLE_DEVICES`, one per process. With many runs in parallel, cap CPU threads (e.g. `OMP_NUM_THREADS=4`; see `~/gits/organelles/experiments/2026-11-18-mig-timing.md`).
- Interactive nodes (`somagpu2xx`, 1 × RTX 2080 Ti with 11 GB, or CPU-only `somacpu2xx`).
- Occasionally the A100 node (`somagpu094`/`095`, 80 GB).

The sandbox must be launched with `--nv` for the GPUs to be visible. If GPU work is needed and the GPUs are not visible (`nvidia-smi` fails), report this to the user rather than silently running GPU-scale work on the CPU.

Rendering does not use the GPU: VTK runs with OSMesa on the CPU, which works on every node (see `docs/plan.md`, stage 0).

Mito inference with the organelles model uses one GPU (or MIG slice) per model and box. Workloads that need more than the local GPU memory should go to the larger HPC infrastructure (see `~/gits/mpinb-ai-docs`).

### Permitted execution

Claude and generated code may make full use of the computational resources available on the node hosting the Apptainer sandbox.

This includes using available CPU cores, GPUs, memory, and other resources, subject to the environment's actual capabilities and allocated resources.

Claude may execute code within the Apptainer environment on this node.

The user can also launch the sandbox on other compute nodes (for example, nodes with larger GPUs; see `~/gits/mpinb-ai-docs`). If a task would fit within the runtime limit on a different node, suggest that the user relaunch the sandbox there. Claude never launches or moves the sandbox itself.

**Runtime limit:** jobs run on this node should take **under about 30 minutes** (user decision). Set job timeouts just under this (about 1790 s). If a job is expected to take longer, do not run it here. Instead, propose running it on the larger HPC infrastructure and prepare the script and commands for the user (see below). When the runtime is uncertain, first run a small timing test on a subset, then extrapolate. This applies to long renders and movie encoding too.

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
