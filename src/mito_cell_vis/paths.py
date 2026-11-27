"""Dataset locations and the output-path guard for this project.

Every write goes through :func:`check_output_path` (CLAUDE.md, "Input data
protection"). It wraps ``organelles.paths.check_output_path``, which refuses
any path under ``/data/inputs``, including after resolving symlinks.
"""

from __future__ import annotations

from pathlib import Path

from organelles.paths import (  # noqa: F401  (re-exported)
    EM_DATASET,
    EM_LAYER,
    INPUTS_ROOT,
    MASKS_DATASET,
    OUTPUTS_ROOT,
    ProtectedPathError,
    VOXEL_SIZE_XYZ_NM,
    check_output_path,
    is_protected,
)

REPO_ROOT = Path(__file__).resolve().parents[2]

SEG_DATASET = INPUTS_ROOT / "Retina_macaque_MEA_REIMAGE-ufine-dev-JELLI-20250904_1_mea_baseline__test1_fold4-1480"
SEG_LAYER = "mutex_watershed_1_1_1"
LAYERS_DATASET = OUTPUTS_ROOT / "2026-11-24-retina-layers-volume" / "retina_layers_v4"

# Where the EM lives on GPFS, for linking it from viewing copies in WebKnossos.
# Inferred, not reachable from the sandbox: write it into metadata, never open it.
GPFS_EM_DATASET = Path("/gpfs/soma_fs/cne-mSEM/webknossos/Retina_macaque_MEA_REIMAGE-ufine-dev")
# GPFS location of the segmentation dataset (from the user's apptainer bind, 2026-11-27): /data/inputs/<name> is bound
# from /gpfs/soma_fs/cne-mSEM/webknossos/<name>. For linking its meshfile from viewing copies only; never open it.
GPFS_SEG_DATASET = Path("/gpfs/soma_fs/cne-mSEM/webknossos") / SEG_DATASET.name

ANNOTATIONS_DIR = REPO_ROOT / "outputs" / "annotations"  # user-supplied, read only
PLOTS_DIR = REPO_ROOT / "outputs"

# New directories in /data/outputs (shared with organelles): YYYY-MM-DD-mcv-<description>
OUTPUT_TAG = "mcv"


def new_output_dir(date: str, description: str) -> Path:
    """Path for a new data product in ``/data/outputs``, checked and not yet existing.

    ``date`` is ``YYYY-MM-DD``. The directory is not created.
    """
    return check_output_path(OUTPUTS_ROOT / f"{date}-{OUTPUT_TAG}-{description}", must_not_exist=True)
