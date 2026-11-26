#!/usr/bin/env bash
# Create the project venv ~/venvs/mito-cell-vis (override with MCV_VENV).
#
# - The system Python has no ensurepip, so pip is bootstrapped with the pip of
#   ~/venvs/organelles (`pip --python`).
# - Shared libraries are pinned to the versions in ~/venvs/organelles.
# - VTK is the OSMesa build (vtk-osmesa 9.3.1, CPU rendering): the default
#   `vtk` wheel segfaults headless (X11), and EGL segfaults on the MIG slices.
#   pyvista declares a dependency on `vtk`, so `pip check` complains and a
#   later `pip install` may pull `vtk` back in; if so, uninstall it again.
# - organelles is put on sys.path with a .pth file (not `pip install -e`),
#   so nothing is written into ~/gits/organelles.
# Then installs this repo editable. Exact versions: requirements.lock.txt.
set -euo pipefail
VENV="${MCV_VENV:-$HOME/venvs/mito-cell-vis}"
REPO="$(cd "$(dirname "$0")/../.." && pwd)"
[ -e "$VENV" ] && { echo "$VENV exists; remove it first or set MCV_VENV" >&2; exit 1; }

python3 -m venv --without-pip "$VENV"
"$HOME/venvs/organelles/bin/python" -m pip --python "$VENV/bin/python" install -q pip==26.3
PY="$VENV/bin/python"
$PY -m pip install -q numpy==2.4.6 scipy==1.17.1 tensorstore==0.1.86 webknossos==4.3.3 \
    scikit-image==0.26.0 imageio==2.38.2 matplotlib==3.11.2 \
    pandas pyvista DracoPy mmh3 trimesh imageio-ffmpeg pytest
$PY -m pip uninstall -q -y vtk
$PY -m pip install -q "vtk-osmesa==9.3.1" --extra-index-url https://wheels.vtk.org
echo "$HOME/gits/organelles/src" > "$($PY -c 'import site; print(site.getsitepackages()[0])')/organelles_src.pth"
$PY -m pip install -q -e "$REPO"
$PY -m pip freeze --exclude-editable > "$REPO/requirements.lock.txt"
echo "done: $VENV"
