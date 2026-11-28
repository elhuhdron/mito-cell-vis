"""Precomputed whole-cell mesh for layer cell_<cell>_whole (id 1) of the combined dataset (cell_mito_dataset.py).

Merges the mutex_watershed_1_1_1 meshfile meshes of the cell's ids (segments.csv + soma-fill segments, the ids of
the layer) into one segment (mito_cell_vis.meshfile_write; no remeshing), writes it to
<run dir>/<cell>_cell_mito/cell_<cell>_whole/meshes/whole_cell, copies it into the _view copy, and adds the
attachment {"meshes": [{"name": "whole_cell", ...}]} to that layer in both datasource-properties.json (edited as
JSON; the _view copy is never opened with webknossos-libs, since it links /gpfs paths).
Check: the written file is decoded with mito_cell_vis.meshfile and compared with the source meshes (face count,
bounds), and rendered to outputs/<cell>/mito_all_layers/<cell>_whole_cell_meshfile.png.

Usage:
  python src/scripts/whole_cell_meshfile.py outputs/GC5521 --cell GC5521 --run-dir /data/outputs/2026-11-27-mcv-mito-GC5521-all-layers
"""

from __future__ import annotations

import argparse
import json
import shutil
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from mito_cell_vis import paths
from mito_cell_vis.meshfile import MeshFile
from mito_cell_vis.meshfile_write import write_merged_meshfile

NAME = "whole_cell"


def add_attachment(dpath: Path, layer: str, rel: str):
    f = paths.check_output_path(dpath / "datasource-properties.json")
    props = json.loads(f.read_text())
    (lay,) = [l for l in props["dataLayers"] if l["name"] == layer]
    meshes = lay.setdefault("attachments", {}).setdefault("meshes", [])
    if any(m["name"] == NAME for m in meshes):
        raise SystemExit(f"{dpath}: layer {layer} already has a meshfile {NAME}")
    meshes.append({"name": NAME, "path": rel, "dataFormat": "zarr3"})
    f.write_text(json.dumps(props, indent=2))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dir", type=Path, help="cell dir (segments.csv, soma_fill_segments_<tag>.csv)")
    ap.add_argument("--cell", required=True)
    ap.add_argument("--run-dir", type=Path, required=True)
    ap.add_argument("--name", default=None, help="combined dataset name (default <cell>_cell_mito)")
    ap.add_argument("--fill-tag", default="nodeonly")
    a = ap.parse_args()
    import sys
    sys.path.insert(0, str(Path(__file__).parent))
    from cell_mito_dataset import cell_ids_for

    cell = a.cell
    dname = a.name or f"{cell}_cell_mito"
    dpath, vpath = a.run_dir / dname, a.run_dir / f"{dname}_view"
    layer = f"cell_{cell}_whole"
    rel = f"./{layer}/meshes/{NAME}"
    ids = cell_ids_for(a.dir, a.fill_tag)

    t0 = time.time()
    src = MeshFile(paths.SEG_DATASET / paths.SEG_LAYER / "meshes" / "meshfile")
    out = dpath / layer / "meshes" / NAME
    info = write_merged_meshfile(src, ids, out)
    print(f"{cell}: {info} ({time.time() - t0:.0f} s) -> {out}")
    vout = paths.check_output_path(vpath / layer / "meshes" / NAME, must_not_exist=True)
    shutil.copytree(out, vout)
    for d in (dpath, vpath):
        add_attachment(d, layer, rel)

    # check: decode the new file and compare with the source meshes
    m = MeshFile(out).mesh(1)
    with ThreadPoolExecutor(32) as ex:
        srcm = [s for s in ex.map(src.mesh, ids) if s is not None]
    sv = np.concatenate([s.vertices_nm for s in srcm])
    sf = sum(len(s.faces) for s in srcm)
    dmax = np.abs(np.r_[m.vertices_nm.min(0) - sv.min(0), m.vertices_nm.max(0) - sv.max(0)]).max()
    print(f"read back: {len(m.vertices_nm):,} vertices, {len(m.faces):,} faces (source {len(sv):,} / {sf:,}); "
          f"max bound difference {dmax:.2f} nm")
    if len(m.faces) != sf or dmax > 5:
        raise SystemExit("read-back differs from the source meshes")

    import pyvista as pv
    from mito_cell_vis.render import VIEWS, _add_scale_bar, _frame
    poly = pv.PolyData(m.vertices_nm / 1000, np.c_[np.full(len(m.faces), 3), m.faces].ravel())
    win = (2400, 1200)
    pl = pv.Plotter(off_screen=True, window_size=win, shape=(1, 2))
    for k, view in enumerate(("xy", "oblique")):
        pl.subplot(0, k)
        pl.set_background("white")
        pl.add_mesh(poly, color=(0.55, 0.6, 0.7))
        _frame(pl, np.asarray(poly.points), VIEWS[view], (win[0] // 2, win[1]), parallel=True)
        _add_scale_bar(pl, 50, (win[0] // 2, win[1]))
        pl.add_text(f"{cell} meshfile '{NAME}', id 1 ({view}), decoded", font_size=10, color="black")
    png = paths.check_output_path(a.dir / "mito_all_layers" / f"{cell}_whole_cell_meshfile.png")
    pl.screenshot(str(png))
    pl.close()
    print(f"render -> {png}")


if __name__ == "__main__":
    main()
