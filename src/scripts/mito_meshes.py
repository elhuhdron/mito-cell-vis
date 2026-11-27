"""Meshes of a cell's mitos from the per-cell mito dataset (mito_assemble.py write), and renders with the cell.

Per mito with in_cell (objects.csv): crop of layer `mito_<cell>` (mag 1, read-only) around its bounding box,
Gaussian-smoothed mask (sigma 1, 1, 0.5 voxels), marching cubes at 0.5, vertices in nm. Writes to <cell dir>/mito/:
  mitos_<cell>.vtp    µm, cell data `label` (1..n) + mitos_<cell>_lut.npy (label -> mito id in the dataset)
  renders             cell (translucent, from <cell dir>/<tree>_segments_<tag>.vtp) + mitos, xy / xz / oblique
                      and a soma-free dendrite close-up

Usage:
  python src/scripts/mito_meshes.py outputs/GC5521 --out-dir /data/outputs/2026-11-27-mcv-mito-GC5521 --cell GC5521
"""

from __future__ import annotations

import argparse
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import pyvista as pv
from scipy import ndimage as ndi
from skimage.measure import marching_cubes

from organelles.roi import Roi
from organelles.wk_read import open_layer

from mito_cell_vis import paths
from mito_cell_vis.meshfile import Mesh
from mito_cell_vis.render import VIEWS, _add_scale_bar, _frame, combine_meshes, label_colors

PAD = 3


def mito_mesh(layer, row) -> Mesh | None:
    lo = np.array([row.bmin_x, row.bmin_y, row.bmin_z]) - PAD
    hi = np.array([row.bmax_x, row.bmax_y, row.bmax_z]) + PAD
    lo = np.maximum(lo, layer.bbox_offset)
    hi = np.minimum(hi, np.add(layer.bbox_offset, layer.bbox_size))
    m = (layer.read(Roi(tuple(lo), tuple(hi - lo))) == row.id).astype(np.float32)
    if not m.any():
        return None
    f = ndi.gaussian_filter(np.pad(m, 1), sigma=(1.0, 1.0, 0.5))
    if f.max() < 0.5:  # very thin object: fall back to the raw mask
        f = np.pad(m, 1)
    v, faces, _, _ = marching_cubes(f, 0.5)
    vox = v - 1 + lo
    return Mesh(np.uint64(row.id), vox * np.asarray(paths.VOXEL_SIZE_XYZ_NM, float), faces.astype(np.int64))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dir", type=Path)
    ap.add_argument("--out-dir", type=Path, required=True, help="per-cell mito output dir (objects.csv, dataset)")
    ap.add_argument("--cell", required=True)
    ap.add_argument("--tag", default="nodeonly", help="cell mesh tag from cell_cleanup.py")
    ap.add_argument("--threads", type=int, default=64)
    a = ap.parse_args()

    out = paths.check_output_path(a.dir / "mito")
    objs = pd.read_csv(a.out_dir / "objects.csv")
    objs = objs[objs.in_cell]
    layer = open_layer(a.out_dir / f"{a.cell}_mito", f"mito_{a.cell}")
    t0 = time.time()
    with ThreadPoolExecutor(a.threads) as ex:
        meshes = [m for m in ex.map(lambda r: mito_mesh(layer, r), objs.itertuples()) if m is not None]
    poly, lut = combine_meshes(meshes)
    poly.save(paths.check_output_path(out / f"mitos_{a.cell}.vtp"))
    np.save(paths.check_output_path(out / f"mitos_{a.cell}_lut.npy"), lut)
    print(f"{len(meshes)} mito meshes, {poly.n_cells:,} faces ({time.time() - t0:.0f} s)")

    # renders: translucent cell + mitos
    t0 = time.time()
    (tree_vtp,) = [p for p in a.dir.glob(f"*_segments_{a.tag}.vtp")]
    cell = pv.read(tree_vtp).decimate(0.7)
    cols = label_colors(len(lut), seed=3)
    mito_rgb = (np.asarray(cols)[np.asarray(poly.cell_data["label"])] * 255).astype(np.uint8)
    poly.cell_data["rgb"] = mito_rgb
    win = (2400, 1800)
    for name in ("xy", "xz", "oblique"):
        for crop in (None, "dendrites"):
            pl = pv.Plotter(off_screen=True, window_size=win)
            pl.set_background("white")
            c = cell
            if crop:  # the mitos' extent (IPL dendrites), soma and axon outside are clipped away
                b = poly.bounds
                c = cell.clip_box([b[0] - 2, b[1] + 2, b[2] - 2, b[3] + 2, b[4] - 2, b[5] + 2],
                                  invert=False).extract_surface(algorithm="dataset_surface")
            pl.add_mesh(c, color=(0.75, 0.72, 0.65), opacity=0.18)
            pl.add_mesh(poly, scalars="rgb", rgb=True, smooth_shading=True)
            pl.enable_depth_peeling(6)
            _frame(pl, np.asarray((poly if crop else c).points), VIEWS[name], win, parallel=True)
            _add_scale_bar(pl, 10 if crop else 50, win)
            pl.add_text(f"{a.cell}: {len(meshes)} mitos in the cell ({name}{', ' + crop if crop else ''})",
                        font_size=12, color="black")
            fn = out / f"{a.cell}_mitos_{name}{'_' + crop if crop else ''}.png"
            pl.screenshot(str(paths.check_output_path(fn)))
            pl.close()
    print(f"renders ({time.time() - t0:.0f} s) -> {out}")


if __name__ == "__main__":
    main()
