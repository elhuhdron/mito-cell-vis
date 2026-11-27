"""Per-cell mito export, step 1: inference boxes around a cell, restricted to retinal layers.

Reads <cell dir>/segments.csv (cell_segments.py) for the segment ids and the mesh bounds, builds the region
(mito_cell_vis.mito_boxes) and writes to <cell dir>/mito/ (or --mito-dir):
  region_<layers>.npz   offset (mag-1 x y z), grid mag, masks cell / layer / uncertain / region (x y z, grid)
  boxes_<layers>.json   {name: [offset, size]} mag-1 x y z, one box per 1024^3 shard
  boxes_<layers>.zip    WebKnossos annotation with the boxes as named user bounding boxes (for organelles'
                        src/cnedl_runs/predict_boxes.py --annotation)
  boxes_<layers>.png    xy / xz projections of the cell, region and boxes

With --no-layer-restrict the region is the dilated cell in all layers (file tag `all`); the layers are still
stored in the npz for the per-object layer fractions.

Usage:
  python src/scripts/mito_boxes.py outputs/GC5521 --layers IPL [--exclude <ids>]
  python src/scripts/mito_boxes.py outputs/GC5521 --no-layer-restrict --mito-dir outputs/GC5521/mito_all_layers
"""

from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import webknossos as wk

from organelles.wk_read import open_layer

from mito_cell_vis import paths
from mito_cell_vis.coords import nm_to_vox
from mito_cell_vis.meshfile import MeshFile
from mito_cell_vis.mito_boxes import GRID_MAG, cell_region, shard_boxes


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dir", type=Path)
    ap.add_argument("--layers", nargs="+", default=["IPL"])
    ap.add_argument("--exclude", type=int, nargs="*", default=[])
    ap.add_argument("--cell-margin-um", type=float, default=1.0)
    ap.add_argument("--layer-margin-um", type=float, default=2.0)
    ap.add_argument("--no-layer-restrict", action="store_true",
                    help="region = dilated cell in all layers (tag `all`); --layers only for reporting")
    ap.add_argument("--mito-dir", type=Path, default=None, help="default <dir>/mito")
    args = ap.parse_args()

    out = paths.check_output_path(args.mito_dir or args.dir / "mito")
    out.mkdir(exist_ok=True)
    restrict = not args.no_layer_restrict
    tag = "-".join(args.layers) if restrict else "all"
    segs = pd.read_csv(args.dir / "segments.csv", dtype={"segment_id": np.uint64})
    ids = segs.segment_id.values.astype(np.uint64)
    ids = ids[~np.isin(ids, np.array(args.exclude, dtype=np.uint64))]

    t0 = time.time()
    mf = MeshFile(paths.SEG_DATASET / paths.SEG_LAYER / "meshes" / "meshfile")
    with ThreadPoolExecutor(32) as ex:
        meshes = [m for m in ex.map(mf.mesh, ids) if m is not None]
    v = np.concatenate([nm_to_vox(m.vertices_nm) for m in meshes])
    lo, hi = np.floor(v.min(0)).astype(int), np.ceil(v.max(0)).astype(int) + 1
    shards = np.unique(np.floor(v).astype(np.int64) // 1024, axis=0)  # shards the cell's surfaces touch

    seg442 = open_layer(paths.SEG_DATASET, paths.SEG_LAYER, (4, 4, 2))
    reg = cell_region(seg442, ids, lo, hi, layers=args.layers,
                      cell_margin_um=args.cell_margin_um, layer_margin_um=args.layer_margin_um, shards=shards,
                      restrict_to_layers=restrict)
    boxes = shard_boxes(reg)
    g_um3 = float(np.prod(GRID_MAG * np.array([16, 16, 35.0]))) / 1e9
    vox = sum(int(np.prod(b.size)) for b in boxes)
    print(f"cell {reg.cell.sum() * g_um3:.0f} µm³ (grid {tuple(GRID_MAG)}), cell in {'-'.join(args.layers)}: "
          f"{(reg.cell & reg.layer).sum() / max(reg.cell.sum(), 1):.0%}; region {reg.region.sum() * g_um3:.0f} µm³; "
          f"{len(boxes)} boxes, {vox / 1e9:.2f} G mag-1 voxels; {reg.n_shards_read} of {len(shards)} shards read "
          f"({time.time() - t0:.0f} s)")

    np.savez_compressed(paths.check_output_path(out / f"region_{tag}.npz"), offset=reg.offset, grid_mag=GRID_MAG,
                        cell=reg.cell, layer=reg.layer, uncertain=reg.uncertain, region=reg.region,
                        layers=np.array(args.layers), exclude=np.array(args.exclude, dtype=np.uint64),
                        restrict_to_layers=restrict)
    named = {f"b_{b.offset[0]}_{b.offset[1]}_{b.offset[2]}": [list(b.offset), list(b.size)] for b in boxes}
    (paths.check_output_path(out / f"boxes_{tag}.json")).write_text(json.dumps(named, indent=1))

    ann = wk.Annotation(name=f"{args.dir.name}_mito_boxes_{tag}", dataset_name="Retina_macaque_MEA_REIMAGE-ufine-dev",
                        voxel_size=(16, 16, 35))
    ann.user_bounding_boxes = [wk.BoundingBox(o, s).with_name(n) for n, (o, s) in named.items()]
    ann.save(paths.check_output_path(out / f"boxes_{tag}.zip"))

    # overview: projections of cell (grey), region (blue) and boxes (red)
    fig, axs = plt.subplots(1, 2, figsize=(16, 9), gridspec_kw=dict(width_ratios=[1, 1.3]))
    for ax, (a0, a1), name in ((axs[0], (0, 1), "xy"), (axs[1], (0, 2), "xz")):
        drop = 3 - a0 - a1
        img = np.ones(reg.cell.shape[a0:a0 + 1] + reg.cell.shape[a1:a1 + 1] + (3,))
        img[reg.region.any(drop)] = (0.7, 0.8, 1.0)
        img[(reg.layer).any(drop) & ~reg.region.any(drop)] = (0.95, 0.95, 0.9) if name == "xz" else img[0, 0]
        img[reg.cell.any(drop)] = (0.3, 0.3, 0.3)
        ext_um = np.array(reg.cell.shape) * GRID_MAG * np.array([16, 16, 35.0]) / 1000
        o_um = reg.offset * np.array([16, 16, 35.0]) / 1000
        ax.imshow(img.transpose(1, 0, 2), origin="upper", interpolation="nearest",
                  extent=[o_um[a0], o_um[a0] + ext_um[a0], o_um[a1] + ext_um[a1], o_um[a1]], aspect="equal")
        for b in boxes:
            bo = np.array(b.offset) * np.array([16, 16, 35.0]) / 1000
            bs = np.array(b.size) * np.array([16, 16, 35.0]) / 1000
            ax.add_patch(plt.Rectangle((bo[a0], bo[a1]), bs[a0], bs[a1], fill=False, ec="r", lw=0.8))
        ax.set_xlabel(f"{'xyz'[a0]} (µm)"); ax.set_ylabel(f"{'xyz'[a1]} (µm)"); ax.set_title(name)
    fig.suptitle(f"{args.dir.name}: cell (grey), {tag} region (blue), {len(boxes)} boxes (red)")
    fig.tight_layout()
    fig.savefig(paths.check_output_path(out / f"boxes_{tag}.png"), dpi=90)


if __name__ == "__main__":
    main()
