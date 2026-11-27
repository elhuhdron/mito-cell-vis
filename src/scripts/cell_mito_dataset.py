"""WebKnossos dataset with a cell and its mitos viewable together (EM + one tinted color layer + one segmentation).

WebKnossos shows one segmentation layer at a time, so the cell and the cell's mitos are each written both as a
color mask (uint8, 0/255, tinted by its default view configuration) and as a segmentation layer:

  color         cell_<cell>_mask    cell voxels (supervoxels of segments.csv + soma-fill segments), 255
  color         mito_<cell>_mask    voxels of the cell's mitos (layer mito_<cell> of the mito dataset), 255
  segmentation  cell_<cell>         the cell's voxels with their original mutex_watershed_1_1_1 ids (uint64)
  segmentation  cell_<cell>_whole   the whole cell as id 1 (uint8): one-click ad-hoc mesh of the whole cell
  segmentation  mito, mito_<cell>   copied from the mito dataset (ids as in its objects.csv)

Default view: EM + cell_<cell>_mask + mito_<cell>; the other layers are present but disabled. Written over the
boxes of the mito run (one per 1024^3 shard, covering the cell + 1 µm), mags 1 .. 16-16-8 by striding, one writer
per shard. A coverage check reports cell voxels on box faces with no neighbouring box (should be 0).
Also writes the viewing copy <name>_view: EM linked from GPFS and, for cell_<cell>, the segmentation's meshfile
linked from GPFS (valid because the ids are the original ones). Paths under /gpfs are written, never accessed.

Usage:
  python src/scripts/cell_mito_dataset.py outputs/GC5521 --cell GC5521 \\
      --run-dir /data/outputs/2026-11-27-mcv-mito-GC5521-all-layers --mito-dataset GC5521_mito_all_layers --tag all
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from mito_cell_vis import paths
from mito_cell_vis.coords import in_sorted_u64 as in_sorted
from mito_cell_vis.wk_view import make_view_copy

MAGS = [(1, 1, 1), (2, 2, 1), (4, 4, 2), (8, 8, 4), (16, 16, 8)]
SHARD = 1024
SLAB = 64  # z slab for the membership test (memory)


def cell_ids_for(cell_dir: Path, fill_tag: str) -> np.ndarray:
    segs = pd.read_csv(cell_dir / "segments.csv", dtype={"segment_id": np.uint64}).segment_id.values
    fill = pd.read_csv(cell_dir / f"soma_fill_segments_{fill_tag}.csv", dtype={"segment_id": np.uint64}).segment_id.values
    return np.unique(np.concatenate([segs, fill]).astype(np.uint64))


def _outside_all(pts: np.ndarray, boxes: np.ndarray) -> np.ndarray:
    """pts (n, 3) mag-1 voxels -> bool: in none of the boxes ((m, 2, 3) offset, size)."""
    o, e = boxes[:, 0], boxes[:, 0] + boxes[:, 1]
    inside = np.zeros(len(pts), bool)
    for k in range(len(boxes)):
        inside |= np.all((pts >= o[k]) & (pts < e[k]), 1)
    return ~inside


def _one(args):
    dpath, mito_ds, cell, name, offset, size, cell_ids, all_boxes = args
    import webknossos as wk
    from organelles.roi import Roi
    from organelles.wk_read import open_layer

    t0 = time.time()
    offset, size = np.asarray(offset), np.asarray(size)
    roi = Roi(tuple(int(v) for v in offset), tuple(int(v) for v in size))
    seg = open_layer(paths.SEG_DATASET, paths.SEG_LAYER).read(roi)  # uint64, x y z, read-only
    inc = np.zeros(seg.shape, bool)
    for z in range(0, seg.shape[2], SLAB):
        inc[:, :, z:z + SLAB] = in_sorted(seg[:, :, z:z + SLAB], cell_ids)
    cell_seg = np.where(inc, seg, np.uint64(0))
    del seg
    mito = open_layer(mito_ds, f"mito_{cell}").read(roi) > 0
    # coverage: cell voxels on a box face whose outward neighbour lies in no box
    uncovered = 0
    for ax in range(3):
        for side, idx in ((-1, 0), (1, inc.shape[ax] - 1)):
            f = np.take(inc, idx, axis=ax)
            if not f.any():
                continue
            pts = np.insert(np.argwhere(f), ax, idx, axis=1) + offset
            pts[:, ax] += side
            uncovered += int(_outside_all(pts, all_boxes).sum())
    layers = {f"cell_{cell}_mask": inc.astype(np.uint8) * 255, f"mito_{cell}_mask": mito.astype(np.uint8) * 255,
              f"cell_{cell}": cell_seg, f"cell_{cell}_whole": inc.astype(np.uint8)}
    ds = wk.Dataset.open(dpath)
    for lname, buf in layers.items():
        lay = ds.get_layer(lname)
        for f in MAGS:
            lay.get_mag(wk.Mag(f)).write(np.ascontiguousarray(buf[::f[0], ::f[1], ::f[2]]),
                                         absolute_offset=tuple(int(v) for v in offset),
                                         allow_unaligned=True)  # safe: one box (one writer) per shard
    return dict(box=name, cell_voxels=int(inc.sum()), mito_voxels=int(mito.sum()),
                mito_outside_cell=int((mito & ~inc).sum()), uncovered=uncovered, seconds=round(time.time() - t0, 1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dir", type=Path, help="cell dir (segments.csv, soma_fill_segments_<tag>.csv)")
    ap.add_argument("--cell", required=True)
    ap.add_argument("--run-dir", type=Path, required=True, help="mito run dir (work/boxes_<tag>.json, mito dataset)")
    ap.add_argument("--mito-dataset", required=True, help="mito dataset name in --run-dir")
    ap.add_argument("--tag", default="all", help="box file tag (IPL or all)")
    ap.add_argument("--name", default=None, help="new dataset name (default <cell>_cell_mito)")
    ap.add_argument("--fill-tag", default="nodeonly")
    ap.add_argument("--workers", type=int, default=32)
    a = ap.parse_args()
    import webknossos as wk
    from organelles.wk_read import open_layer

    cell = a.cell
    cell_ids = cell_ids_for(a.dir, a.fill_tag)
    stats_ids = a.run_dir / "work" / "stats" / "cell_ids.npy"
    if stats_ids.exists() and not np.array_equal(np.load(stats_ids), cell_ids):
        raise SystemExit(f"cell ids differ from those of the mito run ({stats_ids})")
    boxes = json.loads((a.run_dir / "work" / f"boxes_{a.tag}.json").read_text())
    mito_ds = a.run_dir / a.mito_dataset
    name = a.name or f"{cell}_cell_mito"
    dpath = paths.check_output_path(a.run_dir / name, must_not_exist=True)

    ref = open_layer(paths.SEG_DATASET, paths.SEG_LAYER)
    bbox = wk.BoundingBox(tuple(ref.bbox_offset), tuple(ref.bbox_size))
    ds = wk.Dataset(dpath, voxel_size=tuple(paths.VOXEL_SIZE_XYZ_NM))
    spec = [  # name, category, dtype, largest id, view configuration
        (f"cell_{cell}_mask", wk.COLOR_CATEGORY, "uint8", None,
         wk.LayerViewConfiguration(color=(0, 200, 255), alpha=35, intensity_range=(0, 255))),
        (f"mito_{cell}_mask", wk.COLOR_CATEGORY, "uint8", None,
         wk.LayerViewConfiguration(color=(255, 0, 255), alpha=70, intensity_range=(0, 255), is_disabled=True)),
        (f"cell_{cell}", wk.SEGMENTATION_CATEGORY, "uint64", int(cell_ids.max()),
         wk.LayerViewConfiguration(is_disabled=True)),
        (f"cell_{cell}_whole", wk.SEGMENTATION_CATEGORY, "uint8", 1, wk.LayerViewConfiguration(is_disabled=True)),
    ]
    for lname, cat, dt, largest, view in spec:
        kw = dict(largest_segment_id=largest) if cat == wk.SEGMENTATION_CATEGORY else {}
        lay = ds.add_layer(lname, cat, dtype_per_channel=dt, data_format="zarr3", **kw)
        for f in MAGS:
            lay.add_mag(wk.Mag(f), chunk_shape=32, shard_shape=tuple(SHARD // x for x in f), compress=True)
        lay.bounding_box = bbox
        lay.default_view_configuration = view
    src = wk.Dataset.open(mito_ds)
    for lname, disabled in (("mito", True), (f"mito_{cell}", False)):
        lay = ds.add_fs_copy_layer(src.get_layer(lname))
        lay.default_view_configuration = wk.LayerViewConfiguration(is_disabled=disabled)

    t0 = time.time()
    all_boxes = np.array([[o, s] for o, s in boxes.values()], dtype=np.int64)
    jobs = [(dpath, mito_ds, cell, n, *boxes[n], cell_ids, all_boxes)
            for n in sorted(boxes, key=lambda n: -np.prod(boxes[n][1]))]
    rows = []
    with ProcessPoolExecutor(a.workers, mp_context=mp.get_context("spawn")) as ex:  # tensorstore forbids fork
        for r in ex.map(_one, jobs):
            rows.append(r)
    df = pd.DataFrame(rows)
    df.to_csv(paths.check_output_path(a.run_dir / f"{name}_boxes.csv"), index=False)
    vox_um3 = 16 * 16 * 35 / 1e9
    print(f"wrote {len(df)} boxes ({time.time() - t0:.0f} s) -> {dpath}")
    print(f"cell {df.cell_voxels.sum() * vox_um3:.0f} µm³ ({len(cell_ids)} ids), cell mitos "
          f"{df.mito_voxels.sum() * vox_um3:.1f} µm³, mito voxels outside the cell {df.mito_outside_cell.sum()}, "
          f"cell voxels on uncovered box faces {df.uncovered.sum()}")

    mesh = {"name": "meshfile", "path": str(paths.GPFS_SEG_DATASET / paths.SEG_LAYER / "meshes" / "meshfile"),
            "dataFormat": "zarr3"}
    vpath = make_view_copy(dpath, a.run_dir / f"{name}_view", attachments={f"cell_{cell}": {"meshes": [mesh]}})
    print(f"viewing copy (EM and meshfile linked from GPFS) -> {vpath}")


if __name__ == "__main__":
    main()
