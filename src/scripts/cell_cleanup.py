"""Check and repair a cell's segment set from cell_segments.py, then re-render.

Reads <dir>/segments.csv and <dir>/nodes.csv (written by cell_segments.py) and:
  1. block-face check (mito_cell_vis.qc): exposed block-face area per segment, with a mag-1
     position inside each segment and the comment node that introduced it -> block_faces_<tag>.csv;
  2. removes the segments given with --exclude (e.g. suspected mergers, after checking them);
  3. soma fill (mito_cell_vis.fill) at mag 4-4-2 in a box around the largest segment: interior
     segments are added, leftover soma voxels become a marching-cubes "fill" mesh
     -> soma_fill_segments_<tag>.csv, soma_mask_<tag>.npz (the soma mask, used to omit soma mitos);
  4. combined mesh and renders with suffix --tag (full views + a soma close-up).

Usage:
  python src/scripts/cell_cleanup.py outputs/GC5521 [--exclude 31245769801 29523465207 ...] [--tag filled]
"""

from __future__ import annotations

import argparse
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import pyvista as pv
from skimage.measure import marching_cubes

from organelles.roi import Roi
from organelles.wk_read import open_layer

from mito_cell_vis import paths
from mito_cell_vis.coords import nm_to_vox
from mito_cell_vis.fill import soma_fill
from mito_cell_vis.meshfile import Mesh, MeshFile
from mito_cell_vis.qc import exposed_block_faces
from mito_cell_vis.render import VIEWS, combine_meshes, label_colors, render

FILL_MAG = (4, 4, 2)
SOMA_HALF_UM = np.array([16.0, 16.0, 16.0])  # box half-size around the largest segment


def mesh_volume_um3(m: Mesh) -> float:
    v = m.vertices_nm[m.faces] / 1000.0
    return abs(float(np.einsum("ij,ij->i", v[:, 0], np.cross(v[:, 1], v[:, 2])).sum()) / 6.0)


def residual_mesh(mask: np.ndarray, roi: Roi, mag) -> Mesh | None:
    """Marching cubes of a boolean (x, y, z) mask at ``mag`` within ``roi``; vertices in nm."""
    if not mask.any():
        return None
    v, f, _, _ = marching_cubes(np.pad(mask, 1).astype(np.uint8), 0.5)
    vox1 = (v - 1) * np.asarray(mag) + np.asarray(roi.offset)  # mag-1 voxel coordinates
    return Mesh(np.uint64(0), vox1 * np.asarray(paths.VOXEL_SIZE_XYZ_NM, dtype=float), f.astype(np.int64))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dir", type=Path)
    ap.add_argument("--exclude", type=int, nargs="*", default=[])
    ap.add_argument("--tag", default="filled")
    ap.add_argument("--threads", type=int, default=32)
    args = ap.parse_args()
    out = paths.check_output_path(args.dir)

    segs = pd.read_csv(out / "segments.csv", dtype={"segment_id": np.uint64})
    nodes = pd.read_csv(out / "nodes.csv", dtype={"segment_id": np.uint64, "raw_segment_id": np.uint64,
                                                   "comment_segment_id": np.uint64})
    (tree,) = segs.tree.unique()  # one tree per NML for now
    ids = segs.segment_id.values.astype(np.uint64)
    mf = MeshFile(paths.SEG_DATASET / paths.SEG_LAYER / "meshes" / "meshfile")
    lay = open_layer(paths.SEG_DATASET, paths.SEG_LAYER, FILL_MAG)

    t0 = time.time()
    with ThreadPoolExecutor(args.threads) as ex:
        meshes = list(ex.map(mf.mesh, ids))
    by_id = {int(m.segment_id): m for m in meshes if m is not None}

    # 1. block-face check
    def check(sid):
        m = by_id[int(sid)]
        lo = np.floor(nm_to_vox(m.vertices_nm.min(0))).astype(np.int64)
        hi = np.ceil(nm_to_vox(m.vertices_nm.max(0))).astype(np.int64) + 1
        return exposed_block_faces(lay, sid, ids, lo, hi)

    with ThreadPoolExecutor(args.threads) as ex:
        qc = list(ex.map(check, [i for i in ids if int(i) in by_id]))
    rows = []
    for sid, q in zip([i for i in ids if int(i) in by_id], qc):
        c = nodes[nodes.comment_segment_id == sid]
        n = nodes[nodes.segment_id == sid]
        rows.append(dict(
            segment_id=sid, exposed_block_um2=q["exposed_um2"], volume_um3=round(mesh_volume_um3(by_id[int(sid)]), 2),
            pos_x=q["pos"][0], pos_y=q["pos"][1], pos_z=q["pos"][2], n_nodes=len(n),
            comment_nodes=";".join(f"{r.node_id}@({r.x},{r.y},{r.z})" for r in c.itertuples()),
            node_voxel_ids_at_comment_nodes=";".join(str(r.raw_segment_id) for r in c.itertuples()),
            excluded=int(sid) in set(args.exclude),
        ))
    bf = pd.DataFrame(rows).sort_values("exposed_block_um2", ascending=False)
    bf.to_csv(paths.check_output_path(out / f"block_faces_{args.tag}.csv"), index=False)
    print(f"block-face check: {len(bf)} segments, {(bf.exposed_block_um2 > 5).sum()} with > 5 µm² "
          f"({time.time() - t0:.1f} s)")
    print(bf.head(8)[["segment_id", "exposed_block_um2", "volume_um3", "n_nodes", "pos_x", "pos_y", "pos_z"]]
          .to_string(index=False))

    # 2. exclusions
    excl = np.array(args.exclude, dtype=np.uint64)
    unknown = set(map(int, excl)) - set(map(int, ids))
    if unknown:
        raise ValueError(f"--exclude ids not in the cell: {sorted(unknown)}")
    keep = ids[~np.isin(ids, excl)]

    # 3. soma fill around the largest kept segment
    t0 = time.time()
    big = max((by_id[int(i)] for i in keep if int(i) in by_id), key=mesh_volume_um3)
    c_vox = nm_to_vox(big.vertices_nm.mean(0))
    half = SOMA_HALF_UM * 1000 / np.asarray(paths.VOXEL_SIZE_XYZ_NM, dtype=float)
    mag = np.asarray(FILL_MAG)
    lo = np.maximum(((c_vox - half) // mag).astype(np.int64) * mag, lay.bbox_offset)
    hi = np.minimum(((c_vox + half) // mag + 1).astype(np.int64) * mag, np.add(lay.bbox_offset, lay.bbox_size) // mag * mag)
    roi = Roi(lo, hi - lo)
    seg = lay.read(roi)
    f = soma_fill(seg, keep, np.asarray(paths.VOXEL_SIZE_XYZ_NM, dtype=float) * mag)
    vox_um3 = float(np.prod(np.asarray(paths.VOXEL_SIZE_XYZ_NM, dtype=float) * mag)) / 1e9
    touches = any(f.soma.take(0, ax).any() or f.soma.take(-1, ax).any() for ax in range(3))
    print(f"soma fill: box {roi.describe()}; soma {f.soma.sum() * vox_um3:.0f} µm³"
          f"{' (TOUCHES THE BOX: enlarge SOMA_HALF_UM)' if touches else ''}; "
          f"{len(f.added_ids)} interior segments added; residual {f.residual.sum() * vox_um3:.1f} µm³ "
          f"({time.time() - t0:.1f} s)")
    pd.DataFrame(dict(segment_id=f.added_ids, frac_in_soma=np.round(f.added_frac, 3))).to_csv(
        paths.check_output_path(out / f"soma_fill_segments_{args.tag}.csv"), index=False)
    np.savez_compressed(paths.check_output_path(out / f"soma_mask_{args.tag}.npz"), offset=np.asarray(roi.offset),
                        mag=mag, soma=f.soma)  # soma mask (x y z) at FILL_MAG; offset in mag-1 voxels

    # 4. meshes and renders
    t0 = time.time()
    with ThreadPoolExecutor(args.threads) as ex:
        added = [m for m in ex.map(mf.mesh, f.added_ids) if m is not None]
    final = [by_id[int(i)] for i in keep if int(i) in by_id] + added
    res = residual_mesh(f.residual, roi, FILL_MAG)
    poly, lut = combine_meshes(final + ([res] if res is not None else []))
    safe = "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in tree)
    poly.save(paths.check_output_path(out / f"{safe}_segments_{args.tag}.vtp"))
    np.save(paths.check_output_path(out / f"{safe}_segment_id_lut_{args.tag}.npy"), lut)  # 0 = fill mesh
    colors = label_colors(len(lut))
    colors[0] = (0.6, 0.6, 0.6)
    n_seg = len(final)
    for view in VIEWS:
        render(poly, out / f"{safe}_{view}_segments_{args.tag}.png", view=view, colors=colors,
               title=f"{tree}: {n_seg} segments, {args.tag} ({view})", scale_bar_um=50)
        render(poly, out / f"{safe}_{view}_uniform_{args.tag}.png", view=view,
               title=f"{tree}, {args.tag} ({view})", scale_bar_um=50)

    # soma close-up, before (all original segments) and after
    w = np.argwhere(f.soma)
    s_lo = (w.min(0) * mag + lo) * np.asarray(paths.VOXEL_SIZE_XYZ_NM) / 1000 - 6
    s_hi = (w.max(0) * mag + lo) * np.asarray(paths.VOXEL_SIZE_XYZ_NM) / 1000 + 6
    bounds = [s_lo[0], s_hi[0], s_lo[1], s_hi[1], s_lo[2], s_hi[2]]
    before, before_lut = combine_meshes([by_id[int(i)] for i in ids if int(i) in by_id])
    before_colors = label_colors(len(before_lut))
    for name, p, cols in (("before", before, before_colors), (args.tag, poly, colors)):
        clip = p.clip_box(bounds, invert=False).extract_surface()
        for view in ("xy", "oblique"):
            render(clip, out / f"{safe}_soma_{view}_{name}.png", view=view, colors=cols,
                   title=f"{tree} soma, {name} ({view})", scale_bar_um=5)
    print(f"meshes {len(final)} segments + fill, {poly.n_cells:,} faces; renders ({time.time() - t0:.1f} s) -> {out}")


if __name__ == "__main__":
    main()
