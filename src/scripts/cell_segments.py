"""Stages 1-2 (+ first renders): skeleton nodes -> mutex_watershed_1_1_1 segments -> meshes -> PNGs.

For every tree in an NML:
  1. segment id at each node (mag 1); nodes on id 0 (boundaries) are snapped to the nearest
     non-zero voxel within ±(4, 4, 1) voxels, preferring ids hit by other nodes of the tree;
  2. only these node-position ids form the cell (user decision 2026-11-27). The "RAG manual: seg=<id>" /
     "RAG root: seg=<id>" comment ids come from a supervoxel-merging script that may be buggy: in GC5521, 22 of
     715 differ from the voxel under the node and name neighbouring segments (incl. 4 block-cut neighbour
     pieces). They are reported in comment_only_segments.csv and added only with --add-comment-ids;
  3. meshes of all segments from the precomputed meshfile (mag 4-4-2);
  4. renders: per-segment colours and uniform colour, orthographic xy / xz / yz and an oblique view.

Outputs (all under outputs/<nml stem>/, never into the annotations directory):
  nodes.csv, segments.csv (without --exclude ids), excluded_segments.csv, comment_only_segments.csv, <tree>_segments.vtp (µm, cell data `label` + `segment_id_lut.npy`), PNGs.

Usage: python src/scripts/cell_segments.py outputs/annotations/GC5521.nml [--out outputs/GC5521] [--add-comment-ids]
"""

from __future__ import annotations

import argparse
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from organelles.wk_read import open_layer

from mito_cell_vis import paths
from mito_cell_vis.meshfile import MeshFile
from mito_cell_vis.render import VIEWS, combine_meshes, label_colors, render, skeleton_polydata
from mito_cell_vis.skeletons import load_trees, segment_ids_at, snap_zero_nodes


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("nml", type=Path)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--threads", type=int, default=32)
    ap.add_argument("--exclude", type=int, nargs="*", default=[],
                    help="segment ids removed from the cell (checked mergers); see <out>/exclude_segments.txt")
    ap.add_argument("--add-comment-ids", action="store_true",
                    help="also add the segment ids named in node comments (old rule, not recommended)")
    args = ap.parse_args()

    out = paths.check_output_path(args.out or (paths.PLOTS_DIR / args.nml.stem))
    if out.resolve() == paths.ANNOTATIONS_DIR.resolve():
        raise ValueError("refusing to write into the annotations directory")
    out.mkdir(parents=True, exist_ok=True)

    seg_layer = open_layer(paths.SEG_DATASET, paths.SEG_LAYER)
    mf = MeshFile(paths.SEG_DATASET / paths.SEG_LAYER / "meshes" / "meshfile")

    node_rows, seg_rows, comment_only_rows, excluded_rows = [], [], [], []
    excl = set(int(i) for i in args.exclude)
    for tree in load_trees(args.nml):
        t0 = time.time()
        raw = segment_ids_at(seg_layer, tree.xyz)
        hit = set(int(v) for v in raw[raw > 0])
        cm = tree.comment_segment_ids()
        seg, snapped = snap_zero_nodes(seg_layer, tree.xyz, raw,
                                       prefer=hit | (set(int(v) for v in cm.values()) if args.add_comment_ids else set()))
        for i, nid in enumerate(tree.node_ids):
            c = cm.get(int(nid))
            node_rows.append(dict(
                tree=tree.name, node_id=int(nid), x=int(tree.xyz[i, 0]), y=int(tree.xyz[i, 1]), z=int(tree.xyz[i, 2]),
                segment_id=np.uint64(seg[i]), raw_segment_id=np.uint64(raw[i]), snapped=bool(snapped[i]),
                comment_segment_id=np.uint64(c) if c is not None else np.uint64(0),
            ))
        node_ids = set(int(v) for v in seg[seg > 0])
        comment_ids = set(int(v) for v in cm.values())
        all_ids = sorted(node_ids | comment_ids) if args.add_comment_ids else sorted(node_ids)
        for sid in sorted(excl & set(all_ids)):  # removed after checking (mergers in the segmentation)
            excluded_rows.append(dict(tree=tree.name, segment_id=np.uint64(sid),
                                      n_nodes=int((seg == np.uint64(sid)).sum())))
        missing_excl = excl - set(all_ids)
        if missing_excl:
            raise ValueError(f"--exclude ids not in the cell: {sorted(missing_excl)}")
        all_ids = [i for i in all_ids if i not in excl]
        for n, s in cm.items():
            if int(s) not in node_ids:
                i = int(np.flatnonzero(tree.node_ids == n)[0])
                comment_only_rows.append(dict(tree=tree.name, comment_segment_id=np.uint64(s), node_id=int(n),
                                              x=int(tree.xyz[i, 0]), y=int(tree.xyz[i, 1]), z=int(tree.xyz[i, 2]),
                                              node_segment_id=np.uint64(seg[i]), used=args.add_comment_ids))
        n_comment_agree = sum(int(raw[np.flatnonzero(tree.node_ids == n)[0]]) == int(s) for n, s in cm.items())
        print(f"[{tree.name}] {len(tree.node_ids)} nodes, {int((raw == 0).sum())} on id 0 "
              f"({int(snapped.sum())} snapped); comments {len(cm)} (voxel lookup agrees for {n_comment_agree}); "
              f"segments: {len(node_ids)} from nodes, {len(comment_ids - node_ids)} only from comments, "
              f"{len(all_ids)} used ({'nodes + comments' if args.add_comment_ids else 'nodes only'}) "
              f"({time.time() - t0:.1f} s)")

        t0 = time.time()
        with ThreadPoolExecutor(args.threads) as ex:
            meshes = list(ex.map(mf.mesh, [np.uint64(i) for i in all_ids]))
        missing = [i for i, m in zip(all_ids, meshes) if m is None]
        meshes = [m for m in meshes if m is not None]
        counts = pd.Series(seg[seg > 0].astype(np.uint64)).value_counts()
        mesh_by_id = {int(m.segment_id): m for m in meshes}
        for sid in all_ids:
            m = mesh_by_id.get(sid)
            seg_rows.append(dict(
                tree=tree.name, segment_id=np.uint64(sid), n_nodes=int(counts.get(np.uint64(sid), 0)),
                in_comments=sid in comment_ids, has_mesh=m is not None,
                n_vertices=len(m.vertices_nm) if m else 0, n_faces=len(m.faces) if m else 0,
            ))
        print(f"  meshes: {len(meshes)} loaded, {len(missing)} missing, "
              f"{sum(len(m.faces) for m in meshes):,} faces ({time.time() - t0:.1f} s)")

        poly, lut = combine_meshes(meshes)
        safe = "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in tree.name)
        poly.save(paths.check_output_path(out / f"{safe}_segments.vtp"))
        np.save(paths.check_output_path(out / f"{safe}_segment_id_lut.npy"), lut)
        skel = skeleton_polydata(tree.xyz, tree.node_ids, tree.edges)
        colors = label_colors(len(lut))

        t0 = time.time()
        for view in VIEWS:
            render(poly, out / f"{safe}_{view}_segments.png", view=view, colors=colors,
                   title=f"{tree.name}: {len(meshes)} segments ({view})", scale_bar_um=50)
            render(poly, out / f"{safe}_{view}_uniform.png", view=view,
                   title=f"{tree.name} ({view})", scale_bar_um=50)
        render(poly, out / f"{safe}_xy_skeleton.png", view="xy", uniform_color=(0.8, 0.8, 0.8),
               skeleton=skel, title=f"{tree.name}: segments + skeleton (xy)", scale_bar_um=50)
        print(f"  renders ({time.time() - t0:.1f} s) -> {out}")

    pd.DataFrame(node_rows).to_csv(paths.check_output_path(out / "nodes.csv"), index=False)
    pd.DataFrame(seg_rows).to_csv(paths.check_output_path(out / "segments.csv"), index=False)
    pd.DataFrame(excluded_rows, columns=["tree", "segment_id", "n_nodes"]).to_csv(
        paths.check_output_path(out / "excluded_segments.csv"), index=False)
    pd.DataFrame(comment_only_rows, columns=["tree", "comment_segment_id", "node_id", "x", "y", "z", "node_segment_id",
                                             "used"]).to_csv(paths.check_output_path(out / "comment_only_segments.csv"),
                                                             index=False)


if __name__ == "__main__":
    main()
