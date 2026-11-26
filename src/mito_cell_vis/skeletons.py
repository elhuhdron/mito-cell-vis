"""Skeleton (NML) loading and node -> segment-id lookup.

Node positions are mag-1 voxels, (x, y, z), as WebKnossos stores them.
Segment ids are uint64 throughout (they exceed 2**32).
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import webknossos as wk

from organelles.wk_read import Layer

_SEG_COMMENT = re.compile(r"seg=(\d+)")


@dataclass
class Tree:
    name: str
    tree_id: int
    node_ids: np.ndarray  # int64, (n,)
    xyz: np.ndarray  # int64, (n, 3), mag-1 voxels
    edges: np.ndarray  # int64, (m, 2), node ids
    comments: dict[int, str] = field(default_factory=dict)  # node id -> text

    def comment_segment_ids(self) -> dict[int, np.uint64]:
        """Node id -> segment id from comments like ``RAG manual: seg=<id>``.

        Only purely numeric ``seg=`` values are taken (a ``RAG layer: seg=<uuid>``
        comment refers to an annotation layer, not a segment).
        """
        out = {}
        for nid, text in self.comments.items():
            for line in text.splitlines():
                if line.startswith("RAG manual:") or line.startswith("RAG root:"):
                    m = _SEG_COMMENT.search(line)
                    if m:
                        out[nid] = np.uint64(m.group(1))
        return out


def load_trees(nml_path: str | Path) -> list[Tree]:
    """All trees of an NML (or annotation zip), flattened out of their groups."""
    sk = wk.Skeleton.load(Path(nml_path))
    trees = []
    for t in sk.flattened_trees():
        nodes = sorted(t.nodes, key=lambda n: n.id)
        ids = np.array([n.id for n in nodes], dtype=np.int64)
        xyz = np.array([tuple(n.position) for n in nodes], dtype=np.int64).reshape(-1, 3)
        edges = np.array([(a.id, b.id) for a, b in t.edges], dtype=np.int64).reshape(-1, 2)
        comments = {n.id: n.comment for n in nodes if n.comment}
        trees.append(Tree(t.name, int(t.id), ids, xyz, edges, comments))
    return trees


def segment_ids_at(layer: Layer, xyz_vox: np.ndarray) -> np.ndarray:
    """Segment id (uint64) at each mag-1 voxel position (x, y, z) of ``layer``.

    Points outside the layer bounding box get 0. Reads one voxel per point,
    issued concurrently through TensorStore.
    """
    if layer.mag != (1, 1, 1):
        raise ValueError("segment_ids_at expects a mag-1 layer")
    if layer.dtype != np.uint64:
        raise TypeError(f"expected uint64 segmentation, got {layer.dtype}")
    p = np.asarray(xyz_vox, dtype=np.int64).reshape(-1, 3)
    lo = np.array(layer.bbox_offset)
    hi = lo + np.array(layer.bbox_size)
    inside = np.all((p >= lo) & (p < hi), axis=1)
    out = np.zeros(len(p), dtype=np.uint64)
    futures = {i: layer.store[0, p[i, 0], p[i, 1], p[i, 2]].read() for i in np.flatnonzero(inside)}
    for i, f in futures.items():
        out[i] = np.uint64(f.result())
    return out


def snap_zero_nodes(
    layer: Layer,
    xyz_vox: np.ndarray,
    seg: np.ndarray,
    radius_xyz=(4, 4, 1),
    prefer: set | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Give nodes that sit on id 0 (segment boundaries) the id of a nearby voxel.

    Searches a box of ``±radius_xyz`` mag-1 voxels around each zero node. If
    any non-zero id in the box is in ``prefer`` (e.g. the ids already hit by
    the tree's other nodes), the nearest such voxel wins, else the nearest
    non-zero voxel. Distances use the 16 x 16 x 35 nm voxel size.

    Returns ``(seg_snapped, snapped_mask)``; nodes with nothing in range stay 0.
    """
    from organelles.roi import Roi

    seg = np.asarray(seg, dtype=np.uint64).copy()
    p = np.asarray(xyz_vox, dtype=np.int64).reshape(-1, 3)
    r = np.asarray(radius_xyz, dtype=np.int64)
    prefer = set(int(v) for v in (prefer or ()))
    vs = np.asarray(layer.voxel_size_xyz, dtype=np.float64)
    lo_bb = np.array(layer.bbox_offset)
    hi_bb = lo_bb + np.array(layer.bbox_size)
    snapped = np.zeros(len(p), dtype=bool)
    for i in np.flatnonzero(seg == 0):
        lo = np.maximum(p[i] - r, lo_bb)
        hi = np.minimum(p[i] + r + 1, hi_bb)
        if np.any(hi <= lo):
            continue
        box = np.asarray(layer.read(Roi(lo, hi - lo)))  # (x, y, z)
        nz = np.argwhere(box > 0)
        if len(nz) == 0:
            continue
        ids = box[tuple(nz.T)]
        d = np.linalg.norm((nz + lo - p[i]) * vs, axis=1)
        pref = np.array([int(v) in prefer for v in ids])
        if pref.any():
            d = np.where(pref, d, np.inf)
        seg[i] = ids[np.argmin(d)]
        snapped[i] = True
    return seg, snapped
