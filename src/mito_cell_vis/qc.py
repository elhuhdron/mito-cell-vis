"""Quality checks on a cell's segment set.

``exposed_block_faces``: ``mutex_watershed_1_1_1`` was computed in 512^3-voxel
(mag-1) blocks, so large objects are cut at block faces. A segment of the cell
whose block face borders the continuation of the *same* object normally has
that continuation in the cell's set too. A large area of block face against
non-zero segments that are *not* in the set points to a piece of a neighbouring
object (a merger in the set), or to a missing piece of the cell.
"""

from __future__ import annotations

import numpy as np

from organelles.roi import Roi
from organelles.wk_read import Layer

BLOCK = 512  # mag-1 voxels, the segmentation's block edge (x, y, z)


def exposed_block_faces(layer: Layer, segment_id, cell_ids: np.ndarray, lo_vox, hi_vox, pad: int = 4) -> dict:
    """Exposed block-face area of one segment, read at ``layer.mag`` within
    the mag-1 box ``[lo_vox, hi_vox)`` (x, y, z; e.g. the segment's mesh bounds).

    Returns ``exposed_um2``, ``n_voxels`` (at layer mag) and ``pos``: a mag-1
    voxel (x, y, z) inside the segment, the one nearest its voxel centroid
    (a point to look at in WebKnossos).
    """
    mag = np.asarray(layer.mag, dtype=np.int64)
    sid = np.uint64(segment_id)
    vs = np.asarray(layer.voxel_size_xyz, dtype=np.float64) * mag  # nm at this mag
    bb_lo = np.asarray(layer.bbox_offset)
    bb_hi = bb_lo + np.asarray(layer.bbox_size)
    lo = np.maximum((np.asarray(lo_vox, dtype=np.int64) // mag - pad) * mag, bb_lo)
    hi = np.minimum((-(-np.asarray(hi_vox, dtype=np.int64) // mag) + pad) * mag, bb_hi // mag * mag)
    a = layer.read(Roi(lo, hi - lo))
    m = a == sid
    if not m.any():
        return dict(exposed_um2=0.0, n_voxels=0, pos=(-1, -1, -1))
    other = (a != 0) & ~np.isin(a, np.asarray(cell_ids, dtype=np.uint64))
    area = 0.0
    step = BLOCK // mag
    for ax in range(3):
        face_um2 = float(np.prod(np.delete(vs, ax))) / 1e6
        first = ((-lo[ax]) % BLOCK) // mag[ax]  # first index whose mag-1 coordinate is a multiple of 512
        for i in range(int(first), a.shape[ax], int(step[ax])):
            if i == 0:
                continue
            s0, s1 = np.take(m, i - 1, ax), np.take(m, i, ax)
            o0, o1 = np.take(other, i - 1, ax), np.take(other, i, ax)
            area += face_um2 * int((s0 & o1).sum() + (s1 & o0).sum())
    w = np.argwhere(m)
    k = np.argmin(((w - w.mean(0)) ** 2).sum(1))
    pos = tuple(int(v) for v in lo + w[k] * mag)
    return dict(exposed_um2=round(area, 2), n_voxels=int(m.sum()), pos=pos)
