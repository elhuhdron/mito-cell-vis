"""Per-cell mito objects: per-box statistics, merge across box faces, layer and cell rules.

Boxes are the per-shard inference boxes of ``mito_boxes`` (at most one per 1024^3 mag-1 shard), each with an
instance label volume (uint32, x y z, ids 1..n per box). All coordinates are mag-1 voxels (x, y, z).

Per object and box (``box_stats``):
  count       voxels
  n_ipl       voxels in the requested layers (retinal layers v4 at 16-16-8, nearest-neighbour upsampled)
  n_unc       voxels in ``layers_uncertain``
  n_cell      voxels on the cell's segments (``mutex_watershed_1_1_1`` ids of the cell, incl. soma-fill ids)
  n_seg       voxels on any non-zero segment
  shell_cell  voxels of the object's shell (dilation by ``shell`` voxels, minus mito voxels) on the cell
  shell_seg   shell voxels on any non-zero segment (id 0 = boundary voxels are left out of the ratio)
  n_soma      voxels in the cell's soma mask (if given; 0 otherwise)
  com, bmin, bmax
The shell is computed inside the box only; for objects cut by box faces the counts are summed over the pieces.
"""

from __future__ import annotations

import numpy as np
from scipy import ndimage as ndi

FACES = ("x0", "x1", "y0", "y1", "z0", "z1")
STAT_KEYS = ("count", "n_ipl", "n_unc", "n_cell", "n_seg", "shell_cell", "shell_seg", "n_soma")


def isin_sorted(a: np.ndarray, sorted_ids: np.ndarray) -> np.ndarray:
    """``np.isin(a, sorted_ids)`` for uint64 ids via binary search (fast for few ids, large ``a``)."""
    if sorted_ids.size == 0:
        return np.zeros(a.shape, bool)
    i = np.searchsorted(sorted_ids, a)
    i[i == sorted_ids.size] = 0
    return sorted_ids[i] == a


def _ellipsoid(r) -> np.ndarray:
    r = np.asarray(r)
    g = np.mgrid[tuple(slice(-x, x + 1) for x in r)]
    return (sum((g[i] / max(r[i], 1e-9)) ** 2 for i in range(3)) <= 1.0001) if np.all(r > 0) else np.ones(2 * r + 1, bool)


def box_stats(lab: np.ndarray, seg: np.ndarray, cell_ids_sorted: np.ndarray, ipl: np.ndarray, unc: np.ndarray,
              offset, shell=(3, 3, 1), soma: np.ndarray | None = None) -> dict:
    """Statistics of every object in one box (see module docstring). All arrays (x, y, z), same shape."""
    k = int(lab.max())
    flat = lab.ravel()
    bc = lambda w=None: np.bincount(flat, weights=None if w is None else w.ravel(), minlength=k + 1)[1:]
    cell = isin_sorted(seg, cell_ids_sorted)
    segnz = seg > 0
    out = {"count": bc().astype(np.int64), "n_ipl": bc(ipl).astype(np.int64), "n_unc": bc(unc).astype(np.int64),
           "n_cell": bc(cell).astype(np.int64), "n_seg": bc(segnz).astype(np.int64),
           "n_soma": bc(soma).astype(np.int64) if soma is not None else np.zeros(k, np.int64)}
    off = np.asarray(offset, np.int64)
    sl = ndi.find_objects(lab, max_label=k)
    st = _ellipsoid(shell)
    r = np.asarray(shell)
    shell_cell = np.zeros(k, np.int64)
    shell_seg = np.zeros(k, np.int64)
    bmin = np.zeros((k, 3), np.int64)
    bmax = np.zeros((k, 3), np.int64)
    com = np.zeros((k, 3))
    for j, s in enumerate(sl):
        if s is None:
            continue
        a = np.array([x.start for x in s]); b = np.array([x.stop for x in s])
        bmin[j], bmax[j] = a + off, b + off
        pa, pb = np.maximum(a - r, 0), np.minimum(b + r, lab.shape)
        ps = tuple(slice(u, v) for u, v in zip(pa, pb))
        sub = lab[ps]
        m = sub == j + 1
        w = np.argwhere(m)
        com[j] = w.mean(0) + pa + off
        sh = ndi.binary_dilation(m, st) & (sub == 0)
        shell_cell[j] = np.count_nonzero(sh & cell[ps])
        shell_seg[j] = np.count_nonzero(sh & segnz[ps])
    out.update(shell_cell=shell_cell, shell_seg=shell_seg, com=com, bmin=bmin, bmax=bmax)
    out.update({f"face_{f}": face for f, face in zip(FACES, (lab[0], lab[-1], lab[:, 0], lab[:, -1],
                                                              lab[:, :, 0], lab[:, :, -1]))})
    return out


class UnionFind:
    def __init__(self, n: int):
        self.p = np.arange(n)

    def find(self, x: int) -> int:
        r = x
        while self.p[r] != r:
            r = self.p[r]
        while self.p[x] != r:
            self.p[x], x = r, self.p[x]
        return r

    def union(self, a: int, b: int):
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.p[max(ra, rb)] = min(ra, rb)


def touching_faces(boxes: dict) -> list[tuple[str, str, int]]:
    """Pairs (a, b, axis) of boxes whose faces touch: a's end == b's start along ``axis`` and their
    cross-sections overlap. ``boxes``: {name: (offset, size)}."""
    out = []
    items = [(n, np.asarray(o), np.asarray(s)) for n, (o, s) in boxes.items()]
    for na, oa, sa in items:
        for nb, ob, sb in items:
            for ax in range(3):
                if oa[ax] + sa[ax] != ob[ax]:
                    continue
                o = [i for i in range(3) if i != ax]
                lo = np.maximum(oa[o], ob[o]); hi = np.minimum(oa[o] + sa[o], ob[o] + sb[o])
                if np.all(hi > lo):
                    out.append((na, nb, ax))
    return out


def face_pairs(fa: np.ndarray, oa, fb: np.ndarray, ob, frac: float) -> list[tuple[int, int]]:
    """Object pairs across one face. ``fa``/``fb``: 2D faces (the two in-plane axes, in order) of boxes A and B,
    with in-plane mag-1 offsets ``oa``/``ob``. A pair counts when its contact covers >= ``frac`` of the smaller of
    the two objects' cross-sections on the common part of the face (as organelles' ipl_export)."""
    oa, ob = np.asarray(oa), np.asarray(ob)
    lo = np.maximum(oa, ob); hi = np.minimum(oa + fa.shape, ob + fb.shape)
    if np.any(hi <= lo):
        return []
    a = fa[lo[0] - oa[0]:hi[0] - oa[0], lo[1] - oa[1]:hi[1] - oa[1]].astype(np.int64).ravel()
    b = fb[lo[0] - ob[0]:hi[0] - ob[0], lo[1] - ob[1]:hi[1] - ob[1]].astype(np.int64).ravel()
    m = (a > 0) & (b > 0)
    if not m.any():
        return []
    key, cnt = np.unique(a[m] << 32 | b[m], return_counts=True)
    area_a = np.bincount(a, minlength=int(a.max()) + 1)
    area_b = np.bincount(b, minlength=int(b.max()) + 1)
    pa, pb = key >> 32, key & 0xFFFFFFFF
    ok = cnt >= frac * np.minimum(area_a[pa], area_b[pb])
    return list(zip(pa[ok].tolist(), pb[ok].tolist()))
