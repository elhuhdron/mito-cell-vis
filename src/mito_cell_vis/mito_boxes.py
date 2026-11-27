"""Inference boxes for per-cell mito export: tight boxes around a cell, restricted to retinal layers.

Region to infer, on a coarse grid (mag 16-16-8, the finest mag of the retinal layers v4):

    region = dilate(cell, cell_margin_um) & dilate(layers, layer_margin_um)   (restrict_to_layers=True)
    region = dilate(cell, cell_margin_um)                                     (restrict_to_layers=False)

- ``cell``: voxels of the cell's segments (read at mag 4-4-2 shard by shard, reduced to the grid with "any"),
  holes filled. Only the given shards are read (those the cell's meshes touch), and of those only shards
  within ``cell_margin_um + layer_margin_um`` of the layers: cell voxels farther away cannot reach the region. The margin covers mitos that are separate segments in the oversegmentation and the window
  context of the watershed.
- ``layers``: the requested layers of retinal layers v4 (e.g. IPL). The margin keeps objects that straddle a
  layer boundary whole, so that an object-level overlap rule can be applied afterwards (docs/plan.md).
  Without the restriction the layers are still computed (for the per-object layer fractions) and every shard of
  the cell is read.

Boxes: the bounding box of the region inside each 1024^3 mag-1 shard (one inference box per shard), aligned
to the grid. Coordinates are mag-1 voxels (x, y, z) throughout; masks are (x, y, z) arrays.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import ndimage as ndi

from organelles.retina_layers import LAYER_IDS, layer_labels
from organelles.roi import Roi
from organelles.wk_read import Layer

GRID_MAG = np.array([16, 16, 8])  # region grid = finest mag of retinal layers v4
SHARD = 1024
VOXEL_NM = np.array([16.0, 16.0, 35.0])


@dataclass
class Region:
    offset: np.ndarray  # mag-1 voxel (x, y, z) of grid cell [0, 0, 0]; multiple of GRID_MAG
    cell: np.ndarray  # bool (x, y, z) at GRID_MAG
    layer: np.ndarray  # bool: in the requested layers
    uncertain: np.ndarray  # bool: layers_uncertain
    region: np.ndarray  # bool: area to infer
    n_shards_read: int = 0

    def roi(self) -> Roi:
        return Roi(tuple(self.offset), tuple(np.array(self.region.shape) * GRID_MAG))

    def crop_mag1(self, roi: Roi, which: str = "region") -> np.ndarray:
        """``which`` mask for a mag-1 ROI (x, y, z), nearest-neighbour upsampled; ROI aligned to the grid."""
        a = getattr(self, which)
        o = (np.array(roi.offset) - self.offset)
        e = o + np.array(roi.size)
        if np.any(o % GRID_MAG) or np.any(e % GRID_MAG) or np.any(o < 0):
            raise ValueError(f"ROI {roi} not aligned to the region grid or outside it")
        g0, g1 = o // GRID_MAG, e // GRID_MAG
        out = np.zeros(g1 - g0, bool)
        sub = a[g0[0]:g1[0], g0[1]:g1[1], g0[2]:g1[2]]
        out[: sub.shape[0], : sub.shape[1], : sub.shape[2]] = sub
        return out.repeat(GRID_MAG[0], 0).repeat(GRID_MAG[1], 1).repeat(GRID_MAG[2], 2)


def _dilate(mask: np.ndarray, r_um: float) -> np.ndarray:
    if r_um <= 0:
        return mask.copy()
    return ndi.distance_transform_edt(~mask, sampling=GRID_MAG * VOXEL_NM / 1000) <= r_um


def cell_region(
    seg442: Layer,
    cell_ids: np.ndarray,
    lo_vox,
    hi_vox,
    layers=("IPL",),
    cell_margin_um: float = 1.0,
    layer_margin_um: float = 2.0,
    shards=None,
    threads: int = 32,
    restrict_to_layers: bool = True,
) -> Region:
    """Region for a cell whose voxels lie within the mag-1 box [lo_vox, hi_vox) (e.g. its mesh bounds).

    ``seg442`` is the segmentation opened at mag 4-4-2 (read-only). ``shards``: (n, 3) shard indices
    (mag-1 coordinate // 1024) that contain the cell; default all shards of the box.
    """
    from concurrent.futures import ThreadPoolExecutor

    if tuple(seg442.mag) != (4, 4, 2):
        raise ValueError("expects the segmentation at mag 4-4-2")
    cell_ids = np.asarray(cell_ids, dtype=np.uint64)
    pad = np.ceil((max(cell_margin_um, layer_margin_um) + 1) * 1000 / (GRID_MAG * VOXEL_NM)).astype(int) * GRID_MAG
    bb_lo = np.array(seg442.bbox_offset)
    bb_hi = (bb_lo + np.array(seg442.bbox_size)) // GRID_MAG * GRID_MAG
    lo = np.maximum((np.asarray(lo_vox) // GRID_MAG) * GRID_MAG - pad, bb_lo)
    hi = np.minimum(-(-np.asarray(hi_vox) // GRID_MAG) * GRID_MAG + pad, bb_hi)
    shape = (hi - lo) // GRID_MAG
    roi = Roi(tuple(lo), tuple(hi - lo))
    lab = layer_labels(roi, mag=tuple(GRID_MAG))
    layer = np.isin(lab, [LAYER_IDS[n] for n in layers])
    uncertain = layer_labels(roi, mag=tuple(GRID_MAG), layer="layers_uncertain") > 0
    near = _dilate(layer, cell_margin_um + layer_margin_um)

    s0, s1 = lo // SHARD, -(-hi // SHARD)
    if shards is None:
        shards = np.stack(np.meshgrid(*[np.arange(a, b) for a, b in zip(s0, s1)], indexing="ij"), -1).reshape(-1, 3)
    jobs = []
    for sh in np.unique(np.asarray(shards, dtype=np.int64).reshape(-1, 3), axis=0):
        a = np.maximum(sh * SHARD, lo)
        b = np.minimum((sh + 1) * SHARD, hi)
        if np.any(b <= a):
            continue
        ga, gb = (a - lo) // GRID_MAG, (b - lo) // GRID_MAG
        if not restrict_to_layers or near[ga[0]:gb[0], ga[1]:gb[1], ga[2]:gb[2]].any():
            jobs.append((a, b))
    f = GRID_MAG // np.array(seg442.mag)  # 4-4-2 voxels per grid cell: (4, 4, 4)

    def read(ab):
        a, b = ab
        m = np.isin(seg442.read(Roi(tuple(a), tuple(b - a))), cell_ids)
        return a, m.reshape(m.shape[0] // f[0], f[0], m.shape[1] // f[1], f[1], m.shape[2] // f[2], f[2]).any((1, 3, 5))

    cell = np.zeros(shape, bool)
    with ThreadPoolExecutor(threads) as ex:
        for a, g in ex.map(read, jobs):
            ga = (a - lo) // GRID_MAG
            cell[ga[0]:ga[0] + g.shape[0], ga[1]:ga[1] + g.shape[1], ga[2]:ga[2] + g.shape[2]] = g
    cell = ndi.binary_fill_holes(cell)
    self_n_read = len(jobs)
    region = _dilate(cell, cell_margin_um)
    if restrict_to_layers:
        region &= _dilate(layer, layer_margin_um)
    return Region(lo, cell, layer, uncertain, region, self_n_read)


def shard_boxes(reg: Region) -> list[Roi]:
    """One box per 1024^3 shard: the bounding box of ``reg.region`` inside that shard (mag-1, grid-aligned)."""
    idx = np.argwhere(reg.region)
    if len(idx) == 0:
        return []
    lo1 = idx * GRID_MAG + reg.offset  # mag-1 corner of each grid cell
    key = lo1 // SHARD
    order = np.lexsort(key.T[::-1])
    key, lo1 = key[order], lo1[order]
    _, start = np.unique(key, axis=0, return_index=True)
    ends = np.r_[start[1:], len(lo1)]
    boxes = []
    for s, e in zip(start, ends):
        a = lo1[s:e].min(0)
        b = lo1[s:e].max(0) + GRID_MAG
        boxes.append(Roi(tuple(int(v) for v in a), tuple(int(v) for v in b - a)))
    return boxes
