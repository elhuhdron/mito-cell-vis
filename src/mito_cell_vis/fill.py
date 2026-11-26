"""Filling a cell's soma: interior segments and leftover voxels.

The soma in ``mutex_watershed_1_1_1`` is speckled with small segments that are
not in the cell's set (organelles, ER, boundary label 0). This module finds
them from a segmentation box (any mag; arrays in (x, y, z) order):

1. ``cell`` = voxels whose id is in the cell's set;
2. morphological closing (radius ``close_um``) and 3D hole filling;
3. opening (radius ``open_um``) keeps the thick soma and drops the neurites;
   the largest component is the soma;
4. non-cell segments with at least ``min_frac`` of their voxels (within the box)
   inside the soma are interior segments to add;
5. what is left (soma voxels in neither the set nor the added segments, mostly
   id 0) is returned as the voxel fill, restricted to the soma shrunk by
   ``residual_inset_um`` so that it stays inside the segment meshes (the closed
   soma reaches slightly past the membrane; without the inset the fill shows
   through the surface).

Morphology uses Euclidean distance transforms with the physical voxel size, so
radii are in micrometres regardless of anisotropy.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import ndimage as ndi


@dataclass
class SomaFill:
    soma: np.ndarray  # bool (x, y, z): soma region
    added_ids: np.ndarray  # uint64: interior segments to add to the cell
    added_frac: np.ndarray  # float: fraction of each added segment inside the soma
    residual: np.ndarray  # bool (x, y, z): interior soma voxels not covered by any cell/added segment


def _dilate(mask, r_nm, vs):
    return ndi.distance_transform_edt(~mask, sampling=vs) <= r_nm


def _erode(mask, r_nm, vs):
    return ndi.distance_transform_edt(mask, sampling=vs) > r_nm


def soma_fill(
    seg: np.ndarray,
    cell_ids: np.ndarray,
    voxel_size_nm,
    *,
    close_um: float = 0.5,
    open_um: float = 2.5,
    min_frac: float = 0.7,
    residual_inset_um: float = 0.3,
) -> SomaFill:
    if seg.dtype != np.uint64:
        raise TypeError("segment ids must stay uint64")
    vs = np.asarray(voxel_size_nm, dtype=np.float64)
    cell_ids = np.asarray(cell_ids, dtype=np.uint64)
    cell = np.isin(seg, cell_ids)
    # pad so that closing/opening do not stick to the box faces
    pad = int(np.ceil(max(close_um, open_um) * 1000 / vs.min())) + 2
    c = np.pad(cell, pad)
    closed = _erode(_dilate(c, close_um * 1000, vs), close_um * 1000, vs)
    filled = ndi.binary_fill_holes(closed | c)
    opened = _dilate(_erode(filled, open_um * 1000, vs), open_um * 1000, vs) & filled
    lab, n = ndi.label(opened)
    if n == 0:
        raise ValueError("no soma found: nothing survives the opening")
    sizes = np.bincount(lab.ravel())
    sizes[0] = 0
    soma = (lab == sizes.argmax())[pad:-pad, pad:-pad, pad:-pad]

    inside_ids, inside_counts = np.unique(seg[soma & ~cell & (seg != 0)], return_counts=True)
    total_ids, total_counts = np.unique(seg, return_counts=True)
    tot = total_counts[np.searchsorted(total_ids, inside_ids)]
    frac = inside_counts / tot
    keep = frac >= min_frac
    added = inside_ids[keep].astype(np.uint64)
    inner = _erode(np.pad(soma, 1), residual_inset_um * 1000, vs)[1:-1, 1:-1, 1:-1]
    residual = inner & ~cell & ~np.isin(seg, added)
    return SomaFill(soma, added, frac[keep], residual)
