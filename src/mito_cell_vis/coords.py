"""Explicit coordinate and axis conversions (CLAUDE.md, "Coordinate conventions").

Canonical form: mag-1 voxel coordinates in (x, y, z) order, 16 x 16 x 35 nm.
"""

from __future__ import annotations

import numpy as np

VOXEL_SIZE_XYZ_NM = np.array([16.0, 16.0, 35.0])
SHARD_SIZE_XYZ = np.array([1024, 1024, 1024])  # mag-1 shard edge of the input datasets


def vox_to_nm(xyz_vox) -> np.ndarray:
    """Mag-1 voxel (x, y, z) -> nanometres (x, y, z)."""
    return np.asarray(xyz_vox, dtype=np.float64) * VOXEL_SIZE_XYZ_NM


def nm_to_vox(xyz_nm) -> np.ndarray:
    """Nanometres (x, y, z) -> mag-1 voxel (x, y, z), float (round explicitly if needed)."""
    return np.asarray(xyz_nm, dtype=np.float64) / VOXEL_SIZE_XYZ_NM


def xyz_to_zyx(a: np.ndarray) -> np.ndarray:
    """Array axis order (x, y, z) -> (z, y, x), as a view."""
    return np.transpose(a, (2, 1, 0))


zyx_to_xyz = xyz_to_zyx  # the same permutation is its own inverse


def shards_for_points(xyz_vox, shard=SHARD_SIZE_XYZ) -> np.ndarray:
    """Unique shard-grid offsets (mag-1 voxels, x y z) of the shards that contain the points."""
    p = np.asarray(xyz_vox, dtype=np.int64).reshape(-1, 3)
    return np.unique((p // shard) * shard, axis=0)


def relabel_sequential_u64(ids: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Map uint64 segment ids to compact labels 0..n (0 stays 0).

    Segment ids go up to ~6.4e10, beyond uint32 and float32's exact integer
    range (2**24), so they must not be passed as scalars to VTK, PyVista or
    colormaps. Returns ``(labels, lut)`` with ``lut[label] == original id``.
    Labels are uint32; they are exact as float32 only while ``len(lut) <= 2**24``.
    """
    ids = np.asarray(ids, dtype=np.uint64)
    lut, inv = np.unique(ids, return_inverse=True)
    if lut[0] != 0:
        lut = np.concatenate([np.zeros(1, np.uint64), lut])
        inv = inv + 1
    return inv.reshape(ids.shape).astype(np.uint32), lut


def in_sorted_u64(a: np.ndarray, ids_sorted: np.ndarray) -> np.ndarray:
    """Membership of uint64 array ``a`` in sorted uint64 ``ids_sorted`` (searchsorted; no casts, any shape)."""
    a = np.asarray(a)
    ids_sorted = np.asarray(ids_sorted)
    if a.dtype != np.uint64 or ids_sorted.dtype != np.uint64:
        raise TypeError("expects uint64 arrays")
    if ids_sorted.size == 0:
        return np.zeros(a.shape, bool)
    i = np.searchsorted(ids_sorted, a)
    np.minimum(i, ids_sorted.size - 1, out=i)
    return ids_sorted[i] == a
