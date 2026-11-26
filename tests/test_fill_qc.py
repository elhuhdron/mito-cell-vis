"""Soma fill and block-face check on synthetic volumes."""

import numpy as np

from mito_cell_vis.fill import soma_fill
from mito_cell_vis.qc import BLOCK, exposed_block_faces

BIG = np.uint64(2**40 + 7)  # ids above 2**32 must survive


def _ball(shape, c, r):
    g = np.indices(shape).transpose(1, 2, 3, 0)
    return ((g - c) ** 2).sum(-1) <= r * r


def test_soma_fill_adds_interior_and_keeps_neurite_out():
    shape = (80, 80, 80)
    seg = np.full(shape, 5, dtype=np.uint64)  # background: another object
    soma = _ball(shape, (40, 40, 40), 20)
    seg[soma] = BIG
    inner = _ball(shape, (40, 40, 40), 4)
    seg[inner] = 9  # organelle inside the soma, not in the cell
    seg[_ball(shape, (48, 40, 40), 2)] = 0  # boundary label inside the soma
    seg[38:42, 38:42, 0:20] = np.uint64(2**40 + 8)  # thin neurite of the cell
    seg[60:64, 10:14, 10:14] = 11  # a separate object outside
    f = soma_fill(seg, np.array([BIG, 2**40 + 8], dtype=np.uint64), (100.0, 100.0, 100.0), open_um=0.8)
    assert f.added_ids.tolist() == [9]
    assert f.residual.sum() > 0 and not f.residual[_ball(shape, (40, 40, 40), 15) == 0].any()
    assert not f.soma[38:42, 38:42, 0:12].any()  # neurite removed by the opening
    assert f.added_ids.dtype == np.uint64


class _FakeLayer:
    """Minimal stand-in for organelles.wk_read.Layer (mag 1)."""

    def __init__(self, arr):
        self.arr = arr
        self.mag = (1, 1, 1)
        self.voxel_size_xyz = (16.0, 16.0, 35.0)
        self.bbox_offset = (0, 0, 0)
        self.bbox_size = arr.shape

    def read(self, roi):
        (x0, y0, z0), (x1, y1, z1) = roi.offset, roi.end
        return self.arr[x0:x1, y0:y1, z0:z1]


def test_exposed_block_faces_counts_only_non_cell_neighbours():
    shape = (BLOCK + 20, 20, 20)
    arr = np.zeros(shape, dtype=np.uint64)
    arr[BLOCK - 10 : BLOCK, 5:15, 5:15] = BIG  # cell piece ending at the block face x = 512
    arr[BLOCK : BLOCK + 10, 5:10, 5:15] = 3  # continuation in the cell
    arr[BLOCK : BLOCK + 10, 10:15, 5:15] = 4  # not in the cell
    lay = _FakeLayer(arr)
    q = exposed_block_faces(lay, BIG, np.array([BIG, 3], dtype=np.uint64), (BLOCK - 10, 5, 5), (BLOCK, 15, 15))
    assert np.isclose(q["exposed_um2"], 5 * 10 * 16 * 35 / 1e6, atol=0.01)
    x, y, z = q["pos"]
    assert arr[x, y, z] == BIG
