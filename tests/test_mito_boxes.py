"""Region grid -> per-shard inference boxes (mag-1 x y z) and back to mag-1 masks."""

import numpy as np

from mito_cell_vis.mito_boxes import GRID_MAG, SHARD, Region, shard_boxes


def _region(offset, shape, on):
    reg = np.zeros(shape, bool)
    for idx in on:
        reg[idx] = True
    z = np.zeros(shape, bool)
    return Region(np.array(offset), z, z, z, reg)


def test_shard_boxes_split_at_shard_faces():
    off = (SHARD - 2 * GRID_MAG[0], 0, 0)  # grid cells 0,1 in shard x=0, cells 2.. in shard x=1
    r = _region(off, (6, 4, 4), [(0, 1, 2), (1, 1, 2), (2, 0, 0), (5, 3, 3)])
    boxes = sorted(shard_boxes(r), key=lambda b: b.offset)
    assert len(boxes) == 2
    a, b = boxes
    assert tuple(a.offset) == (SHARD - 32, 16, 16) and tuple(a.size) == (32, 16, 8)
    assert tuple(b.offset) == (SHARD, 0, 0) and tuple(b.size) == (64, 64, 32)
    for box in boxes:  # every box lies inside one shard
        o, s = np.array(box.offset), np.array(box.size)
        assert np.all(o // SHARD == (o + s - 1) // SHARD)


def test_crop_mag1_roundtrip():
    r = _region((32, 64, 16), (5, 5, 5), [(2, 3, 1)])
    (box,) = shard_boxes(r)
    m = r.crop_mag1(box)
    assert m.shape == tuple(box.size) and m.all()
    big = type(box)(tuple(r.offset), tuple(np.array(r.region.shape) * GRID_MAG))
    m = r.crop_mag1(big)
    assert m.sum() == np.prod(GRID_MAG)
    assert m[2 * 16, 3 * 16, 1 * 8] and not m[0, 0, 0]
