"""Per-box mito statistics and merging across box faces."""

import numpy as np

from mito_cell_vis.mito_objects import UnionFind, box_stats, face_pairs, isin_sorted, touching_faces


def test_isin_sorted_uint64():
    ids = np.array([5, 2**40 + 3, 64_000_000_000], np.uint64)
    a = np.array([[0, 5, 2**40 + 3], [2**40 + 2, 64_000_000_000, 7]], np.uint64)
    assert (isin_sorted(a, np.sort(ids)) == np.isin(a, ids)).all()


def test_box_stats_counts_and_shell():
    lab = np.zeros((20, 20, 6), np.uint32)
    lab[5:10, 5:10, 2:4] = 1                      # mito inside the cell
    lab[16:19, 16:19, 2:4] = 2                    # mito in another segment
    seg = np.full(lab.shape, 9, np.uint64)        # neighbour
    seg[:13, :13] = 2**40                         # the cell
    seg[lab == 1] = 77                            # mito 1 is its own segment (not in the cell)
    ipl = np.zeros(lab.shape, bool); ipl[:, :, :3] = True
    unc = np.zeros(lab.shape, bool)
    st = box_stats(lab, seg, np.array([2**40], np.uint64), ipl, unc, (100, 200, 300))
    assert st["count"].tolist() == [50, 18]
    assert st["n_ipl"].tolist() == [25, 9]
    assert st["n_cell"].tolist() == [0, 0]
    assert st["shell_seg"][0] > 0 and st["shell_cell"][0] == st["shell_seg"][0]   # surrounded by the cell
    assert st["shell_cell"][1] == 0
    assert st["bmin"][0].tolist() == [105, 205, 302] and st["bmax"][0].tolist() == [110, 210, 304]
    assert st["face_x0"].shape == (20, 6) and st["face_z1"].shape == (20, 20)


def test_merge_across_shard_face():
    boxes = {"a": ((0, 0, 0), (1024, 64, 16)), "b": ((1024, 16, 0), (32, 64, 16)), "c": ((0, 2048, 0), (8, 8, 8))}
    pairs = touching_faces(boxes)
    assert pairs == [("a", "b", 0)]
    la = np.zeros((1024, 64, 16), np.uint32); la[-3:, 20:30, 4:8] = 3
    lb = np.zeros((32, 64, 16), np.uint32); lb[:5, 4:14, 4:8] = 1           # same object (b's y offset is 16)
    lb[:5, 40:50, 4:8] = 2                                                 # touches nothing in a
    fp = face_pairs(la[-1], (0, 0), lb[0], (16, 0), 0.5)
    assert fp == [(3, 1)]
    uf = UnionFind(5)
    uf.union(2, 3 + 1)
    assert uf.find(4) == uf.find(2)
