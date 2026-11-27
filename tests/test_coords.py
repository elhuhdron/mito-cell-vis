import numpy as np

from mito_cell_vis.coords import (
    nm_to_vox,
    relabel_sequential_u64,
    shards_for_points,
    vox_to_nm,
    xyz_to_zyx,
    zyx_to_xyz,
)


def test_vox_nm_roundtrip():
    v = np.array([[100, 200, 30]])
    np.testing.assert_allclose(vox_to_nm(v), [[1600, 3200, 1050]])
    np.testing.assert_allclose(nm_to_vox(vox_to_nm(v)), v)


def test_axis_swap():
    a = np.zeros((2, 3, 4))  # x y z
    assert xyz_to_zyx(a).shape == (4, 3, 2)
    assert zyx_to_xyz(xyz_to_zyx(a)).shape == a.shape


def test_shards_for_points():
    pts = [[0, 0, 0], [1023, 5, 5], [1024, 0, 2047], [50000, 66000, 5700]]
    s = shards_for_points(pts)
    assert s.tolist() == [[0, 0, 0], [1024, 0, 1024], [49152, 65536, 5120]]


def test_relabel_keeps_large_ids_exact():
    big = np.uint64(63_587_090_779)
    ids = np.array([[0, big], [big - np.uint64(1), 0]], dtype=np.uint64)
    lab, lut = relabel_sequential_u64(ids)
    assert lab.dtype == np.uint32 and lab.max() == 2
    assert lut[0] == 0
    np.testing.assert_array_equal(lut[lab], ids)
    # the trap this guards against: float32 cannot hold these ids
    assert np.float32(big) == np.float32(big - np.uint64(1))


def test_relabel_without_background():
    lab, lut = relabel_sequential_u64(np.array([5, 7, 5], dtype=np.uint64))
    assert lab.tolist() == [1, 2, 1] and lut.tolist() == [0, 5, 7]


def test_in_sorted_u64_large_ids():
    from mito_cell_vis.coords import in_sorted_u64
    big = np.uint64(2**53 + 1)  # not representable in float64
    ids = np.array([5, 63_587_090_779, big], dtype=np.uint64)
    a = np.array([[0, 5, 63_587_090_778], [big, big - np.uint64(1), np.uint64(2**64 - 1)]], dtype=np.uint64)
    assert in_sorted_u64(a, ids).tolist() == [[False, True, False], [True, False, False]]
