"""Meshfile hash and decoding, checked against the mutex_watershed_1_1_1 meshfile (read only)."""

import numpy as np
import pytest

from mito_cell_vis import paths
from mito_cell_vis.meshfile import MeshFile, bucket_of

MESHFILE = paths.SEG_DATASET / paths.SEG_LAYER / "meshes" / "meshfile"
N_BUCKETS = 667744118


def test_bucket_of_known_rows():
    # (segment id, bucket) pairs read from bucket_offsets / buckets of the meshfile
    assert bucket_of(31876283583, N_BUCKETS) == 300_000_005
    assert bucket_of(38540154641, N_BUCKETS) == 300_000_009


def test_bucket_of_takes_uint64_above_2_32():
    sid = np.uint64(63_587_090_779)
    assert 0 <= bucket_of(sid, N_BUCKETS) < N_BUCKETS


@pytest.mark.skipif(not MESHFILE.exists(), reason="meshfile not mounted")
def test_mesh_contains_skeleton_node():
    # node 421558 of GC5521 at (31003, 30869, 2259) has segment 27552258195 (comment and voxel lookup agree)
    m = MeshFile(MESHFILE).mesh(27552258195)
    node_nm = np.array([31003, 30869, 2259]) * np.array([16.0, 16.0, 35.0])
    lo, hi = m.vertices_nm.min(0), m.vertices_nm.max(0)
    assert np.all(node_nm >= lo - 100) and np.all(node_nm <= hi + 100)
    assert m.faces.max() < len(m.vertices_nm)


def test_morton_order_x_lowest_bit():
    from mito_cell_vis.meshfile_write import morton_order
    pos = np.array([[1, 1, 0], [0, 0, 1], [1, 0, 0], [0, 1, 0], [0, 0, 0], [2, 0, 0]])
    assert pos[morton_order(pos)].tolist() == [[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0], [0, 0, 1], [2, 0, 0]]
