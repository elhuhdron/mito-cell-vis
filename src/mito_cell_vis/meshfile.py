"""Read-only reader for Voxelytics ``MeshfileArtifact`` meshfiles (zarr3 variant).

Layout (``meshes/meshfile`` of a segmentation layer):

- ``bucket_offsets`` (uint64, n_buckets + 1) and ``buckets`` (uint64, (n, 3)):
  a hash table. Bucket ``b`` holds rows ``bucket_offsets[b] : bucket_offsets[b+1]``
  of ``buckets``; each row is ``(segment_id, manifest_start, manifest_end)``
  (byte offsets into ``neuroglancer``).
- Bucket of a segment: MurmurHash3 x64_128 of the id as 8 **big-endian** bytes
  (seed 0), the second 64-bit half read as a signed integer, ``abs(h) % n_buckets``.
  Determined empirically on this meshfile (278 of 278 sampled rows; 2026-11-26),
  see ``tests/test_meshfile.py``.
- ``neuroglancer`` (uint8): Neuroglancer multi-resolution "legacy" mesh blobs.
  At ``manifest_offset`` is the manifest; the Draco fragments of the segment are
  stored immediately before it, in manifest order.
- Draco decodes fragment vertices to model units relative to their chunk
  (Draco's own quantisation, ``vertex_quantization_bits``, is undone by the
  decoder): ``model = grid_origin + vertex_offset + chunk_shape * lod_scale *
  chunk_position + vertex``. Model space (mag 4-4-2 voxels) -> nm with the
  3 x 4 ``transform``.

Output vertices are in **nanometres, (x, y, z)**. Arrays are opened with
``read=True, write=False``.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import DracoPy
import mmh3
import numpy as np
import tensorstore as ts


def _open_ro(path: Path) -> ts.TensorStore:
    spec = {"driver": "zarr3", "kvstore": {"driver": "file", "path": str(path)}}
    return ts.open(spec, read=True, write=False, create=False, delete_existing=False, open=True).result()


def bucket_of(segment_id, n_buckets: int) -> int:
    h = mmh3.hash64(np.uint64(segment_id).byteswap().tobytes(), seed=0, signed=True)[1]
    return abs(int(h)) % n_buckets


@dataclass
class Mesh:
    segment_id: np.uint64
    vertices_nm: np.ndarray  # float64 (n, 3), x y z
    faces: np.ndarray  # int64 (m, 3)


class MeshFile:
    def __init__(self, path: str | Path):
        import json

        self.path = Path(path)
        with open(self.path / "zarr.json", "r") as f:
            attrs = json.load(f)["attributes"]["voxelytics"]
        if attrs["artifact_class"] != "MeshfileArtifact":
            raise ValueError(f"not a MeshfileArtifact: {attrs['artifact_class']}")
        a = attrs["artifact_attributes"]
        if a["hash_function"] != "murmurhash3_x64_128" or a["mesh_format"] != "draco":
            raise ValueError(f"unsupported meshfile: {a['hash_function']}, {a['mesh_format']}")
        self.attrs = a
        self.n_buckets = int(a["n_buckets"])
        self.bits = int(a["vertex_quantization_bits_per_lod"][0])
        self.transform = np.array(a["transform"], dtype=np.float64)  # 3 x 4, model -> nm
        self.bucket_offsets = _open_ro(self.path / "bucket_offsets")
        self.buckets = _open_ro(self.path / "buckets")
        self.blob = _open_ro(self.path / "neuroglancer")

    def locate(self, segment_id) -> tuple[int, int] | None:
        """(manifest_offset, manifest_length) in bytes of a segment, or None if absent."""
        sid = np.uint64(segment_id)
        b = bucket_of(sid, self.n_buckets)
        lo, hi = (int(v) for v in self.bucket_offsets[b : b + 2].read().result())
        if hi <= lo:
            return None
        rows = self.buckets[lo:hi].read().result()
        hit = rows[rows[:, 0] == sid]
        if len(hit) == 0:
            return None
        return int(hit[0, 1]), int(hit[0, 2] - hit[0, 1])

    def _read_bytes(self, start: int, length: int) -> bytes:
        return self.blob[start : start + length].read().result().tobytes()

    def mesh(self, segment_id, lod: int = 0) -> Mesh | None:
        loc = self.locate(segment_id)
        if loc is None:
            return None
        off, length = loc
        man = self._read_bytes(off, length)
        chunk_shape = np.frombuffer(man, "<f4", 3, 0).astype(np.float64)
        grid_origin = np.frombuffer(man, "<f4", 3, 12).astype(np.float64)
        num_lods = int(np.frombuffer(man, "<u4", 1, 24)[0])
        p = 28
        lod_scales = np.frombuffer(man, "<f4", num_lods, p).astype(np.float64); p += 4 * num_lods
        vertex_offsets = np.frombuffer(man, "<f4", 3 * num_lods, p).reshape(num_lods, 3).astype(np.float64)
        p += 12 * num_lods
        n_frag = np.frombuffer(man, "<u4", num_lods, p).astype(np.int64); p += 4 * num_lods
        positions, sizes = [], []
        for k in range(num_lods):
            n = int(n_frag[k])
            positions.append(np.frombuffer(man, "<u4", 3 * n, p).reshape(3, n).T.astype(np.float64)); p += 12 * n
            sizes.append(np.frombuffer(man, "<u4", n, p).astype(np.int64)); p += 4 * n
        if p != length:
            raise ValueError(f"manifest of {segment_id}: parsed {p} of {length} bytes")

        all_sizes = np.concatenate(sizes)
        data_start = off - int(all_sizes.sum())
        frag_start = data_start + np.concatenate([[0], np.cumsum(all_sizes)])
        first = int(sum(n_frag[:lod]))
        nl = int(n_frag[lod])
        if nl == 0:
            return None
        blob = self._read_bytes(int(frag_start[first]), int(frag_start[first + nl] - frag_start[first]))
        base = int(frag_start[first])

        scale = chunk_shape * lod_scales[lod]
        verts, faces, nv = [], [], 0
        for j in range(nl):
            s = int(frag_start[first + j]) - base
            size = int(sizes[lod][j])
            if size == 0:
                continue
            d = DracoPy.decode(blob[s : s + size])
            v = np.asarray(d.points, dtype=np.float64).reshape(-1, 3)
            f = np.asarray(d.faces, dtype=np.int64).reshape(-1, 3)
            model = grid_origin + vertex_offsets[lod] + scale * positions[lod][j] + v
            verts.append(model)
            faces.append(f + nv)
            nv += len(v)
        if not verts:
            return None
        model = np.concatenate(verts)
        nm = model @ self.transform[:, :3].T + self.transform[:, 3]
        return Mesh(np.uint64(segment_id), nm, np.concatenate(faces))
