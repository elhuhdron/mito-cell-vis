"""Write a Voxelytics ``MeshfileArtifact`` (zarr3) holding one segment made of many source segments' meshes.

Used for a precomputed whole-cell mesh in WebKnossos (layer ``cell_<cell>_whole``, id 1): the source meshfile's
Draco fragments of all the cell's segments are decoded, merged per fragment position (chunk of the common grid),
re-encoded, and stored under one id. No remeshing; vertices keep their positions (16-bit quantisation over the
chunk, as in the source, ~1 nm here). Format as read by :mod:`mito_cell_vis.meshfile`:

- group ``zarr.json``: attributes copied from the source, ``n_buckets`` = 1 (the bucket of any id is 0)
- ``bucket_offsets`` uint64 [0, n_rows], ``buckets`` uint64 (n_rows, 3) rows (id, manifest_start, manifest_end)
- ``neuroglancer`` uint8: per id, the Draco fragments followed by the Neuroglancer multi-resolution manifest
  (chunk_shape f4[3], grid_origin f4[3], num_lods u4, lod_scales f4[n], vertex_offsets f4[n, 3],
  num_fragments u4[n], then per LOD positions u4[3, k] (all x, all y, all z) and fragment sizes u4[k]).

Requires all source segments to share one manifest header (chunk shape, grid origin, LODs); checked.
Arrays use the source arrays' codecs (sharding + zstd). Inputs are opened read-only.
"""

from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import DracoPy
import numpy as np
import tensorstore as ts

from mito_cell_vis import paths
from mito_cell_vis.meshfile import MeshFile


def _parse_manifest(man: bytes):
    num_lods = int(np.frombuffer(man, "<u4", 1, 24)[0])
    p = 28 + 4 * num_lods + 12 * num_lods
    n_frag = np.frombuffer(man, "<u4", num_lods, p).astype(np.int64)
    header = man[:p]
    p += 4 * num_lods
    lods = []
    for k in range(num_lods):
        n = int(n_frag[k])
        pos = np.frombuffer(man, "<u4", 3 * n, p).reshape(3, n).T.copy(); p += 12 * n
        sizes = np.frombuffer(man, "<u4", n, p).astype(np.int64); p += 4 * n
        lods.append((pos, sizes))
    if p != len(man):
        raise ValueError(f"manifest: parsed {p} of {len(man)} bytes")
    return header, lods


def morton_order(pos: np.ndarray) -> np.ndarray:
    """Argsort of (n, 3) non-negative integer positions in Z-curve order (x in the lowest bit)."""
    key = np.zeros(len(pos), dtype=np.uint64)
    for bit in range(21):
        for ax in range(3):
            key |= ((pos[:, ax].astype(np.uint64) >> np.uint64(bit)) & np.uint64(1)) << np.uint64(3 * bit + ax)
    return np.argsort(key, kind="stable")


def read_fragments(src: MeshFile, segment_id):
    """(header bytes, [(position, points, faces) per LOD-0 fragment]) of one segment, or None if absent."""
    loc = src.locate(segment_id)
    if loc is None:
        return None
    off, length = loc
    header, lods = _parse_manifest(src._read_bytes(off, length))
    if len(lods) != 1:
        raise ValueError("only single-LOD meshfiles are supported")
    pos, sizes = lods[0]
    start = off - int(sizes.sum())
    blob = src._read_bytes(start, int(sizes.sum()))
    out, s = [], 0
    for j, size in enumerate(sizes):
        if size:
            d = DracoPy.decode(blob[s:s + size])
            out.append((tuple(int(v) for v in pos[j]), np.asarray(d.points, np.float32).reshape(-1, 3),
                        np.asarray(d.faces, np.int64).reshape(-1, 3)))
        s += int(size)
    return header, out


def write_merged_meshfile(src: MeshFile, segment_ids, out: Path, new_id: int = 1, threads: int = 32) -> dict:
    """Merge the meshes of ``segment_ids`` from ``src`` into one segment ``new_id`` of a new meshfile at ``out``."""
    out = paths.check_output_path(out, must_not_exist=True)
    with ThreadPoolExecutor(threads) as ex:
        res = list(ex.map(lambda s: read_fragments(src, s), segment_ids))
    found = [r for r in res if r is not None]
    headers = {h for h, _ in found}
    if len(headers) != 1:
        raise ValueError(f"{len(headers)} different manifest headers: segments are not on one grid")
    header = headers.pop()
    chunk_shape = np.frombuffer(header, "<f4", 3, 0)
    lod_scale = float(np.frombuffer(header, "<f4", 1, 28)[0])
    rng = float(chunk_shape.max() * lod_scale)
    bits = int(src.attrs["vertex_quantization_bits_per_lod"][0])

    by_pos: dict[tuple, list] = {}
    for _, frags in found:
        for p, v, f in frags:
            by_pos.setdefault(p, []).append((v, f))
    positions = np.array(sorted(by_pos), dtype=np.int64)
    positions = positions[morton_order(positions)]

    def encode(p):
        vs, fs, n = [], [], 0
        for v, f in by_pos[tuple(int(x) for x in p)]:
            vs.append(v); fs.append(f + n); n += len(v)
        v, f = np.concatenate(vs), np.concatenate(fs)
        return DracoPy.encode(v, f, quantization_bits=bits, quantization_range=rng,
                              quantization_origin=[0.0, 0.0, 0.0], compression_level=7), len(v), len(f)

    with ThreadPoolExecutor(threads) as ex:
        enc = list(ex.map(encode, positions))
    frags = [e[0] for e in enc]
    sizes = np.array([len(b) for b in frags], dtype="<u4")
    manifest = (header + np.array([len(frags)], "<u4").tobytes() + positions.T.astype("<u4").tobytes()
                + sizes.tobytes())
    data = b"".join(frags)
    blob = np.frombuffer(data + manifest, dtype=np.uint8)
    rows = np.array([[new_id, len(data), len(data) + len(manifest)]], dtype=np.uint64)
    bucket_offsets = np.array([0, len(rows)], dtype=np.uint64)

    src_meta = json.loads((src.path / "zarr.json").read_text())
    src_meta["attributes"]["voxelytics"]["artifact_attributes"]["n_buckets"] = 1
    out.mkdir(parents=True)
    (out / "zarr.json").write_text(json.dumps(src_meta))
    for name, arr in (("bucket_offsets", bucket_offsets), ("buckets", rows), ("neuroglancer", blob)):
        meta = json.loads((src.path / name / "zarr.json").read_text())
        meta["shape"] = list(arr.shape)
        dst = paths.check_output_path(out / name, must_not_exist=True)
        t = ts.open({"driver": "zarr3", "kvstore": {"driver": "file", "path": str(dst)}, "metadata": meta},
                    create=True, delete_existing=False).result()
        t.write(arr).result()
    return dict(segments=len(segment_ids), found=len(found), fragments=len(frags),
                vertices=int(sum(e[1] for e in enc)), faces=int(sum(e[2] for e in enc)), bytes=int(blob.size))
