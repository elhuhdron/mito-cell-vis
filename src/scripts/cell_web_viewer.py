"""Interactive 3D surface of a cell as one self-contained HTML page (three.js, mesh embedded).

Reads <dir>/segments.csv (cell_segments.py) and the skeleton NML, loads the segments' meshes from the
meshfile, decimates each segment (VTK quadric decimation), quantises vertices to uint16 over the bounding box,
and embeds everything gzip + base64 in src/mito_cell_vis/templates/cell_viewer.html. Only the cell's own
segments are shown (the soma-interior fill pieces are hidden inside the soma anyway).

The page loads three.js 0.160.0 from cdn.jsdelivr.net, so it needs internet access; everything else is inline.
Segment ids are kept as strings (uint64 > 2^53 would not survive JavaScript numbers); clicking the surface shows
the segment id and the mag-1 voxel position (x, y, z) for WebKnossos.

With --mitos (mito_meshes.py output) the cell's mitochondria are added (cell see-through by default); click
a mito for its id in the dataset layer mito_<cell>, its volume and position.

Usage:
  python src/scripts/cell_web_viewer.py outputs/GC5521 --nml outputs/annotations/GC5521.nml [--target-faces 500000]
      [--mitos outputs/GC5521/mito/mitos_GC5521.vtp --objects /data/outputs/<run>/objects.csv]
      [--out outputs/GC5521/GC5521_cell_mitos.html]
"""

from __future__ import annotations

import argparse
import base64
import gzip
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import pyvista as pv

from mito_cell_vis import paths
from mito_cell_vis.coords import VOXEL_SIZE_XYZ_NM
from mito_cell_vis.meshfile import MeshFile
from mito_cell_vis.skeletons import load_trees

TEMPLATE = Path(__file__).resolve().parents[1] / "mito_cell_vis" / "templates" / "cell_viewer.html"


def decimate(v_um: np.ndarray, f: np.ndarray, reduction: float, min_faces: int = 64):
    """Quadric decimation of one triangle mesh; small meshes are kept as they are."""
    if reduction <= 0 or len(f) <= min_faces:
        return v_um, f
    poly = pv.PolyData(v_um, np.c_[np.full(len(f), 3), f].ravel())
    d = poly.decimate(reduction)
    if d.n_cells == 0:
        return v_um, f
    return np.asarray(d.points), d.faces.reshape(-1, 4)[:, 1:]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dir", type=Path)
    ap.add_argument("--nml", type=Path, required=True)
    ap.add_argument("--target-faces", type=int, default=500_000)
    ap.add_argument("--out", type=Path, default=None, help="default <dir>/<dir name>_surface.html")
    ap.add_argument("--threads", type=int, default=32)
    ap.add_argument("--mitos", type=Path, default=None, help="mitos_<cell>.vtp (lut next to it)")
    ap.add_argument("--objects", type=Path, default=None, help="objects.csv of the mito run (volumes)")
    ap.add_argument("--mito-reduction", type=float, default=0.5)
    ap.add_argument("--mito-label", default="IPL", help="shown after the mito count, e.g. IPL, all layers")
    args = ap.parse_args()

    segs = pd.read_csv(args.dir / "segments.csv", dtype={"segment_id": np.uint64})
    (tree_name,) = segs.tree.unique()
    ids = segs.segment_id.values.astype(np.uint64)
    (tree,) = [t for t in load_trees(args.nml) if t.name == tree_name]

    t0 = time.time()
    mf = MeshFile(paths.SEG_DATASET / paths.SEG_LAYER / "meshes" / "meshfile")
    with ThreadPoolExecutor(args.threads) as ex:
        meshes = [m for m in ex.map(mf.mesh, ids) if m is not None]
    n_in = sum(len(m.faces) for m in meshes)
    red = max(0.0, 1.0 - args.target_faces / n_in)
    with ThreadPoolExecutor(args.threads) as ex:
        dec = list(ex.map(lambda m: decimate(m.vertices_nm / 1000.0, m.faces, red), meshes))
    print(f"{len(meshes)} segments, {n_in:,} faces -> {sum(len(f) for _, f in dec):,} "
          f"(reduction {red:.2f}, {time.time() - t0:.0f} s)")

    verts, faces, labels, off = [], [], [], 0
    for s, (v, f) in enumerate(dec):
        verts.append(v.astype(np.float64)); faces.append(f.astype(np.int64) + off)
        labels.append(np.full(len(v), s, np.uint16)); off += len(v)
    v = np.concatenate(verts); f = np.concatenate(faces).astype(np.uint32); lab = np.concatenate(labels)
    if len(meshes) >= 65535:
        raise ValueError("more segments than uint16 labels")
    mito = None
    if args.mitos:
        mp = pv.read(args.mitos)
        mlut = np.load(args.mitos.with_name(args.mitos.stem + "_lut.npy"))
        mlab_c = np.asarray(mp.cell_data["label"])
        mv, mf_, ml = [], [], []
        moff = 0
        fc = mp.faces.reshape(-1, 4)[:, 1:]
        order = np.argsort(mlab_c, kind="stable")
        bounds = np.r_[0, np.cumsum(np.bincount(mlab_c, minlength=len(mlut)))]
        for k in range(1, len(mlut)):
            fk = fc[order[bounds[k]:bounds[k + 1]]]
            if len(fk) == 0:
                continue
            used, inv = np.unique(fk.ravel(), return_inverse=True)
            vk, fk = decimate(np.asarray(mp.points)[used], inv.reshape(-1, 3), args.mito_reduction)
            mv.append(vk); mf_.append(fk + moff); ml.append(np.full(len(vk), k - 1, np.uint16)); moff += len(vk)
        mito = (np.concatenate(mv), np.concatenate(mf_).astype(np.uint32), np.concatenate(ml), mlut[1:])
        print(f"mitos: {len(mlut) - 1}, {len(mito[1]):,} faces")
    allv = v if mito is None else np.concatenate([v, mito[0]])
    lo, hi = allv.min(0), allv.max(0)
    q = np.round((v - lo) / (hi - lo) * 65535).astype(np.uint16)

    sk_um = (tree.xyz * VOXEL_SIZE_XYZ_NM / 1000.0).astype(np.float32)
    node_index = {int(n): i for i, n in enumerate(tree.node_ids)}
    sk_edges = np.array([[node_index[int(a)], node_index[int(b)]] for a, b in tree.edges], np.uint32).ravel()

    # 4-byte arrays first so every typed-array view is aligned
    parts, arrays, pos = [], {}, 0
    arrs = [("index", f.ravel()), ("skel_xyz", sk_um.ravel()), ("skel_edges", sk_edges)]
    if mito is not None:
        arrs.append(("m_index", mito[1].ravel()))
    arrs += [("pos_q", q.ravel()), ("label", lab)]
    if mito is not None:
        arrs += [("m_pos_q", np.round((mito[0] - lo) / (hi - lo) * 65535).astype(np.uint16).ravel()),
                 ("m_label", mito[2])]
    for key, arr in arrs:
        b = np.ascontiguousarray(arr).tobytes()
        arrays[key] = {"offset": pos, "length": int(arr.size)}
        parts.append(b); pos += len(b)
        pad = (-pos) % 4
        parts.append(b"\0" * pad); pos += pad
    blob = base64.b64encode(gzip.compress(b"".join(parts), compresslevel=9)).decode("ascii")

    vol_faces = sum(len(fc) for _, fc in dec)
    meta = {
        "tree": tree_name, "segment_ids": [str(int(m.segment_id)) for m in meshes],
        "bbox_um": [lo.tolist(), hi.tolist()], "voxel_nm": VOXEL_SIZE_XYZ_NM.tolist(), "arrays": arrays,
        "cell": args.dir.name, "seg_layer": paths.SEG_LAYER,
    }
    if mito is not None:
        ids = [int(i) for i in mito[3]]
        vol = {}
        if args.objects:
            o = pd.read_csv(args.objects)
            vol = dict(zip(o.id.astype(int), o.volume_um3.astype(float)))
        meta.update(mito_ids=[str(i) for i in ids], mito_volume_um3=[vol.get(i, float("nan")) for i in ids])
    ext = hi - lo
    cell = args.dir.name
    html = (TEMPLATE.read_text()
            .replace("__TITLE__", f"{cell} Mitochondria" if mito is not None else f"{cell} Cell Surface")
            .replace("__HEADING__", cell)
            .replace("__SUBTITLE__", f"{tree_name} · {len(meshes)} segments of {paths.SEG_LAYER}"
                                     + (f" · {len(mito[3])} mitochondria ({args.mito_label})" if mito is not None else "")
                                     + f" · {ext[0]:.0f} × {ext[1]:.0f} × {ext[2]:.0f} µm")
            .replace("__FOOTER__", f"Meshfile surfaces (mag 4-4-2), decimated to {vol_faces:,} triangles. "
                                   f"Voxel 16 × 16 × 35 nm. Built {time.strftime('%Y-%m-%d')}.")
            .replace("__META__", json.dumps(meta))
            .replace("__BLOB__", blob))
    out = paths.check_output_path(args.out or args.dir / f"{cell}_surface.html")
    out.write_text(html)
    print(f"-> {out} ({out.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
