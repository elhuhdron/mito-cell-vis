"""Per-cell mito export, step 4: per-box statistics -> merge across box faces -> rules -> WebKnossos dataset.

Works on the directory layout of the per-cell run (<work> = /data/outputs/<date>-mcv-mito-<cell>[-all-layers]/work):
  <work>/boxes_<tag>.json, region_<tag>.npz   (copies from outputs/<cell>/mito*/, mito_boxes.py; --tag IPL or all)
  <work>/inst/<box>_labels.npy             (mito_instances.py; uint32, x y z, ids 1..n per box)

Subcommands (project venv):
  stats   per box, in parallel: object statistics (mito_cell_vis.mito_objects.box_stats) -> <work>/stats/<box>.npz.
          Reads the box of mutex_watershed_1_1_1 at mag 1 (read-only) for the overlap with the cell.
  merge   union of objects across touching box faces (contact >= --face-frac of the smaller cross-section), then
            keep:     merged size >= --min-size voxels, >= --layer-frac of voxels in the IPL (mitos only;
                      the cell itself is not restricted; 0 = no layer rule), and < --soma-frac in the soma mask
                      (soma mitos omitted)
            in_cell:  cell_frac (object voxels on the cell's segments) >= --cell-frac, or
                      shell_frac (shell voxels on the cell / shell voxels on any segment) >= --shell-frac
          -> <work>/merge/maps.npz (per box: local id -> final id, and -> final id if in the cell),
             <out>/objects.csv, <work>/merge/merge.json
  write   WebKnossos dataset <out>/<cell>_mito (or --dataset; zarr3, uint32): layers `mito` (all kept objects) and
          `mito_<cell>` (only the cell's), mags 1 .. 16-16-8 by striding, one writer per 1024^3 shard; plus a viewing
          copy <out>/<cell>_mito_view whose datasource links the EM `color` layer via absolute GPFS paths.

Usage:
  python src/scripts/mito_assemble.py stats --work <work> --cell-dir outputs/GC5521 --fill-tag nodeonly
  python src/scripts/mito_assemble.py merge --work <work> --out <out>
  python src/scripts/mito_assemble.py write --work <work> --out <out> --cell GC5521
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import shutil
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from mito_cell_vis import paths
from mito_cell_vis.mito_objects import FACES, STAT_KEYS, UnionFind, box_stats, face_pairs, touching_faces

MAGS = [(1, 1, 1), (2, 2, 1), (4, 4, 2), (8, 8, 4), (16, 16, 8)]
SHARD = 1024
VIEW_PRECEDENT = Path("/data/outputs/2026-11-24-retina-layers-volume/Retina_macaque_MEA_REIMAGE-ufine-layers")


def _soma_mask(path, offset, size):
    """Soma mask (bool, x y z, mag 1) for a mag-1 box from soma_mask_<tag>.npz (cell_cleanup.py), 0 outside it."""
    z = np.load(path)
    mag, o0, m = z["mag"], z["offset"], z["soma"]
    out = np.zeros(tuple(size), bool)
    lo = np.maximum(np.asarray(offset), o0)
    hi = np.minimum(np.asarray(offset) + size, o0 + np.array(m.shape) * mag)
    if np.any(hi <= lo):
        return out
    g0, g1 = (lo - o0) // mag, -(-(hi - o0) // mag)
    up = m[g0[0]:g1[0], g0[1]:g1[1], g0[2]:g1[2]].repeat(mag[0], 0).repeat(mag[1], 1).repeat(mag[2], 2)
    s = lo - (o0 + g0 * mag)  # offset of lo inside the upsampled crop
    n = hi - lo
    out[tuple(slice(a - b, a - b + c) for a, b, c in zip(lo, offset, n))] = up[s[0]:s[0] + n[0], s[1]:s[1] + n[1],
                                                                               s[2]:s[2] + n[2]]
    return out


def _grid_mask(npz, key, offset, size):
    g, o0, a = npz["grid_mag"], npz["offset"], npz[key]
    o = (np.asarray(offset) - o0) // g
    e = o + np.asarray(size) // g
    return a[o[0]:e[0], o[1]:e[1], o[2]:e[2]].repeat(g[0], 0).repeat(g[1], 1).repeat(g[2], 2)


def _stats_one(args):
    work, tag, name, offset, size, cell_ids, soma_path = args
    from organelles.roi import Roi
    from organelles.wk_read import open_layer

    t0 = time.time()
    dst = paths.check_output_path(work / "stats" / f"{name}.npz")
    if dst.exists():
        return name, 0.0
    lab = np.load(work / "inst" / f"{name}_labels.npy")
    seg = open_layer(paths.SEG_DATASET, paths.SEG_LAYER).read(Roi(tuple(offset), tuple(size)))
    npz = np.load(work / f"region_{tag}.npz")
    ipl = _grid_mask(npz, "layer", offset, size)
    unc = _grid_mask(npz, "uncertain", offset, size)
    soma = _soma_mask(soma_path, offset, size) if soma_path else None
    st = box_stats(lab, seg, cell_ids, ipl, unc, offset, soma=soma)
    tmp = dst.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, offset=np.asarray(offset), size=np.asarray(size), **st)
    os.replace(tmp, dst)
    return name, time.time() - t0


def cmd_stats(a):
    work = a.work
    boxes = json.loads((work / f"boxes_{a.tag}.json").read_text())
    segs = pd.read_csv(a.cell_dir / "segments.csv", dtype={"segment_id": np.uint64}).segment_id.values
    fill = pd.read_csv(a.cell_dir / f"soma_fill_segments_{a.fill_tag}.csv", dtype={"segment_id": np.uint64})
    cell_ids = np.unique(np.concatenate([segs, fill.segment_id.values]).astype(np.uint64))
    (paths.check_output_path(work / "stats")).mkdir(exist_ok=True)
    np.save(paths.check_output_path(work / "stats" / "cell_ids.npy"), cell_ids)
    todo = sorted(boxes, key=lambda n: -np.prod(boxes[n][1]))
    missing = [n for n in todo if not (work / "inst" / f"{n}_labels.npy").exists()]
    if missing:
        raise SystemExit(f"{len(missing)} boxes without labels, e.g. {missing[:3]}")
    t0 = time.time()
    with ProcessPoolExecutor(a.workers, mp_context=mp.get_context("spawn")) as ex:  # tensorstore forbids fork
        soma_path = a.cell_dir / f"soma_mask_{a.fill_tag}.npz"
        if not soma_path.exists():
            raise SystemExit(f"missing {soma_path}: rerun cell_cleanup.py --tag {a.fill_tag}")
        for name, dt in ex.map(_stats_one, [(work, a.tag, n, *boxes[n], cell_ids, soma_path) for n in todo]):
            print(f"{name}: {dt:.0f} s", flush=True)
    print(f"stats for {len(todo)} boxes, {len(cell_ids)} cell ids ({time.time() - t0:.0f} s)")


def cmd_merge(a):
    work, out = a.work, paths.check_output_path(a.out)
    boxes = json.loads((work / f"boxes_{a.tag}.json").read_text())
    names = sorted(boxes)
    t0 = time.time()
    data, base, n = {}, {}, 0
    for nm in names:
        data[nm] = dict(np.load(work / "stats" / f"{nm}.npz"))
        base[nm] = n
        n += data[nm]["count"].size
    uf = UnionFind(n)
    npairs = 0
    face_name = {0: ("x1", "x0"), 1: ("y1", "y0"), 2: ("z1", "z0")}
    for na, nb, ax in touching_faces(boxes):
        o = [i for i in range(3) if i != ax]
        fa, fb = data[na][f"face_{face_name[ax][0]}"], data[nb][f"face_{face_name[ax][1]}"]
        for pa, pb in face_pairs(fa, np.asarray(boxes[na][0])[o], fb, np.asarray(boxes[nb][0])[o], a.face_frac):
            uf.union(base[na] + pa - 1, base[nb] + pb - 1)
            npairs += 1
    roots = np.array([uf.find(i) for i in range(n)])
    cat = lambda k: np.concatenate([data[nm][k] for nm in names])
    uroot, inv = np.unique(roots, return_inverse=True)
    m = {k: np.bincount(inv, weights=cat(k)) for k in STAT_KEYS}
    com = cat("com")
    m_com = np.stack([np.bincount(inv, weights=com[:, i] * cat("count")) for i in range(3)], 1) / m["count"][:, None]
    m_bmin = np.full((uroot.size, 3), np.iinfo(np.int64).max); np.minimum.at(m_bmin, inv, cat("bmin"))
    m_bmax = np.zeros((uroot.size, 3), np.int64); np.maximum.at(m_bmax, inv, cat("bmax"))
    pieces = np.bincount(inv)
    ipl_frac = m["n_ipl"] / m["count"]
    cell_frac = m["n_cell"] / m["count"]
    shell_frac = np.divide(m["shell_cell"], m["shell_seg"], out=np.zeros(uroot.size), where=m["shell_seg"] > 0)
    soma_frac = m["n_soma"] / m["count"]
    in_soma = (m["count"] >= a.min_size) & (ipl_frac >= a.layer_frac) & (soma_frac >= a.soma_frac)
    keep = (m["count"] >= a.min_size) & (ipl_frac >= a.layer_frac) & ~in_soma
    in_cell = keep & ((cell_frac >= a.cell_frac) | (shell_frac >= a.shell_frac))
    final = np.zeros(uroot.size, np.uint32)
    final[keep] = np.arange(1, keep.sum() + 1, dtype=np.uint32)
    final_cell = np.where(in_cell, final, 0).astype(np.uint32)
    (paths.check_output_path(work / "merge")).mkdir(exist_ok=True)
    maps = {}
    for nm in names:
        sl = slice(base[nm], base[nm] + data[nm]["count"].size)
        maps[nm] = np.concatenate([[0], final[inv[sl]]]).astype(np.uint32)
        maps[nm + ":cell"] = np.concatenate([[0], final_cell[inv[sl]]]).astype(np.uint32)
    np.savez(paths.check_output_path(work / "merge" / "maps.npz"), **maps)
    vox_um3 = 16 * 16 * 35 / 1e9
    j = np.flatnonzero(keep)
    df = pd.DataFrame({
        "id": final[j], "voxels": m["count"][j].astype(np.int64), "volume_um3": np.round(m["count"][j] * vox_um3, 4),
        "ipl_frac": np.round(ipl_frac[j], 4), "uncertain_frac": np.round(m["n_unc"][j] / m["count"][j], 4),
        "cell_frac": np.round(cell_frac[j], 4), "soma_frac": np.round(soma_frac[j], 4), "shell_frac": np.round(shell_frac[j], 4), "in_cell": in_cell[j],
        "com_x": np.round(m_com[j, 0]).astype(int), "com_y": np.round(m_com[j, 1]).astype(int),
        "com_z": np.round(m_com[j, 2]).astype(int),
        **{f"bmin_{c}": m_bmin[j, i] for i, c in enumerate("xyz")}, **{f"bmax_{c}": m_bmax[j, i] for i, c in enumerate("xyz")},
        "pieces": pieces[j]})
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(paths.check_output_path(out / "objects.csv"), index=False)
    rec = {"pieces": int(n), "face_pairs": npairs, "merged_objects": int(uroot.size), "kept": int(keep.sum()),
           "in_cell": int(in_cell.sum()), "in_cell_by_overlap": int((keep & (cell_frac >= a.cell_frac)).sum()),
           "in_cell_by_shell_only": int((in_cell & (cell_frac < a.cell_frac)).sum()),
           "dropped_small": int((m["count"] < a.min_size).sum()),
           "dropped_layer": int(((m["count"] >= a.min_size) & (ipl_frac < a.layer_frac)).sum()),
           "dropped_soma": int(in_soma.sum()), "dropped_soma_volume_um3": round(float(m["count"][in_soma].sum()) * vox_um3, 2),
           "multi_piece_kept": int((pieces[keep] > 1).sum()),
           "rules": {"min_size": a.min_size, "layer_frac": a.layer_frac, "layers": ["IPL"], "region": a.tag,
                     "face_frac": a.face_frac,
                     "cell_frac": a.cell_frac, "shell_frac": a.shell_frac, "shell_voxels": [3, 3, 1],
                     "soma_frac": a.soma_frac},
           "cell_mito_volume_um3": round(float(df.volume_um3[df.in_cell].sum()), 2),
           "seconds": round(time.time() - t0, 1)}
    (paths.check_output_path(work / "merge" / "merge.json")).write_text(json.dumps(rec, indent=1))
    print(json.dumps(rec))


def _write_one(args):
    work, dpath, name, offset, layers = args
    import webknossos as wk

    lab = np.load(work / "inst" / f"{name}_labels.npy")
    maps = np.load(work / "merge" / "maps.npz")
    ds = wk.Dataset.open(dpath)
    for layer, key in layers:
        buf = maps[key][lab]
        lay = ds.get_layer(layer)
        for f in MAGS:
            lay.get_mag(wk.Mag(f)).write(np.ascontiguousarray(buf[::f[0], ::f[1], ::f[2]]),
                                         absolute_offset=tuple(int(v) for v in offset),
                                         allow_unaligned=True)  # safe: one box (one writer) per shard
    return name


def cmd_write(a):
    import webknossos as wk

    work, out = a.work, paths.check_output_path(a.out)
    boxes = json.loads((work / f"boxes_{a.tag}.json").read_text())
    objs = pd.read_csv(out / "objects.csv")
    from organelles.wk_read import open_layer

    ref = open_layer(paths.SEG_DATASET, paths.SEG_LAYER)
    bbox = wk.BoundingBox(tuple(ref.bbox_offset), tuple(ref.bbox_size))
    dname = a.dataset or f"{a.cell}_mito"
    dpath = paths.check_output_path(out / dname, must_not_exist=True)
    ds = wk.Dataset(dpath, voxel_size=tuple(paths.VOXEL_SIZE_XYZ_NM))
    layers = [("mito", None), (f"mito_{a.cell}", None)]
    for layer, _ in layers:
        lay = ds.add_layer(layer, wk.SEGMENTATION_CATEGORY, dtype_per_channel="uint32", data_format="zarr3",
                           largest_segment_id=int(objs.id.max()) if len(objs) else 1)
        for f in MAGS:
            lay.add_mag(wk.Mag(f), chunk_shape=32, shard_shape=tuple(SHARD // x for x in f), compress=True)
        lay.bounding_box = bbox
    t0 = time.time()
    jobs = [(work, dpath, nm, boxes[nm][0], [("mito", nm), (f"mito_{a.cell}", nm + ":cell")])
            for nm in sorted(boxes, key=lambda n: -np.prod(boxes[n][1]))]
    with ProcessPoolExecutor(a.workers, mp_context=mp.get_context("spawn")) as ex:
        for _ in ex.map(_write_one, jobs):
            pass
    print(f"wrote {len(jobs)} boxes ({time.time() - t0:.0f} s) -> {dpath}")

    # viewing copy: same layers (copied), EM linked through absolute GPFS paths (never accessed from here)
    vpath = paths.check_output_path(out / f"{dname}_view", must_not_exist=True)
    shutil.copytree(dpath, vpath, symlinks=False)
    props = json.loads((vpath / "datasource-properties.json").read_text())
    prec = json.loads((VIEW_PRECEDENT / "datasource-properties.json").read_text())
    color = next(l for l in prec["dataLayers"] if l["name"] == "color")
    if not all(str(m["path"]).startswith(str(paths.GPFS_EM_DATASET)) for m in color["mags"]):
        raise ValueError("precedent color layer does not point to the GPFS EM dataset")
    props["dataLayers"] = [color] + props["dataLayers"]
    props["id"] = {"name": f"{dname}_view", "team": ""}
    (vpath / "datasource-properties.json").write_text(json.dumps(props, indent=2))
    print(f"viewing copy with GPFS EM link -> {vpath}")


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    p = sp.add_parser("stats")
    p.add_argument("--work", type=Path, required=True)
    p.add_argument("--cell-dir", type=Path, required=True)
    p.add_argument("--fill-tag", default="nodeonly")
    p.add_argument("--workers", type=int, default=32)
    p = sp.add_parser("merge")
    p.add_argument("--work", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--min-size", type=int, default=50)
    p.add_argument("--layer-frac", type=float, default=0.10)
    p.add_argument("--face-frac", type=float, default=0.5)
    p.add_argument("--cell-frac", type=float, default=0.5)
    p.add_argument("--shell-frac", type=float, default=0.6)
    p.add_argument("--soma-frac", type=float, default=0.5, help="omit mitos with >= this fraction in the soma mask")
    p = sp.add_parser("write")
    p.add_argument("--work", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--cell", required=True)
    p.add_argument("--dataset", default=None, help="dataset name (default <cell>_mito)")
    p.add_argument("--workers", type=int, default=32)
    for p in sp.choices.values():
        p.add_argument("--tag", default="IPL", help="box / region file tag in <work> (IPL, or all)")
    a = ap.parse_args()
    a.work = paths.check_output_path(a.work)
    {"stats": cmd_stats, "merge": cmd_merge, "write": cmd_write}[a.cmd](a)


if __name__ == "__main__":
    main()
