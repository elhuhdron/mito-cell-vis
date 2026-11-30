"""Movies and stills of a cell with its mitos for the group-meeting deck (request: ~/gits/mito-slides/docs/media-request.md).

Uses the existing meshes only (no new inference): the see-through cell (`outputs/<cell>/<tree>_segments_nodeonly.vtp`,
decimated 70 % as in mito_meshes.py) and the cell's mitos (`outputs/<cell>/mito/mitos_<cell>.vtp`, IPL version, or
`mito_all_layers/` with --variant all_layers), coloured exactly as in the `*_mitos_*.png` renders
(`label_colors(n, seed=3)`). White background, orthographic camera, anisotropic voxels applied (meshes in µm),
supersampled 2x and box-filtered, scale bar drawn in the lower left. No title text.

Subcommands (all positions are mag-1 voxels, x y z):
  movie      turntable about z at a close shot (first frame = oblique view), zoom out to the whole cell, hold, zoom
             back in (loops). Frames rendered in parallel worker processes, then H.264 two-pass.
             --test-frames i,j,... renders only those frames (plus the timing) for a check.
  flight     along the skeleton path from an end node (--tip-vox) to the soma: orthographic tracking shot, then zoom out
             at the soma; or --mode first_person: perspective flight just above the neurite, rising at the soma
  still      one PNG: --shot whole | close (as the movie's close shot) | box (clip to a cube --centre-vox, --size-um)
  candidates prints mito-dense cubes away from the soma (for choosing a close-up)

Examples:
  python src/scripts/deck_media.py movie GC5521 --name V1_GC5521_turntable_ipl
  python src/scripts/deck_media.py movie AC10061 --name V2_AC10061_turntable_ipl --close-centre-vox X,Y,Z --close-half-h-um 30
  python src/scripts/deck_media.py still GC5521 --shot box --centre-vox X,Y,Z --size-um 30 --name S1_GC5521_dendrites
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import time
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import numpy as np

from mito_cell_vis import paths
from mito_cell_vis.coords import vox_to_nm

REPO = paths.REPO_ROOT
OUT = REPO / "outputs" / "deck_media"
WIN = (1920, 1080)
SS = 2  # supersampling factor
CELL_RGB = (0.42, 0.45, 0.52)  # as mito_meshes.py
CELL_OPACITY = 0.22
VARIANT_DIRS = {"ipl": "mito", "all_layers": "mito_all_layers"}


def parse_vox(s: str | None):
    return None if s is None else np.array([float(v) for v in s.split(",")])


def vox_to_um(v) -> np.ndarray:
    return vox_to_nm(v) / 1000.0


# ---------------------------------------------------------------- scene
def build_scene(cell: str, variant: str, work: Path, clip_box_um=None) -> dict:
    """Write the render-ready meshes (µm) to ``work`` and return their paths plus framing points."""
    import pyvista as pv

    from mito_cell_vis.render import label_colors

    cdir = REPO / "outputs" / cell
    (tree_vtp,) = list(cdir.glob("*_segments_nodeonly.vtp"))
    mdir = cdir / VARIANT_DIRS[variant]
    cmesh = pv.read(tree_vtp).decimate(0.7)
    mito = pv.read(mdir / f"mitos_{cell}.vtp")
    lut = np.load(mdir / f"mitos_{cell}_lut.npy")
    cols = label_colors(len(lut), seed=3)
    lab = np.asarray(mito.cell_data["label"])
    mito.cell_data["rgb"] = (cols[lab] * 255).astype(np.uint8)
    # mito centroids (µm) per label, for framing
    cc = mito.cell_centers().points
    n = np.bincount(lab, minlength=len(lut)).astype(float)
    cen = np.stack([np.bincount(lab, cc[:, k], minlength=len(lut)) for k in range(3)], 1)[n > 0] / n[n > 0, None]
    if clip_box_um is not None:
        cmesh = cmesh.clip_box(list(clip_box_um), invert=False).extract_surface(algorithm="dataset_surface")
        lo, hi = np.asarray(clip_box_um[0::2]), np.asarray(clip_box_um[1::2])
        keep_lab = np.flatnonzero(n > 0)[np.all((cen >= lo) & (cen <= hi), 1)]
        mito = mito.extract_cells(np.flatnonzero(np.isin(lab, keep_lab))).extract_surface(algorithm="dataset_surface")
        cen = cen[np.all((cen >= lo) & (cen <= hi), 1)]
    work.mkdir(parents=True, exist_ok=True)
    cp = paths.check_output_path(work / "scene_cell.vtp")
    mp = paths.check_output_path(work / "scene_mitos.vtp")
    cmesh.save(cp)
    mito.save(mp)
    return dict(cell_vtp=str(cp), mito_vtp=str(mp), cell_pts=np.asarray(cmesh.points), mito_cen=cen,
                n_mitos=int(len(cen)))


def arbor_close_shot(scene, centre_vox=None, half_h_um=None):
    """Movie close shot: the mito-dense arbor (5th-95th percentile box of mito centres + 5 µm, as mito_meshes.py),
    framed with a 15 % margin for all turntable angles, or a given centre / half-height."""
    from mito_cell_vis.movie import Shot, fit_turntable

    cen = scene["mito_cen"]
    lo, hi = np.percentile(cen, 5, 0) - 5, np.percentile(cen, 95, 0) + 5
    centre = vox_to_um(centre_vox) if centre_vox is not None else (lo + hi) / 2
    if half_h_um is None:
        pts = scene["cell_pts"]
        pts = pts[np.all((pts >= lo) & (pts <= hi), 1)]
        half_h_um = fit_turntable(pts, centre, WIN[0] / WIN[1], margin=1.15)
    return Shot(tuple(centre), float(half_h_um), 0.0)


# ---------------------------------------------------------------- rendering (worker side)
_PL = None


def _init_worker(cell_vtp: str, mito_vtp: str):
    global _PL
    import pyvista as pv

    pv.OFF_SCREEN = True
    pl = pv.Plotter(off_screen=True, window_size=(WIN[0] * SS, WIN[1] * SS))
    pl.set_background("white")
    pl.add_mesh(pv.read(mito_vtp), scalars="rgb", rgb=True, smooth_shading=True)
    pl.add_mesh(pv.read(cell_vtp), color=CELL_RGB, opacity=CELL_OPACITY)
    # no depth peeling: with vtk-osmesa it drops translucent geometry entirely (plan, Section 5)
    _PL = pl


def render_shot(shot, scale_bar_um=None, corner="left") -> tuple[np.ndarray, float]:
    from mito_cell_vis.movie import downsample, draw_scale_bar, set_camera

    set_camera(_PL, shot)
    _PL.render()
    img = downsample(_PL.screenshot(return_img=True)[..., :3], SS)
    if shot.position is not None:  # perspective: no single scale, so no scale bar
        return img, None
    return draw_scale_bar(img, shot.half_h, scale_bar_um, corner)


def _render_frames(job):
    from PIL import Image

    out_dir, items, corner = job
    lengths, t0 = {}, time.time()
    for i, shot in items:
        img, L = render_shot(shot, corner=corner)
        Image.fromarray(img).save(Path(out_dir) / f"{i:05d}.png")
        lengths[i] = L
    return lengths, time.time() - t0, len(items)


# ---------------------------------------------------------------- commands
def cmd_movie(a):
    from mito_cell_vis.movie import Shot, fit_shot, turntable_zoom_path

    name = a.name
    work = OUT / "work" / name
    t0 = time.time()
    scene = build_scene(a.cell, a.variant, work)
    aspect = WIN[0] / WIN[1]
    close = arbor_close_shot(scene, parse_vox(a.close_centre_vox), a.close_half_h_um)
    wide = fit_shot(scene["cell_pts"], aspect)
    shots = turntable_zoom_path(close, wide, fps=a.fps, rotate_s=a.rotate_s, zoom_s=a.zoom_s, hold_s=a.hold_s)
    print(f"scene {time.time() - t0:.0f} s; {scene['n_mitos']} mitos; close half-height {close.half_h:.1f} µm, "
          f"wide {wide.half_h:.1f} µm; {len(shots)} frames = {len(shots) / a.fps:.1f} s")
    meta = dict(close=close.__dict__, wide=wide.__dict__, rotate_s=a.rotate_s, zoom_s=a.zoom_s, hold_s=a.hold_s)
    render_movie(a, scene, shots, meta, t0)


def render_movie(a, scene, shots, meta, t0):
    """Render ``shots`` in parallel workers, then (unless --test-frames) poster + two-pass H.264."""
    name = a.name
    work = OUT / "work" / name
    frames = work / ("test_frames" if a.test_frames else "frames")
    if frames.exists():
        shutil.rmtree(frames)
    frames.mkdir(parents=True)
    idx = [int(i) for i in a.test_frames.split(",")] if a.test_frames else list(range(len(shots)))
    nw = min(a.workers, len(idx))
    jobs = [(str(frames), [(i, shots[i]) for i in idx[k::nw]], a.scale_bar_corner) for k in range(nw)]
    os.environ["LP_NUM_THREADS"] = str(a.threads)
    t1 = time.time()
    lengths = {}
    with ProcessPoolExecutor(nw, mp_context=get_context("spawn"), initializer=_init_worker,
                             initargs=(scene["cell_vtp"], scene["mito_vtp"])) as ex:
        for L, dt, n in ex.map(_render_frames, jobs):
            lengths.update(L)
    dt = time.time() - t1
    print(f"rendered {len(idx)} frames with {nw} workers x {a.threads} threads in {dt:.0f} s")
    bars = sorted({v for v in lengths.values() if v is not None})
    meta = dict(cell=a.cell, variant=a.variant, frames=len(shots), fps=a.fps, duration_s=len(shots) / a.fps,
                **meta, scale_bars_um=bars, scale_bar_corner=a.scale_bar_corner, n_mitos=scene["n_mitos"],
                render_s=round(dt), window=WIN, supersampling=SS)
    if a.test_frames:
        for i in idx:
            shutil.copy(frames / f"{i:05d}.png", paths.check_output_path(OUT / f"test_{name}_{i:05d}.png"))
        print(json.dumps(meta, indent=1))
        return
    OUT.mkdir(parents=True, exist_ok=True)
    poster = paths.check_output_path(OUT / f"{name}_poster.png")
    shutil.copy(frames / "00000.png", poster)
    mp4 = paths.check_output_path(OUT / f"{name}.mp4")
    t2 = time.time()
    from mito_cell_vis.movie import encode_mp4

    encode_mp4(frames, mp4, fps=a.fps, bitrate_kbps=a.kbps)
    meta.update(encode_s=round(time.time() - t2), mp4_bytes=mp4.stat().st_size, kbps=a.kbps)
    (paths.check_output_path(work / "meta.json")).write_text(json.dumps(meta, indent=1))
    print(f"encoded {mp4} ({mp4.stat().st_size / 1e6:.1f} MB, {time.time() - t2:.0f} s); total {time.time() - t0:.0f} s")
    print(json.dumps(meta, indent=1))


def skeleton_path_to_soma(cell: str, tip_vox) -> tuple[np.ndarray, np.ndarray, dict]:
    """Skeleton path (µm, tip -> soma centre) from the leaf node nearest ``tip_vox`` to the node nearest the soma
    centre (soma mask of the soma fill), shortest path along the tree edges. Also returns all node positions (µm)."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import dijkstra

    from mito_cell_vis.skeletons import load_trees

    (tree,) = load_trees(paths.ANNOTATIONS_DIR / f"{cell}.nml")
    xyz = vox_to_um(tree.xyz)
    index = {int(n): i for i, n in enumerate(tree.node_ids)}
    e = np.array([(index[int(u)], index[int(v)]) for u, v in tree.edges])
    w = np.linalg.norm(xyz[e[:, 0]] - xyz[e[:, 1]], axis=1)
    n = len(xyz)
    g = coo_matrix((np.r_[w, w], (np.r_[e[:, 0], e[:, 1]], np.r_[e[:, 1], e[:, 0]])), shape=(n, n)).tocsr()
    z = np.load(REPO / "outputs" / cell / "soma_mask_nodeonly.npz")
    soma = vox_to_um(z["offset"] + np.argwhere(z["soma"]).mean(0) * z["mag"])  # mask axes x y z, mag 4-4-2
    s = int(np.argmin(np.linalg.norm(xyz - soma, axis=1)))
    dist, pred = dijkstra(g, indices=s, return_predecessors=True)
    tip = int(np.argmin(np.linalg.norm(xyz - vox_to_um(parse_vox(tip_vox)), axis=1)))
    p = [tip]
    while p[-1] != s:
        p.append(int(pred[p[-1]]))
    info = dict(tip_node=int(tree.node_ids[tip]), tip_vox=tree.xyz[tip].tolist(), soma_node=int(tree.node_ids[s]),
                path_um=round(float(dist[tip]), 1), soma_centre_um=soma.round(2).tolist())
    return np.vstack([xyz[p], soma]), xyz, info


def cmd_flight(a):
    from mito_cell_vis.movie import OBLIQUE, first_person_path, flight_path, plane_normal

    t0 = time.time()
    scene = build_scene(a.cell, a.variant, OUT / "work" / a.name)
    path, nodes, info = skeleton_path_to_soma(a.cell, a.tip_vox)
    soma = np.asarray(info["soma_centre_um"])
    normal = plane_normal(nodes[np.linalg.norm(nodes - soma, axis=1) < a.plane_radius_um])
    if normal @ OBLIQUE < 0:  # camera on the same side of the layer as in the oblique renders
        normal = -normal
    if a.mode == "first_person":  # camera above the neurite on the same side as the orthographic views' camera
        import pyvista as pv

        obstacles = np.vstack([pv.read(scene["cell_vtp"]).points, pv.read(scene["mito_vtp"]).points])
        shots = first_person_path(path, -normal, fps=a.fps, travel_s=a.travel_s, end_s=a.end_s,
                                  height_um=a.height_um, ahead_um=a.ahead_um, view_angle=a.view_angle,
                                  obstacles=obstacles, clearance_um=a.clearance_um)
        arc, hh = first_person_path.heights
        up_ = hh > a.height_um + 0.1
        print(f"camera height {a.height_um}-{hh.max():.1f} µm; raised along {up_.mean() * 100:.0f} % of the path")
    else:
        shots = flight_path(path, normal, fps=a.fps, hold_s=a.hold_s, travel_s=a.travel_s, end_s=a.end_s,
                            half_h=a.half_h_um, end_half_h=a.end_half_h_um, tilt_deg=a.tilt_deg,
                            dir_sigma_um=a.dir_sigma_um)
    print(f"scene {time.time() - t0:.0f} s; path {info['path_um']} µm from node {info['tip_node']}; layer normal "
          f"{normal.round(3)}; {len(shots)} frames = {len(shots) / a.fps:.1f} s; mean speed "
          f"{info['path_um'] / a.travel_s:.1f} µm/s")
    meta = dict(kind=f"flight ({a.mode})", **info, normal=normal.round(4).tolist(), hold_s=a.hold_s,
                travel_s=a.travel_s, end_s=a.end_s)
    if a.mode == "first_person":
        meta.update(height_um=a.height_um, max_height_um=round(float(hh.max()), 1), ahead_um=a.ahead_um,
                    view_angle=a.view_angle, clearance_um=a.clearance_um)
    else:
        meta.update(half_h_um=a.half_h_um, end_half_h_um=a.end_half_h_um, tilt_deg=a.tilt_deg,
                    dir_sigma_um=a.dir_sigma_um)
    render_movie(a, scene, shots, meta, t0)


def cmd_still(a):
    from PIL import Image

    from mito_cell_vis.movie import Shot, fit_shot

    work = OUT / "work" / a.name
    clip = None
    if a.shot == "box" and a.size_um > 0:
        c = vox_to_um(parse_vox(a.centre_vox))
        h = a.size_um / 2
        clip = (c[0] - h, c[0] + h, c[1] - h, c[1] + h, c[2] - h, c[2] + h)
    scene = build_scene(a.cell, a.variant, work, clip_box_um=clip)
    aspect = WIN[0] / WIN[1]
    if a.shot == "whole":
        shot = fit_shot(scene["cell_pts"], aspect, theta=a.theta)
    elif a.shot == "close":
        s = arbor_close_shot(scene, parse_vox(a.close_centre_vox), a.close_half_h_um)
        shot = Shot(s.focal, s.half_h, a.theta)
    elif a.half_h_um:  # box: fixed framing around the centre (independent of the clip)
        shot = Shot(tuple(vox_to_um(parse_vox(a.centre_vox))), a.half_h_um, a.theta)
    else:
        shot = fit_shot(scene["cell_pts"], aspect, theta=a.theta, margin=1.02)
    _init_worker(scene["cell_vtp"], scene["mito_vtp"])
    img, L = render_shot(shot, a.scale_bar_um, a.scale_bar_corner)
    fn = paths.check_output_path(OUT / f"{a.name}.png")
    Image.fromarray(img).save(fn)
    meta = dict(cell=a.cell, variant=a.variant, shot=a.shot, theta=a.theta, focal=shot.focal, half_h=shot.half_h,
                scale_bar_um=L, scale_bar_corner=a.scale_bar_corner, n_mitos_shown=scene["n_mitos"], clip_box_um=clip, window=WIN)
    (paths.check_output_path(work / "meta.json")).write_text(json.dumps(meta, indent=1))
    print(fn, json.dumps(meta))


def cmd_candidates(a):
    import pyvista as pv

    cdir = REPO / "outputs" / a.cell
    mito = pv.read(cdir / VARIANT_DIRS[a.variant] / f"mitos_{a.cell}.vtp")
    lab = np.asarray(mito.cell_data["label"])
    cc = mito.cell_centers().points
    n = np.bincount(lab).astype(float)
    cen = np.stack([np.bincount(lab, cc[:, k]) for k in range(3)], 1)[n > 0] / n[n > 0, None]
    z = np.load(cdir / "soma_mask_nodeonly.npz")
    soma = vox_to_um(z["offset"] + np.argwhere(z["soma"]).mean(0) * z["mag"])
    s = a.size_um
    best = []
    for _ in range(400):  # random cube centres at mito centroids; count mitos in the cube
        c = cen[np.random.default_rng(len(best)).integers(len(cen))]
        k = np.all(np.abs(cen - c) <= s / 2, 1).sum()
        best.append((k, tuple(np.round(c / (vox_to_nm([1, 1, 1]) / 1000)).astype(int)), np.linalg.norm(c - soma)))
    best = sorted({b[1]: b for b in best if b[2] > a.min_soma_dist_um}.values(), reverse=True)[:10]
    print(f"soma centre (mag-1 vox) {np.round(soma / (vox_to_nm([1, 1, 1]) / 1000)).astype(int)}")
    for k, v, d in best:
        print(f"{k:4d} mitos in {s:g} µm cube at {v[0]},{v[1]},{v[2]}  ({d:.0f} µm from soma)")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for nm in ("movie", "flight", "still", "candidates"):
        p = sub.add_parser(nm)
        p.add_argument("cell")
        p.add_argument("--variant", choices=list(VARIANT_DIRS), default="ipl")
        if nm != "candidates":
            p.add_argument("--name", required=True, help="output basename in outputs/deck_media/")
            p.add_argument("--close-centre-vox", help="x,y,z mag-1 voxels (default: centre of the mito-dense arbor)")
            p.add_argument("--close-half-h-um", type=float, help="half-height of the close shot (default: fit)")
            p.add_argument("--scale-bar-corner", choices=["left", "right"], default="left", help="lower left or right")
    for nm in ("movie", "flight"):
        m = sub.choices[nm]
        m.add_argument("--fps", type=int, default=30)
        m.add_argument("--kbps", type=int, default=2500, help="H.264 target bitrate (6.2 MB ≈ 20 s × 2500 kb/s)")
        m.add_argument("--workers", type=int, default=16)
        m.add_argument("--threads", type=int, default=8, help="llvmpipe threads per worker")
        m.add_argument("--test-frames", help="comma-separated frame indices: render only these")
    f = sub.choices["flight"]
    f.add_argument("--tip-vox", required=True, help="x,y,z mag-1 voxels near the skeleton end node to start from")
    f.add_argument("--mode", choices=["tracking", "first_person"], default="tracking",
                   help="orthographic tracking shot (scale bar) or perspective first-person flight (no scale bar)")
    f.add_argument("--hold-s", type=float, default=0.0, help="tracking: hold at the start")
    f.add_argument("--travel-s", type=float, default=16.0)
    f.add_argument("--height-um", type=float, default=5.0, help="first_person: height above the neurite")
    f.add_argument("--clearance-um", type=float, default=2.0,
                   help="first_person: minimum distance from the camera to the cell's mesh vertices (climbs over)")
    f.add_argument("--ahead-um", type=float, default=10.0, help="first_person: look-at distance along the path")
    f.add_argument("--view-angle", type=float, default=60.0, help="first_person: vertical field of view (deg)")
    f.add_argument("--end-s", type=float, default=4.0, help="zoom out (tracking) / rise (first_person) at the soma")
    f.add_argument("--half-h-um", type=float, default=10.0)
    f.add_argument("--end-half-h-um", type=float, default=30.0)
    f.add_argument("--tilt-deg", type=float, default=35.0, help="view angle from the layer normal")
    f.add_argument("--dir-sigma-um", type=float, default=35.0,
                   help="smoothing of the travel direction (screen rotation); larger = calmer")
    f.add_argument("--plane-radius-um", type=float, default=200.0, help="nodes within this of the soma fit the layer")
    m = sub.choices["movie"]
    m.add_argument("--rotate-s", type=float, default=40 / 3)
    m.add_argument("--zoom-s", type=float, default=8 / 3)
    m.add_argument("--hold-s", type=float, default=4 / 3)
    s = sub.choices["still"]
    s.add_argument("--shot", choices=["whole", "close", "box"], required=True)
    s.add_argument("--theta", type=float, default=0.0, help="turntable angle about z (deg) from the oblique view")
    s.add_argument("--centre-vox", help="box centre x,y,z mag-1 voxels (--shot box)")
    s.add_argument("--size-um", type=float, default=30.0, help="clip cube edge (--shot box); 0 = no clipping")
    s.add_argument("--half-h-um", type=float, help="--shot box: frame this half-height around the centre instead of "
                   "fitting the clipped cell")
    s.add_argument("--scale-bar-um", type=float)
    c = sub.choices["candidates"]
    c.add_argument("--size-um", type=float, default=30.0)
    c.add_argument("--min-soma-dist-um", type=float, default=20.0)
    a = ap.parse_args()
    {"movie": cmd_movie, "flight": cmd_flight, "still": cmd_still, "candidates": cmd_candidates}[a.cmd](a)


if __name__ == "__main__":
    main()
