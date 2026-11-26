"""Offscreen rendering of cell meshes with PyVista (vtk-osmesa, CPU).

Scene units are **micrometres**, (x, y, z) in the dataset frame (mesh vertices
come in nm and are divided by 1000; skeleton nodes are mag-1 voxels times the
16 x 16 x 35 nm voxel size, so z is not squashed).

Segment ids never reach VTK: each mesh gets a compact label (uint32, via
``coords.relabel_sequential_u64``) stored as cell data, and colours are looked
up in NumPy.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pyvista as pv

from mito_cell_vis.coords import relabel_sequential_u64, vox_to_nm
from mito_cell_vis.meshfile import Mesh

pv.OFF_SCREEN = True


def combine_meshes(meshes: list[Mesh]) -> tuple[pv.PolyData, np.ndarray]:
    """One PolyData (µm) with cell data ``label`` (compact uint32) and the lut
    ``lut[label] == segment id`` (uint64)."""
    ids = np.array([m.segment_id for m in meshes], dtype=np.uint64)
    labels, lut = relabel_sequential_u64(ids)
    verts, faces, lab, nv = [], [], [], 0
    for m, l in zip(meshes, labels):
        verts.append(m.vertices_nm / 1000.0)
        faces.append(m.faces + nv)
        lab.append(np.full(len(m.faces), l, dtype=np.uint32))
        nv += len(m.vertices_nm)
    f = np.concatenate(faces)
    poly = pv.PolyData(np.concatenate(verts), np.hstack([np.full((len(f), 1), 3), f]).ravel())
    poly.cell_data["label"] = np.concatenate(lab)
    return poly, lut


def label_colors(n_labels: int, seed: int = 0) -> np.ndarray:
    """Distinct-ish random RGB (0..1) per compact label; row 0 is unused."""
    rng = np.random.default_rng(seed)
    hsv = np.stack([rng.random(n_labels), 0.55 + 0.4 * rng.random(n_labels), 0.75 + 0.25 * rng.random(n_labels)], 1)
    import matplotlib.colors as mc

    return mc.hsv_to_rgb(hsv)


def skeleton_polydata(xyz_vox: np.ndarray, node_ids: np.ndarray, edges: np.ndarray) -> pv.PolyData:
    pts = vox_to_nm(xyz_vox) / 1000.0
    index = {int(n): i for i, n in enumerate(node_ids)}
    e = np.array([(index[int(a)], index[int(b)]) for a, b in edges if int(a) in index and int(b) in index])
    lines = np.hstack([np.full((len(e), 1), 2), e]).ravel() if len(e) else None
    return pv.PolyData(pts, lines=lines)


# Orthographic views along the dataset axes. WebKnossos convention: y points
# down in the XY viewport, so the XY view looks along +z with y down.
VIEWS = {
    "xy": dict(direction=(0, 0, 1), up=(0, -1, 0)),
    "xz": dict(direction=(0, 1, 0), up=(0, 0, -1)),
    "yz": dict(direction=(1, 0, 0), up=(0, 0, -1)),
    "oblique": dict(direction=(1, 0.6, 0.8), up=(0, 0, -1)),
}


def render(
    poly: pv.PolyData,
    out_png: str | Path,
    *,
    view: str = "oblique",
    colors: np.ndarray | None = None,
    uniform_color=(0.85, 0.75, 0.55),
    skeleton: pv.PolyData | None = None,
    window_size=(2400, 1800),
    parallel: bool = True,
    title: str | None = None,
    scale_bar_um: float | None = None,
) -> Path:
    """Render ``poly`` to a PNG. ``colors[label]`` gives per-segment colours;
    otherwise a uniform colour. Returns the output path."""
    out_png = Path(out_png)
    pl = pv.Plotter(off_screen=True, window_size=list(window_size))
    pl.set_background("white")
    if colors is not None:
        rgb = (colors[poly.cell_data["label"]] * 255).astype(np.uint8)
        p2 = poly.copy(deep=False)
        p2.cell_data["rgb"] = rgb
        pl.add_mesh(p2, scalars="rgb", rgb=True, smooth_shading=False, specular=0.2)
    else:
        pl.add_mesh(poly, color=uniform_color, smooth_shading=False, specular=0.3)
    if skeleton is not None:
        pl.add_mesh(skeleton, color="black", line_width=2)
    _frame(pl, poly.points, VIEWS[view], window_size, parallel)
    if title:
        pl.add_text(title, position="upper_left", font_size=14, color="black")
    if scale_bar_um and parallel:
        _add_scale_bar(pl, scale_bar_um, window_size)
    pl.screenshot(str(out_png))
    pl.close()
    return out_png


def _frame(pl: pv.Plotter, pts: np.ndarray, v: dict, window_size, parallel: bool, margin: float = 1.06) -> None:
    """Point the camera along ``v['direction']`` and fit the projected extent of
    ``pts`` to the window (tighter than VTK's bounding-sphere reset)."""
    d = np.asarray(v["direction"], dtype=float)
    d /= np.linalg.norm(d)
    up = np.asarray(v["up"], dtype=float)
    up = up - d * (up @ d)
    up /= np.linalg.norm(up)
    right = np.cross(d, up)
    pts = np.asarray(pts, dtype=float)
    pr, pu, pd = pts @ right, pts @ up, pts @ d
    c = right * (pr.min() + pr.max()) / 2 + up * (pu.min() + pu.max()) / 2 + d * (pd.min() + pd.max()) / 2
    half_h = max((pu.max() - pu.min()) / 2, (pr.max() - pr.min()) / 2 * window_size[1] / window_size[0]) * margin
    depth = pd.max() - pd.min()
    pl.camera.focal_point = c
    pl.camera.up = up
    if parallel:
        pl.enable_parallel_projection()
        pl.camera.position = c - d * (depth + 10 * half_h)
        pl.camera.parallel_scale = half_h
    else:
        dist = half_h / np.tan(np.radians(pl.camera.view_angle / 2))
        pl.camera.position = c - d * (dist + depth / 2)
    pl.reset_camera_clipping_range()


def _add_scale_bar(pl: pv.Plotter, length_um: float, window_size) -> None:
    """A horizontal scale bar in screen space, sized from the parallel scale."""
    h_world = 2 * pl.camera.parallel_scale  # world units over the window height
    px_per_um = window_size[1] / h_world
    L = length_um * px_per_um
    x0, y0 = 60, 50
    pts = np.array([[x0, y0, 0], [x0 + L, y0, 0]])
    line = pv.PolyData(pts, lines=[2, 0, 1])
    import vtk

    mapper = vtk.vtkPolyDataMapper2D()
    mapper.SetInputData(line)
    actor = vtk.vtkActor2D()
    actor.SetMapper(mapper)
    actor.GetProperty().SetColor(0, 0, 0)
    actor.GetProperty().SetLineWidth(6)
    pl.renderer.AddActor2D(actor)
    pl.add_text(f"{length_um:g} µm", position=(x0, y0 + 10), font_size=12, color="black")
