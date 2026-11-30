"""Camera paths, frame post-processing and H.264 encoding for offline movies (deck media).

Scene units are micrometres in the dataset frame (x, y, z), as in :mod:`mito_cell_vis.render`; anisotropy is already
applied in the meshes (vertices in nm / 1000). All cameras are orthographic (parallel projection), so a scale bar is
exact anywhere in the frame: ``px_per_um = image_height / (2 * half_h)``.

The turntable rotates about the dataset z axis (the screen-vertical axis of the oblique view, ``up = -z``), starting
from the oblique direction of :data:`mito_cell_vis.render.VIEWS`.
"""

from __future__ import annotations

import subprocess
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from mito_cell_vis.render import VIEWS

OBLIQUE = np.asarray(VIEWS["oblique"]["direction"], float)
UP = np.asarray(VIEWS["oblique"]["up"], float)
NICE_UM = (0.5, 1, 2, 5, 10, 20, 50, 100, 200)


def view_direction(theta_deg: float, base=OBLIQUE) -> np.ndarray:
    """``base`` rotated by ``theta_deg`` about the z axis, unit length."""
    t = np.radians(theta_deg)
    c, s = np.cos(t), np.sin(t)
    d = np.array([c * base[0] - s * base[1], s * base[0] + c * base[1], base[2]], float)
    return d / np.linalg.norm(d)


def screen_axes(direction, up=UP) -> tuple[np.ndarray, np.ndarray]:
    """(right, up) unit vectors on screen for a camera looking along ``direction``."""
    d = np.asarray(direction, float) / np.linalg.norm(direction)
    u = np.asarray(up, float) - d * (np.asarray(up, float) @ d)
    u /= np.linalg.norm(u)
    return np.cross(d, u), u


@dataclass(frozen=True)
class Shot:
    """An orthographic camera: look at ``focal`` along ``view_direction(theta)``, ``half_h`` µm above and below it."""

    focal: tuple[float, float, float]
    half_h: float
    theta: float = 0.0


def fit_shot(pts: np.ndarray, aspect: float, theta: float = 0.0, margin: float = 1.06) -> Shot:
    """Shot that frames the projected extent of ``pts`` (µm) at angle ``theta`` (as ``render._frame``)."""
    d = view_direction(theta)
    right, up = screen_axes(d)
    pts = np.asarray(pts, float)
    pr, pu, pd = pts @ right, pts @ up, pts @ d
    c = right * (pr.min() + pr.max()) / 2 + up * (pu.min() + pu.max()) / 2 + d * (pd.min() + pd.max()) / 2
    half_h = max((pu.max() - pu.min()) / 2, (pr.max() - pr.min()) / 2 / aspect) * margin
    return Shot(tuple(c), float(half_h), theta)


def fit_turntable(pts: np.ndarray, centre, aspect: float, margin: float = 1.05, n_angles: int = 72) -> float:
    """Half-height that keeps ``pts`` in frame at every turntable angle when looking at ``centre``."""
    q = np.asarray(pts, float) - np.asarray(centre, float)
    h = 0.0
    for th in np.linspace(0, 360, n_angles, endpoint=False):
        right, up = screen_axes(view_direction(th))
        h = max(h, np.abs(q @ up).max(), np.abs(q @ right).max() / aspect)
    return float(h * margin)


def smoothstep(x):
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3 - 2 * x)


def ramp_angle(t: float, duration: float, ramp: float, total_deg: float = 360.0) -> float:
    """Angle at time ``t`` for a rotation of ``total_deg`` over ``duration`` s with a trapezoidal speed profile
    (linear ramps of ``ramp`` s at both ends, constant speed in between)."""
    t = float(np.clip(t, 0, duration))
    v = total_deg / (duration - ramp)  # peak speed, deg/s
    if t < ramp:
        return v * t * t / (2 * ramp)
    if t > duration - ramp:
        r = duration - t
        return total_deg - v * r * r / (2 * ramp)
    return v * (t - ramp / 2)


def interp_shot(a: Shot, b: Shot, s: float) -> Shot:
    """Zoom between two shots: focal point linear, scale log-linear in ``s`` (0..1, eased by the caller)."""
    f = (1 - s) * np.asarray(a.focal) + s * np.asarray(b.focal)
    h = float(np.exp((1 - s) * np.log(a.half_h) + s * np.log(b.half_h)))
    return Shot(tuple(f), h, (1 - s) * a.theta + s * b.theta)


def turntable_zoom_path(close: Shot, wide: Shot, fps: int = 30, rotate_s: float = 20.0, ramp_s: float = 1.5,
                        zoom_s: float = 4.0, hold_s: float = 2.0) -> list[Shot]:
    """Rotate once about z at ``close`` (starting at its oblique view), zoom out to ``wide``, hold, zoom back in.

    The last frame leads back into the first, so the movie loops. ``close.theta`` and ``wide.theta`` must be 0.
    """
    shots = []
    for i in range(round(rotate_s * fps)):
        shots.append(Shot(close.focal, close.half_h, ramp_angle(i / fps, rotate_s, ramp_s) % 360))
    nz = round(zoom_s * fps)
    shots += [interp_shot(close, wide, float(smoothstep((i + 1) / nz))) for i in range(nz)]
    shots += [wide] * round(hold_s * fps)
    shots += [interp_shot(wide, close, float(smoothstep((i + 1) / (nz + 1)))) for i in range(nz)]
    return shots


def set_camera(pl, shot: Shot, depth: float = 2000.0) -> None:
    """Point a PyVista plotter's orthographic camera at ``shot``."""
    d = view_direction(shot.theta)
    _, up = screen_axes(d)
    c = np.asarray(shot.focal, float)
    pl.enable_parallel_projection()
    pl.camera.focal_point = c
    pl.camera.up = up
    pl.camera.position = c - d * depth
    pl.camera.parallel_scale = shot.half_h
    pl.reset_camera_clipping_range()


def downsample(img: np.ndarray, f: int) -> np.ndarray:
    """Box-filter supersampled RGB (H*f, W*f, 3) uint8 -> (H, W, 3) uint8."""
    if f == 1:
        return img
    h, w = img.shape[0] // f, img.shape[1] // f
    a = img[: h * f, : w * f].reshape(h, f, w, f, -1).astype(np.float32).mean((1, 3))
    return np.clip(a + 0.5, 0, 255).astype(np.uint8)


def scale_bar_length(px_per_um: float, width_px: int, max_frac: float = 0.15) -> float:
    """Largest 'nice' length (µm) whose bar is at most ``max_frac`` of the image width."""
    ok = [L for L in NICE_UM if L * px_per_um <= max_frac * width_px]
    return ok[-1] if ok else NICE_UM[0]


def _font(size: int):
    from PIL import ImageFont

    for f in ("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",):
        if Path(f).exists():
            return ImageFont.truetype(f, size)
    import matplotlib

    return ImageFont.truetype(str(Path(matplotlib.get_data_path()) / "fonts/ttf/DejaVuSans.ttf"), size)


def draw_scale_bar(img: np.ndarray, half_h_um: float, length_um: float | None = None,
                   corner: str = "left") -> tuple[np.ndarray, float]:
    """Draw a horizontal scale bar in the lower ``corner`` ("left" or "right") of an RGB frame; returns
    (frame, bar length in µm)."""
    from PIL import Image, ImageDraw

    h, w = img.shape[:2]
    ppu = h / (2 * half_h_um)
    L = length_um or scale_bar_length(ppu, w)
    s = h / 1080
    x0, y0 = round(48 * s), h - round(48 * s)
    if corner == "right":
        x0 = w - x0 - round(L * ppu)
    im = Image.fromarray(img)
    dr = ImageDraw.Draw(im)
    dr.rectangle([x0, y0 - round(7 * s), x0 + round(L * ppu), y0], fill=(30, 30, 30))
    dr.text((x0, y0 - round(14 * s)), f"{L:g} µm", fill=(30, 30, 30), font=_font(round(30 * s)), anchor="ld")
    return np.asarray(im), L


def encode_mp4(frame_glob_dir: Path, out_mp4: Path, fps: int = 30, bitrate_kbps: int = 2000,
               pattern: str = "%05d.png") -> None:
    """H.264 (High, yuv420p, +faststart, no audio), two-pass at a target bitrate, with imageio-ffmpeg's ffmpeg."""
    import imageio_ffmpeg

    ff = imageio_ffmpeg.get_ffmpeg_exe()
    common = ["-framerate", str(fps), "-i", str(frame_glob_dir / pattern), "-an", "-c:v", "libx264",
              "-preset", "slow", "-profile:v", "high", "-level", "4.1", "-pix_fmt", "yuv420p",
              "-b:v", f"{bitrate_kbps}k", "-maxrate", f"{2 * bitrate_kbps}k", "-bufsize", f"{4 * bitrate_kbps}k"]
    log = frame_glob_dir / "x264_2pass"
    subprocess.run([ff, "-y", "-loglevel", "error", *common, "-pass", "1", "-passlogfile", str(log),
                    "-f", "mp4", "/dev/null"], check=True)
    subprocess.run([ff, "-y", "-loglevel", "error", *common, "-pass", "2", "-passlogfile", str(log),
                    "-movflags", "+faststart", str(out_mp4)], check=True)
