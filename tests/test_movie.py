import numpy as np

from mito_cell_vis.movie import (
    OBLIQUE,
    Shot,
    downsample,
    draw_scale_bar,
    fit_turntable,
    ramp_angle,
    scale_bar_length,
    screen_axes,
    turntable_zoom_path,
    view_direction,
)


def test_view_direction_rotates_about_z():
    d0 = view_direction(0)
    assert np.allclose(d0, OBLIQUE / np.linalg.norm(OBLIQUE))
    for th in (37, 90, 270):
        d = view_direction(th)
        assert np.isclose(d[2], d0[2])  # elevation unchanged
        assert np.isclose(np.degrees(np.arctan2(d[1], d[0]) - np.arctan2(d0[1], d0[0])) % 360, th)
    right, up = screen_axes(d0)
    assert np.isclose(right @ up, 0) and np.isclose(up @ d0, 0) and up[2] < 0  # z points down on screen


def test_ramp_angle_full_turn_and_steady_middle():
    a = np.array([ramp_angle(t, 20, 1.5) for t in np.linspace(0, 20, 601)])
    assert np.isclose(a[0], 0) and np.isclose(a[-1], 360)
    assert np.all(np.diff(a) >= 0)
    mid = np.diff(a)[60:540]
    assert np.allclose(mid, mid[0])


def test_path_starts_at_close_oblique_and_loops():
    close, wide = Shot((0, 0, 0), 10.0), Shot((5, 5, 5), 100.0)
    p = turntable_zoom_path(close, wide, fps=30, rotate_s=20, zoom_s=4, hold_s=2)
    assert len(p) == 30 * (20 + 4 + 2 + 4)
    assert p[0] == close
    assert p[30 * 24] == wide
    assert abs(p[-1].half_h - close.half_h) < 0.05 * close.half_h  # last frame leads back into the first


def test_fit_turntable_keeps_points_in_frame():
    rng = np.random.default_rng(0)
    pts = rng.normal(size=(500, 3)) * [30, 10, 5]
    c = pts.mean(0)
    h = fit_turntable(pts, c, 16 / 9, margin=1.0)
    for th in np.linspace(0, 360, 50):
        right, up = screen_axes(view_direction(th))
        q = pts - c
        assert np.abs(q @ up).max() <= h * 1.01 and np.abs(q @ right).max() <= h * 16 / 9 * 1.01


def test_scale_bar_and_downsample():
    assert scale_bar_length(px_per_um=10, width_px=1920) == 20  # 200 px <= 288 px, 500 px is not
    img = np.zeros((216, 384, 3), np.uint8)
    img[::2, ::2] = 255
    small = downsample(img, 2)
    assert small.shape == (108, 192, 3) and np.all(small == 64)
    out, L = draw_scale_bar(np.full((1080, 1920, 3), 255, np.uint8), half_h_um=50)
    assert L == 20 and (out < 128).any()


def test_flight_path_follows_path_and_ends_zoomed_out():
    from mito_cell_vis.movie import flight_path

    s = np.linspace(0, 1, 200)
    path = np.stack([100 * s, 30 * np.sin(3 * s), np.zeros_like(s)], 1)  # a wiggle in the xy plane
    shots = flight_path(path, normal=(0, 0, 1), fps=30, hold_s=1, travel_s=5, end_s=2, half_h=10, end_half_h=30)
    assert len(shots) == 30 * 8
    # start at the path start (within the 4 µm focal smoothing, which pulls the ends inwards)
    assert np.allclose(shots[0].focal[0], 0, atol=2) and np.isclose(shots[0].half_h, 10)
    assert np.isclose(shots[-1].half_h, 30) and shots[-1].focal[0] > 95
    for sh in shots[::20]:
        d, up = np.asarray(sh.direction), np.asarray(sh.up)
        assert np.isclose(d @ up, 0, atol=1e-6) and np.isclose(np.degrees(np.arccos(d[2])), 35)
    x = [sh.focal[0] for sh in shots]
    assert np.all(np.diff(x) >= -1e-6)  # moves forward only


def test_first_person_climbs_over_obstacles_and_starts_moving():
    from mito_cell_vis.movie import first_person_path

    path = np.stack([np.linspace(0, 100, 401), np.zeros(401), np.zeros(401)], 1)
    bar = np.stack([np.full(41, 50.0), np.linspace(-10, 10, 41), np.full(41, 5.0)], 1)  # crosses 5 µm above at x=50
    shots = first_person_path(path, (0, 0, 1), fps=30, travel_s=6, end_s=2, height_um=5, stop_before_um=20,
                              obstacles=bar, clearance_um=2)
    pos = np.array([sh.position for sh in shots[: 6 * 30]])
    near = np.abs(pos[:, 0] - 50) < 1
    assert near.any() and np.all(pos[near, 2] >= 7 - 1e-6)  # over the bar with >= 2 µm clearance
    assert np.isclose(pos[0, 2], 5, atol=0.05)  # normal height away from it
    step = np.linalg.norm(np.diff(pos, axis=0), axis=1)
    assert step[0] > 0 and np.all(step > 0)  # no stalls (continuous interpolation)
