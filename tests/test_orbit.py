# -*- coding: utf-8 -*-
"""Tests for the orbit visualisation module (3-D orbit + ground track).

All tests are offline: the synthetic orbit is analytic and the Natural Earth
land polygons are read from the repository ``data/`` cache.
"""
from __future__ import annotations

import math
import os

import numpy as np
import pytest
from skyfield.api import load

from satocc import orbit, tracks

DATA = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")

_RADIUS = 7000.0
_INC = math.radians(51.6)
_PERIOD = 2.0 * math.pi * math.sqrt(_RADIUS ** 3 / orbit.MU_EARTH)
_OMEGA = 2.0 * math.pi / _PERIOD


def _synthetic_track(ts, jd0: float, n: int = 400, step_s: float = 30.0):
    """Circular orbit of radius 7000 km inclined 51.6° (analytic knots)."""
    jd = jd0 + np.arange(n) * (step_s / 86400.0)
    theta = _OMEGA * (jd - jd0) * 86400.0
    speed = _RADIUS * _OMEGA
    x = _RADIUS * np.cos(theta)
    y = _RADIUS * np.sin(theta) * math.cos(_INC)
    z = _RADIUS * np.sin(theta) * math.sin(_INC)
    vx = -speed * np.sin(theta)
    vy = speed * np.cos(theta) * math.cos(_INC)
    vz = speed * np.cos(theta) * math.sin(_INC)
    return tracks.Track(jd, np.vstack([x, y, z]), np.vstack([vx, vy, vz]),
                        name="SYNTH", meta={"source": "unit test"})


@pytest.fixture(scope="module")
def ts():
    return load.timescale()


# ---------------------------------------------------------------------------
# osculating elements
# ---------------------------------------------------------------------------

def test_osculating_elements_circular_equatorial():
    period = 2.0 * math.pi * math.sqrt(_RADIUS ** 3 / orbit.MU_EARTH)
    speed = 2.0 * math.pi * _RADIUS / period
    elements = orbit.osculating_elements([_RADIUS, 0.0, 0.0], [0.0, speed, 0.0])
    assert elements["a_km"] == pytest.approx(_RADIUS, abs=1e-6)
    assert elements["ecc"] == pytest.approx(0.0, abs=1e-9)
    assert elements["inc_deg"] == pytest.approx(0.0, abs=1e-6)
    assert elements["period_s"] == pytest.approx(period, rel=1e-6)
    assert elements["perigee_alt_km"] == pytest.approx(
        _RADIUS - orbit.EARTH_R_KM, abs=1e-3)
    assert elements["apogee_alt_km"] == pytest.approx(
        _RADIUS - orbit.EARTH_R_KM, abs=1e-3)
    assert elements["mean_motion_rev_day"] == pytest.approx(86400.0 / period, rel=1e-6)


def test_osculating_elements_inclined():
    speed = 2.0 * math.pi * _RADIUS / _PERIOD
    vel = [0.0, speed * math.cos(_INC), speed * math.sin(_INC)]
    elements = orbit.osculating_elements([_RADIUS, 0.0, 0.0], vel)
    assert elements["inc_deg"] == pytest.approx(51.6, abs=1e-6)
    assert elements["ecc"] == pytest.approx(0.0, abs=1e-9)
    assert "a=" in orbit.format_elements(elements)
    assert "周期" in orbit.format_elements(elements)


# ---------------------------------------------------------------------------
# eclipse / shadow classification
# ---------------------------------------------------------------------------

def test_sunlit_mask_geometry():
    sun = np.array([[1.5e8], [0.0], [0.0]])
    # in front of the Earth (between Earth and Sun) -> sunlit
    # behind the Earth (Earth blocks the Sun) -> eclipse
    # beside the Earth, perpendicular to the Sun direction -> sunlit
    pos = np.array([[7000.0, -7000.0, 0.0],
                    [0.0, 0.0, 7000.0],
                    [0.0, 0.0, 0.0]])
    sunlit = orbit._sunlit_mask(pos, sun)
    assert sunlit.tolist() == [True, False, True]


def test_sunlit_mask_low_altitude_grazing():
    """A low satellite 10° past the terminator still sees the Sun over the limb."""
    sun = np.array([[1.5e8], [0.0], [0.0]])
    r = orbit.EARTH_R_KM + 400.0
    theta = math.radians(100.0)
    pos = np.array([[r * math.cos(theta)], [r * math.sin(theta)], [0.0]])
    # perpendicular distance to the shadow axis is r*sin(100°) ≈ 6668 km > R_earth
    assert r * math.sin(theta) > orbit.EARTH_R_KM
    assert bool(orbit._sunlit_mask(pos, sun)[0]) is True


# ---------------------------------------------------------------------------
# sampling
# ---------------------------------------------------------------------------

def test_build_orbit_samples_synthetic(ts):
    jd0 = 2461360.5
    track = _synthetic_track(ts, jd0)
    samples = orbit.build_orbit_samples(track, ts, jd0, orbits=1.0, step_s=20.0,
                                        name="SYNTH")
    assert samples.n > 100
    assert samples.revolutions == pytest.approx(1.0, abs=0.02)
    assert np.all(samples.sunlit)  # no Sun track -> no eclipse colouring
    assert samples.sun_icrs is None
    # WGS84 geodetic heights differ from the spherical radius by ±20 km:
    # 7000 km circular -> ~622 km over the equator, ~643 km over the poles
    assert 600.0 < samples.altitude_min_km < 680.0
    assert 600.0 < samples.altitude_max_km < 680.0
    assert samples.elements["a_km"] == pytest.approx(_RADIUS, abs=1.0)
    assert samples.elements["inc_deg"] == pytest.approx(51.6, abs=0.05)
    assert np.all(np.abs(samples.lat) <= 90.0)
    assert np.all(np.abs(samples.lon) <= 180.0)
    # the sub-satellite latitude must not exceed the inclination (the ICRS vs
    # equator-of-date tilt adds a few hundredths of a degree over 26 years)
    assert np.max(np.abs(samples.lat)) <= samples.elements["inc_deg"] + 0.5
    # ITRS rotation is orthonormal (it is a pure rotation)
    rotation = samples.gcrs_to_itrs
    assert np.allclose(rotation @ rotation.T, np.eye(3), atol=1e-12)


def test_build_orbit_samples_window_and_clipping(ts):
    jd0 = 2461360.5
    track = _synthetic_track(ts, jd0)
    # a requested window shorter than one revolution keeps the window length
    window_end = jd0 + 1800.0 / 86400.0
    samples = orbit.build_orbit_samples(track, ts, jd0, jd1=window_end, step_s=30.0)
    assert samples.duration_s == pytest.approx(1800.0, abs=2.0)
    assert samples.revolutions < 1.0
    # a window beyond the track coverage is clipped to the track end
    samples2 = orbit.build_orbit_samples(track, ts, jd0,
                                         jd1=jd0 + 10.0, step_s=60.0)
    assert samples2.jd_tt[-1] <= float(track.jd_tt[-1]) + 1e-12
    with pytest.raises(ValueError):
        orbit.build_orbit_samples(track, ts, jd0 + 5.0, step_s=60.0)


def test_build_orbit_samples_with_sun_track(ts):
    jd0 = 2461360.5
    track = _synthetic_track(ts, jd0)
    n = len(track.jd_tt)
    sun_pos = np.tile(np.array([[1.5e8], [0.0], [0.0]]), (1, n))
    sun_track = tracks.Track(track.jd_tt.copy(), sun_pos,
                             np.zeros((3, n)), name="sun")
    samples = orbit.build_orbit_samples(track, ts, jd0, orbits=1.0, step_s=20.0,
                                        sun_track=sun_track)
    assert samples.sun_icrs is not None
    assert 0.0 < float(np.mean(samples.sunlit)) < 1.0


# ---------------------------------------------------------------------------
# ground-truth runs (anti-meridian splitting, per-orbit colouring)
# ---------------------------------------------------------------------------

def _manual_samples(lon, lat, sunlit, jd=None, period_s=5400.0):
    lon = np.asarray(lon, dtype=float)
    lat = np.asarray(lat, dtype=float)
    sunlit = np.asarray(sunlit, dtype=bool)
    n = len(lon)
    if jd is None:  # one-minute spacing keeps all points inside one revolution
        jd = np.full(n, 2461360.5) + np.arange(n) / 1440.0
    jd = np.asarray(jd, dtype=float)
    return orbit.OrbitSamples(
        jd_tt=jd, pos_icrs=np.zeros((3, n)), pos_itrs=np.zeros((3, n)),
        lat=lat, lon=lon, height_km=np.full(n, 400.0), sunlit=sunlit,
        jd_epoch=float(jd[0]), elements={"period_s": period_s},
        name="TEST")


def test_ground_track_runs_split_at_antimeridian_and_eclipse():
    lon = [170.0, 175.0, 179.0, -179.0, -175.0, -170.0]
    lat = [10.0, 11.0, 12.0, 12.5, 13.0, 13.5]
    sunlit = [True, True, True, False, False, False]
    samples = _manual_samples(lon, lat, sunlit)
    runs = orbit.ground_track_runs(samples)
    assert len(runs) == 2, runs
    assert runs[0]["sunlit"] is True
    assert runs[1]["sunlit"] is False
    # no run may jump across the anti-meridian
    for run in runs:
        segment = samples.lon[run["start"]:run["end"] + 1]
        if len(segment) > 1:
            assert np.max(np.abs(np.diff(segment))) < 180.0


def test_ground_track_orphan_points_are_dropped():
    samples = _manual_samples([10.0, 20.0], [0.0, 1.0], [True, False])
    runs = orbit.ground_track_runs(samples)
    assert runs == []  # two single-point runs cannot be drawn


def test_orbit_index_uses_period():
    period_s = 5400.0
    jd = np.array([0.0, 0.5, 1.0, 1.5]) * period_s / 86400.0
    samples = _manual_samples([1.0, 2.0, 3.0, 4.0], [0.0, 0.0, 0.0, 0.0],
                              [True] * 4, jd=jd + 2461360.5, period_s=period_s)
    assert samples.orbit_index().tolist() == [0, 0, 1, 1]


# ---------------------------------------------------------------------------
# figures + export
# ---------------------------------------------------------------------------

def test_figures_render(tmp_path, ts):
    import matplotlib

    matplotlib.use("Agg", force=True)
    from matplotlib.figure import Figure

    jd0 = 2461360.5
    track = _synthetic_track(ts, jd0)
    samples = orbit.build_orbit_samples(track, ts, jd0, orbits=1.0, step_s=20.0,
                                        name="SYNTH")
    title, lines, footnote = orbit.caption_lines(samples, ts, 8.0, kind="3d")
    assert "3D" in title and "ECI" in title
    title2, lines2, footnote2 = orbit.caption_lines(samples, ts, 8.0, kind="2d")
    assert "星下点" in title2

    fig = Figure(figsize=(8.0, 6.0), dpi=80)
    orbit.draw_orbit_3d(fig, samples, ts, DATA, tz_hours=8.0, title=title,
                        subtitle_lines=lines, footnote=footnote)
    path3d = tmp_path / "orbit3d.png"
    fig.savefig(str(path3d), dpi=70)
    assert path3d.stat().st_size > 15000
    # the 3-D view is two axes: the globe raster underneath + the transparent 3-D axes
    assert len(fig.axes) >= 2

    fig2 = Figure(figsize=(10.0, 5.6), dpi=80)
    ax2 = fig2.add_subplot(111)
    orbit.draw_ground_track(fig2, ax2, samples, ts, DATA, tz_hours=8.0, title=title2,
                            subtitle_lines=lines2, footnote=footnote2)
    path2d = tmp_path / "ground_track.png"
    fig2.savefig(str(path2d), dpi=70)
    assert path2d.stat().st_size > 15000
    texture = os.path.join(DATA, "earth", orbit.BLUE_MARBLE_FILE)
    if os.path.exists(texture):
        # Blue Marble background (the night tint needs a Sun track, which this
        # synthetic sample set does not have)
        assert len(ax2.images) >= 1
        assert np.asarray(ax2.images[0].get_array()).shape[2] == 3


# ---------------------------------------------------------------------------
# Blue Marble sphere raster (ray-cast globe) and animation
# ---------------------------------------------------------------------------

def test_blue_marble_texture_available():
    path = os.path.join(DATA, "earth", orbit.BLUE_MARBLE_FILE)
    if not os.path.exists(path):
        pytest.skip("Blue Marble texture cache not present")
    texture = orbit.load_earth_texture(DATA, allow_download=False)
    assert texture is not None
    assert texture.ndim == 3 and texture.shape[2] == 3
    assert texture.shape[0] == 1024 and texture.shape[1] == 2048
    assert float(texture.min()) >= 0.0 and float(texture.max()) <= 1.0
    brighter = orbit.display_texture(texture)
    assert brighter.shape == texture.shape


def test_render_globe_texture_rgba():
    camera = orbit._camera_vector(22.0, -58.0)
    rgba = orbit._render_globe_texture(camera, np.eye(3), None, size=128)
    assert rgba.shape == (128, 128, 4)
    assert rgba[64, 64, 3] == pytest.approx(1.0)   # centre of the disc is opaque
    assert rgba[0, 0, 3] == pytest.approx(0.0)     # corners are transparent
    # fallback ocean colour should be blue-ish
    assert rgba[64, 64, 2] > rgba[64, 64, 0]


def test_ground_track_animation_updates(ts):
    import matplotlib

    matplotlib.use("Agg", force=True)
    from matplotlib.figure import Figure

    jd0 = 2461360.5
    track = _synthetic_track(ts, jd0)
    sun_pos = np.tile(np.array([[1.5e8], [0.0], [0.0]]),
                      (1, len(track.jd_tt)))
    sun_track = tracks.Track(track.jd_tt.copy(), sun_pos,
                             np.zeros((3, len(track.jd_tt))), name="sun")
    samples = orbit.build_orbit_samples(track, ts, jd0, orbits=1.0, step_s=20.0,
                                        sun_track=sun_track, name="SYNTH")
    fig = Figure(figsize=(8.0, 4.6), dpi=70)
    ax = fig.add_subplot(111)
    anim = orbit.GroundTrackAnimation(fig, ax, samples, ts, DATA, tz_hours=8.0,
                                      title="t", subtitle_lines=["a"],
                                      allow_download=False)
    assert anim.n == samples.n
    anim.update(0)
    first = np.array(anim.night_image.get_array())
    first_marker = anim.marker.get_data()
    anim.update(samples.n - 1)
    last = np.array(anim.night_image.get_array())
    assert not np.array_equal(first, last), "the terminator must move with time"
    assert anim.marker.get_data()[0][0] != first_marker[0][0]
    assert anim.time_text(0).startswith("2026-")
    assert anim.state_text(0) in ("阳光照射", "地影中")


def test_export_ground_track_gif(tmp_path, ts):
    import matplotlib

    matplotlib.use("Agg", force=True)
    jd0 = 2461360.5
    track = _synthetic_track(ts, jd0)
    samples = orbit.build_orbit_samples(track, ts, jd0, orbits=0.6, step_s=30.0,
                                        name="SYNTH")
    path = tmp_path / "anim.gif"
    orbit.export_ground_track_gif(samples, ts, DATA, str(path), tz_hours=8.0,
                                  frames=4, fps=6, figsize=(6.0, 3.6), dpi=60,
                                  title="t", subtitle_lines=["a"],
                                  allow_download=False)
    assert path.exists() and path.stat().st_size > 5000
    with open(path, "rb") as handle:
        assert handle.read(3) == b"GIF"


def test_orbit_cli_parser_accepts_gif_and_views():
    from satocc import cli

    args = cli.build_parser().parse_args(
        ["orbit", "--day", "2026-11-26", "--utc-offset", "8", "--orbits", "1.5",
         "--gif", "--gif-frames", "12", "--view-elev", "30", "--view-azim", "-40"])
    assert args.gif is True
    assert args.gif_frames == 12
    assert args.orbits == 1.5
    assert args.view_elev == 30.0
    assert args.view_azim == -40.0


def test_write_csv_and_summary(tmp_path, ts):
    jd0 = 2461360.5
    track = _synthetic_track(ts, jd0)
    samples = orbit.build_orbit_samples(track, ts, jd0, orbits=1.0, step_s=30.0,
                                        name="SYNTH")
    path = tmp_path / "ground_track.csv"
    orbit.write_csv(samples, ts, str(path), tz_hours=8.0)
    text = path.read_text(encoding="utf-8-sig")
    lines = text.strip().splitlines()
    assert lines[0].startswith("utc,local,latitude_deg")
    assert len(lines) == samples.n + 1
    assert lines[1].split(",")[2].count(".") == 1  # decimal latitude

    info = orbit.summary(samples, ts, 8.0)
    assert info["satellite"] == "SYNTH"
    assert info["samples"] == samples.n
    assert info["revolutions"] == pytest.approx(1.0, abs=0.02)
    assert set(info["elements"]).issuperset({"a_km", "ecc", "inc_deg", "period_s"})

# ---------------------------------------------------------------------------
# regression: the raster globe must follow mplot3d's *roll* as well
# (v0.6.1 bug: arcball mouse rotation changes roll, the texture got rotated
#  against the orbit plane / Earth axis; fixed in v0.6.2 by deriving the screen
#  basis from get_proj())
# ---------------------------------------------------------------------------

def test_view_basis_matches_projection_for_rolled_views():
    import matplotlib

    matplotlib.use("Agg", force=True)
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    from mpl_toolkits.mplot3d import proj3d

    fig = Figure(figsize=(5.0, 5.0), dpi=60)
    FigureCanvasAgg(fig)
    ax = fig.add_subplot(111, projection="3d")
    ax.set_proj_type("ortho")
    limit = 7000.0
    ax.set_xlim(-limit, limit)
    ax.set_ylim(-limit, limit)
    ax.set_zlim(-limit, limit)
    ax.set_box_aspect((1, 1, 1))

    def project(point):
        tx, ty, _ = proj3d.proj_transform(point[0], point[1], point[2],
                                          ax.get_proj())
        return np.array([tx, ty])

    for elev, azim, roll in ((22, -58, 0), (45, 30, 40), (100, 200, 0),
                             (100, 200, 55), (-120, 10, -30), (175, 45, 80)):
        ax.view_init(elev=elev, azim=azim, roll=roll)
        right, up, viewer = orbit._view_basis(ax)
        # orthonormal, right-handed screen basis
        assert np.allclose(np.dot(right, up), 0.0, atol=1e-12)
        assert np.allclose(np.dot(right, viewer), 0.0, atol=1e-12)
        assert np.allclose(np.cross(right, up), viewer, atol=1e-9)
        # the projection must expand along "right" in +x and along "up" in +y
        origin = project(np.zeros(3))
        step = 1000.0
        dx_du = project(right * step) - origin
        dy_dv = project(up * step) - origin
        assert dx_du[0] > 0.0 and abs(dx_du[1]) < abs(dx_du[0]) * 1e-9
        assert dy_dv[1] > 0.0 and abs(dy_dv[0]) < abs(dy_dv[1]) * 1e-9

# ---------------------------------------------------------------------------
# v0.7.0: 3-D view time control / reference frames, terminator geometry,
# per-revolution animation colours
# ---------------------------------------------------------------------------

def test_terminator_points_are_zero_solar_altitude(ts):
    jd0 = 2461360.5
    track = _synthetic_track(ts, jd0)
    n = len(track.jd_tt)
    sun_pos = np.tile(np.array([[1.5e8], [0.0], [0.0]]), (1, n))
    sun_track = tracks.Track(track.jd_tt.copy(), sun_pos, np.zeros((3, n)),
                             name="sun")
    samples = orbit.build_orbit_samples(track, ts, jd0, orbits=1.0, step_s=60.0,
                                        sun_track=sun_track)
    rotation = samples.rotation_at(0)
    terminator = orbit._terminator_points(samples.sun_icrs[:, 0], rotation)
    assert terminator is not None
    lons, lats = terminator
    valid = np.isfinite(lons) & np.isfinite(lats)
    assert np.count_nonzero(valid) > 100
    sun_ecef = np.asarray(rotation, dtype=float) @ samples.sun_icrs[:, 0]
    sun_hat = sun_ecef / np.linalg.norm(sun_ecef)
    up = np.column_stack([
        np.cos(np.radians(lats[valid])) * np.cos(np.radians(lons[valid])),
        np.cos(np.radians(lats[valid])) * np.sin(np.radians(lons[valid])),
        np.sin(np.radians(lats[valid])),
    ])
    assert np.max(np.abs(up @ sun_hat)) < 1e-6


def test_orbit3d_view_reference_frames_and_time(ts):
    import matplotlib

    matplotlib.use("Agg", force=True)
    from matplotlib.figure import Figure

    jd0 = 2461360.5
    track = _synthetic_track(ts, jd0)
    samples = orbit.build_orbit_samples(track, ts, jd0, orbits=1.0, step_s=60.0,
                                        name="SYNTH")
    for frame, expected_positions in (
            ("eci", samples.pos_icrs.T), ("ecef", samples.pos_itrs.T)):
        fig = Figure(figsize=(7.0, 5.6), dpi=70)
        view = orbit.Orbit3DView(fig, samples, ts, DATA, frame=frame,
                                 title="SYNTH", allow_download=False)
        assert view.frame == frame
        assert np.allclose(view.positions, expected_positions)
        assert ("ECEF" in view.frame_cn) if frame == "ecef" else ("ECI" in view.frame_cn)
        assert view.update(0) == 0
        first_text = view._sat_text.get_text()
        last = view.update(samples.n - 1)
        assert last == samples.n - 1
        assert view._sat_text.get_text() != first_text or samples.n < 2


def test_ground_track_animation_per_rev_colours(ts):
    import matplotlib

    matplotlib.use("Agg", force=True)
    from matplotlib.figure import Figure

    jd0 = 2461360.5
    track = _synthetic_track(ts, jd0)
    samples = orbit.build_orbit_samples(track, ts, jd0, orbits=3.0, step_s=20.0,
                                        name="SYNTH")
    fig = Figure(figsize=(8.0, 4.6), dpi=70)
    ax = fig.add_subplot(111)
    anim = orbit.GroundTrackAnimation(fig, ax, samples, ts, DATA, tz_hours=8.0,
                                      title="t", subtitle_lines=["a"],
                                      allow_download=False)
    assert anim._rev_count >= 3, "multi-revolution window expected"
    colours = {line.get_color() for pair in anim._rev_lines for line in pair}
    assert len(colours) >= 3, "each revolution must have its own colour"
    anim.update(samples.n - 1)
    for line_sun, line_ecl in anim._rev_lines:
        assert len(line_sun.get_xdata()) > 0 or len(line_ecl.get_xdata()) > 0

# ---------------------------------------------------------------------------
# v0.7.1: night raster must not be flipped; 3-D globe shows a real-time
# day/night terminator that follows the time index
# ---------------------------------------------------------------------------

def test_night_layer_orientation_and_terminator_coincide(ts):
    import matplotlib

    matplotlib.use("Agg", force=True)
    from matplotlib.figure import Figure

    jd0 = 2461360.5
    track = _synthetic_track(ts, jd0)
    n = len(track.jd_tt)
    sun_pos = np.tile(np.array([[1.5e8], [0.0], [0.0]]), (1, n))
    sun_track = tracks.Track(track.jd_tt.copy(), sun_pos, np.zeros((3, n)),
                             name="sun")
    samples = orbit.build_orbit_samples(track, ts, jd0, orbits=1.0, step_s=60.0,
                                        sun_track=sun_track)
    rotation = samples.rotation_at(0)
    rgba = orbit._night_rgba(samples.sun_icrs[:, 0], rotation)
    assert rgba is not None
    # sun at +x in ECEF: lat +90 (row -1) is day, lat -90 (row 0) is night
    assert rgba[-1, 0, 3] == 0.0, "north pole should be daylit"
    assert rgba[0, 0, 3] > 0.0, "south pole should be in night"
    # the helper used by the map MUST draw rows south→north with origin="lower"
    fig = Figure(figsize=(2, 2), dpi=40)
    ax = fig.add_subplot(111)
    artist = orbit._add_night_layer(ax, rgba)
    assert artist.origin == "lower", "night raster would be mirrored about the equator"


def test_globe_texture_day_night_shading():
    texture = np.ones((8, 8, 3), dtype=float)
    camera = np.array([1.0, 0.0, 0.0])
    right = np.array([0.0, 1.0, 0.0])
    up = np.array([0.0, 0.0, 1.0])
    rgba_day = orbit._render_globe_texture(camera, np.eye(3), texture, size=80,
                                           graticule=False, right=right, up=up)
    rgba_side = orbit._render_globe_texture(camera, np.eye(3), texture, size=80,
                                           graticule=False, right=right, up=up,
                                           sun_ecef=np.array([0.0, 1.0, 0.0]))
    day = rgba_day[..., :3].mean(axis=2)[rgba_day[..., 3] > 0.9]
    side = rgba_side[..., :3].mean(axis=2)
    alpha = rgba_side[..., 3] > 0.9
    left = float(side[:, :40][alpha[:, :40]].mean())
    right_half = float(side[:, 40:][alpha[:, 40:]].mean())
    assert left < right_half - 0.05, "sun at +y must darken the -y (left) half"
    assert float(side[alpha].mean()) < float(day.mean()), "night side must be darker"


def test_orbit3d_view_has_realtime_terminator(ts):
    import matplotlib

    matplotlib.use("Agg", force=True)
    from matplotlib.figure import Figure

    jd0 = 2461360.5
    track = _synthetic_track(ts, jd0)
    n = len(track.jd_tt)
    sun_track = tracks.Track(track.jd_tt.copy(),
                             np.tile(np.array([[1.5e8], [0.0], [0.0]]), (1, n)),
                             np.zeros((3, n)), name="sun")
    samples = orbit.build_orbit_samples(track, ts, jd0, orbits=1.0, step_s=60.0,
                                        sun_track=sun_track)
    fig = Figure(figsize=(6.0, 5.0), dpi=60)
    view = orbit.Orbit3DView(fig, samples, ts, DATA, frame="ecef",
                             allow_download=False)
    assert view._sun_fixed() is not None
    assert view._terminator_line.get_data_3d()[0].size > 0
    first = view._sun_fixed().copy()
    view.update(samples.n - 1)
    second = view._sun_fixed()
    assert not np.allclose(first, second, atol=1e-6), \
        "sun direction must change with the time index in ECEF"
    assert view._terminator_line.get_data_3d()[0].size > 0
