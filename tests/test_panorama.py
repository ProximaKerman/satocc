# -*- coding: utf-8 -*-
"""Tests for the panorama sky chart building blocks (no network required)."""
import math
import os

import numpy as np
import pytest
from matplotlib.figure import Figure
from skyfield.api import load

from satocc import bodyimages, geom, minimap, panorama, passes, skybackground, tracks

DATA = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")


@pytest.fixture(scope="module")
def synthetic_world():
    ts = load.timescale()
    jd0 = float(ts.utc(2026, 1, 1, 0, 0, 0).tt)
    radius, omega, n = 6771.0, 2.0 * math.pi / 5560.0, 6000
    jd = jd0 - 600.0 / 86400.0 + np.arange(n) * (2.0 / 86400.0)
    t = (jd - jd0) * 86400.0
    pos = np.vstack([radius * np.cos(omega * t), radius * np.sin(omega * t), np.zeros(n)])
    vel = np.vstack([-radius * omega * np.sin(omega * t),
                     radius * omega * np.cos(omega * t), np.zeros(n)])
    sat = tracks.Track(jd, pos, vel, name="SYN")
    moon = tracks.Track(jd, np.vstack([384400.0 * np.ones(n), np.zeros(n), np.zeros(n)]),
                        np.zeros((3, n)), name="MON")
    sun = tracks.Track(jd, np.vstack([-1.496e8 * np.ones(n), np.zeros(n), np.zeros(n)]),
                       np.zeros((3, n)), name="SUN")
    return ts, jd0, sat, moon, sun


def _site_under_satellite(ts, jd):
    frame = tracks.ObserverFrame(ts, jd)
    return geom.ecef_to_geodetic(frame.gcrs_to_itrs @ np.array([6378.0, 0.0, 0.0]))


def test_bsc5_parser():
    chars = [" "] * 196
    chars[60:68] = list("000001.1")   # B1900 RA (unused)
    chars[75:83] = list("000509.9")   # J2000 RA hhmmss.s
    chars[83:90] = list("+451345")    # J2000 Dec ±ddmmss
    chars[103:107] = list(" 6.70")    # V magnitude
    parsed = skybackground._parse_bsc5("".join(chars) + "\n")
    assert len(parsed["ra_hours"]) == 1
    assert abs(parsed["ra_hours"][0] - (0 + 5 / 60 + 9.9 / 3600)) < 1e-9
    assert abs(parsed["dec_deg"][0] - (45 + 13 / 60 + 45 / 3600)) < 1e-9
    assert abs(parsed["vmag"][0] - 6.70) < 1e-9


def test_sky_mode():
    assert skybackground.sky_mode(10.0) == "day"
    assert skybackground.sky_mode(-1.0) == "twilight"
    assert skybackground.sky_mode(-30.0) == "night"


def test_gradient_is_vertical():
    fig = Figure(figsize=(4, 3), dpi=50)
    ax = fig.add_subplot(111)
    skybackground.draw_day_sky(ax, (0.0, 90.0), (0.0, 30.0), mode="night")
    assert len(ax.images) == 1
    array = np.asarray(ax.images[0].get_array())
    assert array.shape[1] == 1, "gradient must vary along the vertical axis only"
    assert array.shape[0] > 10
    assert not np.allclose(array[0, 0], array[-1, 0])


def test_tile_math_roundtrip():
    for lat, lon, zoom in ((37.66, 112.73, 12), (-5.43, -90.98, 11), (51.5, -0.12, 14)):
        x = minimap._lon2tile(lon, zoom)
        y = minimap._lat2tile(lat, zoom)
        assert abs(minimap._tile2lon(x, zoom) - lon) < 1e-6
        assert abs(minimap._tile2lat(y, zoom) - lat) < 1e-6


def test_body_frame_orthonormal():
    for jd in (2451545.0, 2461041.5, 2461075.25):
        for elements in (bodyimages.MOON_ELEMENTS, bodyimages.SUN_ELEMENTS):
            rotation = bodyimages.body_frame(elements, jd)
            assert np.allclose(rotation @ rotation.T, np.eye(3), atol=1e-12)
            assert abs(np.linalg.det(rotation) - 1.0) < 1e-12


def test_graticule_stays_inside_disc():
    jd = 2461041.5
    rotation = bodyimages.body_frame(bodyimages.MOON_ELEMENTS, jd)
    direction = np.array([1.0, 0.0, 0.0])
    distance = 384400.0
    radius_km = bodyimages.MOON_RADIUS_KM
    limit = radius_km / distance * bodyimages.ARCMIN
    for label, xs, ys in bodyimages.graticule_polylines(rotation, direction, distance,
                                                       radius_km):
        values = np.hypot(xs, ys)
        values = values[np.isfinite(values)]
        assert len(values) == 0 or values.max() <= limit + 1e-6


def test_panorama_renders(synthetic_world, tmp_path, monkeypatch):
    ts, jd0, sat, moon, sun = synthetic_world
    lat, lon, _ = _site_under_satellite(ts, jd0)
    site = passes.Site(lat, lon, 50.0, name="SYN-SITE")
    predictor = passes.PassPredictor(ts, sat, moon, "moon", geom.MOON_RADIUS_KM,
                                     sat_radius_km=0.025, site=site, sun_track=sun)
    pass_list = predictor.passes(jd0 - 600.0 / 86400.0, jd0 + 600.0 / 86400.0,
                                 min_alt=10.0, step_s=2.0)
    assert pass_list
    rise0, set0 = predictor.horizon_crossings(pass_list[0])
    track = predictor.sky_track(rise0, set0, step_s=2.0)
    detail = predictor.transit_detail(pass_list[0].transit)

    class _Dataset:
        sat_name = "SYN"
        body_name = "moon"

    monkeypatch.setattr(minimap, "draw_site_map", lambda *a, **k: None)
    fig = Figure(figsize=(12.0, 7.0), dpi=80)
    panorama.draw_sky_panorama(fig, ts, None, site, _Dataset(), pass_list, [track], 0,
                               None, 8.0, data_dir=str(tmp_path),
                               transit_detail=None, stars=None)
    out = tmp_path / "pano.png"
    fig.savefig(out, dpi=80)
    assert out.exists() and out.stat().st_size > 20_000

    # the transit variant needs the real ephemeris (skip when assets are absent)
    if not os.path.exists(os.path.join(DATA, "de421.bsp")) or not os.path.exists(
            os.path.join(DATA, "moon", "moon_texture_1024.jpg")):
        pytest.skip("real ephemeris / moon texture not available")
    from satocc import workflow

    ts2, eph, _ = workflow.open_core(DATA, os.path.join(DATA, "de421.bsp"), verbose=False)
    fig2 = Figure(figsize=(12.0, 7.0), dpi=80)
    panorama.draw_sky_panorama(fig2, ts2, eph, site, _Dataset(), pass_list, [track], 0,
                               None, 8.0, data_dir=DATA, transit_detail=detail,
                               stars=None)
    out2 = tmp_path / "pano_transit.png"
    fig2.savefig(out2, dpi=80)
    assert out2.exists() and out2.stat().st_size > 20_000


def _layout_panorama_figure(synthetic_world, tmp_path, figsize=(12.6, 7.4)):
    """Synthetic panorama figure with every right-column section populated."""
    ts, jd0, sat, moon, sun = synthetic_world
    lat, lon, _ = _site_under_satellite(ts, jd0)
    site = passes.Site(lat, lon, 50.0, name="SYN-SITE")
    predictor = passes.PassPredictor(ts, sat, moon, "moon", geom.MOON_RADIUS_KM,
                                     sat_radius_km=0.025, site=site, sun_track=sun)
    pass_list = predictor.passes(jd0 - 600.0 / 86400.0, jd0 + 600.0 / 86400.0,
                                 min_alt=10.0, step_s=2.0)
    assert pass_list
    rise0, set0 = predictor.horizon_crossings(pass_list[0])
    track = predictor.sky_track(rise0, set0, step_s=2.0)
    detail = predictor.transit_detail(pass_list[0].transit)

    class _Dataset:
        sat_name = "SYN"
        body_name = "moon"
        meta = {"source": "TLE", "tle_epoch_utc": "2026-01-01T00:00:00Z"}

    fig = Figure(figsize=figsize, dpi=80)
    panorama.draw_sky_panorama(fig, ts, None, site, _Dataset(), pass_list, [track], 0,
                               None, 8.0, data_dir=str(tmp_path),
                               transit_detail=detail, stars=None)
    return fig


def test_panorama_layout_left_two_panels_right_column(synthetic_world, tmp_path):
    """Left: main panorama above the low-altitude zoom. Right: ONE text column."""
    fig = _layout_panorama_figure(synthetic_world, tmp_path)
    out = tmp_path / "pano_layout.png"
    fig.savefig(out, dpi=80)
    assert out.exists() and out.stat().st_size > 20_000

    assert len(fig.axes) == 3, "left main + left low-alt panel + one right column"
    main_ax, low_ax, right_ax = fig.axes
    main_pos = main_ax.get_position()
    low_pos = low_ax.get_position()
    right_pos = right_ax.get_position()
    # main panel: ≈0.05 left margin, ≈0.67 wide, ≈0.60 tall
    assert main_pos.x0 == pytest.approx(0.042, abs=0.02)
    assert main_pos.width == pytest.approx(0.670, abs=0.03)
    assert main_pos.height == pytest.approx(0.600, abs=0.03)
    # low-altitude panel: same x extent, ≈0.21 tall, directly below with a gap
    assert low_pos.x0 == pytest.approx(main_pos.x0, abs=1e-9)
    assert low_pos.width == pytest.approx(main_pos.width, abs=1e-9)
    assert low_pos.height == pytest.approx(0.212, abs=0.02)
    assert 0.0 < main_pos.y0 - low_pos.y1 < 0.03
    # right column: 0.715 … 0.985, spans the full height next to both panels
    assert right_pos.x0 == pytest.approx(0.720, abs=0.02)
    assert right_pos.x1 == pytest.approx(0.985, abs=0.02)
    assert right_pos.x0 > main_pos.x1, "left panels and right column must not touch"
    assert right_pos.height > 0.8
    assert right_pos.y0 < low_pos.y0 and right_pos.y1 >= main_pos.y1

    # no leftover text of the old site-terrain judgement panel anywhere
    all_texts = [text.get_text() for text in fig.texts]
    for axis in fig.axes:
        all_texts.extend(text.get_text() for text in axis.texts)
    for banned in ("站点地形判读图", "地形小图", "已移至"):
        assert not any(banned in text for text in all_texts), banned

    # legend / key events sit above the provenance text, both in the right axes
    right_texts = [(text.get_text(), float(text.get_position()[1]),
                    float(text.get_fontsize())) for text in right_ax.texts]
    legend_y = [y for text, y, _size in right_texts
                if "图例与事件" in text or "关键事件" in text]
    info_y = [y for text, y, _size in right_texts
              if "轨道与数据等级" in text or "站点与地形" in text or "判据与说明" in text]
    assert legend_y and info_y
    assert min(legend_y) > max(info_y), "info-card text must stay below the legend block"
    assert all(5.5 - 1e-9 <= size <= 7.0 + 1e-9 for _text, _y, size in right_texts)


class _dataset_moon:
    sat_name = "SYN"
    body_name = "moon"
    meta = {"source": "TLE", "tle_epoch_utc": "2026-01-01T00:00:00Z"}


def test_occultation_zoom_renders(synthetic_world, tmp_path, monkeypatch):
    """The standalone occultation close-up must render on its own figure."""
    if not os.path.exists(os.path.join(DATA, "de421.bsp")) or not os.path.exists(
            os.path.join(DATA, "moon", "moon_texture_1024.jpg")):
        pytest.skip("real ephemeris / moon texture not available")
    ts, jd0, sat, moon, sun = synthetic_world
    lat, lon, _ = _site_under_satellite(ts, jd0)
    site = passes.Site(lat, lon, 50.0, name="SYN-SITE")
    predictor = passes.PassPredictor(ts, sat, moon, "moon", geom.MOON_RADIUS_KM,
                                     sat_radius_km=0.025, site=site, sun_track=sun)
    pass_list = predictor.passes(jd0 - 600.0 / 86400.0, jd0 + 600.0 / 86400.0,
                                 min_alt=10.0, step_s=2.0)
    detail = predictor.transit_detail(pass_list[0].transit)
    from satocc import workflow

    ts2, eph, _ = workflow.open_core(DATA, os.path.join(DATA, "de421.bsp"), verbose=False)
    out = tmp_path / "zoom.png"
    panorama.plot_occultation_zoom(ts2, eph, site, _dataset_moon, detail, None, str(out),
                                   tz_hours=8.0, data_dir=DATA, sun_alt=-30.0, dpi=90)
    assert out.exists() and out.stat().st_size > 20_000

    # and it must also work on an existing (e.g. Tkinter) figure
    fig = Figure(figsize=(7.4, 7.4), dpi=80)
    panorama.draw_occultation_zoom(fig, ts2, eph, site, _dataset_moon, detail, None,
                                   8.0, data_dir=DATA, sun_alt=-30.0)
    assert fig.axes, "the zoom figure must contain an axes"


def test_body_zoom_renders(tmp_path):
    if not os.path.exists(os.path.join(DATA, "de421.bsp")):
        pytest.skip("real ephemeris not available")
    from matplotlib.figure import Figure

    from satocc import workflow

    ts, eph, _ = workflow.open_core(DATA, os.path.join(DATA, "de421.bsp"), verbose=False)
    site = passes.Site(37.6621, 112.7298, 792.0, name="SYN")
    fig = Figure(figsize=(5, 5), dpi=80)
    ax = fig.add_subplot(111)
    bodyimages.draw_body_zoom(ax, "moon", ts, eph, site,
                              float(ts.utc(2026, 11, 24, 22, 43, 51).tt),
                              half_arcmin=30.0, data_dir=DATA)
    out = tmp_path / "zoom.png"
    fig.savefig(out, dpi=80)
    assert out.exists() and out.stat().st_size > 20_000

def test_square_ground_window_is_diameter_square():
    lat, radius = 39.9, 10.0
    lat_lo, lat_hi, lon_lo, lon_hi = minimap._square_ground_window(lat, 116.4, radius)
    lat_side_km = (lat_hi - lat_lo) * minimap.KM_PER_DEG_LAT
    lon_side_km = ((lon_hi - lon_lo) * minimap.KM_PER_DEG_LON
                   * math.cos(math.radians(lat)))
    assert lat_side_km == pytest.approx(2.0 * radius, rel=1e-9)
    assert lon_side_km == pytest.approx(2.0 * radius, rel=1e-6)
    assert abs(0.5 * (lat_lo + lat_hi) - lat) < 1e-12


def test_body_in_window_hides_bodies_outside_plot():
    xlim = (-20.0, 40.0)
    centre = 10.0
    assert panorama._body_in_window(15.0, 20.0, xlim, centre)
    assert not panorama._body_in_window(15.0, -1.0, xlim, centre)   # below horizon
    assert not panorama._body_in_window(200.0, 20.0, xlim, centre)  # wrong side
    # 350° is the same sky direction as -10°, which IS inside this window
    assert panorama._body_in_window(350.0, 20.0, xlim, centre)
