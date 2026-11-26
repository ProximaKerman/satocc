# -*- coding: utf-8 -*-
"""Unit tests for local pass prediction, transit detection and sky charts."""
import math

import numpy as np
import pytest
from skyfield.api import load

from satocc import band, geom, passes, plot, tracks


@pytest.fixture(scope="module")
def synthetic_world():
    """Satellite in a 400 km circular orbit, Moon fixed on +x, Sun on -x."""
    ts = load.timescale()
    jd0 = float(ts.utc(2026, 1, 1, 0, 0, 0).tt)
    radius = 6771.0
    omega = 2.0 * math.pi / 5560.0
    n = 6000
    jd = jd0 - 600.0 / 86400.0 + np.arange(n) * (2.0 / 86400.0)
    t = (jd - jd0) * 86400.0
    pos = np.vstack([radius * np.cos(omega * t), radius * np.sin(omega * t), np.zeros(n)])
    vel = np.vstack([-radius * omega * np.sin(omega * t),
                     radius * omega * np.cos(omega * t), np.zeros(n)])
    sat = tracks.Track(jd, pos, vel, name="SYN")
    moon_pos = np.vstack([384400.0 * np.ones(n), np.zeros(n), np.zeros(n)])
    moon = tracks.Track(jd, moon_pos, np.zeros((3, n)), name="MON")
    sun_pos = np.vstack([-1.496e8 * np.ones(n), np.zeros(n), np.zeros(n)])
    sun = tracks.Track(jd, sun_pos, np.zeros((3, n)), name="SUN")
    return ts, jd0, sat, moon, sun


def _site_under_satellite(ts, jd):
    """Site whose GCRS position at ``jd`` is (6378, 0, 0) km."""
    frame = tracks.ObserverFrame(ts, jd)
    return geom.ecef_to_geodetic(frame.gcrs_to_itrs @ np.array([6378.0, 0.0, 0.0]))


def _predictor(ts, sat, moon, sun, site):
    return passes.PassPredictor(ts, sat, moon, "moon", geom.MOON_RADIUS_KM,
                                sat_radius_km=0.025, site=site, sun_track=sun)


def test_pass_prediction_and_transit(synthetic_world):
    ts, jd0, sat, moon, sun = synthetic_world
    lat, lon, _ = _site_under_satellite(ts, jd0)
    site = passes.Site(lat, lon, 0.0, name="SYN-SITE")
    predictor = _predictor(ts, sat, moon, sun, site)
    pass_list = predictor.passes(jd0 - 600.0 / 86400.0, jd0 + 600.0 / 86400.0,
                                 min_alt=10.0, step_s=2.0)
    assert pass_list, "a pass through the zenith must be found"
    first = pass_list[0]
    assert first.rise_jd < first.culm_jd < first.set_jd
    assert 60.0 < first.max_alt <= 90.0
    assert first.min_range_km < 500.0
    assert first.transit is not None
    assert abs(first.transit["sep_arcsec"]) < first.transit["rho_arcsec"]
    assert abs(first.transit["sep_arcsec"]) < 200.0
    assert first.transit["label"] == "凌月"


def test_pass_prediction_progress(synthetic_world):
    """The GUI progress bar relies on monotonic 0…1 fractions."""
    ts, jd0, sat, moon, sun = synthetic_world
    lat, lon, _ = _site_under_satellite(ts, jd0)
    site = passes.Site(lat, lon, 0.0, name="SYN-SITE")
    predictor = _predictor(ts, sat, moon, sun, site)
    seen = []
    predictor.passes(jd0 - 200.0 / 86400.0, jd0 + 200.0 / 86400.0, min_alt=10.0,
                     step_s=2.0, progress=lambda f, m=None: seen.append(float(f)))
    assert seen and seen[0] == 0.0 and seen[-1] == 1.0
    assert all(0.0 <= value <= 1.0 for value in seen)
    assert all(b >= a for a, b in zip(seen, seen[1:]))

    track_seen = []
    predictor.sky_track(jd0 - 60.0 / 86400.0, jd0 + 60.0 / 86400.0, step_s=2.0,
                        progress=lambda f, m=None: track_seen.append(float(f)))
    assert track_seen and track_seen[-1] > 0.9
    assert all(0.0 <= value <= 1.0 for value in track_seen)


def test_sky_track_sampling(synthetic_world):
    ts, jd0, sat, moon, sun = synthetic_world
    lat, lon, _ = _site_under_satellite(ts, jd0)
    site = passes.Site(lat, lon, 0.0, name="SYN-SITE")
    predictor = _predictor(ts, sat, moon, sun, site)
    pass_list = predictor.passes(jd0 - 600.0 / 86400.0, jd0 + 600.0 / 86400.0,
                                 min_alt=10.0, step_s=2.0)
    first = pass_list[0]
    track = predictor.sky_track(first.rise_jd, first.set_jd, step_s=2.0)
    assert len(track["alt"]) == len(track["jd"])
    assert np.all(np.diff(track["jd"]) > 0)
    assert track["alt"].max() > 60.0
    assert np.isclose(track["alt"].max(), first.max_alt, atol=1.0)


def test_sky_chart_renders(synthetic_world, tmp_path):
    from matplotlib.figure import Figure

    ts, jd0, sat, moon, sun = synthetic_world
    lat, lon, _ = _site_under_satellite(ts, jd0)
    site = passes.Site(lat, lon, 50.0, name="SYN-SITE")
    predictor = _predictor(ts, sat, moon, sun, site)
    pass_list = predictor.passes(jd0 - 600.0 / 86400.0, jd0 + 600.0 / 86400.0,
                                 min_alt=10.0, step_s=2.0)
    track = predictor.sky_track(pass_list[0].rise_jd, pass_list[0].set_jd, step_s=2.0)
    horizon = {"az": np.arange(0.0, 360.0, 10.0),
               "alt": np.full(36, 2.0), "ground_m": 50.0, "tiles": [],
               "radius_km": 30.0, "horizon_max": 2.0, "horizon_median": 2.0}
    fig = Figure(figsize=(6, 6))
    ax = fig.add_subplot(111)
    plot.draw_sky_chart(fig, ax, ts, site, "moon", [track], horizon=horizon,
                        passes=pass_list, tz_hours=8.0, satellite="SYN", title="test")
    out = tmp_path / "sky.png"
    fig.savefig(out, dpi=80)
    assert out.exists() and out.stat().st_size > 10_000


def test_band_mid_label_and_overview(synthetic_world, tmp_path, monkeypatch):
    """The overview label must stay inside the map even for dateline bands."""
    ts, jd0, sat, moon, sun = synthetic_world
    engine = band.BandEngine(ts, sat, moon, geom.MOON_RADIUS_KM, sun_track=sun,
                             satellite_radius_km=0.025, body_name="Moon",
                             satellite_name="SYN")
    bands = engine.compute_bands(jd0 - 300.0 / 86400.0, jd0 + 300.0 / 86400.0,
                                 step_s=5.0, min_body_alt=0.0, max_width_km=500.0)
    assert bands
    info = plot.band_mid_label(bands[0], ts, 8.0)
    assert info is not None
    lon, lat, text, _ = info
    assert abs(lon) <= 158.0
    assert "-" in text or "–" in text
    monkeypatch.setattr(plot, "load_land", lambda data_dir: [])
    monkeypatch.setattr(plot, "load_coastlines", lambda data_dir: [])
    from matplotlib.figure import Figure

    fig = Figure(figsize=(8, 4))
    ax = fig.add_subplot(111)
    meta = {"body": "Moon", "satellite": "SYN", "utc_offset_hours": 8.0,
            "window_start_jd": jd0, "window_end_jd": jd0 + 600.0 / 86400.0}
    plot.draw_overview(fig, ax, bands, ts, str(tmp_path), meta=meta,
                       title="test", subtitle_lines=["line"], footnote="note")
    out = tmp_path / "map.png"
    fig.savefig(out, dpi=80)
    assert out.exists() and out.stat().st_size > 10_000
