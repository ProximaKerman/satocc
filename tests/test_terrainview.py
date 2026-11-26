# -*- coding: utf-8 -*-
"""Tests for :mod:`satocc.terrainview` (offline, cached SRTM tiles only).

The module draws a complete multi-panel figure from DEM data supplied by the
caller; these tests rebuild the same context a GUI would pass (cached SRTM 1″
DEM + terrain horizon + a synthetic pass track) and check the layout contract,
the first/last-observable events and the missing-data placeholders.
"""
import os

import numpy as np
import pytest
from matplotlib.figure import Figure
from skyfield.api import load

from satocc import passes, terrain, terrainview

DATA = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                    "data")
LAT, LON = 39.9042, 116.4074


@pytest.fixture(scope="module")
def beijing_context():
    """A GUI-like context for Beijing; skips when the SRTM tiles are absent."""
    dem = terrain.make_dem("skadi", data_dir=DATA)
    keys = dem.required_keys(LAT, LON, 30.0)
    missing = dem.missing_tiles(keys)
    if missing:                              # keep the test suite fully offline
        pytest.skip(f"SRTM 1″ tiles not cached locally: {missing}")
    keys = dem.setup(LAT, LON, 30.0)         # cache-only: tiles exist on disk
    horizon = terrain.terrain_horizon(LAT, LON, radius_km=30.0, az_step_deg=1.0,
                                      dem=dem, step_m=45.0)
    assert horizon["tiles"] and horizon["alt"].size == 360

    # synthetic ISS-like pass: 200° -> 340°, peaking at 40° of altitude
    ts = load.timescale()
    jd0 = float(ts.utc(2026, 11, 25, 5, 0, 0).tt)
    count = 400
    phase = np.linspace(0.0, 1.0, count)
    track = {
        "jd": jd0 + phase * (400.0 / 86400.0),
        "alt": 40.0 * np.sin(np.pi * phase),
        "az": (200.0 + 140.0 * phase) % 360.0,
        "body_alt": np.full(count, 20.0),
        "body_az": np.full(count, 180.0),
    }
    site = passes.Site(LAT, LON, horizon["ground_m"], name="北京")
    return {
        "ts": ts,
        "site": site,
        "horizon": horizon,
        "dem": dem,
        "dem_keys": keys,
        "track": track,
        "pass_obj": None,
        "radius_km": 30.0,
        "tz_hours": 8.0,
        "data_dir": DATA,
        "satellite": "ISS（ZARYA）",
        "body_cn": "月球",
    }


def _draw(ctx, dpi=80):
    fig = Figure(figsize=terrainview.FIGURE_SIZE, dpi=dpi)
    return fig, terrainview.draw_terrain_view(fig, dict(ctx))


def test_draw_terrain_view_renders(beijing_context, tmp_path):
    fig, result = _draw(beijing_context)

    assert result["errors"] == []
    assert len(result["axes"]) >= 5
    assert len(fig.axes) >= 5
    for name in ("terrain", "horizon", "sector", "profile"):
        assert result["axes"][name] is not None

    first = result["first_appearance"]
    assert isinstance(first, dict)
    assert 0.0 <= first["az"] < 360.0
    assert first["alt"] > first["sky_alt"]
    assert isinstance(first["local_time"], str) and len(first["local_time"]) == 8
    assert first["jd"] is not None
    last = result["last_appearance"]
    assert isinstance(last, dict)
    assert last["jd"] >= first["jd"]
    assert result["max_occlusion"] is not None
    assert 0.0 <= result["max_occlusion"]["az"] < 360.0
    ridge = result["ridge"]
    assert isinstance(ridge, dict)
    for key in ("az", "distance_km", "elevation_m", "angle_deg"):
        assert key in ridge
    assert 0.0 < ridge["distance_km"] <= 30.0
    assert result["track"] is not None

    # panel (a) really carries the hillshade image
    assert result["axes"]["terrain"].images

    out = tmp_path / "terrain_view.png"
    fig.savefig(out, dpi=80, facecolor="white")
    assert out.exists() and out.stat().st_size > 20_000


def test_missing_horizon_draws_placeholders(beijing_context, tmp_path):
    ctx = dict(beijing_context)
    ctx["horizon"] = None
    ctx["track"] = None
    ctx["pass_obj"] = None
    fig, result = _draw(ctx)

    assert result["errors"] == []
    assert result["first_appearance"] is None
    assert result["last_appearance"] is None
    assert result["placeholders"], "missing horizon must be reported"
    assert len(result["axes"]) >= 5
    assert len(fig.axes) >= 5
    # the DEM is still usable, so panel (a) renders while (b)/(d) fall back
    assert result["axes"]["terrain"].images

    out = tmp_path / "terrain_view_no_horizon.png"
    fig.savefig(out, dpi=80, facecolor="white")
    assert out.exists() and out.stat().st_size > 20_000


def test_missing_dem_draws_placeholders(beijing_context):
    ctx = dict(beijing_context)
    ctx["dem"] = None
    ctx["dem_keys"] = None
    fig, result = _draw(ctx)

    assert result["errors"] == []
    assert result["placeholders"], "missing DEM must be reported"
    assert result["first_appearance"] is not None    # horizon + track still usable
    assert not result["axes"]["terrain"].images
    assert result["axes"]["horizon"].lines           # skyline panel still drawn
    assert result["ridge"] is None


def test_no_track_uses_max_occlusion_azimuth(beijing_context):
    ctx = dict(beijing_context)
    ctx["track"] = None
    ctx["pass_obj"] = None
    fig, result = _draw(ctx)

    assert result["errors"] == []
    assert result["first_appearance"] is None
    assert result["last_appearance"] is None
    max_occ = result["max_occlusion"]
    assert max_occ is not None
    # panel (c)/(d) fall back to the most-blocked azimuth
    assert result["ridge"] is not None
    assert result["ridge"]["az"] == pytest.approx(max_occ["az"], abs=1e-6)
    assert result["axes"]["sector"].lines


def test_default_sized_figure_is_enlarged(beijing_context):
    fig = Figure()                       # matplotlib default 6.4 x 4.8 in
    terrainview.draw_terrain_view(fig, dict(beijing_context))
    width, height = (float(v) for v in fig.get_size_inches())
    assert width == pytest.approx(terrainview.FIGURE_SIZE[0])
    assert height == pytest.approx(terrainview.FIGURE_SIZE[1])


def test_window_helpers_are_samples_safe():
    """The interpolation helpers must cope with the 0/360 wrap and short data."""
    az = np.arange(0.0, 360.0, 10.0)
    alt = np.full(az.size, 1.0)
    hz = {"az": az, "alt": alt, "alt_robust": alt}
    values = terrainview._skyline(np.array([-5.0, 0.0, 355.0, 365.0]), hz)
    assert np.allclose(values, 1.0)
    assert terrainview._prepare_horizon(None) is None
    assert terrainview._prepare_horizon({"az": [0.0], "alt": [1.0]}) is None
    assert terrainview._prepare_track(None, None) is None


def test_dem_keys_are_never_fetched(beijing_context, tmp_path):
    """A cold cache must yield a placeholder, never a download attempt."""
    cold = terrain.make_dem("skadi", data_dir=str(tmp_path))
    keys, reason = terrainview._prepare_dem_keys(cold, None, None, LAT, LON, 30.0)
    assert keys is None
    assert reason and "未缓存" in reason
    # the caller-supplied keys of the cached demo context are accepted as-is
    keys, reason = terrainview._prepare_dem_keys(
        beijing_context["dem"], beijing_context["dem_keys"], None, LAT, LON, 30.0)
    assert reason is None
    assert list(keys) == list(beijing_context["dem_keys"])


class _NaNDem:
    """Fake DEM without any elevation data (all voids)."""

    def elevation(self, lats, lons, keys):
        return np.full(np.shape(lats), np.nan)

    def describe(self):
        return "NaN DEM"


def test_all_nan_dem_draws_placeholders():
    """An all-NaN DEM must not raise: panels degrade to Chinese placeholders."""
    az = np.arange(0.0, 360.0, 1.0)
    alt = np.zeros(az.size)
    horizon = {"az": az, "alt": alt, "ground_m": 50.0, "horizon_max": 0.0,
               "horizon_median": 0.0, "radius_km": 30.0, "tiles": [(39, 116)],
               "dem": "fake"}
    ctx = {
        "ts": load.timescale(),
        "site": passes.Site(LAT, LON, 50.0, name="北京"),
        "horizon": horizon,
        "dem": _NaNDem(),
        "dem_keys": [(39, 116)],
        "radius_km": 30.0,
        "tz_hours": 8.0,
        "track": None,
        "pass_obj": None,
    }
    fig, result = _draw(ctx)
    assert result["errors"] == []
    assert result["placeholders"]
    assert not result["axes"]["terrain"].images
    assert result["axes"]["colorbar"] is None
    assert result["first_appearance"] is None
    assert len(result["axes"]) >= 5


