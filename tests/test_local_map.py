# -*- coding: utf-8 -*-
"""Tests for the local band map basemap (satellite / road web tiles).

No test in this file touches the network: the download path is exercised with a
fake ``urlopen`` that returns a generated PNG, and the local-band render tests
monkeypatch :func:`satocc.minimap.build_web_mosaic`.
"""
import io
import math
import os
import time

import numpy as np
import pytest
from matplotlib.figure import Figure
from skyfield.api import load

from satocc import minimap, plot


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def _png_payload(size: int = minimap.TILE_SIZE) -> bytes:
    """A PNG tile with enough texture that it is not flagged as blank."""
    from PIL import Image

    yy, xx = np.mgrid[0:size, 0:size]
    array = np.stack([20 + 220 * xx / max(size - 1, 1),
                      30 + 200 * yy / max(size - 1, 1),
                      np.full_like(xx, 110.0)], axis=-1)
    buffer = io.BytesIO()
    Image.fromarray(array.astype(np.uint8), mode="RGB").save(buffer, format="PNG")
    return buffer.getvalue()


class _FakeResponse:
    def __init__(self, payload: bytes):
        self._payload = payload

    def read(self) -> bytes:
        return self._payload

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


class _Sample:
    """Minimal band sample: enough for edge_point / centreline drawing."""

    def __init__(self, lat: float, lon: float, az_path: float, half_width_km: float):
        self.lat = lat
        self.lon = lon
        self.az_path = az_path
        self.half_width_km = half_width_km


class _Band:
    def __init__(self, samples, t_start: float, t_end: float):
        self.samples = samples
        self.t_start = t_start
        self.t_end = t_end


class _Site:
    def __init__(self, lat: float, lon: float):
        self.lat = lat
        self.lon = lon


def _make_band(ts, lat0: float = 39.9, lon0: float = 116.4, n: int = 41) -> _Band:
    """A short synthetic band crossing the site from south-west to north-east."""
    t0 = float(ts.utc(2026, 11, 24, 22, 40, 0).tt)
    samples = []
    for i in range(n):
        frac = (i - (n - 1) / 2.0) / max(1.0, (n - 1) / 2.0)   # -1 … 1
        samples.append(_Sample(lat0 + 0.02 * frac, lon0 + 0.06 * frac, 45.0, 2.5))
    return _Band(samples, t0 - 120.0 / 86400.0, t0 + 600.0 / 86400.0)


def _fake_web_mosaic(lat, lon, radius_km, data_dir="data", provider="satellite", **_kwargs):
    """Synthetic (rgb, extent) standing in for either online basemap."""
    size = 96
    if provider == "roads":            # white paper with dark road lines
        array = np.full((size, size, 3), 0.97)
        array[8::12, :, :] = 0.24
        array[:, 8::12, :] = 0.34
    else:                              # colourful "imagery"
        yy, xx = np.mgrid[0:size, 0:size]
        array = np.stack([0.22 + 0.55 * xx / (size - 1),
                          0.28 + 0.45 * yy / (size - 1),
                          0.18 + 0.15 * yy / (size - 1)], axis=-1)
    span = 1.5                         # degrees; comfortably covers ±50 km
    return array, (lon - span, lon + span, lat - span, lat + span)


def _tile_cache_path(cache_dir: str, provider: str, zoom: int, x: int, y: int) -> str:
    return os.path.join(cache_dir, f"{provider}_{zoom}_{x}_{y}.png")


def _seed_cache(tmp_path, lat: float, lon: float, radius_km: float, max_tiles: int,
                provider: str):
    """Write plausible cached tiles for the zoom/side the builder will pick."""
    from PIL import Image

    zoom, side = minimap._web_zoom_levels(lat, radius_km, max_tiles)
    n = 2 ** zoom
    x0 = int(math.floor(minimap._lon2tile(lon, zoom) - (side - 1) / 2.0))
    y0 = int(math.floor(minimap._lat2tile(lat, zoom) - (side - 1) / 2.0))
    y0 = min(max(y0, 0), max(0, n - side))
    cache_dir = os.path.join(str(tmp_path), "tiles_web")
    os.makedirs(cache_dir, exist_ok=True)
    for j in range(side):
        for i in range(side):
            array = np.zeros((minimap.TILE_SIZE, minimap.TILE_SIZE, 3), dtype=np.uint8)
            array[:, :, 0] = 40 + (13 * i + 7 * j) % 180
            array[:, :, 1] = 60 + (23 * i + 11 * j) % 160
            array[:, :, 2] = 90 + (5 * i + 31 * j) % 120
            Image.fromarray(array, mode="RGB").save(
                _tile_cache_path(cache_dir, provider, zoom, (x0 + i) % n, y0 + j))
    return cache_dir, zoom, side, x0, y0, n


# ---------------------------------------------------------------------------
# build_web_mosaic
# ---------------------------------------------------------------------------

def test_web_zoom_levels_prefer_detail_and_stay_inside_budget():
    small = minimap._web_zoom_levels(39.9, 5.0, 25)
    large = minimap._web_zoom_levels(39.9, 200.0, 25)
    assert small[0] > large[0], "a small radius must use a finer zoom"
    cos_lat = math.cos(math.radians(39.9))
    for (zoom, side), radius in ((small, 5.0), (large, 200.0)):
        assert 2 <= side <= 4
        span_km = minimap._EARTH_CIRCUMFERENCE_KM * cos_lat / (2 ** zoom) * side
        assert span_km >= 2.2 * radius - 1e-6
    # max_tiles is a hard cap: 3 tiles may not become a 2×2 mosaic
    zoom_cap, side_cap = minimap._web_zoom_levels(39.9, 50.0, 3)
    assert side_cap == 1 and side_cap * side_cap <= 3
    assert zoom_cap <= 18


@pytest.mark.parametrize("provider, host", [
    ("satellite", "server.arcgisonline.com"),
    ("roads", "tile.openstreetmap.org"),
])
def test_build_web_mosaic_downloads_once_and_caches(tmp_path, monkeypatch,
                                                    provider, host):
    urls = []
    payload = _png_payload()

    def fake_urlopen(request, timeout=None):
        urls.append(request.full_url if hasattr(request, "full_url") else str(request))
        return _FakeResponse(payload)

    monkeypatch.setattr(minimap.urllib.request, "urlopen", fake_urlopen)
    monkeypatch.setattr(minimap, "_WEB_OFFLINE_UNTIL", {})
    result = minimap.build_web_mosaic(39.9, 116.4, 50.0, data_dir=str(tmp_path),
                                      provider=provider, max_tiles=1,
                                      tile_timeout=1.0)
    assert result is not None
    mosaic, extent = result
    assert mosaic.shape == (minimap.TILE_SIZE, minimap.TILE_SIZE, 3)
    assert float(mosaic.std()) > 0.006, "downloaded tile must be used, not the fill"
    lon_left, lon_right, lat_bottom, lat_top = extent
    assert lon_left < 116.4 < lon_right and lat_bottom < 39.9 < lat_top
    assert len(urls) == 1
    assert host in urls[0]
    if provider == "satellite":
        assert "/World_Imagery/" in urls[0]
    else:
        assert "/World_Imagery/" not in urls[0]
    cache_dir = tmp_path / "tiles_web"
    cached = sorted(cache_dir.glob(f"{provider}_*.png"))
    assert len(cached) == 1
    assert cached[0].name.startswith(f"{provider}_")
    assert not list(cache_dir.glob("*.part")), "no half-written tile may be left"

    # a second call must read the cache and not hit the network again
    again = minimap.build_web_mosaic(39.9, 116.4, 50.0, data_dir=str(tmp_path),
                                     provider=provider, max_tiles=1, tile_timeout=1.0)
    assert again is not None
    assert len(urls) == 1, "cached tiles must not be downloaded twice"
    assert np.allclose(again[0], mosaic)


def test_build_web_mosaic_offline_returns_none_fast(tmp_path, monkeypatch):
    attempts = []

    def offline(*_args, **_kwargs):
        attempts.append(1)
        raise OSError("network is down")

    monkeypatch.setattr(minimap.urllib.request, "urlopen", offline)
    monkeypatch.setattr(minimap, "_WEB_OFFLINE_UNTIL", {})
    started = time.perf_counter()
    result = minimap.build_web_mosaic(39.9, 116.4, 50.0, data_dir=str(tmp_path),
                                      provider="satellite", max_tiles=9,
                                      tile_timeout=0.05)
    elapsed = time.perf_counter() - started
    assert result is None
    assert elapsed < 2.0, f"offline build took {elapsed:.2f}s"
    assert attempts, "the builder should have tried the network"
    cache_dir = tmp_path / "tiles_web"
    assert cache_dir.is_dir()
    assert not list(cache_dir.glob("*.png"))
    assert not list(cache_dir.glob("*.part"))
    attempts_after_first = len(attempts)
    # the failed network round trip must arm the short backoff, so a repeat
    # call is quick and does not hit the network again
    started = time.perf_counter()
    assert minimap.build_web_mosaic(39.9, 116.4, 50.0, data_dir=str(tmp_path),
                                    provider="satellite", max_tiles=9,
                                    tile_timeout=0.05) is None
    assert time.perf_counter() - started < 2.0
    assert len(attempts) == attempts_after_first


@pytest.mark.parametrize("provider", ["satellite", "roads"])
def test_build_web_mosaic_cache_only_is_offline(tmp_path, monkeypatch, provider):
    cache_dir, zoom, side, x0, y0, n = _seed_cache(
        tmp_path, 39.9, 116.4, 50.0, 16, provider)
    calls = []

    def fail_if_called(*_args, **_kwargs):
        calls.append(1)
        raise AssertionError("cache-only build must not touch the network")

    monkeypatch.setattr(minimap.urllib.request, "urlopen", fail_if_called)
    monkeypatch.setattr(minimap, "_WEB_OFFLINE_UNTIL", {})
    result = minimap.build_web_mosaic(39.9, 116.4, 50.0, data_dir=str(tmp_path),
                                      provider=provider, max_tiles=16,
                                      allow_download=False)
    assert result is not None
    mosaic, extent = result
    assert mosaic.shape == (side * minimap.TILE_SIZE, side * minimap.TILE_SIZE, 3)
    lon_left, lon_right, lat_bottom, lat_top = extent
    assert lon_left < 116.4 < lon_right and lat_bottom < 39.9 < lat_top
    assert calls == []
    # the cache files are the ones the builder asked for, no new writes
    cached = sorted(os.listdir(cache_dir))
    assert len(cached) == side * side
    assert minimap._web_zoom_levels(39.9, 50.0, 16) == (zoom, side)


# ---------------------------------------------------------------------------
# draw_local_bands
# ---------------------------------------------------------------------------

def test_draw_local_bands_uses_web_basemap(tmp_path, monkeypatch):
    ts = load.timescale()
    band = _make_band(ts)
    radius = 50.0
    monkeypatch.setattr(minimap, "build_web_mosaic", _fake_web_mosaic)
    fig = Figure(figsize=(8.0, 6.0), dpi=80)
    ax = fig.add_subplot(111)
    plot.draw_local_bands(fig, ax, [band], ts, str(tmp_path), _Site(39.9, 116.4),
                          radius_km=radius, tz_hours=8.0,
                          meta={"body": "Moon"},
                          title="TEST", subtitle_lines=["test"],
                          footnote="note", allow_download=True)
    # satellite image + road overlay, both underneath the band drawings
    assert len(ax.images) == 2
    for image in ax.images:
        assert image.get_zorder() < 1.0
        x0, x1, y0, y1 = image.get_extent()
        assert x0 == pytest.approx(-radius) and x1 == pytest.approx(radius)
        assert y0 == pytest.approx(-radius) and y1 == pytest.approx(radius)
    # the road overlay is an RGBA image capped at ~0.42 alpha
    overlay = np.asarray(ax.images[1].get_array())
    assert overlay.ndim == 3 and overlay.shape[2] == 4
    assert 0.35 <= float(np.nanmax(overlay[..., 3])) <= 0.45
    # the band centre line / ring / site marker are drawn above the imagery
    assert ax.lines and ax.patches
    assert ax.get_aspect() == pytest.approx(1.0)
    out = tmp_path / "local_map.png"
    fig.savefig(out, dpi=80)
    assert out.exists() and out.stat().st_size > 8_000


def test_draw_local_bands_falls_back_without_web(tmp_path, monkeypatch):
    ts = load.timescale()
    band = _make_band(ts)
    monkeypatch.setattr(minimap, "build_web_mosaic", lambda *a, **k: None)
    fig = Figure(figsize=(8.0, 6.0), dpi=80)
    ax = fig.add_subplot(111)
    # empty DEM cache in tmp_path → plain fill fallback, and no network either
    plot.draw_local_bands(fig, ax, [band], ts, str(tmp_path), _Site(39.9, 116.4),
                          radius_km=50.0, tz_hours=8.0,
                          meta={"body": "Moon"}, allow_download=False)
    assert len(ax.images) == 0, "no web basemap is expected here"
    assert ax.patches, "the plain background / rings must still be drawn"
    assert not (tmp_path / "tiles_web").exists() or not any(
        (tmp_path / "tiles_web").iterdir())
    out = tmp_path / "local_map_fallback.png"
    fig.savefig(out, dpi=80)
    assert out.exists() and out.stat().st_size > 5_000
