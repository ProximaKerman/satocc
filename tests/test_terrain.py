# -*- coding: utf-8 -*-
"""Unit tests for the terrain horizon helpers and the DEM sources.

Everything here runs offline: the terrarium tests monkeypatch the HTTP getter
with an in-memory PNG, and the skadi tests seed a tiny fake tile cache.
"""
import io
import math
import os

import numpy as np
import pytest
from PIL import Image

from satocc import terrain


def test_dip_angle():
    assert terrain.dip_angle_deg(0.0) == 0.0
    dip = terrain.dip_angle_deg(100.0)
    assert -1.0 < dip < -0.1
    # higher eye -> larger dip
    assert terrain.dip_angle_deg(1000.0) < dip


def test_forward_geodesic():
    lat2, lon2 = terrain._forward(0.0, 0.0, 90.0, 111.32)
    assert abs(lat2) < 1e-3
    assert abs(lon2 - 1.0) < 1e-2
    lat3, lon3 = terrain._forward(0.0, 0.0, 0.0, 111.32)
    assert abs(lat3 - 1.0) < 1e-2
    assert abs(lon3) < 1e-9


class _FlatDem:
    """Fake DEM returning sea level everywhere."""

    def setup(self, lat, lon, radius_km):
        return []

    def get_tile(self, la, lo):
        return None

    def elevation(self, lats, lons, keys):
        return np.zeros(np.shape(lats))

    def site_elevation(self, lat, lon, keys):
        return 0.0

    def describe(self):
        return "fake flat DEM"


def test_flat_horizon_is_dip():
    result = terrain.terrain_horizon(10.0, 20.0, elevation_m=50.0, radius_km=5.0,
                                     az_step_deg=10.0, dem=_FlatDem())
    assert result["az"].shape == result["alt"].shape
    assert len(result["az"]) == 36
    # a flat site's horizon is the (negative) dip of the sea horizon
    assert np.allclose(result["alt"], terrain.dip_angle_deg(50.0), atol=1e-9)
    assert result["horizon_max"] <= 0.0
    assert result["dem"] == "fake flat DEM"


def test_tile_keys_wrap_at_dateline(tmp_path):
    """1°-tile keys must stay in range at the antimeridian and poles."""
    dem = terrain.DemTiles(cache_dir=str(tmp_path), verbose=False)
    dem.get_tile = lambda la, lo: None          # no network
    for lat, lon in ((0.0, 179.9), (0.0, -179.9), (89.0, 10.0), (-89.0, 10.0)):
        keys = dem.setup(lat, lon, 30.0)
        assert keys
        for la, lo in keys:
            assert -90 <= la <= 89, (lat, lon, keys)
            assert -180 <= lo <= 179, (lat, lon, keys)
    dateline = set(dem.setup(0.0, 179.9, 30.0))
    assert (0, 179) in dateline and (0, -180) in dateline


def test_tile_labels_are_valid():
    assert terrain._lon_label(180) == "W180"
    assert terrain._lon_label(-181) == "E179"
    assert terrain._lat_label(90) == "N89"
    assert terrain._lat_label(-91) == "S90"


def test_missing_site_tile_does_not_saturate_horizon():
    """A missing site tile must not turn nearby ridges into 89° walls."""

    class _GapDem:
        def setup(self, lat, lon, radius_km):
            return [(0, 0)]

        def get_tile(self, la, lo):
            return None        # everything unavailable

        def elevation(self, lats, lons, keys):
            lats = np.asarray(lats)
            return np.full(np.shape(lats), 3000.0)   # ridges, unknown datum

        def site_elevation(self, lat, lon, keys):
            return float("nan")

        def describe(self):
            return "gap DEM"

    result = terrain.terrain_horizon(10.0, 20.0, radius_km=5.0, az_step_deg=10.0,
                                     dem=_GapDem())
    assert result["ground_m"] == 3000.0      # datum estimated from the samples
    assert result["horizon_max"] < 10.0
    assert np.all(result["alt"] > -1.0)


# ---------------------------------------------------------------------------
# skadi (SRTM) source: site_elevation / describe
# ---------------------------------------------------------------------------

def test_demtiles_site_elevation_and_describe(tmp_path, monkeypatch):
    dem = terrain.DemTiles(cache_dir=str(tmp_path), verbose=False)
    keys = [(39, 116)]
    monkeypatch.setattr(dem, "get_tile", lambda la, lo: object())
    monkeypatch.setattr(dem, "elevation",
                        lambda lats, lons, k: np.array([1234.0], dtype=float))
    assert dem.site_elevation(39.9042, 116.4074, keys) == pytest.approx(1234.0)
    # a point whose 1° tile is not in ``keys`` has no data
    assert math.isnan(dem.site_elevation(10.0, 20.0, keys))
    # pure ocean bathymetry is reported as sea level
    monkeypatch.setattr(dem, "elevation",
                        lambda lats, lons, k: np.array([-2742.0], dtype=float))
    assert dem.site_elevation(39.9042, 116.4074, keys) == 0.0
    # missing tile -> NaN
    monkeypatch.setattr(dem, "get_tile", lambda la, lo: None)
    assert math.isnan(dem.site_elevation(39.9042, 116.4074, keys))
    assert "SRTM" in dem.describe()


# ---------------------------------------------------------------------------
# web-mercator pixel mapping (terrarium)
# ---------------------------------------------------------------------------

def test_mercator_pixel_mapping_known_values():
    # lon/lat (0, 0) is the centre of the world at every zoom
    for zoom in (0, 1, 13):
        px, py = terrain.lonlat_to_pixel(0.0, 0.0, zoom)
        world = 256 * 2 ** zoom
        assert px == pytest.approx(world / 2.0, abs=1e-9)
        assert py == pytest.approx(world / 2.0, abs=1e-9)
    # ±180° longitude maps to the left/right edge at zoom 2
    assert terrain.lonlat_to_pixel(0.0, -180.0, 2)[0] == pytest.approx(0.0)
    assert terrain.lonlat_to_pixel(0.0, 180.0, 2)[0] == pytest.approx(1024.0)
    # hand-computed: lat 45° at zoom 0 -> y = 256*(1 - asinh(1)/π)/2
    expected_y = 256.0 * (1.0 - math.asinh(1.0) / math.pi) / 2.0
    assert terrain.lonlat_to_pixel(45.0, 0.0, 0)[1] == pytest.approx(expected_y, abs=1e-6)
    # the mercator limit is the top/bottom edge
    assert terrain.lonlat_to_pixel(terrain.MERCATOR_LAT, 0.0, 0)[1] == pytest.approx(0.0, abs=1e-6)
    assert terrain.lonlat_to_pixel(-terrain.MERCATOR_LAT, 0.0, 0)[1] == pytest.approx(256.0,
                                                                                    abs=1e-6)


def test_mercator_pixel_roundtrip():
    rng = np.random.default_rng(7)
    lats = rng.uniform(-80.0, 80.0, 50)
    lons = rng.uniform(-179.9, 179.9, 50)
    px, py = terrain.lonlat_to_pixel(lats, lons, 13)
    lon2, lat2 = terrain.pixel_to_lonlat(px, py, 13)
    assert np.allclose(lon2, lons, atol=1e-9)
    assert np.allclose(lat2, lats, atol=1e-9)
    # metres per pixel halves per zoom level and shrinks with cos(lat)
    assert terrain.metres_per_pixel(13) == pytest.approx(2 * terrain.metres_per_pixel(14))
    assert terrain.metres_per_pixel(13, 60.0) == pytest.approx(
        terrain.metres_per_pixel(13) * 0.5, rel=1e-9)


# ---------------------------------------------------------------------------
# terrarium tile encoding / decoding / interpolation (offline)
# ---------------------------------------------------------------------------

def _encode_terrarium(elev_m: np.ndarray) -> bytes:
    """Encode elevations into a terrarium-style RGB PNG (in memory)."""
    v = (np.asarray(elev_m, dtype=float) + terrain.TERRARIUM_OFFSET_M) * 256.0
    vi = np.round(v).astype(np.int64)                 # 1/256 m granularity
    r = (vi // 65536) % 256
    g = (vi // 256) % 256
    b = vi % 256
    rgb = np.dstack([r, g, b]).astype(np.uint8)
    buffer = io.BytesIO()
    Image.fromarray(rgb, mode="RGB").save(buffer, format="PNG")
    return buffer.getvalue()


def _terrarium_dem(tmp_path, payload=None, tile=(13, 100, 100)):
    dem = terrain.TerrariumDem(cache_dir=str(tmp_path), zoom=tile[0])
    dem._retry_sleep = 0.0          # keep the offline tests fast
    calls = []

    def fake_get(url, timeout=10.0):
        calls.append(url)
        return payload

    dem._http_get = fake_get
    return dem, calls


def test_terrarium_decode_roundtrip(tmp_path):
    rows = np.arange(256, dtype=float)[:, None]
    cols = np.arange(256, dtype=float)[None, :]
    elev = -1000.0 + 0.25 * (cols + 175.0 * rows)      # exact 0.25 m steps
    payload = _encode_terrarium(elev)
    dem, calls = _terrarium_dem(tmp_path, payload)
    z, x, y = 13, 100, 100
    tile = dem.get_tile(z, x, y)
    assert tile is not None
    assert tile.shape == (256, 256)
    assert tile.dtype == np.float32
    assert np.max(np.abs(tile.astype(float) - elev)) < 0.01
    assert len(calls) == 1
    # cached: a second call must not hit the network again
    again = dem.get_tile(z, x, y)
    assert np.array_equal(tile, again)
    assert len(calls) == 1
    # file was cached on disk
    assert os.path.exists(dem.tile_path(z, x, y))


def test_terrarium_transient_failure_is_retried(tmp_path):
    """A network hiccup must not blacklist a tile for later runs."""
    calls = []

    def flaky(url, timeout=10.0):
        calls.append(url)
        return None                 # e.g. the SSL UNEXPECTED_EOF seen from S3

    dem = terrain.TerrariumDem(cache_dir=str(tmp_path), zoom=13)
    dem._retry_sleep = 0.0
    dem._http_get = flaky
    assert dem.get_tile(13, 1, 1) is None
    first_call_count = len(calls)
    assert first_call_count == 3          # retried inside the call
    # no permanent blank marker: a later instance (or run) retries the URL
    blank = dem.tile_path(13, 1, 1)[:-4] + ".blank"
    assert not os.path.exists(blank)
    dem.get_tile(13, 1, 1)                # same session: cached as unavailable
    assert len(calls) == first_call_count


def test_terrarium_definitive_404_is_cached(tmp_path):
    """HTTP 404 is remembered with a *.blank marker (no endless retries)."""
    calls = []

    def missing(url, timeout=10.0):
        calls.append(url)
        raise LookupError("tile missing (HTTP 404)")

    dem = terrain.TerrariumDem(cache_dir=str(tmp_path), zoom=13)
    dem._retry_sleep = 0.0
    dem._http_get = missing
    assert dem.get_tile(13, 2, 2) is None
    assert len(calls) == 1
    assert os.path.exists(dem.tile_path(13, 2, 2)[:-4] + ".blank")
    dem.get_tile(13, 2, 2)
    assert len(calls) == 1                # blank marker: no new request


def test_terrarium_rejects_garbage_payload(tmp_path):
    dem, calls = _terrarium_dem(tmp_path, payload=b"\x89PNG\r\n\x1a\n" + b"\x00" * 40)
    assert dem.get_tile(13, 1, 1) is None
    assert len(calls) == 3                # short payload -> treated as transient
    with pytest.raises(ValueError):
        terrain._terrarium_decode(np.zeros((4, 4), dtype=np.uint8))
    with pytest.raises(ValueError):
        terrain.TerrariumDem(cache_dir=str(tmp_path), zoom=0)


def test_terrarium_tile_wrap_and_bounds(tmp_path):
    payload = _encode_terrarium(np.full((256, 256), 321.0))
    dem, _calls = _terrarium_dem(tmp_path, payload)
    tile = dem.get_tile(13, 100, 100)
    assert tile is not None
    # x wraps modulo 2**zoom, y is clipped (no wrapped row)
    assert dem.get_tile(13, 100 + 2 ** 13, 100) is not None
    assert dem.get_tile(13, 100, -1) is None
    assert dem.get_tile(13, 100, 2 ** 13) is None


def test_terrarium_elevation_constant_and_ramp(tmp_path):
    z = 13
    x, y = 200, 300
    ramp = np.add.outer(np.arange(256, dtype=float) * 0.25,
                        np.arange(256, dtype=float) * 1.0)    # 0.25*row + col
    payload = _encode_terrarium(ramp)
    dem, _calls = _terrarium_dem(tmp_path, payload, tile=(z, x, y))
    keys = [(z, x, y)]
    # point in the middle of the tile: local pixel (10.5, 20.25)
    gx = x * 256 + 10.5
    gy = y * 256 + 20.25
    lon, lat = terrain.pixel_to_lonlat(gx, gy, z)
    got = dem.elevation(np.array([lat]), np.array([lon]), keys)[0]
    expected = 0.25 * 20.25 + 10.5
    assert got == pytest.approx(expected, abs=0.01)
    # outside the mosaic -> NaN
    lon_far, lat_far = terrain.pixel_to_lonlat(gx + 100_000.0, gy, z)
    assert math.isnan(dem.elevation(np.array([lat_far]), np.array([lon_far]), keys)[0])


def test_terrarium_mosaic_bilinear_across_tile_seam(tmp_path):
    z = 13
    payload_a = _encode_terrarium(np.full((256, 256), 100.0))
    payload_b = _encode_terrarium(np.full((256, 256), 300.0))

    dem = terrain.TerrariumDem(cache_dir=str(tmp_path), zoom=z)
    calls = []

    def fake_get(url, timeout=10.0):
        calls.append(url)
        return payload_a if "/200/" in url else payload_b

    dem._http_get = fake_get
    x, y = 200, 300
    keys = [(z, x, y), (z, x + 1, y)]
    for key in keys:
        dem.get_tile(*key)
    # exactly on the tile boundary: bilinear between last column of tile x and
    # first column of tile x+1
    gx = (x + 1) * 256 - 0.5
    gy = y * 256 + 50.0
    lon, lat = terrain.pixel_to_lonlat(gx, gy, z)
    got = dem.elevation(np.array([lat]), np.array([lon]), keys)[0]
    assert got == pytest.approx(200.0, abs=0.05)


def test_terrarium_mosaic_bilinear_across_dateline(tmp_path):
    """Tiles on both sides of ±180° must form a two-tile-wide mosaic."""
    z = 13
    n = 2 ** z
    payload_a = _encode_terrarium(np.full((256, 256), 100.0))
    payload_b = _encode_terrarium(np.full((256, 256), 300.0))
    dem = terrain.TerrariumDem(cache_dir=str(tmp_path), zoom=z)

    def fake_get(url, timeout=10.0):
        return payload_a if f"/{n - 1}/" in url else payload_b

    dem._http_get = fake_get
    y = 300
    keys = [(z, n - 1, y), (z, 0, y)]
    for key in keys:
        dem.get_tile(*key)
    built = dem._build_mosaic(keys)
    assert built is not None
    mosaic, origin_x, _origin_y = built
    assert mosaic.shape[1] == 2 * 256          # not a 360°-wide mosaic
    # sample half a pixel before the antimeridian -> between both tiles
    gx = n * 256 - 0.5
    gy = y * 256 + 40.0
    lon, lat = terrain.pixel_to_lonlat(gx, gy, z)
    assert lon < -170.0 or lon > 170.0
    got = dem.elevation(np.array([lat]), np.array([lon]), keys)[0]
    assert got == pytest.approx(200.0, abs=0.05)
    assert origin_x > 0.0


def test_terrarium_setup_keys_in_range(tmp_path):
    dem = terrain.TerrariumDem(cache_dir=str(tmp_path), zoom=13)
    dem._retry_sleep = 0.0
    dem._http_get = lambda url, timeout=10.0: None     # offline
    for lat, lon in ((39.9042, 116.4074), (0.0, 179.99), (0.0, -179.99), (84.0, 10.0)):
        keys = dem.setup(lat, lon, 10.0)
        assert keys
        for z, x, y in keys:
            assert z == 13
            assert 0 <= x < 2 ** 13
            assert 0 <= y < 2 ** 13
    # a 10 km disc at z13 must not pull in hundreds of tiles
    assert len(dem.setup(39.9042, 116.4074, 10.0)) < 120
    assert dem.describe().startswith("AWS Terrain Tiles (terrarium) z13")


def test_terrarium_missing_tiles_do_not_saturate_horizon(tmp_path):
    dem = terrain.TerrariumDem(cache_dir=str(tmp_path), zoom=13)
    dem._retry_sleep = 0.0
    dem._http_get = lambda url, timeout=10.0: None
    result = terrain.terrain_horizon(39.9042, 116.4074, radius_km=5.0,
                                     az_step_deg=30.0, dem=dem)
    assert result["horizon_max"] < 0.5
    assert result["ground_m"] == 0.0
    assert "terrarium" in result["dem"]
    assert math.isnan(dem.site_elevation(39.9042, 116.4074,
                                         dem.setup(39.9042, 116.4074, 5.0)))


def test_terrarium_site_elevation_uses_mosaic(tmp_path):
    payload = _encode_terrarium(np.full((256, 256), 640.0))
    dem, _calls = _terrarium_dem(tmp_path, payload)
    keys = [(13, 100, 100)]
    dem.get_tile(*keys[0])
    value = dem.site_elevation(39.9042, 116.4074, keys)
    # not inside tile (100,100) -> NaN; point at the tile centre -> 640 m
    lon, lat = terrain.pixel_to_lonlat(100 * 256 + 128.0, 100 * 256 + 128.0, 13)
    assert dem.site_elevation(lat, lon, keys) == pytest.approx(640.0, abs=0.01)
    assert math.isnan(value)


# ---------------------------------------------------------------------------
# factory, step_m and the horizon plumbing
# ---------------------------------------------------------------------------

def test_make_dem_factory(tmp_path):
    skadi = terrain.make_dem("skadi", data_dir=str(tmp_path))
    assert isinstance(skadi, terrain.DemTiles)
    assert skadi.cache_dir == str(tmp_path / "dem")
    assert "SRTM" in skadi.describe()

    terr = terrain.make_dem("terrarium", data_dir=str(tmp_path), zoom=12)
    assert isinstance(terr, terrain.TerrariumDem)
    assert terr.cache_dir == str(tmp_path / "dem_terrarium")
    assert terr.zoom == 12
    assert "z12" in terr.describe()

    assert isinstance(terrain.make_dem("AWS", data_dir=str(tmp_path)),
                      terrain.TerrariumDem)
    with pytest.raises(ValueError):
        terrain.make_dem("google-earth", data_dir=str(tmp_path))


class _SlopeDem:
    """Synthetic DEM: height grows linearly with distance from the site."""

    def __init__(self, lat0, lon0, slope=0.12):
        self.lat0 = lat0
        self.lon0 = lon0
        self.slope = slope

    def setup(self, lat, lon, radius_km):
        return [(0, 0)]

    def get_tile(self, la, lo):
        return object()

    def elevation(self, lats, lons, keys):
        lats = np.asarray(lats, dtype=float)
        lons = np.asarray(lons, dtype=float)
        dy_km = (lats - self.lat0) * 111.0
        dx_km = (lons - self.lon0) * 111.0 * math.cos(math.radians(self.lat0))
        return np.asarray(np.hypot(dx_km, dy_km) * 1000.0 * self.slope, dtype=float)

    def site_elevation(self, lat, lon, keys):
        return 0.0

    def describe(self):
        return "slope DEM"


def test_step_m_changes_sampling_but_not_the_result_much():
    coarse = terrain.terrain_horizon(10.0, 20.0, radius_km=20.0, az_step_deg=10.0,
                                     dem=_SlopeDem(10.0, 20.0), step_m=90.0)
    fine = terrain.terrain_horizon(10.0, 20.0, radius_km=20.0, az_step_deg=10.0,
                                   dem=_SlopeDem(10.0, 20.0), step_m=45.0)
    assert len(coarse["alt"]) == len(fine["alt"])
    delta = np.abs(coarse["alt"] - fine["alt"])
    assert delta.max() < 0.2
    # the coarse run samples half as many distances
    assert coarse["az"].shape == fine["az"].shape


def test_horizon_uses_site_elevation_and_reports_dem(tmp_path, monkeypatch):
    class _SiteDem(_FlatDem):
        def site_elevation(self, lat, lon, keys):
            return 53.0

    result = terrain.terrain_horizon(39.9, 116.4, radius_km=2.0, az_step_deg=30.0,
                                     dem=_SiteDem())
    assert result["ground_m"] == 53.0
    assert result["dem"] == "fake flat DEM"
    assert result["horizon_max"] == pytest.approx(terrain.dip_angle_deg(53.0), abs=1e-9)
