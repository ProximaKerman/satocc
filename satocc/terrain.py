# -*- coding: utf-8 -*-
"""Terrain horizons from public DEMs.

A satellite pass is only *visible* if the satellite is above the local terrain.
For a mountain site that can hide tens of degrees of the sky, so ``satocc``
samples the DEM along every azimuth and derives a terrain-horizon mask that is
drawn on the sky chart and used to judge the visibility of a pass.

Two DEM sources are supported (``make_dem(source=...)``):

* ``"skadi"`` (default) — SRTM 1-arc-second ``.hgt.gz`` tiles from the Mapzen
  "skadi" mirror, ``https://s3.amazonaws.com/elevation-tiles-prod/skadi/``
  (1°×1° big-endian int16, 3601×3601 samples, void = -32768).  Cached under
  ``data/dem/``; a site usually needs one or two tiles (≈6 MB each).
* ``"terrarium"`` — AWS Terrain Tiles (Mapzen "terrarium") 256×256 RGB PNG
  tiles, ``https://s3.amazonaws.com/elevation-tiles-prod/terrarium/{z}/{x}/{y}.png``
  (elevation = R·256 + G + B/256 − 32768 m; global coverage, ~19 m/px at zoom
  13 on the equator, underlying data 3DEP 10 m in the US and mostly SRTM 30 m
  elsewhere).  Cached under ``data/dem_terrarium/``.

Both classes expose the same small protocol used by :func:`terrain_horizon`:
``setup(lat, lon, radius_km) -> keys``, ``elevation(lats, lons, keys)`` (NaN
where data is missing), ``site_elevation(lat, lon, keys)`` and ``describe()``.
"""
from __future__ import annotations

import gzip
import math
import os
import time
import urllib.error
import urllib.request

import numpy as np

SKADI_URL = "https://s3.amazonaws.com/elevation-tiles-prod/skadi/{lat_dir}/{name}.hgt.gz"
TERRARIUM_URL = "https://s3.amazonaws.com/elevation-tiles-prod/terrarium/{z}/{x}/{y}.png"
EARTH_R = 6371000.0
#: standard atmospheric refraction coefficient for horizon work
REFRACTION_K = 0.13
SIZE = 3601               # samples per degree tile
SPACING = 1.0 / 3600.0    # degrees between samples
VOID = -32768

#: terrarium PNG edge length in pixels
TILE_SIZE = 256
#: terrarium tiles are stored as R*256 + G + B/256 - 32768 metres
TERRARIUM_OFFSET_M = 32768.0
#: web-mercator metres per pixel on the equator at zoom 0 (2πR / 256)
_M_PER_PX_Z0 = 2.0 * math.pi * 6378137.0 / TILE_SIZE
#: anything below this is ocean bathymetry, not land (lowest land ≈ −430 m)
OCEAN_BELOW_M = -900.0
#: mercator latitude limit
MERCATOR_LAT = 85.05112878


def _norm_lon_floor(lon_floor: int) -> int:
    """Wrap a whole-degree longitude into the SRTM tiling range [-180, 179]."""
    return ((int(lon_floor) + 180) % 360) - 180


def _lat_label(lat_floor: int) -> str:
    lat_floor = max(-90, min(89, int(lat_floor)))
    return f"{'N' if lat_floor >= 0 else 'S'}{abs(lat_floor):02d}"


def _lon_label(lon_floor: int) -> str:
    lon_floor = _norm_lon_floor(lon_floor)
    return f"{'E' if lon_floor >= 0 else 'W'}{abs(lon_floor):03d}"


# ---------------------------------------------------------------------------
# web-mercator pixel helpers (used by the terrarium source)
# ---------------------------------------------------------------------------

def metres_per_pixel(zoom: int, lat_deg: float = 0.0) -> float:
    """Ground size of one web-mercator pixel [m] at ``lat_deg`` and ``zoom``."""
    return _M_PER_PX_Z0 * math.cos(math.radians(min(abs(lat_deg), MERCATOR_LAT))) \
        / float(2 ** int(zoom))


def lonlat_to_pixel(lat, lon, zoom: int):
    """World pixel coordinates (x right, y down) of ``lat``/``lon`` at ``zoom``.

    Scalars come back as floats, arrays as numpy arrays.  Latitudes are clamped
    to the web-mercator limit (±85.0511°), which is where the tile pyramid ends.
    """
    lat = np.asarray(lat, dtype=float)
    lon = np.asarray(lon, dtype=float)
    world = float(TILE_SIZE * (2 ** int(zoom)))
    x = (lon + 180.0) / 360.0 * world
    phi = np.radians(np.clip(lat, -MERCATOR_LAT, MERCATOR_LAT))
    y = (1.0 - np.log(np.tan(phi) + 1.0 / np.cos(phi)) / math.pi) / 2.0 * world
    if x.ndim == 0 and y.ndim == 0:
        return float(x), float(y)
    return x, y


def pixel_to_lonlat(px, py, zoom: int):
    """Inverse of :func:`lonlat_to_pixel` (longitude outside ±180 is not wrapped)."""
    px = np.asarray(px, dtype=float)
    py = np.asarray(py, dtype=float)
    world = float(TILE_SIZE * (2 ** int(zoom)))
    lon = px / world * 360.0 - 180.0
    n = math.pi - 2.0 * math.pi * py / world
    lat = np.degrees(np.arctan(np.sinh(n)))
    if lon.ndim == 0 and lat.ndim == 0:
        return float(lon), float(lat)
    return lon, lat


def _terrarium_decode(rgb: np.ndarray) -> np.ndarray:
    """Decode a 256×256 RGB terrarium tile into elevation [m]."""
    if rgb.ndim == 2:      # palette / greyscale PNG: no elevation information
        raise ValueError("terrarium tile is not RGB")
    r = rgb[..., 0].astype(np.float64)
    g = rgb[..., 1].astype(np.float64)
    b = rgb[..., 2].astype(np.float64)
    return (r * 256.0 + g + b / 256.0 - TERRARIUM_OFFSET_M).astype(np.float32)


# ---------------------------------------------------------------------------
# SRTM 1" tiles (default source)
# ---------------------------------------------------------------------------

class DemTiles:
    """Lazy cache of SRTM 1° tiles with bilinear elevation lookup."""

    source = "skadi"

    def __init__(self, cache_dir: str = "data/dem", verbose: bool = False):
        self.cache_dir = os.path.abspath(os.fspath(cache_dir))
        os.makedirs(self.cache_dir, exist_ok=True)
        self.verbose = verbose
        self._tiles: dict[tuple[int, int], np.ndarray | None] = {}

    def describe(self) -> str:
        return "SRTM 1″ (skadi), 30 m"

    def tile_path(self, lat_floor: int, lon_floor: int) -> str:
        lat_floor = max(-90, min(89, int(lat_floor)))
        lon_floor = _norm_lon_floor(lon_floor)
        name = _lat_label(lat_floor) + _lon_label(lon_floor)
        return os.path.join(self.cache_dir, _lat_label(lat_floor), name + ".hgt.gz")

    def tile_url(self, lat_floor: int, lon_floor: int) -> str:
        lat_floor = max(-90, min(89, int(lat_floor)))
        lon_floor = _norm_lon_floor(lon_floor)
        name = _lat_label(lat_floor) + _lon_label(lon_floor)
        return SKADI_URL.format(lat_dir=_lat_label(lat_floor), name=name)

    def required_keys(self, lat: float, lon: float, radius_km: float) -> list[tuple[int, int]]:
        """1° tile keys needed for a disc, WITHOUT downloading anything."""
        dlat = radius_km / 111.0
        dlon = radius_km / max(60.0, 111.0 * abs(math.cos(math.radians(lat))))
        lat0 = max(-90, int(math.floor(lat - dlat)))
        lat1 = min(89, int(math.floor(lat + dlat)))
        lon0 = int(math.floor(lon - dlon))
        lon1 = int(math.floor(lon + dlon))
        keys = [(la, _norm_lon_floor(lo)) for la in range(lat0, lat1 + 1)
                for lo in range(lon0, lon1 + 1)]
        return list(dict.fromkeys(keys))

    def missing_tiles(self, keys) -> list[tuple[int, int]]:
        """Tile keys that are not on disk yet (cheap os.path.exists check)."""
        return [key for key in keys
                if not os.path.exists(self.tile_path(*key))]

    def get_tile(self, lat_floor: int, lon_floor: int) -> np.ndarray | None:
        lat_floor = max(-90, min(89, int(lat_floor)))
        lon_floor = _norm_lon_floor(lon_floor)
        key = (lat_floor, lon_floor)
        if key in self._tiles:
            return self._tiles[key]
        path = self.tile_path(lat_floor, lon_floor)
        if not os.path.exists(path):
            url = self.tile_url(lat_floor, lon_floor)
            try:
                os.makedirs(os.path.dirname(path), exist_ok=True)
                request = urllib.request.Request(url, headers={"User-Agent": "satocc/0.2 terrain"})
                with urllib.request.urlopen(request, timeout=120) as response:
                    data = response.read()
                with open(path, "wb") as fh:
                    fh.write(data)
                if self.verbose:
                    print(f"[dem] downloaded {url} ({len(data)} bytes)")
            except Exception as exc:
                if self.verbose:
                    print(f"[dem] could not download {url}: {exc}")
                self._tiles[key] = None
                return None
        try:
            with gzip.open(path, "rb") as fh:
                raw = fh.read()
            dem = np.frombuffer(raw, dtype=">i2").astype(np.float32).reshape(SIZE, SIZE)
            dem[dem <= VOID + 1] = np.nan
            self._tiles[key] = dem
            return dem
        except Exception as exc:  # corrupt cache: remove and retry next time
            if self.verbose:
                print(f"[dem] could not decode {path}: {exc}")
            try:
                os.remove(path)
            except OSError:
                pass
            self._tiles[key] = None
            return None

    def setup(self, lat: float, lon: float, radius_km: float) -> list[tuple[int, int]]:
        """Fetch all 1° tiles overlapping the search disc; return the tile keys."""
        keys = self.required_keys(lat, lon, radius_km)
        for key in keys:
            self.get_tile(*key)
        return keys

    def elevation(self, lats, lons, keys):
        """Bilinear elevation [m] for arrays of latitudes/longitudes.

        Values are NaN where the tile is unavailable or the pixel is a SRTM void,
        so callers can tell "unknown" from a genuine sea-level zero.
        """
        lats = np.asarray(lats, dtype=float)
        lons = np.asarray(lons, dtype=float)
        lons = ((lons + 180.0) % 360.0) - 180.0     # wrap into [-180, 180)
        out = np.full(lats.shape, np.nan, dtype=np.float64)
        for la in sorted({int(math.floor(v)) for v in lats.ravel()}):
            for lo in sorted({int(math.floor(v)) for v in lons.ravel()}):
                key = (max(-90, min(89, la)), _norm_lon_floor(lo))
                if key not in keys:
                    continue
                tile = self.get_tile(*key)
                if tile is None:
                    continue
                la_used, lo_used = key
                mask = (np.floor(lats) == la) & (np.floor(lons) == lo)
                if not mask.any():
                    continue
                row = np.clip((la_used + 1.0 - lats[mask]) / SPACING, 0.0, SIZE - 1.0)
                col = np.clip((lons[mask] - lo_used) / SPACING, 0.0, SIZE - 1.0)
                r0 = row.astype(int)
                c0 = col.astype(int)
                r1 = np.minimum(r0 + 1, SIZE - 1)
                c1 = np.minimum(c0 + 1, SIZE - 1)
                fr = row - r0
                fc = col - c0
                v00 = tile[r0, c0]
                v01 = tile[r0, c1]
                v10 = tile[r1, c0]
                v11 = tile[r1, c1]
                value = ((v00 * (1 - fc) + v01 * fc) * (1 - fr)
                         + (v10 * (1 - fc) + v11 * fc) * fr)
                out[mask] = value
        return out

    def site_elevation(self, lat: float, lon: float, keys) -> float:
        """Elevation at one point [m]; NaN when the 1° tile is unavailable.

        Pure-bathymetry tiles (open ocean) decode to a few thousand metres below
        sea level; those are reported as 0 m (sea level).
        """
        key = (max(-90, min(89, int(math.floor(lat)))),
               _norm_lon_floor(int(math.floor(lon))))
        keyset = keys if isinstance(keys, (set, frozenset)) else set(keys)
        if key not in keyset or self.get_tile(*key) is None:
            return float("nan")
        value = float(self.elevation(np.array([lat]), np.array([lon]), {key})[0])
        if not np.isfinite(value):
            return float("nan")
        if value < OCEAN_BELOW_M:
            return 0.0
        return value


# ---------------------------------------------------------------------------
# AWS Terrain Tiles / Mapzen "terrarium" (optional, finer, public S3)
# ---------------------------------------------------------------------------

class TerrariumDem:
    """AWS Terrain Tiles (Mapzen terrarium) DEM source.

    Tiles are 256×256 RGB PNGs covering the whole world (no API key, public S3):
    ``elevation = R*256 + G + B/256 − 32768`` metres.  ``zoom`` 13 gives about
    19 m/px on the equator (≈15 m/px at 40° latitude) and 14 about twice as
    fine.  The underlying data is 3DEP 10 m over the USA and mostly SRTM 30 m
    elsewhere, so it is not uniformly more accurate than ``DemTiles`` — but it
    is globally available, needs no huge single tiles and can be finer.

    ``elevation()`` assembles the cached tiles into one mosaic (float32) and
    interpolates bilinearly, so tile seams are invisible.
    """

    source = "terrarium"

    def __init__(self, cache_dir: str = "data/dem_terrarium", zoom: int = 13,
                 verbose: bool = False):
        zoom = int(zoom)
        if not 1 <= zoom <= 17:
            raise ValueError(f"terrarium zoom must be within 1…17, got {zoom}")
        self.zoom = zoom
        self.cache_dir = os.path.abspath(os.fspath(cache_dir))
        os.makedirs(self.cache_dir, exist_ok=True)
        self.verbose = verbose
        self._tiles: dict[tuple[int, int, int], np.ndarray | None] = {}
        self._mosaic: tuple[np.ndarray, float, float] | None = None
        self._mosaic_key: tuple | None = None
        #: back-off between download attempts [s] (tests set this to 0)
        self._retry_sleep = 0.15

    # -- inventory ---------------------------------------------------------
    def describe(self) -> str:
        return (f"AWS Terrain Tiles (terrarium) z{self.zoom} ≈ "
                f"{metres_per_pixel(self.zoom):.0f} m/px @equator")

    def tile_path(self, z: int, x: int, y: int) -> str:
        return os.path.join(self.cache_dir, str(int(z)), f"{int(x)}_{int(y)}.png")

    def tile_url(self, z: int, x: int, y: int) -> str:
        return TERRARIUM_URL.format(z=int(z), x=int(x), y=int(y))

    @staticmethod
    def _http_get(url: str, timeout: float = 10.0) -> bytes | None:
        """Download one URL.

        Returns the payload bytes, or None on a transient failure (timeouts,
        SSL resets, ...).  A definitive "this tile does not exist" answer
        (HTTP 403/404/410) is raised as ``LookupError`` so the caller can cache
        that fact without blacklisting tiles over transient network errors.
        """
        try:
            request = urllib.request.Request(
                url, headers={"User-Agent": "satocc/0.4 terrain (terrarium)"})
            with urllib.request.urlopen(request, timeout=timeout) as response:
                return response.read()
        except urllib.error.HTTPError as exc:
            if exc.code in (403, 404, 410):
                raise LookupError(f"tile missing (HTTP {exc.code}): {url}") from None
            return None
        except Exception:
            return None

    @staticmethod
    def _decode_png(payload: bytes) -> np.ndarray | None:
        try:
            import io

            from PIL import Image

            with Image.open(io.BytesIO(payload)) as image:
                rgb = np.asarray(image.convert("RGB"), dtype=np.uint8)
            if rgb.shape[:2] != (TILE_SIZE, TILE_SIZE):
                return None
            return _terrarium_decode(rgb)
        except Exception:
            return None

    # -- tiles -------------------------------------------------------------
    def get_tile(self, z: int, x: int, y: int) -> np.ndarray | None:
        """Elevation [m] of one 256×256 tile, or None when unavailable."""
        z = int(z)
        if z < 1:
            return None
        n = 2 ** z
        y = int(y)
        if not (0 <= y < n):
            return None
        x = int(x) % n
        key = (z, x, y)
        if key in self._tiles:
            return self._tiles[key]
        path = self.tile_path(z, x, y)
        blank_marker = path[:-4] + ".blank"
        if os.path.exists(path):
            try:
                with open(path, "rb") as fh:
                    payload = fh.read()
                array = self._decode_png(payload)
            except OSError:
                array = None
            if array is not None:
                self._tiles[key] = array
                return array
            try:          # corrupt cache: drop it and try the network once
                os.remove(path)
            except OSError:
                pass
        if os.path.exists(blank_marker):
            self._tiles[key] = None
            return None
        url = self.tile_url(z, x, y)
        payload = None
        definitive = False
        for attempt in range(3):
            try:
                payload = self._http_get(url)
            except LookupError:
                # the server says this tile does not exist: cache that fact
                definitive = True
                payload = None
                break
            if payload and len(payload) > 64:
                break
            payload = None
            if attempt < 2:
                time.sleep(self._retry_sleep * (attempt + 1))
        array = self._decode_png(payload) if payload is not None else None
        if array is None:
            if definitive:
                # only a definitive 404/403/410 is remembered permanently; a
                # transient SSL/network failure must be retried on the next run
                # (the S3 endpoint does drop connections now and then)
                try:
                    os.makedirs(os.path.dirname(blank_marker), exist_ok=True)
                    with open(blank_marker, "w", encoding="ascii") as fh:
                        fh.write("unavailable\n")
                except OSError:
                    pass
            elif self.verbose:
                print(f"[dem] transient failure for {url}; will retry next run")
            self._tiles[key] = None
            return None
        os.makedirs(os.path.dirname(path), exist_ok=True)
        tmp = path + ".part"
        try:
            with open(tmp, "wb") as fh:
                fh.write(payload)
            os.replace(tmp, path)
        except OSError:
            try:
                os.remove(tmp)
            except OSError:
                pass
            self._tiles[key] = array
            return array
        if self.verbose:
            print(f"[dem] downloaded {self.tile_url(z, x, y)} ({len(payload)} bytes)")
        self._tiles[key] = array
        return array

    def setup(self, lat: float, lon: float, radius_km: float) -> list[tuple[int, int, int]]:
        """Download/read every tile that can touch the sampling disc."""
        from concurrent.futures import ThreadPoolExecutor

        zoom = self.zoom
        n = 2 ** zoom
        lat = float(np.clip(lat, -MERCATOR_LAT, MERCATOR_LAT))
        dlat = radius_km / 111.0 + 0.02
        dlon = radius_km / max(60.0, 111.0 * abs(math.cos(math.radians(lat)))) + 0.02
        bottom = max(-MERCATOR_LAT, lat - dlat)
        top = min(MERCATOR_LAT, lat + dlat)
        left = lon - dlon
        right = lon + dlon
        px0 = float(lonlat_to_pixel(lat, left, zoom)[0])
        px1 = float(lonlat_to_pixel(lat, right, zoom)[0])
        py0 = float(lonlat_to_pixel(top, lon, zoom)[1])
        py1 = float(lonlat_to_pixel(bottom, lon, zoom)[1])
        # one tile of padding so every bilinear corner exists inside the mosaic
        tx0 = int(math.floor(px0 / TILE_SIZE)) - 1
        tx1 = int(math.floor(px1 / TILE_SIZE)) + 1
        ty0 = max(0, int(math.floor(py0 / TILE_SIZE)) - 1)
        ty1 = min(n - 1, int(math.floor(py1 / TILE_SIZE)) + 1)
        tile_km = TILE_SIZE * metres_per_pixel(zoom, lat) / 1000.0
        keep_km = radius_km + 0.75 * math.sqrt(2.0) * tile_km
        keys: list[tuple[int, int, int]] = []
        seen = set()
        for ty in range(ty0, ty1 + 1):
            for tx in range(tx0, tx1 + 1):
                centre_lon, centre_lat = pixel_to_lonlat(
                    (tx + 0.5) * TILE_SIZE, (ty + 0.5) * TILE_SIZE, zoom)
                dlon_deg = ((centre_lon - lon + 180.0) % 360.0) - 180.0
                dy_km = (centre_lat - lat) * 111.0
                dx_km = dlon_deg * 111.0 * math.cos(math.radians(lat))
                if math.hypot(dx_km, dy_km) > keep_km:
                    continue
                key = (zoom, tx % n, ty)
                if key in seen:
                    continue
                seen.add(key)
                keys.append(key)
        keys.sort(key=lambda k: (k[2], k[1]))
        with ThreadPoolExecutor(max_workers=4) as pool:
            list(pool.map(lambda k: self.get_tile(*k), keys))
        if self.verbose:
            print(f"[dem] terrarium z{zoom}: {len(keys)} tile(s) around "
                  f"{lat:.4f},{lon:.4f}")
        return keys

    # -- interpolation -----------------------------------------------------
    def _build_mosaic(self, keys) -> tuple[np.ndarray, float, float] | None:
        """Assemble the cached tiles into one mosaic (float32, NaN where missing)."""
        zoom = self.zoom
        tiles = [tuple(int(v) for v in k) for k in keys if int(k[0]) == zoom]
        if not tiles:
            return None
        n = 2 ** zoom
        # tile indices are stored modulo 2**zoom, so first re-anchor them on a
        # signed offset around one of the tiles (this keeps a dateline-crossing
        # site from producing a 360°-wide mosaic)
        base = tiles[0][1]
        rel = {k: ((k[1] - base + n // 2) % n) - n // 2 for k in tiles}
        x_start = min(rel.values())
        x_end = max(rel.values())
        y_start = min(k[2] for k in tiles)
        y_end = max(k[2] for k in tiles)
        cache_key = (zoom, base, x_start, y_start, x_end - x_start + 1, y_end - y_start + 1)
        if self._mosaic is not None and self._mosaic_key == cache_key:
            return self._mosaic
        width = (x_end - x_start + 1) * TILE_SIZE
        height = (y_end - y_start + 1) * TILE_SIZE
        mosaic = np.full((height, width), np.nan, dtype=np.float32)
        filled = 0
        for key in tiles:
            tile = self.get_tile(*key)
            if tile is None:
                continue
            col = (rel[key] - x_start) * TILE_SIZE
            row = (key[2] - y_start) * TILE_SIZE
            mosaic[row:row + TILE_SIZE, col:col + TILE_SIZE] = tile
            filled += 1
        if filled == 0:
            return None
        origin_x = (base + x_start) * TILE_SIZE      # world pixel of mosaic (0,0)
        origin_y = y_start * TILE_SIZE
        self._mosaic = (mosaic, float(origin_x), float(origin_y))
        self._mosaic_key = cache_key
        return self._mosaic

    def elevation(self, lats, lons, keys):
        """Bilinear elevation [m] for arrays of latitudes/longitudes.

        Values are NaN where no tile is available (or outside the tiled area).
        """
        lats = np.asarray(lats, dtype=float)
        lons = np.asarray(lons, dtype=float)
        out = np.full(lats.shape, np.nan, dtype=np.float64)
        if lats.size == 0:
            return out
        built = self._build_mosaic(keys)
        if built is None:
            return out
        mosaic, origin_x, origin_y = built
        height, width = mosaic.shape
        zoom = self.zoom
        gx, gy = lonlat_to_pixel(lats, lons, zoom)
        world = float(TILE_SIZE * (2 ** zoom))
        # bring the sample into the mosaic frame (the mosaic may straddle ±180°)
        dx = gx - origin_x
        dx = ((dx + world / 2.0) % world) - world / 2.0
        dy = np.asarray(gy, dtype=float) - origin_y
        valid = np.isfinite(dx) & np.isfinite(dy)
        x0 = np.floor(dx)
        y0 = np.floor(dy)
        valid &= (x0 >= 0.0) & (y0 >= 0.0) & (x0 + 1.0 < width) & (y0 + 1.0 < height)
        if not valid.any():
            return out
        xi = np.clip(x0.astype(np.int64), 0, width - 2)
        yi = np.clip(y0.astype(np.int64), 0, height - 2)
        xs = xi[valid]
        ys = yi[valid]
        fx = dx[valid] - xs
        fy = dy[valid] - ys
        v00 = mosaic[ys, xs]
        v01 = mosaic[ys, xs + 1]
        v10 = mosaic[ys + 1, xs]
        v11 = mosaic[ys + 1, xs + 1]
        values = ((v00 * (1.0 - fx) + v01 * fx) * (1.0 - fy)
                  + (v10 * (1.0 - fx) + v11 * fx) * fy)
        out[valid] = values
        return out

    def site_elevation(self, lat: float, lon: float, keys) -> float:
        """Elevation at one point [m]; NaN when the tile is unavailable."""
        value = float(self.elevation(np.array([lat]), np.array([lon]), keys)[0])
        if not np.isfinite(value):
            return float("nan")
        if value < OCEAN_BELOW_M:
            return 0.0
        return value


# ---------------------------------------------------------------------------
# factory
# ---------------------------------------------------------------------------

def make_dem(source: str = "skadi", data_dir: str = "data", zoom: int = 13,
             verbose: bool = False):
    """Create a DEM source object (``"skadi"`` default, or ``"terrarium"``).

    ``data_dir`` is the project data directory; tiles go to ``data_dir/dem``
    (skadi) or ``data_dir/dem_terrarium`` (terrarium).  ``zoom`` only applies to
    the terrarium source (13 ≈ 19 m/px on the equator; 12 halves the tile count).
    """
    root = os.path.abspath(os.fspath(data_dir))
    source = str(source).strip().lower()
    if source in ("skadi", "srtm", "srtm1", "srtm-1"):
        return DemTiles(cache_dir=os.path.join(root, "dem"), verbose=verbose)
    if source in ("terrarium", "aws", "mapzen"):
        return TerrariumDem(cache_dir=os.path.join(root, "dem_terrarium"),
                            zoom=zoom, verbose=verbose)
    raise ValueError(f"unknown DEM source {source!r}; choose 'skadi' or 'terrarium'")


# ---------------------------------------------------------------------------
# horizon modelling
# ---------------------------------------------------------------------------

def _forward(lat_deg, lon_deg, azimuth_deg, distance_km):
    """Spherical direct geodesic, vectorised over arrays."""
    lat1 = np.radians(lat_deg)
    lon1 = np.radians(lon_deg)
    az = np.radians(azimuth_deg)
    dr = np.asarray(distance_km, dtype=float) * 1000.0 / EARTH_R
    sin_lat2 = np.sin(lat1) * np.cos(dr) + np.cos(lat1) * np.sin(dr) * np.cos(az)
    lat2 = np.arcsin(np.clip(sin_lat2, -1.0, 1.0))
    lon2 = lon1 + np.arctan2(np.sin(az) * np.sin(dr) * np.cos(lat1),
                             np.cos(dr) - np.sin(lat1) * sin_lat2)
    return np.degrees(lat2), np.degrees((lon2 + np.pi) % (2 * np.pi) - np.pi)


def dip_angle_deg(height_m: float) -> float:
    """Apparent dip of the sea horizon for an eye at ``height_m`` (refracted)."""
    height_m = max(0.0, float(height_m))
    return -math.degrees(math.sqrt(max(0.0, 2.0 * height_m * (1.0 - REFRACTION_K) / EARTH_R)))


def terrain_horizon(lat: float, lon: float, elevation_m: float | None = None,
                    radius_km: float = 30.0, az_step_deg: float = 1.0,
                    dem: DemTiles | TerrariumDem | None = None,
                    step_m: float = 45.0) -> dict:
    """Terrain horizon mask for one site.

    Returns a dict with ``az`` [deg 0..360], ``alt`` [deg] arrays (altitude of the
    terrain skyline in every direction), the ground elevation actually used, the
    list of DEM tiles consulted and a ``dem`` description string.  If the DEM is
    unavailable the mask degrades to the sea-horizon dip, which is a safe
    (permissive) fallback.
    """
    az_step_deg = float(max(0.25, az_step_deg))
    step_m = float(max(1.0, step_m))
    az = np.arange(0.0, 360.0, az_step_deg)
    n = len(az)
    distances = np.arange(step_m, radius_km * 1000.0 + step_m, step_m)
    lats = np.empty((n, len(distances)))
    lons = np.empty_like(lats)
    for i, a in enumerate(az):
        lats[i], lons[i] = _forward(lat, lon, a, distances / 1000.0)

    dem_used = []
    dem_desc = ""
    ground = float(elevation_m) if elevation_m is not None else float("nan")
    try:
        import warnings

        if dem is None:
            dem = make_dem("skadi")
        describe = getattr(dem, "describe", None)
        dem_desc = describe() if callable(describe) else type(dem).__name__
        keys = dem.setup(lat, lon, radius_km)
        dem_used = keys
        heights = dem.elevation(lats.ravel(), lons.ravel(), keys).reshape(n, len(distances))
        # Mapzen's mirror also serves pure-bathymetry tiles for open-ocean 1°
        # cells (values of a few thousand metres below sea level).  The lowest
        # real land on Earth is about -430 m, so anything below -900 m is ocean
        # and must be treated as sea level rather than as a valley.
        heights = np.where(heights < OCEAN_BELOW_M, 0.0, heights)
        if elevation_m is None:
            site_fn = getattr(dem, "site_elevation", None)
            if callable(site_fn):
                ground = float(site_fn(lat, lon, keys))
            if not np.isfinite(ground) or ground < OCEAN_BELOW_M:
                # the site's own data is missing: estimate the local datum from
                # the samples that do exist, otherwise a 0 m datum would make
                # every ridge look like an 89° wall
                valid = heights[np.isfinite(heights)]
                ground = float(np.median(valid)) if valid.size else 0.0
            if ground < OCEAN_BELOW_M:
                ground = 0.0
        drop = (1.0 - REFRACTION_K) * distances ** 2 / (2.0 * EARTH_R)
        elevation_angle = np.degrees(np.arctan2(heights - ground - drop, distances))
        with warnings.catch_warnings():     # all-NaN azimuths are handled below
            warnings.simplefilter("ignore", RuntimeWarning)
            horizon = np.nanmax(elevation_angle, axis=1)
    except (OSError, ValueError, KeyError, IndexError, TypeError):
        horizon = np.full(n, dip_angle_deg(ground if np.isfinite(ground) else 0.0))
    if not np.isfinite(ground):
        ground = 0.0
    horizon = np.where(np.isfinite(horizon), horizon, dip_angle_deg(ground))
    horizon = np.maximum(horizon, dip_angle_deg(ground))
    alt = np.clip(horizon, -1.0, 89.0)
    return {"az": az, "alt": alt, "ground_m": ground, "tiles": dem_used,
            "radius_km": radius_km, "dem": dem_desc,
            "horizon_max": float(np.max(alt)), "horizon_median": float(np.median(alt))}


if __name__ == "__main__":  # pragma: no cover - manual smoke test
    import sys

    lat = float(sys.argv[1]) if len(sys.argv) > 1 else 39.9042
    lon = float(sys.argv[2]) if len(sys.argv) > 2 else 116.4074
    source = sys.argv[3] if len(sys.argv) > 3 else "skadi"
    result = terrain_horizon(lat, lon, dem=make_dem(source, verbose=True))
    print(f"site ({lat}, {lon}): {result['dem']}, ground {result['ground_m']:.0f} m, "
          f"horizon max {result['horizon_max']:.2f} deg, median {result['horizon_median']:.2f} deg")
    for a in range(0, 360, 30):
        i = int(a / (result["az"][1] - result["az"][0]))
        print(f"  az {a:3d}: {result['alt'][min(i, len(result['alt']) - 1)]:6.2f}")
