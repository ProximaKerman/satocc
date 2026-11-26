# -*- coding: utf-8 -*-
"""Site insets for the panorama sky charts.

Two variants share the same 10 km ground window, site star, 10 km ring, scale
bar and ground-aspect logic:

* :func:`draw_elevation_map` — a terrain-only relief map built from DEM
  elevation (hillshaded hypsometric tint + a few contours); no map tiles, roads,
  place names or OSM background.  This is the normal panorama inset.
* :func:`draw_site_map` — the original OpenTopoMap inset, used as the fallback
  when no usable DEM is available.

OpenTopoMap tiles come from the public service (© OpenStreetMap contributors,
SRTM — © OpenTopoMap, CC-BY-SA) and are cached under ``data/tiles``.  Longitude
is always scaled by ``cos(lat)`` so the 10 km ring is a circle, not an ellipse.

``build_web_mosaic`` adds the optional online basemaps of the local band map:
Esri World Imagery satellite tiles and OpenStreetMap road tiles, cached under
``data/tiles_web`` (offline runs only read that cache).
"""
from __future__ import annotations

import math
import os
import time
import urllib.request

import numpy as np

TILE_URLS = ["https://tile.opentopomap.org/{z}/{x}/{y}.png",
             "https://tile.openstreetmap.org/{z}/{x}/{y}.png"]
TILE_SIZE = 256
KM_PER_DEG_LAT = 110.574
KM_PER_DEG_LON = 111.320


def _lon2tile(lon: float, z: int) -> float:
    return (lon + 180.0) / 360.0 * (2 ** z)


def _lat2tile(lat: float, z: int) -> float:
    lat = max(min(lat, 85.05112878), -85.05112878)
    rad = math.radians(lat)
    return (1.0 - math.log(math.tan(rad) + 1.0 / math.cos(rad)) / math.pi) / 2.0 * (2 ** z)


def _tile2lon(x: float, z: int) -> float:
    return x / (2 ** z) * 360.0 - 180.0


def _tile2lat(y: float, z: int) -> float:
    n = math.pi - 2.0 * math.pi * y / (2 ** z)
    return math.degrees(math.atan(math.sinh(n)))


def _decode_tile_payload(payload: bytes) -> np.ndarray | None:
    try:
        import io

        from PIL import Image

        with Image.open(io.BytesIO(payload)) as image:
            return np.asarray(image.convert("RGB"), dtype=float) / 255.0
    except Exception:
        return None


def _is_blank_tile(array: np.ndarray) -> bool:
    """True for the "no coverage" placeholders the tile servers return.

    OpenTopoMap answers open-ocean/out-of-coverage requests with a 256×256
    single-colour PNG (about 100 bytes); OSM sometimes answers a plain white
    tile.  Neither is usable as map content.
    """
    if array.size == 0:
        return True
    return float(array.std()) < 0.006


def _fetch_tile(z: int, x: int, y: int, cache_dir: str) -> np.ndarray | None:
    """Fetch (or read from cache) one tile; returns float RGB in 0…1."""
    path = os.path.join(cache_dir, f"{z}_{x}_{y}.png")
    blank_marker = path[:-4] + ".blank"
    if os.path.exists(path):
        try:
            from PIL import Image

            with Image.open(path) as image:
                array = np.asarray(image.convert("RGB"), dtype=float) / 255.0
            return None if _is_blank_tile(array) else array
        except Exception:
            try:
                os.remove(path)
            except OSError:
                pass
            return None
    if os.path.exists(blank_marker):
        return None
    saw_blank = False
    for attempt in range(2):
        for template in TILE_URLS:
            url = template.format(z=z, x=x, y=y)
            try:
                request = urllib.request.Request(
                    url, headers={"User-Agent": "satocc/0.3 minimap (single figure)"})
                with urllib.request.urlopen(request, timeout=8) as response:
                    payload = response.read()
            except Exception:
                continue
            if len(payload) < 60:
                continue
            array = _decode_tile_payload(payload)
            if array is None:
                continue
            if _is_blank_tile(array):
                saw_blank = True       # try the fallback provider
                continue
            # write through a temporary file so an interrupted download cannot
            # leave a half-written tile that would be re-used forever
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
                return None
            return array
        if attempt == 0:
            time.sleep(0.25)   # transient connection resets are common
    if saw_blank:
        try:
            with open(blank_marker, "w", encoding="ascii") as fh:
                fh.write("no-coverage\n")
        except OSError:
            pass
    return None


def build_mosaic(lat: float, lon: float, data_dir: str = "data", zoom: int = 11,
                 tiles: int = 4, verbose: bool = False):
    """Stitch a ``tiles × tiles`` OpenTopoMap mosaic; returns (rgb, extent) or None."""
    from concurrent.futures import ThreadPoolExecutor

    from PIL import Image  # noqa: F401  (fail early if Pillow is missing)

    cache_dir = os.path.join(os.path.abspath(data_dir), "tiles")
    os.makedirs(cache_dir, exist_ok=True)
    n = 2 ** zoom
    cx = _lon2tile(lon, zoom)
    cy = _lat2tile(lat, zoom)
    x0 = int(math.floor(cx)) - tiles // 2
    # the mosaic may start left of the antimeridian (x < 0) — tiles are looked up
    # modulo 2**zoom, while the extent below stays on the unwrapped grid
    y0 = int(math.floor(cy)) - tiles // 2
    y0 = min(max(y0, 0), max(0, n - tiles))
    # missing/blank tiles keep a light map-like tone instead of glaring blocks
    mosaic = np.empty((tiles * TILE_SIZE, tiles * TILE_SIZE, 3), dtype=float)
    mosaic[:, :] = (0.90, 0.93, 0.96)
    coords = [(i, j) for j in range(tiles) for i in range(tiles)]
    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(
            lambda ij: _fetch_tile(zoom, (x0 + ij[0]) % n, y0 + ij[1], cache_dir), coords))
    got = 0
    for (i, j), tile in zip(coords, results):
        if tile is None:
            continue
        got += 1
        mosaic[j * TILE_SIZE:(j + 1) * TILE_SIZE,
               i * TILE_SIZE:(i + 1) * TILE_SIZE] = tile
    if got == 0:
        return None
    if verbose:
        print(f"[minimap] {got}/{tiles * tiles} tiles at z={zoom}")
    lon_left = _tile2lon(x0, zoom)
    lon_right = _tile2lon(x0 + tiles, zoom)
    lat_top = _tile2lat(y0, zoom)
    lat_bottom = _tile2lat(y0 + tiles, zoom)
    return mosaic, (lon_left, lon_right, lat_bottom, lat_top)


# ---------------------------------------------------------------------------
# online web-map basemaps for the local band map (satellite imagery + roads)
# ---------------------------------------------------------------------------

#: tile templates of the optional web basemaps (``{z}``/``{x}``/``{y}`` slots)
WEB_TILE_TEMPLATES = {
    "satellite": ("https://server.arcgisonline.com/ArcGIS/rest/services/"
                  "World_Imagery/MapServer/tile/{z}/{y}/{x}"),
    "roads": "https://tile.openstreetmap.org/{z}/{x}/{y}.png",
}
#: light ground tone filled in for missing web tiles (keeps gaps quiet)
WEB_BASE_TONES = {
    "satellite": (0.88, 0.90, 0.92),
    "roads": (0.95, 0.95, 0.94),
}
_WEB_USER_AGENT = "satocc/0.8 local band map (single figure)"
#: length of one full web-tile world revolution at the equator [km]
_EARTH_CIRCUMFERENCE_KM = 40075.017
#: providers that failed completely just now — skip re-downloading for a while
_WEB_OFFLINE_UNTIL: dict[str, float] = {}
_WEB_OFFLINE_SECONDS = 120.0


def _web_zoom_levels(lat: float, radius_km: float, max_tiles: int,
                     max_per_side: int = 4) -> tuple[int, int]:
    """Pick ``(zoom, tiles_per_side)`` for a ~2.2 × radius web-tile mosaic.

    Tiles are 256 px and 2**zoom tiles span the equator, so one tile covers
    ``40075.017 · cos(lat) / 2**zoom`` km of ground here.  The highest zoom whose
    grid still covers the requested ground square with at most ``max_per_side``
    (2–4 by contract) tiles per side is chosen; small radii therefore get a
    finer zoom automatically.  ``max_tiles`` caps the total tile budget.
    """
    radius_km = max(float(radius_km), 0.5)
    side_cap = max(1, min(int(max_per_side), int(math.isqrt(max(1, int(max_tiles))))))
    needed_km = 2.2 * radius_km
    lat = min(85.0, max(-85.0, float(lat)))
    cos_lat = max(0.05, math.cos(math.radians(lat)))
    zoom, side = 1, side_cap
    for candidate in range(18, 0, -1):
        span_km = _EARTH_CIRCUMFERENCE_KM * cos_lat / (2 ** candidate)
        if span_km <= 0.0:
            continue
        tiles_per_side = max(1, int(math.ceil(needed_km / span_km)))
        if tiles_per_side <= side_cap:
            zoom, side = candidate, tiles_per_side
            break
    return zoom, side


def _fetch_web_tile(url_template: str, provider: str, z: int, x: int, y: int,
                    cache_dir: str, timeout: float, online: bool,
                    verbose: bool = False):
    """Read one web tile from the cache, or download it when ``online``.

    Returns float RGB in 0…1, or ``None`` when the tile is missing, blank, or
    the download failed.  All network errors are swallowed (only ``verbose``
    prints the reason).  Downloads are written through a ``.part`` file so an
    interrupted fetch never leaves a half-written tile in the cache.
    """
    path = os.path.join(cache_dir, f"{provider}_{z}_{x}_{y}.png")
    blank_marker = path[:-4] + ".blank"
    if os.path.exists(path):
        try:
            from PIL import Image

            with Image.open(path) as image:
                array = np.asarray(image.convert("RGB"), dtype=float) / 255.0
            return None if _is_blank_tile(array) else array
        except Exception:
            try:
                os.remove(path)
            except OSError:
                pass
            return None
    if os.path.exists(blank_marker):
        return None
    if not online:
        return None
    url = url_template.format(z=z, x=x, y=y)
    try:
        request = urllib.request.Request(url, headers={"User-Agent": _WEB_USER_AGENT})
        with urllib.request.urlopen(request, timeout=max(0.2, float(timeout))) as response:
            payload = response.read()
    except Exception as exc:
        if verbose:
            print(f"[minimap] {provider} tile {z}/{x}/{y} failed: {exc}")
        return None
    if len(payload) < 60:
        return None
    array = _decode_tile_payload(payload)
    if array is None:
        return None
    if _is_blank_tile(array):
        # remember "no coverage" so the placeholder is not re-downloaded forever
        try:
            with open(blank_marker, "w", encoding="ascii") as fh:
                fh.write("no-coverage\n")
        except OSError:
            pass
        return None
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
        return None
    return array


def build_web_mosaic(lat: float, lon: float, radius_km: float, data_dir: str = "data",
                     provider: str = "satellite", max_tiles: int = 25,
                     tile_timeout: float = 6.0, verbose: bool = False,
                     *, allow_download: bool = True):
    """Stitch an online web-tile mosaic around a site.

    ``provider`` is ``"satellite"`` (Esri World Imagery) or ``"roads"`` (the
    OpenStreetMap standard map).  The zoom is chosen so the mosaic covers about
    ``2.2 × radius_km`` of ground with 2–4 tiles per side (or fewer when
    ``max_tiles`` is tight), cached under
    ``<data_dir>/tiles_web/<provider>_<z>_<x>_<y>.png``; cached tiles are read
    before any download, at most four downloads run concurrently, and every
    network failure/timeout/blank tile is silent (``verbose`` prints the reason).

    ``allow_download=False`` reads the cache only — useful for GUI redraws and
    tests, which must never block on the network.

    Returns ``(rgb, extent)`` with float RGB in 0…1 and
    ``extent = (lon_left, lon_right, lat_bottom, lat_top)``, or ``None`` when no
    tile at all is available.
    """
    from concurrent.futures import ThreadPoolExecutor

    try:
        from PIL import Image  # noqa: F401  (fail early if Pillow is missing)
    except Exception:
        if verbose:
            print("[minimap] Pillow 不可用，无法拼接网页瓦片底图")
        return None
    key = str(provider).strip().lower()
    template = WEB_TILE_TEMPLATES.get(key)
    if template is None:
        if verbose:
            print(f"[minimap] 未知的底图 provider：{provider!r}")
        return None
    provider = key
    try:
        lat = float(lat)
        lon = float(lon)
        radius_km = float(radius_km)
        max_tiles = int(max_tiles)
        tile_timeout = float(tile_timeout)
    except (TypeError, ValueError):
        return None
    if not (math.isfinite(lat) and math.isfinite(lon) and math.isfinite(radius_km)):
        return None
    if not -85.0 <= lat <= 85.0 or radius_km <= 0.0:
        return None
    lon = ((lon + 180.0) % 360.0) - 180.0

    zoom, side = _web_zoom_levels(lat, radius_km, max_tiles)
    n = 2 ** zoom
    cx = _lon2tile(lon, zoom)
    cy = _lat2tile(lat, zoom)
    x0 = int(math.floor(cx - (side - 1) / 2.0))
    y0 = int(math.floor(cy - (side - 1) / 2.0))
    # the mosaic may start left of the antimeridian (x < 0): tiles are looked up
    # modulo 2**zoom, while the returned extent stays on the unwrapped grid
    y0 = min(max(y0, 0), max(0, n - side))

    cache_dir = os.path.join(os.path.abspath(data_dir), "tiles_web")
    try:
        os.makedirs(cache_dir, exist_ok=True)
    except OSError:
        return None
    offline_until = _WEB_OFFLINE_UNTIL.get(provider, 0.0)
    online = bool(allow_download) and offline_until <= time.time()

    base = np.array(WEB_BASE_TONES.get(provider, (0.93, 0.94, 0.95)), dtype=float)
    mosaic = np.empty((side * TILE_SIZE, side * TILE_SIZE, 3), dtype=float)
    mosaic[:, :] = base
    coords = [(i, j) for j in range(side) for i in range(side)]

    def _one(ij):
        i, j = ij
        return _fetch_web_tile(template, provider, zoom, (x0 + i) % n, y0 + j,
                               cache_dir, tile_timeout, online, verbose=verbose)

    workers = max(1, min(4, len(coords)))
    try:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            results = list(pool.map(_one, coords))
    except Exception:
        results = [None] * len(coords)
    got = 0
    for (i, j), tile in zip(coords, results):
        if tile is None or tile.shape != (TILE_SIZE, TILE_SIZE, 3):
            continue
        got += 1
        mosaic[j * TILE_SIZE:(j + 1) * TILE_SIZE,
               i * TILE_SIZE:(i + 1) * TILE_SIZE] = tile
    if verbose:
        print(f"[minimap] {provider}: {got}/{len(coords)} 张网页瓦片 "
              f"(z={zoom}, {side}×{side})")
    if got == 0:
        if online and results:
            # the whole network round trip failed: back off for a while so GUI
            # redraws and repeat calls do not pay the timeout again
            _WEB_OFFLINE_UNTIL[provider] = time.time() + _WEB_OFFLINE_SECONDS
        return None
    _WEB_OFFLINE_UNTIL.pop(provider, None)
    lon_left = _tile2lon(x0, zoom)
    lon_right = _tile2lon(x0 + side, zoom)
    lat_top = _tile2lat(y0, zoom)
    lat_bottom = _tile2lat(y0 + side, zoom)
    return mosaic, (lon_left, lon_right, lat_bottom, lat_top)


def _box_aspect(ax) -> float:
    """Physical width/height ratio of the axes box (inches)."""
    try:
        fig = ax.get_figure()
        fig_w, fig_h = fig.get_size_inches()
        position = ax.get_position()
        return max(0.2, (position.width * fig_w) / max(1e-6, position.height * fig_h))
    except Exception:
        return 1.4


def _ground_window(lat: float, lon: float, box_aspect: float, radius_km: float,
                   mosaic_extent) -> tuple[float, float, float, float]:
    """Lon/lat window with the same ground aspect ratio as the axes box."""
    lon_left, lon_right, lat_bottom, lat_top = mosaic_extent
    cos_lat = max(0.08, math.cos(math.radians(lat)))
    # keep the 10 km circle comfortably inside the inset
    height_km = max(4.6 * radius_km, 28.0)
    width_km = height_km * box_aspect
    # clamp to the mosaic, preserving the aspect ratio
    max_h = (lat_top - lat_bottom) * KM_PER_DEG_LAT * 0.94
    max_w = (lon_right - lon_left) * KM_PER_DEG_LON * cos_lat * 0.94
    scale = min(1.0, max_h / height_km, max_w / width_km)
    height_km *= scale
    width_km *= scale
    lat_span = height_km / KM_PER_DEG_LAT
    lon_span = width_km / (KM_PER_DEG_LON * cos_lat)
    lat_lo = min(max(lat - lat_span / 2.0, lat_bottom), lat_top - lat_span)
    lon_lo = min(max(lon - lon_span / 2.0, lon_left), lon_right - lon_span)
    return lon_lo, lon_lo + lon_span, lat_lo, lat_lo + lat_span


def draw_site_map(ax, lat: float, lon: float, data_dir: str = "data", zoom: int = 11,
                  tiles: int = 4, radius_km: float = 10.0, title: str | None = None,
                  verbose: bool = False):
    """Draw the OpenTopoMap inset with the site marker, 10 km circle and scale bar."""
    from matplotlib.patches import Polygon

    text_color = "#20303f"
    ax.set_facecolor("#e8eef3")
    result = build_mosaic(lat, lon, data_dir, zoom=zoom, tiles=tiles, verbose=verbose)
    if result is None:
        ax.text(0.5, 0.5, "地图瓦片不可用", ha="center", va="center", fontsize=6,
                color="#667788", transform=ax.transAxes)
        ax.set_xticks([])
        ax.set_yticks([])
        if title:
            ax.set_title(title, fontsize=6.2, color=text_color, pad=2)
        return
    mosaic, extent = result
    ax.imshow(mosaic, extent=extent, origin="upper", aspect="auto", zorder=1)
    lon_left, lon_right, lat_bottom, lat_top = extent
    # the mosaic grid may be expressed on an unwrapped longitude axis; bring the
    # site (and everything drawn around it) into the same frame
    shift = 0.0
    if not (lon_left <= lon <= lon_right):
        shifted = lon + 360.0
        if lon_left <= shifted <= lon_right:
            shift = shifted - lon
        else:
            shift = (lon - 360.0) - lon
    lon_c = lon + shift
    window = _ground_window(lat, lon_c, _box_aspect(ax), radius_km,
                            (lon_left, lon_right, lat_bottom, lat_top))
    lon_lo, lon_hi, lat_lo, lat_hi = window
    # 10 km geodesic circle
    try:
        from pyproj import Geod

        geod = Geod(ellps="WGS84")
        bearings = np.arange(0.0, 360.1, 5.0)
        lons, lats, _ = geod.fwd(np.full_like(bearings, lon), np.full_like(bearings, lat),
                                 bearings, np.full_like(bearings, radius_km * 1000.0))
        lons = ((np.asarray(lons, dtype=float) - lon + 180.0) % 360.0) - 180.0 + lon_c
        ax.add_patch(Polygon(np.column_stack([lons, lats]), closed=True, fill=False,
                             edgecolor="#f4b400", lw=1.4, zorder=4))
    except Exception:
        pass
    ax.plot([lon_c], [lat], marker="*", ms=11, color="#e03131", markeredgecolor="white",
            markeredgewidth=0.6, zorder=5, linestyle="none")
    ax.plot([lon_c], [lat], marker="o", ms=4, mfc="none", mec="#e03131", mew=0.9, zorder=5,
            linestyle="none")
    # scale bar: 10 km expressed in longitude degrees at this latitude
    deg = radius_km / (KM_PER_DEG_LON * max(0.05, math.cos(math.radians(lat))))
    x_bar = lon_hi - (lon_hi - lon_lo) * 0.10
    y_bar = lat_lo + (lat_hi - lat_lo) * 0.10
    ax.plot([x_bar - deg / 2, x_bar + deg / 2], [y_bar, y_bar], color="#202020", lw=1.6,
            zorder=6)
    ax.text(x_bar, y_bar + (lat_hi - lat_lo) * 0.02, f"{radius_km:.0f} km", fontsize=4.6,
            color="#202020", ha="center", va="bottom", zorder=6)
    ax.text(lon_lo + (lon_hi - lon_lo) * 0.02, lat_lo + (lat_hi - lat_lo) * 0.03,
            "© OpenStreetMap contributors, SRTM | © OpenTopoMap (CC-BY-SA)", fontsize=3.2,
            color="#20303f", ha="left", va="bottom", zorder=6)
    ax.set_xlim(lon_lo, lon_hi)
    ax.set_ylim(lat_lo, lat_hi)
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_color("#9aa7b3")
        spine.set_linewidth(0.5)
    if title:
        ax.set_title(title, fontsize=6.2, color=text_color, pad=2)


# ---------------------------------------------------------------------------
# bare-DEM relief inset (terrain only: no OSM base map, no road/place labels)
# ---------------------------------------------------------------------------

#: hypsometric colour ramp: low = green, mid = yellow-tan, high = brown/white
TERRAIN_COLOURS = (
    (0.00, "#14551f"),
    (0.14, "#2f7a33"),
    (0.30, "#6f9c48"),
    (0.46, "#c2bd7d"),
    (0.62, "#c5a261"),
    (0.76, "#9a7049"),
    (0.90, "#c9b8a6"),
    (1.00, "#f7f7f5"),
)
_TERRAIN_CMAP = None


def terrain_colormap():
    """Cached hypsometric colormap used by :func:`draw_elevation_map`."""
    global _TERRAIN_CMAP
    if _TERRAIN_CMAP is None:
        from matplotlib.colors import LinearSegmentedColormap

        _TERRAIN_CMAP = LinearSegmentedColormap.from_list(
            "satocc_terrain", list(TERRAIN_COLOURS))
    return _TERRAIN_CMAP


def _skadi_box_keys(lat_lo: float, lat_hi: float, lon_lo: float, lon_hi: float):
    """1° SRTM tile keys covering a lon/lat box (half-open tiles, normalised lon)."""
    lat0 = max(-90, int(math.floor(lat_lo)))
    lat1 = min(89, int(math.floor(lat_hi)))
    lon0 = int(math.floor(lon_lo))
    lon1 = int(math.floor(lon_hi))
    keys = []
    for la in range(lat0, lat1 + 1):
        for lo in range(lon0, lon1 + 1):
            key = (la, ((lo + 180) % 360) - 180)
            if key not in keys:
                keys.append(key)
    return keys


def dem_tiles_cached(dem, keys) -> bool:
    """True when every 1° SRTM tile in ``keys`` is already on disk.

    Only the skadi source has a cheap, side-effect-free tile inventory (the
    terrarium source picks its web-mercator tile set inside ``setup()``, which
    downloads); it therefore reports ``False``.  Used to keep offline figures
    from unexpectedly downloading DEM tiles just to draw the small inset.
    """
    from . import terrain

    if not isinstance(dem, terrain.DemTiles):
        return False
    try:
        return all(os.path.exists(dem.tile_path(*key)) for key in keys)
    except Exception:
        return False


def _geodesic_ring(lat: float, lon: float, radius_km: float,
                   step_deg: float = 5.0) -> np.ndarray:
    """WGS84 circle of ``radius_km`` around a site as (lon, lat) vertices."""
    from . import geom

    geodesic = geom.Geodesic()
    bearings = np.arange(0.0, 360.0 + step_deg, step_deg)
    lons = np.empty_like(bearings)
    lats = np.empty_like(bearings)
    for i, bearing in enumerate(bearings):
        la, lo = geodesic.forward(lat, lon, float(bearing), radius_km)
        lats[i], lons[i] = la, lo
    # keep the ring in the same unwrapped longitude frame as the map window
    lons = lon + ((lons - lon + 180.0) % 360.0) - 180.0
    return np.column_stack([lons, lats])


def _square_ground_window(lat: float, lon: float, radius_km: float):
    """Lon/lat window of the square that circumscribes the terrain circle.

    The user asked for the inset to *only* show the square whose side equals the
    terrain diameter (2 × radius): the 10 km yellow ring then touches all four
    edges.  Longitude is scaled by cos(lat) so the ground area stays square.
    """
    lat = float(lat)
    side_km = max(2.0 * float(radius_km), 1.0)
    cos_lat = max(0.08, math.cos(math.radians(lat)))
    lat_span = side_km / KM_PER_DEG_LAT
    lon_span = side_km / (KM_PER_DEG_LON * cos_lat)
    return (lat - lat_span / 2.0, lat + lat_span / 2.0,
            lon - lon_span / 2.0, lon + lon_span / 2.0)


def draw_elevation_map(ax, lat: float, lon: float, data_dir: str = "data",
                       radius_km: float = 10.0, title: str | None = None,
                       dem_source: str = "skadi", dem_zoom: int = 13,
                       samples: int = 200, allow_download: bool = True,
                       verbose: bool = False):
    """Draw a terrain-only site inset from DEM elevation data.

    No map tiles, roads or place labels are used: the panel is a hillshaded
    hypsometric tint of the local DEM (low ground green, mid elevations
    yellow/tan, ridges brown to white, following the reference-style relief
    maps) with a few elevation contours, the site star, the 10 km geodesic ring,
    a 10 km scale bar, a north arrow and the same 10 km ground window (with
    ``cos(lat)`` longitude scaling) as :func:`draw_site_map`.

    ``allow_download=False`` keeps the figure fully offline: missing DEM tiles
    make the function raise instead of silently downloading several megabytes.
    A ``RuntimeError`` is also raised when the DEM is unavailable or too
    incomplete, so the caller can fall back to :func:`draw_site_map`.
    """
    from matplotlib.colors import LightSource
    from matplotlib.patches import Polygon

    from . import terrain

    lat = float(lat)
    lon = float(lon)
    radius_km = float(radius_km)
    if not (math.isfinite(lat) and math.isfinite(lon)) or not -90.0 <= lat <= 90.0:
        raise RuntimeError(f"站点坐标无效：{lat!r}, {lon!r}")
    lon = ((lon + 180.0) % 360.0) - 180.0
    text_color = "#20303f"

    # visible window: exactly the square that circumscribes the terrain circle
    # (side = terrain diameter = 2·radius), centred on the site
    cos_lat = max(0.08, math.cos(math.radians(lat)))
    window_h_km = window_w_km = max(2.0 * radius_km, 1.0)
    # the sampling grid covers exactly this window, so the SRTM tiles are chosen
    # from its lon/lat bounding box (plus a margin for the geodesic curvature of
    # the grid edges) instead of a full search disc — that keeps one inset to the
    # two or three tiles it really needs
    half_h_deg = 0.5 * window_h_km / KM_PER_DEG_LAT
    half_w_deg = 0.5 * window_w_km / (KM_PER_DEG_LON * cos_lat)
    margin_deg = 0.02

    dem = terrain.make_dem(dem_source, data_dir=data_dir, zoom=dem_zoom, verbose=verbose)
    if isinstance(dem, terrain.DemTiles):
        keys = _skadi_box_keys(lat - half_h_deg - margin_deg,
                               lat + half_h_deg + margin_deg,
                               lon - half_w_deg - margin_deg,
                               lon + half_w_deg + margin_deg)
    else:
        keys = None
    if not allow_download and (keys is None or not dem_tiles_cached(dem, keys)):
        raise RuntimeError("DEM 瓦片尚未缓存（不为此 inset 联网下载）")
    if keys is None:                    # terrarium: setup() selects web-mercator tiles
        keys = dem.setup(lat, lon, 0.5 * math.hypot(window_w_km, window_h_km) + 1.0)
    else:
        for key in keys:                # read the cache, or download now
            dem.get_tile(*key)
    if not keys:
        raise RuntimeError("DEM 瓦片不可用")

    # -------------------------------------------------------------- elevation
    n = int(max(32, min(400, int(samples))))
    east_km = np.linspace(-0.5 * window_w_km, 0.5 * window_w_km, n)
    north_km = np.linspace(-0.5 * window_h_km, 0.5 * window_h_km, n)
    east, north = np.meshgrid(east_km, north_km)
    distance_km = np.hypot(east, north)
    azimuth = np.degrees(np.arctan2(east, north)) % 360.0
    grid_lats, grid_lons = terrain._forward(lat, lon, azimuth.ravel(),
                                            distance_km.ravel())
    grid_lats = np.asarray(grid_lats, dtype=float).reshape(n, n)
    grid_lons = np.asarray(grid_lons, dtype=float)
    grid_lons = lon + ((grid_lons - lon + 180.0) % 360.0) - 180.0
    grid_lons = grid_lons.reshape(n, n)
    elevation = np.asarray(dem.elevation(grid_lats.ravel(), grid_lons.ravel(), keys),
                           dtype=float).reshape(n, n)
    # skadi serves pure-bathymetry cells for open ocean; treat them as sea level
    elevation = np.where(elevation < terrain.OCEAN_BELOW_M, 0.0, elevation)
    finite = np.isfinite(elevation)
    coverage = float(finite.mean())
    if coverage < 0.62:
        raise RuntimeError(f"DEM 覆盖不足（{100.0 * (1.0 - coverage):.0f}% 空洞）")
    if coverage < 1.0:                      # isolated voids: fill with the median
        elevation = np.where(finite, elevation, float(np.nanmedian(elevation)))
    lo = float(np.min(elevation))
    hi = float(np.max(elevation))
    relief = hi - lo

    lat_lo = float(grid_lats[0, n // 2])
    lat_hi = float(grid_lats[-1, n // 2])
    lon_lo = float(grid_lons[n // 2, 0])
    lon_hi = float(grid_lons[n // 2, -1])

    # ---------------------------------------------------------- colour + relief
    p2, p98 = (float(v) for v in np.percentile(elevation, (2.0, 98.0)))
    # Anchor the hypsometric ramp to absolute elevation (0 … max(1000 m, p98)):
    # a 10 km plain around a city must stay green instead of being re-normalised
    # to "mid tan"; hillshade still reveals the local relief.  High-altitude
    # sites (Tibet etc.) automatically reach the brown/white end.
    vmin = 0.0
    vmax = max(1000.0, p98 * 1.05 + 50.0)
    dx = window_w_km * 1000.0 / max(n - 1, 1)
    dy = window_h_km * 1000.0 / max(n - 1, 1)
    grad_y, grad_x = np.gradient(elevation, dy, dx)
    slope_typical = float(np.percentile(np.hypot(grad_x, grad_y), 90.0))
    # exaggerate vertical relief until a typical slope reads as a visible
    # shading gradient — hillshade is a slope effect, not a height effect
    vert_exag = float(np.clip(0.18 / max(slope_typical, 1e-9), 1.0, 40.0))
    light = LightSource(azdeg=315.0, altdeg=45.0)
    # LightSource expects row 0 to be the northern edge; the sampling grid is
    # south→north (origin="lower"), hence the flip there and back
    rgb = light.shade(np.flipud(elevation), cmap=terrain_colormap(), vmin=vmin,
                      vmax=vmax, blend_mode="soft", vert_exag=vert_exag, dx=dx,
                      dy=dy, fraction=1.0)
    ax.set_facecolor("#e8eef3")
    ax.imshow(np.flipud(rgb), extent=(lon_lo, lon_hi, lat_lo, lat_hi),
              origin="lower", aspect="auto", interpolation="bilinear", zorder=1)
    # keep the square map square (the panel itself is wider than tall, so equal
    # aspect letter-boxes it; the empty side strips stay page-coloured)
    try:
        ax.set_aspect("equal", adjustable="box")
    except Exception:               # pragma: no cover - very old matplotlib
        pass

    # ---------------------------------------------------------------- contours
    step = 200.0
    for candidate in (2.0, 5.0, 10.0, 20.0, 25.0, 50.0, 100.0, 200.0):
        step = candidate
        if relief / candidate <= 8.0:
            break
    levels = np.arange(math.ceil(lo / step) * step, hi + step * 0.001, step)
    contour = None
    if len(levels) >= 2:
        try:
            contour = ax.contour(grid_lons, grid_lats, elevation, levels=levels,
                                 colors="#3b2f22", linewidths=0.25, alpha=0.55,
                                 zorder=2)
            labels = ax.clabel(contour, inline=True, fontsize=2.6,
                               fmt=lambda value: f"{value:g}", inline_spacing=1)
            for label in labels:
                label.set_color("#3b2f22")
                label.set_zorder(2.5)
        except Exception:               # contours are decorative only
            contour = None

    # ------------------------------------------------------- site + 10 km ring
    ax.add_patch(Polygon(_geodesic_ring(lat, lon, radius_km), closed=True,
                         fill=False, edgecolor="#f4b400", lw=1.4, zorder=4))
    ax.plot([lon], [lat], marker="*", ms=11, color="#e03131", markeredgecolor="white",
            markeredgewidth=0.6, zorder=5, linestyle="none")
    ax.plot([lon], [lat], marker="o", ms=4, mfc="none", mec="#e03131", mew=0.9,
            zorder=5, linestyle="none")

    # ------------------------------------------------- scale bar + north arrow
    x_bar = lon_hi - (lon_hi - lon_lo) * 0.10
    y_bar = lat_lo + (lat_hi - lat_lo) * 0.10
    deg = radius_km / (KM_PER_DEG_LON * cos_lat)
    ax.plot([x_bar - deg / 2, x_bar + deg / 2], [y_bar, y_bar], color="#202020",
            lw=1.6, zorder=6)
    ax.text(x_bar, y_bar + (lat_hi - lat_lo) * 0.02, f"{radius_km:.0f} km",
            fontsize=4.6, color="#202020", ha="center", va="bottom", zorder=6)
    north_color = "#20303f"
    ax.annotate("", xy=(0.945, 0.935), xytext=(0.945, 0.855),
                xycoords="axes fraction", textcoords="axes fraction",
                arrowprops=dict(arrowstyle="-|>", color=north_color, lw=0.9,
                                mutation_scale=7), zorder=7)
    ax.text(0.945, 0.955, "N", transform=ax.transAxes, fontsize=5.0,
            color=north_color, ha="center", va="center", fontweight="bold",
            zorder=7, bbox=dict(boxstyle="circle,pad=0.16", fc="white", ec="none",
                                alpha=0.60))

    # --------------------------------------------------------- source / credit
    if isinstance(dem, terrain.DemTiles):
        source_label = "SRTM 1″（Mapzen skadi）"
        default_title = f"站点高程地形（SRTM 1″，黄圈 {radius_km:g} km）"
    else:
        source_label = f"AWS Terrain Tiles（terrarium z{dem_zoom}）"
        default_title = f"站点高程地形（terrarium，黄圈 {radius_km:g} km）"
    credit = f"{source_label}｜高程 {lo:.0f}–{hi:.0f} m"
    if contour is not None:
        credit += f"｜等高线 {step:g} m"
    ax.text(lon_lo + (lon_hi - lon_lo) * 0.02, lat_lo + (lat_hi - lat_lo) * 0.03,
            credit, fontsize=3.2, color=text_color, ha="left", va="bottom",
            zorder=7, bbox=dict(boxstyle="round,pad=0.18", fc="white", ec="none",
                                alpha=0.55))
    if verbose:
        print(f"[minimap] DEM inset {dem.describe() if hasattr(dem, 'describe') else dem_source}"
              f"，高程 {lo:.0f}–{hi:.0f} m，垂直放大 ×{vert_exag:.1f}")
    ax.set_xlim(lon_lo, lon_hi)
    ax.set_ylim(lat_lo, lat_hi)
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_color("#9aa7b3")
        spine.set_linewidth(0.5)
    if title is None:
        title = default_title
    if title:
        ax.set_title(title, fontsize=6.2, color=text_color, pad=2)
