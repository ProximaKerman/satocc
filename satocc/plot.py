# -*- coding: utf-8 -*-
"""Cartography for transit bands and sky tracks.

Figure functions come in two flavours:

* ``draw_*`` functions render onto an existing ``(fig, ax)`` pair — used by the
  Tkinter GUI's embedded canvases;
* ``plot_*`` wrappers create a figure, call the ``draw_*`` function, save a PNG
  and close it — used by the command line and the report scripts.

The global band map follows the reference charts: filled Natural Earth land,
no band indices, and one time label per band placed at its middle, rotated to
follow the curve and drawn in the curve colour.
"""
from __future__ import annotations

import math
import os
import urllib.request
import zipfile

import numpy as np

from . import geom

NE_URL = "https://naturalearth.s3.amazonaws.com/110m_physical/{layer}.zip"

BAND_COLOR = "#2b6cb0"
SUN_COLOR = "#d9822b"
OBSERVABLE_COLOR = "#f0a020"

_CJK_CANDIDATES = ("Microsoft YaHei", "Microsoft YaHei UI", "SimHei", "Noto Sans CJK SC",
                   "Noto Sans CJK JP", "Source Han Sans SC", "PingFang SC",
                   "WenQuanYi Micro Hei", "Arial Unicode MS", "DengXian")
_fonts_ready = False


def configure_fonts() -> list[str]:
    """Pick a CJK-capable font so the Chinese labels render on every platform."""
    global _fonts_ready
    import matplotlib

    matplotlib.rcParams["axes.unicode_minus"] = False
    if _fonts_ready:
        return list(matplotlib.rcParams.get("font.sans-serif", []))
    try:
        from matplotlib import font_manager

        available = {f.name for f in font_manager.fontManager.ttflist}
    except Exception:
        available = set()
    chosen = [name for name in _CJK_CANDIDATES if name in available]
    if chosen:
        existing = list(matplotlib.rcParams.get("font.sans-serif", []))
        merged = chosen + [name for name in existing if name not in chosen]
        matplotlib.rcParams["font.sans-serif"] = merged
        matplotlib.rcParams["font.family"] = "sans-serif"
    _fonts_ready = True
    return chosen


# ---------------------------------------------------------------------------
# Natural Earth data
# ---------------------------------------------------------------------------

def _natural_earth_layer(data_dir: str, layer: str) -> str:
    root = os.path.join(data_dir, layer)
    os.makedirs(root, exist_ok=True)
    shp = os.path.join(root, layer + ".shp")
    if not os.path.exists(shp):
        archive = os.path.join(data_dir, layer + ".zip")
        if not os.path.exists(archive):
            with urllib.request.urlopen(NE_URL.format(layer=layer), timeout=90) as response:
                with open(archive, "wb") as fh:
                    fh.write(response.read())
        with zipfile.ZipFile(archive) as zf:
            zf.extractall(root)
    return root


def load_coastlines(data_dir: str):
    """List of ``(lon, lat)`` coast polylines (1:110m)."""
    try:
        import shapefile
    except Exception:
        return []
    try:
        root = _natural_earth_layer(data_dir, "ne_110m_coastline")
        reader = shapefile.Reader(os.path.join(root, "ne_110m_coastline"))
    except Exception:
        return []
    lines = []
    for shape in reader.shapes():
        points = np.array(shape.points)
        if len(points) == 0:
            continue
        parts = list(shape.parts) + [len(points)]
        for start, end in zip(parts[:-1], parts[1:]):
            segment = points[start:end]
            if len(segment) >= 2:
                lines.append((segment[:, 0], segment[:, 1]))
    return lines


def load_land(data_dir: str):
    """List of filled land rings ``[(lon, lat), ...]`` (1:110m)."""
    try:
        import shapefile
    except Exception:
        return []
    try:
        root = _natural_earth_layer(data_dir, "ne_110m_land")
        reader = shapefile.Reader(os.path.join(root, "ne_110m_land"))
    except Exception:
        return []
    rings = []
    for shape in reader.shapes():
        points = np.array(shape.points)
        if len(points) == 0:
            continue
        parts = list(shape.parts) + [len(points)]
        for start, end in zip(parts[:-1], parts[1:]):
            segment = points[start:end]
            if len(segment) >= 3:
                rings.append(segment)
    return rings


def draw_land(ax, data_dir: str, zorder: int = 1):
    land = load_land(data_dir)
    if land:
        for ring in land:
            ax.fill(ring[:, 0], ring[:, 1], facecolor="#e9eef3", edgecolor="#c6d1db",
                    linewidth=0.4, zorder=zorder)
    else:
        for lon, lat in load_coastlines(data_dir):
            ax.plot(lon, lat, color="#b9c4cf", linewidth=0.4, zorder=zorder)


def style_world_axes(ax):
    ax.set_xlim(-180, 180)
    ax.set_ylim(-80, 80)
    lon_ticks = list(range(-180, 181, 30))
    lat_ticks = list(range(-80, 81, 20))
    ax.set_xticks(lon_ticks)
    ax.set_yticks(lat_ticks)
    ax.set_xticklabels([("0°" if t == 0 else f"{abs(t)}°{'W' if t < 0 else 'E'}")
                        for t in lon_ticks], fontsize=8)
    ax.set_yticklabels([("0°" if t == 0 else f"{abs(t)}°{'S' if t < 0 else 'N'}")
                        for t in lat_ticks], fontsize=8)
    ax.set_xlabel("经度", fontsize=9)
    ax.set_ylabel("纬度", fontsize=9)
    ax.grid(True, color="#dfe5ea", linewidth=0.5, linestyle=(0, (2, 2)))
    ax.set_facecolor("white")
    for spine in ax.spines.values():
        spine.set_color("#9aa7b4")
        spine.set_linewidth(0.8)


# ---------------------------------------------------------------------------
# time helpers
# ---------------------------------------------------------------------------

def _local_str(ts, jd: float, tz_hours: float, fmt: str = "%H:%M") -> str:
    import datetime as dt

    stamp = dt.datetime.strptime(ts.tt_jd(jd).utc_strftime("%Y-%m-%dT%H:%M:%S"),
                                 "%Y-%m-%dT%H:%M:%S")
    return (stamp + dt.timedelta(hours=float(tz_hours))).strftime(fmt)


def tz_label(tz_hours: float) -> str:
    if abs(tz_hours) < 1e-9:
        return "UTC"
    sign = "+" if tz_hours > 0 else "−"
    value = abs(tz_hours)
    if abs(value - round(value)) < 1e-9:
        return f"UTC{sign}{int(round(value))}"
    return f"UTC{sign}{value:g}"


# ---------------------------------------------------------------------------
# small helpers
# ---------------------------------------------------------------------------

def _split_dateline(xs, ys, threshold=180.0):
    xs = np.asarray(xs, dtype=float)
    ys = np.asarray(ys, dtype=float)
    if len(xs) == 0:
        return []
    jumps = np.flatnonzero(np.abs(np.diff(xs)) > threshold)
    segments = []
    start = 0
    for k in jumps:
        segments.append((xs[start:k + 1].copy(), ys[start:k + 1].copy()))
        start = k + 1
    segments.append((xs[start:].copy(), ys[start:].copy()))
    return [s for s in segments if len(s[0]) >= 2]


def self_unwrap(lons):
    out = [float(lons[0])]
    for value in lons[1:]:
        value = float(value)
        while value - out[-1] > 180.0:
            value -= 360.0
        while value - out[-1] < -180.0:
            value += 360.0
        out.append(value)
    return out


def _text_angle(ax, x0, y0, x1, y1) -> float:
    p0 = ax.transData.transform((x0, y0))
    p1 = ax.transData.transform((x1, y1))
    angle = math.degrees(math.atan2(p1[1] - p0[1], p1[0] - p0[0]))
    if angle > 90.0:
        angle -= 180.0
    elif angle < -90.0:
        angle += 180.0
    return angle


def observable_mask(samples, body="Moon", min_body_alt=10.0):
    if str(body).lower() == "sun":
        return np.array([(s.sun_alt > 0.0 and s.body_alt > 5.0) for s in samples], dtype=bool)
    return np.array([(s.sun_alt < -6.0 and s.body_alt > min_body_alt and s.body_illum > 0.3)
                     for s in samples], dtype=bool)


def sunlit_mask(samples):
    return np.array([bool(s.sat_sunlit) for s in samples], dtype=bool)


def band_mid_label(band, ts, tz_hours: float):
    """Mid-band ``(lon, lat, text, (x0, y0, x1, y1))`` for the rotated time label.

    The label is placed at the middle of the band, but if the exact middle sits
    within 20° of the map edge the next candidate near the middle is used so the
    text is never clipped by the map border.
    """
    n = len(band.samples)
    if n < 8:
        return None
    lons = np.array([s.lon for s in band.samples], dtype=float)
    lats = np.array([s.lat for s in band.samples], dtype=float)
    unwrapped = np.array(self_unwrap(lons))
    mid = n // 2
    candidates = [int(round(f * (n - 1))) for f in
                  (0.5, 0.45, 0.55, 0.4, 0.6, 0.35, 0.65, 0.3, 0.7, 0.25, 0.75)]
    best = None
    for candidate in candidates:
        if abs(lons[candidate]) < 145.0:
            best = candidate
            break
    if best is None:
        best = min(candidates, key=lambda i: abs(lons[i]))
    mid = best
    k = max(1, n // 40)
    i0 = max(0, mid - k)
    i1 = min(n - 1, mid + k)
    text = (f"{_local_str(ts, band.t_start, tz_hours, '%H:%M')}"
            f"–{_local_str(ts, band.t_end, tz_hours, '%H:%M')}")
    return (float(lons[mid]), float(lats[mid]), text,
            (float(unwrapped[i0]), float(lats[i0]), float(unwrapped[i1]), float(lats[i1])))


# ---------------------------------------------------------------------------
# local band map
# ---------------------------------------------------------------------------

#: light ground fill used for the local map when no web tiles are available
_LOCAL_MAP_FALLBACK_FILL = "#dce8f0"


def _crop_web_basemap(rgb, extent, lat0: float, lon0: float, radius_km: float,
                      cos_lat: float):
    """Crop a lon/lat web mosaic to the local ``±radius_km`` map window.

    ``extent`` is the ``(lon_left, lon_right, lat_bottom, lat_top)`` returned by
    :func:`satocc.minimap.build_web_mosaic`.  The crop is the part of the mosaic
    that covers the east/north kilometre window used by the axes; over such a
    small area the linear lon/lat → km mapping of :func:`draw_local_bands` is
    accurate enough to stretch the crop onto that window.  Row 0 of the result
    is the northern edge (``imshow(..., origin="upper")``).  Returns ``None``
    when the mosaic does not overlap the window at all.
    """
    try:
        rgb = np.asarray(rgb, dtype=float)
        if rgb.ndim != 3 or rgb.shape[2] < 3 or min(rgb.shape[:2]) < 2:
            return None
        lon_left, lon_right, lat_bottom, lat_top = (float(v) for v in extent)
    except Exception:
        return None
    if not all(math.isfinite(v) for v in (lon_left, lon_right, lat_bottom, lat_top)):
        return None
    # bring the mosaic longitude frame next to the site (dateline-safe)
    def _near(lon):
        return lon0 + ((lon - lon0 + 180.0) % 360.0) - 180.0

    left = _near(lon_left)
    right = _near(lon_right)
    if right <= left:
        right += 360.0
    if right - left < 1e-9 or lat_top - lat_bottom < 1e-9:
        return None
    half_lat = radius_km / 110.574
    half_lon = radius_km / (111.320 * max(0.05, cos_lat))
    height, width = rgb.shape[:2]

    def _clamp(value, limit):
        return int(round(min(max(float(value), 0.0), float(limit))))

    c0 = _clamp((lon0 - half_lon - left) / (right - left) * width, width)
    c1 = _clamp((lon0 + half_lon - left) / (right - left) * width, width)
    r0 = _clamp((lat_top - (lat0 + half_lat)) / (lat_top - lat_bottom) * height, height)
    r1 = _clamp((lat_top - (lat0 - half_lat)) / (lat_top - lat_bottom) * height, height)
    if c1 - c0 < 2:                     # mosaic barely overlaps: take what is there
        c0 = max(0, min(c0, width - 2))
        c1 = min(width, c0 + 2)
    if r1 - r0 < 2:
        r0 = max(0, min(r0, height - 2))
        r1 = min(height, r0 + 2)
    return np.clip(rgb[r0:r1, c0:c1, :3], 0.0, 1.0)


def _roads_overlay_rgba(roads, max_alpha: float = 0.42, boost: float = 1.6):
    """Turn a road-map mosaic into a transparent overlay for satellite imagery.

    OSM standard tiles are white paper plus coloured/black roads, so a flat
    alpha blend would wash out the imagery.  The alpha channel is therefore
    keyed on pixel darkness: white background becomes transparent, road
    casings/labels keep up to ``max_alpha`` opacity (≈0.35–0.45 as required),
    and the roads stay legible without hiding the satellite image.
    """
    try:
        rgb = np.clip(np.asarray(roads, dtype=float)[..., :3], 0.0, 1.0)
    except Exception:
        return None
    if rgb.ndim != 3 or rgb.shape[2] != 3 or min(rgb.shape[:2]) < 1:
        return None
    luminance = rgb @ np.array([0.299, 0.587, 0.114])
    darkness = np.clip((1.0 - luminance - 0.05) / 0.60, 0.0, 1.0) * float(boost)
    rgba = np.empty(rgb.shape[:2] + (4,), dtype=float)
    rgba[..., :3] = rgb
    rgba[..., 3] = np.clip(darkness, 0.0, 1.0) * float(max_alpha)
    return rgba


def draw_local_bands(fig, ax, bands, ts, data_dir: str, site,
                     radius_km: float = 50.0, tz_hours: float | None = None,
                     meta: dict | None = None, title: str | None = None,
                     subtitle_lines: list[str] | None = None,
                     footnote: str | None = None,
                     allow_download: bool = False):
    """Local band map: a ``2·radius_km`` square around the observation site.

    Axes are in local east/north km so the band polygons, the site marker and the
    distance rings keep their true ground proportions.  The basemap priority is
    satellite imagery (Esri World Imagery) → road map (OpenStreetMap, overlaid on
    the imagery at low alpha) → cached SRTM hillshade → plain background.  Web
    tiles are read from ``<data_dir>/tiles_web`` first and are only downloaded
    when ``allow_download=True``; without network the call falls back quietly and
    never blocks on retries.
    """
    from matplotlib.patches import Circle, Polygon, Rectangle

    from . import geom, orbit
    from .output import centerline_coords, edge_point

    configure_fonts()
    meta = meta or {}
    if tz_hours is None:
        tz_hours = float(meta.get("utc_offset_hours", 0.0) or 0.0)
    body = meta.get("body", "Moon")
    body_cn = "太阳" if str(body).lower() in ("sun", "太阳") else "月球"
    band_cn = "凌日带" if body_cn == "太阳" else "凌月带"
    color = SUN_COLOR if body_cn == "太阳" else BAND_COLOR
    lat0, lon0 = float(site.lat), float(site.lon)
    radius = max(1.0, float(radius_km))
    cos_lat = max(0.15, math.cos(math.radians(lat0)))
    ax.clear()
    ax.set_facecolor("#dfe9f1")
    ax.set_aspect("equal", adjustable="box")

    # ---- background: satellite imagery + road overlay (web tiles, cache first)
    # Image layers sit at the very bottom (zorder < 1) so every band, ring and
    # marker stays on top.  Missing/blocked tiles fall back to cached SRTM
    # hillshade, then to the plain fill, so the map always renders offline.
    from . import minimap

    web_layers: dict[str, np.ndarray | None] = {}
    for provider in ("satellite", "roads"):
        layer = None
        try:
            result = minimap.build_web_mosaic(
                lat0, lon0, radius, data_dir=data_dir, provider=provider,
                max_tiles=16, tile_timeout=2.5 if allow_download else 0.5,
                allow_download=bool(allow_download))
            if result is not None:
                layer = _crop_web_basemap(result[0], result[1], lat0, lon0,
                                          radius, cos_lat)
        except Exception:
            layer = None
        web_layers[provider] = layer
    satellite = web_layers["satellite"]
    roads = web_layers["roads"]
    have_web = satellite is not None or roads is not None
    if satellite is not None:               # Esri World Imagery as the bottom layer
        ax.imshow(satellite, extent=(-radius, radius, -radius, radius),
                  origin="upper", interpolation="bilinear", zorder=0.25)
    if roads is not None:
        if satellite is not None:           # road map keyed on darkness → overlay
            overlay = _roads_overlay_rgba(roads)
            if overlay is not None:
                ax.imshow(overlay, extent=(-radius, radius, -radius, radius),
                          origin="upper", interpolation="bilinear", zorder=0.4)
        else:                               # roads only: use the map as the basemap
            ax.imshow(roads, extent=(-radius, radius, -radius, radius),
                      origin="upper", interpolation="bilinear", zorder=0.25)

    if not have_web:
        # ---- background: cached SRTM hillshade if available, else plain ------
        background = None
        try:
            from matplotlib.colors import LightSource

            from . import terrain

            dem = terrain.make_dem("skadi", data_dir=data_dir)
            keys = dem.required_keys(lat0, lon0, radius)
            missing = set(dem.missing_tiles(keys))
            keys = [key for key in keys if key not in missing]   # cached only
            n = 150
            east_axis = np.linspace(-radius, radius, n)
            north_axis = np.linspace(-radius, radius, n)
            east_grid, north_grid = np.meshgrid(east_axis, north_axis)
            dist = np.hypot(east_grid, north_grid)
            azim = np.degrees(np.arctan2(east_grid, north_grid)) % 360.0
            glats, glons = terrain._forward(lat0, lon0, azim.ravel(), dist.ravel())
            elev = dem.elevation(glats, glons, keys).reshape(n, n)
            # use whatever tiles are cached (partial coverage is better than none)
            coverage = float(np.isfinite(elev).mean())
            if coverage > 0.25:
                elev = np.where(np.isfinite(elev), elev,
                                float(np.nanmedian(elev)))
                lo, hi = float(np.nanmin(elev)), float(np.nanmax(elev))
                span = max(hi - lo, 200.0)
                mid = 0.5 * (lo + hi)
                light = LightSource(azdeg=315.0, altdeg=45.0)
                background = light.shade(
                    elev, cmap=minimap.terrain_colormap(),
                    vmin=mid - span / 2.0, vmax=mid + span / 2.0,
                    blend_mode="soft", vert_exag=1.5, dx=2 * radius * 1000.0 / n,
                    dy=2 * radius * 1000.0 / n, fraction=1.0)
        except Exception:
            background = None
        if background is not None:
            ax.imshow(background, extent=(-radius, radius, -radius, radius),
                      origin="lower", interpolation="bilinear", zorder=0)
        else:
            ax.add_patch(Rectangle((-radius, -radius), 2 * radius, 2 * radius,
                                   facecolor=_LOCAL_MAP_FALLBACK_FILL,
                                   edgecolor="none", zorder=0))

    # ---- band polygons + centerlines (convert lon/lat to local km) ------------
    geod = geom.Geodesic()

    def to_km(lons, lats):
        lons = np.asarray(lons, dtype=float)
        lats = np.asarray(lats, dtype=float)
        east = (lons - lon0) * 111.320 * cos_lat
        north = (lats - lat0) * 110.574
        return east, north

    def _unwrap_near_site(lons):
        """Bring longitudes next to the site (a band may cross the antimeridian)."""
        lons = np.asarray(lons, dtype=float)
        return lon0 + ((lons - lon0 + 180.0) % 360.0) - 180.0

    def _run_slices(mask):
        """Contiguous ``(lo, hi)`` sample ranges where ``mask`` is true."""
        padded = np.concatenate(([False], np.asarray(mask, dtype=bool), [False]))
        changes = np.flatnonzero(np.diff(padded.astype(int)))
        return [(max(0, int(start) - 1), int(stop) - 1)      # one sample of overlap
                for start, stop in zip(changes[0::2], changes[1::2])]

    for band in bands:
        coords = np.asarray(centerline_coords(band), dtype=float)
        if coords.ndim != 2 or coords.shape[1] != 2 or len(coords) < 2:
            continue
        # unwrap the longitudes around the site: a global band crossing the
        # dateline must not be turned into a straight segment across this tiny
        # local window (that is what used to paint a fake band over it)
        lons = _unwrap_near_site(coords[:, 0])
        east_all, north_all = to_km(lons, coords[:, 1])
        # draw only the part of the band that can reach this square window;
        # everything else would be clipped away anyway (bands are ~17 000 km long)
        reach = radius * 1.6
        near = (np.abs(east_all) <= reach) & (np.abs(north_all) <= reach)
        if not near.any():
            continue
        for lo, hi in _run_slices(near):
            if hi < lo:
                continue
            run = slice(lo, hi + 1)
            try:
                samples = list(band.samples)[lo:hi + 1]
                left = np.array([edge_point(sample, geod, +1) for sample in samples],
                                dtype=float)
                right = np.array([edge_point(sample, geod, -1) for sample in samples],
                                 dtype=float)
                ring_lons = np.concatenate([_unwrap_near_site(left[:, 1]),
                                            _unwrap_near_site(right[::-1, 1])])
                ring_lats = np.concatenate([left[:, 0], right[::-1, 0]])
                ring_east, ring_north = to_km(ring_lons, ring_lats)
                ax.add_patch(Polygon(np.column_stack([ring_east, ring_north]),
                                     closed=True, facecolor=color, edgecolor=color,
                                     alpha=0.22, linewidth=0.8, zorder=2))
            except Exception:               # polygon is decorative: keep the line
                pass
            ax.plot(east_all[run], north_all[run], color=color, linewidth=1.6, zorder=3)
        # band time label at the sample nearest the site (only inside the window)
        info = band_mid_label(band, ts, tz_hours)
        if info is not None:
            _, _, text, _ = info
            mid = int(np.argmin(np.hypot(east_all, north_all)))
            if abs(east_all[mid]) <= radius and abs(north_all[mid]) <= radius:
                ax.text(east_all[mid], north_all[mid], text, color=color, fontsize=7.0,
                        ha="center", va="bottom", zorder=5,
                        bbox=dict(boxstyle="round,pad=0.12", fc="white",
                                  ec="none", alpha=0.75))

    # ---- distance rings, labels, site, scale bar and north arrow --------------
    for frac in (0.25, 0.5, 0.75, 1.0):
        ring_r = radius * frac
        ax.add_patch(Circle((0.0, 0.0), ring_r, fill=False,
                            edgecolor="#7d8b99",
                            linestyle=(0, (3, 3)), linewidth=0.7, zorder=1))
        ax.text(0.0, ring_r * 0.985, f"{ring_r:.0f} km", fontsize=5.8,
                color="#3c4b5a", ha="center", va="bottom", zorder=6)
    ax.plot([0.0], [0.0], marker="*", ms=13, color="#e03131",
            markeredgecolor="white", markeredgewidth=0.7, linestyle="none",
            zorder=7)
    ax.text(0.0, -radius * 0.055, f"观测点 {lat0:.4f}°, {lon0:.4f}°",
            fontsize=7.0, color="#b02525", ha="center", va="top", zorder=7,
            bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none",
                      alpha=0.8))
    # north arrow
    ax.annotate("N", xy=(0.0, radius * 0.93), xytext=(0.0, radius * 0.80),
                ha="center", va="bottom", fontsize=8, color="#20303f", zorder=8,
                arrowprops=dict(arrowstyle="-|>", color="#20303f", lw=1.0))
    # scale bar (10 km)
    bar = min(10.0, radius * 0.3)
    ax.plot([radius * 0.72 - bar / 2, radius * 0.72 + bar / 2],
            [-radius * 0.86, -radius * 0.86], color="#202020", lw=1.6, zorder=8)
    ax.text(radius * 0.72, -radius * 0.82, f"{bar:.0f} km", fontsize=6.0,
            color="#202020", ha="center", va="bottom", zorder=8)
    # basemap attribution, small and out of the way in the bottom-right corner
    if have_web:
        credits = []
        if satellite is not None:
            credits.append("影像 © Esri、Maxar、Earthstar Geographics")
        if roads is not None:
            credits.append("路网 © OpenStreetMap contributors")
        ax.text(0.995, 0.006, "｜".join(credits) + "（本地瓦片缓存）",
                transform=ax.transAxes, fontsize=4.8, color="#2f3c48",
                ha="right", va="bottom", zorder=9,
                bbox=dict(boxstyle="round,pad=0.16", fc="white", ec="none",
                          alpha=0.62))
    ax.set_xlim(-radius, radius)
    ax.set_ylim(-radius, radius)
    ax.set_xlabel("东向距离 (km)", fontsize=8.0)
    ax.set_ylabel("北向距离 (km)", fontsize=8.0)
    ax.tick_params(labelsize=7.0, colors="#44505c")
    for spine in ax.spines.values():
        spine.set_color("#9aa7b4")
    ax.grid(False)

    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    handles = [Patch(facecolor=color, edgecolor=color, alpha=0.28,
                     label=f"{band_cn}范围"),
               Line2D([0], [0], color=color, linewidth=1.6,
                      label=f"{band_cn}中心线")]
    legend = ax.legend(handles=handles, loc="lower left", fontsize=7.2,
                       framealpha=0.92, borderpad=0.5, handlelength=1.6)
    legend.set_zorder(20)

    if title:
        fig.text(0.5, 0.978, title, ha="center", va="top", fontsize=14.0,
                 fontweight="bold")
    if subtitle_lines:
        y = 0.940
        for line in subtitle_lines:
            fig.text(0.5, y, line, ha="center", va="top", fontsize=8.4,
                     color="#333333")
            y -= 0.024
    if footnote:
        fig.text(0.995, 0.008, footnote, ha="right", fontsize=7.0,
                 color="#5a6672")
    return ax


# ---------------------------------------------------------------------------
# global band map
# ---------------------------------------------------------------------------

def draw_overview(fig, ax, bands, ts, data_dir: str, meta: dict | None = None,
                  tz_hours: float | None = None, label_times: bool = True,
                  show_observable: bool = True, title: str | None = None,
                  subtitle_lines: list[str] | None = None, footnote: str | None = None,
                  body_color: str | None = None):
    """Render the global band overview onto ``(fig, ax)``."""
    from .output import centerline_coords

    configure_fonts()
    meta = meta or {}
    if tz_hours is None:
        tz_hours = float(meta.get("utc_offset_hours", 0.0) or 0.0)
    body = meta.get("body", "Moon")
    body_cn = "太阳" if str(body).lower() in ("sun", "太阳") else "月球"
    band_cn = "凌日带" if body_cn == "太阳" else "凌月带"
    if body_color is None:
        body_color = SUN_COLOR if str(body).lower() in ("sun", "太阳") else BAND_COLOR
    ax.clear()
    draw_land(ax, data_dir)
    style_world_axes(ax)

    for band in bands:
        coords = np.array(centerline_coords(band))
        for sx, sy in _split_dateline(coords[:, 0], coords[:, 1]):
            ax.plot(sx, sy, color=body_color, linewidth=1.5, solid_capstyle="round",
                    zorder=3)
        if show_observable:
            mask = observable_mask(band.samples, body)
            if mask.any():
                for sx, sy in _split_dateline(coords[mask, 0], coords[mask, 1]):
                    ax.plot(sx, sy, color=body_color, linewidth=2.9, alpha=0.95,
                            solid_capstyle="round", zorder=4)
            lit = mask & sunlit_mask(band.samples)
            if lit.any():
                for sx, sy in _split_dateline(coords[lit, 0], coords[lit, 1]):
                    ax.plot(sx, sy, color=OBSERVABLE_COLOR, linewidth=3.4,
                            solid_capstyle="round", zorder=5)
        if label_times:
            info = band_mid_label(band, ts, tz_hours)
            if info is not None:
                x, y, text, (x0, y0, x1, y1) = info
                try:
                    angle = _text_angle(ax, x0, y0, x1, y1)
                except Exception:
                    angle = 0.0
                ax.text(x, y, text, color=body_color, fontsize=7.6, rotation=angle,
                        rotation_mode="anchor", ha="center", va="bottom",
                        zorder=6, fontweight="bold",
                        bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none",
                                  alpha=0.72))
    from matplotlib.lines import Line2D

    handles = [Line2D([0], [0], color=body_color, linewidth=1.5,
                      label=f"{band_cn}中心线")]
    if show_observable:
        handles.append(Line2D([0], [0], color=body_color, linewidth=2.9,
                              label="可观测段（天体在地平线上、天空足够黑）"))
        handles.append(Line2D([0], [0], color=OBSERVABLE_COLOR, linewidth=3.4,
                              label="可观测且卫星被阳光照亮"))
    ax.legend(handles=handles, loc="lower left", fontsize=8, framealpha=0.92,
              borderpad=0.5, handlelength=1.6)
    if title:
        fig.text(0.5, 0.972, title, ha="center", va="top", fontsize=15,
                 fontweight="bold")
    if subtitle_lines:
        y = 0.945
        for line in subtitle_lines:
            fig.text(0.5, y, line, ha="center", va="top", fontsize=8.6, color="#333333")
            y -= 0.024
    if footnote:
        fig.text(0.995, 0.008, footnote, ha="right", fontsize=7.2, color="#5a6672")
    return ax


def plot_overview(bands, ts, path: str, data_dir: str, meta: dict | None = None,
                  figsize=(16.0, 9.0), dpi=170, body_color: str | None = None,
                  tz_hours: float | None = None, title: str | None = None,
                  subtitle_lines: list[str] | None = None, footnote: str | None = None,
                  label_times: bool = True, show_observable: bool = True):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=figsize)
    draw_overview(fig, ax, bands, ts, data_dir, meta=meta, tz_hours=tz_hours,
                  label_times=label_times, show_observable=show_observable,
                  title=title, subtitle_lines=subtitle_lines, footnote=footnote,
                  body_color=body_color)
    fig.subplots_adjust(left=0.06, right=0.995, top=0.885, bottom=0.075)
    os.makedirs(os.path.dirname(os.path.abspath(path)) or ".", exist_ok=True)
    fig.savefig(path, dpi=dpi)
    plt.close(fig)
    return path


# ---------------------------------------------------------------------------
# single-band zoom
# ---------------------------------------------------------------------------

def _fmt_angle_ticks(values, axis: str):
    """Format degree ticks with hemispheres for a small local map."""
    labels = []
    for value in values:
        norm = value
        if axis == "lon":
            while norm > 180.0:
                norm -= 360.0
            while norm < -180.0:
                norm += 360.0
            if abs(norm) < 1e-6:
                labels.append("0°")
            else:
                labels.append(f"{abs(norm):g}°{'E' if norm > 0 else 'W'}")
        else:
            if abs(norm) < 1e-6:
                labels.append("0°")
            else:
                labels.append(f"{abs(norm):g}°{'N' if norm > 0 else 'S'}")
    return labels


def _band_cn(body: str) -> str:
    return "凌日带" if str(body).lower() in ("sun", "太阳") else "凌月带"


def draw_band_zoom(fig, ax, band, ts, data_dir: str, meta: dict | None = None,
                   tz_hours: float | None = None, body_color: str | None = None,
                   max_labels: int = 6, half_span_km: float | None = None):
    """Close-up of one band around its best observing point.

    The window is sized in **kilometres** and its lon/lat extent is chosen so
    that one degree of longitude equals ``cos(lat)`` degrees of latitude on
    screen; the band edges therefore have their true width and the 10/20 km
    scale bar is honest.  (The previous version drew the whole 17 000 km band,
    which made the band fill invisible.)
    """
    from .output import edge_point

    configure_fonts()
    meta = meta or {}
    if tz_hours is None:
        tz_hours = float(meta.get("utc_offset_hours", 0.0) or 0.0)
    if body_color is None:
        body_color = SUN_COLOR if str(band.body).lower() == "sun" else BAND_COLOR
    if not band.samples:
        return ax
    samples = band.samples
    coords = np.array([[s.lon, s.lat] for s in samples], dtype=float)
    half_width = np.array([s.half_width_km for s in samples], dtype=float)
    alt = np.array([s.body_alt for s in samples], dtype=float)
    sun = np.array([s.sun_alt for s in samples], dtype=float)
    illum = np.array([s.body_illum for s in samples], dtype=float)
    lit = np.array([bool(s.sat_sunlit) for s in samples])
    is_sun = str(band.body).lower() == "sun"
    if is_sun:
        observable = (sun > 0.0) & (alt > 5.0)
    else:
        observable = (sun < -6.0) & (alt > 10.0) & (illum > 0.3)
    candidates = np.flatnonzero(observable & lit)
    if len(candidates) == 0:
        candidates = np.flatnonzero(observable)
    if len(candidates):
        k_best = int(candidates[np.argmax(alt[candidates])])
    else:
        k_best = int(np.argmax(alt))

    # geometry of the visible window (km -> degrees, aspect-corrected)
    try:
        fig_w, fig_h = fig.get_size_inches()
        position = ax.get_position()
        box_aspect = (position.width * fig_w) / max(1e-6, position.height * fig_h)
    except Exception:
        box_aspect = 2.3
    if half_span_km is None:
        # aim for a window about six band-widths tall, clamped to something sane
        half_span_km = float(np.clip(3.2 * float(np.median(2.0 * half_width)), 26.0, 120.0))
    lat_c = float(coords[k_best, 1])
    lon_c = float(coords[k_best, 0])
    cos_lat = max(0.08, math.cos(math.radians(lat_c)))
    lat_span = 2.0 * half_span_km / 110.574
    lon_span = box_aspect * lat_span * 110.574 / (111.320 * cos_lat)
    xlim = (lon_c - lon_span / 2.0, lon_c + lon_span / 2.0)
    ylim = (lat_c - lat_span / 2.0, lat_c + lat_span / 2.0)

    ax.clear()
    ax.set_facecolor("white")
    try:
        rings = load_land(data_dir)
    except Exception:
        rings = []
    for ring in rings:
        ring_lon = np.asarray(ring[:, 0], dtype=float)
        ring_lat = np.asarray(ring[:, 1], dtype=float)
        if ring_lon.max() - ring_lon.min() > 300.0:   # dateline-spanning ring
            continue
        for shift in (-360.0, 0.0, 360.0):
            ax.fill(ring_lon + shift, ring_lat, facecolor="#e9eef3",
                    edgecolor="#c6d1db", linewidth=0.5, zorder=1)
    geod = geom.Geodesic()
    # only build the polygon from the part of the band that can be visible:
    # using all 1000+ samples makes the unwrapped polygon wrap around the globe
    # and self-intersect, which punches visible "holes" into the fill
    lon_wrapped = lon_c + ((coords[:, 0] - lon_c + 180.0) % 360.0) - 180.0
    near = ((np.abs(lon_wrapped - lon_c) < lon_span * 1.5) &
            (np.abs(coords[:, 1] - lat_c) < lat_span * 2.0))
    lo = hi = k_best
    while lo > 0 and near[lo - 1]:
        lo -= 1
    while hi < len(coords) - 1 and near[hi + 1]:
        hi += 1
    if hi - lo < 6:
        lo, hi = max(0, k_best - 40), min(len(coords) - 1, k_best + 40)
    window = slice(lo, hi + 1)
    samples_win = samples[window]
    left = np.array([edge_point(s, geod, +1) for s in samples_win], dtype=float)
    right = np.array([edge_point(s, geod, -1) for s in samples_win], dtype=float)
    # unwrap longitudes around the window centre so the polygon stays continuous
    def _unwrap_near(lons):
        return lon_c + ((np.asarray(lons, dtype=float) - lon_c + 180.0) % 360.0) - 180.0

    lx = _unwrap_near(left[:, 1])
    ly = left[:, 0]
    rx = _unwrap_near(right[:, 1])
    ry = right[:, 0]
    poly_x = np.concatenate([lx, rx[::-1]])
    poly_y = np.concatenate([ly, ry[::-1]])
    ax.fill(poly_x, poly_y, facecolor=body_color, alpha=0.42, linewidth=0.0, zorder=2)
    ax.plot(lx, ly, color=body_color, linewidth=0.8, zorder=3)
    ax.plot(rx, ry, color=body_color, linewidth=0.8, zorder=3)
    cx = _unwrap_near(coords[:, 0])
    ax.plot(cx[window], coords[window, 1], color=body_color, linewidth=1.4, zorder=4)
    if observable.any():
        for mask, lw in ((observable, 3.0), (observable & lit, 3.6)):
            mask = mask & near
            if not mask.any():
                continue
            colour = OBSERVABLE_COLOR if lw > 3.2 else body_color
            ax.plot(cx[mask], coords[mask, 1], color=colour, linewidth=lw, zorder=5,
                    solid_capstyle="round")

    # best point + width call-out
    best = samples[k_best]
    ax.plot([lon_c], [lat_c], marker="*", ms=15, color="#e03131",
            markeredgecolor="white", markeredgewidth=0.6, zorder=8, linestyle="none")
    ax.annotate(f"最佳观测点\n{_local_str(ts, best.jd_tt, tz_hours, '%m-%d %H:%M:%S')}"
                f"（{tz_label(tz_hours)}）\n"
                f"{'太阳' if is_sun else '月球'}高度 {best.body_alt:.1f}°，"
                f"带宽 {2 * best.half_width_km:.1f} km",
                (lon_c, lat_c), fontsize=7.2, color="#b02121", zorder=9,
                xytext=(14, -28), textcoords="offset points", ha="left", va="top",
                bbox=dict(boxstyle="round,pad=0.28", fc="white", ec="#e03131",
                          alpha=0.92, lw=0.8),
                arrowprops=dict(arrowstyle="-", color="#e03131", lw=0.7, shrinkB=4))
    # cross-track width bar at the best sample
    pa = (best.az_path + 90.0) % 360.0
    e1 = edge_point(best, geod, +1)
    e2 = edge_point(best, geod, -1)
    ex = _unwrap_near([e1[1], e2[1]])
    ax.plot(ex, [e1[0], e2[0]], color="#c92a2a", linewidth=1.6, zorder=7)
    ax.annotate(f"{2 * best.half_width_km:.1f} km", (float(ex.mean()), (e1[0] + e2[0]) / 2.0),
                fontsize=6.2, color="#c92a2a", zorder=9, ha="center", va="bottom",
                xytext=(0, 5), textcoords="offset points",
                bbox=dict(boxstyle="round,pad=0.16", fc="white", ec="none", alpha=0.85))

    # time labels along the visible part of the centreline
    visible = (cx >= xlim[0]) & (cx <= xlim[1]) & (coords[:, 1] >= ylim[0]) & \
              (coords[:, 1] <= ylim[1])
    idx = np.flatnonzero(visible)
    if len(idx) >= 3:
        count = int(min(max_labels, max(2, len(idx) // 2)))
        picks = np.linspace(idx[0], idx[-1], count).astype(int)
        for i in picks:
            if i == k_best:
                continue
            ax.annotate(_local_str(ts, samples[i].jd_tt, tz_hours, "%H:%M:%S"),
                        (cx[i], coords[i, 1]), fontsize=6.0, color="#333333", zorder=6,
                        xytext=(3, 5), textcoords="offset points",
                        bbox=dict(boxstyle="round,pad=0.10", fc="white", ec="none",
                                  alpha=0.70))

    # scale bar (20 km, or 10 km in a short window)
    bar_km = 20.0 if half_span_km < 120.0 else 50.0
    bar_deg = bar_km / (111.320 * cos_lat)
    x0 = xlim[0] + (xlim[1] - xlim[0]) * 0.05
    y0 = ylim[0] + (ylim[1] - ylim[0]) * 0.06
    ax.plot([x0, x0 + bar_deg], [y0, y0], color="#202020", lw=1.8, zorder=8)
    ax.text(x0 + bar_deg / 2.0, y0 + (ylim[1] - ylim[0]) * 0.02, f"{bar_km:.0f} km",
            fontsize=6.4, color="#202020", ha="center", va="bottom", zorder=8)

    # axes: degree ticks with hemispheres
    from matplotlib.ticker import MaxNLocator

    xt = MaxNLocator(nbins=6, steps=[1, 2, 5, 10]).tick_values(xlim[0], xlim[1])
    yt = MaxNLocator(nbins=6, steps=[1, 2, 5, 10]).tick_values(ylim[0], ylim[1])
    xt = [v for v in xt if xlim[0] <= v <= xlim[1]]
    yt = [v for v in yt if ylim[0] <= v <= ylim[1]]
    ax.set_xticks(xt)
    ax.set_xticklabels(_fmt_angle_ticks(xt, "lon"), fontsize=8)
    ax.set_yticks(yt)
    ax.set_yticklabels(_fmt_angle_ticks(yt, "lat"), fontsize=8)
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.set_xlabel("经度（局部放大）", fontsize=9)
    ax.set_ylabel("纬度", fontsize=9)
    ax.grid(True, color="#dfe5ea", linewidth=0.5, linestyle=(0, (2, 2)))
    for spine in ax.spines.values():
        spine.set_color("#9aa7b4")

    summary = band.summary(ts)
    widths = 2.0 * half_width
    window_ns = lat_span * 110.574
    window_ew = lon_span * 111.320 * cos_lat
    fig.text(0.5, 0.972,
             f"{band.satellite} {_band_cn(band.body)} 局部放大（最佳观测点附近）",
             ha="center", va="top", fontsize=13, fontweight="bold")
    fig.text(0.5, 0.938,
             f"整条带 {summary['start_utc']} – {summary['end_utc']} UTC ｜ "
             f"长度 {summary['length_km']:.0f} km ｜ 带宽 {widths.min():.1f}–{widths.max():.1f} km"
             f" ｜ 共 {len(samples)} 个样本 ｜ 本图窗口 南北 {window_ns:.0f} km × "
             f"东西 {window_ew:.0f} km（比例按 cos φ 校正）",
             ha="center", va="top", fontsize=8.6, color="#333333")
    return ax


def plot_band(band, ts, path: str, data_dir: str, meta: dict | None = None,
              figsize=(13.0, 6.4), dpi=180, body_color: str | None = None,
              tz_hours: float | None = None):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=figsize)
    # adjust first: the zoom window is chosen from the final axes box aspect
    fig.subplots_adjust(left=0.07, right=0.99, top=0.90, bottom=0.11)
    draw_band_zoom(fig, ax, band, ts, data_dir, meta=meta, tz_hours=tz_hours,
                   body_color=body_color)
    os.makedirs(os.path.dirname(os.path.abspath(path)) or ".", exist_ok=True)
    fig.savefig(path, dpi=dpi)
    plt.close(fig)
    return path


def plot_band_profile(band, ts, path: str, meta: dict | None = None,
                      figsize=(12.0, 4.6), dpi=180, body_color: str | None = None,
                      tz_hours: float | None = None):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    configure_fonts()
    meta = meta or {}
    if tz_hours is None:
        tz_hours = float(meta.get("utc_offset_hours", 0.0) or 0.0)
    if body_color is None:
        body_color = SUN_COLOR if str(band.body).lower() == "sun" else BAND_COLOR
    geod = geom.Geodesic()
    along = [0.0]
    for a, b in zip(band.samples[:-1], band.samples[1:]):
        along.append(along[-1] + geod.inverse(a.lat, a.lon, b.lat, b.lon)[0])
    along = np.array(along)
    half = np.array([s.half_width_km for s in band.samples])
    alt = np.array([s.body_alt for s in band.samples])
    fig, ax = plt.subplots(figsize=figsize)
    ax.fill_between(along, -half, half, color=body_color, alpha=0.30, linewidth=0.0)
    ax.plot(along, half, color=body_color, linewidth=1.1, label="带边")
    ax.plot(along, -half, color=body_color, linewidth=1.1)
    ax.plot(along, np.zeros_like(along), color=body_color, linewidth=0.5, linestyle="--")
    ax.set_xlabel("沿带距离（km）")
    ax.set_ylabel("横向半宽（km）")
    ax2 = ax.twinx()
    ax2.plot(along, alt, color="#d62728", linewidth=0.9)
    ax2.set_ylabel("天体高度（°）", color="#d62728")
    ax2.tick_params(axis="y", colors="#d62728")
    best = int(np.argmax(alt))
    ax.annotate(f"{_local_str(ts, band.samples[best].jd_tt, tz_hours, '%Y-%m-%d %H:%M:%S')} "
                f"（{tz_label(tz_hours)}）\n"
                f"({band.samples[best].lat:+.3f}, {band.samples[best].lon:+.3f})  高度 {alt[best]:.1f}°",
                (along[best], 0.0), fontsize=8, ha="center",
                xytext=(0, 14), textcoords="offset points",
                arrowprops=dict(arrowstyle="->", color="#333333", lw=0.7))
    ax.set_title(f"{band.satellite} {_band_cn(band.body)}：带宽沿轨迹变化", fontsize=10.5)
    ax.grid(True, color="#dfe5ea", linewidth=0.4, linestyle=(0, (2, 2)))
    ax.legend(loc="upper left", fontsize=8)
    fig.tight_layout()
    os.makedirs(os.path.dirname(os.path.abspath(path)) or ".", exist_ok=True)
    fig.savefig(path, dpi=dpi)
    plt.close(fig)
    return path


# ---------------------------------------------------------------------------
# sky chart
# ---------------------------------------------------------------------------

CARDINALS = ((0.0, "北"), (45.0, "东北"), (90.0, "东"), (135.0, "东南"),
             (180.0, "南"), (225.0, "西南"), (270.0, "西"), (315.0, "西北"))
SKY_PALETTE = ["#2b6cb0", "#d9480f", "#2f9e44", "#7048e8", "#c2255c", "#0b7285"]


def _sky_xy(alt_deg, az_deg):
    r = 90.0 - np.asarray(alt_deg, dtype=float)
    az = np.radians(np.asarray(az_deg, dtype=float))
    return r * np.sin(az), r * np.cos(az)


def _display_xy(ax, x, y):
    try:
        px, py = ax.transData.transform((float(x), float(y)))
        return float(px), float(py)
    except Exception:
        return None


def _radial_offset(x, y, length: float = 11.0):
    norm = math.hypot(float(x), float(y))
    if norm < 1e-9:
        return 0.0, -length
    return float(x) / norm * length, float(y) / norm * length


def _annotate_sky_track(ax, ts, track, x, y, above, color, tz_hours, pr, is_sun,
                        min_alt: float | None = None, mode: str = "light"):
    """Annotate one alt-az track: rise/set/culm, horizon crossings, body, event, tags.

    Every label is pushed radially away from the zenith centre; time tags only go
    where they do not collide with the fixed labels.

    ``min_alt`` is the pass threshold used by the caller.  When it is > 0 the
    rise/set markers are *not* on the horizon (they are the "rising above
    ``min_alt``" instants) and the labels say so; the true 0° horizon crossings
    of the sampled track get their own "出地平 / 没地平" markers.
    """
    from matplotlib.patches import Circle

    dark = mode in ("night", "twilight")
    box_fc = "#0d1424" if dark else "white"
    occupied: list[tuple[float, float, float]] = []
    idx = np.flatnonzero(above)
    if len(idx) <= 2:
        return
    body_cn = "太阳" if is_sun else "月球"
    body_radius = 3.0
    track_jd = np.asarray(track["jd"], dtype=float)
    alts = np.asarray(track["alt"], dtype=float)
    threshold_note = ""
    if min_alt is not None and float(min_alt) > 0.3:
        threshold_note = f"（≥{float(min_alt):.0f}°）"
    if pr is not None:
        for jd_value, kind, marker in ((pr.rise_jd, "升起", "o"),
                                       (pr.culm_jd, "最高", "s"),
                                       (pr.set_jd, "落下", "o")):
            i = int(np.argmin(np.abs(track_jd - jd_value)))
            ax.plot(x[i], y[i], marker=marker, markersize=5, color=color,
                    markerfacecolor=box_fc, markeredgewidth=1.3, zorder=8)
            ox, oy = _radial_offset(x[i], y[i], 12.0)
            note = threshold_note if kind in ("升起", "落下") else ""
            ax.annotate(f"{kind}{note} {_local_str(ts, jd_value, tz_hours, '%H:%M:%S')}",
                        (x[i], y[i]), fontsize=7.4, color=color, zorder=8,
                        xytext=(ox, oy), textcoords="offset points",
                        ha="center", va="center",
                        bbox=dict(boxstyle="round,pad=0.12", fc=box_fc, ec="none",
                                  alpha=0.78))
            point = _display_xy(ax, x[i], y[i])
            if point:
                occupied.append((*point, 44.0))
        # true horizon (0°) crossings, if the track was sampled down to it
        if threshold_note and len(alts) > 2:
            for k_end, kind, marker in ((0, "出地平", "v"),
                                        (len(alts) - 1, "没地平", "^")):
                if alts[k_end] >= 1.5:
                    continue
                ax.plot(x[k_end], y[k_end], marker=marker, markersize=4.8,
                        mfc="none", mec=color, mew=0.9, zorder=8)
                ox, oy = _radial_offset(x[k_end], y[k_end], -17.0)
                ax.annotate(f"{kind} {_local_str(ts, track_jd[k_end], tz_hours, '%H:%M:%S')}",
                            (x[k_end], y[k_end]), fontsize=6.5, color=color, zorder=8,
                            xytext=(ox, oy), textcoords="offset points",
                            ha="center", va="center",
                            bbox=dict(boxstyle="round,pad=0.10", fc=box_fc, ec="none",
                                      alpha=0.70))
                point = _display_xy(ax, x[k_end], y[k_end])
                if point:
                    occupied.append((*point, 42.0))
        if pr.body_alt > 0:
            bx, by = _sky_xy(pr.body_alt, pr.body_az)
            body_radius = max(2.4, min(9.0, 9.0 * pr.body_radius_deg))
            ax.add_patch(Circle((bx, by), body_radius,
                                facecolor="#f2c94c" if is_sun else "#d9d9d9",
                                edgecolor="#8a6d1f" if is_sun else "#8a8a8a",
                                linewidth=0.9, zorder=9))
            ox, oy = _radial_offset(bx, by, 18.0)
            ax.annotate(f"{body_cn} {pr.body_alt:.1f}°", (bx, by), fontsize=8,
                        zorder=9, xytext=(ox, oy), textcoords="offset points",
                        ha="center", va="center",
                        bbox=dict(boxstyle="round,pad=0.12", fc=box_fc, ec="none",
                                  alpha=0.78))
            point = _display_xy(ax, bx, by)
            if point:
                occupied.append((*point, 42.0))
        event = pr.transit or pr.near_miss
        if event:
            ex, ey = _sky_xy(event["body_alt"], event["body_az"])
            ax.add_patch(Circle((ex, ey), max(3.6, body_radius * 1.6), facecolor="none",
                                edgecolor="#e03131", linewidth=1.8, zorder=10))
            sep_txt = event.get("sep_arcsec", abs(event["gap_arcsec"]))
            dist_txt = (f"距{body_cn}心 {sep_txt:.0f}″" if event["kind"] == "transit"
                        else f"最近 {abs(event['gap_arcsec']):.0f}″")
            ox, oy = _radial_offset(ex, ey, 22.0)
            ax.annotate(
                f"{event['label']} {_local_str(ts, event['jd'], tz_hours, '%H:%M:%S')}\n"
                f"{dist_txt}",
                (ex, ey), fontsize=8, color="#e05555" if dark else "#c92a2a", zorder=10,
                xytext=(ox, oy), textcoords="offset points",
                ha="center", va="center",
                arrowprops=dict(arrowstyle="->", color="#c92a2a", lw=0.8,
                                shrinkA=2, shrinkB=4),
                bbox=dict(boxstyle="round,pad=0.15", fc=box_fc, ec="#e03131",
                          alpha=0.88))
            point = _display_xy(ax, ex, ey)
            if point:
                occupied.append((*point, 56.0))

    # time tags: candidate spots that avoid every label placed above
    candidates = np.linspace(idx[0], idx[-1], 26).astype(int)
    taken: list[tuple[float, float]] = []
    min_gap = 46.0
    for i in candidates:
        if len(taken) >= 6:
            break
        point = _display_xy(ax, x[i], y[i])
        if point is None:
            continue
        if any((point[0] - ox) ** 2 + (point[1] - oy) ** 2 < r * r
               for ox, oy, r in occupied):
            continue
        if any((point[0] - tx) ** 2 + (point[1] - ty) ** 2 < min_gap ** 2
               for tx, ty in taken):
            continue
        taken.append(point)
        ax.plot([x[i]], [y[i]], marker="|", markersize=4, color=color, zorder=6)
        ox, oy = _radial_offset(x[i], y[i], 10.0)
        ax.annotate(_local_str(ts, track["jd"][i], tz_hours, "%H:%M:%S"),
                    (x[i], y[i]), fontsize=6.8, color=color, zorder=7,
                    xytext=(ox, oy), textcoords="offset points",
                    ha="center", va="center",
                    bbox=dict(boxstyle="round,pad=0.08", fc=box_fc, ec="none",
                              alpha=0.70))


def _sky_chart_style(mode: str):
    """Colours for the circular chart, shared with the panorama's sky system."""
    if mode == "light":
        return dict(face="#f5f9fd", page="#ffffff", frame="#8fa3b5", text="#43525f",
                    grid="#cfdae4", dim="#9aa7b4", terrain_face="#66727f",
                    terrain_edge="#3f4952", box_fc="white", box_text="#2b3844",
                    box_ec="#c6d2dd", title_color="#161b22")
    from . import skybackground

    theme = skybackground.theme_for(mode)
    if mode == "day":
        return dict(face="#cfe4f7", page="#f7f8fa", frame=theme["frame"],
                    text=theme["text"], grid=theme["grid"], dim="#7f8b99",
                    terrain_face="#4b4436", terrain_edge="#8a7a5e", box_fc="white",
                    box_text="#1f2b38", box_ec="#c6d2dd", title_color="#161b22")
    return dict(face="#0e1a33" if mode == "twilight" else "#02040a",
                page="#0b1220" if mode == "twilight" else "#03060d",
                frame=theme["frame"], text=theme["text"], grid=theme["grid"],
                dim="#7f8b99", terrain_face="#232a33", terrain_edge="#6e7a89",
                box_fc="#0d1424", box_text="#dfe7f2", box_ec="#3d4b5c",
                title_color="#e8eef6")


def draw_sky_chart(fig, ax, ts, site, body_name: str, tracks_data: list[dict],
                   horizon: dict | None = None, passes: list | None = None,
                   tz_hours: float = 8.0, satellite: str = "", title: str | None = None,
                   highlight: int | None = None, sun_alt: float | None = None,
                   min_alt: float | None = None, pass_numbers: list | None = None,
                   stars: dict | None = None, star_eph=None,
                   star_jd: float | None = None):
    """Render an alt-az sky chart (with terrain horizon) onto ``(fig, ax)``.

    ``sun_alt`` switches on the same day/twilight/night background system as the
    panorama chart (blue gradient by day, warm low glow at twilight, real Yale
    BSC5 stars at night).  ``tracks_data`` should be sampled from *horizon to
    horizon* (0°…0°) so the track visibly ends on the horizon ring; the rise/set
    markers themselves come from ``passes`` (their threshold is ``min_alt``).
    """
    from matplotlib.colors import LinearSegmentedColormap, to_rgb
    from matplotlib.patches import Circle, Polygon

    from . import skybackground, workflow

    configure_fonts()
    ax.clear()
    ax.set_aspect("equal")
    ax.set_xlim(-100, 100)
    ax.set_ylim(-104, 100)
    ax.axis("off")

    is_sun = str(body_name).lower() in ("sun", "太阳")
    mode = skybackground.sky_mode(float(sun_alt)) if sun_alt is not None else "light"
    style = _sky_chart_style(mode)
    box_fc, box_text, box_ec = style["box_fc"], style["box_text"], style["box_ec"]
    try:   # night/twilight charts read better on a dark page (labels outside the ring)
        fig.patch.set_facecolor(style.get("page", "#ffffff"))
    except Exception:
        pass

    circle = ax.add_patch(Circle((0, 0), 90.0, facecolor=style["face"],
                                 edgecolor=style["frame"], linewidth=1.0, zorder=0))
    # radial sky gradient (zenith deeper, horizon lighter) + twilight glow + stars
    if mode != "light":
        theme = skybackground.theme_for(mode)
        nx = ny = 240
        xs = np.linspace(-100.0, 100.0, nx)
        ys = np.linspace(-104.0, 100.0, ny)
        X, Y = np.meshgrid(xs, ys)
        alt_grid = 90.0 - np.hypot(X, Y)
        top_rgb = np.array(to_rgb(theme["top"]))
        bottom_rgb = np.array(to_rgb(theme["bottom"]))
        t = np.clip(alt_grid / 90.0, 0.0, 1.0)
        image = (bottom_rgb[None, None, :] * (1.0 - t[..., None])
                 + top_rgb[None, None, :] * t[..., None])
        img = ax.imshow(image, extent=(-100.0, 100.0, -104.0, 100.0), origin="lower",
                        aspect="auto", interpolation="bilinear", zorder=0.05)
        img.set_clip_path(circle)
        if mode == "twilight" and passes and sun_alt is not None:
            k = highlight if (highlight is not None and highlight < len(passes)) else 0
            try:
                sun_x, sun_y = _sky_xy(sun_alt, passes[k].sun_az)
            except Exception:
                sun_x = sun_y = None
            if sun_x is not None:
                d = np.hypot(X - sun_x, Y - sun_y)
                glow = np.exp(-(d / 42.0) ** 2) * np.exp(-np.clip(alt_grid, 0, None) / 9.0)
                cmap = LinearSegmentedColormap.from_list(
                    "tw", [(0, 0, 0, 0), (0.95, 0.52, 0.20, 1.0)])
                g = ax.imshow(np.clip(glow, 0, 1), extent=(-100.0, 100.0, -104.0, 100.0),
                              origin="lower", aspect="auto", cmap=cmap, alpha=0.42,
                              zorder=0.1)
                g.set_clip_path(circle)
        if mode == "night" and stars is not None and star_eph is not None:
            jd_star = star_jd if star_jd is not None else (
                float(passes[0].culm_jd) if passes else None)
            if jd_star is not None:
                try:
                    s_alt, s_az = skybackground.stars_altaz(
                        ts, star_eph, site.lat, site.lon, site.elev_m, float(jd_star),
                        stars)
                    s_alt = np.asarray(s_alt, dtype=float)
                    s_az = np.asarray(s_az, dtype=float)
                    keep = s_alt > 0.5
                    rr = 90.0 - s_alt[keep]
                    sx = rr * np.sin(np.radians(s_az[keep]))
                    sy = rr * np.cos(np.radians(s_az[keep]))
                    size, alpha = skybackground.star_marker_size(
                        np.asarray(stars["vmag"], dtype=float)[keep])
                    ax.scatter(sx, sy, s=size, c="white", alpha=alpha, linewidths=0,
                               zorder=0.6)
                except Exception:
                    pass
        # ``imshow(..., aspect="auto")`` above switches the axes aspect to
        # "auto"; restore it so the sky dome stays a perfect circle
        ax.set_aspect("equal", adjustable="box")

    for alt in (60.0, 30.0):
        ax.add_patch(Circle((0, 0), 90.0 - alt, facecolor="none",
                            edgecolor=style["grid"], linewidth=0.6,
                            linestyle=(0, (2, 2)), zorder=1))
        ax.text(0.8, 90.0 - alt, f"{int(alt)}°", fontsize=7, color=style["text"],
                alpha=0.85, ha="left", va="center", zorder=1)
    for az, label in CARDINALS:
        x, y = _sky_xy(0.0, az)
        ax.plot([0, x], [0, y], color=style["grid"], linewidth=0.5,
                linestyle=(0, (1, 3)), zorder=1)
        ax.text(x * 1.065, y * 1.065, label, fontsize=10, color=style["text"],
                ha="center", va="center", zorder=2, fontweight="bold")

    if horizon is not None and horizon.get("az") is not None:
        az_h = np.asarray(horizon["az"], dtype=float)
        alt_h = np.asarray(horizon["alt"], dtype=float)
        order = np.argsort(az_h)
        az_h, alt_h = az_h[order], alt_h[order]
        alt_h = np.clip(alt_h, 0.0, 89.5)
        rr = 90.0 - alt_h
        hx = rr * np.sin(np.radians(az_h))
        hy = rr * np.cos(np.radians(az_h))
        edge_x = 90.0 * np.sin(np.radians(az_h))
        edge_y = 90.0 * np.cos(np.radians(az_h))
        poly = np.column_stack([np.concatenate([hx, edge_x[::-1]]),
                                np.concatenate([hy, edge_y[::-1]])])
        ax.add_patch(Polygon(poly, closed=True, facecolor=style["terrain_face"],
                             alpha=0.60, edgecolor=style["terrain_edge"],
                             linewidth=0.7, zorder=3))

    # the track that receives time tags / rise-set labels: the selected one, or
    # in "all passes" mode the most observable one
    label_track = None
    if tracks_data:
        if highlight is not None and 0 <= highlight < len(tracks_data):
            label_track = int(highlight)
        elif passes and len(passes) == len(tracks_data):
            label_track = max(range(len(passes)),
                              key=lambda k: (passes[k].visible, passes[k].max_alt))
        else:
            label_track = 0

    for k, track in enumerate(tracks_data):
        color = track.get("color") or SKY_PALETTE[k % len(SKY_PALETTE)]
        alt = np.asarray(track["alt"], dtype=float)
        az = np.asarray(track["az"], dtype=float)
        x, y = _sky_xy(alt, az)
        above = alt >= 0.0
        if not above.any():
            continue
        dim = highlight is not None and k != highlight
        line_color = style["dim"] if dim else color
        width = 1.0 if dim else 2.0
        ax.plot(x[above], y[above], color=line_color, linewidth=width, zorder=5,
                solid_capstyle="round", alpha=0.9 if dim else 1.0)
        if horizon is not None:
            hz_az = np.asarray(horizon["az"], dtype=float)
            hz_alt = np.asarray(horizon["alt"], dtype=float)
            horizon_at = np.interp(az, np.append(hz_az, 360.0),
                                   np.append(hz_alt, hz_alt[0]))
            blocked = above & (alt < horizon_at)
            if blocked.any():
                ax.plot(x[blocked], y[blocked], color="#8d99a6", linewidth=1.4,
                        linestyle=(0, (1, 2)), zorder=5.5, alpha=0.95)
        idx = np.flatnonzero(above)
        if len(idx) > 10:
            m = idx[len(idx) // 2]
            m2 = idx[min(len(idx) - 1, len(idx) // 2 + 3)]
            ax.annotate("", xy=(x[m2], y[m2]), xytext=(x[m], y[m]),
                        arrowprops=dict(arrowstyle="-|>", color=color, lw=1.2,
                                        mutation_scale=12), zorder=6)
        if dim or k != label_track:
            continue
        pr = (passes or [])[k] if passes and k < len(passes) else None
        _annotate_sky_track(ax, ts, track, x, y, above, color, tz_hours, pr, is_sun,
                            min_alt=min_alt, mode=mode)

    numbers = pass_numbers if pass_numbers else [k + 1 for k in range(len(tracks_data))]
    if len(tracks_data) > 1:
        from matplotlib.lines import Line2D

        handles = []
        for k, track in enumerate(tracks_data):
            color = track.get("color") or SKY_PALETTE[k % len(SKY_PALETTE)]
            idx_num = numbers[k] if k < len(numbers) else k + 1
            tag = f"#{idx_num}"
            if passes and k < len(passes):
                pr = passes[k]
                tag += (f"  {_local_str(ts, pr.rise_jd, tz_hours, '%H:%M')}"
                        f"–{_local_str(ts, pr.set_jd, tz_hours, '%H:%M')}")
                if pr.transit:
                    tag += " 凌"
                elif pr.visible:
                    tag += " 可见"
            handles.append(Line2D([0], [0], color=color, linewidth=1.8, label=tag))
        ax.legend(handles=handles, loc="lower right", fontsize=6.6, ncol=2,
                  framealpha=0.92, borderpad=0.4, handlelength=1.4,
                  bbox_to_anchor=(0.995, -0.005), facecolor=box_fc,
                  edgecolor=box_ec, labelcolor=box_text)

    lines = []
    if satellite:
        lines.append(f"卫星：{satellite}")
    if workflow.is_bare_coords(site):
        lines.append(f"站点：{workflow.site_label(site)}，海拔 {site.elev_m:.0f} m")
    else:
        lines.append(f"站点：{workflow.site_label(site)}（{site.lat:+.4f}°, "
                     f"{site.lon:+.4f}°, {site.elev_m:.0f} m）")
    if min_alt is not None and float(min_alt) > 0.3:
        lines.append(f"升起/落下 = 高度角到达 {float(min_alt):.0f}° 的时刻；"
                     f"轨迹已采样到 0°，▽/△ 为真实地平线时刻")
    if horizon is not None and tracks_data:
        kk = label_track if label_track is not None else 0
        if kk < len(tracks_data):
            tr = tracks_data[kk]
            alt_t = np.asarray(tr["alt"], dtype=float)
            az_t = np.asarray(tr["az"], dtype=float)
            hz_az = np.asarray(horizon["az"], dtype=float)
            hz_alt = np.asarray(horizon["alt"], dtype=float)
            hz = np.interp(az_t, np.append(hz_az, 360.0), np.append(hz_alt, hz_alt[0]))
            blocked = (alt_t >= 0.0) & (alt_t < hz)
            dt = float(np.median(np.diff(np.asarray(tr["jd"], dtype=float))) * 86400.0) \
                if len(tr["jd"]) > 1 else 0.0
            dem_short = str(horizon.get("dem", "DEM")).split("(")[0].strip()
            lines.append(f"地形遮挡 最大 {horizon['horizon_max']:.1f}°"
                         f"（{dem_short}，{horizon['radius_km']:.0f} km）；"
                         f"过境中约 {blocked.sum() * dt:.0f} s 在地形以下")
    if passes:
        for k, pr in enumerate(passes):
            tag = "" if highlight is None or k == highlight else "（灰）"
            num = numbers[k] if k < len(numbers) else k + 1
            lines.append(
                f"{tag}#{num} 升 {_local_str(ts, pr.rise_jd, tz_hours, '%H:%M:%S')}"
                f"  最高 {pr.max_alt:.1f}° @ {_local_str(ts, pr.culm_jd, tz_hours, '%H:%M:%S')}"
                f"  落 {_local_str(ts, pr.set_jd, tz_hours, '%H:%M:%S')}"
                + ("  可见" if pr.visible else "  不可见")
                + (f"  {pr.transit['label']}" if pr.transit else ""))
            if len(lines) > 9:
                lines.append(f"…… 共 {len(passes)} 次过境")
                break
    ax.text(-99, -103, "\n".join(lines), fontsize=7.4, va="bottom", ha="left",
            color=box_text,
            bbox=dict(boxstyle="round,pad=0.4", fc=box_fc, ec=box_ec, alpha=0.93),
            zorder=11)
    if title:
        fig.text(0.5, 0.988, title, ha="center", va="top", fontsize=12.0,
                 fontweight="bold", color=style["title_color"], linespacing=1.35)
    return ax


def plot_sky_chart(ts, site, body_name: str, tracks_data: list[dict], path: str,
                   horizon: dict | None = None, passes: list | None = None,
                   tz_hours: float = 8.0, satellite: str = "", title: str | None = None,
                   figsize=(9.6, 9.9), dpi=180, highlight: int | None = None,
                   sun_alt: float | None = None, min_alt: float | None = None,
                   pass_numbers: list | None = None, stars: dict | None = None,
                   star_eph=None, star_jd: float | None = None):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=figsize)
    draw_sky_chart(fig, ax, ts, site, body_name, tracks_data, horizon=horizon,
                   passes=passes, tz_hours=tz_hours, satellite=satellite,
                   title=title, highlight=highlight, sun_alt=sun_alt,
                   min_alt=min_alt, pass_numbers=pass_numbers, stars=stars,
                   star_eph=star_eph, star_jd=star_jd)
    fig.subplots_adjust(left=0.01, right=0.99, top=0.90, bottom=0.01)
    os.makedirs(os.path.dirname(os.path.abspath(path)) or ".", exist_ok=True)
    fig.savefig(path, dpi=dpi, facecolor=fig.get_facecolor(),
                bbox_inches="tight", pad_inches=0.18)
    plt.close(fig)
    return path
