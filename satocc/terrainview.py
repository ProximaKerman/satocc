# -*- coding: utf-8 -*-
"""观测点卫星出现方位地形判读图（GUI「地形判读」标签页的独立出图模块）。

一张图回答三个问题：

* **在哪片地形里观测** —— 左侧大面板 (a)：以观测点为中心、边长 ``2 × radius_km``
  的正方形地面区域的 DEM 晕渲（hypsometric 色带 + NW 山体阴影 + 等高线）、
  5/10/20/30 km 距离圈与方位标注、观测点以及首次可观测 / 消失 / 最大遮挡方位；
* **卫星出现方向的地平线有多高** —— 右栏 (b)：0–360° 各方位地形天空线；
* **这次过境从哪个方位、什么时候真正出现** —— 右栏 (c)：出现方位扇区
  （A-40° … A+40°）内卫星仰角轨迹与地形天空线的叠加（灰色 = 被遮挡），
  以及 (d)：出现方位上的地形仰角剖面（60 m 步长、5 点中值去噪）。

数据完全由调用方注入（DEM 对象 + 已 setup 的瓦片键 + ``terrain.terrain_horizon``
的结果），模块本身不下载任何东西、不读写网络。

公共入口
--------
:func:`draw_terrain_view`
    在既有 ``matplotlib`` figure 上清空重画整张判读图，并返回图中算出的
    首次/消失可观测事件，供 GUI 写日志或表格。

约定
----
* figure 标准画布 ``16.2 × 10.5 in``（dpi 由调用方决定）。GUI 把 figure 嵌入
  Tk 画布后 matplotlib 会按控件尺寸改写 figure 大小：本模块的面板 (a) 始终
  保持正方形（宽度受限或不超过画布高度的 80%），标题也会在画布变窄时自动
  换行并适当缩小，因此 16:10 的标准画布和 GUI 标签页都能正常显示。
  传进来的 figure 若还是 matplotlib 默认的 ``6.4 × 4.8 in``，会自动放大到
  标准画布。
* 中文字体由 :func:`satocc.plot.configure_fonts` 配置。
* DEM 缺失、全 NaN、horizon 缺失等情况只画中文占位提示，不抛异常。
"""
from __future__ import annotations

import math
import os
import warnings

import numpy as np

from . import minimap, plot, terrain

# ---------------------------------------------------------------------------
# public constants (also handy for tests / GUI)
# ---------------------------------------------------------------------------

#: canonical figure size [inch]
FIGURE_SIZE = (16.2, 10.5)
#: observer's eye height above the ground [m]
EYE_HEIGHT_M = 1.6
#: spacing of the terrain-elevation-angle profile [m]
PROFILE_STEP_M = 60.0
#: distance range ignored by the robust skyline (terrain immediately at the site) [m]
PROFILE_NEAR_FIELD_M = 200.0
#: half width of the appearance-azimuth sector [deg]
SECTOR_HALF_WIDTH_DEG = 40.0
#: DEM sampling grid of panel (a) [samples per side]
TERRAIN_SAMPLES = 220

TITLE_FONTSIZE = 15.0
PANEL_FONTSIZE = 9.0
AXIS_LABEL_FONTSIZE = 7.6
TICK_FONTSIZE = 6.8
FOOTNOTE_FONTSIZE = 6.2

TEXT = "#20303f"
MUTED = "#5b6673"
GRID = "#dfe4e9"
SKY_FILL = "#efe3cf"
SKY_LINE = "#8a6a43"
SKY_RAW = "#9c7a4e"
TRACK_COLOUR = "#1c7ed6"
BLOCKED_FILL = "#9aa0a6"
FIRST_COLOUR = "#1f8a3b"
LAST_COLOUR = "#b02a37"
BLOCK_COLOUR = "#d9660a"
RIDGE_COLOUR = "#e8a400"

#: panel grid of the canonical figure (fractions); panel (a) is kept square in
#: inches, so only its left/bottom and the 0.475 width cap live here.  The
#: right column is stacked from ``right_top`` down to ``right_bottom`` with the
#: three relative panel weights and a minimum gap in inches.
_LAYOUT = {
    "a": dict(left=0.030, bottom=0.100, width=0.475),
    "cbar": dict(width=0.012),
    "right_top": 0.870,
    "right_bottom": 0.105,
    "right_weights": (0.170, 0.225, 0.230),
    "right_gap_min_in": 0.56,
    "right_gap_frac": 0.075,
}

_FOOTNOTE_LINES = (
    "稳健天空线 = 观测点海拔 + 人眼 1.6 m，忽略最近 200 m，地形高程 5 点（300 m）"
    "中值去噪；规范判据 = sky 模块口径（SRTM1″/90 m/200 m，含近场单像元噪声）。",
    "SRTM 不含建筑/树木，城市方向实际遮挡更高；未计大气折光。仅供公开信息分析与教学使用。",
)


# ---------------------------------------------------------------------------
# small helpers
# ---------------------------------------------------------------------------

def _finite(value, default: float = float("nan")) -> float:
    """``float(value)`` if it is finite, else ``default`` (never raises)."""
    try:
        out = float(value)
    except (TypeError, ValueError):
        return default
    return out if math.isfinite(out) else default


def _ensure_figure_size(fig) -> None:
    """Enlarge a default-sized matplotlib figure to the canonical canvas."""
    try:
        width, height = (float(v) for v in fig.get_size_inches())
    except Exception:                       # pragma: no cover - exotic figures
        return
    if abs(width - 6.4) < 0.05 and abs(height - 4.8) < 0.05:
        fig.set_size_inches(*FIGURE_SIZE)


def _local_clock(ts, jd, tz_hours: float):
    """Local datetime of ``jd`` or None when ``ts``/``jd`` are unusable."""
    if ts is None or jd is None:
        return None
    jd = _finite(jd)
    if not math.isfinite(jd):
        return None
    try:
        from .workflow import local_datetime

        return local_datetime(ts, float(jd), float(tz_hours))
    except Exception:
        return None


def _deg_text(value: float, digits: int = 1) -> str:
    return f"{value:.{int(digits)}f}°"


def _estimated_text_width_in(text: str, fontsize: float) -> float:
    """Rough rendered width [inch] of a mixed CJK/Latin line at ``fontsize``.

    Used only to decide whether the single-line header fits the current figure
    width (the GUI can resize its embedded canvas to well below 16.2 in).
    """
    cjk = sum(1 for char in text if ord(char) > 0x2E80)
    other = len(text) - cjk
    return (cjk + 0.55 * other) * float(fontsize) / 72.0


# ---------------------------------------------------------------------------
# site / horizon / track preparation
# ---------------------------------------------------------------------------

def _prepare_site(site):
    """``(lat, lon, elev, name)`` or ``None`` for an unusable site."""
    if site is None:
        return None
    lat = _finite(getattr(site, "lat", None))
    lon = _finite(getattr(site, "lon", None))
    if not math.isfinite(lat) or not math.isfinite(lon) or not -90.0 <= lat <= 90.0:
        return None
    lon = ((lon + 180.0) % 360.0) - 180.0
    elev = _finite(getattr(site, "elev_m", None), 0.0)
    name = str(getattr(site, "name", "") or "")
    return lat, lon, elev, name


def _prepare_horizon(horizon) -> dict | None:
    """Normalise a ``terrain.terrain_horizon`` dict into plotting arrays.

    ``alt`` is the raw skyline ("规范判据", contains near-field single-pixel
    noise); ``alt_robust`` is a 5-point running median over the azimuth samples
    ("稳健天空线（人眼高+去噪）", the shape drawn as the main curve).
    """
    if not isinstance(horizon, dict):
        return None
    try:
        az = np.asarray(horizon.get("az"), dtype=float).ravel()
        alt = np.asarray(horizon.get("alt"), dtype=float).ravel()
    except (TypeError, ValueError):
        return None
    count = min(az.size, alt.size)
    if count < 2:
        return None
    az = az[:count]
    alt = alt[:count]
    good = np.isfinite(az) & np.isfinite(alt)
    if int(good.sum()) < 2:
        return None
    az = az[good]
    alt = alt[good]
    order = np.argsort(az)
    az = az[order]
    alt = alt[order]
    pad = np.pad(alt, 2, mode="edge")
    robust = np.median(np.lib.stride_tricks.sliding_window_view(pad, 5), axis=1)
    return {
        "az": az,
        "alt": alt,
        "alt_robust": robust,
        "horizon_max": float(np.max(alt)),
        "horizon_median": float(np.median(alt)),
        "ground_m": _finite(horizon.get("ground_m")),
        "radius_km": _finite(horizon.get("radius_km")),
        "dem": str(horizon.get("dem") or ""),
        "tiles": list(horizon.get("tiles") or []),
    }


def _skyline(az_deg, hz: dict, key: str = "alt") -> np.ndarray:
    """Interpolate the skyline at ``az_deg`` (handles the 0°/360° wrap)."""
    az = np.asarray(az_deg, dtype=float)
    values = np.asarray(hz[key], dtype=float)
    xp = np.concatenate([hz["az"] - 360.0, hz["az"], hz["az"] + 360.0])
    fp = np.concatenate([values, values, values])
    return np.interp(az % 360.0, xp, fp)


def _prepare_track(track, pass_obj) -> dict | None:
    """Normalise ``track`` (sky_track dict) or synthesise one from ``Pass``.

    A missing ``track`` is approximated from the pass rise/culm/set geometry:
    altitude follows ``max_alt · sin(πu)`` and azimuth is piecewise linear
    through rise → culminate → set.  This is only a fallback for callers that
    have a :class:`satocc.passes.Pass` but no sampled sky track.
    """
    if isinstance(track, dict):
        try:
            alt = np.asarray(track.get("alt"), dtype=float).ravel()
            az = np.asarray(track.get("az"), dtype=float).ravel()
        except (TypeError, ValueError):
            alt = az = np.empty(0)
        count = min(alt.size, az.size)
        if count >= 2:
            alt = alt[:count]
            az = az[:count]
            jd = track.get("jd")
            jd = np.asarray(jd, dtype=float).ravel() if jd is not None else None
            if jd is not None and jd.size != count:
                jd = jd[:count] if jd.size >= count else np.concatenate(
                    [jd, np.full(count - jd.size, np.nan)])
            good = np.isfinite(alt) & np.isfinite(az)
            if int(good.sum()) >= 2:
                return {
                    "jd": jd[good] if jd is not None else None,
                    "alt": alt[good],
                    "az": az[good] % 360.0,
                }
    if pass_obj is None:
        return None
    rise = _finite(getattr(pass_obj, "rise_jd", None))
    sett = _finite(getattr(pass_obj, "set_jd", None))
    max_alt = _finite(getattr(pass_obj, "max_alt", None))
    rise_az = _finite(getattr(pass_obj, "rise_az", None))
    culm_az = _finite(getattr(pass_obj, "culm_az", None))
    set_az = _finite(getattr(pass_obj, "set_az", None))
    if not all(math.isfinite(v) for v in (rise, sett, max_alt, rise_az, culm_az, set_az)):
        return None
    if sett <= rise or max_alt <= 0.0:
        return None
    n = 121
    u = np.linspace(0.0, 1.0, n)
    alt = max_alt * np.sin(math.pi * u)
    first_half = u <= 0.5
    az = np.where(first_half,
                  rise_az + (culm_az - rise_az) * np.clip(u / 0.5, 0.0, 1.0),
                  culm_az + (set_az - culm_az) * np.clip((u - 0.5) / 0.5, 0.0, 1.0))
    return {"jd": rise + u * (sett - rise), "alt": alt, "az": np.mod(az, 360.0)}


def _appearance_events(track, hz, ts, tz_hours: float):
    """First / last sampled instant where the satellite is above the skyline."""
    if not track or not hz:
        return None, None
    az = np.asarray(track["az"], dtype=float)
    alt = np.asarray(track["alt"], dtype=float)
    jd = track.get("jd")
    count = min(az.size, alt.size)
    if count < 2:
        return None, None
    visible = np.isfinite(alt) & (alt > _skyline(az, hz, "alt"))
    if not visible.any():
        return None, None
    i_first = int(np.argmax(visible))
    i_last = int(count - 1 - np.argmax(visible[::-1]))

    def _event(index: int) -> dict:
        stamp_jd = None
        if jd is not None and index < jd.size:
            stamp_jd = _finite(jd[index])
        local = _local_clock(ts, stamp_jd, tz_hours)
        return {
            "az": float(az[index]),
            "alt": float(alt[index]),
            "sky_alt": float(_skyline(az[index], hz, "alt")),
            "jd": stamp_jd,
            "local_datetime": local,
            "local_time": local.strftime("%H:%M:%S") if local is not None else None,
        }

    return _event(i_first), _event(i_last)


def _max_occlusion(hz) -> dict | None:
    """Azimuth of the highest terrain skyline (the "最大遮挡方位")."""
    if not hz:
        return None
    index = int(np.argmax(hz["alt"]))
    return {"az": float(hz["az"][index]), "alt": float(hz["alt"][index])}


# ---------------------------------------------------------------------------
# DEM sampling (panel a + profile d)
# ---------------------------------------------------------------------------

def _dem_key_count(keys) -> int:
    """Length of a DEM key container (lists, tuples and numpy arrays)."""
    if keys is None:
        return 0
    try:
        return int(len(keys))
    except TypeError:
        return 1


def _prepare_dem_keys(dem, dem_keys, hz, lat: float, lon: float,
                      radius_km: float):
    """Resolve the DEM tile keys without ever downloading anything.

    Returns ``(keys, reason)``; ``keys`` is ``None`` (plus a Chinese reason)
    when the panel cannot be drawn offline.
    """
    if dem is None:
        return None, "未传入 DEM 对象（dem）"
    keys = dem_keys
    if _dem_key_count(keys) == 0 and hz is not None and hz.get("tiles"):
        keys = hz["tiles"]
    if _dem_key_count(keys) == 0:
        required = getattr(dem, "required_keys", None)
        if callable(required):
            try:
                keys = required(lat, lon, radius_km)
            except Exception:
                keys = None
    if _dem_key_count(keys) == 0:
        return None, "缺少 DEM 瓦片键（dem_keys），为避免联网不自动 setup"
    keys = list(keys)
    # A cheap on-disk inventory check keeps the figure fully offline: both DEM
    # sources expose ``tile_path()``; a missing tile would otherwise make
    # terrain.TerrariumDem._build_mosaic() download it inside elevation().
    tile_path = getattr(dem, "tile_path", None)
    if callable(tile_path):
        try:
            missing = [key for key in keys
                       if not os.path.exists(tile_path(*key))]
        except Exception:
            missing = []
        if missing:
            return None, f"DEM 瓦片未缓存（缺 {len(missing)} 块，未联网下载）"
    return keys, None


def _forward_km(lat: float, lon: float, east_km, north_km):
    """Geodetic ``(lat, lon)`` of local east/north offsets [km]."""
    east = np.asarray(east_km, dtype=float)
    north = np.asarray(north_km, dtype=float)
    distance = np.hypot(east, north)
    azimuth = np.degrees(np.arctan2(east, north)) % 360.0
    lats, lons = terrain._forward(lat, lon, azimuth, distance)
    return np.asarray(lats, dtype=float), np.asarray(lons, dtype=float)


def _sample_elevation(dem, keys, lat: float, lon: float, east_km, north_km,
                      chunk: int = 60000) -> np.ndarray:
    """DEM elevation at local east/north offsets [km] (ocean → 0 m, voids NaN)."""
    shape = np.shape(east_km)
    lats, lons = _forward_km(lat, lon, np.asarray(east_km).ravel(),
                             np.asarray(north_km).ravel())
    heights = np.full(lats.size, np.nan, dtype=float)
    for start in range(0, lats.size, max(1, int(chunk))):
        stop = min(lats.size, start + chunk)
        values = np.asarray(
            dem.elevation(lats[start:stop], lons[start:stop], keys), dtype=float)
        heights[start:stop] = values.ravel()
    heights = np.where(heights < terrain.OCEAN_BELOW_M, 0.0, heights)
    return heights.reshape(shape)


def _dem_label(dem) -> str:
    try:
        describe = getattr(dem, "describe", None)
        text = describe() if callable(describe) else ""
    except Exception:
        text = ""
    if isinstance(dem, terrain.DemTiles):
        return "SRTM 1″"
    if "terrarium" in str(text).lower() or isinstance(dem, terrain.TerrariumDem):
        zoom = getattr(dem, "zoom", 13)
        return f"terrarium z{zoom}"
    return str(text) or "DEM"


def _median_filter_rows(values: np.ndarray, window: int = 5) -> np.ndarray:
    """5-point running median along the last axis (edge-padded)."""
    half = window // 2
    pad = np.pad(values, [(0, 0)] * (values.ndim - 1) + [(half, half)],
                 mode="edge")
    return np.median(np.lib.stride_tricks.sliding_window_view(pad, window, axis=-1),
                     axis=-1)


def _robust_skyline(dem, keys, lat: float, lon: float, radius_km: float,
                    ground_m: float, az_step_deg: float = 1.0):
    """DEM-computed "稳健天空线" for every azimuth (eye height + denoising).

    Samples every azimuth at :data:`PROFILE_STEP_M` spacing from the end of the
    near-field zone (:data:`PROFILE_NEAR_FIELD_M`) to ``radius_km``, applies the
    5-point (300 m) median filter and converts the median height to an
    elevation angle (eye height + Earth curvature).  This is the curve drawn as
    the main skyline in panel (b); ``horizon["alt"]`` stays the "规范判据".

    Returns ``(az, alt)`` or ``None`` when the DEM cannot be sampled.
    """
    az_step = float(max(0.25, az_step_deg))
    az = np.arange(0.0, 360.0, az_step)
    if az.size < 2:
        return None
    step = float(PROFILE_STEP_M)
    near = float(PROFILE_NEAR_FIELD_M)
    distances = np.arange(near + step, float(radius_km) * 1000.0 + step * 0.5, step)
    if distances.size < 8:
        return None
    az_grid, dist_km = np.meshgrid(az, distances / 1000.0, indexing="ij")
    east = dist_km * np.sin(np.radians(az_grid))
    north = dist_km * np.cos(np.radians(az_grid))
    try:
        heights = _sample_elevation(dem, keys, lat, lon, east, north)
    except Exception:
        return None
    if heights.ndim != 2 or int(np.isfinite(heights).sum()) < 0.4 * heights.size:
        return None
    # replace voids with the row median so the median filter can run
    row_median = np.nanmedian(heights, axis=1)
    heights = np.where(np.isfinite(heights), heights, row_median[:, None])
    smooth = _median_filter_rows(heights, 5)
    drop = (1.0 - terrain.REFRACTION_K) * distances ** 2 / (2.0 * terrain.EARTH_R)
    angles = np.degrees(np.arctan2(
        smooth - float(ground_m) - EYE_HEIGHT_M - drop, distances))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        sky = np.nanmax(angles, axis=1)
    dip = terrain.dip_angle_deg(ground_m)
    sky = np.where(np.isfinite(sky), sky, dip)
    return az, np.maximum(sky, dip)


def _interp_periodic(x_new, x, values, period: float = 360.0) -> np.ndarray:
    """Linear interpolation of a periodic curve (``x`` in any 0…period order)."""
    x = np.asarray(x, dtype=float)
    values = np.asarray(values, dtype=float)
    order = np.argsort(np.mod(x, period))
    x = np.mod(x[order], period)
    values = values[order]
    xp = np.concatenate([x - period, x, x + period])
    fp = np.concatenate([values, values, values])
    return np.interp(np.mod(np.asarray(x_new, dtype=float), period), xp, fp)


def _sample_profile(dem, keys, lat: float, lon: float, azimuth: float,
                    radius_km: float, ground_m: float) -> dict | None:
    """Terrain elevation-angle profile along ``azimuth`` (panel d).

    Samples at :data:`PROFILE_STEP_M` spacing, ignores the nearest
    :data:`PROFILE_NEAR_FIELD_M`, median-filters over 5 samples (300 m) and
    converts to an elevation angle using the eye height and Earth curvature.
    """
    step = float(PROFILE_STEP_M)
    near = float(PROFILE_NEAR_FIELD_M)
    distances = np.arange(near + step, radius_km * 1000.0 + step * 0.5, step)
    if distances.size < 8:
        return None
    east = distances / 1000.0 * math.sin(math.radians(azimuth))
    north = distances / 1000.0 * math.cos(math.radians(azimuth))
    try:
        heights = _sample_elevation(dem, keys, lat, lon, east, north)
    except Exception:
        return None
    finite = np.isfinite(heights)
    if int(finite.sum()) < max(8, int(0.55 * heights.size)):
        return None
    if not finite.all():
        heights = np.where(finite, heights, float(np.nanmedian(heights)))
    smooth = _median_filter_rows(heights, 5)
    drop = (1.0 - terrain.REFRACTION_K) * distances ** 2 / (2.0 * terrain.EARTH_R)
    angles = np.degrees(np.arctan2(
        smooth - float(ground_m) - EYE_HEIGHT_M - drop, distances))
    index = int(np.argmax(angles))
    ridge = {
        "az": float(azimuth) % 360.0,
        "distance_km": float(distances[index] / 1000.0),
        "elevation_m": float(smooth[index]),
        "angle_deg": float(angles[index]),
        "east_km": float(east[index]),
        "north_km": float(north[index]),
    }
    return {
        "az": float(azimuth) % 360.0,
        "distance_km": distances / 1000.0,
        "elevation_m": smooth,
        "angle_deg": angles,
        "ridge": ridge,
    }


# ---------------------------------------------------------------------------
# generic drawing helpers
# ---------------------------------------------------------------------------

def _style_spines(ax, colour: str = "#c3cad1") -> None:
    for spine in ax.spines.values():
        spine.set_color(colour)
        spine.set_linewidth(0.6)


def _style_panel(ax) -> None:
    """Axis styling shared by panels (b), (c), (d)."""
    ax.tick_params(labelsize=TICK_FONTSIZE, colors=MUTED, length=2.2, pad=2,
                   width=0.6)
    _style_spines(ax)
    ax.grid(True, color=GRID, lw=0.5, alpha=0.9)
    ax.set_axisbelow(True)


def _placeholder(ax, text: str, fontsize: float = 8.0) -> None:
    """Chinese placeholder for a panel whose data is unavailable."""
    ax.set_xticks([])
    ax.set_yticks([])
    _style_spines(ax)
    ax.text(0.5, 0.5, text, ha="center", va="center", fontsize=float(fontsize),
            color="#7a8794", transform=ax.transAxes, wrap=True, zorder=10)


def _bearing_xy(azimuth: float, distance_km: float):
    """Local (east, north) offset [km] at a compass bearing."""
    angle = math.radians(float(azimuth))
    return distance_km * math.sin(angle), distance_km * math.cos(angle)


def _scale_bar_length(radius_km: float) -> float:
    for candidate in (20.0, 10.0, 5.0, 2.0, 1.0):
        if candidate <= 0.45 * 2.0 * radius_km:
            return candidate
    return max(0.5, radius_km * 0.2)


# ---------------------------------------------------------------------------
# panel (a): hillshaded terrain map
# ---------------------------------------------------------------------------

def _render_terrain_panel(ax, cax, lat: float, lon: float, radius_km: float,
                          dem, keys, dem_label: str, satellite: str,
                          body_cn: str, elevation_m: float,
                          ridge: dict | None, first: dict | None,
                          last: dict | None,
                          max_occ: dict | None) -> dict | None:
    """Draw the square hillshaded DEM map; returns stats or ``None``."""
    from matplotlib.cm import ScalarMappable
    from matplotlib.colors import LightSource, Normalize
    from matplotlib.patches import Circle, Rectangle

    radius = float(radius_km)
    n = int(TERRAIN_SAMPLES)
    east_km = np.linspace(-radius, radius, n)
    north_km = np.linspace(-radius, radius, n)
    east, north = np.meshgrid(east_km, north_km)
    elevation = _sample_elevation(dem, keys, lat, lon, east, north)
    coverage = float(np.isfinite(elevation).mean()) if elevation.size else 0.0
    if coverage <= 0.0:
        _placeholder(ax, "DEM 高程全为空（全 NaN）\n无法绘制地形晕渲")
        ax.set_title(f"(a) 观测点周边 {radius:g} km 地形晕渲 + 等高线（{dem_label}）",
                     fontsize=PANEL_FONTSIZE, color=TEXT, pad=4)
        return None
    if coverage < 0.55:
        _placeholder(ax, f"DEM 覆盖不足（{100.0 * (1.0 - coverage):.0f}% 空洞）\n"
                         "无法绘制地形晕渲")
        ax.set_title(f"(a) 观测点周边 {radius:g} km 地形晕渲 + 等高线（{dem_label}）",
                     fontsize=PANEL_FONTSIZE, color=TEXT, pad=4)
        return None
    if coverage < 1.0:
        elevation = np.where(np.isfinite(elevation), elevation,
                             float(np.nanmedian(elevation)))
    lo = float(np.min(elevation))
    hi = float(np.max(elevation))
    relief = max(hi - lo, 1e-9)

    # hypsometric tint + NW hillshade -------------------------------------
    vmin = 0.0
    vmax = max(1000.0, hi + 0.02 * relief)
    dx = 2.0 * radius * 1000.0 / max(n - 1, 1)
    dy = dx
    grad_y, grad_x = np.gradient(elevation, dy, dx)
    slope_typical = float(np.percentile(np.hypot(grad_x, grad_y), 90.0))
    vert_exag = float(np.clip(0.18 / max(slope_typical, 1e-9), 1.0, 40.0))
    light = LightSource(azdeg=315.0, altdeg=45.0)      # NW illumination
    rgb = light.shade(np.flipud(elevation), cmap=minimap.terrain_colormap(),
                      vmin=vmin, vmax=vmax, blend_mode="soft",
                      vert_exag=vert_exag, dx=dx, dy=dy, fraction=1.0)
    ax.set_facecolor("#eef2f5")
    ax.imshow(np.flipud(rgb), extent=(-radius, radius, -radius, radius),
              origin="lower", aspect="equal", interpolation="bilinear", zorder=1)
    ax.set_xlim(-radius, radius)
    ax.set_ylim(-radius, radius)
    ax.set_xticks([])
    ax.set_yticks([])
    _style_spines(ax)

    # contours ------------------------------------------------------------
    step = 200.0
    for candidate in (2.0, 5.0, 10.0, 20.0, 25.0, 50.0, 100.0, 200.0):
        step = candidate
        if relief / candidate <= 8.0:
            break
    levels = np.arange(math.ceil(lo / step) * step, hi + step * 0.001, step)
    if levels.size >= 2:
        try:
            contour = ax.contour(east, north, elevation, levels=levels,
                                 colors="#3b2f22", linewidths=0.25, alpha=0.55,
                                 zorder=2)
            labels = ax.clabel(contour, inline=True, fontsize=4.0,
                               fmt=lambda value: f"{value:g}", inline_spacing=2)
            for label in labels:
                label.set_color("#3b2f22")
                label.set_zorder(2.5)
        except Exception:
            pass

    # distance rings + azimuth labels -------------------------------------
    rings = [value for value in (5.0, 10.0, 20.0, 30.0) if value <= radius * 0.999]
    if not rings or abs(rings[-1] - radius) > 1e-6:
        rings.append(radius)
    label_bearing = 135.0
    for ring in rings:
        ax.add_patch(Circle((0.0, 0.0), ring, fill=False, ec="#40352a", lw=1.5,
                            alpha=0.42, zorder=2.8))
        ax.add_patch(Circle((0.0, 0.0), ring, fill=False, ec="#fff3c4", lw=0.9,
                            ls=(0, (3.2, 2.2)), zorder=2.9))
        text_e, text_n = _bearing_xy(label_bearing, ring)
        ax.text(text_e, text_n, f"{ring:g} km", fontsize=5.4, color="#3b3026",
                ha="center", va="center", zorder=4,
                bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="none",
                          alpha=0.72))
    for azimuth in range(0, 360, 45):
        text_e, text_n = _bearing_xy(azimuth, radius * 0.935)
        label = "0°（北）" if azimuth == 0 else f"{azimuth}°"
        ax.text(text_e, text_n, label, fontsize=5.8, color="#f7fbff",
                ha="center", va="center", zorder=8,
                bbox=dict(boxstyle="round,pad=0.14", fc="#20303f", ec="none",
                          alpha=0.55), fontweight="bold")

    # scale bar (axes fraction so it always matches the ground scale) -----
    bar_km = _scale_bar_length(radius)
    bar_frac = bar_km / (2.0 * radius)
    x0, y0 = 0.66, 0.055
    ax.add_patch(Rectangle((x0, y0), bar_frac / 2.0, 0.012, transform=ax.transAxes,
                           fc="#20303f", ec="none", zorder=7))
    ax.add_patch(Rectangle((x0 + bar_frac / 2.0, y0), bar_frac / 2.0, 0.012,
                           transform=ax.transAxes, fc="#f5f8fa", ec="#20303f",
                           lw=0.4, zorder=7))
    ax.text(x0 + bar_frac / 2.0, y0 + 0.024, f"{bar_km:g} km", fontsize=5.4,
            color="#20303f", ha="center", va="bottom", zorder=7,
            transform=ax.transAxes,
            bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none",
                      alpha=0.7))

    # north arrow ---------------------------------------------------------
    ax.annotate("", xy=(0.945, 0.935), xytext=(0.945, 0.855),
                xycoords="axes fraction", textcoords="axes fraction",
                arrowprops=dict(arrowstyle="-|>", color="#f7fbff", lw=1.0,
                                mutation_scale=8), zorder=8)
    ax.text(0.945, 0.955, "N", transform=ax.transAxes, fontsize=6.4,
            color="#f7fbff", ha="center", va="center", fontweight="bold",
            zorder=8, bbox=dict(boxstyle="circle,pad=0.16", fc="#20303f",
                                ec="none", alpha=0.62))

    # observer ------------------------------------------------------------
    ax.plot([0.0], [0.0], marker="*", ms=14, color="#e03131",
            markeredgecolor="white", markeredgewidth=0.7, zorder=9,
            linestyle="none")
    ax.plot([0.0], [0.0], marker="o", ms=5.0, mfc="none", mec="#e03131",
            mew=1.0, zorder=9, linestyle="none")
    site_text = (f"{abs(lat):.4f}°{'N' if lat >= 0 else 'S'}, "
                 f"{abs(lon):.4f}°{'E' if lon >= 0 else 'W'}")
    ax.annotate(f"观测点 {site_text}\n高程 {elevation_m:.0f} m + 人眼 1.6 m",
                xy=(0.0, 0.0), xytext=(-16, -36),
                textcoords="offset points", fontsize=6.2, color="#20303f",
                zorder=10, ha="right", va="center",
                arrowprops=dict(arrowstyle="-", color="#e03131", lw=0.7,
                                shrinkA=0, shrinkB=4),
                bbox=dict(boxstyle="round,pad=0.22", fc="white", ec="#e03131",
                          lw=0.5, alpha=0.88))

    # approximate km per display point, used to place the crowded annotations
    try:
        fig_width_in = float(ax.get_figure().get_size_inches()[0])
        axes_width_in = float(ax.get_position().width) * fig_width_in
        km_per_point = 2.0 * radius / max(axes_width_in * 72.0, 1e-6)
    except Exception:                       # pragma: no cover - exotic figures
        km_per_point = 2.0 * radius / 554.0

    # appearance / disappearance / blocked azimuths -----------------------
    arrow_specs = []
    if first is not None:
        arrow_specs.append(("first", first["az"],
                            f"首次可观测\nA={_deg_text(first['az'])}\nE={_deg_text(first['alt'])}",
                            FIRST_COLOUR, 0.78))
    if last is not None and (first is None or abs(
            ((last["az"] - first["az"]) + 180.0) % 360.0 - 180.0) > 2.0):
        arrow_specs.append(("last", last["az"],
                            f"消失方位\nA={_deg_text(last['az'])}",
                            LAST_COLOUR, 0.78))
    if max_occ is not None:
        arrow_specs.append(("block", max_occ["az"],
                            f"最大遮挡方位\nA={_deg_text(max_occ['az'])}",
                            BLOCK_COLOUR, 0.56))
    label_anchors = [(-16.0 * km_per_point, -36.0 * km_per_point)]
    for tag, azimuth, label, colour, label_dist in arrow_specs:
        end_e, end_n = _bearing_xy(azimuth, radius * 0.90)
        ax.annotate("", xy=(end_e, end_n), xytext=(0.0, 0.0),
                    arrowprops=dict(arrowstyle="-|>", color=colour, lw=1.9,
                                    mutation_scale=13, shrinkA=2, shrinkB=1,
                                    alpha=0.95), zorder=7)
        text_e, text_n = _bearing_xy(azimuth, radius * label_dist)
        label_anchors.append((text_e, text_n))
        ax.text(text_e, text_n, label, fontsize=6.0, color=colour,
                ha="center", va="center", zorder=10, linespacing=1.15,
                fontweight="bold" if tag != "block" else "normal",
                bbox=dict(boxstyle="round,pad=0.22", fc="white", ec=colour,
                          lw=0.7, alpha=0.9))
    for azimuth in range(0, 360, 45):
        label_anchors.append(_bearing_xy(azimuth, radius * 0.935))

    # blocking ridge on the appearance azimuth ----------------------------
    if ridge is not None:
        ax.plot([ridge["east_km"]], [ridge["north_km"]], marker="^", ms=9,
                color=RIDGE_COLOUR, markeredgecolor="#6b4b00",
                markeredgewidth=0.7, zorder=9, linestyle="none")
        # place the (long) ridge label where it collides least with the site
        # label, the three azimuth labels and the 8 compass badges; the text
        # box always grows towards the map centre so it stays inside the panel
        half_w, half_h = 5.0, 1.2
        best, best_score = None, -1e9
        candidates = ((5, 0), (-5, 0), (5, 4), (-5, 4), (5, -4), (-5, -4),
                      (0, 5.5), (0, -5.5), (5, 8), (-5, 8), (5, -8), (-5, -8),
                      (9, 0), (-9, 0), (0, 10), (0, -10))
        for offset_e, offset_n in candidates:
            cand_e = ridge["east_km"] + offset_e
            cand_n = ridge["north_km"] + offset_n
            if abs(cand_e) > radius - 0.5 or abs(cand_n) > radius - 0.5:
                continue
            align = "left" if offset_e > 0 else ("right" if offset_e < 0
                                                 else "center")
            if align == "left":
                box = (cand_e, cand_e + 2.0 * half_w)
            elif align == "right":
                box = (cand_e - 2.0 * half_w, cand_e)
            else:
                box = (cand_e - half_w, cand_e + half_w)
            if box[1] > radius * 0.99 or box[0] < -radius * 0.99:
                continue
            if cand_n - half_h < -radius * 0.99 or cand_n + half_h > radius * 0.99:
                continue
            score = min(math.hypot(cand_e - ax_, cand_n - an_)
                        for ax_, an_ in label_anchors)
            score += 0.03 * (radius - math.hypot(cand_e, cand_n))
            if score > best_score:
                best, best_score = (cand_e, cand_n, align), score
        if best is None:
            best = (ridge["east_km"],
                    max(-radius * 0.8, min(radius * 0.8,
                                           ridge["north_km"] + 10.0)),
                    "center")
        ax.annotate(
            f"遮挡山脊（天空线 {ridge['angle_deg']:.2f}°）\n"
            f"距 {ridge['distance_km']:.1f} km / 高程 {ridge['elevation_m']:.0f} m",
            xy=(ridge["east_km"], ridge["north_km"]),
            xytext=(best[0], best[1]), textcoords="data", fontsize=5.6,
            color="#5a4300", ha=best[2], va="center", zorder=10,
            linespacing=1.12, annotation_clip=False,
            arrowprops=dict(arrowstyle="-", color="#8a6b00", lw=0.6),
            bbox=dict(boxstyle="round,pad=0.18", fc="#fff8dc", ec="#c9a227",
                      lw=0.4, alpha=0.9))

    # colour bar ----------------------------------------------------------
    if cax is not None:
        mappable = ScalarMappable(norm=Normalize(vmin=vmin, vmax=vmax),
                                  cmap=minimap.terrain_colormap())
        mappable.set_array(np.array([vmin, vmax]))
        bar = cax.get_figure().colorbar(mappable, cax=cax, orientation="vertical")
        bar.set_label("地形高度（m, EGM96）", fontsize=7.2, color=TEXT, labelpad=2)
        bar.ax.tick_params(labelsize=TICK_FONTSIZE, colors=MUTED, length=2.0,
                           width=0.6)
        bar.outline.set_edgecolor("#c3cad1")
        bar.outline.set_linewidth(0.5)

    # title + credit ------------------------------------------------------
    ax.set_title(f"(a) 观测点周边 {radius:g} km 地形晕渲 + 等高线（{dem_label}）",
                 fontsize=PANEL_FONTSIZE, color=TEXT, pad=4)
    credit = (f"{dem_label}｜{satellite}·{body_cn}｜高程 {lo:.0f}–{hi:.0f} m"
              f"｜等高线 {step:g} m")
    ax.text(-radius + 0.02 * 2.0 * radius, -radius + 0.03 * 2.0 * radius,
            credit, fontsize=5.0, color=TEXT, ha="left", va="bottom", zorder=11,
            bbox=dict(boxstyle="round,pad=0.18", fc="white", ec="none",
                      alpha=0.72))
    return {
        "vmin": vmin,
        "vmax": vmax,
        "lo": lo,
        "hi": hi,
        "contour_step": step,
        "vert_exag": vert_exag,
        "coverage": coverage,
        "site_elevation_m": float(elevation_m),
    }


# ---------------------------------------------------------------------------
# panel (b): skyline for every azimuth
# ---------------------------------------------------------------------------

def _render_horizon_panel(ax, hz, first, last, max_occ) -> None:
    from matplotlib.lines import Line2D

    dense = np.linspace(0.0, 360.0, 721)
    raw = _skyline(dense, hz, "alt")
    robust = _skyline(dense, hz, "alt_robust")

    low = min(0.0, float(np.min(raw))) - 0.35
    high = max(0.8, float(np.max(raw))) * 1.12 + 0.35
    ax.fill_between(dense, low, robust, color=SKY_FILL, alpha=0.95, lw=0,
                    zorder=1)
    ax.plot(dense, robust, color=SKY_LINE, lw=1.7, zorder=3,
            label="稳健天空线（人眼高+去噪）")
    ax.plot(dense, raw, color=SKY_RAW, lw=0.9, alpha=0.9, zorder=2,
            label="规范判据（含近场噪声）")
    ax.axhline(0.0, color="#8f9aa5", lw=0.8, ls=(0, (4.0, 3.0)), zorder=2)
    markers = []
    if first is not None:
        markers.append((first["az"], FIRST_COLOUR, "首次出现"))
    if max_occ is not None:
        markers.append((max_occ["az"], BLOCK_COLOUR, "最大遮挡"))
    if last is not None and (first is None or abs(
            ((last["az"] - first["az"]) + 180.0) % 360.0 - 180.0) > 2.0):
        markers.append((last["az"], LAST_COLOUR, "消失"))
    for azimuth, colour, label in markers:
        ax.axvline(azimuth, color=colour, lw=1.1, ls=(0, (3.0, 2.2)), zorder=4)
        ax.text(azimuth, high - 0.04 * (high - low), f"{label} A={azimuth:.1f}°",
                rotation=90, fontsize=5.4, color=colour, ha="right", va="top",
                zorder=6, bbox=dict(boxstyle="round,pad=0.12", fc="white",
                                    ec="none", alpha=0.65))
    ax.set_xlim(0.0, 360.0)
    ax.set_ylim(low, high)
    ax.set_xticks(np.arange(0.0, 360.1, 45.0))
    ax.set_xticklabels(["0°", "45°", "90°", "135°", "180°", "225°", "270°",
                        "315°", "360°"])
    ax.set_xlabel("方位角（°）", fontsize=AXIS_LABEL_FONTSIZE, color=TEXT, labelpad=1)
    ax.set_ylabel("天空线仰角（°）", fontsize=AXIS_LABEL_FONTSIZE, color=TEXT,
                  labelpad=1)
    _style_panel(ax)
    handles = [
        Line2D([0], [0], color=SKY_LINE, lw=1.7,
               label="稳健天空线（人眼高+去噪）"),
        Line2D([0], [0], color=SKY_RAW, lw=0.9,
               label="规范判据（含近场噪声）"),
        Line2D([0], [0], color="#8f9aa5", lw=0.8, ls=(0, (4.0, 3.0)),
               label="0° 水平参考线"),
    ]
    ax.legend(handles=handles, loc="upper right", fontsize=5.4, framealpha=0.92,
              borderpad=0.35, handlelength=1.6, labelspacing=0.3)
    ax.set_title("(b) 各方位天空线：卫星仰角须高于此线才可见", fontsize=PANEL_FONTSIZE,
                 color=TEXT, pad=4)


# ---------------------------------------------------------------------------
# panel (c): appearance-azimuth sector
# ---------------------------------------------------------------------------

def _track_in_sector(track, centre_az: float, half_width: float):
    """Track samples re-expressed in the unwrapped sector window.

    Returns ``(x_deg, alt, inside)`` where ``x_deg`` is the unwrapped azimuth
    (``centre ± half_width``) and ``inside`` marks samples in the window.
    """
    az = np.asarray(track["az"], dtype=float)
    alt = np.asarray(track["alt"], dtype=float)
    relative = (az - centre_az + 180.0) % 360.0 - 180.0
    inside = np.abs(relative) <= half_width
    return centre_az + relative, alt, inside


def _sector_crossing(x_deg, alt, hz) -> dict | None:
    """First sample where the satellite rises above the raw skyline.

    Uses ``horizon["alt"]`` (the "规范判据") so the marker agrees exactly with
    the first-observable event computed for the title / return value.
    """
    sky = _skyline(x_deg, hz, "alt")
    with np.errstate(invalid="ignore"):
        above = np.isfinite(alt) & (alt > sky)
    if not above.any():
        return None
    index = int(np.argmax(above))
    crossing = {
        "az": float(x_deg[index]),
        "alt": float(alt[index]),
        "sky": float(sky[index]),
        "index": index,
    }
    if index > 0 and math.isfinite(alt[index - 1]):
        f0 = float(alt[index - 1] - sky[index - 1])
        f1 = float(alt[index] - sky[index])
        if f0 < 0.0 < f1:
            fraction = -f0 / (f1 - f0)
            crossing["az"] = float(x_deg[index - 1]
                                   + fraction * (x_deg[index] - x_deg[index - 1]))
            crossing["alt"] = float(alt[index - 1]
                                    + fraction * (alt[index] - alt[index - 1]))
            crossing["sky"] = float(crossing["alt"])
    return crossing


def _render_sector_panel(ax, hz, centre_az: float, first, track,
                         satellite: str) -> dict | None:
    from matplotlib.lines import Line2D

    half = float(SECTOR_HALF_WIDTH_DEG)
    x_lo, x_hi = centre_az - half, centre_az + half
    dense = np.linspace(x_lo, x_hi, 401)
    sky = _skyline(dense, hz, "alt_robust")
    raw = _skyline(dense, hz, "alt")
    low = min(0.0, float(np.min(sky))) - 0.35
    high = max(0.6, float(np.max(sky))) + 0.6

    track_info = None
    track_present = False
    if track is not None:
        x_track, alt_track, inside = _track_in_sector(track, centre_az, half)
        if int(inside.sum()) >= 2:
            track_present = True
            x_in = np.where(inside, x_track, np.nan)
            # the grey "blocked" area follows the 规范判据 (raw horizon), i.e.
            # exactly the criterion used for the first/last-observable events
            sky_track = _skyline(x_track, hz, "alt")
            with np.errstate(invalid="ignore"):
                blocked = inside & np.isfinite(alt_track) & (alt_track < sky_track)
            blocked_x = np.where(blocked, x_in, np.nan)
            finite_vals = np.concatenate([sky[np.isfinite(sky)],
                                          alt_track[inside & np.isfinite(alt_track)]])
            if finite_vals.size:
                high = max(high, float(np.max(finite_vals)) + 0.6)
            if blocked.any():
                ax.fill_between(blocked_x, alt_track, sky_track, where=blocked,
                                color=BLOCKED_FILL, alpha=0.55, lw=0,
                                zorder=3)
            ax.plot(x_in, alt_track, color=TRACK_COLOUR, lw=1.7, zorder=4,
                    label=f"{satellite} 仰角轨迹")
            # first observable crossing inside the sector
            crossing = _sector_crossing(x_track[inside], alt_track[inside], hz)
            if crossing is not None:
                crossing["az"] = float(crossing["az"])
                marker_az, marker_alt = crossing["az"], crossing["alt"]
                label_az, label_alt = crossing["az"], crossing["alt"]
                # keep the label numerically identical to the title / returned
                # event (the crossing interpolation can differ in the last 0.1°)
                if (first is not None
                        and abs(((first["az"] - crossing["az"] + 180.0) % 360.0)
                                - 180.0) < 3.0):
                    label_az, label_alt = first["az"], first["alt"]
                    marker_az, marker_alt = first["az"], first["alt"]
                ax.plot([marker_az], [marker_alt], marker="o", ms=8.5,
                        mfc=FIRST_COLOUR, mec="white", mew=1.0, zorder=6,
                        linestyle="none")
                ax.axvline(marker_az, color=FIRST_COLOUR, lw=1.0,
                           ls=(0, (3.0, 2.2)), zorder=2.5)
                ax.annotate(
                    f"首次可观测 A={label_az:.1f}° E={label_alt:.1f}°",
                    xy=(marker_az, marker_alt), xytext=(10, 14),
                    textcoords="offset points", fontsize=5.6,
                    color=FIRST_COLOUR, ha="left", va="bottom", zorder=8,
                    arrowprops=dict(arrowstyle="-", color=FIRST_COLOUR, lw=0.6),
                    bbox=dict(boxstyle="round,pad=0.16", fc="white", ec=FIRST_COLOUR,
                              lw=0.4, alpha=0.9))
                track_info = {"first_in_sector": crossing}
    if not track_present:
        ax.text(0.5, 0.06, "本次无过境轨迹：仅显示地形天空线", transform=ax.transAxes,
                fontsize=6.2, color=MUTED, ha="center", va="bottom",
                bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="#d5dbe2",
                          lw=0.4, alpha=0.85))
    ax.fill_between(dense, low, sky, color=SKY_FILL, alpha=0.95, lw=0,
                    zorder=1)
    ax.plot(dense, sky, color=SKY_LINE, lw=1.5, zorder=2,
            label="稳健天空线")
    ax.plot(dense, raw, color=SKY_RAW, lw=0.9, alpha=0.9, zorder=2)
    ax.axhline(0.0, color="#8f9aa5", lw=0.8, ls=(0, (4.0, 3.0)), zorder=2)

    # most-blocked azimuth *inside this zoom window* (terrain property)
    index = int(np.argmax(sky))
    block_az, block_alt = float(dense[index]), float(sky[index])
    ax.axvline(block_az, color=BLOCK_COLOUR, lw=1.0, ls=(0, (3.0, 2.2)),
               zorder=2.5)
    ax.plot([block_az], [block_alt], marker="v", ms=8, mfc=BLOCK_COLOUR,
            mec="white", mew=0.9, zorder=6, linestyle="none")
    if block_az > x_lo + 0.72 * (x_hi - x_lo):
        block_offset, block_align = (-9, 8), "right"
    elif block_az < x_lo + 0.28 * (x_hi - x_lo):
        block_offset, block_align = (9, 8), "left"
    else:
        block_offset, block_align = (9, 8), "left"
    ax.annotate(f"最大遮挡 A={block_az:.1f}°", xy=(block_az, block_alt),
                xytext=block_offset, textcoords="offset points", fontsize=5.6,
                color=BLOCK_COLOUR, ha=block_align, va="bottom", zorder=8,
                arrowprops=dict(arrowstyle="-", color=BLOCK_COLOUR, lw=0.6),
                bbox=dict(boxstyle="round,pad=0.16", fc="white", ec=BLOCK_COLOUR,
                          lw=0.4, alpha=0.9))

    ax.set_xlim(x_lo, x_hi)
    ax.set_ylim(low, high)
    tick_step = 15.0
    ticks = np.arange(math.ceil(x_lo / tick_step) * tick_step, x_hi + 1e-6,
                      tick_step)
    ax.set_xticks(ticks)
    ax.set_xticklabels([f"{int(round(value % 360.0))}°" for value in ticks])
    ax.set_xlabel("方位角（°）", fontsize=AXIS_LABEL_FONTSIZE, color=TEXT, labelpad=1)
    ax.set_ylabel("仰角（°）", fontsize=AXIS_LABEL_FONTSIZE, color=TEXT, labelpad=1)
    _style_panel(ax)
    handles = [
        Line2D([0], [0], color=SKY_LINE, lw=1.5, label="地形天空线"),
        Line2D([0], [0], color=SKY_RAW, lw=0.9, label="规范判据"),
    ]
    if track_present:
        handles.append(Line2D([0], [0], color=TRACK_COLOUR, lw=1.7,
                              label=f"{satellite} 仰角轨迹"))
        handles.append(Line2D([0], [0], color=BLOCKED_FILL, lw=5, alpha=0.55,
                              label="被地形遮挡"))
    ax.legend(handles=handles, loc="upper left", fontsize=5.2, framealpha=0.92,
              borderpad=0.32, handlelength=1.5, labelspacing=0.25)
    ax.set_title(f"(c) 出现方位扇区（A-40° … A+40°，A={centre_az:.1f}°）放大",
                 fontsize=PANEL_FONTSIZE, color=TEXT, pad=4)
    return track_info


# ---------------------------------------------------------------------------
# panel (d): terrain elevation-angle profile
# ---------------------------------------------------------------------------

def _render_profile_panel(ax, profile, centre_az: float, first,
                          reason: str | None = None) -> None:
    if profile is None:
        _placeholder(ax, "出现方位的地形仰角剖面不可用\n" + (reason or "DEM 数据缺失"))
        ax.set_title("(d) 出现方位的地形仰角剖面（60 m 步长、5 点中值去噪）",
                     fontsize=PANEL_FONTSIZE, color=TEXT, pad=4)
        return
    distance = np.asarray(profile["distance_km"], dtype=float)
    angle = np.asarray(profile["angle_deg"], dtype=float)
    low = min(0.0, float(np.min(angle))) - 0.18
    high = max(0.12, float(np.max(angle))) + 0.22
    ax.fill_between(distance, low, angle, color="#e6d3b7", alpha=0.95, lw=0,
                    zorder=1)
    ax.plot(distance, angle, color="#8a5a28", lw=1.6, zorder=3)
    ax.axhline(0.0, color="#8f9aa5", lw=0.8, ls=(0, (4.0, 3.0)), zorder=2)
    ridge = profile.get("ridge")
    if ridge is not None:
        ax.plot([ridge["distance_km"]], [ridge["angle_deg"]], marker="^", ms=9,
                color=RIDGE_COLOUR, markeredgecolor="#6b4b00",
                markeredgewidth=0.7, zorder=6, linestyle="none")
        to_the_left = ridge["distance_km"] > 0.55 * float(np.max(distance))
        ax.annotate(
            f"遮挡山脊（距 {ridge['distance_km']:.1f} km / "
            f"{ridge['elevation_m']:.0f} m / {ridge['angle_deg']:.2f}°）",
            xy=(ridge["distance_km"], ridge["angle_deg"]),
            xytext=(-14, 12) if to_the_left else (14, 12),
            textcoords="offset points", fontsize=6.0,
            color="#5a4300", ha="right" if to_the_left else "left",
            va="bottom", zorder=8,
            arrowprops=dict(arrowstyle="-", color="#8a6b00", lw=0.6),
            bbox=dict(boxstyle="round,pad=0.18", fc="#fff8dc", ec="#c9a227",
                      lw=0.4, alpha=0.9))
    ax.text(0.012, 0.92, f"出现方位 A={centre_az:.1f}°" +
            ("（首次可观测方位）" if first is not None else "（最大遮挡方位）"),
            transform=ax.transAxes, fontsize=5.8, color=MUTED, ha="left",
            va="top")
    ax.set_xlim(0.0, float(np.max(distance)))
    ax.set_ylim(low, high)
    ax.set_xlabel("距观测点距离（km）", fontsize=AXIS_LABEL_FONTSIZE, color=TEXT,
                  labelpad=1)
    ax.set_ylabel("地形仰角（°）", fontsize=AXIS_LABEL_FONTSIZE, color=TEXT,
                  labelpad=1)
    _style_panel(ax)
    ax.set_title("(d) 出现方位的地形仰角剖面（60 m 步长、5 点中值去噪）",
                 fontsize=PANEL_FONTSIZE, color=TEXT, pad=4)


# ---------------------------------------------------------------------------
# title / footnote
# ---------------------------------------------------------------------------

def _site_coordinate_text(lat: float, lon: float) -> str:
    return (f"{abs(lat):.4f}°{'N' if lat >= 0 else 'S'}, "
            f"{abs(lon):.4f}°{'E' if lon >= 0 else 'W'}")


def _build_title(lat: float, lon: float, elevation_m: float, first,
                 max_occ, satellite: str, body_cn: str,
                 track_present: bool) -> str:
    site_part = (f"观测点 {_site_coordinate_text(lat, lon)}"
                 f"（高程 {elevation_m:.0f} m + 人眼 1.6 m）")
    if first is not None:
        stamp = first.get("local_time")
        time_part = f"（本地时间 {stamp}）" if stamp else ""
        return (f"卫星出现方位地形判读图：{site_part} | 首次可观测 "
                f"A={first['az']:.1f}°，E={first['alt']:.1f}°{time_part}")
    if max_occ is not None:
        if track_present:
            why = "该过境全程被地形遮挡"
        else:
            why = "无过境轨迹"
        return (f"卫星出现方位地形判读图：{site_part} | {why}，"
                f"最大遮挡方位 A={max_occ['az']:.1f}°")
    return (f"卫星出现方位地形判读图：{site_part} | 无地形天空线数据"
            f"（{satellite}·{body_cn}）")


# ---------------------------------------------------------------------------
# public API
# ---------------------------------------------------------------------------

def draw_terrain_view(fig, ctx: dict) -> dict:
    """在 ``fig`` 上绘制「卫星出现方位地形判读图」（清空重画，不抛数据异常）。

    Parameters
    ----------
    fig : matplotlib.figure.Figure
        目标 figure（嵌入式 GUI 的画布对象即可）。函数会先 ``fig.clear()``
        再按 16.2×10.5 in 的标准画布布局重画；若传入的还是 matplotlib 默认
        6.4×4.8 in 画布，会自动放大。
    ctx : dict
        调用上下文，键如下（``.get`` 方式读取，全部可选但一般都会给）：

        ``ts``
            ``skyfield`` timescale，用于把 JD 转成本地时刻。
        ``site``
            ``satocc.passes.Site`` 风格对象（``.lat`` / ``.lon`` /
            ``.elev_m`` / ``.name`` 可选）。缺失或无效时整图只画占位提示。
        ``horizon``
            ``satocc.terrain.terrain_horizon`` 返回的 dict
            （``az``、``alt``、``ground_m``、``horizon_max``、
            ``horizon_median``、``radius_km``、``dem``、``tiles``）。
        ``dem``
            ``terrain.DemTiles`` / ``terrain.TerrariumDem`` 实例（已 setup 过）。
        ``dem_keys``
            DEM setup 返回的瓦片键列表（可为 ``None``，此时回退到
            ``horizon["tiles"]``；再不行则用 ``dem.required_keys``，
            但绝不下载）。
        ``radius_km``
            地形半径 km，默认 30（同时决定面板 (a) 的正方形边长 2×radius）。
        ``tz_hours``
            本地时区小时数（如北京 8.0）。
        ``data_dir``
            项目数据目录（当前实现只需要 DEM 由调用方传入，保留以备将来）。
        ``pass_obj``
            ``satocc.passes.Pass``（无过境时 ``None``）。仅在 ``track``
            缺失时用来合成一条近似轨迹。
        ``track``
            ``PassPredictor.sky_track`` 的 dict（含 ``alt`` / ``az`` / ``jd``，
            可选 ``body_alt`` / ``body_az``，长度任意）。
        ``satellite`` / ``body_cn``
            卫星名与天体中文名（如 ``"ISS（ZARYA）"``、``"月球"``）。
        ``title``
            可选，覆盖整张大标题。

    Returns
    -------
    dict
        ``{"figure": fig,
        "axes": {"terrain": ax_a, "colorbar": cax, "horizon": ax_b,
                 "sector": ax_c, "profile": ax_d},
        "first_appearance": {...} | None,
        "last_appearance": {...} | None,
        "max_occlusion": {"az", "alt"} | None,
        "ridge": {"az", "distance_km", "elevation_m", "angle_deg"} | None,
        "track": dict | None,
        "robust_skyline": {"az", "alt"} | None,
        "placeholders": [str, ...], "errors": [str, ...]}``

        ``first_appearance`` / ``last_appearance`` 里的 ``az`` / ``alt`` 为
        方位与卫星仰角（°），``local_time`` 为本地 ``HH:MM:SS``（``ts`` 不可用时
        为 ``None``），``jd`` 为近地时刻。无过境或过境全程被遮挡时两项为
        ``None``，此时面板 (c)(d) 以最大遮挡方位作为"出现方位"。

    Notes
    -----
    * 首次/消失可观测 = 轨迹上第一次/最后一次 ``alt > horizon["alt"]``（按方位
      线性插值天空线，处理 0°/360° 回绕）。
    * 稳健天空线（面板 (b) 主曲线）由 DEM 现算：观测点海拔 + 人眼 1.6 m，忽略最近
      200 m，按 60 m 步长采样、5 点（300 m）中值去噪；DEM 不可用时退化为各方位
      天空线的 5 点滑动中值近似。面板 (d) 的真实剖面使用同一口径。
    * 不依赖网络：DEM 必须由调用方传入，``elevation()`` 只用传入的 keys；
      瓦片缺失时画占位提示而不是触发下载。
    """
    ctx = dict(ctx or {})
    plot.configure_fonts()
    _ensure_figure_size(fig)
    fig.clear()
    fig.patch.set_facecolor("#ffffff")

    placeholders: list[str] = []
    errors: list[str] = []
    axes: dict = {}

    ts = ctx.get("ts")
    site = _prepare_site(ctx.get("site"))
    radius_km = _finite(ctx.get("radius_km"), 30.0)
    if not math.isfinite(radius_km) or radius_km <= 0.0:
        radius_km = 30.0
    tz_hours = _finite(ctx.get("tz_hours"), 0.0)
    satellite = str(ctx.get("satellite") or "卫星")
    body_cn = str(ctx.get("body_cn") or "月球")
    custom_title = ctx.get("title")
    dem = ctx.get("dem")
    dem_keys = ctx.get("dem_keys")

    if site is None:
        fig.text(0.5, 0.5, "观测点信息缺失（ctx['site'] 的 lat/lon 无效）\n"
                           "无法绘制地形判读图", ha="center", va="center",
                 fontsize=14, color=MUTED)
        return {"figure": fig, "axes": {}, "first_appearance": None,
                "last_appearance": None, "max_occlusion": None, "ridge": None,
                "track": None, "placeholders": ["观测点信息缺失"],
                "errors": []}

    lat, lon, site_elev, _site_name = site
    hz = _prepare_horizon(ctx.get("horizon"))
    if hz is None and ctx.get("horizon") is not None:
        placeholders.append("horizon 数据无效（az/alt 不足）")
    ground_m = hz["ground_m"] if hz is not None and math.isfinite(
        hz["ground_m"]) else site_elev
    elevation_m = site_elev if math.isfinite(site_elev) else ground_m

    track = _prepare_track(ctx.get("track"), ctx.get("pass_obj"))
    track_present = track is not None
    if not track_present and (ctx.get("track") is not None or
                              ctx.get("pass_obj") is not None):
        placeholders.append("track/pass 数据无效，改用最大遮挡方位")
    first, last = _appearance_events(track, hz, ts, tz_hours)
    max_occ = _max_occlusion(hz)
    appearance_az = (first["az"] if first is not None
                     else (max_occ["az"] if max_occ is not None else None))
    if hz is None:
        placeholders.append("地形天空线（horizon）缺失")

    # --- DEM profile first: panel (a) and (d) share the blocking ridge ----
    dem_label = _dem_label(dem) if dem is not None else "DEM"
    keys, keys_reason = _prepare_dem_keys(dem, dem_keys, hz, lat, lon, radius_km)
    if keys is None:
        placeholders.append(keys_reason or "DEM 不可用")
    profile = None
    profile_reason = keys_reason
    if keys is not None and appearance_az is not None and math.isfinite(appearance_az):
        try:
            profile = _sample_profile(dem, keys, lat, lon, appearance_az,
                                      radius_km, ground_m)
        except Exception as exc:            # pragma: no cover - defensive
            errors.append(f"profile: {type(exc).__name__}: {exc}")
        if profile is None:
            profile_reason = "DEM 剖面采样失败（覆盖不足或全 NaN）"
    elif appearance_az is None:
        profile_reason = "缺少出现方位（无 track 且无 horizon）"
    ridge = profile.get("ridge") if profile is not None else None

    # --- genuine "稳健天空线" from the DEM (eye height + median denoising) ----
    # panel (b) then shows two real criteria: horizon["alt"] (规范判据, passed in
    # by the caller) and this denoised curve (稳健天空线).  Without a DEM the
    # azimuth-median approximation prepared in _prepare_horizon stays in place.
    robust_curve = None
    if hz is not None and keys is not None:
        try:
            robust_curve = _robust_skyline(dem, keys, lat, lon, radius_km,
                                           ground_m, az_step_deg=1.0)
        except Exception as exc:            # pragma: no cover - defensive
            errors.append(f"robust skyline: {type(exc).__name__}: {exc}")
        if robust_curve is not None:
            hz["alt_robust"] = _interp_periodic(hz["az"], robust_curve[0],
                                                robust_curve[1])
    if robust_curve is not None:
        robust_info = {"az": np.asarray(robust_curve[0], dtype=float),
                       "alt": np.asarray(robust_curve[1], dtype=float)}
    else:
        robust_info = None

    # --- title -----------------------------------------------------------
    # The template wants one 15 pt title line; only when the *current* figure is
    # too narrow for it (the GUI embeds the figure in a Tk canvas that
    # matplotlib resizes, often below the canonical 16.2 in) wrap at the "|"
    # divider and shrink the font just enough to keep every line inside the
    # canvas.  The layout below reserves the header height this produces.
    if custom_title:
        title = str(custom_title)
    else:
        title = _build_title(lat, lon, elevation_m, first, max_occ,
                             satellite, body_cn, track_present)
    try:
        width_in, height_in = (float(v) for v in fig.get_size_inches())
    except Exception:                       # pragma: no cover - exotic figures
        width_in, height_in = FIGURE_SIZE
    width_in = max(width_in, 1e-6)
    height_in = max(height_in, 1e-6)
    title_fontsize = TITLE_FONTSIZE
    title_text = title
    title_top = 0.978
    if len(title) > 72 and " | " in title:
        # long CJK title: always wrap and cap the font size; the character-width
        # estimator is only approximate for mixed CJK/Latin strings
        title_text = title.replace(" | ", "\n", 1)
        title_fontsize = min(title_fontsize, 12.5)
        title_top = 0.985
    if _estimated_text_width_in(title, title_fontsize) > 0.975 * width_in:
        title_text = title.replace(" | ", "\n", 1) if " | " in title else title
        longest = max(title_text.split("\n"), key=len)
        while (title_fontsize > 10.0
               and _estimated_text_width_in(longest, title_fontsize)
               > 0.975 * width_in):
            title_fontsize -= 0.5
        title_top = 0.985
    title_lines = title_text.count("\n") + 1
    title_line_frac = title_fontsize * 1.25 / 72.0 / height_in
    title_bottom = title_top - title_lines * title_line_frac
    fig.text(0.5, title_top, title_text, ha="center", va="top",
             fontsize=title_fontsize, color=TEXT,
             linespacing=1.2 if title_lines > 1 else 1.0)

    # --- layout ----------------------------------------------------------
    # The canonical canvas is 16.2 x 10.5 in, but the GUI embeds this figure in
    # a Tk canvas whose aspect ratio differs.  Panel (a) is therefore kept
    # square in inches: its side is width-limited, capped at 80 % of the height
    # and further reduced when a wrapped header needs the space; the colour bar
    # and the right column follow it.  The three right bands are only squeezed
    # when the header is taller than on the canonical canvas.
    left_frac = float(_LAYOUT["a"]["left"])
    bottom_frac = float(_LAYOUT["a"]["bottom"])
    panel_title_frac = (PANEL_FONTSIZE + 8.0) / 72.0 / height_in
    top_allow = title_bottom - panel_title_frac - 0.012
    max_side_in = max(0.5 * min(width_in, height_in),
                      (top_allow - bottom_frac) * height_in)
    side_in = min(float(_LAYOUT["a"]["width"]) * width_in, 0.80 * height_in,
                  max_side_in)
    side_in = max(side_in, 0.22 * min(width_in, height_in))
    map_width_frac = side_in / width_in
    map_height_frac = side_in / height_in
    ax_a = fig.add_axes([left_frac, bottom_frac, map_width_frac, map_height_frac])
    cbar_left = left_frac + map_width_frac + 0.009
    cbar_width = float(_LAYOUT["cbar"]["width"])
    cax = fig.add_axes([cbar_left, bottom_frac, cbar_width, map_height_frac])
    right_left = cbar_left + cbar_width + 0.049
    right_width = max(0.22, 0.985 - right_left)
    # The three right-hand panels are stacked in inches (not as fixed fractions
    # of the figure height) so that the axis labels / panel titles never collide
    # when the GUI canvas is shorter than the canonical 16.2 x 10.5 in.
    right_bottom_frac = float(_LAYOUT["right_bottom"])
    top_limit_frac = min(float(_LAYOUT["right_top"]),
                         title_bottom - panel_title_frac - 0.008)
    top_limit_frac = max(top_limit_frac, right_bottom_frac + 0.35)
    top_limit_in = top_limit_frac * height_in
    bottom_limit_in = right_bottom_frac * height_in
    band_gap_in = max(float(_LAYOUT["right_gap_frac"]) * height_in,
                      float(_LAYOUT["right_gap_min_in"]))
    weights = tuple(float(weight) for weight in _LAYOUT["right_weights"])
    total_weight = sum(weights)
    available_in = max(top_limit_in - bottom_limit_in - 2.0 * band_gap_in, 0.9)
    height_b, height_c, height_d = (available_in * weight / total_weight
                                    for weight in weights)
    b_bottom_in = top_limit_in - height_b
    c_bottom_in = b_bottom_in - band_gap_in - height_c
    d_bottom_in = c_bottom_in - band_gap_in - height_d
    ax_b = fig.add_axes([right_left, b_bottom_in / height_in, right_width,
                         height_b / height_in])
    ax_c = fig.add_axes([right_left, c_bottom_in / height_in, right_width,
                         height_c / height_in])
    ax_d = fig.add_axes([right_left, d_bottom_in / height_in, right_width,
                         height_d / height_in])
    axes = {"terrain": ax_a, "colorbar": cax, "horizon": ax_b, "sector": ax_c,
            "profile": ax_d}

    # --- panel (a) -------------------------------------------------------
    terrain_info = None
    if keys is None:
        _placeholder(ax_a, "地形晕渲不可用\n" + (keys_reason or "缺少 DEM 数据"))
        ax_a.set_title(f"(a) 观测点周边 {radius_km:g} km 地形晕渲 + 等高线"
                       f"（{dem_label}）", fontsize=PANEL_FONTSIZE, color=TEXT,
                       pad=4)
    else:
        try:
            terrain_info = _render_terrain_panel(
                ax_a, cax, lat, lon, radius_km, dem, keys, dem_label,
                satellite, body_cn, elevation_m, ridge, first, last, max_occ)
        except Exception as exc:            # pragma: no cover - defensive
            errors.append(f"terrain: {type(exc).__name__}: {exc}")
            _placeholder(ax_a, "地形晕渲绘制失败\n（详见返回结果的 errors）")
            ax_a.set_title(f"(a) 观测点周边 {radius_km:g} km 地形晕渲 + 等高线"
                           f"（{dem_label}）", fontsize=PANEL_FONTSIZE,
                           color=TEXT, pad=4)
        if terrain_info is None:
            placeholders.append("DEM 高程不可用（全 NaN 或覆盖不足）")
    if terrain_info is None:
        # the colour-bar axes was only reserved for the hillshade image
        try:
            fig.delaxes(cax)
        except Exception:                   # pragma: no cover - defensive
            pass
        axes["colorbar"] = None

    # --- panel (b) -------------------------------------------------------
    if hz is None:
        _placeholder(ax_b, "地形天空线不可用（horizon 缺失）")
        ax_b.set_title("(b) 各方位天空线：卫星仰角须高于此线才可见",
                       fontsize=PANEL_FONTSIZE, color=TEXT, pad=4)
    else:
        try:
            _render_horizon_panel(ax_b, hz, first, last, max_occ)
        except Exception as exc:            # pragma: no cover - defensive
            errors.append(f"horizon: {type(exc).__name__}: {exc}")
            _placeholder(ax_b, "天空线面板绘制失败")

    # --- panel (c) -------------------------------------------------------
    if hz is None or appearance_az is None:
        _placeholder(ax_c, "出现方位扇区不可用\n（缺少 horizon / 出现方位）")
        ax_c.set_title("(c) 出现方位扇区（A-40° … A+40°）放大",
                       fontsize=PANEL_FONTSIZE, color=TEXT, pad=4)
    else:
        try:
            _render_sector_panel(ax_c, hz, appearance_az, first, track,
                                 satellite)
        except Exception as exc:            # pragma: no cover - defensive
            errors.append(f"sector: {type(exc).__name__}: {exc}")
            _placeholder(ax_c, "出现方位扇区面板绘制失败")

    # --- panel (d) -------------------------------------------------------
    if profile is None:
        _render_profile_panel(ax_d, None,
                              appearance_az if appearance_az is not None else 0.0,
                              first, reason=profile_reason)
    else:
        try:
            _render_profile_panel(ax_d, profile, appearance_az, first)
        except Exception as exc:            # pragma: no cover - defensive
            errors.append(f"profile: {type(exc).__name__}: {exc}")
            _placeholder(ax_d, "地形仰角剖面绘制失败")

    # --- footnote --------------------------------------------------------
    # keep the two small footer lines inside the canvas on short (GUI) figures
    foot_scale = min(1.0, height_in / FIGURE_SIZE[1])
    for index, line in enumerate(_FOOTNOTE_LINES):
        fig.text(0.5,
                 (0.021 + (len(_FOOTNOTE_LINES) - 1 - index) * 0.017) * foot_scale,
                 line, ha="center", va="bottom", fontsize=FOOTNOTE_FONTSIZE,
                 color="#6b7783")

    return {
        "figure": fig,
        "axes": axes,
        "first_appearance": first,
        "last_appearance": last,
        "max_occlusion": max_occ,
        "ridge": ridge,
        "track": track,
        "terrain": terrain_info,
        "profile": profile,
        "robust_skyline": robust_info,
        "placeholders": placeholders,
        "errors": errors,
    }
