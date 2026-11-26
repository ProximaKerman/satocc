# -*- coding: utf-8 -*-
"""Reference-style panorama sky charts.

Elements (following the two reference figures):

* **main panel** — altitude vs unwrapped azimuth, real sky background (blue
  gradient by day, stars by night), terrain silhouette at the horizon,
  satellite track with time tags, rise / culmination / set markers and the
  occulted-body position;
* **low-altitude panel** — 0–8° zoom showing the SRTM terrain horizon, the
  geometric horizon and where the satellite appears/disappears behind terrain;
* **right column** — legend, key events table and body data on top, then the
  orbit / terrain / criteria provenance text stacked as a narrow vertical
  column below it;
* **footer** — data-source and independent-forecast disclaimer.

The page has no site-terrain judgement figure: both panels stay on the left
(the main panel takes ≈0.60 of the figure height, the low-altitude zoom ≈0.21)
and every piece of text belonging to this page is laid out along the single
right-hand column.
"""
from __future__ import annotations

import datetime as dt
import math

import numpy as np

from . import bodyimages, minimap, skybackground

SKY_PALETTE = ["#2f6fd0", "#c0392b", "#2e8b57", "#8e44ad"]

#: colour of the info card border / background
CARD_EDGE = "#d5dbe2"
CARD_FILL = "#ffffff"
TEXT_MAIN = "#222b36"
TEXT_MUTED = "#5b6673"
TEXT_HEAD = "#12181f"


# ---------------------------------------------------------------------------
# time helpers
# ---------------------------------------------------------------------------

def _utc_dt(ts, jd: float) -> dt.datetime:
    """UTC datetime with sub-second precision (Skyfield's strftime rounds)."""
    return ts.tt_jd(jd).utc_datetime()


def _local(ts, jd: float, tz_hours: float, fmt: str = "%H:%M:%S") -> str:
    return (_utc_dt(ts, jd) + dt.timedelta(hours=float(tz_hours))).strftime(fmt)


def _local_date(ts, jd: float, tz_hours: float) -> str:
    return _local(ts, jd, tz_hours, "%Y-%m-%d")


def _local_frac(ts, jd: float, tz_hours: float) -> str:
    """Local time with hundredths of a second (for occultation contacts)."""
    stamp = _utc_dt(ts, jd) + dt.timedelta(hours=float(tz_hours))
    return stamp.strftime("%H:%M:%S") + f".{stamp.microsecond // 10000:02d}"


def _tz_label(tz_hours: float) -> str:
    if abs(tz_hours) < 1e-9:
        return "UTC"
    sign = "+" if tz_hours > 0 else "−"
    value = abs(tz_hours)
    if abs(value - round(value)) < 1e-9:
        return f"UTC{sign}{int(round(value))}"
    return f"UTC{sign}{value:g}"


# ---------------------------------------------------------------------------
# azimuth / horizon helpers
# ---------------------------------------------------------------------------

def _unwrap_az(az: np.ndarray) -> np.ndarray:
    out = np.empty_like(az, dtype=float)
    out[0] = az[0]
    for i in range(1, len(az)):
        delta = az[i] - az[i - 1]
        delta = (delta + 180.0) % 360.0 - 180.0
        out[i] = out[i - 1] + delta
    return out


def _az_ticks(xlim):
    start = math.floor(xlim[0] / 30.0) * 30.0
    stop = math.ceil(xlim[1] / 30.0) * 30.0
    ticks = np.arange(start, stop + 0.1, 30.0)
    labels = []
    for value in ticks:
        norm = value % 360.0
        if abs(norm) < 1e-6:
            labels.append("0°/360°")
        else:
            labels.append(f"{int(norm)}°")
    return ticks, labels


def _az_into_window(az_deg: float, xlim) -> float:
    """Map an azimuth (0…360) into the unwrapped plotting window."""
    candidates = np.array([az_deg - 360.0, az_deg, az_deg + 360.0])
    inside = candidates[(candidates >= xlim[0]) & (candidates <= xlim[1])]
    if len(inside):
        return float(inside[0])
    centre = 0.5 * (xlim[0] + xlim[1])
    return float(candidates[np.argmin(np.abs(candidates - centre))])


def _horizon_profile(horizon: dict | None, xlim, samples: int = 1200):
    if not horizon:
        xs = np.linspace(xlim[0] - 20.0, xlim[1] + 20.0, samples)
        return xs, np.zeros_like(xs)
    az = np.asarray(horizon["az"], dtype=float)
    alt = np.asarray(horizon["alt"], dtype=float)
    order = np.argsort(az)
    az = az[order]
    alt = alt[order]
    az = np.concatenate([az - 360.0, az, az + 360.0])
    alt = np.concatenate([alt, alt, alt])
    xs = np.linspace(xlim[0] - 20.0, xlim[1] + 20.0, samples)
    return xs, np.interp(xs, az, alt)


def _terrain_fill(ax, xs, hs, theme: str, zorder: float = 3.0):
    color = "#4b4436" if theme == "day" else "#232a33"
    ax.fill_between(xs, 0.0, hs, color=color, zorder=zorder, linewidth=0)
    ax.plot(xs, hs, color="#8a7a5e" if theme == "day" else "#6e7a89", lw=0.7,
            zorder=zorder + 0.1)


def _annotate_box(ax, xy, text, color, fontsize=6.2, offset=(14, 16), theme="night",
                  ha="left", va="center"):
    box_color = "white" if theme == "day" else "#0d1424"
    ax.annotate(text, xy=xy, fontsize=fontsize, color=color, zorder=15,
                xytext=offset, textcoords="offset points", ha=ha, va=va,
                bbox=dict(boxstyle="round,pad=0.24", fc=box_color,
                          ec=color, lw=0.7, alpha=0.92),
                arrowprops=dict(arrowstyle="-", color=color, lw=0.6,
                                shrinkA=0, shrinkB=4))


def _display_point(ax, x, y):
    return tuple(float(v) for v in ax.transData.transform((float(x), float(y))))


def _place_time_tags(ax, x_az, alt, jd, ts, tz_hours, color, theme: str,
                     occupied=(), max_tags: int = 7, min_gap_px: float = 44.0):
    """Place time labels along the track, skipping crowded spots.

    ``occupied`` is a list of ``(px, py, radius_px)`` display-space circles
    already taken by the rise / culmination / set / occultation annotations.
    The track is split into ``max_tags`` equal arcs and each arc gets one label,
    so the tags spread over the whole pass (the previous greedy version piled
    them up right after the start).  Labels are offset along the local track
    normal so they never sit on the curve.
    """
    n = len(x_az)
    if n < 12:
        return
    box_color = "white" if theme == "day" else "#0d1424"
    accepted: list[tuple[float, float]] = []
    for segment in range(max_tags):
        lo = int((segment + 0.08) / max_tags * (n - 1))
        hi = int((segment + 0.92) / max_tags * (n - 1))
        if hi <= lo:
            continue
        chosen = None
        for k in np.linspace(lo, hi, 7).astype(int):
            if k <= 0 or k >= n - 1:
                continue
            try:
                px, py = _display_point(ax, x_az[k], alt[k])
            except Exception:
                continue
            if any((px - ox) ** 2 + (py - oy) ** 2 < r * r for ox, oy, r in occupied):
                continue
            if any((px - qx) ** 2 + (py - qy) ** 2 < min_gap_px ** 2
                   for qx, qy in accepted):
                continue
            chosen = (k, (px, py))
            break
        if chosen is None:
            continue
        k, point = chosen
        accepted.append(point)
        k0, k1 = max(0, k - 2), min(n - 1, k + 2)
        try:
            p0 = _display_point(ax, x_az[k0], alt[k0])
            p1 = _display_point(ax, x_az[k1], alt[k1])
            angle = math.atan2(p1[1] - p0[1], p1[0] - p0[0])
            nx, ny = -math.sin(angle), math.cos(angle)
            if ny < -0.2:                      # keep labels above the curve
                nx, ny = -nx, -ny
        except Exception:
            nx, ny = 0.0, 1.0
        ax.annotate(_local(ts, jd[k], tz_hours, "%H:%M:%S"), (x_az[k], alt[k]),
                    fontsize=4.9, color=color, zorder=9,
                    xytext=(nx * 8.0, ny * 8.0), textcoords="offset points",
                    ha="center", va="center" if abs(ny) > 0.75 else "bottom",
                    rotation=0,
                    bbox=dict(boxstyle="round,pad=0.10", fc=box_color, ec="none",
                              alpha=0.55 if theme != "day" else 0.62))


# ---------------------------------------------------------------------------
# right-hand sidebar
# ---------------------------------------------------------------------------

def _nearest_unwrapped_az(az_deg: float, centre_deg: float) -> float:
    """Pick the ±360° copy of an azimuth nearest the unwrapped panel centre."""
    candidates = np.array([az_deg - 360.0, az_deg, az_deg + 360.0], dtype=float)
    return float(candidates[np.argmin(np.abs(candidates - centre_deg))])


def _body_in_window(body_az: float, body_alt: float, xlim, centre: float) -> bool:
    """True when a body would actually be drawn inside the panorama panel."""
    if not np.isfinite(body_az) or not np.isfinite(body_alt):
        return False
    if body_alt < 0.0:                 # below the geometric horizon
        return False
    az = _nearest_unwrapped_az(float(body_az), float(centre))
    return bool(xlim[0] <= az <= xlim[1])


#: vertical cost of one right-column item, in "rows"
_SIDEBAR_UNITS = {"heading": 1.42, "row": 1.0, "legend_line": 1.0, "legend_dot": 1.0,
                  "legend_terrain": 1.0, "text": 1.0, "gap": 0.5}


def _sidebar_spec(ts, pass_obj, body_cn, tz_hours, dataset, transit_detail,
                  jd, az, body_in_view: bool, sun_in_view: bool):
    """Rows of the legend / key-event block as ``(kind, label, value, color)``.

    ``kind`` is one of ``heading``, ``row``, ``legend_line``, ``legend_dot``,
    ``legend_terrain`` or ``gap``; keeping the content as data lets
    :func:`_draw_sidebar` measure it before choosing a row pitch.
    """
    spec: list[tuple] = [("heading", "图例与事件", None, None),
                         ("legend_line", f"卫星 {dataset.sat_name} 的轨迹", None, None)]
    # body marker — only when the body is actually inside the plotted window
    if body_in_view:
        spec.append(("legend_dot",
                     f"{body_cn}位置（视半径 {pass_obj.body_radius_deg * 60:.1f}′）",
                     None, None))
    spec.append(("legend_terrain", "地形遮挡（SRTM 30 m 地平线）", None, None))
    spec.append(("heading", f"关键事件（{_tz_label(tz_hours)}）", None, None))
    spec += [
        ("row", "出地平", _local(ts, float(jd[0]), tz_hours), None),
        ("row", "方位", f"{float(az[0]):.1f}°", None),
        ("row", "最高点", _local(ts, pass_obj.culm_jd, tz_hours), None),
        ("row", "高度 / 方位", f"{pass_obj.max_alt:.2f}° / {pass_obj.culm_az:.1f}°", None),
        ("row", "没地平", _local(ts, float(jd[-1]), tz_hours), None),
        ("row", "方位", f"{float(az[-1]):.1f}°", None),
        ("gap", None, None, None),
    ]
    if transit_detail is not None:
        spec.append(("heading", f"{body_cn}凌事件", None, None))
        if transit_detail.get("jd_ingress"):
            spec.append(("row", "入凌", _local(ts, transit_detail["jd_ingress"], tz_hours),
                         "#c92a2a"))
        spec.append(("row", "凌越中心", _local(ts, transit_detail["jd_center"], tz_hours),
                     "#c92a2a"))
        if transit_detail.get("jd_egress"):
            spec.append(("row", "出凌", _local(ts, transit_detail["jd_egress"], tz_hours),
                         "#c92a2a"))
        spec.append(("row", "凌越持续", f"{transit_detail['duration_s']:.2f} s", None))
        spec.append(("row", "最小角距",
                     f"{transit_detail['min_sep_arcmin'] * 60:.1f}″", None))
        k = int(np.argmin(transit_detail["sep_arcmin"]))
        spec.append(("row", f"{body_cn[0]}心高度 / 方位",
                     f"{transit_detail['body_alt'][k]:.2f}° / "
                     f"{transit_detail['body_az'][k]:.1f}°", None))
        spec.append(("gap", None, None, None))
    # moon/sun section: skip any body that is outside the plotted alt/az window
    if body_cn == "月球":
        show_moon, show_sun = bool(body_in_view), bool(sun_in_view)
        heading_text = "月球 与 太阳"
    else:
        show_moon, show_sun = False, bool(body_in_view)
        heading_text = "太阳"
    if show_moon or show_sun:
        spec.append(("heading", heading_text, None, None))
        if show_moon:
            spec += [("row", "月球高度", f"{pass_obj.body_alt:.2f}°", None),
                     ("row", "月球方位", f"{pass_obj.body_az:.1f}°", None),
                     ("row", "月球视半径", f"{pass_obj.body_radius_deg * 60:.2f}′", None),
                     ("row", "月球照亮比例", f"{pass_obj.body_illum * 100:.1f}%", None)]
        if show_sun:
            spec += [("row", f"{body_cn}高度" if body_cn == "太阳" else "太阳高度",
                      f"{pass_obj.body_alt:.2f}°" if body_cn == "太阳"
                      else f"{pass_obj.sun_alt:.2f}°", None),
                     ("row", f"{body_cn}方位" if body_cn == "太阳" else "太阳方位",
                      f"{pass_obj.body_az:.1f}°" if body_cn == "太阳"
                      else f"{pass_obj.sun_az:.1f}°", None)]
            if body_cn == "太阳":
                spec.append(("row", "太阳视半径",
                             f"{pass_obj.body_radius_deg * 60:.2f}′", None))
    spec += [("row", "卫星被照亮", "是" if pass_obj.sunlit else "否（地影中）", None),
             ("row", "可见性", "可见" if pass_obj.visible else "不可肉眼观测", None)]
    return spec


def _draw_sidebar(ax_text, ts, site, pass_obj, track, body_cn, body_color, track_color,
                  tz_hours, mode, dataset, transit_detail, horizon, jd, az,
                  height_in: float = 4.4, body_in_view: bool = True,
                  sun_in_view: bool = True, top: float = 1.0, bottom: float = 0.0):
    """Legend and key-event table in the upper part of the right-hand column.

    Everything is drawn as ``ax_text.text`` rows inside the single right-hand
    axes slice ``[bottom, top]`` (axes fractions).  The row pitch is derived
    from the physical height of that slice: the rows spread over the slice
    (capped at 0.20 in per row) and the type shrinks when the slice is short,
    so the block stays above the provenance text drawn underneath it.
    """
    text_color = TEXT_MAIN
    muted = TEXT_MUTED
    ax_text.set_xlim(0, 1)
    ax_text.set_ylim(0, 1)

    spec = _sidebar_spec(ts, pass_obj, body_cn, tz_hours, dataset, transit_detail,
                         jd, az, body_in_view, sun_in_view)
    units = sum(_SIDEBAR_UNITS[kind] for kind, _l, _v, _c in spec)
    region = max(float(top) - float(bottom), 1e-6)
    axes_h_in = max(float(height_in), 0.5)
    # fill the slice, but never space the rows out beyond 0.20 in on a tall page
    pitch = min(region * 0.985 / max(units, 1.0), 0.20 / axes_h_in)
    # shrink the type a little when the column has to be compressed
    scale = min(1.0, max(0.86, pitch * axes_h_in / 0.118))
    head_size = max(5.8, 7.0 * scale)
    text_size = max(5.5, 6.2 * scale)
    legend_size = max(5.5, 5.9 * scale)

    y = float(top) - 0.004
    for kind, label, value, color in spec:
        if kind == "heading":
            ax_text.text(0.0, y, label, fontsize=head_size, fontweight="bold",
                         color=text_color, va="top")
            y -= pitch * _SIDEBAR_UNITS["heading"]
        elif kind == "row":
            ax_text.text(0.02, y, label, fontsize=text_size, color=muted, va="top")
            ax_text.text(0.44, y, value, fontsize=text_size, color=color or text_color,
                         va="top")
            y -= pitch
        elif kind == "gap":
            y -= pitch * _SIDEBAR_UNITS["gap"]
        else:
            # legend swatches share the text row (marker centred on the line)
            swatch_y = y - 0.42 * pitch
            if kind == "legend_line":
                ax_text.plot([0.02, 0.11], [swatch_y, swatch_y], color=track_color,
                             lw=1.9, transform=ax_text.transAxes, clip_on=False)
            elif kind == "legend_dot":
                ax_text.plot([0.075], [swatch_y], marker="o", ms=6.0, mfc="none",
                             mec=body_color, mew=1.1, ls="none",
                             transform=ax_text.transAxes, clip_on=False)
            else:                                              # legend_terrain
                half = 0.30 * pitch
                ax_text.fill_between([0.02, 0.11],
                                     [swatch_y - half, swatch_y - half],
                                     [swatch_y + half, swatch_y + half],
                                     color="#232a33" if mode != "day" else "#4b4436",
                                     transform=ax_text.transAxes, clip_on=False)
            ax_text.text(0.14, y, label, fontsize=legend_size, color=text_color,
                         va="top")
            y -= pitch


# ---------------------------------------------------------------------------
# bottom provenance card
# ---------------------------------------------------------------------------

def _fmt_deg(value: float, digits: int = 1) -> str:
    """Format an angle, mapping tiny negative values to "0.0" (not "-0.0")."""
    value = float(value)
    if abs(value) < 0.5 * 10 ** (-digits):
        value = 0.0
    return f"{value:.{digits}f}"


def _wrap_cjk(text: str, max_units: float) -> list[str]:
    """Greedy wrap that treats CJK glyphs as one unit and ASCII as 0.55."""
    lines, current, units = [], "", 0.0
    for ch in text:
        width = 0.55 if ord(ch) < 0x2E80 else 1.0
        if current and units + width > max_units:
            lines.append(current)
            current, units = "", 0.0
        current += ch
        units += width
    if current:
        lines.append(current)
    return lines


def _info_column(ax, x0, max_units, heading, rows, y_start=0.87, fontsize=5.9,
                 line_gap=0.105, row_gap=0.028):
    ax.text(x0, 0.955, heading, fontsize=7.2, fontweight="bold", color=TEXT_HEAD,
            va="top", ha="left")
    y = y_start
    for row in rows:
        for line in _wrap_cjk(row, max_units):
            ax.text(x0, y, line, fontsize=fontsize, color=TEXT_MUTED, va="top", ha="left")
            y -= line_gap
        y -= row_gap


def _draw_info_card(ax, ts, site, pass_obj, track, dataset, horizon, tz_hours, mode):
    from matplotlib.patches import Rectangle

    ax.set_axis_off()
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.add_patch(Rectangle((0.0, 0.0), 1.0, 1.0, transform=ax.transAxes,
                           facecolor=CARD_FILL, edgecolor=CARD_EDGE, linewidth=0.7,
                           zorder=0, clip_on=False))
    fig = ax.get_figure()
    width_in = ax.get_position().width * fig.get_size_inches()[0]
    col_w = (width_in - 0.30) / 3.0
    # one CJK glyph is about 0.0695 in at the 5.9 pt body size used below
    max_units = max(12.0, col_w / 0.0695)
    meta = getattr(dataset, "meta", {}) or {}
    source = meta.get("source") or "TLE"
    epoch = meta.get("tle_epoch_utc") or meta.get("orbit_creation_date") or "—"
    epoch_label = "创建" if "OEM" in str(source).upper() else "历元"
    body_cn = "太阳" if dataset.body_name == "sun" else "月球"
    # deliberately short rows: they must stay on one line even in the narrow
    # card drawn next to the body-zoom panel (transit charts)
    rows_a = [
        f"轨道 {source}",
        f"{epoch_label} {epoch}",
        f"天体位置 {body_cn}：JPL DE421",
        "地球定向 IERS（含极移）",
        "独立几何预报，非官方预报",
    ]
    if horizon:
        rows_b = [
            f"站点 {abs(site.lat):.4f}°{'N' if site.lat >= 0 else 'S'} / "
            f"{abs(site.lon):.4f}°{'E' if site.lon >= 0 else 'W'}",
            f"地面高程 {horizon.get('ground_m', site.elev_m):.0f} m（SRTM 1″）",
            f"地形遮挡 最大 {_fmt_deg(horizon['horizon_max'])}°　中位 "
            f"{_fmt_deg(horizon['horizon_median'])}°",
            f"半径 {horizon.get('radius_km', 30):.0f} km（折光 k=0.13）",
            f"显示时区 {_tz_label(tz_hours)}，时间尺度 TT",
        ]
    else:
        rows_b = [
            f"站点 {abs(site.lat):.4f}°{'N' if site.lat >= 0 else 'S'} / "
            f"{abs(site.lon):.4f}°{'E' if site.lon >= 0 else 'W'}",
            f"站点高程 {site.elev_m:.0f} m",
            "地形遮挡：未启用（几何地平线）",
            f"显示时区 {_tz_label(tz_hours)}，时间尺度 TT",
        ]
    rows_c = [
        "可见：照亮 + 太阳≤−6° + 高≥10°",
        "凌：距天体中心 < 视半径和",
        "接触时刻精度 0.01 s",
        "高度角为几何高度角（无折射）",
        "轨道误差 1–3 km ≈ 0.1–0.3 s",
    ]
    _info_column(ax, 0.012, max_units, "轨道与数据等级", rows_a)
    _info_column(ax, 0.348, max_units, "站点与地形", rows_b)
    _info_column(ax, 0.684, max_units, "判据与说明", rows_c)


def _draw_info_card_vertical(ax, ts, site, pass_obj, track, dataset, horizon, tz_hours,
                             mode, top: float = 0.45, bottom: float = 0.0,
                             width_in: float | None = None):
    """Orbit / site / criteria provenance stacked in the lower right column.

    Same rows as the old three-column bottom card, but drawn one line per row
    inside the single right-hand axes slice ``[bottom, top]``: headings stay
    flush left and the body lines are indented, with a pitch derived from the
    physical height of the slice so the block fills it without running into the
    legend drawn above.
    """
    meta = getattr(dataset, "meta", {}) or {}
    source = meta.get("source") or "TLE"
    epoch = meta.get("tle_epoch_utc") or meta.get("orbit_creation_date") or "—"
    epoch_label = "创建" if "OEM" in str(source).upper() else "历元"
    body_cn = "太阳" if dataset.body_name == "sun" else "月球"
    rows_a = [
        f"轨道 {source}",
        f"{epoch_label} {epoch}",
        f"天体位置 {body_cn}：JPL DE421",
        "地球定向 IERS（含极移）",
        "独立几何预报，非官方预报",
    ]
    if horizon:
        rows_b = [
            f"站点 {abs(site.lat):.4f}°{'N' if site.lat >= 0 else 'S'} / "
            f"{abs(site.lon):.4f}°{'E' if site.lon >= 0 else 'W'}",
            f"站点高程 {horizon.get('ground_m', site.elev_m):.0f} m（SRTM 1″）",
            f"地形遮挡 最大 {_fmt_deg(horizon['horizon_max'])}°　中位 "
            f"{_fmt_deg(horizon['horizon_median'])}°",
            f"地形半径 {float(horizon.get('radius_km', 30)):.0f} km（折光 k=0.13）",
            f"显示时区 {_tz_label(tz_hours)}，时间尺度 TT",
        ]
    else:
        rows_b = [
            f"站点 {abs(site.lat):.4f}°{'N' if site.lat >= 0 else 'S'} / "
            f"{abs(site.lon):.4f}°{'E' if site.lon >= 0 else 'W'}",
            f"站点高程 {site.elev_m:.0f} m",
            "地形遮挡：未启用（几何地平线）",
            f"显示时区 {_tz_label(tz_hours)}，时间尺度 TT",
        ]
    rows_c = [
        "可见：照亮 + 太阳≤−6° + 高≥10°",
        "凌：距天体中心 < 视半径和",
        "接触时刻精度 0.01 s",
        "高度角为几何高度角（无折射）",
        "轨道误差 1–3 km ≈ 0.1–0.3 s",
    ]
    fig = ax.get_figure()
    if width_in is None:
        try:
            width_in = float(ax.get_position().width) * float(
                fig.get_size_inches()[0])
        except Exception:
            width_in = 3.5
    # a 5.9 pt CJK glyph is about 0.082 in wide; keep a little side margin
    max_units = max(14.0, (float(width_in) - 0.10) / 0.074)
    entries: list[tuple[str, str]] = []
    for head, rows in (("轨道与数据等级", rows_a), ("站点与地形", rows_b),
                       ("判据与说明", rows_c)):
        entries.append(("heading", head))
        for row_text in rows:
            for line in _wrap_cjk(row_text, max_units):
                entries.append(("line", line))
        entries.append(("gap", ""))
    units = sum(1.30 if kind == "heading" else (0.45 if kind == "gap" else 1.0)
                for kind, _text in entries)
    axes_h_in = 0.0
    try:
        axes_h_in = (float(ax.get_position().height)
                     * float(fig.get_size_inches()[1]))
    except Exception:
        pass
    axes_h_in = max(axes_h_in, 0.5)
    region = max(float(top) - float(bottom), 1e-6)
    pitch = min(region * 0.985 / max(units, 1.0), 0.22 / axes_h_in)
    # shrink the type a little when the column has to be compressed
    scale = min(1.0, max(0.86, pitch * axes_h_in / 0.118))
    head_size = max(5.8, 6.8 * scale)
    body_size = max(5.5, 5.9 * scale)
    y = float(top) - 0.004
    for kind, text in entries:
        if kind == "heading":
            ax.text(0.0, y, text, fontsize=head_size, fontweight="bold", color=TEXT_HEAD,
                    va="top", ha="left")
            y -= pitch * 1.30
        elif kind == "gap":
            y -= pitch * 0.45
        else:
            ax.text(0.045, y, text, fontsize=body_size, color=TEXT_MUTED, va="top",
                    ha="left")
            y -= pitch


# ---------------------------------------------------------------------------
# main entry point
# ---------------------------------------------------------------------------

def _draw_site_inset(ax, site, horizon, data_dir: str = "data",
                     verbose: bool = False) -> None:
    """Draw the site inset: bare-DEM relief map, OpenTopoMap as fallback.

    The inset is a hillshaded elevation map built from the DEM alone (no OSM
    base map).  DEM tiles are only downloaded when terrain analysis is already
    on (``horizon`` given), so merely redrawing the chart always stays offline.
    When no usable DEM is available the existing OpenTopoMap inset is drawn
    instead; an error must never abort the panorama.
    """
    dem_source = "skadi"
    if horizon and "terrarium" in str(horizon.get("dem", "")).lower():
        dem_source = "terrarium"
    inset_title = ("站点高程地形（SRTM 1″，黄圈 10 km）" if dem_source == "skadi"
                   else "站点高程地形（terrarium，黄圈 10 km）")
    try:
        minimap.draw_elevation_map(
            ax, site.lat, site.lon, data_dir, radius_km=10.0,
            title=inset_title,
            dem_source=dem_source, allow_download=horizon is not None,
            verbose=verbose)
        return
    except Exception as exc:
        if verbose:
            print(f"[panorama] 站点高程地形不可用（{exc}）；回退到 OpenTopoMap")
    try:
        minimap.draw_site_map(ax, site.lat, site.lon, data_dir, zoom=11, tiles=4,
                              radius_km=10.0,
                              title="站点地形（OpenTopoMap，黄圈 10 km）",
                              verbose=verbose)
    except Exception:
        ax.set_axis_off()
        ax.text(0.5, 0.5, "地图不可用", ha="center", va="center", fontsize=6,
                transform=ax.transAxes)


def draw_sky_panorama(fig, ts, eph, site, dataset, pass_list, tracks, selected_idx: int,
                      horizon, tz_hours: float, data_dir: str = "data",
                      transit_detail: dict | None = None,
                      stars: dict | None = None, star_eph=None,
                      title: str | None = None, verbose: bool = False):
    """Build the reference-style panorama chart on ``fig`` (cleared first)."""
    from . import workflow
    from .plot import configure_fonts

    configure_fonts()
    fig.clear()
    fig.patch.set_facecolor("#f7f8fa")
    pass_obj = pass_list[selected_idx]
    track = dict(tracks[selected_idx])
    body_name = dataset.body_name
    body_cn = "太阳" if body_name == "sun" else "月球"
    body_color = "#d9822b" if body_name == "sun" else "#8c8f94"
    sat_name = dataset.sat_name
    site_text = workflow.site_label(site)
    color = SKY_PALETTE[0]

    mode = skybackground.sky_mode(pass_obj.sun_alt)
    theme = skybackground.theme_for(mode)

    az = np.asarray(track["az"], dtype=float)
    alt = np.asarray(track["alt"], dtype=float)
    jd = np.asarray(track["jd"], dtype=float)
    x_az = _unwrap_az(az)
    if len(x_az) == 0:
        x_az = np.array([0.0])
    span = max(float(x_az.max() - x_az.min()), 1.0)
    xlim = (float(x_az.min()) - span * 0.04 - 2.0, float(x_az.max()) + span * 0.04 + 2.0)

    # ---- occultation geometry / body position (needed for the y range) ----
    event = getattr(pass_obj, "transit", None)
    bx = by = None
    if transit_detail is not None and event is not None:
        k_ev = int(np.argmin(np.abs(jd - float(transit_detail["jd_center"])
                                    if transit_detail.get("jd_center") is not None
                                    else float(event["jd"]))))
        bx, by = float(x_az[k_ev]), float(alt[k_ev])
    else:
        candidates = np.array([pass_obj.body_az - 360.0, pass_obj.body_az,
                               pass_obj.body_az + 360.0])
        centre = 0.5 * (x_az[0] + x_az[-1])
        cand_x = float(candidates[np.argmin(np.abs(candidates - centre))])
        if xlim[0] <= cand_x <= xlim[1] and pass_obj.body_alt >= 0.0:
            bx, by = cand_x, float(pass_obj.body_alt)

    alt_top = float(np.nanmax(alt)) if len(alt) else 0.0
    need_top = alt_top
    if bx is not None and by is not None:
        need_top = max(need_top, float(by) + 3.0)
    y_top = min(90.0, max(30.0, math.ceil((need_top + 11.0) / 15.0) * 15.0))
    ylim = (0.0, y_top)

    # ------------------------------------------------------------------
    # layout — left column: main panorama above the low-altitude zoom; right
    # column: legend / key events on top, orbit / terrain / criteria text
    # below, both drawn in ONE axes.  The fractions are fixed so the 16.8×9.9 in
    # print figure and the smaller Tkinter canvas share the same proportions;
    # row pitch inside the right column adapts to its physical height instead.
    # ------------------------------------------------------------------
    fig_w, fig_h = fig.get_size_inches()
    footer_h = 0.34 / float(fig_h)

    left_x, left_w = 0.042, 0.670          # → 0.042 … 0.712
    right_x, right_w = 0.720, 0.265        # → 0.720 … 0.985
    right_top, right_bottom = 0.898, 0.032
    right_h = right_top - right_bottom
    main_top = right_top
    main_h = 0.600
    low_gap = 0.020           # holds the main panel's rise/set call-outs
    low_h = 0.212
    main_bottom = main_top - main_h
    low_bottom = main_bottom - low_gap - low_h

    ax = fig.add_axes([left_x, main_bottom, left_w, main_h])
    ax_low = fig.add_axes([left_x, low_bottom, left_w, low_h], sharex=ax)
    ax_text = fig.add_axes([right_x, right_bottom, right_w, right_h])
    ax_text.set_axis_off()

    # right column slices (figure fractions → right-axes fractions): the legend
    # and key events sit above, the provenance text below, separated so the two
    # blocks cannot overlap
    legend_h, info_h, region_gap = 0.410, 0.430, 0.020
    legend_bottom = right_top - legend_h
    info_top = legend_bottom - region_gap
    info_bottom = max(right_bottom, info_top - info_h)

    def _right_y(fig_y: float) -> float:
        """Figure y → right-column axes y."""
        return (float(fig_y) - right_bottom) / right_h

    # title / subtitles
    if title is None:
        if workflow.is_bare_coords(site):
            title = f"{sat_name} 天空轨迹" + ("（含凌事件）" if transit_detail else "")
        else:
            title = (f"{site_text} 天空轨迹：{sat_name}"
                     + ("（含凌事件）" if transit_detail else ""))
    fig.text(0.5, 0.974, title, ha="center", va="center", fontsize=15.5,
             fontweight="bold", color="#161b22")
    start_jd = float(jd[0]) if len(jd) else pass_obj.rise_jd
    end_jd = float(jd[-1]) if len(jd) else pass_obj.set_jd
    date_label = _local_date(ts, pass_obj.culm_jd, tz_hours)
    sub1 = (f"站点 {abs(site.lat):.4f}°{'N' if site.lat >= 0 else 'S'} / "
            f"{abs(site.lon):.4f}°{'E' if site.lon >= 0 else 'W'}，海拔 {site.elev_m:.0f} m"
            f"（SRTM 30 m）｜{date_label} {_local(ts, start_jd, tz_hours, '%H:%M:%S')}–"
            f"{_local(ts, end_jd, tz_hours, '%H:%M:%S')} {_tz_label(tz_hours)}｜"
            f"横轴 方位角（连续展开，正北 0°/360°）｜纵轴 高度角")
    meta = getattr(dataset, "meta", {}) or {}
    source = meta.get("source") or "TLE"
    epoch = meta.get("tle_epoch_utc") or meta.get("orbit_creation_date") or "—"
    epoch_word = "创建" if "OEM" in str(source).upper() else "历元"
    sub2 = (f"轨道：{sat_name}，{source} {epoch_word} {epoch}｜天体：{body_cn}（JPL DE421）｜"
            f"地形：SRTM 1″｜时间窗 {_local(ts, start_jd, tz_hours, '%H:%M:%S')}–"
            f"{_local(ts, end_jd, tz_hours, '%H:%M:%S')}（{_tz_label(tz_hours)}）")
    fig.text(0.5, 0.952, sub1, ha="center", va="center", fontsize=8.1, color="#3b444f")
    fig.text(0.5, 0.934, sub2, ha="center", va="center", fontsize=7.6, color="#6b7684")

    # ------------------------------------------------------------------
    # main panel
    # ------------------------------------------------------------------
    sun_point = None
    ax.set_facecolor("#02040a" if mode == "night" else ("#0e1a33" if mode == "twilight"
                                                       else "#cfe4f7"))
    if mode == "night":
        skybackground.draw_day_sky(ax, xlim, ylim, mode="night", zorder=0)
        if stars is not None and star_eph is not None:
            try:
                s_alt, s_az = skybackground.stars_altaz(
                    ts, star_eph, site.lat, site.lon, site.elev_m,
                    float(pass_obj.culm_jd), stars)
                skybackground.draw_stars(ax, s_alt, s_az, stars["vmag"], xlim, ylim)
            except Exception:
                pass
    elif mode == "twilight":
        skybackground.draw_day_sky(ax, xlim, ylim, mode="twilight",
                                   sun_az=_az_into_window(pass_obj.sun_az, xlim),
                                   sun_alt=pass_obj.sun_alt)
    else:
        skybackground.draw_day_sky(ax, xlim, ylim, mode="day")
        sun_x = _az_into_window(pass_obj.sun_az, xlim)
        if pass_obj.sun_alt > 0 and xlim[0] <= sun_x <= xlim[1]:
            skybackground.draw_sun_disc(ax, pass_obj.sun_alt, sun_x)
            sun_point = (sun_x, float(pass_obj.sun_alt))
    # terrain silhouette
    xs, hs = _horizon_profile(horizon, xlim)
    _terrain_fill(ax, xs, np.clip(hs, 0.0, None), mode)

    # track
    track_color = color
    ax.plot(x_az, alt, color=track_color, lw=1.9, zorder=8, solid_capstyle="round")
    # blocked-on-terrain segments drawn dotted
    if horizon:
        hz_az = np.asarray(horizon["az"], dtype=float)
        hz_alt = np.asarray(horizon["alt"], dtype=float)
        hz_at = np.interp(az, np.append(hz_az - 360.0, np.append(hz_az, hz_az + 360.0)),
                          np.append(hz_alt, np.append(hz_alt, hz_alt)))
        below = alt < hz_at
        if below.any():
            ax.plot(x_az, np.where(below, alt, np.nan), color="#7f8b99", lw=1.6,
                    linestyle=(0, (1.2, 1.8)), zorder=8.2)

    # axes cosmetics
    xticks, xlabels = _az_ticks(xlim)
    ax.set_xticks(xticks)
    ax.set_xticklabels(xlabels, fontsize=6.4, color="#1a2b3c")
    ax.tick_params(labelbottom=False)
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.set_yticks(np.arange(0, y_top + 1, 15))
    ax.tick_params(axis="y", labelsize=6.4, labelcolor="#1a2b3c", color="#8a95a1",
                   length=2.5, width=0.6)
    ax.tick_params(axis="x", labelcolor="#1a2b3c", color="#8a95a1", length=2.5,
                   width=0.6)
    ax.grid(color=theme["grid"], lw=0.45, alpha=0.55)
    for spine in ax.spines.values():
        spine.set_color(theme["frame"])
        spine.set_linewidth(0.7)
    ax.set_ylabel("高度角 (°)", fontsize=7.2, color="#1a2b3c")
    if y_top >= 89.9:
        ax.text(0.008, 0.965, "天顶 90°", transform=ax.transAxes, fontsize=5.0,
                color=theme["text"], alpha=0.65, va="top")

    # ---- rise / set markers, culmination box, occultation markers --------
    occupied = []   # display-space (px, py, radius) already claimed by boxes
    ax.plot(x_az[0], alt[0], marker="o", ms=5.2, mfc="white", mec=track_color, mew=1.2,
            zorder=10, linestyle="none")
    ax.plot(x_az[-1], alt[-1], marker="o", ms=5.2, mfc="white", mec=track_color, mew=1.2,
            zorder=10, linestyle="none")
    ax.annotate(f"升起 {_local(ts, jd[0], tz_hours)}", (x_az[0], alt[0]), fontsize=5.2,
                color=track_color, xytext=(10, -3), textcoords="offset points",
                ha="left", va="top", zorder=10,
                bbox=dict(boxstyle="round,pad=0.10", fc="white", ec="none", alpha=0.55))
    ax.annotate(f"落下 {_local(ts, jd[-1], tz_hours)}", (x_az[-1], alt[-1]), fontsize=5.2,
                color=track_color, xytext=(-10, -3), textcoords="offset points",
                ha="right", va="top", zorder=10,
                bbox=dict(boxstyle="round,pad=0.10", fc="white", ec="none", alpha=0.55))
    for k_end in (0, len(x_az) - 1):
        try:
            occupied.append((*_display_point(ax, x_az[k_end], alt[k_end]), 26.0))
        except Exception:
            pass
    k_culm = int(np.argmin(np.abs(jd - pass_obj.culm_jd)))
    ax.plot(x_az[k_culm], alt[k_culm], marker="s", ms=5.0, mfc="none", mec=track_color,
            mew=1.2, zorder=10, linestyle="none")
    zenith_distance = 90.0 - alt[k_culm]
    if transit_detail is not None and event is not None:
        # the occultation happens within a second of culmination, so a full
        # "highest point" box would collide with the occultation call-out
        ax.annotate(f"最高 {_local(ts, jd[k_culm], tz_hours)}  {alt[k_culm]:.2f}°",
                    (x_az[k_culm], alt[k_culm]), fontsize=5.1, color=track_color,
                    zorder=11, xytext=(0, -20), textcoords="offset points",
                    ha="center", va="top",
                    bbox=dict(boxstyle="round,pad=0.10", fc="white", ec="none",
                              alpha=0.55))
    else:
        _annotate_box(ax, (x_az[k_culm], alt[k_culm]),
                      f"最高点 / 天顶时刻\n{_local(ts, jd[k_culm], tz_hours)}  高度 {alt[k_culm]:.2f}°\n"
                      f"（距天顶 {zenith_distance:.1f}°）",
                      track_color, fontsize=5.9, offset=(16, 26), theme=mode)
    try:
        occupied.append((*_display_point(ax, x_az[k_culm], alt[k_culm]), 58.0))
    except Exception:
        pass

    if bx is not None:
        ax.plot([bx], [by], marker="o", ms=8.0, mfc="none", mec=body_color, mew=1.0,
                zorder=11, linestyle="none")
        ax.plot([bx], [by], marker="o", ms=2.4, mfc=body_color, mec=body_color, zorder=11,
                linestyle="none")
        try:
            occupied.append((*_display_point(ax, bx, by), 34.0))
        except Exception:
            pass
    if transit_detail is not None and event is not None and bx is not None:
        sep_text = _local_frac(ts, float(transit_detail["jd_center"]), tz_hours)
        ev_alt = float(np.interp(transit_detail["jd_center"], transit_detail["jd"],
                                 transit_detail["body_alt"]))
        ev_az = float(np.interp(transit_detail["jd_center"], transit_detail["jd"],
                                transit_detail["body_az"]))
        _annotate_box(ax, (bx, by),
                      f"{event['label']} {sep_text}\n"
                      f"{body_cn}高度 {ev_alt:.2f}°  方位 {ev_az:.1f}°\n"
                      f"距{body_cn}心 {transit_detail['min_sep_arcmin'] * 60:.1f}″",
                      "#c92a2a", fontsize=5.5, offset=(-18, 46), theme=mode, ha="right")
        ax.annotate("凌越段（见单独的凌越放大图）", (bx, by), fontsize=5.4, color="#c92a2a",
                    xytext=(16, -44), textcoords="offset points", ha="left",
                    zorder=12,
                    bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none",
                              alpha=0.55),
                    arrowprops=dict(arrowstyle="->", color="#c92a2a", lw=0.55))
    elif bx is not None:
        _annotate_box(ax, (bx, by),
                      f"{body_cn} 高度 {pass_obj.body_alt:.2f}°\n方位 {pass_obj.body_az:.1f}°",
                      body_color, fontsize=5.5, offset=(-18, 18), theme=mode, ha="right")

    if sun_point is not None:
        ax.annotate(f"太阳 {sun_point[1]:.1f}°", sun_point, fontsize=5.6, color="#8a5a00",
                    zorder=11, xytext=(10, -11), textcoords="offset points",
                    ha="left", va="center",
                    bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="#e0b040",
                              lw=0.6, alpha=0.82))
        try:
            occupied.append((*_display_point(ax, *sun_point), 44.0))
        except Exception:
            pass

    # time tags last: they dodge the boxes placed above
    _place_time_tags(ax, x_az, alt, jd, ts, tz_hours, track_color, mode,
                     occupied=occupied, max_tags=7)

    # ------------------------------------------------------------------
    # low-altitude panel
    # ------------------------------------------------------------------
    xs_low, hs_low = _horizon_profile(horizon, xlim)
    h_min = float(np.min(hs_low)) if len(hs_low) else 0.0
    h_max = float(np.max(hs_low)) if len(hs_low) else 0.0
    low_ylim = (min(-2.6, h_min - 0.9), max(5.5, h_max + 1.2))
    ax_low.set_facecolor("#cfe4f7" if mode == "day" else "#0a1224")
    if mode == "day":
        skybackground.draw_day_sky(ax_low, xlim, low_ylim, mode="day", zorder=0)
    else:
        skybackground.draw_day_sky(ax_low, xlim, low_ylim, mode="night", zorder=0)
    _terrain_fill(ax_low, xs_low, hs_low, mode)
    ax_low.axhline(0.0, color="#9aa7b3", lw=0.6, ls=(0, (4, 2)), zorder=4)
    ax_low.plot(x_az, alt, color=track_color, lw=1.7, zorder=6)
    ax_low.set_ylim(*low_ylim)
    ax_low.set_ylabel("低空高度角 (°)", fontsize=6.6, color="#1a2b3c")
    ax_low.tick_params(labelsize=5.8, labelcolor="#1a2b3c", color="#8a95a1",
                       length=2, width=0.5)
    ax_low.grid(color=theme["grid"], lw=0.35, alpha=0.5)
    for spine in ax_low.spines.values():
        spine.set_color(theme["frame"])
        spine.set_linewidth(0.6)
    ax_low.set_xticks(xticks)
    ax_low.set_xticklabels(xlabels, fontsize=6.4, color="#1a2b3c")
    ax_low.set_xlabel("方位角 (°，从正北顺时针；连续展开以保持轨迹连续)", fontsize=6.8,
                      color="#1a2b3c")
    ax_low.text(0.006, 0.09, "几何地平线 0°", transform=ax_low.transAxes, fontsize=4.8,
                color=theme["text"], alpha=0.7)

    # terrain-blocked rise/set annotations
    if horizon:
        hz_az = np.asarray(horizon["az"], float)
        hz_alt = np.asarray(horizon["alt"], float)
        hz = np.interp(az, np.append(hz_az - 360.0, np.append(hz_az, hz_az + 360.0)),
                       np.append(hz_alt, np.append(hz_alt, hz_alt)))
        blocked = alt < hz
        if blocked.any():
            first_clear = int(np.argmax(~blocked)) if (~blocked).any() else None
            last_clear = len(blocked) - 1 - int(np.argmax((~blocked)[::-1])) \
                if (~blocked).any() else None
            span_x = xlim[1] - xlim[0]
            if first_clear is not None and first_clear < len(alt):
                # keep the call-out inside the panel: flip it inwards at the edges
                offset_x, ha = 10, "left"
                if x_az[first_clear] > xlim[1] - 0.10 * span_x:
                    offset_x, ha = -10, "right"
                _annotate_box(ax_low, (x_az[first_clear], alt[first_clear]),
                              f"出现（地形遮挡后）{_local(ts, jd[first_clear], tz_hours)}",
                              track_color, fontsize=5.2, offset=(offset_x, 12),
                              theme=mode, ha=ha)
            if last_clear is not None and 0 <= last_clear < len(alt) - 1:
                offset_x, ha = -10, "right"
                if x_az[last_clear] < xlim[0] + 0.10 * span_x:
                    offset_x, ha = 10, "left"
                _annotate_box(ax_low, (x_az[last_clear], alt[last_clear]),
                              f"消失（地形遮挡前）{_local(ts, jd[last_clear], tz_hours)}",
                              track_color, fontsize=5.2, offset=(offset_x, 12),
                              theme=mode, ha=ha)
        k_max = int(np.argmax(hs_low))
        if hs_low[k_max] > 0.4:
            near_top = hs_low[k_max] > 0.72 * low_ylim[1]
            span_x = xlim[1] - xlim[0]
            offset_x = 0
            ha = "center"
            if xs_low[k_max] < xlim[0] + 0.10 * span_x:
                offset_x, ha = 10, "left"
            elif xs_low[k_max] > xlim[1] - 0.10 * span_x:
                offset_x, ha = -10, "right"
            _annotate_box(ax_low, (xs_low[k_max], hs_low[k_max]),
                          f"地形最高点 {hs_low[k_max]:.1f}° @ 方位 {xs_low[k_max] % 360:.0f}°",
                          "#8a6d3b" if mode == "day" else "#d8b26a", fontsize=5.0,
                          offset=(offset_x, -16) if near_top else (offset_x, 14),
                          theme=mode, ha=ha)

    # ------------------------------------------------------------------
    # right column: legend / key events above, provenance text below
    # ------------------------------------------------------------------
    centre_az = 0.5 * (x_az[0] + x_az[-1])
    body_in_view = bx is not None
    sun_in_view = _body_in_window(pass_obj.sun_az, pass_obj.sun_alt, xlim, centre_az)
    _draw_sidebar(ax_text, ts, site, pass_obj, track, body_cn, body_color, track_color,
                  tz_hours, mode, dataset, transit_detail, horizon, jd, az,
                  height_in=right_h * fig_h, body_in_view=body_in_view,
                  sun_in_view=sun_in_view, top=_right_y(right_top),
                  bottom=_right_y(legend_bottom))
    _draw_info_card_vertical(ax_text, ts, site, pass_obj, track, dataset, horizon,
                             tz_hours, mode, top=_right_y(info_top),
                             bottom=_right_y(info_bottom), width_in=right_w * fig_w)

    # ------------------------------------------------------------------
    # footer
    # ------------------------------------------------------------------
    from . import __version__

    footer = (f"satocc {__version__}（MIT）· 独立几何预报，非官方预报 · 数据来源：CelesTrak GP / "
              f"官方 OEM（NASA JSC、CMSEO）、JPL DE421、IERS finals2000A、"
              f"SRTM 1″（Mapzen skadi）、"
              f"Yale BSC5、SDO/HMI、OpenTopoMap（© OSM contributors, CC-BY-SA）")
    fig.text(0.5, max(footer_h * 0.45, 0.010), footer, ha="center", fontsize=5.9,
             color="#7a8590")
    return fig


def draw_occultation_zoom(fig, ts, eph, site, dataset, transit_detail, horizon,
                          tz_hours: float, data_dir: str = "data",
                          sun_alt: float = -30.0, title: str | None = None,
                          verbose: bool = False, frame: str = "horizon",
                          mirror: bool = False):
    """Standalone close-up of the occulted body (the "凌越放大图").

    Split off from the panorama chart in v0.5 so the disc, graticule, satellite
    track and contact labels get a full-size panel instead of a small inset.
    """
    from . import bodyimages, workflow
    from .plot import configure_fonts

    configure_fonts()
    fig.clear()
    fig.patch.set_facecolor("#f7f8fa")
    fig_w, fig_h = fig.get_size_inches()
    mode = skybackground.sky_mode(sun_alt)
    theme = skybackground.theme_for(mode)
    body_name = dataset.body_name
    body_cn = "太阳" if body_name == "sun" else "月球"
    site_text = workflow.site_label(site)
    center = float(transit_detail["jd_center"])
    half = max(30.0, 1.85 * transit_detail.get("body_radius_arcmin", 16.5))

    def _h(inches: float) -> float:
        return float(inches) / float(fig_h)

    # top: title + 3 subtitle lines + the absolute-azimuth axis; bottom: axis
    # label + 2 footnote lines
    top_block = _h(1.46)
    bottom_block = _h(1.30)
    ax = fig.add_axes([0.115, bottom_block, 0.78,
                       max(0.2, 1.0 - top_block - bottom_block)])

    marks = {}
    for key, label_time in (("jd_ingress", "入凌"), ("jd_center", "凌越中心"),
                            ("jd_egress", "出凌")):
        t_value = transit_detail.get(key)
        if t_value is None:
            continue
        if frame == "celestial":
            x_key = "cel_east_arcmin" if "cel_east_arcmin" in transit_detail else "east_arcmin"
            y_key = "cel_north_arcmin" if "cel_north_arcmin" in transit_detail else "north_arcmin"
        else:
            x_key = "x_arcmin" if "x_arcmin" in transit_detail else "east_arcmin"
            y_key = "y_arcmin" if "y_arcmin" in transit_detail else "north_arcmin"
        e_off = np.interp(t_value, transit_detail["jd"], transit_detail[x_key])
        n_off = np.interp(t_value, transit_detail["jd"], transit_detail[y_key])
        marks[f"{label_time} {_local_frac(ts, t_value, tz_hours)}"] = (
            float(e_off), float(n_off), "#e03131" if key == "jd_center" else "#2f6fd0")
    bodyimages.draw_body_zoom(
        ax, body_name, ts, eph, site, center, half_arcmin=half, theme=mode,
        track=transit_detail, marks=marks, data_dir=data_dir, tz_hours=tz_hours,
        note_extra=f"卫星角速度 {transit_detail['rate_arcmin_s']:.1f}′/s",
        ax_title=False, frame=frame, mirror=mirror)

    k_min = int(np.argmin(transit_detail["sep_arcmin"]))
    body_alt_c = float(transit_detail["body_alt"][k_min])
    body_az_c = float(transit_detail["body_az"][k_min])
    sat_alt_c = float(transit_detail["sat_alt"][k_min])

    # absolute alt/az on the top/right axes: the bottom/left axes stay the
    # tangent-plane offset (arcmin) from the body centre, which is what shows
    # the satellite crossing the disc; the absolute axes answer "where is that
    # spot in the sky".
    from matplotlib.ticker import FuncFormatter

    axis_color = "#2f5f9e" if mode == "day" else "#9cc0e8"
    cos_alt = max(0.05, math.cos(math.radians(body_alt_c)))

    def _x_to_az(x):
        return (body_az_c + np.asarray(x, dtype=float) / (60.0 * cos_alt)) % 360.0

    def _az_to_x(az):
        delta = (np.asarray(az, dtype=float) - body_az_c + 180.0) % 360.0 - 180.0
        return delta * 60.0 * cos_alt

    def _y_to_alt(y):
        return body_alt_c + np.asarray(y, dtype=float) / 60.0

    def _alt_to_y(alt):
        return (np.asarray(alt, dtype=float) - body_alt_c) * 60.0

    try:
        if frame != "horizon":
            raise RuntimeError("absolute az/alt axes only in horizon frame")
        top_ax = ax.secondary_xaxis("top", functions=(_x_to_az, _az_to_x))
        top_ax.set_xlabel(f"绝对方位角（°，天体中心 {body_az_c:.2f}°）",
                          fontsize=6.4, color=axis_color, labelpad=2)
        top_ax.xaxis.set_major_formatter(FuncFormatter(lambda v, pos: f"{v % 360.0:.2f}"))
        top_ax.tick_params(labelsize=5.6, colors=axis_color, length=2)
        right_ax = ax.secondary_yaxis("right", functions=(_y_to_alt, _alt_to_y))
        right_ax.set_ylabel(f"绝对高度角（°，天体中心 {body_alt_c:.2f}°）",
                            fontsize=6.4, color=axis_color, labelpad=3)
        right_ax.yaxis.set_major_formatter(FuncFormatter(lambda v, pos: f"{v:.2f}"))
        right_ax.tick_params(labelsize=5.6, colors=axis_color, length=2)
    except Exception:  # pragma: no cover - matplotlib without secondary axes
        pass

    # apparent motion of the body in the local sky (dominated by the diurnal
    # rotation, but ~200x slower than the satellite): a direction arrow in the
    # free upper-left corner plus the rate
    try:
        if frame != "horizon":
            raise RuntimeError("alt/az motion arrow only in horizon frame")
        from skyfield.api import wgs84

        topo = wgs84.latlon(site.lat, site.lon, elevation_m=site.elev_m)
        observer = eph["earth"] + topo
        dt_s = 10.0
        t_a = ts.tt_jd(center - dt_s / 86400.0)
        t_b = ts.tt_jd(center + dt_s / 86400.0)
        alt_a, az_a, _ = observer.at(t_a).observe(eph[body_name]).apparent().altaz()
        alt_b, az_b, _ = observer.at(t_b).observe(eph[body_name]).apparent().altaz()
        d_alt = (alt_b.degrees - alt_a.degrees) / (2.0 * dt_s) * 3600.0
        d_az = ((az_b.degrees - az_a.degrees + 180.0) % 360.0 - 180.0) \
            / (2.0 * dt_s) * 3600.0 * cos_alt
        total = math.hypot(d_az, d_alt)                      # arcsec / s
        if total > 1e-6:
            ux, uy = d_az / total, d_alt / total
            arrow_len = 0.20 * half
            ax0, ay0 = 0.78 * half, -0.78 * half
            ax.annotate("", xy=(ax0 + ux * arrow_len, ay0 + uy * arrow_len),
                        xytext=(ax0, ay0),
                        arrowprops=dict(arrowstyle="-|>", color=axis_color, lw=1.4,
                                        mutation_scale=11), zorder=13)
            ax.text(0.98 * half, -0.90 * half,
                    f"{body_cn}视运动方向 {total / 60.0:.2f}′/s\n"
                    f"（卫星 {transit_detail['rate_arcmin_s']:.1f}′/s，快 "
                    f"{transit_detail['rate_arcmin_s'] / max(total / 60.0, 1e-6):.0f} 倍）",
                    fontsize=5.4, color=axis_color, ha="right", va="center", zorder=13)
    except Exception:  # pragma: no cover - optional decoration
        pass
    if title is None:
        title = f"{body_cn}凌越局部放大 · {dataset.sat_name}"
    fig.text(0.5, 0.975, title, ha="center", va="center", fontsize=15.0,
             fontweight="bold", color="#161b22")
    ingress = transit_detail.get("jd_ingress")
    egress = transit_detail.get("jd_egress")
    sub1 = (f"站点 {site_text}（{abs(site.lat):.4f}°{'N' if site.lat >= 0 else 'S'} / "
            f"{abs(site.lon):.4f}°{'E' if site.lon >= 0 else 'W'}，海拔 {site.elev_m:.0f} m）"
            f"｜{_local_date(ts, center, tz_hours)} {_local(ts, center, tz_hours)}"
            f" {_tz_label(tz_hours)}")
    sep = transit_detail["min_sep_arcmin"] * 60.0
    sub2 = (f"入凌 {_local_frac(ts, ingress, tz_hours) if ingress else '—'}　"
            f"凌越中心 {_local_frac(ts, center, tz_hours)}　"
            f"出凌 {_local_frac(ts, egress, tz_hours) if egress else '—'}　"
            f"持续 {transit_detail['duration_s']:.3f} s　最小角距 {sep:.1f}″")
    sub3 = (f"天体 {body_cn}（JPL DE421，视半径 "
            f"{transit_detail['body_radius_arcmin']:.2f}′）　"
            f"{body_cn}高度 {body_alt_c:.2f}° 方位 {body_az_c:.1f}°　"
            f"卫星高度 {sat_alt_c:.1f}°　卫星角速度 "
            f"{transit_detail['rate_arcmin_s']:.1f}′/s")
    fig.text(0.5, 0.951, sub1, ha="center", va="center", fontsize=8.6, color="#3b444f")
    fig.text(0.5, 0.927, sub2, ha="center", va="center", fontsize=8.6, color="#5b6673")
    fig.text(0.5, 0.904, sub3, ha="center", va="center", fontsize=8.0, color="#6b7684")
    from . import __version__

    frame_note = "地平坐标系（天顶朝上）" if frame == "horizon" else "天球坐标系（北天极朝上）"
    if mirror:
        frame_note += "，水平镜像"
    foot1 = (f"底图：月球按 IAU 2015 自转模型射线追踪重投影（等距圆柱月图，NASA 派生）/ "
             f"太阳为当天 SDO/HMI 彩色日面；{frame_note}。")
    if frame == "horizon":
        foot2 = ("下方/左方轴 = 相对天体中心的地平坐标角分偏移"
                 "（x=Δ方位角×cos高度，y=Δ高度，天顶朝上）；"
                 "上方/右方轴 = 该处天空的绝对方位角 / 高度角。")
    else:
        foot2 = ("下方/左方轴 = 相对天体中心的天球东/北向角分偏移（北天极朝上）；"
                 "选天球坐标时不再显示绝对高度角/方位角副轴。")
    foot3 = (f"入凌/出凌按卫星中心穿越天体边缘定义；时刻精度 0.01 s。"
             f"satocc {__version__}（MIT）· 独立几何预报，非官方预报。")
    fig.text(0.5, 0.104, foot1, ha="center", va="center", fontsize=6.5, color="#6b7684")
    fig.text(0.5, 0.074, foot2, ha="center", va="center", fontsize=6.5, color="#6b7684")
    fig.text(0.5, 0.044, foot3, ha="center", va="center", fontsize=6.5, color="#6b7684")
    return fig


def plot_occultation_zoom(ts, eph, site, dataset, transit_detail, horizon, filename: str,
                          tz_hours: float = 8.0, data_dir: str = "data",
                          sun_alt: float = -30.0, title: str | None = None,
                          dpi: int = 200, verbose: bool = False,
                          frame: str = "horizon", mirror: bool = False):
    """Create and save the standalone occultation close-up (square PNG)."""
    from matplotlib.figure import Figure

    fig = Figure(figsize=(7.4, 7.4), dpi=dpi)
    draw_occultation_zoom(fig, ts, eph, site, dataset, transit_detail, horizon,
                          tz_hours, data_dir=data_dir, sun_alt=sun_alt, title=title,
                          verbose=verbose, frame=frame, mirror=mirror)
    fig.savefig(filename, facecolor=fig.get_facecolor(), dpi=dpi)
    return filename


def plot_sky_panorama(ts, eph, site, dataset, pass_list, tracks, selected_idx, horizon,
                      filename: str, tz_hours: float = 8.0, data_dir: str = "data",
                      transit_detail: dict | None = None, stars: dict | None = None,
                      star_eph=None, title: str | None = None, dpi: int = 170,
                      verbose: bool = False):
    """Create and save one panorama figure; returns the filename."""
    from matplotlib.figure import Figure

    fig = Figure(figsize=(16.8, 9.9), dpi=dpi)
    draw_sky_panorama(fig, ts, eph, site, dataset, pass_list, tracks, selected_idx,
                      horizon, tz_hours, data_dir=data_dir,
                      transit_detail=transit_detail, stars=stars, star_eph=star_eph,
                      title=title, verbose=verbose)
    fig.savefig(filename, facecolor=fig.get_facecolor(), dpi=dpi)
    return filename
