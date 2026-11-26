# -*- coding: utf-8 -*-
"""Real body imagery for the panorama sky charts.

* **Moon** — an equirectangular lunar map (three.js example texture, derived
  from NASA lunar maps) ray-traced onto the apparent lunar disc for the actual
  libration/orientation at the event time, with Lambert shading from the true
  Sun direction, plus a selenographic graticule (IAU 2015 rotation model).
* **Sun** — the SDO/HMI colour image of the day (browse image at 00:00 UTC,
  cached) rotated by the solar north-pole position angle, plus a heliographic
  graticule.

Both panels are **horizon-oriented**: x = azimuth offset scaled by cos(altitude)
(towards increasing azimuth), y = altitude offset towards the zenith, in
arcminutes.  This is the same frame as the panorama chart, so the transit track
has the same tangent direction instead of being rotated by the parallactic
angle.
"""
from __future__ import annotations

import datetime as dt
import math
import os
import urllib.request

import numpy as np

MOON_TEXTURE_URL = "https://threejs.org/examples/textures/planets/moon_1024.jpg"
SDO_BROWSE = "https://sdo.gsfc.nasa.gov/assets/img/browse/{y:04d}/{m:02d}/{d:02d}/{y:04d}{m:02d}{d:02d}_000000_1024_HMIIC.jpg"
SDO_LATEST = "https://sdo.gsfc.nasa.gov/assets/img/latest/latest_1024_HMIIC.jpg"

ARCMIN = 3437.7467707849396  # arcminutes per radian

MOON_RADIUS_KM = 1737.4
SUN_RADIUS_KM = 695700.0

# IAU (2015) rotation elements: pole RA/Dec at J2000 and prime-meridian angle W.
MOON_ELEMENTS = {"ra0": 269.9949, "dec0": 66.5392, "w0": 38.3213, "wdot": 13.17635815}
SUN_ELEMENTS = {"ra0": 286.13, "dec0": 63.87, "w0": 84.176, "wdot": 14.1844}


# ---------------------------------------------------------------------------
# basic geometry
# ---------------------------------------------------------------------------

def _rz(angle: float) -> np.ndarray:
    c, s = math.cos(angle), math.sin(angle)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def _rx(angle: float) -> np.ndarray:
    c, s = math.cos(angle), math.sin(angle)
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]])


def body_frame(elements: dict, jd_tt: float) -> np.ndarray:
    """Body-fixed → ICRS rotation matrix from the IAU rotation model."""
    days = jd_tt - 2451545.0
    w = elements["w0"] + elements["wdot"] * days
    return (_rz(math.radians(elements["ra0"] + 90.0))
            @ _rx(math.radians(90.0 - elements["dec0"]))
            @ _rz(math.radians(w)))


def sky_basis(direction: np.ndarray):
    """Celestial (east, north) unit vectors perpendicular to ``direction``."""
    north = np.array([0.0, 0.0, 1.0]) - np.dot([0.0, 0.0, 1.0], direction) * direction
    norm = np.linalg.norm(north)
    north = north / norm
    east = np.cross(north, direction)
    return east, north


def altaz_basis(direction: np.ndarray, up_gcrs: np.ndarray):
    """Local horizon basis (azimuth-east, zenith-up) tangent to ``direction``."""
    direction = np.asarray(direction, dtype=float)
    up = np.asarray(up_gcrs, dtype=float)
    up = up - np.dot(up, direction) * direction
    norm = float(np.linalg.norm(up))
    if norm < 1e-12:
        return sky_basis(direction)
    up = up / norm
    east = np.cross(direction, up)      # increasing azimuth
    east /= max(float(np.linalg.norm(east)), 1e-12)
    return east, up


def pole_pa(rotation: np.ndarray, direction: np.ndarray) -> float:
    """Position angle of the body north pole on the sky (deg, N→E)."""
    east, north = sky_basis(direction)
    pole = rotation[:, 2]
    return math.degrees(math.atan2(float(np.dot(pole, east)), float(np.dot(pole, north))))


# ---------------------------------------------------------------------------
# assets
# ---------------------------------------------------------------------------

def load_moon_texture(data_dir: str = "data", verbose: bool = False) -> np.ndarray:
    """Equirectangular lunar map, float RGB in 0…1, row 0 = north pole."""
    root = os.path.join(os.path.abspath(data_dir), "moon")
    os.makedirs(root, exist_ok=True)
    path = os.path.join(root, "moon_texture_1024.jpg")
    if not os.path.exists(path):
        if verbose:
            print(f"[moon] downloading {MOON_TEXTURE_URL} …")
        request = urllib.request.Request(MOON_TEXTURE_URL,
                                         headers={"User-Agent": "satocc/0.3 moon"})
        with urllib.request.urlopen(request, timeout=120) as response:
            payload = response.read()
        with open(path, "wb") as fh:
            fh.write(payload)
    from PIL import Image

    with Image.open(path) as image:
        array = np.asarray(image.convert("RGB"), dtype=float) / 255.0
    # stretch the albedo contrast a little so the maria read well at small size
    lo, hi = np.percentile(array, 1.5), np.percentile(array, 99.5)
    if hi > lo:
        array = np.clip((array - lo) / (hi - lo), 0.0, 1.0) ** 0.9
    return array


def load_sun_image(data_dir: str = "data", when: dt.date | None = None,
                   verbose: bool = False):
    """SDO/HMI colour image of the day; returns ``(rgb, timestamp_text)``."""
    root = os.path.join(os.path.abspath(data_dir), "sun")
    os.makedirs(root, exist_ok=True)
    when = when or dt.date.today()
    path = os.path.join(root, f"{when:%Y%m%d}_HMIIC.jpg")
    if not os.path.exists(path):
        candidates = [SDO_BROWSE.format(y=when.year, m=when.month, d=when.day)]
        for url in candidates + [SDO_LATEST]:
            try:
                if verbose:
                    print(f"[sun] downloading {url} …")
                request = urllib.request.Request(url,
                                                 headers={"User-Agent": "satocc/0.3 sun"})
                with urllib.request.urlopen(request, timeout=120) as response:
                    payload = response.read()
                if len(payload) < 20000:
                    continue
                with open(path, "wb") as fh:
                    fh.write(payload)
                break
            except Exception:
                continue
        else:
            return None, "SDO/HMI 图像不可用"
    from PIL import Image

    with Image.open(path) as image:
        array = np.asarray(image.convert("RGB"), dtype=float) / 255.0
    return array, f"SDO/HMI 彩色日面 {when:%Y-%m-%d} 00:00 UTC"


# ---------------------------------------------------------------------------
# rendering
# ---------------------------------------------------------------------------

def _bilinear(texture: np.ndarray, u: np.ndarray, v: np.ndarray) -> np.ndarray:
    height, width = texture.shape[:2]
    x = np.clip(u * (width - 1), 0, width - 1)
    y = np.clip(v * (height - 1), 0, height - 1)
    x0 = np.floor(x).astype(int)
    y0 = np.floor(y).astype(int)
    x1 = np.minimum(x0 + 1, width - 1)
    y1 = np.minimum(y0 + 1, height - 1)
    fx = (x - x0)[..., None]
    fy = (y - y0)[..., None]
    top = texture[y0, x0] * (1 - fx) + texture[y0, x1] * fx
    bottom = texture[y1, x0] * (1 - fx) + texture[y1, x1] * fx
    return top * (1 - fy) + bottom * fy


def _moon_disc_image(jd_tt: float, observer_pos: np.ndarray, body_pos: np.ndarray,
                     sun_pos: np.ndarray, half_arcmin: float, texture: np.ndarray,
                     size: int = 480, supersample: int = 2, theme="dark",
                     basis=None):
    """Ray-trace the apparent lunar disc; returns RGBA + geometry."""
    rotation = body_frame(MOON_ELEMENTS, jd_tt)
    vec = body_pos - observer_pos
    distance = float(np.linalg.norm(vec))
    direction = vec / distance
    east, north = basis if basis is not None else sky_basis(direction)
    n = size * supersample
    offsets = np.linspace(-half_arcmin, half_arcmin, n)
    xx, yy = np.meshgrid(offsets, offsets)  # xx = east offset, yy = north offset
    tan_x = np.tan(np.radians(xx / 60.0))
    tan_y = np.tan(np.radians(yy / 60.0))
    rays = direction[None, None, :] + tan_x[..., None] * east + tan_y[..., None] * north
    rays /= np.linalg.norm(rays, axis=2, keepdims=True)
    b = np.einsum("ijk,k->ij", rays, direction) * distance
    disc = b * b - (distance * distance - MOON_RADIUS_KM ** 2)
    hit = disc > 0
    t = b - np.sqrt(np.clip(disc, 0, None))
    hit &= t > 0
    points = rays * t[..., None]
    normals = (points - direction[None, None, :] * distance) / MOON_RADIUS_KM
    normals[~hit] = 0.0
    body_fixed = normals @ rotation  # R^T n = n @ R
    lat = np.degrees(np.arcsin(np.clip(body_fixed[..., 2], -1, 1)))
    lon = np.degrees(np.arctan2(body_fixed[..., 1], body_fixed[..., 0]))
    u = ((lon + 180.0) / 360.0) % 1.0
    v = (90.0 - lat) / 180.0
    albedo = _bilinear(texture, u, v)
    sun_dir = sun_pos - body_pos
    sun_dir = sun_dir / np.linalg.norm(sun_dir)
    lambert = np.clip(np.einsum("ijk,k->ij", normals, sun_dir), 0.0, 1.0)
    shade = 0.04 + 0.96 * lambert ** 0.9
    rgb = np.clip(albedo * shade[..., None] * 1.12, 0, 1)
    alpha = hit.astype(float)
    if supersample > 1:  # box-downsample for a smooth limb
        rgb = rgb.reshape(size, supersample, size, supersample, 3).mean(axis=(1, 3))
        alpha = alpha.reshape(size, supersample, size, supersample).mean(axis=(1, 3))
    rgba = np.dstack([rgb, alpha])
    radius_arcmin = math.degrees(math.asin(MOON_RADIUS_KM / distance)) * 60.0
    return rgba, (-half_arcmin, half_arcmin, -half_arcmin, half_arcmin), radius_arcmin, distance


def _sun_image_disc_radius(pixels: np.ndarray) -> float:
    """Fraction of the half-width occupied by the solar disc in an SDO image.

    Uses a radial brightness profile so that corner watermarks/logos cannot
    fool the estimate.
    """
    height, width = pixels.shape[:2]
    lum = pixels.mean(axis=2)
    cy, cx = (height - 1) / 2.0, (width - 1) / 2.0
    ys, xs = np.ogrid[:height, :width]
    radii = np.hypot(xs - cx, ys - cy)
    center = lum[(radii < min(width, height) * 0.2)].mean()
    if center <= 0:
        return 0.94
    threshold = max(0.25 * center, 0.08)
    step = max(2.0, width / 256.0)
    radius = 0.0
    for r in np.arange(step, width * 0.75, step):
        annulus = (radii > r - step * 0.5) & (radii < r + step * 0.5)
        if annulus.sum() == 0:
            continue
        if (lum[annulus] > threshold).mean() < 0.35:
            break
        radius = r
    return float(min(radius / (width / 2.0), 0.999))


def _sun_disc_image(jd_tt: float, observer_pos: np.ndarray, body_pos: np.ndarray,
                    image: np.ndarray, half_arcmin: float, size: int = 480,
                    basis=None):
    """SDO/HMI disc image placed in the sky frame and rotated by the pole PA."""
    vec = body_pos - observer_pos
    distance = float(np.linalg.norm(vec))
    direction = vec / distance
    rotation = body_frame(SUN_ELEMENTS, jd_tt)
    if basis is not None:
        pole = np.asarray(rotation, dtype=float)[:, 2]
        east_b, up_b = basis
        pa = math.degrees(math.atan2(float(np.dot(pole, east_b)),
                                    float(np.dot(pole, up_b))))
    else:
        pa = pole_pa(rotation, direction)
    radius_arcmin = math.degrees(math.asin(SUN_RADIUS_KM / distance)) * 60.0
    # image convention: solar north up, solar east left (standard SDO quicklook)
    disk_fraction = _sun_image_disc_radius(image)
    source_half_arcmin = radius_arcmin / disk_fraction
    n = size
    coords = np.linspace(-half_arcmin, half_arcmin, n)
    east_off, north_off = np.meshgrid(coords, coords)
    theta = math.radians(pa)
    cos_t, sin_t = math.cos(theta), math.sin(theta)
    # image right = body west = sky direction at PA+90°; image up = body north (PA)
    x_img = east_off * cos_t - north_off * sin_t
    y_img = east_off * sin_t + north_off * cos_t
    u = 0.5 + x_img / (2.0 * source_half_arcmin)
    v = 0.5 + y_img / (2.0 * source_half_arcmin)
    height, width = image.shape[:2]
    xs = np.clip((np.clip(u, 0.0, 1.0) * (width - 1)).astype(int), 0, width - 1)
    ys = np.clip((np.clip(1.0 - v, 0.0, 1.0) * (height - 1)).astype(int), 0, height - 1)
    rgb = image[ys, xs]
    rr = np.hypot(east_off, north_off) / radius_arcmin
    alpha = np.clip((1.0 - rr) * max(half_arcmin / radius_arcmin, 8.0), 0.0, 1.0)
    rgba = np.dstack([rgb, alpha])
    return rgba, (-half_arcmin, half_arcmin, -half_arcmin, half_arcmin), radius_arcmin, pa


def graticule_polylines(rotation: np.ndarray, direction: np.ndarray, distance: float,
                        radius_km: float, lat_step: float = 15.0, lon_step: float = 30.0,
                        basis=None):
    """Visible graticule lines projected into arcmin sky offsets.

    Returns a list of ``(label, xs, ys)`` polylines.
    """
    east, north = basis if basis is not None else sky_basis(direction)
    scale = radius_km / distance * ARCMIN
    lines = []

    def project(body_vectors):
        icrs = body_vectors @ rotation.T
        visible = np.einsum("ij,j->i", icrs, direction) < 0
        east_comp = (icrs @ east) * scale
        north_comp = (icrs @ north) * scale
        return east_comp, north_comp, visible

    for lat_deg in np.arange(-75.0, 75.1, lat_step):
        if abs(lat_deg) < 1e-6:
            lat_deg = 0.0
        lons = np.linspace(-180.0, 180.0, 361)
        phi = np.radians(lat_deg)
        lam = np.radians(lons)
        vectors = np.stack([np.cos(phi) * np.cos(lam), np.cos(phi) * np.sin(lam),
                            np.full_like(lam, np.sin(phi))], axis=1)
        xs, ys, vis = project(vectors)
        lines.append((f"{lat_deg:+.0f}°", np.where(vis, xs, np.nan), np.where(vis, ys, np.nan)))
    for lon_deg in np.arange(-180.0, 180.0, lon_step):
        lats = np.linspace(-90.0, 90.0, 181)
        phi = np.radians(lats)
        lam = math.radians(lon_deg)
        vectors = np.stack([np.cos(phi) * math.cos(lam), np.cos(phi) * math.sin(lam),
                            np.sin(phi)], axis=1)
        xs, ys, vis = project(vectors)
        lines.append((f"{lon_deg:+.0f}°", np.where(vis, xs, np.nan), np.where(vis, ys, np.nan)))
    return lines


def draw_body_zoom(ax, body: str, ts, eph, site, jd_tt: float,
                   half_arcmin: float = 30.0, theme: str = "dark",
                   track: dict | None = None, marks: dict | None = None,
                   data_dir: str = "data", note_extra: str = "",
                   tz_hours: float = 0.0, ax_title: bool = True,
                   frame: str = "horizon", mirror: bool = False):
    """Draw the zoomed view of the occulted body with image, graticule and track.

    Parameters
    ----------
    body : "moon" or "sun"
    track : dict with ``x_arcmin``/``y_arcmin`` (alt/az offsets; the old
        ``east_arcmin``/``north_arcmin`` keys are accepted as aliases) and ``jd``
    marks : dict of ``label -> (east_arcmin, north_arcmin, color)``
    tz_hours : display time zone for the track time labels (same as the figure)
    """
    from matplotlib.patches import Circle

    from .plot import configure_fonts

    configure_fonts()
    text = "#e8eef6" if theme != "day" else "#1a2b3c"

    def _c(dark: str, day: str) -> str:
        """Pick a colour that stays readable on the dark or the day sky."""
        return day if theme == "day" else dark

    graticule_color = _c("#ffffff", "#20303f")
    graticule_alpha = 0.42 if theme != "day" else 0.30
    arrow_color = _c("#7fe3a8", "#1a6b4a")
    track_color = _c("#3d8bff", "#1f4f9e")
    track_label_color = _c("#9ec5ff", "#1f4f9e")
    from skyfield.api import wgs84

    topo = wgs84.latlon(site.lat, site.lon, elevation_m=site.elev_m)
    observer = earth = eph["earth"] + topo
    t = ts.tt_jd(jd_tt)
    body_pos = np.asarray(observer.at(t).observe(eph[body]).position.km, dtype=float)
    sun_pos = np.asarray(observer.at(t).observe(eph["sun"]).position.km, dtype=float)
    observer_pos = np.zeros(3)  # both vectors above are already observer-relative
    # local horizon (alt/az) tangent basis at the body direction: the zoom is a
    # horizon-oriented view so its x axis is azimuth (scaled by cos alt) and its
    # y axis points to the zenith.  Previously the panel used the celestial
    # east/north frame, which is rotated by the parallactic angle (often ~90°)
    # against the altitude-azimuth panorama and a normal horizon-oriented photo.
    from skyfield.framelib import itrs

    direction0 = body_pos / np.linalg.norm(body_pos)
    rot_itrs = np.asarray(itrs.rotation_at(ts.tt_jd(jd_tt)), dtype=float)
    up_gcrs = rot_itrs.T @ np.asarray(site.up, dtype=float)
    if frame == "celestial":
        basis = sky_basis(direction0)
    else:
        basis = altaz_basis(direction0, up_gcrs)
    if body == "moon":
        texture = load_moon_texture(data_dir)
        rgba, extent, radius_arcmin, distance = _moon_disc_image(
            jd_tt, observer_pos, body_pos, sun_pos, half_arcmin, texture,
            theme=theme, basis=basis)
        rotation = body_frame(MOON_ELEMENTS, jd_tt)
        radius_km = MOON_RADIUS_KM
        image_note = "月面底图：等距圆柱月图（NASA 派生），按真实天平动/取向重投影"
    else:
        image, image_note = load_sun_image(
            data_dir,
            when=dt.datetime.fromtimestamp((jd_tt - 2440587.5) * 86400.0,
                                           tz=dt.timezone.utc).date())
        if image is None:
            raise RuntimeError("SDO/HMI 图像不可用")
        rgba, extent, radius_arcmin, pa = _sun_disc_image(
            jd_tt, observer_pos, body_pos, image, half_arcmin, basis=basis)
        rotation = body_frame(SUN_ELEMENTS, jd_tt)
        radius_km = SUN_RADIUS_KM
    ax.imshow(rgba, extent=extent, origin="lower", zorder=4, interpolation="bilinear")
    # sky background outside the disc
    ax.set_facecolor("#0a1224" if theme != "day" else "#cfe4f7")

    # graticule
    vec = body_pos - observer_pos
    direction = vec / np.linalg.norm(vec)
    distance = float(np.linalg.norm(vec))
    for label, xs, ys in graticule_polylines(rotation, direction, distance,
                                              radius_km, basis=basis):
        ax.plot(xs, ys, color=graticule_color, lw=0.45, alpha=graticule_alpha, zorder=5)
    # limb
    ax.add_patch(Circle((0, 0), radius_arcmin, facecolor="none", edgecolor="#ffffff",
                        lw=1.0, alpha=0.85, zorder=6))
    # north / east arrows
    arrow = radius_arcmin * 0.72
    ax.annotate("", xy=(0, arrow), xytext=(0, 0),
                arrowprops=dict(arrowstyle="-|>", color=arrow_color, lw=1.0), zorder=8)
    ax.annotate("", xy=(arrow, 0), xytext=(0, 0),
                arrowprops=dict(arrowstyle="-|>", color=arrow_color, lw=1.0), zorder=8)
    y_arrow = "天顶（高度角+）" if frame != "celestial" else "天球北"
    x_arrow = "东（方位角+）" if frame != "celestial" else "东（天球）"
    ax.text(0.6, arrow + radius_arcmin * 0.06, y_arrow, fontsize=5.4,
            color=arrow_color, ha="left", va="bottom", zorder=8)
    ax.text(arrow + radius_arcmin * 0.06, 0.4, x_arrow, fontsize=5.4,
            color=arrow_color, ha="left", va="bottom", zorder=8)
    # satellite track inside the zoom
    if track is not None and len(track.get("jd", [])):
        if frame == "celestial":
            xs = np.asarray(track.get("cel_east_arcmin", track.get("east_arcmin", [])),
                            dtype=float)
            ys = np.asarray(track.get("cel_north_arcmin", track.get("north_arcmin", [])),
                            dtype=float)
        else:
            xs = np.asarray(track.get("x_arcmin", track.get("east_arcmin", [])),
                            dtype=float)
            ys = np.asarray(track.get("y_arcmin", track.get("north_arcmin", [])),
                            dtype=float)
        jds = np.asarray(track["jd"], dtype=float)
        inside = np.hypot(xs, ys) < half_arcmin * 0.98
        if inside.sum() > 1:
            ax.plot(xs[inside], ys[inside], color=track_color, lw=1.5, zorder=9,
                    solid_capstyle="round")
            ax.plot(xs[inside][0], ys[inside][0], marker="o", ms=3.0, color=track_color,
                    zorder=9)
            for frac in (0.12, 0.35, 0.62, 0.88):
                k = int(frac * (len(xs[inside]) - 1))
                ax.annotate(f"{_fmt_time(ts, jds[inside][k], tz_hours)}",
                            (xs[inside][k], ys[inside][k]),
                            fontsize=5.0, color=track_label_color, zorder=9,
                            xytext=(3, 3), textcoords="offset points")
    # marks: ingress / centre / egress
    if marks:
        for label, (mx, my, color) in marks.items():
            ax.plot([mx], [my], marker="o", ms=3.4, mfc="none", mec=color, mew=1.0, zorder=10)
            rr = math.hypot(mx, my)
            if rr > 0.55 * radius_arcmin:
                # push the label radially outwards so it clears the disc/graticule
                ux, uy = mx / rr, my / rr
                offset = (ux * 9.0, uy * 9.0)
                ha = "left" if ux >= 0 else "right"
                va = "bottom" if uy >= 0 else "top"
            else:
                offset = (-8.0, 0.0)
                ha, va = "right", "center"
            ax.annotate(label, (mx, my), fontsize=5.4, color=color, zorder=10,
                        xytext=offset, textcoords="offset points", ha=ha, va=va,
                        arrowprops=dict(arrowstyle="-", color=color, lw=0.55,
                                        shrinkA=1, shrinkB=3),
                        bbox=dict(boxstyle="round,pad=0.14", fc="#ffffff", ec=color,
                                  lw=0.5, alpha=0.88))
    ax.set_xlim(-half_arcmin, half_arcmin)
    ax.set_ylim(-half_arcmin, half_arcmin)
    ax.set_aspect("equal")
    outside = "#222b36"
    if frame == "celestial":
        ax.set_xlabel("相对%s心天球东向偏移（′，向右=东）"
                      % ("月" if body == "moon" else "日"),
                      fontsize=6.0, color=outside)
        ax.set_ylabel("相对%s心天球北向偏移（′，向上=北）"
                      % ("月" if body == "moon" else "日"),
                      fontsize=6.2, color=outside)
    else:
        ax.set_xlabel("相对%s心方位偏移（′=Δ方位角×cos高度，向右=方位角增大）"
                      % ("月" if body == "moon" else "日"),
                      fontsize=6.0, color=outside)
        ax.set_ylabel("相对%s心高度偏移（′，向天顶为正）"
                      % ("月" if body == "moon" else "日"),
                      fontsize=6.2, color=outside)
    ax.tick_params(labelsize=5.6, labelcolor=outside, color="#8a95a1", length=2)
    for spine in ax.spines.values():
        spine.set_color("#5a6a80")
    ax.grid(color=graticule_color, alpha=0.10 if theme != "day" else 0.14, lw=0.4)
    if ax_title:
        ax.set_title(f"{'月球' if body == 'moon' else '太阳'}附近局部天空放大（角分坐标）",
                     fontsize=7.4, color=outside, pad=3)
    ax.text(-half_arcmin * 0.96, -half_arcmin * 0.90,
            f"视半径 {radius_arcmin:.1f}′" + (f"  {note_extra}" if note_extra else ""),
            fontsize=5.2, color=text, alpha=0.85, zorder=10)
    ax.text(-half_arcmin * 0.96, -half_arcmin * 0.98, image_note,
            fontsize=4.6, color=text, alpha=0.6, zorder=10)
    if mirror:
        ax.invert_xaxis()
    return {"radius_arcmin": radius_arcmin, "rotation": rotation}


def _fmt_time(ts, jd: float, tz_hours: float = 0.0) -> str:
    """Local time (same zone as the rest of the panorama figure)."""
    stamp = ts.tt_jd(jd).utc_datetime() + dt.timedelta(hours=float(tz_hours))
    return stamp.strftime("%H:%M:%S")
