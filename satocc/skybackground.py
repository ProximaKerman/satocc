# -*- coding: utf-8 -*-
"""Sky backgrounds for the panorama sky charts.

* **Day** — a vertical blue gradient (deeper blue towards the zenith) plus the
  solar disc when the Sun is above the horizon.
* **Twilight** — dark blue base with a warm glow around the Sun's azimuth near
  the horizon.
* **Night** — dark gradient plus the real bright stars from the Yale Bright Star
  Catalogue (BSC5, V ≤ 6.5, 9 110 stars; the 574 kB ASCII file is downloaded
  once and cached) projected into the local alt-az frame for the observation
  time.

The star catalogue URL is ``http://tdc-www.harvard.edu/catalogs/ybsc5.gz``
(a copy of the ADC CD-ROM catalogue, freely redistributable).
"""
from __future__ import annotations

import gzip
import math
import os
import urllib.request

import numpy as np

BSC5_URL = "http://tdc-www.harvard.edu/catalogs/ybsc5.gz"
BSC5_FILE = "ybsc5.gz"


# ---------------------------------------------------------------------------
# bright stars
# ---------------------------------------------------------------------------

def _parse_bsc5(text: str) -> dict:
    ra_hours, dec_deg, vmag = [], [], []
    names = []
    for line in text.splitlines():
        if len(line) < 107:
            continue
        try:
            ra_field = line[75:83]          # hhmmss.s
            dec_field = line[83:90]         # ±ddmmss
            mag_field = line[103:107]
            if not ra_field.strip() or not dec_field.strip() or not mag_field.strip():
                continue
            hh, mm = int(ra_field[0:2]), int(ra_field[2:4])
            ss = float(ra_field[4:8])
            sign = -1.0 if dec_field[0] == "-" else 1.0
            dd, dm, ds = int(dec_field[1:3]), int(dec_field[3:5]), int(dec_field[5:7])
            mag = float(mag_field)
        except (ValueError, IndexError):
            continue
        ra_hours.append(hh + mm / 60.0 + ss / 3600.0)
        dec_deg.append(sign * (dd + dm / 60.0 + ds / 3600.0))
        vmag.append(mag)
        names.append(line[4:14].strip())
    return {"ra_hours": np.array(ra_hours), "dec_deg": np.array(dec_deg),
            "vmag": np.array(vmag), "name": names}


def load_bright_stars(data_dir: str = "data", verbose: bool = False) -> dict:
    """Download/parse the BSC5 catalogue (cached as a small ``.npz``)."""
    root = os.path.join(os.path.abspath(data_dir or "data"), "stars")
    os.makedirs(root, exist_ok=True)
    npz = os.path.join(root, "bsc5.npz")
    if os.path.exists(npz):
        data = np.load(npz, allow_pickle=True)
        return {"ra_hours": data["ra_hours"], "dec_deg": data["dec_deg"],
                "vmag": data["vmag"], "name": list(data["name"])}
    gz = os.path.join(root, BSC5_FILE)
    if not os.path.exists(gz):
        if verbose:
            print(f"[stars] downloading {BSC5_URL} …")
        request = urllib.request.Request(BSC5_URL, headers={"User-Agent": "satocc/0.3 stars"})
        with urllib.request.urlopen(request, timeout=120) as response:
            payload = response.read()
        with open(gz, "wb") as fh:
            fh.write(payload)
    with gzip.open(gz, "rt", encoding="ascii", errors="replace") as fh:
        parsed = _parse_bsc5(fh.read())
    np.savez_compressed(npz, **{k: v for k, v in parsed.items() if k != "name"},
                        name=np.array(parsed["name"], dtype=object))
    if verbose:
        print(f"[stars] {len(parsed['vmag'])} bright stars loaded")
    return parsed


def stars_altaz(ts, eph, site_lat: float, site_lon: float, site_elev_m: float,
                jd_tt: float, stars: dict):
    """Project the bright stars into the local alt-az frame at one instant."""
    from skyfield.api import Star, wgs84

    earth = eph["earth"]
    t = ts.tt_jd(jd_tt)
    star_objects = Star(ra_hours=stars["ra_hours"], dec_degrees=stars["dec_deg"])
    topo = wgs84.latlon(site_lat, site_lon, elevation_m=site_elev_m)
    observer = earth + topo
    alt, az, _ = observer.at(t).observe(star_objects).apparent().altaz()
    return np.asarray(alt.degrees, dtype=float), np.asarray(az.degrees, dtype=float)


# ---------------------------------------------------------------------------
# styles
# ---------------------------------------------------------------------------

def sky_mode(sun_alt_deg: float) -> str:
    if sun_alt_deg > -0.5:
        return "day"
    if sun_alt_deg > -18.0:
        return "twilight"
    return "night"


def theme_for(mode: str) -> dict:
    if mode == "day":
        return {"top": "#a8c8e8", "bottom": "#dcecf9", "text": "#1a2b3c",
                "grid": "#ffffff66", "frame": "#5b7fa6"}
    if mode == "twilight":
        return {"top": "#0e1a33", "bottom": "#3b2a4a", "text": "#e8eef6",
                "grid": "#ffffff2a", "frame": "#7f8ea8"}
    return {"top": "#02040a", "bottom": "#0a1224", "text": "#dfe7f2",
            "grid": "#ffffff22", "frame": "#5a6a80"}


def _gradient(ax, xlim, ylim, top: str, bottom: str, zorder=0):
    from matplotlib.colors import to_rgb

    top_rgb = np.array(to_rgb(top))
    bottom_rgb = np.array(to_rgb(bottom))
    n = 256
    image = np.zeros((n, 1, 3))
    for i in range(n):
        image[i, 0] = bottom_rgb * (1 - i / (n - 1)) + top_rgb * (i / (n - 1))
    ax.imshow(image, extent=(xlim[0], xlim[1], ylim[0], ylim[1]), aspect="auto",
              origin="lower", zorder=zorder, interpolation="bicubic")


def draw_day_sky(ax, xlim, ylim, mode: str = "day", sun_az: float | None = None,
                 sun_alt: float | None = None, zorder=0):
    """Gradient background; twilight adds a warm glow toward the Sun."""
    theme = theme_for(mode)
    _gradient(ax, xlim, ylim, theme["top"], theme["bottom"], zorder=zorder)
    if mode == "twilight" and sun_az is not None:
        from matplotlib.colors import LinearSegmentedColormap

        nx, ny = 160, 90
        xs = np.linspace(xlim[0], xlim[1], nx)
        ys = np.linspace(ylim[0], ylim[1], ny)
        X, Y = np.meshgrid(xs, ys)
        daz = np.abs(((X - sun_az + 180.0) % 360.0) - 180.0)
        # narrow, low glow: a broad 55° stencil painted the whole plot edge red
        glow = np.exp(-(daz / 32.0) ** 2) * np.exp(-np.clip(Y, 0, None) / 9.0)
        cmap = LinearSegmentedColormap.from_list(
            "tw", [(0, 0, 0, 0), (0.95, 0.52, 0.20, 1.0)])
        ax.imshow(np.clip(glow, 0, 1), extent=(xlim[0], xlim[1], ylim[0], ylim[1]),
                  aspect="auto", origin="lower", cmap=cmap, alpha=0.42, zorder=zorder + 0.1)
    return theme

def star_marker_size(vmag):
    """Scatter size and alpha for a list of V magnitudes (shared by all charts)."""
    m = np.asarray(vmag, dtype=float)
    size = 1.2 + 55.0 * 10.0 ** (-0.42 * (m + 1.0))
    size = np.clip(size, 0.8, 38.0)
    alpha = np.clip(0.35 + 0.65 * 10.0 ** (-0.25 * (m - 1.5)), 0.25, 1.0)
    return size, alpha


def draw_stars(ax, alt, az, vmag, xlim, ylim, zorder=0.6):
    """Scatter the visible bright stars inside the plotted azimuth window."""
    if len(alt) == 0:
        return
    keep = (alt > ylim[0]) & (alt < ylim[1])
    if xlim[1] - xlim[0] > 360.0:  # unwrapped window: duplicate stars by 360°
        pass
    az_plot = az.copy()
    xs, ys, mags = [], [], []
    for shift in (-360.0, 0.0, 360.0):
        candidate = az_plot + shift
        mask = keep & (candidate >= xlim[0]) & (candidate <= xlim[1])
        xs.append(candidate[mask])
        ys.append(alt[mask])
        mags.append(vmag[mask])
    x = np.concatenate(xs)
    y = np.concatenate(ys)
    m = np.concatenate(mags)
    if len(x) == 0:
        return
    size, alpha = star_marker_size(m)
    ax.scatter(x, y, s=size, c="white", alpha=alpha, linewidths=0, zorder=zorder)


def draw_sun_disc(ax, sun_alt: float, sun_az: float, zorder=0.7):
    from matplotlib.patches import Circle

    if sun_alt is None or sun_alt <= 0:
        return
    ax.scatter([sun_az], [sun_alt], s=260, c="#ffd24d", alpha=0.35, linewidths=0, zorder=zorder)
    ax.scatter([sun_az], [sun_alt], s=90, c="#fff3b0", alpha=0.95, linewidths=0, zorder=zorder + 0.1)
