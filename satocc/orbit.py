# -*- coding: utf-8 -*-
"""Orbit visualisation: a 3-D inertial orbit plot and an animated ground track.

The module turns the dense :class:`satocc.tracks.Track` used by the rest of the
program into two presentation products that share one sampled data object
(:class:`OrbitSamples`):

* **3-D orbit** — the satellite track drawn around an **opaque Earth textured
  with NASA's Blue Marble** (the 2048×1024 equirectangular image from NASA
  Visible Earth / SVS, public domain) in the geocentric inertial frame
  (ICRS/GCRS).  The Earth is oriented with the IERS rotation matrix at the start
  of the window (precession, nutation, Earth rotation and polar motion
  included).  A graticule is drawn on the globe with the equator and the prime
  meridian highlighted in different colours.  The orbit line is **clipped where
  the Earth hides it, and the clipping is recomputed in real time while the
  view is rotated with the mouse** (matplotlib's 3d axes has no depth buffer,
  so the visible faces / line samples are switched by the configured camera).
* **2-D ground track** — the sub-satellite points on the same Blue Marble world
  map, available both as a static figure (per-point sunlit / eclipse styling,
  with the day-night terminator drawn for the *window start* instant and
  clearly labelled as such) and as an :class:`GroundTrackAnimation` that moves
  the satellite, the accumulated trail and the terminator through the window in
  real time.  The animated form is what the GUI uses, because a single static
  terminator over a multi-revolution track would silently mix different epochs.

Both figures report the osculating orbital elements at the window start
(semi-major axis, eccentricity, inclination, period, perigee/apogee altitude),
derived from the very same position/velocity samples.

The drawing functions follow the convention of :mod:`satocc.plot`: ``draw_*``
renders onto an existing ``(fig, ax)`` pair (GUI canvases) while ``plot_*``
creates a figure, saves a PNG and closes it (CLI / report scripts).
"""
from __future__ import annotations

import csv
import datetime as dt
import io
import math
import os
import urllib.request
import warnings
from dataclasses import dataclass, field

import numpy as np

from . import geom, plot as plot_mod

#: geocentric gravitational constant of the Earth [km^3/s^2] (IERS / WGS84)
MU_EARTH = 398600.4418
#: spherical radius used for shadow computations and the 3-D globe [km]
EARTH_R_KM = geom.EARTH_MEAN_RADIUS
#: one colour per revolution (also used by the 3-D view)
ORBIT_COLORS = ("#38bdf8", "#fb923c", "#34d399", "#c084fc", "#f87171")
#: colours of the start / end / satellite markers
START_COLOR = "#1a9850"
END_COLOR = "#d73027"
SAT_COLOR = "#f6c445"
#: highlighted graticule lines
EQUATOR_COLOR = "#ffd166"
MERIDIAN_COLOR = "#f472b6"
#: night-side tint for the 2-D map / animations (rgba, alpha is fairly strong so
#: the day/night boundary is obvious even on the dark Blue Marble oceans)
NIGHT_RGBA = (0.01, 0.03, 0.10, 0.55)
#: half-width (in sin(solar altitude)) of the animated terminator line
TERMINATOR_EPS = 0.012

#: NASA Blue Marble (public domain, NASA Visible Earth / SVS), mirrored copies
BLUE_MARBLE_FILE = "blue_marble_2048.png"
BLUE_MARBLE_URLS = (
    "https://svs.gsfc.nasa.gov/vis/a000000/a002900/a002915/bluemarble-2048.png",
    "https://threejs.org/examples/textures/planets/earth_atmos_2048.jpg",
)
_BLUE_MARBLE_ATTRIBUTION = ("地球底图：NASA Blue Marble（NASA Visible Earth / SVS，"
                            "公有领域）")


# ---------------------------------------------------------------------------
# sampled orbit
# ---------------------------------------------------------------------------

@dataclass
class OrbitSamples:
    """Sampled orbit in both the inertial and the Earth-fixed frame.

    All positions are kilometres.  ``pos_icrs`` is the geocentric inertial
    (ICRS/GCRS) position, exactly as the :class:`~satocc.tracks.Track` provides
    it; ``pos_itrs`` is the same point expressed in the Earth-fixed WGS84 frame
    after applying the full IERS rotation at each epoch.  ``lat``/``lon`` are
    the WGS84 geodetic sub-satellite coordinates.  ``rotations`` stores the
    per-sample GCRS→ITRS matrices (``(n, 3, 3)``) which the animation needs to
    move the day-night terminator correctly.
    """

    jd_tt: np.ndarray                 # (n,) TT Julian dates
    pos_icrs: np.ndarray              # (3, n) km inertial
    pos_itrs: np.ndarray              # (3, n) km Earth-fixed
    lat: np.ndarray                   # (n,) deg
    lon: np.ndarray                   # (n,) deg
    height_km: np.ndarray             # (n,) km above the WGS84 ellipsoid
    sunlit: np.ndarray                # (n,) bool
    jd_epoch: float                   # TT of the window start (Earth orientation)
    elements: dict                    # osculating elements at ``jd_epoch``
    name: str = "satellite"
    meta: dict = field(default_factory=dict)
    itrs_to_gcrs: np.ndarray | None = None   # (3, 3) at ``jd_epoch``
    gcrs_to_itrs: np.ndarray | None = None   # (3, 3) at ``jd_epoch``
    sun_icrs: np.ndarray | None = None       # (3, n) geocentric Sun [km]
    rotations: np.ndarray | None = None      # (n, 3, 3) GCRS->ITRS per sample

    @property
    def n(self) -> int:
        return int(len(self.jd_tt))

    @property
    def period_s(self) -> float:
        return float(self.elements.get("period_s", 0.0))

    @property
    def duration_s(self) -> float:
        return float((self.jd_tt[-1] - self.jd_tt[0]) * 86400.0) if self.n else 0.0

    @property
    def revolutions(self) -> float:
        period = self.period_s
        return self.duration_s / period if period > 0 else 0.0

    @property
    def altitude_min_km(self) -> float:
        return float(np.min(self.height_km)) if self.n else float("nan")

    @property
    def altitude_max_km(self) -> float:
        return float(np.max(self.height_km)) if self.n else float("nan")

    def orbit_index(self) -> np.ndarray:
        """0-based revolution number for every sample."""
        period = self.period_s
        if period <= 0 or self.n == 0:
            return np.zeros(self.n, dtype=int)
        idx = np.floor((self.jd_tt - self.jd_tt[0]) * 86400.0 / period).astype(int)
        return np.clip(idx, 0, max(0, int(math.ceil(self.revolutions)) - 1))

    def rotation_at(self, index: int) -> np.ndarray | None:
        """GCRS→ITRS matrix at sample ``index`` (falls back to the epoch one)."""
        if self.rotations is not None and 0 <= index < len(self.rotations):
            return np.asarray(self.rotations[index], dtype=float)
        return self.gcrs_to_itrs


# ---------------------------------------------------------------------------
# osculating elements
# ---------------------------------------------------------------------------

def osculating_elements(pos_km, vel_km_s, mu: float = MU_EARTH,
                        earth_radius_km: float = EARTH_R_KM) -> dict:
    """Classical osculating elements of a geocentric state vector.

    ``pos_km``/``vel_km_s`` are in the inertial frame used for the propagation
    (ICRS), which is close enough to the true equator of date for the display
    purpose of this module (the difference only shows up in the node / argument
    of perigee angles, at the arc-minute level).

    Returns ``dict`` with ``a_km``, ``ecc``, ``inc_deg``, ``raan_deg``,
    ``argp_deg``, ``true_anomaly_deg``, ``period_s``, ``perigee_alt_km``,
    ``apogee_alt_km`` and ``mean_motion_rev_day``.
    """
    r = np.asarray(pos_km, dtype=float)
    v = np.asarray(vel_km_s, dtype=float)
    rn = float(np.linalg.norm(r))
    vn2 = float(np.dot(v, v))
    if rn <= 0.0:
        raise ValueError("position vector must be non-zero")
    h_vec = np.cross(r, v)
    hn = float(np.linalg.norm(h_vec))
    e_vec = np.cross(v, h_vec) / mu - r / rn
    e = float(np.linalg.norm(e_vec))
    energy = vn2 / 2.0 - mu / rn
    a = -mu / (2.0 * energy) if abs(energy) > 0.0 else float("inf")
    inc = math.degrees(math.acos(max(-1.0, min(1.0, h_vec[2] / hn)))) if hn > 0 else 0.0

    n_vec = np.cross(np.array([0.0, 0.0, 1.0]), h_vec)
    nn = float(np.linalg.norm(n_vec))
    if nn > 1e-12 and e > 1e-9:
        raan = math.degrees(math.atan2(n_vec[1], n_vec[0])) % 360.0
        cos_w = float(np.dot(n_vec, e_vec)) / (nn * e)
        sin_w = float(np.dot(np.cross(n_vec, e_vec), h_vec)) / (nn * e * hn)
        argp = math.degrees(math.atan2(sin_w, cos_w)) % 360.0
        cos_nu = float(np.dot(e_vec, r)) / (e * rn)
        sin_nu = float(np.dot(np.cross(e_vec, r), h_vec)) / (e * rn * hn)
        nu = math.degrees(math.atan2(sin_nu, cos_nu)) % 360.0
    else:  # circular or equatorial: undefined angles are reported as zero
        raan = math.degrees(math.atan2(n_vec[1], n_vec[0])) % 360.0 if nn > 1e-12 else 0.0
        argp = 0.0
        nu = math.degrees(math.atan2(r[1], r[0])) % 360.0 if nn <= 1e-12 else 0.0

    period = 2.0 * math.pi * math.sqrt(a ** 3 / mu) if a > 0 and math.isfinite(a) else float("inf")
    perigee = a * (1.0 - e) - earth_radius_km if math.isfinite(a) and a > 0 else float("nan")
    apogee = a * (1.0 + e) - earth_radius_km if math.isfinite(a) and a > 0 else float("nan")
    return {
        "a_km": float(a),
        "ecc": float(e),
        "inc_deg": float(inc),
        "raan_deg": float(raan),
        "argp_deg": float(argp),
        "true_anomaly_deg": float(nu),
        "period_s": float(period),
        "perigee_alt_km": float(perigee),
        "apogee_alt_km": float(apogee),
        "mean_motion_rev_day": float(86400.0 / period) if period > 0 and math.isfinite(period) else float("nan"),
    }


def format_elements(elements: dict) -> str:
    """One-line Chinese summary of :func:`osculating_elements`."""
    if not elements:
        return ""
    inc = elements.get("inc_deg")
    period = elements.get("period_s", float("nan"))
    minutes = period / 60.0 if math.isfinite(period) else float("nan")
    return (f"a={elements.get('a_km', 0.0):.1f} km，e={elements.get('ecc', 0.0):.5f}，"
            f"i={inc:.2f}°，周期 {minutes:.2f} min；"
            f"近地点 {elements.get('perigee_alt_km', float('nan')):.0f} km，"
            f"远地点 {elements.get('apogee_alt_km', float('nan')):.0f} km")


# ---------------------------------------------------------------------------
# sampling
# ---------------------------------------------------------------------------

def _sunlit_mask(pos_icrs: np.ndarray, sun_icrs: np.ndarray,
                 earth_radius_km: float = EARTH_R_KM) -> np.ndarray:
    """Boolean shadow state per sample (cylindrical umbra approximation).

    A sample is in shadow when the ray from the satellite towards the Sun
    passes through the Earth: the Sun direction has a negative component along
    the satellite position (Earth is between) and the distance from the Earth's
    centre to that ray is smaller than the Earth radius.  Penumbra transition
    lasts only a few seconds for LEO satellites, far below the sampling step
    used here.
    """
    sat = np.asarray(pos_icrs, dtype=float)
    sun = np.asarray(sun_icrs, dtype=float)
    direction = sun - sat
    norm = np.linalg.norm(direction, axis=0)
    direction = direction / np.maximum(norm, 1e-9)
    along = np.einsum("ij,ij->j", sat, direction)          # <0: Earth is ahead
    perp2 = np.einsum("ij,ij->j", sat, sat) - along ** 2    # squared axis distance
    return ~((along < 0.0) & (perp2 < earth_radius_km ** 2))


def build_orbit_samples(track, ts, jd0: float, jd1: float | None = None,
                        step_s: float = 10.0, orbits: float | None = None,
                        sun_track=None, name: str = "",
                        max_samples: int = 20000) -> OrbitSamples:
    """Sample ``track`` for the orbit figures.

    ``orbits`` (when given) defines the displayed span as that many revolutions
    starting at ``jd0``; otherwise the span is ``jd0`` … ``jd1``.  Either way the
    result is clipped to the track coverage (an OEM ephemeris only covers the
    days after its creation).  The Sun track is optional and only used for the
    eclipse colouring / day-night terminator.
    """
    jd0 = float(jd0)
    track_start = float(np.min(track.jd_tt))
    track_end = float(np.max(track.jd_tt))
    jd0 = max(jd0, track_start)
    if jd0 >= track_end:
        raise ValueError("轨道起点超出星历覆盖范围")
    pos0, vel0 = track.state(jd0)
    elements = osculating_elements(pos0, vel0)
    period_s = elements["period_s"]
    span_limit = track_end if jd1 is None else min(float(jd1), track_end)
    if orbits is not None:
        if period_s <= 0 or not math.isfinite(period_s):
            raise ValueError("无法确定轨道周期，请给出时间窗口")
        wanted_end = jd0 + float(orbits) * period_s / 86400.0
    else:
        wanted_end = span_limit
    jd_end = min(wanted_end, span_limit)
    if jd_end <= jd0:
        raise ValueError("轨道展示时间窗口与轨道数据覆盖范围没有交集")
    span_s = (jd_end - jd0) * 86400.0
    step_s = float(step_s)
    if step_s <= 0:
        raise ValueError("采样步长必须大于 0")
    if span_s / step_s + 1 > max_samples:
        step_s = span_s / (max_samples - 1)
    n = int(math.ceil(span_s / step_s)) + 1
    jd = jd0 + np.arange(n) * (step_s / 86400.0)
    if jd[-1] < jd_end:
        jd = np.append(jd, jd_end)
    else:
        jd[-1] = jd_end

    pos = np.empty((3, len(jd)))
    for k, value in enumerate(jd):
        pos[:, k] = track.state(float(value))[0]

    # IERS rotation for every epoch, in one batched call
    from skyfield.framelib import itrs

    times = ts.tt_jd(jd)
    rot = np.asarray(itrs.rotation_at(times), dtype=float)      # (3, 3, n)
    rotations = np.moveaxis(rot, -1, 0)                         # (n, 3, 3)
    pos_itrs = np.einsum("ijk,jk->ik", rot, pos)
    epoch_times = ts.tt_jd(jd0)
    epoch_rot = np.asarray(itrs.rotation_at(epoch_times), dtype=float)  # (3, 3)

    lat = np.empty(len(jd))
    lon = np.empty(len(jd))
    height = np.empty(len(jd))
    for k in range(len(jd)):
        lat[k], lon[k], height[k] = geom.ecef_to_geodetic(pos_itrs[:, k])

    sun_icrs = None
    sunlit = np.ones(len(jd), dtype=bool)
    if sun_track is not None:
        try:
            sun_icrs = np.column_stack([sun_track.state(float(value))[0] for value in jd])
            sunlit = _sunlit_mask(pos, sun_icrs)
        except ValueError:  # Sun track does not span the window: skip shading
            sun_icrs = None
            sunlit = np.ones(len(jd), dtype=bool)

    meta = {
        "source": track.meta.get("source", ""),
        "frame": "ICRS/GCRS (geocentric inertial)",
        "orbit_source": track.meta.get("source", ""),
        "creation_date": track.meta.get("creation_date"),
        "start": track.meta.get("start"),
        "end": track.meta.get("end"),
        "step_s": float(step_s),
        "sample_count": int(len(jd)),
        "revolutions": float(span_s / period_s) if period_s > 0 else 0.0,
    }
    return OrbitSamples(jd_tt=jd, pos_icrs=pos, pos_itrs=pos_itrs,
                        lat=lat, lon=lon, height_km=height, sunlit=sunlit,
                        jd_epoch=jd0, elements=elements, name=name or track.name or "satellite",
                        meta=meta, itrs_to_gcrs=epoch_rot.T, gcrs_to_itrs=epoch_rot,
                        sun_icrs=sun_icrs, rotations=rotations)


# ---------------------------------------------------------------------------
# small helpers
# ---------------------------------------------------------------------------

def _local_str(ts, jd: float, tz_hours: float, fmt: str = "%H:%M:%S") -> str:
    stamp = dt.datetime.strptime(ts.tt_jd(float(jd)).utc_strftime("%Y-%m-%dT%H:%M:%S"),
                                 "%Y-%m-%dT%H:%M:%S")
    return (stamp + dt.timedelta(hours=float(tz_hours))).strftime(fmt)


def _utc_str(ts, jd: float, fmt: str = "%Y-%m-%d %H:%M:%S") -> str:
    stamp = dt.datetime.strptime(ts.tt_jd(float(jd)).utc_strftime("%Y-%m-%dT%H:%M:%S"),
                                 "%Y-%m-%dT%H:%M:%S")
    return stamp.strftime(fmt)


def _camera_vector(elev_deg: float, azim_deg: float) -> np.ndarray:
    """Unit vector from the scene centre towards the mplot3d camera."""
    elev = math.radians(float(elev_deg))
    azim = math.radians(float(azim_deg))
    return np.array([math.cos(elev) * math.cos(azim),
                     math.cos(elev) * math.sin(azim),
                     math.sin(elev)])


def _split_runs(keys_a, keys_b):
    """Index runs where either key stays constant (used for drawing runs)."""
    n = len(keys_a)
    if n == 0:
        return []
    breaks = np.zeros(n, dtype=bool)
    breaks[1:] = (keys_a[1:] != keys_a[:-1]) | (keys_b[1:] != keys_b[:-1])
    runs = []
    start = 0
    for i in range(1, n + 1):
        if i == n or breaks[i]:
            runs.append((start, i - 1))
            start = i
    return runs


def _run_index(orbit_key: int, sunlit_key: bool, start: int, end: int):
    return {"orbit": int(orbit_key), "sunlit": bool(sunlit_key),
            "start": int(start), "end": int(end)}


def ground_track_runs(samples: OrbitSamples):
    """Split the ground track into drawable runs.

    Each run has a constant revolution index and sunlit flag and never jumps
    across the ±180° anti-meridian, so it can be drawn as one polyline.
    Returns a list of dicts ``{orbit, sunlit, start, end}``.
    """
    if samples.n == 0:
        return []
    orbit = samples.orbit_index()
    sunlit = np.asarray(samples.sunlit, dtype=bool)
    runs = []
    for start, end in _split_runs(orbit, sunlit):
        lons = np.asarray(samples.lon[start:end + 1], dtype=float)
        cuts = [0]
        for jump in np.flatnonzero(np.abs(np.diff(lons)) > 180.0):
            cuts.append(int(jump) + 1)
        cuts.append(len(lons))
        for lo, hi in zip(cuts[:-1], cuts[1:]):
            if hi - lo < 2:
                continue
            runs.append(_run_index(orbit[start], sunlit[start],
                                   start + lo, start + hi - 1))
    return runs


def _nan_visible(points_icrs: np.ndarray, camera: np.ndarray,
                 earth_radius_km: float = EARTH_R_KM) -> np.ndarray:
    """Copy of ``points`` with the samples hidden behind the Earth set to NaN.

    The Earth is treated as an opaque sphere; a sample is hidden when it lies
    on the far side of the planet and the line of sight to the camera passes
    through the terrestrial disc (orthographic approximation, which matches the
    default matplotlib 3-d projection closely enough for line clipping).
    """
    pts = np.asarray(points_icrs, dtype=float).copy()
    if len(pts) == 0:
        return pts
    along = pts @ camera
    perp2 = np.einsum("ij,ij->i", pts, pts) - along ** 2
    hidden = (along < 0.0) & (perp2 < earth_radius_km ** 2)
    pts[hidden] = np.nan
    return pts


def _repeat_nan(arrays):
    """Concatenate 3-D polylines inserting a NaN row between consecutive ones."""
    if not arrays:
        return np.empty((0, 3))
    out = []
    for k, arr in enumerate(arrays):
        if k:
            out.append(np.full((1, 3), np.nan))
        out.append(np.asarray(arr, dtype=float))
    return np.vstack(out)


# ---------------------------------------------------------------------------
# NASA Blue Marble texture
# ---------------------------------------------------------------------------

_TEXTURE_CACHE: dict[tuple, np.ndarray] = {}


def earth_texture_path(data_dir: str) -> str:
    """Path of the cached NASA Blue Marble equirectangular image."""
    return os.path.join(os.path.abspath(data_dir), "earth", BLUE_MARBLE_FILE)


def load_earth_texture(data_dir: str, allow_download: bool = True,
                       verbose: bool = False) -> np.ndarray | None:
    """Load (downloading once if needed) the Blue Marble texture.

    Returns an ``(H, W, 3)`` float array in 0…1 with row 0 at the north pole,
    or ``None`` when the image is unavailable and downloading is not allowed /
    failed — callers then fall back to the Natural Earth land polygons.
    """
    path = earth_texture_path(data_dir)
    try:
        mtime = os.path.getmtime(path)
    except OSError:
        mtime = 0.0
    key = (path, mtime)
    cached = _TEXTURE_CACHE.get(key)
    if cached is not None:
        return cached
    if not mtime:
        if not allow_download:
            return None
        os.makedirs(os.path.dirname(path), exist_ok=True)
        tmp = path + ".part"
        for url in BLUE_MARBLE_URLS:
            try:
                if verbose:
                    print(f"[orbit] downloading Earth texture {url}")
                with urllib.request.urlopen(url, timeout=90) as response, \
                        open(tmp, "wb") as handle:
                    handle.write(response.read())
                os.replace(tmp, path)
                mtime = os.path.getmtime(path)
                break
            except Exception as exc:  # pragma: no cover - network dependent
                warnings.warn(f"could not download the Blue Marble texture from "
                              f"{url}: {exc}", RuntimeWarning)
                try:
                    os.remove(tmp)
                except OSError:
                    pass
        if not mtime:
            return None
    try:
        from PIL import Image

        with Image.open(path) as image:
            texture = np.asarray(image.convert("RGB"), dtype=float) / 255.0
    except Exception as exc:  # pragma: no cover - broken cache file
        warnings.warn(f"could not read the Earth texture {path}: {exc}", RuntimeWarning)
        return None
    _TEXTURE_CACHE[key] = texture
    return texture


def _sample_texture(texture: np.ndarray, lat_deg, lon_deg) -> np.ndarray:
    """Bilinear-free nearest sampling of an equirectangular texture."""
    height, width = texture.shape[:2]
    lat = np.asarray(lat_deg, dtype=float)
    lon = np.asarray(lon_deg, dtype=float)
    cols = np.clip(((lon + 180.0) % 360.0) / 360.0 * (width - 1), 0, width - 1).astype(int)
    rows = np.clip((90.0 - lat) / 180.0 * (height - 1), 0, height - 1).astype(int)
    return texture[rows, cols]


_DISPLAY_TEXTURE_CACHE: dict[tuple, np.ndarray] = {}


def display_texture(texture: np.ndarray | None) -> np.ndarray | None:
    """Brighten the Blue Marble a little so tracks / night tint stay visible."""
    if texture is None:
        return None
    key = (id(texture), texture.shape)
    cached = _DISPLAY_TEXTURE_CACHE.get(key)
    if cached is not None:
        return cached
    display = np.clip(np.power(np.clip(texture, 0.0, 1.0), 0.78) * 1.05, 0.0, 1.0)
    _DISPLAY_TEXTURE_CACHE[key] = display
    return display


# ---------------------------------------------------------------------------
# 3-D globe: NASA Blue Marble rendered by orthographic ray casting
# ---------------------------------------------------------------------------
# matplotlib's mplot3d has no depth buffer, and drawing a textured sphere as a
# polygon mesh is both blocky (one colour per face) and slow.  The globe is
# therefore rendered here as an RGBA raster — one orthographic ray per pixel
# with a Blue Marble texture lookup, a graticule overlay and limb shading — and
# shown in a separate tightly-positioned axes *under* the transparent 3-D axes.
# The orbit lines and markers stay real 3-D artists (NaN-clipped where the
# Earth hides them), so dragging the view updates the occlusion in real time.

def _sphere_basis(camera: np.ndarray):
    """Right/up screen basis vectors for an orthographic camera direction."""
    up0 = np.array([0.0, 0.0, 1.0])
    right = np.cross(up0, camera)
    if np.linalg.norm(right) < 1e-9:
        right = np.array([1.0, 0.0, 0.0])
    right = right / np.linalg.norm(right)
    up = np.cross(camera, right)
    return right, up


def _view_basis(ax) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Screen-right / screen-up / towards-viewer unit vectors in data space.

    Taken from matplotlib's own projection matrix instead of being rebuilt from
    ``(elev, azim)``: mplot3d's default *arcball* mouse rotation also changes the
    **roll** angle while dragging (and flips the up vector when |elev| > 90°),
    so a naive ``(elev, azim)`` basis makes the raster globe rotate against the
    real 3D artists.  The first two rows of ``get_proj()`` are proportional to
    the data-space screen-right / screen-up directions for the orthographic
    projection used here; their cross product is the direction towards the
    viewer.
    """
    matrix = np.asarray(ax.get_proj(), dtype=float)
    right = np.asarray(matrix[0, :3], dtype=float)
    up = np.asarray(matrix[1, :3], dtype=float)
    nr = np.linalg.norm(right)
    nu = np.linalg.norm(up)
    if nr < 1e-12 or nu < 1e-12:  # pragma: no cover - degenerate matrix
        camera = _camera_vector(ax.elev, ax.azim)
        right, up = _sphere_basis(camera)
        return right, up, camera
    right = right / nr
    up = up / nu
    viewer = np.cross(right, up)
    nv = np.linalg.norm(viewer)
    if nv > 0:
        viewer = viewer / nv
    return right, up, viewer


def _render_globe_texture(camera: np.ndarray, matrix: np.ndarray,
                          texture: np.ndarray | None, size: int = 560,
                          graticule: bool = True,
                          radius_km: float = EARTH_R_KM,
                          right: np.ndarray | None = None,
                          up: np.ndarray | None = None,
                          sun_ecef: np.ndarray | None = None) -> np.ndarray:
    """Orthographic ray-cast of the Blue Marble sphere (RGBA, size × size).

    ``right``/``up`` are the data-space screen basis vectors; when omitted a
    basis derived from the camera direction is used (only valid for roll = 0
    and |elev| ≤ 90°, which is why ``draw_orbit_3d`` always passes the exact
    basis from :func:`_view_basis`).
    """
    size = max(64, int(size))
    yy, xx = np.mgrid[-1.0:1.0:complex(0, size), -1.0:1.0:complex(0, size)]
    r2 = xx * xx + yy * yy
    inside = r2 <= 1.0
    z = np.sqrt(np.clip(1.0 - r2, 0.0, 1.0))
    if right is None or up is None:
        right, up = _sphere_basis(camera)
    right = np.asarray(right, dtype=float)
    up = np.asarray(up, dtype=float)
    direction = (xx[..., None] * right + yy[..., None] * up
                 + z[..., None] * camera)
    # world (ICRS) -> Earth-fixed: matrix maps ITRS->ICRS, so its transpose does
    # the inverse rotation
    ecef = np.einsum("ij,...j->...i", np.asarray(matrix, dtype=float).T, direction)
    lat = np.degrees(np.arcsin(np.clip(ecef[..., 2], -1.0, 1.0)))
    lon = np.degrees(np.arctan2(ecef[..., 1], ecef[..., 0]))

    if texture is not None:
        height, width = texture.shape[:2]
        cols = np.clip(((lon + 180.0) % 360.0) / 360.0 * (width - 1),
                       0, width - 1).astype(np.int32)
        rows = np.clip((90.0 - lat) / 180.0 * (height - 1),
                       0, height - 1).astype(np.int32)
        rgb = np.array(display_texture(texture)[rows, cols], dtype=float)
    else:  # offline fallback: plain blue ocean
        rgb = np.broadcast_to(np.array([0.10, 0.30, 0.47]),
                              lat.shape + (3,)).copy()

    # gentle limb darkening so the opaque sphere reads as a sphere
    brightness = 0.62 + 0.38 * np.clip(z, 0.0, 1.0) ** 0.45
    rgb *= brightness[..., None]

    # real-time day/night shading: the sun direction is given in the Earth-fixed
    # frame, so this terminator moves with the time slider (ECEF frame) while the
    # continents stay fixed.
    if sun_ecef is not None:
        sun_hat = np.asarray(sun_ecef, dtype=float)
        norm = float(np.linalg.norm(sun_hat))
        if norm > 0.0:
            sun_hat = sun_hat / norm
            lambert = np.einsum("...i,i->...", ecef, sun_hat)
            day = np.clip((lambert + 0.10) / 0.20, 0.0, 1.0)
            day = day * day * (3.0 - 2.0 * day)       # smooth terminator
            night_rgb = rgb * 0.34 + np.array([0.012, 0.030, 0.090])
            rgb = (rgb * day[..., None] + night_rgb * (1.0 - day)[..., None])

    if graticule:
        tol = 1.5 * (2.0 / size)          # ≈1.5 pixel angular width (radians)
        lat_r = np.radians(lat)
        lon_r = np.radians(lon)
        step = np.radians(30.0)
        dlat = np.abs(lat_r / step - np.round(lat_r / step)) * step
        dlon = np.abs(lon_r / step - np.round(lon_r / step)) * step
        grid = (dlat <= tol) | (dlon <= tol)
        if np.any(grid):
            rgb[grid] = 0.42 * rgb[grid] + 0.58 * np.array([0.93, 0.96, 1.0])
        equator = np.abs(lat_r) <= tol * 1.7
        if np.any(equator):
            rgb[equator] = 0.28 * rgb[equator] + 0.72 * np.array([1.0, 0.82, 0.20])
        prime = np.abs(lon_r) <= tol * 1.7
        if np.any(prime):
            rgb[prime] = 0.28 * rgb[prime] + 0.72 * np.array([0.96, 0.32, 0.72])

    alpha = np.clip((1.0 - np.sqrt(r2)) * size * 0.5 + 0.5, 0.0, 1.0)
    alpha[~inside] = 0.0
    rgba = np.dstack([np.clip(rgb, 0.0, 1.0), alpha])
    return rgba


def _globe_projection(ax, fig, radius_km: float = EARTH_R_KM) -> dict:
    """Screen position / radius of the globe for the current mplot3d view."""
    from mpl_toolkits.mplot3d import proj3d

    fig_w = float(fig.get_figwidth()) * float(fig.dpi)
    fig_h = float(fig.get_figheight()) * float(fig.dpi)
    pos = ax.get_position()
    px0, py0 = pos.x0 * fig_w, pos.y0 * fig_h
    pw, ph = pos.width * fig_w, pos.height * fig_h
    side = min(pw, ph)
    bx0 = px0 + (pw - side) / 2.0
    by0 = py0 + (ph - side) / 2.0
    view = ax.viewLim.bounds                      # (x0, y0, width, height)
    sx = side / view[2] if view[2] else 1.0
    sy = side / view[3] if view[3] else 1.0
    matrix = ax.get_proj()
    right, up, camera = _view_basis(ax)
    angles = np.linspace(0.0, 2.0 * math.pi, 65)[:-1]
    limb = radius_km * (np.cos(angles)[:, None] * right
                        + np.sin(angles)[:, None] * up)
    tx, ty = proj3d.proj_transform(limb[:, 0], limb[:, 1], limb[:, 2], matrix)[:2]
    dx = bx0 + (np.asarray(tx) - view[0]) * sx
    dy = by0 + (np.asarray(ty) - view[1]) * sy
    cx, cy = proj3d.proj_transform(0.0, 0.0, 0.0, matrix)[:2]
    cx = bx0 + (cx - view[0]) * sx
    cy = by0 + (cy - view[1]) * sy
    radius_px = float(np.mean(np.hypot(dx - cx, dy - cy)))
    return {"cx": float(cx), "cy": float(cy), "radius_px": radius_px,
            "fig_w": fig_w, "fig_h": fig_h, "matrix": matrix, "camera": camera,
            "right": right, "up": up}


def _attach_view_hooks(fig, ax, updater) -> None:
    """Recompute the visible/hidden split whenever the view is rotated/zoomed."""
    _detach_view_hooks(fig)
    canvas = getattr(fig, "canvas", None)
    if canvas is None or not hasattr(canvas, "mpl_connect"):
        return
    cids = []

    def _on_motion(event):
        if getattr(event, "inaxes", None) is ax:
            updater(False)

    def _on_press(event):
        if getattr(event, "inaxes", None) is ax:
            updater(True)

    def _on_release(event):
        if getattr(event, "inaxes", None) is ax:
            updater(True)
            canvas.draw_idle()

    def _on_scroll(event):
        if getattr(event, "inaxes", None) is ax:
            updater(True)
            canvas.draw_idle()

    def _on_resize(event):
        try:
            updater(True)
            canvas.draw_idle()
        except Exception:  # pragma: no cover - resize during teardown
            pass

    for name, callback in (("motion_notify_event", _on_motion),
                           ("button_press_event", _on_press),
                           ("button_release_event", _on_release),
                           ("scroll_event", _on_scroll),
                           ("resize_event", _on_resize)):
        try:
            cids.append(canvas.mpl_connect(name, callback))
        except Exception:  # pragma: no cover - canvas without that event
            pass
    try:
        fig._orbit_view_hooks = (canvas, cids)
    except Exception:  # pragma: no cover
        pass


def _detach_view_hooks(fig) -> None:
    hooks = getattr(fig, "_orbit_view_hooks", None)
    if not hooks:
        return
    canvas, cids = hooks
    for cid in cids:
        try:
            canvas.mpl_disconnect(cid)
        except Exception:
            pass
    try:
        fig._orbit_view_hooks = None
    except Exception:  # pragma: no cover
        pass


def _caption_sizes(fig) -> tuple[float, float, float]:
    """Title/subtitle/footnote point sizes scaled to the figure width."""
    try:
        width = float(fig.get_figwidth())
    except Exception:  # pragma: no cover - defensive
        width = 12.0
    if width >= 13.0:
        return 15.0, 8.6, 7.0
    if width >= 10.5:
        return 13.0, 8.0, 6.6
    return 11.5, 7.6, 6.2


def _draw_captions(fig, title, subtitle_lines, footnote):
    title_size, sub_size, foot_size = _caption_sizes(fig)
    if title:
        fig.text(0.5, 0.972, title, ha="center", va="top", fontsize=title_size,
                 fontweight="bold")
    if subtitle_lines:
        y = 0.945
        for line in subtitle_lines:
            fig.text(0.5, y, line, ha="center", va="top", fontsize=sub_size,
                     color="#333333")
            y -= sub_size / 360.0 * 1.1
    if footnote:
        fig.text(0.995, 0.012, footnote, ha="right", fontsize=foot_size,
                 color="#5a6672")


# ---------------------------------------------------------------------------
# 3-D orbit view
# ---------------------------------------------------------------------------

class Orbit3DView:
    """Interactive 3-D orbit view.

    Features
    --------
    * opaque NASA Blue Marble globe (ray-cast raster, with graticule, equator
      and prime meridian highlighted);
    * **frame selector**: ``frame="eci"`` (geocentric inertial) or
      ``frame="ecef"`` (Earth-centred Earth-fixed; the globe stays fixed and
      the orbit drifts with the Earth's rotation);
    * **time-controllable satellite point**: :meth:`update` moves the satellite
      marker / radius vector / passed trail along the sampled orbit;
    * the occlusion of the orbit by the Earth is recomputed in real time while
      the view is rotated (see :func:`_attach_view_hooks`).
    """

    def __init__(self, fig, samples: OrbitSamples, ts, data_dir: str,
                 tz_hours: float = 0.0, frame: str = "eci",
                 title: str | None = None,
                 subtitle_lines: list[str] | None = None,
                 footnote: str | None = None,
                 view_elev: float = 22.0, view_azim: float = -58.0,
                 show_earth: bool = True, allow_download: bool = True):
        from matplotlib.lines import Line2D

        plot_mod.configure_fonts()
        import matplotlib as _mpl

        # azel rotation keeps the roll at zero while dragging; even if a roll is
        # set programmatically the raster basis (_view_basis) stays exact.
        try:
            _mpl.rcParams["axes3d.mouserotationstyle"] = "azel"
        except Exception:  # pragma: no cover - very old matplotlib
            pass
        _detach_view_hooks(fig)
        fig.clear()
        fig.patch.set_facecolor("white")

        self.fig = fig
        self.samples = samples
        self.ts = ts
        self.tz = float(tz_hours)
        self.n = samples.n
        self.index = min(max(0, samples.n // 2), max(0, samples.n - 1))
        frame_key = str(frame or "eci").strip().lower()
        self.frame = "ecef" if frame_key in ("ecef", "itrs", "earth", "fixed") else "eci"
        if self.frame == "ecef":
            self.positions = np.asarray(samples.pos_itrs, dtype=float).T
            self.earth_matrix = np.eye(3)
            self.frame_cn = "地心地固系 ECEF"
            self.frame_short = "ECEF 地固系"
        else:
            self.positions = np.asarray(samples.pos_icrs, dtype=float).T
            self.earth_matrix = (np.asarray(samples.itrs_to_gcrs, dtype=float)
                                 if samples.itrs_to_gcrs is not None else np.eye(3))
            self.frame_cn = "地心惯性系 ECI"
            self.frame_short = "ECI 惯性系"
        matrix = self.earth_matrix
        pos = self.positions
        orbit_idx = samples.orbit_index()
        texture = load_earth_texture(data_dir, allow_download=allow_download) \
            if show_earth else None

        # --- transparent 3-D axes with the globe raster underneath ----------
        self.ax = fig.add_axes([0.0, -0.005, 1.0, 0.895], projection="3d", zorder=1)
        ax = self.ax
        ax.computed_zorder = False
        ax.patch.set_alpha(0.0)
        try:
            ax.set_proj_type("ortho")
        except Exception:  # pragma: no cover - old matplotlib
            pass
        ax.set_axis_off()
        rmax = float(np.max(np.linalg.norm(pos, axis=1))) if len(pos) else EARTH_R_KM
        limit = rmax * 1.07
        ax.set_xlim(-limit, limit)
        ax.set_ylim(-limit, limit)
        ax.set_zlim(-limit, limit)
        ax.set_box_aspect((1.0, 1.0, 1.0))
        ax.view_init(elev=view_elev, azim=view_azim)
        try:
            ax.set_position([0.0, -0.005, 1.0, 0.895])
        except Exception:  # pragma: no cover
            pass

        self._globe_image = None
        self._img_ax = None
        if show_earth:
            self._img_ax = fig.add_axes([0.0, 0.0, 0.6, 0.6], zorder=0)
            self._img_ax.set_axis_off()
            self._img_ax.patch.set_alpha(0.0)
            self._img_ax.set_xlim(-1.0, 1.0)
            self._img_ax.set_ylim(-1.0, 1.0)
            blank = np.zeros((8, 8, 4), dtype=float)
            self._globe_image = self._img_ax.imshow(
                blank, extent=(-1.0, 1.0, -1.0, 1.0), origin="lower",
                interpolation="bilinear", zorder=1)

        self._camera_state = {"basis": None, "figsize": None}
        self._matrix_cache = None
        self._sun_cache = None
        self._sun_icrs = samples.sun_icrs
        self._orbit_lines = []
        for rev in range(int(orbit_idx.max()) + 1 if len(orbit_idx) else 0):
            mask = orbit_idx == rev
            if int(mask.sum()) < 2:
                continue
            nan = np.full(samples.n, np.nan)
            artist, = ax.plot(nan, nan, nan,
                              color=ORBIT_COLORS[rev % len(ORBIT_COLORS)],
                              linewidth=2.3, solid_capstyle="round", zorder=5.0)
            self._orbit_lines.append({"artist": artist, "mask": mask})

        # nadir projection on the globe surface (visible half only)
        pos_itrs = np.asarray(samples.pos_itrs, dtype=float).T
        self._ground_icrs = (matrix @ (pos_itrs / np.maximum(
            np.linalg.norm(pos_itrs, axis=1), 1e-9)[:, None]
            * EARTH_R_KM * 1.002).T).T
        nan = np.full(samples.n, np.nan)
        self._ground_artist, = ax.plot(nan, nan, nan, color="#0b1f33",
                                       linewidth=0.8, alpha=0.55,
                                       linestyle=(0, (1, 2)), zorder=3.5)
        self._terminator_line, = ax.plot([], [], [], color="#f8fafc",
                                         linewidth=1.0,
                                         linestyle=(0, (5, 2)),
                                         alpha=0.9, zorder=6.2)

        # --- static markers (start / end) ------------------------------------
        p0, p1 = pos[0], pos[-1]

        def _marker(point, marker, color, size=7.0):
            artist, = ax.plot([point[0]], [point[1]], [point[2]], marker=marker,
                              markersize=size, markerfacecolor=color,
                              markeredgecolor="white", markeredgewidth=0.7,
                              linestyle="none", zorder=9)
            return artist

        self._start_marker = _marker(p0, "o", START_COLOR)
        self._end_marker = _marker(p1, "s", END_COLOR, 6.5)
        self._start_text = ax.text(*p0, " 起", color=START_COLOR, fontsize=7.5,
                                   zorder=10)
        self._end_text = ax.text(*p1, " 终", color=END_COLOR, fontsize=7.5,
                                 zorder=10)

        # --- dynamic satellite point / trail ---------------------------------
        nan = np.full(samples.n, np.nan)
        self._trail, = ax.plot(nan, nan, nan, color="#ffd166", linewidth=1.4,
                               alpha=0.95, zorder=5.5, solid_capstyle="round")
        sat_point = pos[self.index]
        self._sat_marker, = ax.plot([sat_point[0]], [sat_point[1]],
                                    [sat_point[2]], marker="*", markersize=13,
                                    markerfacecolor=SAT_COLOR,
                                    markeredgecolor="#8a6d1f",
                                    markeredgewidth=0.6, linestyle="none",
                                    zorder=12)
        self._sat_text = ax.text(*(sat_point * 1.045), self._sat_label(),
                                 color="#7a5c14", fontsize=7.8, zorder=13,
                                 bbox=dict(boxstyle="round,pad=0.16",
                                           fc="white", ec="none", alpha=0.72))
        self._radius, = ax.plot(np.array([0.0, sat_point[0]]),
                                np.array([0.0, sat_point[1]]),
                                np.array([0.0, sat_point[2]]),
                                color="#94a3b8", linewidth=0.7,
                                linestyle=(0, (4, 3)), alpha=0.8, zorder=6)

        # Earth rotation axis, clipped like everything else
        axis_vec = matrix @ np.array([0.0, 0.0, 1.0])
        self._axis_pts = np.array([-axis_vec * EARTH_R_KM * 1.18,
                                   axis_vec * EARTH_R_KM * 1.18])
        self._axis, = ax.plot(self._axis_pts[:, 0], self._axis_pts[:, 1],
                              self._axis_pts[:, 2], color="#8898aa",
                              linewidth=0.8, linestyle=(0, (5, 4)), alpha=0.7,
                              zorder=2.5)
        self._pole_text = ax.text(self._axis_pts[1, 0], self._axis_pts[1, 1],
                                  self._axis_pts[1, 2], "N", color="#6b7c8f",
                                  fontsize=8, zorder=10, zdir=None)

        # --- real-time update ------------------------------------------------
        self._texture = texture
        self._update_visibility()

        handles = []
        for rev in range(int(orbit_idx.max()) + 1 if len(orbit_idx) else 0):
            if int((orbit_idx == rev).sum()) < 2:
                continue
            handles.append(Line2D([0], [0],
                                  color=ORBIT_COLORS[rev % len(ORBIT_COLORS)],
                                  linewidth=2.3, label=f"第 {rev + 1} 圈轨道"))
        handles.append(Line2D([0], [0], color=EQUATOR_COLOR, linewidth=1.6,
                              label="赤道"))
        handles.append(Line2D([0], [0], color=MERIDIAN_COLOR, linewidth=1.6,
                              label="本初子午线"))
        handles.append(Line2D([0], [0], color="#0b1f33", linewidth=0.9,
                              linestyle=(0, (1, 2)),
                              label="星下点在地球表面的投影"))
        handles.append(Line2D([0], [0], color="#f8fafc", linewidth=1.0,
                              linestyle=(0, (5, 2)),
                              label="当前时刻晨昏线 / 地影边界"))
        handles.append(Line2D([0], [0], color="#ffd166", linewidth=1.4,
                              label="已飞行段"))
        handles.append(Line2D([0], [0], marker="o", color="none",
                              markerfacecolor=START_COLOR,
                              markeredgecolor="white", markersize=6,
                              label="窗口起点"))
        handles.append(Line2D([0], [0], marker="s", color="none",
                              markerfacecolor=END_COLOR,
                              markeredgecolor="white", markersize=6,
                              label="窗口终点"))
        handles.append(Line2D([0], [0], marker="*", color="none",
                              markerfacecolor=SAT_COLOR,
                              markeredgecolor="#8a6d1f", markersize=11,
                              label="卫星（当前时刻，可播放/拖动）"))
        legend = fig.legend(handles=handles, loc="lower left",
                            bbox_to_anchor=(0.008, 0.012),
                            bbox_transform=fig.transFigure, fontsize=7.0,
                            framealpha=0.92, borderpad=0.5, handlelength=1.9)
        legend.set_zorder(40)

        # captions: append the reference frame when the caller did not already
        if title is not None and self.frame_short not in title \
                and "ECI" not in title and "ECEF" not in title:
            title = f"{title}（{self.frame_cn}）"
        lines = list(subtitle_lines or [])
        lines.append(f"参考系：{self.frame_cn}｜卫星位置与地影随下方时间条实时变化")
        _draw_captions(fig, title, lines, footnote)
        try:
            fig._orbit3d_view = self
        except Exception:
            pass
        _attach_view_hooks(fig, ax, self._update_visibility)

    # -- helpers ------------------------------------------------------
    def time_text(self, index: int | None = None) -> str:
        index = self.index if index is None else int(index)
        index = max(0, min(self.n - 1, index))
        return _local_str(self.ts, float(self.samples.jd_tt[index]), self.tz,
                          "%H:%M:%S")

    def state_text(self, index: int | None = None) -> str:
        if self.samples.sun_icrs is None or not self.n:
            return ""
        index = self.index if index is None else int(index)
        index = max(0, min(self.n - 1, index))
        return "阳光照射" if bool(self.samples.sunlit[index]) else "地影中"

    def _fixed_frame_rotation(self):
        """GCRS→ITRS rotation at the current sample (both reference frames)."""
        try:
            return np.asarray(self.samples.rotation_at(self.index), dtype=float)
        except Exception:
            return np.asarray(self.earth_matrix, dtype=float).T

    def _earth_matrix_at(self):
        """ITRS→data-frame rotation used by the globe raster at this sample.

        ECEF keeps the Earth fixed (identity); ECI lets the Earth rotate under the
        fixed star field, so the day/night shading visibly moves over the
        continents while the animation plays.
        """
        if self.frame == "ecef":
            return np.eye(3)
        try:
            return np.asarray(self.samples.rotation_at(self.index), dtype=float).T
        except Exception:
            return np.asarray(self.earth_matrix, dtype=float)

    def _sun_fixed(self):
        """Sun direction in the Earth-fixed frame matching the globe raster."""
        if self._sun_icrs is None or not self.n:
            return None
        sun = np.asarray(self._sun_icrs[:, self.index], dtype=float)
        norm = float(np.linalg.norm(sun))
        if norm <= 0.0:
            return None
        rotation = self._fixed_frame_rotation()
        return np.asarray(rotation, dtype=float) @ (sun / norm)

    def _terminator_data_points(self):
        """Solar terminator on the globe surface, in the current data frame."""
        if self._sun_icrs is None or not self.n:
            return None
        rotation = self._fixed_frame_rotation()
        terminator = _terminator_points(self._sun_icrs[:, self.index], rotation)
        if terminator is None:
            return None
        lon, lat = terminator
        valid = np.isfinite(lon) & np.isfinite(lat)
        if not np.any(valid):
            return None
        lon_r = np.radians(np.where(valid, lon, 0.0))
        lat_r = np.radians(np.where(valid, lat, 0.0))
        ecef = np.column_stack([
            np.cos(lat_r) * np.cos(lon_r),
            np.cos(lat_r) * np.sin(lon_r),
            np.sin(lat_r),
        ]) * EARTH_R_KM * 1.002
        ecef[~valid] = np.nan
        matrix = self._earth_matrix_at()
        if self.frame == "ecef":
            return ecef
        return (matrix @ ecef.T).T

    def _sat_label(self) -> str:
        state = self.state_text()
        label = f"卫星 {self.time_text()}"
        return label + (f"（{state}）" if state else "")

    def update(self, index: int | None = None) -> int:
        """Move the satellite point / trail to ``index`` (clipped)."""
        if index is not None and self.n:
            self.index = max(0, min(self.n - 1, int(index)))
        self._sat_text.set_text(self._sat_label())
        self._update_visibility()
        return self.index

    # -- visibility / raster refresh ----------------------------------
    def _update_visibility(self, force: bool = False) -> None:
        ax = self.ax
        pos = self.positions
        right, up, camera = _view_basis(ax)
        fig = self.fig
        figsize = (round(float(fig.get_figwidth()), 3),
                   round(float(fig.get_figheight()), 3))
        previous = self._camera_state["basis"]
        needs_globe = (force or previous is None
                       or figsize != self._camera_state["figsize"])
        if not needs_globe:
            for new_vector, old_vector in zip((right, up, camera), previous):
                dot = float(np.clip(np.dot(new_vector, old_vector), -1.0, 1.0))
                if math.degrees(math.acos(dot)) > 0.25:
                    needs_globe = True
                    break
        earth_matrix = self._earth_matrix_at()
        if self._matrix_cache is None:
            matrix_changed = True
        else:
            delta = np.asarray(earth_matrix, dtype=float).T @ np.asarray(
                self._matrix_cache, dtype=float)
            cos_angle = float(np.clip((np.trace(delta) - 1.0) / 2.0, -1.0, 1.0))
            matrix_changed = math.degrees(math.acos(cos_angle)) > 0.05
        if matrix_changed:
            needs_globe = True
        sun_ecef = self._sun_fixed()
        sun_unit = None
        if sun_ecef is not None:
            sun_unit = sun_ecef / max(float(np.linalg.norm(sun_ecef)), 1e-9)
            if self._sun_cache is None:
                needs_globe = True
            else:
                dot = float(np.clip(np.dot(sun_unit, self._sun_cache), -1.0, 1.0))
                if math.degrees(math.acos(dot)) > 0.05:
                    needs_globe = True
        if needs_globe and self._globe_image is not None:
            projection = _globe_projection(ax, fig)
            radius_px = projection["radius_px"]
            resolution = int(max(160, min(900, int(round(2.0 * radius_px)))))
            rgba = _render_globe_texture(camera, earth_matrix,
                                         self._texture, size=resolution,
                                         graticule=True, right=right, up=up,
                                         sun_ecef=sun_unit)
            self._globe_image.set_data(rgba)
            self._img_ax.set_position([
                (projection["cx"] - radius_px) / projection["fig_w"],
                (projection["cy"] - radius_px) / projection["fig_h"],
                2.0 * radius_px / projection["fig_w"],
                2.0 * radius_px / projection["fig_h"],
            ])
            self._camera_state["basis"] = (right.copy(), up.copy(), camera.copy())
            self._camera_state["figsize"] = figsize
            self._matrix_cache = np.asarray(earth_matrix, dtype=float).copy()
            if sun_unit is not None:
                self._sun_cache = sun_unit.copy()

        clipped = _nan_visible(pos, camera)
        for item in self._orbit_lines:
            pts = clipped.copy()
            pts[~item["mask"]] = np.nan
            item["artist"].set_data_3d(pts[:, 0], pts[:, 1], pts[:, 2])
        ground = _nan_visible(self._ground_icrs, camera)
        self._ground_artist.set_data_3d(ground[:, 0], ground[:, 1], ground[:, 2])
        terminator = self._terminator_data_points()
        if terminator is None:
            self._terminator_line.set_data_3d([], [], [])
        else:
            terminator = _nan_visible(terminator, camera)
            self._terminator_line.set_data_3d(terminator[:, 0], terminator[:, 1],
                                              terminator[:, 2])
        axis_vec = np.asarray(earth_matrix, dtype=float) @ np.array([0.0, 0.0, 1.0])
        self._axis_pts = np.array([-axis_vec * EARTH_R_KM * 1.18,
                                   axis_vec * EARTH_R_KM * 1.18])
        axis_pts = _nan_visible(self._axis_pts, camera)
        self._axis.set_data_3d(axis_pts[:, 0], axis_pts[:, 1], axis_pts[:, 2])
        self._pole_text.set_position((axis_pts[1, 0], axis_pts[1, 1]))
        try:
            self._pole_text.set_z(axis_pts[1, 2])
        except Exception:
            pass
        self._pole_text.set_visible(not np.isnan(axis_pts[1]).any())

        # start / end markers
        for artist, point in ((self._start_marker, pos[0]),
                              (self._end_marker, pos[-1])):
            if np.isnan(_nan_visible(np.array([point]), camera)).any():
                artist.set_data_3d(np.array([np.nan]), np.array([np.nan]),
                                   np.array([np.nan]))
            else:
                artist.set_data_3d(np.array([point[0]]), np.array([point[1]]),
                                   np.array([point[2]]))
        self._start_text.set_visible(
            not np.isnan(_nan_visible(np.array([pos[0]]), camera)).any())
        self._end_text.set_visible(
            not np.isnan(_nan_visible(np.array([pos[-1]]), camera)).any())

        # travelled trail
        trail = _nan_visible(pos[:self.index + 1], camera)
        self._trail.set_data_3d(trail[:, 0], trail[:, 1], trail[:, 2])

        # satellite point + radius vector
        if not self.n:
            return
        sat_point = pos[self.index]
        sat_visible = not np.isnan(
            _nan_visible(np.array([sat_point]), camera)).any()
        if sat_visible:
            self._sat_marker.set_data_3d(np.array([sat_point[0]]),
                                         np.array([sat_point[1]]),
                                         np.array([sat_point[2]]))
            self._sat_marker.set_visible(True)
            self._radius.set_data_3d(np.array([0.0, sat_point[0]]),
                                     np.array([0.0, sat_point[1]]),
                                     np.array([0.0, sat_point[2]]))
            self._radius.set_visible(True)
            label_pos = sat_point * 1.045
            self._sat_text.set_position((label_pos[0], label_pos[1]))
            try:
                # zdir=None keeps the text horizontal; the default zdir="z"
                # would rotate it along the projected z axis
                self._sat_text.set_3d_properties(label_pos[2], None)
            except Exception:  # pragma: no cover
                pass
            self._sat_text.set_visible(True)
        else:
            for artist in (self._sat_marker, self._radius):
                artist.set_data_3d(np.array([np.nan]), np.array([np.nan]),
                                   np.array([np.nan]))
            self._sat_text.set_visible(False)


def draw_orbit_3d(fig, samples: OrbitSamples, ts, data_dir: str,
                  tz_hours: float = 0.0, title: str | None = None,
                  subtitle_lines: list[str] | None = None,
                  footnote: str | None = None,
                  view_elev: float = 22.0, view_azim: float = -58.0,
                  show_earth: bool = True,
                  allow_download: bool = True, frame: str = "eci"):
    """Draw a static 3-D orbit view (CLI / report / tests).

    The satellite point is placed at the middle of the window; the GUI uses
    :class:`Orbit3DView` and its ``update()`` for playback.
    """
    view = Orbit3DView(fig, samples, ts, data_dir, tz_hours=tz_hours,
                       frame=frame, title=title, subtitle_lines=subtitle_lines,
                       footnote=footnote, view_elev=view_elev,
                       view_azim=view_azim, show_earth=show_earth,
                       allow_download=allow_download)
    view.update(samples.n // 2)
    return view.ax


def plot_orbit_3d(samples: OrbitSamples, path: str, ts, data_dir: str,
                  tz_hours: float = 0.0, figsize=(12.0, 9.0), dpi=170,
                  title: str | None = None, subtitle_lines: list[str] | None = None,
                  footnote: str | None = None, view_elev: float = 22.0,
                  view_azim: float = -58.0, frame: str = "eci"):
    """Create + save the 3-D orbit PNG (CLI / scripts)."""
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib.figure import Figure

    fig = Figure(figsize=figsize, dpi=100)
    draw_orbit_3d(fig, samples, ts, data_dir, tz_hours=tz_hours, title=title,
                  subtitle_lines=subtitle_lines, footnote=footnote,
                  view_elev=view_elev, view_azim=view_azim, frame=frame)
    os.makedirs(os.path.dirname(os.path.abspath(path)) or ".", exist_ok=True)
    fig.savefig(path, dpi=dpi, facecolor=fig.get_facecolor())
    return path


# ---------------------------------------------------------------------------
# 2-D ground track: shared helpers
# ---------------------------------------------------------------------------

_NIGHT_GRID_CACHE: dict[float, tuple] = {}


def _night_grid(step_deg: float = 1.0):
    key = float(step_deg)
    cached = _NIGHT_GRID_CACHE.get(key)
    if cached is not None:
        return cached
    lats = np.arange(-90.0, 90.0 + step_deg / 2.0, step_deg)
    lons = np.arange(-180.0, 180.0 + step_deg / 2.0, step_deg)
    lat_r = np.radians(lats)[:, None]
    lon_r = np.radians(lons)[None, :]
    cos_lat = np.cos(lat_r)
    up = np.stack([np.broadcast_to(cos_lat * np.cos(lon_r), (len(lats), len(lons))),
                   np.broadcast_to(cos_lat * np.sin(lon_r), (len(lats), len(lons))),
                   np.broadcast_to(np.sin(lat_r) * np.ones_like(lon_r),
                                   (len(lats), len(lons)))], axis=-1)
    grid = (lats, lons, up)
    _NIGHT_GRID_CACHE[key] = grid
    return grid


def _night_rgba(sun_icrs: np.ndarray, rotation) -> np.ndarray | None:
    """RGBA image (lat × lon) tinting the night hemisphere for one instant."""
    if sun_icrs is None or rotation is None:
        return None
    sun_ecef = np.asarray(rotation, dtype=float) @ np.asarray(sun_icrs, dtype=float)
    norm = np.linalg.norm(sun_ecef)
    if norm <= 0:
        return None
    sun_hat = sun_ecef / norm
    _, _, up = _night_grid()
    elevation = np.einsum("ijk,k->ij", up, sun_hat)   # sin(solar altitude)
    rgba = np.zeros(elevation.shape + (4,), dtype=float)
    night = elevation < 0.0
    rgba[night, 0] = NIGHT_RGBA[0]
    rgba[night, 1] = NIGHT_RGBA[1]
    rgba[night, 2] = NIGHT_RGBA[2]
    rgba[night, 3] = NIGHT_RGBA[3]
    return rgba


def _add_night_layer(ax, rgba, zorder: float = 1.2):
    """Draw a night-tint RGBA layer on the equirectangular map.

    ``_night_rgba()`` builds rows south-to-north (row 0 = lat −90), so the image
    MUST be drawn with ``origin="lower"``.  Using ``origin="upper"`` mirrors the
    night hemisphere about the equator, which makes the night boundary look
    point-symmetric to the terminator instead of coinciding with it.
    """
    return ax.imshow(rgba, extent=[-180.0, 180.0, -90.0, 90.0],
                     origin="lower", aspect="auto", interpolation="bilinear",
                     zorder=zorder)


def _terminator_points(sun_icrs, rotation, n: int = 361):
    """Lat/lon polyline (with NaN breaks at ±180°) of the solar terminator.

    The terminator is the great circle 90° away from the subsolar point, so it
    is computed directly in the Earth-fixed frame instead of being embedded in
    the low-resolution night raster (which would be blurred into a thick band
    by the image upscaling).
    """
    if sun_icrs is None or rotation is None:
        return None
    sun_ecef = np.asarray(rotation, dtype=float) @ np.asarray(sun_icrs, dtype=float)
    norm = np.linalg.norm(sun_ecef)
    if norm <= 0.0:
        return None
    sun_hat = sun_ecef / norm
    z_axis = np.array([0.0, 0.0, 1.0])
    e1 = np.cross(z_axis, sun_hat)
    length = np.linalg.norm(e1)
    if length < 1e-9:
        e1 = np.array([1.0, 0.0, 0.0])
    else:
        e1 = e1 / length
    e2 = np.cross(sun_hat, e1)
    theta = np.linspace(0.0, 2.0 * math.pi, int(n))
    points = (np.cos(theta)[:, None] * e1 + np.sin(theta)[:, None] * e2)
    lat = np.degrees(np.arcsin(np.clip(points[:, 2], -1.0, 1.0)))
    lon = np.degrees(np.arctan2(points[:, 1], points[:, 0]))
    xs, ys = [], []
    for k in range(len(lon)):
        if k and abs(lon[k] - lon[k - 1]) > 180.0:
            xs.append(np.nan)
            ys.append(np.nan)
        xs.append(lon[k])
        ys.append(lat[k])
    return np.asarray(xs, dtype=float), np.asarray(ys, dtype=float)


def _draw_map_background(ax, data_dir: str, allow_download: bool = True) -> None:
    """Blue Marble equirectangular background (Natural Earth fallback)."""
    texture = display_texture(
        load_earth_texture(data_dir, allow_download=allow_download))
    if texture is not None:
        ax.imshow(texture, extent=[-180.0, 180.0, -90.0, 90.0], origin="upper",
                  aspect="auto", interpolation="bilinear", zorder=0)
    else:
        plot_mod.draw_land(ax, data_dir)


def _style_map_axes(ax) -> None:
    """World-map limits, ticks and the graticule (equator / meridian coloured)."""
    ax.set_xlim(-180.0, 180.0)
    ax.set_ylim(-90.0, 90.0)
    lon_ticks = list(range(-180, 181, 30))
    lat_ticks = list(range(-90, 91, 30))
    ax.set_xticks(lon_ticks)
    ax.set_yticks(lat_ticks)
    ax.set_xticklabels([("0°" if t == 0 else f"{abs(t)}°{'W' if t < 0 else 'E'}")
                        for t in lon_ticks], fontsize=7.5)
    ax.set_yticklabels([("0°" if t == 0 else
                         ("90°N" if t == 90 else "90°S" if t == -90 else
                          f"{abs(t)}°{'S' if t < 0 else 'N'}"))
                        for t in lat_ticks], fontsize=7.5)
    ax.set_xlabel("经度", fontsize=8.5)
    ax.set_ylabel("纬度", fontsize=8.5)
    ax.set_facecolor("white")
    # graticule: a dark underlay keeps the thin light lines visible on both the
    # bright deserts and the dark oceans of the Blue Marble image
    for lon in lon_ticks:
        ax.plot([lon, lon], [-90.0, 90.0], color="#0f172a", linewidth=0.9,
                alpha=0.18, zorder=1.4)
        ax.plot([lon, lon], [-90.0, 90.0], color="#f8fafc", linewidth=0.5,
                alpha=0.55, zorder=1.5)
    for lat in lat_ticks:
        if lat == 0:
            continue
        ax.plot([-180.0, 180.0], [lat, lat], color="#0f172a", linewidth=0.9,
                alpha=0.18, zorder=1.4)
        ax.plot([-180.0, 180.0], [lat, lat], color="#f8fafc", linewidth=0.5,
                alpha=0.55, zorder=1.5)
    # highlighted lines
    ax.plot([-180.0, 180.0], [0.0, 0.0], color="white", linewidth=3.0,
            alpha=0.55, zorder=1.55)
    ax.plot([-180.0, 180.0], [0.0, 0.0], color=EQUATOR_COLOR, linewidth=1.7,
            zorder=1.6)
    ax.plot([0.0, 0.0], [-90.0, 90.0], color="white", linewidth=3.0,
            alpha=0.55, zorder=1.55)
    ax.plot([0.0, 0.0], [-90.0, 90.0], color=MERIDIAN_COLOR, linewidth=1.7,
            zorder=1.6)
    ax.text(-177.0, 2.5, "赤道", color=EQUATOR_COLOR, fontsize=7.2, ha="left",
            va="bottom", zorder=9,
            bbox=dict(boxstyle="round,pad=0.10", fc="white", ec="none", alpha=0.55))
    ax.text(2.5, 86.0, "本初子午线", color=MERIDIAN_COLOR, fontsize=7.2, ha="left",
            va="top", zorder=9,
            bbox=dict(boxstyle="round,pad=0.10", fc="white", ec="none", alpha=0.55))
    for spine in ax.spines.values():
        spine.set_color("#9aa7b4")
        spine.set_linewidth(0.8)


def _track_plot_arrays(samples: OrbitSamples):
    """Longitude/latitude arrays with NaN inserted at anti-meridian jumps."""
    lons = np.asarray(samples.lon, dtype=float)
    lats = np.asarray(samples.lat, dtype=float)
    xs, ys, sample_pos = [], [], []
    for k in range(len(lons)):
        if k and abs(lons[k] - lons[k - 1]) > 180.0:
            xs.append(np.nan)
            ys.append(np.nan)
        sample_pos.append(len(xs))
        xs.append(lons[k])
        ys.append(lats[k])
    return np.asarray(xs, dtype=float), np.asarray(ys, dtype=float), np.asarray(sample_pos)


def _draw_full_track(ax, samples: OrbitSamples, faint: bool = False) -> None:
    """Draw the whole window ground track, coloured per revolution."""
    lons = np.asarray(samples.lon, dtype=float)
    lats = np.asarray(samples.lat, dtype=float)
    for run in ground_track_runs(samples):
        lo, hi = run["start"], run["end"] + 1
        xs = lons[lo:hi]
        ys = lats[lo:hi]
        unwrapped = np.array(plot_mod.self_unwrap(xs)) if len(xs) else xs
        color = ORBIT_COLORS[run["orbit"] % len(ORBIT_COLORS)]
        for shift in (-360.0, 0.0, 360.0):
            if faint:
                ax.plot(unwrapped + shift, ys, color="#f8fafc", linewidth=1.0,
                        alpha=0.55, zorder=2.2, solid_capstyle="round")
                ax.plot(unwrapped + shift, ys, color="#0f172a", linewidth=0.6,
                        alpha=0.25, zorder=2.25)
            else:
                ax.plot(unwrapped + shift, ys, color=color,
                        linewidth=2.1 if run["sunlit"] else 1.6,
                        linestyle="-" if run["sunlit"] else (0, (4, 3)),
                        alpha=0.95 if run["sunlit"] else 0.85,
                        solid_capstyle="round",
                        zorder=6.5 if run["sunlit"] else 6.0)


def _draw_markers(ax, samples: OrbitSamples, ts, tz_hours: float, site=None,
                  with_labels: bool = True, label_start: bool = True) -> None:
    lons = np.asarray(samples.lon, dtype=float)
    lats = np.asarray(samples.lat, dtype=float)
    ax.plot([lons[0]], [lats[0]], marker="o", markersize=6.5, color=START_COLOR,
            markeredgecolor="white", markeredgewidth=0.7, linestyle="none", zorder=10)
    ax.plot([lons[-1]], [lats[-1]], marker="s", markersize=6.0, color=END_COLOR,
            markeredgecolor="white", markeredgewidth=0.7, linestyle="none", zorder=10)
    if with_labels and label_start:
        ax.annotate("起", (lons[0], lats[0]), xytext=(6, 6),
                    textcoords="offset points", fontsize=8.5, color=START_COLOR,
                    zorder=11, fontweight="bold",
                    bbox=dict(boxstyle="round,pad=0.10", fc="white", ec="none",
                              alpha=0.70))
        ax.annotate("终", (lons[-1], lats[-1]), xytext=(6, -12),
                    textcoords="offset points", fontsize=8.5, color=END_COLOR,
                    zorder=11, fontweight="bold",
                    bbox=dict(boxstyle="round,pad=0.10", fc="white", ec="none",
                              alpha=0.70))
    if site is not None:
        try:
            ax.plot([float(site.lon)], [float(site.lat)], marker="*", markersize=12,
                    color="#e03131", markeredgecolor="white", markeredgewidth=0.7,
                    linestyle="none", zorder=12)
            ax.annotate("观测点", (float(site.lon), float(site.lat)), xytext=(6, 6),
                        textcoords="offset points", fontsize=7.0, color="#e03131",
                        zorder=12,
                        bbox=dict(boxstyle="round,pad=0.10", fc="white", ec="none",
                                  alpha=0.70))
        except Exception:  # pragma: no cover - site object is optional
            pass


def _legend_handles(samples: OrbitSamples, shade_night: bool,
                    include_graticule: bool = True):
    from matplotlib.lines import Line2D

    handles = []
    seen = set()
    for run in ground_track_runs(samples):
        rev = run["orbit"]
        if rev in seen:
            continue
        seen.add(rev)
        handles.append(Line2D([0], [0], color=ORBIT_COLORS[rev % len(ORBIT_COLORS)],
                              linewidth=2.1, label=f"第 {rev + 1} 圈"))
    handles.append(Line2D([0], [0], color="#94a3b8", linewidth=1.6,
                          linestyle=(0, (4, 3)),
                          label="同色虚线 = 该时刻在地影中"))
    handles.append(Line2D([0], [0], marker="o", color="none",
                          markerfacecolor=START_COLOR, markeredgecolor="white",
                          markersize=6, label="窗口起点"))
    handles.append(Line2D([0], [0], marker="s", color="none",
                          markerfacecolor=END_COLOR, markeredgecolor="white",
                          markersize=6, label="窗口终点"))
    if shade_night:
        handles.append(Line2D([0], [0], color="#334155", linewidth=6, alpha=0.45,
                              label="夜间区域（太阳高度 < 0°）"))
        handles.append(Line2D([0], [0], color="#f1f5f9", linewidth=1.0,
                              linestyle=(0, (5, 2)), label="晨昏线（太阳高度 0°）"))
    if include_graticule:
        handles.append(Line2D([0], [0], color=EQUATOR_COLOR, linewidth=1.6,
                              label="赤道"))
        handles.append(Line2D([0], [0], color=MERIDIAN_COLOR, linewidth=1.6,
                              label="本初子午线"))
    return handles


def _terminator_label_position(terminator):
    """Pick a readable spot on the terminator polyline for a text label."""
    if terminator is None:
        return None
    lons, lats = terminator
    valid = np.isfinite(lons) & np.isfinite(lats)
    if not valid.any():
        return None
    candidate = np.where(valid, np.abs(lats), -np.inf)
    index = int(np.argmax(candidate))
    return float(lons[index]), float(lats[index])


def _draw_terminator_label(ax, terminator, text: str = "晨昏线"):
    """Put a small readable annotation on the solar terminator."""
    position = _terminator_label_position(terminator)
    if position is None:
        return None
    return ax.text(position[0], position[1], " " + text, color="#0f172a",
                   fontsize=6.6, ha="left", va="center", zorder=8,
                   bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none",
                             alpha=0.72))


# ---------------------------------------------------------------------------
# 2-D static figure
# ---------------------------------------------------------------------------

def draw_ground_track(fig, ax, samples: OrbitSamples, ts, data_dir: str,
                      tz_hours: float = 0.0, site=None, title: str | None = None,
                      subtitle_lines: list[str] | None = None,
                      footnote: str | None = None, shade_night: bool = True,
                      marker_step_s: float = 300.0, label_step_s: float = 900.0,
                      allow_download: bool = True):
    """Render the static (whole-window) sub-satellite ground track.

    The day-night terminator is drawn for the **window start** instant only —
    the subtitle and footnote say so explicitly.  For a time-resolved view use
    :class:`GroundTrackAnimation` (what the GUI does), which moves the
    terminator with the satellite.
    """
    plot_mod.configure_fonts()
    ax.clear()
    _draw_map_background(ax, data_dir, allow_download=allow_download)
    _style_map_axes(ax)

    if shade_night and samples.sun_icrs is not None and samples.rotations is not None:
        rgba = _night_rgba(samples.sun_icrs[:, 0], samples.rotation_at(0))
        if rgba is not None:
            _add_night_layer(ax, rgba, zorder=1.2)
        terminator = _terminator_points(samples.sun_icrs[:, 0],
                                        samples.rotation_at(0))
        if terminator is not None:
            ax.plot(terminator[0], terminator[1], color="#f1f5f9", linewidth=1.0,
                    alpha=0.85, linestyle=(0, (5, 2)), zorder=1.9)
            _draw_terminator_label(ax, terminator)

    _draw_full_track(ax, samples)

    # time ticks along the track
    step_s = float(samples.meta.get("step_s", 10.0) or 10.0)
    lons = np.asarray(samples.lon, dtype=float)
    lats = np.asarray(samples.lat, dtype=float)
    if step_s > 0 and samples.n > 1:
        every = max(1, int(round(marker_step_s / step_s)))
        label_every = max(1, int(round(label_step_s / step_s)))
        tick_idx = list(range(0, samples.n, every))
        if tick_idx and tick_idx[-1] != samples.n - 1:
            tick_idx.append(samples.n - 1)
        ax.plot(lons[tick_idx], lats[tick_idx], linestyle="none", marker="o",
                markersize=2.6, markerfacecolor="#0f172a", markeredgecolor="white",
                markeredgewidth=0.3, zorder=8)
        for k in range(0, samples.n, label_every):
            ax.annotate(_local_str(ts, float(samples.jd_tt[k]), tz_hours, "%H:%M"),
                        (lons[k], lats[k]), xytext=(3, 4),
                        textcoords="offset points", fontsize=6.2, color="#0f172a",
                        zorder=9,
                        bbox=dict(boxstyle="round,pad=0.10", fc="white", ec="none",
                                  alpha=0.65))

    _draw_markers(ax, samples, ts, tz_hours, site=site)
    handles = _legend_handles(samples, shade_night)
    legend = ax.legend(handles=handles, loc="lower left",
                       ncol=2 if len(handles) > 7 else 1, fontsize=6.9,
                       framealpha=0.95, borderpad=0.5, handlelength=1.7,
                       columnspacing=1.0)
    legend.set_zorder(50)

    if subtitle_lines is not None:
        subtitle_lines = list(subtitle_lines) + [
            "底图：NASA Blue Marble ｜ 昼夜分界为「窗口起点」时刻；GUI「星下点轨迹」页可动画播放"
        ]
    _draw_captions(fig, title, subtitle_lines, footnote)
    return ax


def plot_ground_track(samples: OrbitSamples, path: str, ts, data_dir: str,
                      tz_hours: float = 0.0, site=None, figsize=(16.0, 8.8),
                      dpi=170, title: str | None = None,
                      subtitle_lines: list[str] | None = None,
                      footnote: str | None = None, shade_night: bool = True):
    """Create + save the static ground-track PNG (CLI / scripts)."""
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib.figure import Figure

    fig = Figure(figsize=figsize, dpi=100)
    ax = fig.add_subplot(111)
    draw_ground_track(fig, ax, samples, ts, data_dir, tz_hours=tz_hours, site=site,
                      title=title, subtitle_lines=subtitle_lines, footnote=footnote,
                      shade_night=shade_night)
    fig.subplots_adjust(left=0.055, right=0.995, top=0.880, bottom=0.075)
    os.makedirs(os.path.dirname(os.path.abspath(path)) or ".", exist_ok=True)
    fig.savefig(path, dpi=dpi, facecolor="white")
    return path


# ---------------------------------------------------------------------------
# 2-D animated ground track
# ---------------------------------------------------------------------------

def draw_ground_track_snapshot(fig, ax, samples: OrbitSamples, ts, data_dir: str,
                               tz_hours: float = 0.0, index: int | None = None,
                               label: str | None = None,
                               allow_download: bool = True):
    """Draw one animation frame on a small map (report / QA frame strips).

    This is deliberately lightweight: no legend, small ticks, one timestamp.
    """
    plot_mod.configure_fonts()
    ax.clear()
    _draw_map_background(ax, data_dir, allow_download=allow_download)
    _style_map_axes(ax)
    if samples.n == 0:
        return ax
    index = samples.n // 2 if index is None else int(index)
    index = max(0, min(samples.n - 1, index))
    if samples.sun_icrs is not None:
        rgba = _night_rgba(samples.sun_icrs[:, index], samples.rotation_at(index))
        if rgba is not None:
            _add_night_layer(ax, rgba, zorder=1.2)
        terminator = _terminator_points(samples.sun_icrs[:, index],
                                        samples.rotation_at(index))
        if terminator is not None:
            ax.plot(terminator[0], terminator[1], color="#f1f5f9", linewidth=0.8,
                    alpha=0.8, linestyle=(0, (5, 2)), zorder=1.9)
    xs, ys, sample_pos = _track_plot_arrays(samples)
    sunlit = np.asarray(samples.sunlit, dtype=bool)
    sunlit_at_plot = np.zeros(len(xs), dtype=bool)
    sunlit_at_plot[sample_pos] = sunlit
    edge = int(sample_pos[index]) + 1
    ax.plot(np.where(sunlit_at_plot[:edge], xs[:edge], np.nan),
            np.where(sunlit_at_plot[:edge], ys[:edge], np.nan),
            color="#ffd166", linewidth=2.0, solid_capstyle="round", zorder=6.5)
    ax.plot(np.where(sunlit_at_plot[:edge], np.nan, xs[:edge]),
            np.where(sunlit_at_plot[:edge], np.nan, ys[:edge]),
            color="#60a5fa", linewidth=1.9, linestyle=(0, (4, 3)), zorder=6.0)
    ax.plot([float(samples.lon[index])], [float(samples.lat[index])],
            marker="o", markersize=7.0, markerfacecolor="white",
            markeredgecolor="#0f172a", markeredgewidth=1.0, linestyle="none",
            zorder=10)
    ax.tick_params(labelsize=6.5)
    ax.set_xlabel("")
    ax.set_ylabel("")
    if label is None:
        label = _local_str(ts, float(samples.jd_tt[index]), tz_hours, "%H:%M:%S")
        label += "（" + ("阳光照射" if bool(samples.sunlit[index]) else "地影中") + "）"
    ax.set_title(label, fontsize=9, pad=4)
    return ax


# ---------------------------------------------------------------------------
# 2-D animated ground track
# ---------------------------------------------------------------------------

class GroundTrackAnimation:
    """Time-resolved ground-track animation on a Blue Marble map.

    The map, graticule, faint whole-window path and observer marker are drawn
    once; :meth:`update` moves only the night-side tint, the accumulated
    sunlit/eclipsed trail and the satellite marker.  The GUI drives this with
    ``root.after``; :func:`export_ground_track_gif` renders the same frames to a
    GIF through an Agg canvas.
    """

    def __init__(self, fig, ax, samples: OrbitSamples, ts, data_dir: str,
                 tz_hours: float = 0.0, site=None, title: str | None = None,
                 subtitle_lines: list[str] | None = None,
                 footnote: str | None = None, shade_night: bool = True,
                 allow_download: bool = True):
        plot_mod.configure_fonts()
        self.fig = fig
        self.ax = ax
        self.samples = samples
        self.ts = ts
        self.tz = float(tz_hours)
        self.shade_night = bool(shade_night)
        self.n = samples.n
        self.index = 0

        ax.clear()
        _draw_map_background(ax, data_dir, allow_download=allow_download)
        _style_map_axes(ax)
        _draw_full_track(ax, samples, faint=True)
        _draw_markers(ax, samples, ts, tz_hours, site=site, with_labels=True)

        grid_shape = _night_grid()[0].shape + _night_grid()[1].shape
        self.night_image = _add_night_layer(ax, np.zeros(grid_shape + (4,)),
                                            zorder=1.2)
        self.terminator_line, = ax.plot([], [], color="#f1f5f9", linewidth=1.0,
                                        alpha=0.85, linestyle=(0, (5, 2)),
                                        zorder=1.9)
        self._terminator_label = ax.text(0.0, 0.0, " 晨昏线", color="#0f172a",
                                         fontsize=6.6, ha="left", va="center",
                                         zorder=8,
                                         bbox=dict(boxstyle="round,pad=0.12",
                                                   fc="white", ec="none",
                                                   alpha=0.72))

        self.xs, self.ys, self.sample_pos = _track_plot_arrays(samples)
        sunlit = np.asarray(samples.sunlit, dtype=bool)
        orbit_idx = samples.orbit_index()
        self._plot_sunlit = np.zeros(len(self.xs), dtype=bool)
        self._plot_sunlit[self.sample_pos] = sunlit
        self._plot_orbit = np.full(len(self.xs), -1, dtype=int)
        self._plot_orbit[self.sample_pos] = orbit_idx
        self._rev_count = int(orbit_idx.max()) + 1 if len(orbit_idx) else 1
        self._rev_lines = []
        for rev in range(self._rev_count):
            color = ORBIT_COLORS[rev % len(ORBIT_COLORS)]
            line_sun, = ax.plot([], [], color=color, linewidth=2.3,
                                solid_capstyle="round", zorder=6.5)
            line_ecl, = ax.plot([], [], color=color, linewidth=2.0,
                                linestyle=(0, (4, 3)), alpha=0.9, zorder=6.0)
            self._rev_lines.append((line_sun, line_ecl))
        self.marker, = ax.plot([], [], marker="o", markersize=8.5,
                               markerfacecolor="#ffffff", markeredgecolor="#0f172a",
                               markeredgewidth=1.1, linestyle="none", zorder=10)
        self.marker_pulse, = ax.plot([], [], marker="o", markersize=18,
                                     markerfacecolor="none",
                                     markeredgecolor="#ffd166",
                                     markeredgewidth=1.2, linestyle="none",
                                     zorder=9.5, alpha=0.85)
        self.info = ax.text(0.012, 0.972, "", transform=ax.transAxes, va="top",
                            ha="left", fontsize=8.6, zorder=11,
                            bbox=dict(boxstyle="round,pad=0.30", fc="white",
                                      ec="#cbd5e1", alpha=0.88))
        handles = _legend_handles(samples, shade_night,
                                  include_graticule=False)
        legend = ax.legend(handles=handles, loc="lower left",
                           ncol=2 if len(handles) > 7 else 1, fontsize=6.8,
                           framealpha=0.95, borderpad=0.5, handlelength=1.7,
                           columnspacing=1.0)
        legend.set_zorder(50)

        if subtitle_lines is not None:
            subtitle_lines = list(subtitle_lines) + [
                "动画：卫星位置、已走过轨迹与昼夜分界同步移动（地影状态按当前时刻判定）"
            ]
        if footnote is None:
            footnote = _BLUE_MARBLE_ATTRIBUTION
        else:
            footnote = footnote + "；" + _BLUE_MARBLE_ATTRIBUTION
        _draw_captions(fig, title, subtitle_lines, footnote)
        self.update(0)

    # -- public API ---------------------------------------------------
    def time_text(self, index: int) -> str:
        index = max(0, min(self.n - 1, int(index)))
        stamp = _local_str(self.ts, float(self.samples.jd_tt[index]), self.tz,
                           "%Y-%m-%d %H:%M:%S")
        return stamp

    def update(self, index: int) -> int:
        """Move the animation to ``index``; returns the clipped index."""
        samples = self.samples
        index = max(0, min(self.n - 1, int(index)))
        self.index = index

        if self.shade_night and samples.sun_icrs is not None:
            rotation = samples.rotation_at(index)
            rgba = _night_rgba(samples.sun_icrs[:, index], rotation)
            if rgba is not None:
                self.night_image.set_data(rgba)
            terminator = _terminator_points(samples.sun_icrs[:, index], rotation)
            if terminator is not None:
                lons_term, lats_term = terminator
                self.terminator_line.set_data(lons_term, lats_term)
                label_pos = _terminator_label_position(terminator)
                if label_pos is None:
                    self._terminator_label.set_visible(False)
                else:
                    self._terminator_label.set_position(label_pos)
                    self._terminator_label.set_visible(True)

        edge = int(self.sample_pos[index]) + 1
        current_rev = int(self._plot_orbit[self.sample_pos[index]]) \
            if self.n else 0
        for rev, (line_sun, line_ecl) in enumerate(self._rev_lines):
            if rev > current_rev:
                line_sun.set_data([], [])
                line_ecl.set_data([], [])
                continue
            mask_rev = self._plot_orbit[:edge] == rev
            sun_mask = mask_rev & self._plot_sunlit[:edge]
            ecl_mask = mask_rev & ~self._plot_sunlit[:edge]
            line_sun.set_data(np.where(sun_mask, self.xs[:edge], np.nan),
                              np.where(sun_mask, self.ys[:edge], np.nan))
            line_ecl.set_data(np.where(ecl_mask, self.xs[:edge], np.nan),
                              np.where(ecl_mask, self.ys[:edge], np.nan))

        lon = float(samples.lon[index])
        lat = float(samples.lat[index])
        self.marker.set_data([lon], [lat])
        self.marker_pulse.set_data([lon], [lat])
        state = "阳光照射" if bool(samples.sunlit[index]) else "地影中"
        alt = float(samples.height_km[index])
        self.info.set_text(
            f"{self.time_text(index)}（{plot_mod.tz_label(self.tz)}）\n"
            f"状态：{state}　高度 {alt:.0f} km\n"
            f"星下点：{lat:+.2f}°，{lon:+.2f}°")
        return index

    def state_text(self, index: int) -> str:
        index = max(0, min(self.n - 1, int(index)))
        return ("阳光照射" if bool(self.samples.sunlit[index]) else "地影中")

    def close(self) -> None:
        pass


def export_ground_track_gif(samples: OrbitSamples, ts, data_dir: str, path: str,
                            tz_hours: float = 0.0, site=None, frames: int = 48,
                            fps: float = 12.0, figsize=(12.6, 7.4), dpi: float = 85,
                            title: str | None = None,
                            subtitle_lines: list[str] | None = None,
                            footnote: str | None = None,
                            allow_download: bool = True,
                            progress=None) -> str:
    """Render the animated ground track to an animated GIF (Pillow)."""
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib.figure import Figure
    from PIL import Image

    fig = Figure(figsize=figsize, dpi=dpi)
    ax = fig.add_subplot(111)
    animation = GroundTrackAnimation(fig, ax, samples, ts, data_dir,
                                     tz_hours=tz_hours, site=site, title=title,
                                     subtitle_lines=subtitle_lines,
                                     footnote=footnote,
                                     allow_download=allow_download)
    fig.subplots_adjust(left=0.055, right=0.995, top=0.880, bottom=0.075)
    total = max(2, int(frames))
    images = []
    for k in range(total):
        index = int(round(k * (samples.n - 1) / (total - 1)))
        animation.update(index)
        if progress is not None:
            progress(k / (total - 1) * 0.8, "渲染动画帧")
        buffer = io.BytesIO()
        fig.savefig(buffer, format="png", dpi=dpi, facecolor="white")
        buffer.seek(0)
        with Image.open(buffer) as image:
            images.append(image.convert("P", palette=Image.ADAPTIVE,
                                        colors=191))
    os.makedirs(os.path.dirname(os.path.abspath(path)) or ".", exist_ok=True)
    # hold the final frame a little longer so the end state is readable
    durations = [int(1000.0 / max(1.0, float(fps)))] * len(images)
    durations[-1] = int(durations[-1] * 3)
    images[0].save(path, save_all=True, append_images=images[1:],
                   duration=durations, loop=0, optimize=True)
    if progress is not None:
        progress(1.0, "动画已保存")
    return path


# ---------------------------------------------------------------------------
# captions / summaries / export
# ---------------------------------------------------------------------------

def caption_lines(samples: OrbitSamples, ts, tz_hours: float = 0.0,
                  kind: str = "") -> tuple[str, list[str], str]:
    """``(title, subtitle_lines, footnote)`` shared by both orbit figures."""
    tz_text = plot_mod.tz_label(tz_hours)
    start = _local_str(ts, float(samples.jd_tt[0]), tz_hours, "%Y-%m-%d %H:%M") if samples.n else ""
    end = _local_str(ts, float(samples.jd_tt[-1]), tz_hours, "%Y-%m-%d %H:%M") if samples.n else ""
    revs = samples.revolutions
    rev_text = f"{revs:.2f} 圈" if revs < 1.999 else f"{revs:.0f} 圈"
    if kind == "3d":
        title = (f"{samples.name} 3D 完整轨道（地心惯性系 ECI）· "
                 f"{start} → {end}（{tz_text}）")
    elif kind == "2d":
        title = (f"{samples.name} 星下点轨迹（世界地图）· "
                 f"{start} → {end}（{tz_text}）")
    else:
        title = f"{samples.name} 轨道展示 · {start} → {end}（{tz_text}）"
    lines = [
        f"显示 {rev_text} ｜ 窗口 {start} – {end}（{tz_text}）｜ "
        f"高度 {samples.altitude_min_km:.0f}–{samples.altitude_max_km:.0f} km",
        format_elements(samples.elements),
    ]
    source = samples.meta.get("source") or samples.meta.get("orbit_source") or ""
    footnote_parts = ["独立几何推算（非官方预报）"]
    if source:
        footnote_parts.append(f"轨道：{source}")
    if samples.meta.get("creation_date"):
        footnote_parts.append(f"创建 {samples.meta['creation_date']}")
    footnote_parts.append("地球定向：IERS finals2000A（含极移）")
    footnote_parts.append("地球底图：NASA Blue Marble（公有领域）")
    if samples.sun_icrs is not None:
        footnote_parts.append("地影：圆柱本影近似")
    return title, lines, "；".join(footnote_parts)


def summary(samples: OrbitSamples, ts, tz_hours: float = 0.0) -> dict:
    """JSON-safe summary of one sampled orbit window."""
    return {
        "satellite": samples.name,
        "source": samples.meta.get("source", ""),
        "window_utc": [_utc_str(ts, float(samples.jd_tt[0])),
                       _utc_str(ts, float(samples.jd_tt[-1]))],
        "window_local": [_local_str(ts, float(samples.jd_tt[0]), tz_hours, "%Y-%m-%d %H:%M:%S"),
                         _local_str(ts, float(samples.jd_tt[-1]), tz_hours, "%Y-%m-%d %H:%M:%S")],
        "utc_offset_hours": float(tz_hours),
        "revolutions": round(float(samples.revolutions), 4),
        "duration_s": round(float(samples.duration_s), 1),
        "samples": int(samples.n),
        "step_s": float(samples.meta.get("step_s", 0.0)),
        "altitude_min_km": round(float(samples.altitude_min_km), 3),
        "altitude_max_km": round(float(samples.altitude_max_km), 3),
        "sunlit_fraction": round(float(np.mean(samples.sunlit)), 4) if samples.n else None,
        "elements": {key: (round(float(value), 6) if isinstance(value, (int, float)) else value)
                     for key, value in samples.elements.items()},
        "frame": samples.meta.get("frame", ""),
    }


def write_csv(samples: OrbitSamples, ts, path: str, tz_hours: float = 0.0) -> str:
    """Write the ground track samples as CSV (UTC + local time, lat/lon/alt)."""
    os.makedirs(os.path.dirname(os.path.abspath(path)) or ".", exist_ok=True)
    orbit_idx = samples.orbit_index()
    with open(path, "w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["utc", "local", "latitude_deg", "longitude_deg",
                         "height_km", "sunlit", "revolution"])
        for k in range(samples.n):
            writer.writerow([
                _utc_str(ts, float(samples.jd_tt[k])),
                _local_str(ts, float(samples.jd_tt[k]), tz_hours, "%Y-%m-%d %H:%M:%S"),
                f"{samples.lat[k]:.6f}",
                f"{samples.lon[k]:.6f}",
                f"{samples.height_km[k]:.3f}",
                "1" if samples.sunlit[k] else "0",
                int(orbit_idx[k]) + 1,
            ])
    return path


__all__ = [
    "MU_EARTH", "EARTH_R_KM", "ORBIT_COLORS", "OrbitSamples",
    "BLUE_MARBLE_FILE", "BLUE_MARBLE_URLS", "earth_texture_path",
    "load_earth_texture",
    "build_orbit_samples", "osculating_elements", "format_elements",
    "Orbit3DView",
    "ground_track_runs", "draw_orbit_3d", "plot_orbit_3d",
    "draw_ground_track", "plot_ground_track", "GroundTrackAnimation",
    "export_ground_track_gif", "caption_lines", "summary", "write_csv",
]
