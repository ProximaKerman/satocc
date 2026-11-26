# -*- coding: utf-8 -*-
"""Geometric primitives: WGS84 ellipsoid, geodesics, small-angle arithmetic.

All lengths are kilometres unless stated otherwise.  The module is deliberately
free of any ephemeris dependency so the geometry can be unit-tested on its own.
"""
from __future__ import annotations

import math

import numpy as np

# --- WGS84 -----------------------------------------------------------------
WGS84_A = 6378.137                     # semi-major axis [km]
WGS84_F = 1.0 / 298.257223563          # flattening
WGS84_B = WGS84_A * (1.0 - WGS84_F)    # semi-minor axis [km]
WGS84_E2 = WGS84_F * (2.0 - WGS84_F)   # first eccentricity squared
EARTH_MEAN_RADIUS = 6371.0088          # volumetric mean radius [km]

# --- physical constants ----------------------------------------------------
C_KM_S = 299792.458                    # speed of light [km/s]
MOON_RADIUS_KM = 1737.4
SUN_RADIUS_KM = 695700.0
SIDEREAL_DAY_S = 86164.0905


def geodetic_to_ecef(lat_deg: float, lon_deg: float, height_km: float = 0.0) -> np.ndarray:
    """Geodetic latitude/longitude (degrees) to WGS84 Earth-centred ECEF [km]."""
    lat = math.radians(lat_deg)
    lon = math.radians(lon_deg)
    sin_lat = math.sin(lat)
    n = WGS84_A / math.sqrt(1.0 - WGS84_E2 * sin_lat * sin_lat)
    return np.array([
        (n + height_km) * math.cos(lat) * math.cos(lon),
        (n + height_km) * math.cos(lat) * math.sin(lon),
        (n * (1.0 - WGS84_E2) + height_km) * sin_lat,
    ])


def ecef_to_geodetic(vec) -> tuple[float, float, float]:
    """WGS84 ECEF [km] to (lat_deg, lon_deg, height_km)."""
    x, y, z = (float(vec[0]), float(vec[1]), float(vec[2]))
    lon = math.atan2(y, x)
    p = math.hypot(x, y)
    if p < 1e-9:   # on the polar axis: the iterative form divides by cos(lat)
        lat = math.pi / 2.0 if z >= 0.0 else -math.pi / 2.0
        return math.degrees(lat), math.degrees(lon), abs(z) - WGS84_B
    lat = math.atan2(z, p * (1.0 - WGS84_E2))
    height = 0.0
    for _ in range(10):
        sin_lat = math.sin(lat)
        n = WGS84_A / math.sqrt(1.0 - WGS84_E2 * sin_lat * sin_lat)
        height = p / max(math.cos(lat), 1e-12) - n
        lat_new = math.atan2(z, p * (1.0 - WGS84_E2 * n / (n + height)))
        if abs(lat_new - lat) < 1e-13:
            lat = lat_new
            break
        lat = lat_new
    sin_lat = math.sin(lat)
    n = WGS84_A / math.sqrt(1.0 - WGS84_E2 * sin_lat * sin_lat)
    height = p / max(math.cos(lat), 1e-12) - n
    return math.degrees(lat), math.degrees(lon), height


def ray_ellipsoid_intersections(origin, direction) -> list[float]:
    """Parameters t of the intersections of ``origin + t*direction`` with WGS84.

    ``direction`` need not be normalised.  Returns a sorted list of positive
    parameters (empty when the ray misses the ellipsoid).
    """
    o = np.asarray(origin, dtype=float)
    d = np.asarray(direction, dtype=float)
    a2 = WGS84_A * WGS84_A
    b2 = WGS84_B * WGS84_B
    qa = (d[0] * d[0] + d[1] * d[1]) / a2 + d[2] * d[2] / b2
    qb = 2.0 * ((o[0] * d[0] + o[1] * d[1]) / a2 + o[2] * d[2] / b2)
    qc = (o[0] * o[0] + o[1] * o[1]) / a2 + o[2] * o[2] / b2 - 1.0
    disc = qb * qb - 4.0 * qa * qc
    if disc < 0.0:
        return []
    root = math.sqrt(disc)
    return sorted(t for t in ((-qb - root) / (2.0 * qa), (-qb + root) / (2.0 * qa)) if t > 0.0)


def ray_ellipsoid_first_hit(origin, direction):
    """First positive intersection point of a ray with WGS84, or ``None``."""
    ts = ray_ellipsoid_intersections(origin, direction)
    if not ts:
        return None
    return np.asarray(origin, dtype=float) + ts[0] * np.asarray(direction, dtype=float)


def unit(vec) -> np.ndarray:
    v = np.asarray(vec, dtype=float)
    return v / np.linalg.norm(v)


def separation(u, v) -> float:
    """Angle between two vectors in radians, accurate for tiny angles.

    ``arccos(dot)`` loses most of its significant digits for nearly parallel
    vectors, so the chord length is used instead: ``2 asin(|u-v| / 2)``.
    """
    a = np.asarray(u, dtype=float)
    b = np.asarray(v, dtype=float)
    chord = np.linalg.norm(a / np.linalg.norm(a) - b / np.linalg.norm(b))
    return 2.0 * math.asin(min(1.0, 0.5 * chord))


def angular_radius(radius_km: float, distance_km: float) -> float:
    """Apparent angular radius (radians) of a sphere seen from ``distance_km``."""
    if distance_km <= radius_km:
        raise ValueError(f"sphere of radius {radius_km} km cannot be seen from "
                         f"{distance_km} km (observer inside the sphere)")
    return math.asin(radius_km / distance_km)


def local_up(lat_deg: float, lon_deg: float) -> np.ndarray:
    """Geodetic (ellipsoid normal) up vector in ECEF coordinates."""
    lat = math.radians(lat_deg)
    lon = math.radians(lon_deg)
    return np.array([math.cos(lat) * math.cos(lon),
                     math.cos(lat) * math.sin(lon),
                     math.sin(lat)])


def altitude_of(direction_ecef, lat_deg: float, lon_deg: float) -> float:
    """Elevation angle (degrees) of an ECEF direction above the local horizon."""
    d = unit(direction_ecef)
    return math.degrees(math.asin(max(-1.0, min(1.0, float(np.dot(d, local_up(lat_deg, lon_deg)))))))


class Geodesic:
    """WGS84 geodesic forward/inverse problem.

    Uses :mod:`pyproj` when available (sub-millimetre accuracy) and falls back
    to a spherical approximation otherwise, which is accurate to a few metres
    over the few-kilometre distances used here.
    """

    def __init__(self):
        self._geod = None
        try:  # pragma: no cover - exercised whenever pyproj is installed
            from pyproj import Geod

            self._geod = Geod(ellps="WGS84")
        except Exception:  # pragma: no cover
            self._geod = None

    def forward(self, lat_deg: float, lon_deg: float, azimuth_deg: float, distance_km: float):
        """Point reached from (lat, lon) along ``azimuth_deg`` after ``distance_km``.

        The returned longitude is normalised to (-180, 180].
        """
        if self._geod is not None:
            lon2, lat2, _ = self._geod.fwd(lon_deg, lat_deg, azimuth_deg, distance_km * 1000.0)
            return lat2, ((lon2 + 180.0) % 360.0) - 180.0
        return self._spherical_forward(lat_deg, lon_deg, azimuth_deg, distance_km)

    def inverse(self, lat1, lon1, lat2, lon2) -> tuple[float, float]:
        """Distance [km] and forward azimuth [deg] from point 1 to point 2."""
        if self._geod is not None:
            az12, _, dist = self._geod.inv(lon1, lat1, lon2, lat2)
            return dist / 1000.0, azimuth_deg(az12)
        return self._spherical_inverse(lat1, lon1, lat2, lon2)

    @staticmethod
    def _spherical_forward(lat_deg, lon_deg, azimuth_deg, distance_km):
        r = EARTH_MEAN_RADIUS
        lat1, lon1, az = map(math.radians, (lat_deg, lon_deg, azimuth_deg))
        dr = distance_km / r
        sin_lat2 = math.sin(lat1) * math.cos(dr) + math.cos(lat1) * math.sin(dr) * math.cos(az)
        lat2 = math.asin(max(-1.0, min(1.0, sin_lat2)))
        lon2 = lon1 + math.atan2(math.sin(az) * math.sin(dr) * math.cos(lat1),
                                 math.cos(dr) - math.sin(lat1) * sin_lat2)
        return math.degrees(lat2), ((math.degrees(lon2) + 180.0) % 360.0) - 180.0

    @staticmethod
    def _spherical_inverse(lat1, lon1, lat2, lon2):
        r = EARTH_MEAN_RADIUS
        p1, p2 = map(math.radians, (lat1, lat2))
        dlon = math.radians(lon2 - lon1)
        dl = 2.0 * math.asin(math.sqrt(
            math.sin((p2 - p1) / 2.0) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dlon / 2.0) ** 2))
        y = math.sin(dlon) * math.cos(p2)
        x = math.cos(p1) * math.sin(p2) - math.sin(p1) * math.cos(p2) * math.cos(dlon)
        return dl * r, azimuth_deg(math.degrees(math.atan2(y, x)))


def azimuth_deg(degrees_value: float) -> float:
    """Normalise an azimuth into [0, 360)."""
    return float(degrees_value) % 360.0
