# -*- coding: utf-8 -*-
"""Unit tests for the geometric primitives."""
import math

import numpy as np
import pytest

from satocc import geom


def test_geodetic_roundtrip():
    for lat, lon, h in [(0.0, 0.0, 0.0), (45.0, 12.3, 0.0), (-33.9, 151.2, 1.5),
                        (89.9, -179.9, 0.0), (-89.9, 45.0, 0.0)]:
        xyz = geom.geodetic_to_ecef(lat, lon, h)
        lat2, lon2, h2 = geom.ecef_to_geodetic(xyz)
        assert abs(lat2 - lat) < 1e-9
        assert abs(((lon2 - lon + 180.0) % 360.0) - 180.0) < 1e-9
        assert abs(h2 - h) < 1e-6


def test_geodetic_poles():
    """Exact poles must not blow up in the iterative ECEF->geodetic form."""
    for sign in (1.0, -1.0):
        xyz = np.array([0.0, 0.0, sign * geom.WGS84_B])
        lat, lon, h = geom.ecef_to_geodetic(xyz)
        assert abs(abs(lat) - 90.0) < 1e-9
        assert abs(h) < 1e-9
        xyz_high = np.array([0.0, 0.0, sign * (geom.WGS84_B + 400.0)])
        _, _, h2 = geom.ecef_to_geodetic(xyz_high)
        assert abs(h2 - 400.0) < 1e-9


def test_ray_ellipsoid_vertical_hit():
    origin = np.array([0.0, 0.0, 7000.0])
    direction = np.array([0.0, 0.0, -1.0])
    hit = geom.ray_ellipsoid_first_hit(origin, direction)
    assert hit is not None
    assert abs(hit[2] - geom.WGS84_B) < 1e-9
    assert abs(hit[0]) < 1e-9 and abs(hit[1]) < 1e-9


def test_ray_ellipsoid_miss():
    origin = np.array([0.0, 0.0, 7000.0])
    direction = np.array([1.0, 0.0, 0.0])
    assert geom.ray_ellipsoid_first_hit(origin, direction) is None


def test_separation_small_angles():
    u = geom.unit(np.array([1.0, 0.0, 0.0]))
    for angle in (1e-9, 1e-7, 1e-3, 0.3):
        v = geom.unit(np.array([math.cos(angle), math.sin(angle), 0.0]))
        assert abs(geom.separation(u, v) - angle) < 1e-12


def test_angular_radius():
    assert abs(geom.angular_radius(1737.4, 384400.0) - math.asin(1737.4 / 384400.0)) < 1e-15
    with pytest.raises(ValueError):
        geom.angular_radius(7000.0, 6000.0)  # inside the sphere


def test_geodesic_inverse_forward():
    geod = geom.Geodesic()
    dist, az = geod.inverse(40.0, 116.0, 39.5, 117.0)
    assert 90.0 < dist < 120.0
    lat, lon = geod.forward(40.0, 116.0, az, dist)
    assert abs(lat - 39.5) < 1e-6
    assert abs(lon - 117.0) < 1e-6


def test_local_up_and_altitude():
    up = geom.local_up(0.0, 0.0)
    assert np.allclose(up, [1.0, 0.0, 0.0])
    assert abs(geom.altitude_of([1.0, 0.0, 1.0], 0.0, 0.0) - 45.0) < 1e-9
