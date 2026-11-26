# -*- coding: utf-8 -*-
"""Tests for orbit tracks and the CCSDS-OEM reader (no network required)."""
import datetime as dt
import math
import os

import numpy as np
import pytest
from skyfield.api import load

from satocc import geom, tracks

DATA = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")
OEM = os.path.join(DATA, "ISS.OEM_J2K_EPH.txt")

_RADIUS = 6800.0
_PERIOD_S = 5560.0


def _circular_orbit_oem(tmp_path, n=48, step_s=240.0):
    """Write a small synthetic CCSDS-OEM file with a circular ECI orbit."""
    ts = load.timescale()
    start = dt.datetime(2026, 1, 1, 0, 0, 0)
    lines = ["CCSDS_OEM_VERS = 2.0", "CREATION_DATE = 2026-01-01T00:00:00",
             "ORIGINATOR = TEST", "OBJECT_NAME = SYNTH", "TIME_SYSTEM = UTC",
             "REF_FRAME = EME2000", ""]
    omega = 2.0 * math.pi / _PERIOD_S
    for k in range(n):
        offset = k * step_s
        stamp = start + dt.timedelta(seconds=offset)
        text = stamp.strftime("%Y-%m-%dT%H:%M:%S.") + f"{stamp.microsecond // 1000:03d}"
        theta = omega * offset
        x, y = _RADIUS * math.cos(theta), _RADIUS * math.sin(theta)
        vx, vy = -_RADIUS * omega * math.sin(theta), _RADIUS * omega * math.cos(theta)
        lines.append(f"{text} {x:.6f} {y:.6f} 0.000000 {vx:.9f} {vy:.9f} 0.000000000")
    path = tmp_path / "synthetic.oem"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return str(path)


def _analytic(jd, jd_ref):
    duration = (np.asarray(jd, dtype=float) - jd_ref) * 86400.0
    theta = 2.0 * math.pi * duration / _PERIOD_S
    return np.vstack([_RADIUS * np.cos(theta), _RADIUS * np.sin(theta),
                      np.zeros_like(theta)])


@pytest.fixture(scope="module")
def timescale():
    return load.timescale()


def test_read_oem_exact_knot_start(tmp_path, timescale):
    """Starting the resample exactly on an OEM knot must not corrupt the track.

    Regression test for an index-shadowing bug: the knot-stencil index
    overwrote the output counter, so some samples were left uninitialised
    (kilometres off) and the rest went into the wrong slots.
    """
    path = _circular_orbit_oem(tmp_path)
    t0 = timescale.utc(2026, 1, 1, 0, 0, 0)
    jd0 = float(t0.tt)
    track = tracks.read_oem(path, timescale, jd_start=jd0,
                            jd_end=jd0 + 600.0 / 86400.0, resample_s=5.0)
    assert len(track.jd_tt) in (121, 122)     # +1 tick from the float64 division
    assert np.all(np.isfinite(track.pos))
    error = np.linalg.norm(track.pos - _analytic(track.jd_tt, jd0), axis=0)
    # ~3 mm is the intrinsic 8-point Lagrange error on 240 s knots; the old
    # index bug put samples kilometres off, so this catches it with margin.
    assert error.max() < 0.01, f"max OEM resample error {error.max():.3f} km"
    radii = np.linalg.norm(track.pos, axis=0)
    assert radii.min() > 6000.0 and radii.max() < 8000.0
    speeds = np.linalg.norm(track.vel, axis=0)
    assert np.all(np.abs(speeds - 2.0 * math.pi * _RADIUS / _PERIOD_S) < 1e-3)


def test_read_oem_consistent_windows(tmp_path, timescale):
    """Two overlapping resample windows must agree on the shared interval."""
    path = _circular_orbit_oem(tmp_path)
    jd0 = float(timescale.utc(2026, 1, 1, 0, 0, 0).tt)
    a = tracks.read_oem(path, timescale, jd_start=jd0 + 600.0 / 86400.0,
                        jd_end=jd0 + 3000.0 / 86400.0, resample_s=10.0)
    b = tracks.read_oem(path, timescale, jd_start=jd0 + 540.0 / 86400.0,
                        jd_end=jd0 + 3060.0 / 86400.0, resample_s=10.0)
    common = np.intersect1d(np.round(a.jd_tt, 9), np.round(b.jd_tt, 9))
    assert len(common) > 100
    ia = [int(np.argmin(np.abs(a.jd_tt - jd))) for jd in common]
    ib = [int(np.argmin(np.abs(b.jd_tt - jd))) for jd in common]
    delta = np.linalg.norm(a.pos[:, ia] - b.pos[:, ib], axis=0)
    # the two windows place their grids in floating point differently, so the
    # "same" instant can differ by one JD ulp (~40 µs ≈ 0.3 m at 7.7 km/s)
    assert delta.max() < 1e-2


@pytest.mark.skipif(not os.path.exists(OEM), reason="real NASA ISS OEM not available")
def test_real_oem_knot_start_is_physical(timescale):
    """The real ISS OEM, resampled from an exact state-vector epoch."""
    with open(OEM, encoding="utf-8", errors="replace") as fh:
        stamps = [line.split()[0] for line in fh
                  if len(line.split()) >= 7 and line.split()[0][:2].isdigit()]
    assert len(stamps) > 8
    stamp = stamps[len(stamps) // 2]
    fraction = float(stamp[20:26]) / 1e6 if len(stamp) > 20 and stamp[20:26].strip() else 0.0
    parsed = dt.datetime.strptime(stamp[:19], "%Y-%m-%dT%H:%M:%S")
    t = timescale.utc(parsed.year, parsed.month, parsed.day, parsed.hour, parsed.minute,
                      parsed.second + fraction)
    track = tracks.read_oem(OEM, timescale, jd_start=float(t.tt),
                            jd_end=float(t.tt) + 600.0 / 86400.0, resample_s=5.0)
    radii = np.linalg.norm(track.pos, axis=0)
    assert np.all(np.isfinite(track.pos))
    assert 6700.0 < radii.min() and radii.max() < 6900.0
    speeds = np.linalg.norm(track.vel, axis=0)
    assert 7.0 < speeds.min() and speeds.max() < 8.2


def test_track_hermite_midspan():
    """Hermite interpolation reproduces a circular orbit between knots."""
    jd0 = 2461041.5
    omega = 2.0 * math.pi / _PERIOD_S
    n = 200
    jd = jd0 + np.arange(n) / 1440.0
    theta = omega * (jd - jd0) * 86400.0
    pos = np.vstack([_RADIUS * np.cos(theta), _RADIUS * np.sin(theta), np.zeros(n)])
    vel = np.vstack([-_RADIUS * omega * np.sin(theta),
                     _RADIUS * omega * np.cos(theta), np.zeros(n)])
    track = tracks.Track(jd, pos, vel)
    for k in (10, 37):
        jd_mid = float(jd[k]) + 0.5 / 86400.0
        p, v = track.state(jd_mid)
        expected = _analytic([jd_mid], jd0)[:, 0]
        assert np.linalg.norm(p - expected) < 1.0     # < 1 km across a 60 s knot
        assert np.linalg.norm(v) > 7.0


def test_observer_frame_orthonormal(timescale):
    """ITRS<->GCRS matrices are orthonormal and match the local vertical."""
    jd = 2461042.25
    frame = tracks.ObserverFrame(timescale, jd)
    rotation = frame.gcrs_to_itrs
    assert np.allclose(rotation @ rotation.T, np.eye(3), atol=1e-12)
    assert abs(np.linalg.det(rotation) - 1.0) < 1e-12
    lat, lon, height_km = 39.9042, 116.4074, 0.053
    gcrs = frame.observer_gcrs(lat, lon, height_km)
    ecef = frame.gcrs_to_itrs @ gcrs
    expected = geom.geodetic_to_ecef(lat, lon, height_km)
    assert np.linalg.norm(ecef - expected) < 1e-9
