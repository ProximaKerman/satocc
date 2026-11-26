# -*- coding: utf-8 -*-
"""Unit tests for the band engine, the OEM reader and the GeoJSON writer."""
import math

import numpy as np
import pytest

from satocc import band, geom, output, tracks
from skyfield.api import load


def make_synthetic_tracks(ts, jd0):
    """A circular satellite orbit in the ICRS xy-plane and a fixed 'Moon' on +x.

    The tracks start one hour before ``jd0`` so that light-time retardation at
    ``jd0`` stays inside the interpolation interval.
    """
    radius = 6771.0
    omega = 2.0 * math.pi / 5560.0
    n = 1441
    jd = jd0 - 1800.0 / 86400.0 + np.arange(n) * (5.0 / 86400.0)
    t_sec = (jd - jd0) * 86400.0
    pos = np.vstack([radius * np.cos(omega * t_sec), radius * np.sin(omega * t_sec),
                     np.zeros(n)])
    vel = np.vstack([-radius * omega * np.sin(omega * t_sec),
                     radius * omega * np.cos(omega * t_sec), np.zeros(n)])
    sat = tracks.Track(jd, pos, vel, name="SYN")
    moon_pos = np.vstack([384400.0 * np.ones(n), np.zeros(n), np.zeros(n)])
    moon_vel = np.vstack([np.zeros(n), 1.022 * np.ones(n), np.zeros(n)])
    moon = tracks.Track(jd, moon_pos, moon_vel, name="SYNMOON")
    sun_pos = np.vstack([np.ones(n) * 1.496e8, np.zeros(n), np.zeros(n)])
    sun_vel = np.zeros((3, n))
    sun = tracks.Track(jd, sun_pos, sun_vel, name="SYNSUN")
    return sat, moon, sun


@pytest.fixture(scope="module")
def engine():
    ts = load.timescale()  # built-in tables: fine for a synthetic geometry test
    jd0 = float(ts.utc(2026, 1, 1, 0, 0, 0).tt)
    sat, moon, sun = make_synthetic_tracks(ts, jd0)
    return band.BandEngine(ts, sat, moon, geom.MOON_RADIUS_KM, sun_track=sun,
                           satellite_radius_km=0.025, body_name="Moon",
                           satellite_name="SYN"), jd0


def test_centreline_residual(engine):
    eng, jd0 = engine
    for offset_s in (0.0, 100.0, 300.0):
        jd = jd0 + offset_s / 86400.0
        lat, lon, residual = eng.centreline(jd)
        assert lat is not None
        assert residual < 1e-6, residual


def test_band_half_width_and_edge(engine):
    eng, jd0 = engine
    jd = jd0 + 5.0 / 86400.0
    sample = eng.sample(jd)
    assert sample is not None
    # 400 km altitude: width ~ 2 * rho_moon * d ~ 2 * 0.0045 * 400 = 3.6 km
    assert 0.5 < sample.half_width_km < 5.0
    assert 0.0 < sample.half_width_full_km <= sample.half_width_km
    # verify the edge condition with the engine's own light-time vectors
    frame = eng._frame(jd)
    geod = geom.Geodesic()
    for side in (+1, -1):
        lat_e, lon_e = geod.forward(sample.lat, sample.lon,
                                    (sample.az_path + 90.0 * side) % 360.0,
                                    sample.half_width_km)
        obs = frame.itrs_to_gcrs @ geom.geodetic_to_ecef(lat_e, lon_e)
        u_sat, u_body, d_sat, d_body, _, _ = eng._vectors(jd, frame, obs)
        sep = geom.separation(u_sat, u_body)
        rho = math.asin(geom.MOON_RADIUS_KM / d_body) + math.asin(0.025 / d_sat)
        assert abs(sep - rho) < 1e-6, (sep - rho)


def test_candidate_windows(engine):
    eng, jd0 = engine
    windows = eng.candidate_windows(jd0, jd0 + 600.0 / 86400.0, coarse_s=10.0)
    assert windows, "the synthetic geometry must produce at least one window"


def test_compute_bands_progress(engine):
    """The progress callback must receive fractions in [0, 1] and end at 1."""
    eng, jd0 = engine
    seen = []

    def report(fraction, message=None):
        seen.append(float(fraction))

    eng.compute_bands(jd0, jd0 + 900.0 / 86400.0, step_s=5.0, progress=report)
    assert seen, "progress callback was never called"
    assert seen[0] == 0.0
    assert seen[-1] == 1.0
    assert all(0.0 <= value <= 1.0 for value in seen)
    assert all(b >= a for a, b in zip(seen, seen[1:])), "progress must be monotonic"


def test_compute_bands_progress_exception_is_harmless(engine):
    """A broken reporter must not abort the computation."""
    eng, jd0 = engine

    def broken(fraction, message=None):
        raise RuntimeError("boom")

    bands = eng.compute_bands(jd0, jd0 + 600.0 / 86400.0, step_s=5.0, progress=broken)
    assert isinstance(bands, list)


def test_oem_reader(tmp_path):
    """Write a synthetic CCSDS-OEM file and check interpolation at the knots."""
    ts = load.timescale()
    radius = 6771.0
    omega = 2.0 * math.pi / 5560.0
    lines = ["CCSDS_OEM_VERS = 2.0", "CREATION_DATE = 2026-01-01T00:00:00", "ORIGINATOR = TEST",
             "META_START", "OBJECT_NAME = SYN", "REF_FRAME = EME2000", "TIME_SYSTEM = UTC",
             "START_TIME = 2026-01-01T00:00:00", "STOP_TIME = 2026-01-01T01:00:00", "META_STOP", ""]
    import datetime as dt
    for k in range(16):
        t = dt.datetime(2026, 1, 1) + dt.timedelta(minutes=4 * k)
        sec = 240.0 * k
        x, y = radius * math.cos(omega * sec), radius * math.sin(omega * sec)
        vx, vy = -radius * omega * math.sin(omega * sec), radius * omega * math.cos(omega * sec)
        lines.append(f"{t:%Y-%m-%dT%H:%M:%S}.000 {x:.6f} {y:.6f} 0.000000 "
                     f"{vx:.6f} {vy:.6f} 0.000000")
    path = tmp_path / "syn.oem"
    path.write_text("\n".join(lines), encoding="utf-8")
    track = tracks.read_oem(str(path), ts, resample_s=10.0)
    jd_start = float(ts.utc(2026, 1, 1, 0, 0, 0).tt)
    pos, vel = track.state(jd_start)
    assert abs(np.linalg.norm(pos) - radius) < 1e-6
    # interior knot: the 8-point stencil is two-sided there, so the analytic
    # derivative of the interpolant reproduces the circular-orbit velocity
    jd_mid = jd_start + 480.0 / 86400.0  # 8 min
    pos_m, vel_m = track.state(jd_mid)
    assert abs(np.linalg.norm(pos_m) - radius) < 1e-6
    assert abs(np.linalg.norm(vel_m) - radius * omega) < 1e-6
    # check the direction is tangential
    assert abs(np.dot(pos_m, vel_m)) / (radius * radius * omega) < 1e-6
    pos2, _ = track.state(jd_start + 600.0 / 86400.0)
    assert abs(np.linalg.norm(pos2) - radius) < 1e-3


def test_geojson_split_at_antimeridian():
    ring = [[179.0, 0.0], [-179.0, 1.0], [-178.0, 0.5], [-179.5, -0.5], [179.0, 0.0]]
    rings = output.split_at_antimeridian(ring)
    assert rings
    for r in rings:
        assert len(r) >= 4
        assert r[0] == r[-1]
        assert all(-180.0 <= lon <= 180.0 for lon, _ in r)
