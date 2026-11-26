# -*- coding: utf-8 -*-
"""Orbit representations.

A :class:`Track` is a time series of geocentric position/velocity samples in
the ICRS (a.k.a. GCRS axes) frame, interpolated with cubic Hermite splines
using the native velocities.  This gives sub-millimetre interpolation error
for TLE-derived tracks (1 s knots) and centimetre-level error for celestial
bodies (60 s knots), and it makes the light-time iteration and the band
root-finding cheap: after the tracks are built, no ephemeris evaluation is
needed any more, only numpy arithmetic.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
import numpy as np

from . import geom


@dataclass
class Track:
    """Hermite-interpolated position/velocity series (ICRS, km and km/s)."""

    jd_tt: np.ndarray                 # (n,) strictly increasing
    pos: np.ndarray                   # (3, n) [km]
    vel: np.ndarray                   # (3, n) [km/s]
    name: str = ""
    meta: dict = field(default_factory=dict)

    def __post_init__(self):
        self.jd_tt = np.asarray(self.jd_tt, dtype=float)
        self.pos = np.asarray(self.pos, dtype=float)
        self.vel = np.asarray(self.vel, dtype=float)
        if self.pos.shape[0] == len(self.jd_tt):
            self.pos = self.pos.T
        if self.vel.shape[0] == len(self.jd_tt):
            self.vel = self.vel.T

    # -- interpolation ------------------------------------------------------
    def state(self, jd: float):
        """Position and velocity at ``jd`` (TT) as ``(3,)`` numpy arrays."""
        jd = float(jd)
        knots = self.jd_tt
        n = len(knots)
        if jd < knots[0] or jd > knots[-1]:
            raise ValueError(f"time {jd} outside track span [{knots[0]}, {knots[-1]}]")
        i = int(np.searchsorted(knots, jd, side="right") - 1)
        i = min(max(i, 0), n - 2)
        return self._hermite(i, jd)

    def _hermite(self, i: int, jd: float):
        t0 = self.jd_tt[i]
        t1 = self.jd_tt[i + 1]
        h = (t1 - t0) * 86400.0  # seconds
        s = (jd - t0) * 86400.0 / h
        s2 = s * s
        s3 = s2 * s
        p0 = self.pos[:, i]
        p1 = self.pos[:, i + 1]
        v0 = self.vel[:, i]
        v1 = self.vel[:, i + 1]
        h00 = 2 * s3 - 3 * s2 + 1
        h10 = s3 - 2 * s2 + s
        h01 = -2 * s3 + 3 * s2
        h11 = s3 - s2
        pos = p0 * h00 + v0 * (h * h10) + p1 * h01 + v1 * (h * h11)
        # derivative wrt seconds -> km/s
        d00 = 6 * s2 - 6 * s
        d10 = 3 * s2 - 4 * s + 1
        d01 = -6 * s2 + 6 * s
        d11 = 3 * s2 - 2 * s
        vel = (p0 * d00 + p1 * d01) / h + v0 * d10 + v1 * d11
        return pos, vel

    def state_many(self, jd_array) -> np.ndarray:
        """Positions for an array of TT Julian dates, shape (3, n)."""
        return np.column_stack([self.state(jd)[0] for jd in np.asarray(jd_array, dtype=float)])


# ---------------------------------------------------------------------------
# TLE satellites
# ---------------------------------------------------------------------------

def build_tle_track(line1: str, line2: str, ts, jd_start: float, jd_end: float,
                    step_s: float = 1.0, name: str = "satellite"):
    """Propagate a TLE with SGP4 and build a dense :class:`Track`.

    Returns ``(track, satellite)`` where ``satellite`` is the Skyfield
    :class:`~skyfield.sgp4lib.EarthSatellite` object (kept for metadata and
    for optional ``is_sunlit`` cross-checks).
    """
    from skyfield.api import EarthSatellite  # local import keeps import cost low

    sat = EarthSatellite(line1, line2, name, ts)
    span_s = (jd_end - jd_start) * 86400.0
    n = int(math.ceil(span_s / step_s)) + 1
    jd = jd_start + np.arange(n) * (step_s / 86400.0)
    times = ts.tt_jd(jd)
    geocentric = sat.at(times)
    track = Track(jd_tt=jd, pos=geocentric.position.km, vel=geocentric.velocity.km_per_s,
                  name=name, meta={"source": "TLE/SGP4", "norad": sat.model.satnum,
                                   "epoch_utc": sat.epoch.utc_strftime("%Y-%m-%dT%H:%M:%SZ")})
    return track, sat


# ---------------------------------------------------------------------------
# CCSDS OEM ephemerides (e.g. NASA/JSC ISS state vectors)
# ---------------------------------------------------------------------------

def read_oem(path: str, ts, jd_start: float | None = None, jd_end: float | None = None,
             frame_label: str = "EME2000", resample_s: float = 5.0):
    """Parse a CCSDS-OEM file into a :class:`Track` (positions in km).

    The OEM gives position *and* velocity every 4 minutes (and much denser
    rows around manoeuvres).  Cubic Hermite on such coarse knots would still
    leave ~100 m of interpolation error, so the state vectors are re-sampled
    onto a fine uniform grid with an 8-point Lagrange interpolant whose
    derivative is computed analytically; the interpolation error is then a
    few millimetres.  Only the requested time window is re-sampled.
    """
    header = {}
    stamps, pos = [], []
    with open(path, "r", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            stripped = line.strip()
            if not stripped:
                continue
            if "=" in stripped:
                key, _, value = stripped.partition("=")
                header[key.strip().upper()] = value.strip()
                continue
            parts = stripped.split()
            if len(parts) < 7:
                continue
            try:
                x, y, z = (float(v) for v in parts[1:4])
            except ValueError:
                continue
            stamps.append(parts[0])
            pos.append((x, y, z))
    if len(stamps) < 8:
        raise ValueError(f"no usable state vectors found in OEM file {path!r}")
    pos = np.array(pos, dtype=float)
    t = ts.utc([int(s[0:4]) for s in stamps], [int(s[5:7]) for s in stamps],
               [int(s[8:10]) for s in stamps], [int(s[11:13]) for s in stamps],
               [int(s[14:16]) for s in stamps],
               [float(s[17:].rstrip("Zz")) for s in stamps])
    knot_jd = np.asarray(t.tt, dtype=float)
    lo = max(knot_jd[0], jd_start if jd_start is not None else knot_jd[0])
    hi = min(knot_jd[-1], jd_end if jd_end is not None else knot_jd[-1])
    n_out = int(math.ceil((hi - lo) * 86400.0 / resample_s)) + 1
    jd = lo + np.arange(n_out) * (resample_s / 86400.0)
    out_pos = np.empty((3, n_out))
    out_vel = np.empty((3, n_out))
    half = 4  # 8-point stencil
    n_knots = len(knot_jd)
    for k_out, jd_k in enumerate(jd):
        i = int(np.searchsorted(knot_jd, jd_k, side="right") - 1)
        first = min(max(i - half + 1, 0), n_knots - 2 * half)
        xs = (knot_jd[first:first + 2 * half] - jd_k) * 86400.0  # seconds, offsets
        ys = pos[first:first + 2 * half]
        # Lagrange basis values and derivatives at x = 0
        a = xs[:, None] - xs[None, :]
        np.fill_diagonal(a, 1.0)
        denom = np.prod(a, axis=1)
        tiny = np.abs(xs) < 1e-12
        if np.any(tiny):
            # The output instant coincides with a knot (this happens for the
            # window edges of an OEM resample): interpolate exactly on it.
            # NOTE: keep this index separate from ``k_out`` — clobbering the
            # output counter used to write the result into the wrong slot and
            # leave garbage (kilometres off) in the track.
            j_hit = int(np.argmin(np.abs(xs)))
            lam = np.zeros(len(xs))
            mu = np.zeros(len(xs))
            lam[j_hit] = 1.0
            prod_excl = np.prod(np.delete(-xs, j_hit))
            for j in range(len(xs)):
                if j == j_hit:
                    continue
                mu[j] = prod_excl / ((-xs[j]) * denom[j])
            others = 1.0 / np.delete(xs, j_hit)
            mu[j_hit] = -float(np.sum(others))
        else:
            prod_all = np.prod(-xs)
            lam = prod_all / ((-xs) * denom)
            inv = 1.0 / xs
            mu = -lam * (np.sum(inv) - inv)
        out_pos[:, k_out] = ys.T @ lam
        out_vel[:, k_out] = ys.T @ mu  # xs is in seconds, so this is km/s
    meta = {"source": "CCSDS-OEM", "frame": header.get("REF_FRAME", frame_label),
            "object": header.get("OBJECT_NAME", ""),
            "start": stamps[0] + "Z", "end": stamps[-1] + "Z",
            "creation_date": header.get("CREATION_DATE", ""),
            "time_system": header.get("TIME_SYSTEM", "UTC")}
    return Track(jd_tt=jd, pos=out_pos, vel=out_vel, name=header.get("OBJECT_NAME", "OEM"),
                 meta=meta)


# ---------------------------------------------------------------------------
# Celestial bodies
# ---------------------------------------------------------------------------

def build_body_track(body, earth, ts, jd_start: float, jd_end: float, step_s: float = 60.0):
    """Geocentric geometric ICRS track for a solar-system body (Moon, Sun)."""
    span_s = (jd_end - jd_start) * 86400.0
    n = int(math.ceil(span_s / step_s)) + 1
    jd = jd_start + np.arange(n) * (step_s / 86400.0)
    times = ts.tt_jd(jd)
    body_at = body.at(times)
    earth_at = earth.at(times)
    pos = body_at.position.km - earth_at.position.km
    vel = body_at.velocity.km_per_s - earth_at.velocity.km_per_s
    return Track(jd_tt=jd, pos=pos, vel=vel, name=getattr(body, "name", "body"),
                 meta={"source": "JPL DE", "frame": "ICRS (geocentric, geometric)"})


# ---------------------------------------------------------------------------
# Pre-computed observer rotation (ITRS -> GCRS) helper
# ---------------------------------------------------------------------------

class ObserverFrame:
    """Rotation between ITRS and GCRS at one instant.

    ``itrs_to_gcrs`` is the matrix that carries an Earth-fixed vector into the
    GCRS; ``gcrs_to_itrs`` is its transpose.  Skyfield's ``itrs.rotation_at``
    already contains precession, nutation, Earth rotation angle and polar
    motion, so a single matrix product is all that is needed per observer.
    """

    __slots__ = ("t", "gcrs_to_itrs", "itrs_to_gcrs")

    def __init__(self, ts, jd_tt: float):
        from skyfield.framelib import itrs

        self.t = ts.tt_jd(jd_tt)
        r = itrs.rotation_at(self.t)
        self.gcrs_to_itrs = np.asarray(r, dtype=float)
        self.itrs_to_gcrs = self.gcrs_to_itrs.T

    def observer_gcrs(self, lat_deg, lon_deg, height_km=0.0) -> np.ndarray:
        return self.itrs_to_gcrs @ geom.geodetic_to_ecef(lat_deg, lon_deg, height_km)
