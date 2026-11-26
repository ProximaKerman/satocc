# -*- coding: utf-8 -*-
"""Core occultation-band engine.

Geometry
--------
For a satellite ``S`` (an artificial object at a few hundred km) and a body
``B`` (the Moon or the Sun), an observer ``O`` on the ground sees the satellite
crossing the disc of the body exactly when the *directions* O->S and O->B are
within ``rho_B + rho_S`` of each other, where ``rho`` are the apparent angular
radii.

Because the body is ~10^5 km away while the satellite is only a few hundred km
above the observer, moving the observer by one kilometre moves the apparent
satellite direction by ~0.14 degrees, i.e. by more than half of the lunar
radius.  The set of observers that see the crossing at a given instant is
therefore a thin "pencil" on the ground a few kilometres across.  As the
satellite moves, that pencil sweeps a long band across the Earth.

Algorithm (per time step):

1. take the observer to be on the WGS84 ellipsoid;
2. iterate light time: S and B are placed at their retarded positions
   ``t - |r - r_obs| / c`` (the light-time iteration converges in 3-4 passes);
3. the *central* observer is the point where the line B->S (extended towards
   the observer) meets the ellipsoid, which makes O, S, B exactly collinear;
4. the band *edges* are found by walking perpendicular to the ground track and
   solving ``sep(s) = rho_B + rho_S`` with bisection; ``rho_B - rho_S`` gives
   the "fully inside the disc" edge.

Aberration is common to the two nearly-coincident directions and cancels in
the relative geometry to better than 0.1 arcsec (a few centimetres on the
ground), so the engine uses geometric retarded positions for both objects.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from . import geom
from .tracks import ObserverFrame

#: tolerance for the light-time / centreline fixed point [km]
_CENTRE_TOL_KM = 1e-7
#: bisection tolerance for band edges [km]
_EDGE_TOL_KM = 1e-4


@dataclass
class Sample:
    """One time step of a band: centreline point, widths and observing context."""

    jd_tt: float
    lat: float
    lon: float
    az_path: float
    half_width_km: float
    half_width_full_km: float
    body_alt: float
    body_az: float
    body_dist_km: float
    body_illum: float
    sat_alt: float
    sat_dist_km: float
    sun_alt: float
    sat_sunlit: bool
    residual_arcsec: float

    def as_row(self) -> dict:
        return {
            "jd_tt": self.jd_tt,
            "lat_deg": round(self.lat, 6),
            "lon_deg": round(self.lon, 6),
            "az_path_deg": round(self.az_path, 3),
            "half_width_km": round(self.half_width_km, 3),
            "half_width_full_km": round(self.half_width_full_km, 3),
            "body_alt_deg": round(self.body_alt, 3),
            "body_az_deg": round(self.body_az, 3),
            "body_dist_km": round(self.body_dist_km, 1),
            "body_illum": round(self.body_illum, 4),
            "sat_alt_deg": round(self.sat_alt, 3),
            "sat_dist_km": round(self.sat_dist_km, 1),
            "sun_alt_deg": round(self.sun_alt, 2),
            "sat_sunlit": bool(self.sat_sunlit),
            "residual_arcsec": self.residual_arcsec,
        }


@dataclass
class Band:
    """A contiguous occultation band produced by one pass of a satellite."""

    satellite: str
    body: str
    samples: list[Sample]
    meta: dict = field(default_factory=dict)

    @property
    def t_start(self) -> float:
        return self.samples[0].jd_tt if self.samples else float("nan")

    @property
    def t_end(self) -> float:
        return self.samples[-1].jd_tt if self.samples else float("nan")

    def summary(self, ts) -> dict:
        if not self.samples:
            return {}
        widths = np.array([s.half_width_km for s in self.samples]) * 2.0
        best = max(self.samples, key=lambda s: s.body_alt)
        length = 0.0
        geod = geom.Geodesic()
        for a, b in zip(self.samples[:-1], self.samples[1:]):
            length += geod.inverse(a.lat, a.lon, b.lat, b.lon)[0]
        n = len(self.samples)
        dark = sum(1 for s in self.samples if s.sun_alt < -6.0)
        sunlit = sum(1 for s in self.samples if s.sat_sunlit)
        if self.body.lower() == "sun":
            observable = sum(1 for s in self.samples if s.sun_alt > 0.0 and s.body_alt > 5.0)
        else:
            observable = sum(1 for s in self.samples
                             if s.body_alt > 10.0 and s.sun_alt < -6.0 and s.body_illum > 0.3)
        return {
            "satellite": self.satellite,
            "body": self.body,
            "start_utc": ts.tt_jd(self.t_start).utc_strftime("%Y-%m-%dT%H:%M:%SZ"),
            "end_utc": ts.tt_jd(self.t_end).utc_strftime("%Y-%m-%dT%H:%M:%SZ"),
            "duration_s": round((self.t_end - self.t_start) * 86400.0, 1),
            "length_km": round(length, 1),
            "width_min_km": round(float(widths.min()), 3),
            "width_max_km": round(float(widths.max()), 3),
            "width_median_km": round(float(np.median(widths)), 3),
            "samples": n,
            "dark_sample_fraction": round(dark / n, 3),
            "sunlit_sample_fraction": round(sunlit / n, 3),
            "observable_sample_fraction": round(observable / n, 3),
            "best_point_lat": round(best.lat, 4),
            "best_point_lon": round(best.lon, 4),
            "best_point_utc": ts.tt_jd(best.jd_tt).utc_strftime("%Y-%m-%dT%H:%M:%SZ"),
            "best_body_alt_deg": round(best.body_alt, 2),
            "best_sun_alt_deg": round(best.sun_alt, 2),
            "best_sat_sunlit": bool(best.sat_sunlit),
        }


class BandEngine:
    """Compute Moon/Sun occultation bands for one satellite track."""

    def __init__(self, ts, satellite_track, body_track, body_radius_km,
                 sun_track=None, satellite_radius_km=25.0, body_name="Moon",
                 satellite_name="satellite"):
        self.ts = ts
        self.sat = satellite_track
        self.body = body_track
        self.body_radius = float(body_radius_km)
        self.satellite_radius = float(satellite_radius_km)
        self.sun = sun_track
        self.body_name = body_name
        self.satellite_name = satellite_name
        self.geod = geom.Geodesic()

    # -- basic light-time corrected vectors --------------------------------
    def _vectors(self, jd: float, frame: ObserverFrame, obs_gcrs: np.ndarray):
        """Return (u_sat, u_body, d_sat, d_body, p_sat, p_body) at one instant."""
        p_sat0, _ = self.sat.state(jd)
        p_body0, _ = self.body.state(jd)
        tau_s = np.linalg.norm(p_sat0 - obs_gcrs) / geom.C_KM_S
        tau_b = np.linalg.norm(p_body0 - obs_gcrs) / geom.C_KM_S
        p_sat, _ = self.sat.state(jd - tau_s / 86400.0)
        p_body, _ = self.body.state(jd - tau_b / 86400.0)
        v_sat = p_sat - obs_gcrs
        v_body = p_body - obs_gcrs
        d_sat = np.linalg.norm(v_sat)
        d_body = np.linalg.norm(v_body)
        return v_sat / d_sat, v_body / d_body, d_sat, d_body, p_sat, p_body

    def _frame(self, jd: float) -> ObserverFrame:
        return ObserverFrame(self.ts, jd)

    # -- centreline --------------------------------------------------------
    def centreline(self, jd: float, frame: ObserverFrame | None = None):
        """Point on the ellipsoid where the body is exactly centred on the satellite.

        Returns ``(lat, lon, residual_arcsec)`` or ``(None, None, None)`` when
        the body-satellite line misses the Earth (no transit possible).
        """
        frame = frame or self._frame(jd)
        r_g2e = frame.gcrs_to_itrs
        p_sat0, _ = self.sat.state(jd)
        p_body0, _ = self.body.state(jd)
        p_sat, p_body = p_sat0, p_body0
        point = None
        for _ in range(8):
            sat_itrs = r_g2e @ p_sat
            body_itrs = r_g2e @ p_body
            hit = geom.ray_ellipsoid_first_hit(body_itrs, sat_itrs - body_itrs)
            if hit is None:
                return None, None, None
            if point is not None and np.linalg.norm(hit - point) < _CENTRE_TOL_KM:
                point = hit
                break
            point = hit
            obs_gcrs = frame.itrs_to_gcrs @ point
            tau_s = np.linalg.norm(p_sat0 - obs_gcrs) / geom.C_KM_S
            tau_b = np.linalg.norm(p_body0 - obs_gcrs) / geom.C_KM_S
            p_sat, _ = self.sat.state(jd - tau_s / 86400.0)
            p_body, _ = self.body.state(jd - tau_b / 86400.0)
        if point is None:
            return None, None, None
        lat, lon, _ = geom.ecef_to_geodetic(point)
        u_sat, u_body, _, _, _, _ = self._vectors(jd, frame, frame.itrs_to_gcrs @ point)
        residual = math.degrees(geom.separation(u_sat, u_body)) * 3600.0
        return lat, lon, residual

    # -- band edges --------------------------------------------------------
    def _edge_offsets(self, jd: float, frame: ObserverFrame, lat: float, lon: float,
                      az_perp: float):
        """Half widths (partial and full disc overlap) in km, or ``None``."""
        centre = geom.geodetic_to_ecef(lat, lon)
        lat_r, lon_r = math.radians(lat), math.radians(lon)
        east = np.array([-math.sin(lon_r), math.cos(lon_r), 0.0])
        north = np.array([-math.sin(lat_r) * math.cos(lon_r),
                          -math.sin(lat_r) * math.sin(lon_r),
                          math.cos(lat_r)])
        az = math.radians(az_perp)
        tangent = math.sin(az) * east + math.cos(az) * north
        r_g2e = frame.gcrs_to_itrs
        rotation_t = frame.itrs_to_gcrs

        def point_at(distance_km: float) -> np.ndarray:
            p = centre + distance_km * tangent
            # radial projection back onto the WGS84 ellipsoid
            scale = math.sqrt((p[0] * p[0] + p[1] * p[1]) / (geom.WGS84_A ** 2)
                              + p[2] * p[2] / (geom.WGS84_B ** 2))
            return p / scale

        def gap(distance_km: float):
            obs_gcrs = rotation_t @ point_at(distance_km)
            u_sat, u_body, d_sat, d_body, _, _ = self._vectors(jd, frame, obs_gcrs)
            sep = geom.separation(u_sat, u_body)
            rho_b = geom.angular_radius(self.body_radius, d_body)
            rho_s = geom.angular_radius(self.satellite_radius, d_sat)
            return sep - rho_b - rho_s, sep - rho_b + rho_s

        if gap(0.0)[0] >= 0.0:
            return None
        # locate the partial-overlap edge, then the full-overlap edge inside it
        hi = 0.25
        while gap(hi)[0] < 0.0:
            hi *= 2.0
            if hi > 400.0:
                return None
        lo = 0.0
        for _ in range(64):
            mid = 0.5 * (lo + hi)
            if gap(mid)[0] < 0.0:
                lo = mid
            else:
                hi = mid
            if hi - lo < _EDGE_TOL_KM:
                break
        partial = 0.5 * (lo + hi)
        # full-overlap edge (satellite entirely inside the disc); may not exist
        full = 0.0
        if gap(0.0)[1] < 0.0:
            lo, hi = 0.0, partial
            for _ in range(64):
                mid = 0.5 * (lo + hi)
                if gap(mid)[1] < 0.0:
                    lo = mid
                else:
                    hi = mid
                if hi - lo < _EDGE_TOL_KM:
                    break
            full = 0.5 * (lo + hi)
        # report true geodesic distances
        lat_p, lon_p = geom.ecef_to_geodetic(point_at(partial))[:2]
        lat_f, lon_f = geom.ecef_to_geodetic(point_at(full))[:2]
        dist_p = self.geod.inverse(lat, lon, lat_p, lon_p)[0]
        dist_f = self.geod.inverse(lat, lon, lat_f, lon_f)[0]
        return dist_p, dist_f

    # -- one sample --------------------------------------------------------
    def sample(self, jd: float, frame: ObserverFrame | None = None,
               step_s: float = 1.0, centre=None):
        """Compute the band sample at ``jd``; ``None`` if not a transit point."""
        frame = frame or self._frame(jd)
        if centre is None:
            lat, lon, residual = self.centreline(jd, frame)
        else:
            lat, lon, residual = centre[:3]
        if lat is None:
            return None
        # ground-track azimuth from neighbouring instants
        eps = (step_s / 86400.0) * 0.5
        p0 = None
        p1 = None
        if centre is None:
            try:
                lat0, lon0, _ = self.centreline(jd - eps)
                if lat0 is not None:
                    p0 = geom.geodetic_to_ecef(lat0, lon0)
            except Exception:
                p0 = None
            try:
                lat1, lon1, _ = self.centreline(jd + eps)
                if lat1 is not None:
                    p1 = geom.geodetic_to_ecef(lat1, lon1)
            except Exception:
                p1 = None
        else:
            p0 = centre[3] if len(centre) > 3 else None
            p1 = centre[4] if len(centre) > 4 else None
        centre_xyz = geom.geodetic_to_ecef(lat, lon)
        if p0 is None:
            try:
                lat0, lon0, _ = self.centreline(jd - eps)
                p0 = geom.geodetic_to_ecef(lat0, lon0) if lat0 is not None else None
            except Exception:
                p0 = None
        if p1 is None:
            try:
                lat1, lon1, _ = self.centreline(jd + eps)
                p1 = geom.geodetic_to_ecef(lat1, lon1) if lat1 is not None else None
            except Exception:
                p1 = None
        if p0 is None:
            p0 = centre_xyz
        if p1 is None:
            p1 = centre_xyz
        tangent = p1 - p0
        norm = np.linalg.norm(tangent)
        if norm < 1e-6:
            return None
        lat_r, lon_r = math.radians(lat), math.radians(lon)
        east = np.array([-math.sin(lon_r), math.cos(lon_r), 0.0])
        north = np.array([-math.sin(lat_r) * math.cos(lon_r),
                          -math.sin(lat_r) * math.sin(lon_r), math.cos(lat_r)])
        az_path = math.degrees(math.atan2(float(np.dot(tangent, east)),
                                          float(np.dot(tangent, north)))) % 360.0
        widths = None
        for az_perp in (az_path + 90.0, az_path - 90.0):
            widths = self._edge_offsets(jd, frame, lat, lon, az_perp)
            if widths is not None:
                break
        if widths is None:
            return None
        half_w, half_full = widths
        obs_gcrs = frame.itrs_to_gcrs @ centre_xyz
        u_sat, u_body, d_sat, d_body, p_sat, p_body = self._vectors(jd, frame, obs_gcrs)
        up_ecef = geom.local_up(lat, lon)
        up_gcrs = frame.itrs_to_gcrs @ up_ecef
        body_alt = math.degrees(math.asin(max(-1.0, min(1.0, float(np.dot(u_body, up_gcrs))))))
        sat_alt = math.degrees(math.asin(max(-1.0, min(1.0, float(np.dot(u_sat, up_gcrs))))))
        # body azimuth (east/north in GCRS)
        east_g = frame.itrs_to_gcrs @ east
        north_g = frame.itrs_to_gcrs @ north
        body_az = math.degrees(math.atan2(float(np.dot(u_body, east_g)),
                                          float(np.dot(u_body, north_g)))) % 360.0
        sun_alt, sunlit, illum = 0.0, True, 1.0
        if self.sun is not None:
            p_sun0, _ = self.sun.state(jd)
            tau_sun = np.linalg.norm(p_sun0 - obs_gcrs) / geom.C_KM_S
            p_sun, _ = self.sun.state(jd - tau_sun / 86400.0)
            u_sun = geom.unit(p_sun - obs_gcrs)
            sun_alt = math.degrees(math.asin(max(-1.0, min(1.0, float(np.dot(u_sun, up_gcrs))))))
            sunlit = _is_sunlit(p_sat, p_sun)
            if self.body_name.lower() != "sun":
                illum = _illuminated_fraction(p_body, p_sun)
        return Sample(jd_tt=jd, lat=lat, lon=lon, az_path=az_path,
                      half_width_km=half_w, half_width_full_km=half_full,
                      body_alt=body_alt, body_az=body_az, body_dist_km=d_body,
                      body_illum=illum, sat_alt=sat_alt, sat_dist_km=d_sat,
                      sun_alt=sun_alt, sat_sunlit=sunlit, residual_arcsec=residual)

    # -- scans -------------------------------------------------------------
    def candidate_windows(self, jd_start: float, jd_end: float, coarse_s: float = 10.0):
        """Coarse search for intervals where the body-satellite line hits Earth."""
        span = (jd_end - jd_start) * 86400.0
        n = max(2, int(math.ceil(span / coarse_s)) + 1)
        jd = jd_start + np.arange(n) * (coarse_s / 86400.0)
        p_sat = self.sat.state_many(jd)
        p_body = self.body.state_many(jd)
        los = p_body - p_sat
        dist = np.linalg.norm(los, axis=0)
        los_u = los / dist
        up = p_sat / np.linalg.norm(p_sat, axis=0)
        elev = np.degrees(np.arcsin(np.clip(np.sum(up * los_u, axis=0), -1.0, 1.0)))
        # perpendicular distance from the geocentre to the body->satellite line
        perp = np.linalg.norm(np.cross(p_sat.T, los_u.T).T, axis=0)
        ok = (perp < geom.WGS84_A * 0.999) & (elev > 0.0)
        idx = np.flatnonzero(np.diff(np.concatenate(([0], ok.astype(int), [0]))))
        windows = []
        for a, b in zip(idx[0::2], idx[1::2]):
            lo = max(jd_start, jd[a] - coarse_s / 86400.0)
            hi = min(jd_end, jd[min(b, n - 1)] + coarse_s / 86400.0)
            windows.append((lo, hi))
        return windows

    def compute_bands(self, jd_start: float, jd_end: float, step_s: float = 1.0,
                      min_body_alt: float = 5.0, max_width_km: float = 200.0,
                      coarse_s: float = 10.0, progress=None):
        """Find every transit band in ``[jd_start, jd_end]``.

        ``progress`` (optional) is called as ``progress(fraction, message)`` with
        a 0…1 fraction of the work completed, for the GUI progress bar and the
        CLI's coarse progress line.
        """
        bands = []

        def report(fraction: float, message: str | None = None):
            if progress is not None:
                try:
                    progress(float(fraction), message)
                except Exception:      # a broken reporter must not kill the run
                    pass

        windows = self.candidate_windows(jd_start, jd_end, coarse_s=coarse_s)
        n_windows = max(len(windows), 1)
        report(0.0, "扫描候选窗口")
        for w_index, (w_lo, w_hi) in enumerate(windows):
            n = max(2, int(math.ceil((w_hi - w_lo) * 86400.0 / step_s)) + 1)
            jds = w_lo + np.arange(n) * (step_s / 86400.0)
            frames = [self._frame(jd) for jd in jds]
            centres = []
            for jd, frame in zip(jds, frames):
                lat, lon, residual = self.centreline(jd, frame)
                point = geom.geodetic_to_ecef(lat, lon) if lat is not None else None
                centres.append((lat, lon, residual, point))
            run = []

            def flush():
                nonlocal run
                if run:
                    bands.append(self._make_band(run))
                    run = []

            for i, (jd, frame) in enumerate(zip(jds, frames)):
                lat, lon, residual, point = centres[i]
                if point is None:
                    flush()
                    continue
                prev_point = None
                j = i - 1
                while j >= 0 and centres[j][3] is None:
                    j -= 1
                if j >= 0:
                    prev_point = centres[j][3]
                next_point = None
                j = i + 1
                while j < len(centres) and centres[j][3] is None:
                    j += 1
                if j < len(centres):
                    next_point = centres[j][3]
                sample = None
                try:
                    sample = self.sample(jd, frame, step_s=step_s,
                                         centre=(lat, lon, residual, prev_point, next_point))
                except ValueError:
                    sample = None
                if sample is not None:
                    sample = _apply_visibility(sample, min_body_alt, max_width_km)
                if sample is None:
                    flush()
                    continue
                run.append(sample)
                if i % max(1, n // 25) == 0:
                    report((w_index + i / max(n, 1)) / n_windows,
                           f"扫描凌带 {w_index + 1}/{len(windows)}")
            flush()
            report((w_index + 1) / n_windows, f"候选窗口 {w_index + 1}/{len(windows)}")
        report(1.0, "凌带扫描完成")
        return bands

    def _make_band(self, samples):
        return Band(self.satellite_name, self.body_name, samples,
                    meta={"body_radius_km": self.body_radius,
                          "satellite_radius_km": self.satellite_radius})


def _apply_visibility(sample: Sample, min_body_alt: float, max_width_km: float):
    if sample.half_width_km * 2.0 > max_width_km:
        return None
    if sample.body_alt < min_body_alt:
        return None
    return sample


def _is_sunlit(p_sat, p_sun) -> bool:
    """Cylindrical umbra test for a satellite at geocentric position ``p_sat``."""
    r = np.asarray(p_sat, dtype=float)
    s = geom.unit(p_sun)
    along = float(np.dot(r, s))
    perp = float(np.linalg.norm(r - along * s))
    if along >= 0.0:
        return True
    return perp > geom.EARTH_MEAN_RADIUS


def _illuminated_fraction(p_body, p_sun) -> float:
    """Illuminated fraction of a body as seen from the Earth."""
    u_body = geom.unit(p_body)
    u_sun_from_body = geom.unit(np.asarray(p_sun, dtype=float) - np.asarray(p_body, dtype=float))
    phase = geom.separation(-u_body, u_sun_from_body)
    return max(0.0, min(1.0, 0.5 * (1.0 + math.cos(phase))))
