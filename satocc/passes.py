# -*- coding: utf-8 -*-
"""Local pass prediction and sky-track preparation.

Everything here is per observing site: ordinary passes (rise / culmination /
set), visibility flags, occultation events during a pass, and the alt-az samples
needed to draw a sky chart with a terrain horizon mask.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from . import band, geom, tracks


def _fmt(ts, jd, tz_hours: float = 0.0, fmt: str = "%Y-%m-%d %H:%M:%S") -> str:
    t = ts.tt_jd(jd)
    if tz_hours:
        # skyfield Time -> utc sec; shift and format manually
        import datetime as _dt

        stamp = _dt.datetime.strptime(t.utc_strftime("%Y-%m-%dT%H:%M:%S"),
                                      "%Y-%m-%dT%H:%M:%S")
        stamp += _dt.timedelta(hours=float(tz_hours))
        return stamp.strftime(fmt)
    return t.utc_strftime(fmt)


def _fmt_utc(ts, jd: float, fmt: str = "%Y-%m-%dT%H:%M:%SZ") -> str:
    return ts.tt_jd(jd).utc_strftime(fmt)


class Site:
    """Observing site with the ECEF basis needed for alt/az."""

    def __init__(self, lat: float, lon: float, elev_m: float = 0.0, name: str = ""):
        self.lat = float(lat)
        self.lon = float(lon)
        self.elev_m = float(elev_m)
        self.name = name or f"{lat:+.4f},{lon:+.4f}"
        self.ecef = geom.geodetic_to_ecef(self.lat, self.lon, self.elev_m / 1000.0)
        self.up = geom.local_up(self.lat, self.lon)
        rad = math.radians(self.lat)
        lam = math.radians(self.lon)
        self.east = np.array([-math.sin(lam), math.cos(lam), 0.0])
        self.north = np.array([-math.sin(rad) * math.cos(lam),
                               -math.sin(rad) * math.sin(lam), math.cos(rad)])


@dataclass
class Pass:
    """One ordinary satellite pass above the horizon at the site."""

    rise_jd: float
    set_jd: float
    culm_jd: float
    max_alt: float
    rise_az: float
    culm_az: float
    set_az: float
    min_range_km: float
    max_rate_deg_s: float
    sunlit: bool
    sun_alt: float
    sun_az: float
    moon_alt: float
    body_alt: float
    body_az: float
    body_radius_deg: float
    body_illum: float
    visible: bool
    transit: dict | None = None
    near_miss: dict | None = None

    def row(self, ts, tz_hours: float = 8.0) -> dict:
        return {
            "rise_local": _fmt(ts, self.rise_jd, tz_hours, "%H:%M:%S"),
            "culm_local": _fmt(ts, self.culm_jd, tz_hours, "%H:%M:%S"),
            "set_local": _fmt(ts, self.set_jd, tz_hours, "%H:%M:%S"),
            "rise_utc": _fmt_utc(ts, self.rise_jd),
            "culm_utc": _fmt_utc(ts, self.culm_jd),
            "set_utc": _fmt_utc(ts, self.set_jd),
            "duration_s": (self.set_jd - self.rise_jd) * 86400.0,
            "max_alt": self.max_alt,
            "rise_az": self.rise_az,
            "culm_az": self.culm_az,
            "set_az": self.set_az,
            "range_km": self.min_range_km,
            "rate_deg_s": self.max_rate_deg_s,
            "sunlit": self.sunlit,
            "sun_alt": self.sun_alt,
            "moon_alt": self.moon_alt,
            "body_alt": self.body_alt,
            "visible": self.visible,
            "event": (self.transit or {}).get("label", "") if self.transit else
                     ((self.near_miss or {}).get("label", "") if self.near_miss else ""),
        }


class PassPredictor:
    """Pass and occultation prediction for a single site and satellite track."""

    def __init__(self, ts, sat_track, body_track, body_name: str, body_radius_km: float,
                 sat_radius_km: float = 0.025, site: Site | None = None,
                 sun_track=None):
        self.ts = ts
        self.sat = sat_track
        self.body = body_track
        self.sun = sun_track
        self.body_name = body_name
        self.body_radius = body_radius_km
        self.sat_radius = sat_radius_km
        self.site = site
        self.engine = band.BandEngine(ts, sat_track, body_track, body_radius_km,
                                      sun_track=sun_track,
                                      satellite_radius_km=sat_radius_km,
                                      body_name=body_name.capitalize(),
                                      satellite_name="sat")

    # -- geometry ----------------------------------------------------------
    def _frame(self, jd: float):
        return tracks.ObserverFrame(self.ts, jd)

    def altaz(self, jd: float):
        frame = self._frame(jd)
        obs = frame.itrs_to_gcrs @ self.site.ecef
        pos, _ = self.sat.state(jd)
        delta = pos - obs
        distance = float(np.linalg.norm(delta))
        u = delta / distance
        up = frame.itrs_to_gcrs @ self.site.up
        east = frame.itrs_to_gcrs @ self.site.east
        north = frame.itrs_to_gcrs @ self.site.north
        alt = math.degrees(math.asin(max(-1.0, min(1.0, float(np.dot(u, up))))))
        az = math.degrees(math.atan2(float(np.dot(u, east)), float(np.dot(u, north)))) % 360.0
        return alt, az, distance

    def _body_altaz(self, jd: float):
        frame = self._frame(jd)
        p, _ = self.body.state(jd)
        obs = frame.itrs_to_gcrs @ self.site.ecef
        delta = p - obs
        u = delta / np.linalg.norm(delta)
        up = frame.itrs_to_gcrs @ self.site.up
        east = frame.itrs_to_gcrs @ self.site.east
        north = frame.itrs_to_gcrs @ self.site.north
        alt = math.degrees(math.asin(max(-1.0, min(1.0, float(np.dot(u, up))))))
        az = math.degrees(math.atan2(float(np.dot(u, east)), float(np.dot(u, north)))) % 360.0
        return alt, az

    def _sep_rho(self, jd: float):
        """Apparent separation and the sum of the apparent radii [rad]."""
        frame = self._frame(jd)
        obs = frame.itrs_to_gcrs @ self.site.ecef
        u_sat, u_body, d_sat, d_body, _, _ = self.engine._vectors(jd, frame, obs)
        sep = geom.separation(u_sat, u_body)
        rho = math.asin(self.body_radius / d_body) + math.asin(self.sat_radius / d_sat)
        return sep, rho

    def _gap(self, jd: float) -> float:
        """Angular miss distance minus the sum of the apparent radii [rad]."""
        sep, rho = self._sep_rho(jd)
        return sep - rho

    def _sunlit(self, jd: float) -> bool:
        frame = self._frame(jd)
        obs = frame.itrs_to_gcrs @ self.site.ecef
        _, _, _, _, p_sat, _ = self.engine._vectors(jd, frame, obs)
        if self.sun is None:
            return True
        p_sun, _ = self.sun.state(jd)
        return band._is_sunlit(p_sat, p_sun)

    def _sun_altaz(self, jd: float):
        if self.sun is None:
            return 0.0, 0.0
        frame = self._frame(jd)
        p_sun, _ = self.sun.state(jd)
        obs = frame.itrs_to_gcrs @ self.site.ecef
        u = geom.unit(p_sun - obs)
        up = frame.itrs_to_gcrs @ self.site.up
        alt = math.degrees(math.asin(max(-1.0, min(1.0, float(np.dot(u, up))))))
        east = frame.itrs_to_gcrs @ self.site.east
        north = frame.itrs_to_gcrs @ self.site.north
        az = math.degrees(math.atan2(float(np.dot(u, east)), float(np.dot(u, north)))) % 360.0
        return alt, az

    def _sun_alt(self, jd: float) -> float:
        if self.sun is None:
            return 0.0
        frame = self._frame(jd)
        p_sun, _ = self.sun.state(jd)
        obs = frame.itrs_to_gcrs @ self.site.ecef
        u = geom.unit(p_sun - obs)
        up = frame.itrs_to_gcrs @ self.site.up
        return math.degrees(math.asin(max(-1.0, min(1.0, float(np.dot(u, up))))))

    # -- pass search -------------------------------------------------------
    def _crossing(self, jd_lo: float, jd_hi: float, level: float) -> float:
        """Refine the instant where the satellite altitude crosses ``level``."""
        lo, hi = jd_lo, jd_hi
        f_lo = self.altaz(lo)[0] - level
        for _ in range(30):
            mid = 0.5 * (lo + hi)
            f_mid = self.altaz(mid)[0] - level
            if f_mid * f_lo <= 0.0:
                hi = mid
            else:
                lo, f_lo = mid, f_mid
            if (hi - lo) * 86400.0 < 0.02:
                break
        return 0.5 * (lo + hi)

    def _culmination(self, jd_lo: float, jd_hi: float) -> tuple[float, float]:
        """Golden-section maximisation of the altitude inside one pass."""
        gr = (math.sqrt(5.0) - 1.0) / 2.0
        a, b = jd_lo, jd_hi
        c = b - gr * (b - a)
        d = a + gr * (b - a)
        fc = self.altaz(c)[0]
        fd = self.altaz(d)[0]
        for _ in range(44):
            if fc > fd:
                b, d, fd = d, c, fc
                c = b - gr * (b - a)
                fc = self.altaz(c)[0]
            else:
                a, c, fc = c, d, fd
                d = a + gr * (b - a)
                fd = self.altaz(d)[0]
            if (b - a) * 86400.0 < 0.005:
                break
        jd = 0.5 * (a + b)
        return jd, self.altaz(jd)[0]

    def passes(self, jd0: float, jd1: float, min_alt: float = 10.0,
               step_s: float = 4.0, check_transits: bool = True,
               progress=None) -> list[Pass]:
        """Find all passes above ``min_alt`` (and occultations inside them).

        ``progress`` (optional) is called as ``progress(fraction, message)``.
        """
        def report(fraction: float, message: str | None = None):
            if progress is not None:
                try:
                    progress(float(fraction), message)
                except Exception:
                    pass

        n = max(2, int(math.ceil((jd1 - jd0) * 86400.0 / step_s)) + 1)
        jds = jd0 + np.arange(n) * (step_s / 86400.0)
        report(0.0, "扫描过境窗口")
        alts = np.empty(n)
        step_report = max(1, n // 30)
        for i, jd in enumerate(jds):
            alts[i] = self.altaz(jd)[0]
            if i % step_report == 0:
                report(0.45 * i / n, f"扫描过境窗口 {i * step_s:.0f}/{n * step_s:.0f} s")
        # Find every geometric (0°) horizon-to-horizon pass; ``min_alt`` is then
        # used ONLY to filter the displayed pass list (max altitude threshold).
        # The rise/set times stored in Pass are the full horizon crossings, so
        # all sky/panorama tracks are drawn from horizon to horizon as required.
        above = alts >= 0.0
        idx = np.flatnonzero(np.diff(np.concatenate(([0], above.astype(int), [0]))))
        spans = [(a, b) for a, b in zip(idx[0::2], idx[1::2]) if a != 0 and b < n]
        out = []
        for k, (a, b) in enumerate(spans):
            report(0.45 + 0.55 * k / max(len(spans), 1), f"计算过境 {k + 1}/{len(spans)}")
            rise = self._crossing(jds[a - 1], jds[a], 0.0)
            sett = self._crossing(jds[b - 1], jds[min(b, n - 1)], 0.0)
            culm, max_alt = self._culmination(rise, sett)
            if max_alt < float(min_alt):
                continue        # filtered out of the displayed pass list
            _, rise_az, _ = self.altaz(rise)
            _, culm_az, range_km = self.altaz(culm)
            _, set_az, _ = self.altaz(sett)
            dt = min(2.0, (sett - rise) * 86400.0 / 50.0)
            a1 = self.altaz(culm - dt / 86400.0)[0]
            a2 = self.altaz(culm + dt / 86400.0)[0]
            rate = abs(a2 - a1) / (2.0 * dt)
            sunlit = self._sunlit(culm)
            sun_alt, sun_az = self._sun_altaz(culm)
            body_alt, body_az = self._body_altaz(culm)
            frame = self._frame(culm)
            obs = frame.itrs_to_gcrs @ self.site.ecef
            _, _, _, d_body, _, p_body = self.engine._vectors(culm, frame, obs)
            body_radius_deg = math.degrees(math.asin(self.body_radius / d_body))
            body_illum = 1.0
            if self.sun is not None:
                p_sun, _ = self.sun.state(culm)
                body_illum = band._illuminated_fraction(p_body, p_sun)
            visible = bool(sunlit and sun_alt < -6.0 and max_alt >= 10.0)
            event = None
            near = None
            # a transit needs the body above the horizon at the site; if it is
            # still 8 deg below at culmination it cannot come up during a pass
            if check_transits and body_alt > -8.0:
                event, near = self._scan_transit(rise, sett)
            out.append(Pass(rise_jd=rise, set_jd=sett, culm_jd=culm, max_alt=max_alt,
                            rise_az=rise_az, culm_az=culm_az, set_az=set_az,
                            min_range_km=range_km, max_rate_deg_s=rate,
                            sunlit=sunlit, sun_alt=sun_alt, sun_az=sun_az,
                            moon_alt=body_alt,
                            body_alt=body_alt, body_az=body_az,
                            body_radius_deg=body_radius_deg, body_illum=body_illum,
                            visible=visible,
                            transit=event, near_miss=near))
        report(1.0, '过境计算完成')
        return out

    def horizon_crossings(self, pass_obj: Pass, span_s: float = 900.0):
        """Geometric (0°) rise/set times bracketing one pass."""
        t0 = float(self.sat.jd_tt[0])
        t1 = float(self.sat.jd_tt[-1])
        lo = max(t0 + 1e-9, pass_obj.rise_jd - span_s / 86400.0)
        hi = min(t1 - 1e-9, pass_obj.set_jd + span_s / 86400.0)
        rise = self._crossing(lo, pass_obj.rise_jd, 0.0)
        sett = self._crossing(pass_obj.set_jd, hi, 0.0)
        return rise, sett

    def _rho_body(self, jd: float) -> float:
        frame = self._frame(jd)
        obs = frame.itrs_to_gcrs @ self.site.ecef
        _, _, _, d_body, _, _ = self.engine._vectors(jd, frame, obs)
        return math.asin(self.body_radius / d_body)

    def transit_detail(self, event: dict, half_window_s: float = 3.0,
                       step_s: float = 0.01) -> dict:
        """Fine-grained transit geometry for the zoomed sky panel.

        Returns the satellite offset from the body centre in arcminutes
        (east/north), the separation, and the ingress / centre / egress
        timestamps (defined as the satellite centre crossing the body limb).
        """
        jd_event = float(event["jd"])
        n = max(8, int(2 * half_window_s / step_s) + 1)
        jds = jd_event - half_window_s / 86400.0 + np.arange(n) * (step_s / 86400.0)
        east_arcmin, north_arcmin, sep_arcmin = [], [], []
        sat_alt, sat_az, body_alt, body_az, rho_body = [], [], [], [], []
        z = np.array([0.0, 0.0, 1.0])
        for jd in jds:
            frame = self._frame(jd)
            obs = frame.itrs_to_gcrs @ self.site.ecef
            u_sat, u_body, _, d_body, _, _ = self.engine._vectors(jd, frame, obs)
            north = z - np.dot(z, u_body) * u_body
            north /= np.linalg.norm(north)
            east = np.cross(north, u_body)
            perp = u_sat - np.dot(u_sat, u_body) * u_body
            east_arcmin.append(float(np.dot(perp, east)) * 206264.806 / 60.0)
            north_arcmin.append(float(np.dot(perp, north)) * 206264.806 / 60.0)
            sep_arcmin.append(math.degrees(geom.separation(u_sat, u_body)) * 60.0)
            alt_s, az_s, _ = self.altaz(jd)
            alt_b, az_b = self._body_altaz(jd)
            sat_alt.append(alt_s)
            sat_az.append(az_s)
            body_alt.append(alt_b)
            body_az.append(az_b)
            rho_body.append(math.degrees(math.asin(self.body_radius / d_body)) * 60.0)
        east_arcmin = np.array(east_arcmin)
        north_arcmin = np.array(north_arcmin)
        sep_arcmin = np.array(sep_arcmin)
        rho_body = np.array(rho_body)
        # The zoom panel is an alt/az (horizon-oriented) view: x = azimuth offset
        # scaled by cos(altitude), y = altitude offset.  The celestial east/north
        # offsets above are rotated by the parallactic angle relative to that
        # frame, which made the track look rotated against the panorama.
        sat_alt_a = np.array(sat_alt)
        sat_az_a = np.array(sat_az)
        body_alt_a = np.array(body_alt)
        body_az_a = np.array(body_az)
        d_az = (sat_az_a - body_az_a + 180.0) % 360.0 - 180.0
        x_arcmin = d_az * np.cos(np.radians(body_alt_a)) * 60.0
        y_arcmin = (sat_alt_a - body_alt_a) * 60.0
        cel_east_arcmin = east_arcmin
        cel_north_arcmin = north_arcmin
        # ingress / egress = satellite centre crossing the body limb
        f = sep_arcmin - rho_body
        ingress = egress = None
        for k in range(1, n):
            if f[k - 1] > 0.0 >= f[k]:
                frac = f[k - 1] / (f[k - 1] - f[k])
                ingress = float(jds[k - 1] + frac * (jds[k] - jds[k - 1]))
            if f[k - 1] <= 0.0 < f[k]:
                frac = f[k - 1] / (f[k - 1] - f[k])
                egress = float(jds[k - 1] + frac * (jds[k] - jds[k - 1]))
        k_min = int(np.argmin(sep_arcmin))
        jd_center = float(jds[k_min])
        k_rate = max(1, int(0.1 / step_s))
        k0, k1 = max(0, k_min - k_rate), min(n - 1, k_min + k_rate)
        rate = (math.hypot(x_arcmin[k1] - x_arcmin[k0],
                           y_arcmin[k1] - y_arcmin[k0])
                / ((jds[k1] - jds[k0]) * 86400.0))
        duration = ((egress - ingress) * 86400.0
                    if ingress is not None and egress is not None else 0.0)
        return {"jd": jds,
                "x_arcmin": x_arcmin, "y_arcmin": y_arcmin,
                "cel_east_arcmin": cel_east_arcmin,
                "cel_north_arcmin": cel_north_arcmin,
                # compatibility aliases: the same alt/az tangent coordinates
                "east_arcmin": x_arcmin, "north_arcmin": y_arcmin,
                "sep_arcmin": sep_arcmin, "sat_alt": sat_alt_a,
                "sat_az": np.array(sat_az), "body_alt": np.array(body_alt),
                "body_az": np.array(body_az), "body_radius_arcmin": float(rho_body[k_min]),
                "jd_center": jd_center, "jd_ingress": ingress, "jd_egress": egress,
                "duration_s": duration, "rate_arcmin_s": rate,
                "min_sep_arcmin": float(sep_arcmin[k_min])}

    def _scan_transit(self, jd_rise: float, jd_set: float):
        """Look for an occultation inside one pass.

        The miss distance has a sharp (cusp-like) minimum, so we first scan at
        0.25 s (which is enough to guarantee detection of any transit, because
        the satellite moves at most ~1 Moon-radius per 0.25 s) and then refine
        the minimum on a 0.01 s grid.
        """
        span = (jd_set - jd_rise) * 86400.0
        n = max(8, int(span / 0.25))
        jds = jd_rise + np.linspace(0.0, 1.0, n) * (jd_set - jd_rise)
        gaps = np.array([self._gap(jd) for jd in jds])
        k = int(np.argmin(gaps))
        lo = jds[max(k - 1, 0)]
        hi = jds[min(k + 1, n - 1)]
        fine = np.arange(lo, hi + 0.01 / 86400.0, 0.01 / 86400.0)
        fine_gaps = np.array([self._gap(jd) for jd in fine])
        k2 = int(np.argmin(fine_gaps))
        jd = float(fine[k2])
        gap = float(fine_gaps[k2])
        sep, rho = self._sep_rho(jd)
        alt_b, az_b = self._body_altaz(jd)
        arcsec = 206264.806
        if gap <= 0.0:
            label = "凌月" if self.body_name.lower() == "moon" else "凌日"
            return ({"label": label, "jd": jd, "gap_arcsec": gap * arcsec,
                     "sep_arcsec": sep * arcsec, "rho_arcsec": rho * arcsec,
                     "body_alt": alt_b, "body_az": az_b, "kind": "transit"}, None)
        if gap < math.radians(0.20) and alt_b > 0.0:
            return None, {"label": "近距掠过", "jd": jd, "gap_arcsec": gap * arcsec,
                          "sep_arcsec": sep * arcsec, "rho_arcsec": rho * arcsec,
                          "body_alt": alt_b, "body_az": az_b, "kind": "near"}
        return None, None

    # -- sky track ---------------------------------------------------------
    def sky_track(self, jd0: float, jd1: float, step_s: float = 1.0,
                  progress=None) -> dict:
        n = max(2, int(math.ceil((jd1 - jd0) * 86400.0 / step_s)) + 1)
        jds = jd0 + np.arange(n) * (step_s / 86400.0)
        alts = np.empty(n)
        azs = np.empty(n)
        rngs = np.empty(n)
        sunlit = np.empty(n, dtype=bool)
        body_alt = np.empty(n)
        body_az = np.empty(n)
        step_report = max(1, n // 20)
        for i, jd in enumerate(jds):
            alts[i], azs[i], rngs[i] = self.altaz(jd)
            sunlit[i] = self._sunlit(jd)
            body_alt[i], body_az[i] = self._body_altaz(jd)
            if progress is not None and i % step_report == 0:
                try:
                    progress(i / n, '采样天空轨迹')
                except Exception:
                    pass
        return {"jd": jds, "alt": alts, "az": azs, "range_km": rngs,
                "sunlit": sunlit, "body_alt": body_alt, "body_az": body_az}
