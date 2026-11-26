# -*- coding: utf-8 -*-
"""Independent check of the computed band against fully *apparent* directions.

For a sample of band points this script reconstructs the band-edge point with
the WGS84 geodesic and then computes

  * the Moon's apparent direction with Skyfield (light time + aberration +
    deflection, i.e. exactly what an observer would point at), and
  * the ISS apparent direction from its retarded geometric position plus
    first-order aberration with the observer's full inertial velocity,

and compares their separation with ``rho_moon + rho_satellite``.

Writes a JSON report and prints a summary.
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from satocc import geom, timebase, tle  # noqa: E402

C = geom.C_KM_S


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--samples", required=True)
    parser.add_argument("--tle", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--per-band", type=int, default=6)
    parser.add_argument("--sat-radius-m", type=float, default=25.0)
    args = parser.parse_args()

    ts, loader = timebase.make_timescale(args.data_dir)
    eph = timebase.load_ephemeris(timebase.find_ephemeris(None, args.data_dir), loader)
    earth, moon = eph["earth"], eph["moon"]
    lines = [ln.strip() for ln in open(args.tle, encoding="utf-8").read().splitlines() if ln.strip()]
    sat = None
    from skyfield.api import EarthSatellite

    line1 = next(ln for ln in lines if ln.startswith("1 "))
    line2 = next(ln for ln in lines if ln.startswith("2 "))
    sat = EarthSatellite(line1, line2, "SAT", ts)
    from skyfield.api import wgs84

    geod = geom.Geodesic()
    rows = list(csv.DictReader(open(args.samples, encoding="utf-8")))
    picked = []
    for band_id in sorted({r["band"] for r in rows}, key=int):
        band_rows = [r for r in rows if r["band"] == band_id]
        idx = np.linspace(0, len(band_rows) - 1, args.per_band).astype(int)
        picked.extend(band_rows[i] for i in idx)

    def apparent(utc, lat, lon):
        t = ts.utc(utc.year, utc.month, utc.day, utc.hour, utc.minute,
                   utc.second + utc.microsecond / 1e6)
        topo = wgs84.latlon(lat, lon, elevation_m=0.0)
        pos = topo.at(t)
        o = pos.position.km
        v_obs = pos.velocity.km_per_s
        app = (earth + topo).at(t).observe(moon).apparent()
        ra, dec, dist = app.radec()
        u_m = np.array([np.cos(dec.radians) * np.cos(ra.radians),
                        np.cos(dec.radians) * np.sin(ra.radians), np.sin(dec.radians)])
        s0 = sat.at(t).position.km
        tau = np.linalg.norm(s0 - o) / C
        s_ret = sat.at(t - tau / 86400.0).position.km
        u_s = (s_ret - o) / np.linalg.norm(s_ret - o)
        beta = v_obs / C
        u_s = u_s + beta - u_s * np.dot(u_s, beta)
        u_s /= np.linalg.norm(u_s)
        rho_m = np.arcsin(geom.MOON_RADIUS_KM / dist.km)
        rho_s = np.arcsin(args.sat_radius_m / 1000.0 / np.linalg.norm(s_ret - o))
        return np.degrees(geom.separation(u_m, u_s)) * 3600.0, np.degrees(rho_m + rho_s) * 3600.0

    centre_res, edge_res, edge_dist = [], [], []
    for row in picked:
        utc = dt.datetime.strptime(row["utc"], "%Y-%m-%dT%H:%M:%SZ")
        lat, lon = float(row["lat_deg"]), float(row["lon_deg"])
        half = float(row["half_width_km"])
        az = (float(row["az_path_deg"]) + 90.0) % 360.0
        sep_c, _ = apparent(utc, lat, lon)
        centre_res.append(sep_c)
        lat_e, lon_e = geod.forward(lat, lon, az, half)
        sep_e, rho_e = apparent(utc, lat_e, lon_e)
        edge_res.append(sep_e - rho_e)
        edge_dist.append(float(row["sat_dist_km"]))

    centre_res = np.array(centre_res)
    edge_res = np.array(edge_res)
    payload = {
        "samples": len(picked),
        "centre_separation_arcsec": {
            "mean": float(centre_res.mean()),
            "median": float(np.median(centre_res)),
            "max_abs": float(np.max(np.abs(centre_res))),
        },
        "edge_residual_arcsec": {
            "mean": float(edge_res.mean()),
            "median": float(np.median(edge_res)),
            "max_abs": float(np.max(np.abs(edge_res))),
        },
        "edge_distance_km": {"min": float(np.min(edge_dist)),
                             "max": float(np.max(edge_dist))},
        "edge_meter_equivalent_max": float(np.max(np.abs(edge_res)) / 3600.0
                                           * np.pi / 180.0 * np.min(edge_dist) * 1000.0),
    }
    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
