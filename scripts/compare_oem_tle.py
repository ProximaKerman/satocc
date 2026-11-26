# -*- coding: utf-8 -*-
"""Compare two ``satocc band`` results (e.g. official-OEM vs TLE) band by band.

Usage::

    python scripts/compare_oem_tle.py out/css_moon out/css_moon_oem

Each directory must contain ``*_bands.pkl`` (written by ``satocc band``).  Bands
are paired by their start time; the script reports the timing offset, the
distance between the two "best point" locations, and the band-width difference.
"""
from __future__ import annotations

import glob
import math
import os
import pickle
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)


def _load(directory: str):
    paths = sorted(glob.glob(os.path.join(directory, "*_bands.pkl")))
    if not paths:
        raise SystemExit(f"no *_bands.pkl in {directory}")
    with open(paths[0], "rb") as fh:
        payload = pickle.load(fh)
    return payload["bands"], payload["meta"], os.path.basename(paths[0])


def _great_circle_km(lat1, lon1, lat2, lon2):
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = p2 - p1
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * 6371.0 * math.asin(min(1.0, math.sqrt(a)))


def _band_metrics(band, ts):
    summary = band.summary(ts)
    return {
        "start": summary["start_utc"],
        "best_lat": summary["best_point_lat"],
        "best_lon": summary["best_point_lon"],
        "best_utc": summary["best_point_utc"],
        "width": summary["width_median_km"],
        "length": summary["length_km"],
        "n": len(band.samples),
    }


def main(argv):
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dir_a", help="reference result directory (e.g. TLE run)")
    parser.add_argument("dir_b", help="comparison result directory (e.g. OEM run)")
    parser.add_argument("--json", default=None, help="write the statistics to this JSON")
    args = parser.parse_args(argv)
    bands_a, meta_a, name_a = _load(args.dir_a)
    bands_b, meta_b, name_b = _load(args.dir_b)
    import satocc.workflow as workflow

    ts, _eph, _p = workflow.open_core(os.path.join(ROOT, "data"))
    ma = [_band_metrics(b, ts) for b in bands_a]
    mb = [_band_metrics(b, ts) for b in bands_b]
    # pair every band of B with the nearest band of A (by start time)
    print(f"A = {name_a}  source={meta_a.get('source')}  {len(ma)} bands")
    print(f"B = {name_b}  source={meta_b.get('source')}  {len(mb)} bands")
    print()
    print("  B index  start (UTC)          matched A  Δstart(s)  Δbest(km)  Δwidth(m)  Δlength(km)")
    offsets, dists, widths, lengths, used = [], [], [], [], []
    for j, b in enumerate(mb):
        # nearest A by start time (strings compare fine: ISO-8601 UTC)
        k = min(range(len(ma)), key=lambda i: abs(_seconds_between(ma[i]["start"], b["start"])))
        da = _seconds_between(ma[k]["start"], b["start"])
        dist = _great_circle_km(ma[k]["best_lat"], ma[k]["best_lon"], b["best_lat"],
                                b["best_lon"])
        dw = (b["width"] - ma[k]["width"]) * 1000.0
        dl = b["length"] - ma[k]["length"]
        note = ""
        if abs(da) > 60.0:  # window-edge truncation: the band is cut by the window
            note = "  (窗口截断，不计入统计)"
        else:
            offsets.append(da)
            dists.append(dist)
            widths.append(dw)
            lengths.append(dl)
            used.append(j)
        print(f"  {j:7d}  {b['start']}  {k:9d}  {da:+8.2f}  {dist:9.2f}  {dw:+9.1f}  "
              f"{dl:+9.1f}{note}")
    print()

    def _stats(values):
        arr = np.asarray(values, dtype=float)
        return {"median": float(np.median(arr)),
                "p95_abs": float(np.percentile(np.abs(arr), 95)),
                "max_abs": float(np.max(np.abs(arr))),
                "count": int(len(arr))}

    stats = {
        "dir_a": os.path.abspath(args.dir_a),
        "dir_b": os.path.abspath(args.dir_b),
        "source_a": meta_a.get("source"),
        "source_b": meta_b.get("source"),
        "bands_a": len(ma),
        "bands_b": len(mb),
        "pairs_used": len(used),
        "delta_start_s": _stats(offsets),
        "delta_best_km": _stats(dists),
        "delta_width_m": _stats(widths),
        "delta_length_km": _stats(lengths),
    }
    print(f"Δstart   median {stats['delta_start_s']['median']:+.2f} s   "
          f"max |Δ| {stats['delta_start_s']['max_abs']:.2f} s")
    print(f"Δbest    median {stats['delta_best_km']['median']:.2f} km   "
          f"max {stats['delta_best_km']['max_abs']:.2f} km")
    print(f"Δwidth   median {stats['delta_width_m']['median']:+.1f} m   "
          f"max |Δ| {stats['delta_width_m']['max_abs']:.1f} m")
    print(f"Δlength  median {stats['delta_length_km']['median']:+.1f} km  "
          f"max |Δ| {stats['delta_length_km']['max_abs']:.1f} km")
    if args.json:
        import json as _json

        os.makedirs(os.path.dirname(os.path.abspath(args.json)) or ".", exist_ok=True)
        with open(args.json, "w", encoding="utf-8") as fh:
            _json.dump(stats, fh, indent=2, ensure_ascii=False)
        print("wrote", args.json)
    return 0


def _seconds_between(a: str, b: str) -> float:
    """Seconds from ISO 'YYYY-MM-DDTHH:MM:SSZ' string ``a`` to ``b``."""
    import datetime as dt

    def parse(text):
        return dt.datetime.strptime(text, "%Y-%m-%dT%H:%M:%SZ")

    return (parse(b) - parse(a)).total_seconds()


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
