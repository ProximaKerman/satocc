# -*- coding: utf-8 -*-
"""Regenerate maps / GeoJSON from a cached ``*_bands.pkl`` (no re-computation)."""
from __future__ import annotations

import argparse
import os
import pickle
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from satocc import output, plot, timebase, workflow  # noqa: E402


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pkl", required=True, help="path to a *_bands.pkl file")
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--formats", default="png,geojson,csv,kml")
    args = parser.parse_args()

    with open(args.pkl, "rb") as fh:
        payload = pickle.load(fh)
    bands, meta, sun_track = payload["bands"], payload["meta"], payload.get("sun_track")
    ts, _ = timebase.make_timescale(args.data_dir)
    formats = {f.strip() for f in args.formats.split(",") if f.strip()}
    prefix = args.pkl[:-len("_bands.pkl")] if args.pkl.endswith("_bands.pkl") else args.pkl + "_replot"
    print(f"loaded {len(bands)} bands from {args.pkl}")

    if "geojson" in formats:
        print(" ", output.write_geojson(bands, ts, prefix + ".geojson", meta=meta))
    if "csv" in formats:
        print(" ", output.write_csv(bands, ts, prefix + ".csv"))
    if "kml" in formats:
        print(" ", output.write_kml(bands, ts, prefix + ".kml", meta=meta))
    if "png" in formats and bands:
        meta = dict(meta)
        if not meta.get("window_start_jd") and bands:
            meta["window_start_jd"] = float(bands[0].t_start)
            meta["window_end_jd"] = float(bands[-1].t_end)
        title, lines, footnote = workflow.overview_texts(bands, ts, meta)
        print(" ", plot.plot_overview(bands, ts, prefix + "_map.png", args.data_dir,
                                      meta=meta, title=title, subtitle_lines=lines,
                                      footnote=footnote))
        best = max(bands, key=lambda b: (sum(1 for s in b.samples
                                             if s.body_alt > 10 and s.sun_alt < -6),
                                         b.samples[0].body_alt))
        print(" ", plot.plot_band(best, ts, prefix + "_best_band.png", args.data_dir,
                                  meta=meta))
        print(" ", plot.plot_band_profile(best, ts, prefix + "_best_band_profile.png",
                                          meta=meta))


if __name__ == "__main__":
    main()
