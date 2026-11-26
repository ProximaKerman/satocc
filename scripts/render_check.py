# -*- coding: utf-8 -*-
"""Render the panorama / polar / band-zoom figures straight through the library.

Useful when iterating on figure layout: it skips the CLI (so it is unaffected by
in-flight CLI edits) and writes a fixed set of checks into ``out/_check/render``.

    python scripts/render_check.py [band|bj|transit|sun|all]

``band`` renders the best-band close-up/profile from the cached ``*_bands.pkl``;
the others build a dataset for one site (Beijing day/night passes, the Arabian
Sea occultation, the Pacific solar transit) and render both the panorama and the
circular alt-az chart.
"""
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import numpy as np  # noqa: E402

from satocc import panorama, plot, skybackground, terrain, workflow  # noqa: E402
from satocc import passes as passes_mod  # noqa: E402

OUT = os.path.join(ROOT, "out", "_check", "render")
os.makedirs(OUT, exist_ok=True)

DATA = os.path.join(ROOT, "data")
CACHE = os.path.join(DATA, "tle_cache")


def build(site_lat, site_lon, site_name, body="moon", tz=8.0, day="2026-11-25",
          terrain_on=True):
    ts, eph, ephem_path = workflow.open_core(DATA)
    record = workflow.resolve_record(norad="25544", cache_dir=CACHE)
    import datetime as dt
    d = dt.date.fromisoformat(day)
    start = dt.datetime(d.year, d.month, d.day, tzinfo=dt.timezone.utc) - dt.timedelta(hours=tz)
    t0 = ts.utc(start.year, start.month, start.day, start.hour, start.minute, start.second)
    end = start + dt.timedelta(days=1)
    t1 = ts.utc(end.year, end.month, end.day, end.hour, end.minute, end.second)
    jd0, jd1 = float(t0.tt), float(t1.tt)
    ds = workflow.build_dataset(ts, eph, record, body, jd0, jd1, ephem_path=ephem_path,
                               data_dir=DATA, track_step=1.0, sat_radius_m=25.0)
    site = passes_mod.Site(site_lat, site_lon, 0.0, name=site_name)
    horizon = None
    if terrain_on:
        dem = terrain.DemTiles(cache_dir=os.path.join(DATA, "dem"))
        horizon = terrain.terrain_horizon(site.lat, site.lon, elevation_m=None,
                                          radius_km=30.0, az_step_deg=1.0, dem=dem)
        if horizon.get("ground_m"):
            site.elev_m = float(horizon["ground_m"])
    predictor = passes_mod.PassPredictor(
        ts, ds.sat_track, ds.body_track, ds.body_name, ds.body_radius_km,
        sat_radius_km=0.025, site=site, sun_track=ds.sun_track)
    pass_list = predictor.passes(jd0, jd1, min_alt=10.0, step_s=5.0)
    return dict(ts=ts, eph=eph, ds=ds, site=site, horizon=horizon,
                predictor=predictor, pass_list=pass_list, tz=tz, jd=(jd0, jd1))


def render_pano(ctx, idx, tag, figure="both", stars=True):
    ts, eph, ds, site = ctx["ts"], ctx["eph"], ctx["ds"], ctx["site"]
    horizon, predictor, tz = ctx["horizon"], ctx["predictor"], ctx["tz"]
    pr = ctx["pass_list"][idx]
    rise0, set0 = predictor.horizon_crossings(pr)
    track = predictor.sky_track(rise0, set0, step_s=1.0)
    track["color"] = plot.SKY_PALETTE[0]
    detail = predictor.transit_detail(pr.transit) if pr.transit else None
    star_data = None
    if stars:
        try:
            star_data = skybackground.load_bright_stars(DATA)
        except Exception as exc:
            print("  stars unavailable:", exc)
    out = []
    if figure in ("both", "panorama"):
        path = os.path.join(OUT, f"pano_{tag}.png")
        t = time.time()
        panorama.plot_sky_panorama(ts, eph, site, ds, [pr], [track], 0, horizon, path,
                                   tz_hours=tz, data_dir=DATA, transit_detail=detail,
                                   stars=star_data, star_eph=eph)
        out.append((path, time.time() - t))
        if detail is not None:
            path = os.path.join(OUT, f"zoom_{tag}.png")
            t = time.time()
            panorama.plot_occultation_zoom(ts, eph, site, ds, detail, horizon, path,
                                           tz_hours=tz, data_dir=DATA,
                                           sun_alt=pr.sun_alt)
            out.append((path, time.time() - t))
    if figure in ("both", "polar"):
        path = os.path.join(OUT, f"polar_{tag}.png")
        t = time.time()
        title = (f"{ds.sat_name} 天空轨迹 · {workflow.site_label(site)}\n"
                 f"{workflow.local_datetime(ts, pr.rise_jd, tz):%Y-%m-%d}（{plot.tz_label(tz)}）")
        plot.plot_sky_chart(ts, site, "太阳" if ds.body_name == "sun" else "月球",
                            [track], path, horizon=horizon, passes=[pr], tz_hours=tz,
                            satellite=ds.sat_name, title=title, highlight=0,
                            sun_alt=pr.sun_alt, min_alt=10.0, pass_numbers=[1],
                            stars=star_data, star_eph=eph, star_jd=pr.culm_jd)
        out.append((path, time.time() - t))
    return out


def render_pano_all(ctx, tag):
    """Multi-pass polar chart in the GUI 'all passes' style."""
    ts, eph, ds, site = ctx["ts"], ctx["eph"], ctx["ds"], ctx["site"]
    horizon, predictor, tz = ctx["horizon"], ctx["predictor"], ctx["tz"]
    tracks, passes = [], []
    for pr in ctx["pass_list"][:6]:
        rise0, set0 = predictor.horizon_crossings(pr)
        tr = predictor.sky_track(rise0, set0, step_s=1.0)
        tracks.append(tr)
        passes.append(pr)
    for k, tr in enumerate(tracks):
        tr["color"] = plot.SKY_PALETTE[k % len(plot.SKY_PALETTE)]
    path = os.path.join(OUT, f"polar_all_{tag}.png")
    plot.plot_sky_chart(ts, site, "月球", tracks, path, horizon=horizon, passes=passes,
                        tz_hours=tz, satellite=ds.sat_name,
                        title=f"{ds.sat_name} 天空轨迹 · {workflow.site_label(site)}（全部过境）",
                        highlight=None, sun_alt=passes[0].sun_alt, min_alt=10.0,
                        pass_numbers=list(range(1, len(passes) + 1)),
                        stars=ctx.get("stars"), star_eph=eph,
                        star_jd=passes[0].culm_jd)
    return [(path, 0.0)]


def check_band_zoom():
    """Re-render the best-band close-up from the cached pickle."""
    import glob
    import pickle
    pkl = sorted(glob.glob(os.path.join(ROOT, "out", "iss_moon", "*_bands.pkl")))[0]
    with open(pkl, "rb") as fh:
        payload = pickle.load(fh)
    bands, meta = payload["bands"], payload["meta"]
    ts = workflow.open_core(DATA)[0]
    best = max(bands, key=lambda b: (sum(1 for s in b.samples
                                         if s.sun_alt < -6 and s.body_alt > 10
                                         and s.body_illum > 0.3), b.samples[0].body_alt))
    t = time.time()
    p1 = plot.plot_band(best, ts, os.path.join(OUT, "band_zoom.png"), DATA, meta=meta)
    p2 = plot.plot_band_profile(best, ts, os.path.join(OUT, "band_profile.png"), meta=meta)
    return [(p1, time.time() - t), (p2, 0.0)]


def main():
    which = sys.argv[1] if len(sys.argv) > 1 else "all"
    print("building datasets …")
    if "band" in which:
        for path, seconds in check_band_zoom():
            print(f"  {path}  ({seconds:.1f}s)")
    if which in ("all", "bj"):
        ctx = build(39.9042, 116.4074, "", terrain_on=True)
        print(f"  Beijing: {len(ctx['pass_list'])} passes")
        for idx, tag in ((0, "bj_day"), (3, "bj_night")):
            for path, seconds in render_pano(ctx, idx, tag):
                print(f"  {path}  ({seconds:.1f}s)")
        for path, _ in render_pano_all(ctx, "bj"):
            print(f"  {path}")
    if which in ("all", "transit"):
        ctx = build(8.798, 74.402, "阿拉伯海", terrain_on=True)
        print(f"  Arab Sea: {len(ctx['pass_list'])} passes")
        for path, seconds in render_pano(ctx, 0, "transit"):
            print(f"  {path}  ({seconds:.1f}s)")
    if which in ("all", "sun"):
        ctx = build(-5.431, -90.977, "太平洋", body="sun", terrain_on=True)
        print(f"  Pacific sun: {len(ctx['pass_list'])} passes")
        for path, seconds in render_pano(ctx, 0, "sun"):
            print(f"  {path}  ({seconds:.1f}s)")


if __name__ == "__main__":
    main()
