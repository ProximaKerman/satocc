# -*- coding: utf-8 -*-
"""Command line interface: ``python -m satocc <command>``."""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import sys
from typing import List, Optional

import numpy as np

from . import (__version__, coords, orbit, output, passes as passes_mod, terrain, timebase,
               tle, workflow)


# ---------------------------------------------------------------------------
# window helpers
# ---------------------------------------------------------------------------

def parse_instant(text: str) -> dt.datetime:
    """Parse an ISO-8601 instant; naive values are interpreted as UTC."""
    value = text.strip().replace(" ", "T")
    parsed = dt.datetime.fromisoformat(value)
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=dt.timezone.utc)
    return parsed.astimezone(dt.timezone.utc)


# --- argparse value types (they turn bad input into a readable CLI error) ----

def _day_arg(text: str) -> str:
    try:
        dt.date.fromisoformat(text.strip())
    except ValueError:
        raise argparse.ArgumentTypeError(
            f"invalid date {text!r}; expected YYYY-MM-DD (e.g. 2026-11-25)") from None
    return text.strip()


def _instant_arg(text: str) -> str:
    try:
        parse_instant(text)
    except ValueError:
        raise argparse.ArgumentTypeError(
            f"invalid instant {text!r}; expected ISO-8601 like 2026-11-25T16:00:00Z"
        ) from None
    return text


def _latitude_arg(text: str) -> float:
    """Decimal degrees or DMS like 39°54′15.1″N (see satocc.coords)."""
    try:
        return coords.parse_lat(text)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from None


def _longitude_arg(text: str) -> float:
    try:
        return coords.parse_lon(text)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from None


def _positive_float_arg(text: str) -> float:
    try:
        value = float(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"invalid number {text!r}") from None
    if not value > 0.0:
        raise argparse.ArgumentTypeError(f"must be > 0, got {value}")
    return value


_FORMATS = ("geojson", "csv", "kml", "json", "png")


def _cli_progress(tag: str = "", verbose: bool = False):
    """Progress reporter for the long-running scans: one line per 10 % on stderr."""
    state = {"pct": -1}

    def report(fraction, message=None):
        try:
            frac = max(0.0, min(1.0, float(fraction)))
        except (TypeError, ValueError):
            return
        pct = int(round(frac * 100.0))
        if pct >= 100:
            if state["pct"] < 100:
                state["pct"] = 100
                print(f"[{tag}] 完成", file=sys.stderr, flush=True)
            return
        if state["pct"] >= 0 and pct // 10 <= state["pct"] // 10:
            return
        state["pct"] = pct
        extra = f"  {message}" if message else ""
        print(f"[{tag}] {pct:3d}%{extra}", file=sys.stderr, flush=True)

    return report


def _formats_arg(text: str) -> list[str]:
    tokens = [t.strip().lower() for t in str(text).split(",") if t.strip()]
    unknown = [t for t in tokens if t not in _FORMATS]
    if unknown or not tokens:
        raise argparse.ArgumentTypeError(
            f"unknown format(s) {', '.join(unknown) or '(empty)'}; "
            f"choose from {', '.join(_FORMATS)}")
    return tokens


def window_from_args(ts, args):
    if getattr(args, "day", None):
        day = dt.date.fromisoformat(args.day)
        offset = dt.timedelta(hours=float(getattr(args, "utc_offset", 0.0) or 0.0))
        start = dt.datetime(day.year, day.month, day.day, tzinfo=dt.timezone.utc) - offset
        end = start + dt.timedelta(days=1)
    else:
        start = parse_instant(args.start)
        end = parse_instant(args.end)
    t0 = ts.utc(start.year, start.month, start.day, start.hour, start.minute,
                start.second + start.microsecond / 1e6)
    t1 = ts.utc(end.year, end.month, end.day, end.hour, end.minute,
                end.second + end.microsecond / 1e6)
    if t1.tt <= t0.tt:
        raise SystemExit("window end must be after start")
    return float(t0.tt), float(t1.tt), start, end


# ---------------------------------------------------------------------------
# common setup
# ---------------------------------------------------------------------------

def load_core(args):
    verbose = getattr(args, "verbose", False)
    ts, loader = timebase.make_timescale(getattr(args, "data_dir", None), verbose=verbose)
    ephem_path = timebase.find_ephemeris(getattr(args, "ephem", None),
                                         getattr(args, "data_dir", None))
    eph = timebase.load_ephemeris(ephem_path, loader)
    if verbose:
        print(f"[core] ephemeris: {ephem_path}")
        now = ts.now()
        print(f"[core] TT-UT1 = {now.tt - now.ut1:.3f} s")
    return ts, eph, ephem_path


def resolve_tle_records(args) -> List[dict]:
    records: List[dict] = []
    if getattr(args, "tle_file", None):
        with open(args.tle_file, encoding="utf-8") as fh:
            records.extend(tle.parse_tle_text(fh.read()))
        for rec in records:
            rec.setdefault("source", "local file")
        return records
    if getattr(args, "norad", None):
        for catnr in [c.strip() for c in str(args.norad).split(",") if c.strip()]:
            records.extend(tle.fetch_tle(catnr=catnr, cache_dir=args.cache_dir,
                                         max_age_h=args.max_age_h, force=args.refresh))
        return records
    if getattr(args, "intdes", None):
        records.extend(tle.fetch_tle(intdes=args.intdes, cache_dir=args.cache_dir,
                                     max_age_h=args.max_age_h, force=args.refresh))
        return records
    if getattr(args, "group", None):
        records.extend(tle.fetch_tle(group=args.group, cache_dir=args.cache_dir,
                                     max_age_h=args.max_age_h, force=args.refresh))
        return records
    raise SystemExit("one of --norad/--intdes/--group/--tle-file is required")


def build_engine(args, ts, eph, record, jd_start, jd_end, body_name="moon"):
    dataset = workflow.build_dataset(
        ts, eph, record, body_name, jd_start, jd_end,
        ephem_path=getattr(args, "ephem_path", "") or "",
        data_dir=getattr(args, "data_dir", None),
        track_step=getattr(args, "track_step", 1.0),
        sat_radius_m=getattr(args, "sat_radius_m", 25.0),
        oem=getattr(args, "oem", None),
        verbose=getattr(args, "verbose", False))
    meta = dict(dataset.meta)
    meta.update({
        "window_start_jd": float(jd_start),
        "window_end_jd": float(jd_end),
        "utc_offset_hours": float(getattr(args, "utc_offset", 0.0) or 0.0),
    })
    return dataset.engine, meta, dataset.sat_track


def clip_to_track(ts, track, jd0, jd1, start, end, record, tag: str = "band"):
    """Narrow ``[jd0, jd1]`` / ``[start, end]`` to the orbit track's coverage."""
    eff0, eff1, clipped = workflow.clip_window(track, jd0, jd1)
    if not clipped:
        return jd0, jd1, start, end
    new_start = ts.tt_jd(eff0).utc_datetime()
    new_end = ts.tt_jd(eff1).utc_datetime()
    lo = ts.tt_jd(float(track.jd_tt[0])).utc_datetime()
    hi = ts.tt_jd(float(track.jd_tt[-1])).utc_datetime()
    print(f"[{tag}] 注意：{record.get('name')} 的轨道数据只覆盖 "
          f"{lo:%Y-%m-%d %H:%M} .. {hi:%Y-%m-%d %H:%M} UTC，"
          f"时间窗已收窄为 {new_start:%Y-%m-%d %H:%M} .. {new_end:%Y-%m-%d %H:%M} UTC")
    return eff0, eff1, new_start, new_end


# ---------------------------------------------------------------------------
# timestamp / transit-event formatting
# ---------------------------------------------------------------------------

_TS_MS_FMT = "%Y-%m-%dT%H:%M:%S.%f"


def format_utc_ms(ts, jd: Optional[float]) -> str:
    """UTC timestamp with millisecond precision, e.g. ``2026-11-24T17:12:06.123Z``.

    ``Time.utc_strftime`` does not support ``%f`` (it swaps in the local
    timezone name), so go through ``utc_datetime()`` for the microseconds.
    """
    if jd is None:
        return ""
    return ts.tt_jd(float(jd)).utc_datetime().strftime(_TS_MS_FMT)[:-3] + "Z"


def format_local_ms(ts, jd: Optional[float], tz_hours: float) -> str:
    """The same instant in local time (``tz_hours`` east of UTC), millisecond precision."""
    if jd is None:
        return ""
    stamp = ts.tt_jd(float(jd)).utc_datetime() + dt.timedelta(hours=float(tz_hours))
    return stamp.strftime(_TS_MS_FMT)[:-3]


def transit_event_summary(ts, predictor, event: Optional[dict],
                          tz_hours: float) -> Optional[dict]:
    """JSON-safe scalar summary of one transit event (``None`` when there is none).

    ``PassPredictor.transit_detail`` returns the sampled geometry as numpy
    arrays; only the scalar timings / separations / angular rate are kept here.
    """
    if not event:
        return None
    detail = predictor.transit_detail(event)
    ingress = detail.get("jd_ingress")
    center = detail.get("jd_center")
    egress = detail.get("jd_egress")
    bracketed = ingress is not None and egress is not None
    return {
        "kind": event.get("kind", "transit"),
        "label": event.get("label", ""),
        "ingress_utc": format_utc_ms(ts, ingress),
        "center_utc": format_utc_ms(ts, center),
        "egress_utc": format_utc_ms(ts, egress),
        "ingress_local": format_local_ms(ts, ingress, tz_hours),
        "center_local": format_local_ms(ts, center, tz_hours),
        "egress_local": format_local_ms(ts, egress, tz_hours),
        "duration_s": round(float(detail.get("duration_s", 0.0)), 3) if bracketed else None,
        "min_sep_arcsec": round(float(detail.get("min_sep_arcmin", 0.0)) * 60.0, 3),
        "rate_arcmin_s": round(float(detail.get("rate_arcmin_s", 0.0)), 3),
        "body_radius_arcmin": round(float(detail.get("body_radius_arcmin", 0.0)), 3),
    }


_EVENT_COLUMNS = ("event_utc", "event_ingress_utc", "event_center_utc",
                  "event_egress_utc", "event_duration_s", "event_min_sep_arcsec",
                  "event_rate_arcmin_s")


def event_columns(summary: Optional[dict]) -> dict:
    """Flat CSV columns for one event summary (empty strings when there is none)."""
    if summary is None:
        return {key: "" for key in _EVENT_COLUMNS}
    duration = summary.get("duration_s")
    return {
        "event_utc": summary.get("center_utc", ""),
        "event_ingress_utc": summary.get("ingress_utc", ""),
        "event_center_utc": summary.get("center_utc", ""),
        "event_egress_utc": summary.get("egress_utc", ""),
        "event_duration_s": "" if duration is None else duration,
        "event_min_sep_arcsec": summary.get("min_sep_arcsec", ""),
        "event_rate_arcmin_s": summary.get("rate_arcmin_s", ""),
    }


def sky_jobs(args, pass_list) -> List[tuple]:
    """Decide which sky charts ``cmd_passes`` should draw.

    ``--select N`` takes priority over ``--sky``: when it is given, only that
    one pass is drawn and ``--sky`` (best/each/all) is ignored; the chart style
    still follows ``--figure``.  Each job is ``(indices, filename_suffix,
    highlight)``.
    """
    if not pass_list or args.sky == "none":
        return []
    if args.select is not None:
        idx = max(0, min(len(pass_list) - 1, args.select - 1))
        return [([idx], f"_sky_pass{idx + 1}.png", 0)]
    if args.sky == "best":
        idx = max(range(len(pass_list)),
                  key=lambda k: (pass_list[k].visible, pass_list[k].max_alt))
        return [([idx], "_sky_best.png", 0)]
    if args.sky == "each":
        return [([i], f"_sky_pass{i + 1}.png", 0)
                for i in range(min(len(pass_list), args.max_sky))]
    if args.sky == "all":
        return [(list(range(min(len(pass_list), 6))), "_sky_all.png", None)]
    return []


# ---------------------------------------------------------------------------
# commands
# ---------------------------------------------------------------------------

def cmd_fetch(args):
    if args.oem:
        source = str(args.oem).strip().lower()
        target = getattr(args, "oem_path", None)
        max_age = float(getattr(args, "oem_max_age_h", 24.0))
        if source in tle.OFFICIAL_OEMS:
            if target:  # explicit path
                if source == "iss":
                    meta = tle.fetch_iss_oem(target, max_age_h=max_age,
                                             force=args.refresh)
                else:
                    meta = tle.fetch_css_oem(target, max_age_h=max_age,
                                             force=args.refresh, verbose=args.verbose)
            else:
                data_dir = getattr(args, "data_dir", None) or os.path.abspath(
                    timebase.DEFAULT_DATA_DIR)
                meta = tle.fetch_official_oem(
                    source, data_dir=data_dir, max_age_h=max_age,
                    force=args.refresh, verbose=args.verbose)
        else:  # legacy spelling: ``fetch --oem PATH`` = download the ISS OEM there
            meta = tle.fetch_iss_oem(args.oem, max_age_h=max_age, force=args.refresh)
        print(json.dumps(meta, indent=2, ensure_ascii=False, default=str))
        return 0
    records = resolve_tle_records(args)
    for rec in records:
        print(f"{rec['name']:<28s} NORAD {rec['norad']:>6s}  epoch {rec['epoch_utc']}  "
              f"fetched {rec.get('fetched_at')}  source={rec.get('source')}")
        if args.show_lines:
            print(rec["line1"])
            print(rec["line2"])
    print(f"\n{len(records)} element set(s) available in the cache.")
    return 0


def cmd_band(args):
    ts, eph, ephem_path = load_core(args)
    args.ephem_path = ephem_path
    jd0, jd1, start, end = window_from_args(ts, args)
    if args.oem:
        records = [workflow.oem_record(args.oem)]
    else:
        records = resolve_tle_records(args)
    os.makedirs(args.out, exist_ok=True)
    for record in records:
        engine, meta, track = build_engine(args, ts, eph, record, jd0, jd1,
                                           body_name=args.body)
        jd0_eff, jd1_eff, start, end = clip_to_track(ts, track, jd0, jd1,
                                                     start, end, record, "band")
        meta.update({"window_utc": [start.strftime("%Y-%m-%dT%H:%M:%SZ"),
                                    end.strftime("%Y-%m-%dT%H:%M:%SZ")],
                     "window_start_jd": float(jd0_eff),
                     "window_end_jd": float(jd1_eff),
                     "step_s": args.step, "min_body_alt_deg": args.min_body_alt})
        label = workflow.sat_short_label(record)
        print(f"[band] {record.get('name')} / {args.body}: scanning "
              f"{start:%Y-%m-%d %H:%M} .. {end:%Y-%m-%d %H:%M} UTC")
        bands = engine.compute_bands(jd0_eff, jd1_eff, step_s=args.step,
                                     min_body_alt=args.min_body_alt,
                                     max_width_km=args.max_width,
                                     progress=_cli_progress("band", args.verbose))
        for b in bands:
            b.meta.update(meta)
        print(f"[band] {len(bands)} band(s) found")
        prefix = os.path.join(args.out, f"{label}_{args.body}_{start:%Y%m%dT%H%M}Z")
        meta.update({"satellite": record.get("name"), "body": args.body.capitalize(),
                     "title": f"{record.get('name')} {args.body}凌带 · 全球总览"})
        try:  # keep the computed bands so plots can be regenerated without re-running
            import pickle

            with open(prefix + "_bands.pkl", "wb") as fh:
                pickle.dump({"bands": bands, "meta": meta, "sun_track": engine.sun}, fh)
        except Exception as exc:  # pragma: no cover
            print(f"  (warning: could not cache bands: {exc})")
        produced = []
        if "geojson" in args.formats:
            produced.append(output.write_geojson(bands, ts, prefix + ".geojson", meta=meta))
        if "csv" in args.formats:
            produced.append(output.write_csv(bands, ts, prefix + ".csv"))
        if "kml" in args.formats:
            produced.append(output.write_kml(bands, ts, prefix + ".kml", meta=meta))
        summary = {"meta": meta, "bands": [b.summary(ts) for b in bands]}
        with open(prefix + "_summary.json", "w", encoding="utf-8") as fh:
            json.dump(summary, fh, indent=2, ensure_ascii=False)
        produced.append(prefix + "_summary.json")
        if "png" in args.formats and bands:
            from . import plot as plotmod

            meta_png = dict(meta)
            title, subtitle, footnote = workflow.overview_texts(bands, ts, meta_png)
            produced.append(plotmod.plot_overview(
                bands, ts, prefix + "_map.png", args.data_dir or timebase.DEFAULT_DATA_DIR,
                meta=meta_png, title=title, subtitle_lines=subtitle, footnote=footnote))
            best = max(bands, key=lambda b: (sum(1 for s in b.samples
                                                 if s.sun_alt < -6 and s.body_alt > 10
                                                 and s.body_illum > 0.3), b.samples[0].body_alt))
            produced.append(plotmod.plot_band(
                best, ts, prefix + "_best_band.png", args.data_dir or timebase.DEFAULT_DATA_DIR,
                meta=meta_png))
            produced.append(plotmod.plot_band_profile(
                best, ts, prefix + "_best_band_profile.png", meta=meta_png))
        print("\n  idx  start (UTC)           end (UTC)             length     width(med)  "
              "dark%  sunlit%  observable%  best point")
        for i, b in enumerate(bands):
            s = b.summary(ts)
            print(f"  {i:3d}  {s['start_utc']}  {s['end_utc']}  {s['length_km']:9.0f} km  "
                  f"{s['width_median_km']:8.2f} km  "
                  f"{s['dark_sample_fraction']*100:5.1f}  {s['sunlit_sample_fraction']*100:6.1f}  "
                  f"{s['observable_sample_fraction']*100:9.1f}%   "
                  f"{s['best_point_lat']:+7.2f},{s['best_point_lon']:+8.2f} "
                  f"@ {s['best_point_utc']}")
        if produced:
            print("\n  wrote:")
            for path in produced:
                print("   ", path)
    return 0


def cmd_local(args):
    """Transit (occultation) search for one site.

    The search runs on the pass structure instead of blindly stepping through
    the whole window: every pass above the horizon is scanned at 0.25 s (a
    satellite moves at most ~0.8 lunar radii in 0.25 s, so a transit can never
    be skipped) and the minimum is refined to 0.01 s.  A plain 1 s grid over
    the window would miss a 0.6 s transit whenever no grid point happens to
    fall inside it.
    """
    ts, eph, ephem_path = load_core(args)
    args.ephem_path = ephem_path
    jd0, jd1, start, end = window_from_args(ts, args)
    if args.oem:
        record = workflow.oem_record(args.oem)
    else:
        record = resolve_tle_records(args)[0]
    dataset = workflow.build_dataset(
        ts, eph, record, args.body, jd0, jd1, ephem_path=ephem_path,
        data_dir=args.data_dir, track_step=args.track_step,
        sat_radius_m=args.sat_radius_m, oem=args.oem, verbose=args.verbose)
    jd0, jd1, start, end = clip_to_track(ts, dataset.sat_track, jd0, jd1,
                                         start, end, record, "local")
    site = passes_mod.Site(args.lat, args.lon, name=f"{args.lat:+.4f},{args.lon:+.4f}")
    print(f"[local] {dataset.sat_name} at lat {args.lat:+.4f} lon {args.lon:+.4f}, "
          f"{start:%Y-%m-%d %H:%M} .. {end:%Y-%m-%d %H:%M} UTC, body={args.body}")
    predictor = passes_mod.PassPredictor(
        ts, dataset.sat_track, dataset.body_track, dataset.body_name,
        dataset.body_radius_km, sat_radius_km=args.sat_radius_m / 1000.0,
        site=site, sun_track=dataset.sun_track)
    pass_list = predictor.passes(jd0, jd1, min_alt=0.0, step_s=args.step,
                                 check_transits=True)
    events = [(i, pr) for i, pr in enumerate(pass_list) if pr.transit]
    nearest = None
    for i, pr in enumerate(pass_list):
        event = pr.transit or pr.near_miss
        if event and (nearest is None or event["gap_arcsec"] < nearest[1]["gap_arcsec"]):
            nearest = (pr, event)
    print(f"  {len(pass_list)} pass(es) above the horizon, "
          f"{len(events)} with a transit of the {('moon' if args.body == 'moon' else 'sun')}")
    if not events:
        if nearest is not None:
            pr, event = nearest
            print(f"  no transit; closest approach {event['label']} "
                  f"{format_utc_ms(ts, event['jd'])} UTC，最小间隙 "
                  f"{event['gap_arcsec']:.0f} 角秒（天体高度 {event['body_alt']:.1f}°）")
        else:
            print("  no transit; no pass brought the satellite within 0.2° of the body "
                  "centre (the body may also have been below the horizon)")
        return 0
    for index, pr in events:
        event = pr.transit
        detail = predictor.transit_detail(event)
        print(f"  #{index + 1}  {format_utc_ms(ts, detail['jd_center'])} UTC  "
              f"min gap {event['gap_arcsec']:6.1f} arcsec (negative = transit)")
        print(f"      入凌 {format_utc_ms(ts, detail['jd_ingress']) if detail['jd_ingress'] else '—'}"
              f"   凌越中心 {format_utc_ms(ts, detail['jd_center'])}"
              f"   出凌 {format_utc_ms(ts, detail['jd_egress']) if detail['jd_egress'] else '—'}"
              f"   持续 {detail['duration_s']:.3f} s")
        sample = dataset.engine.sample(float(detail["jd_center"]), step_s=0.5)
        if sample is not None:
            print(f"      body alt {sample.body_alt:5.1f} deg az {sample.body_az:5.1f} deg, "
                  f"sun alt {sample.sun_alt:5.1f} deg, "
                  f"ISS sunlit={sample.sat_sunlit}, "
                  f"band width {2 * sample.half_width_km:.2f} km, "
                  f"卫星角速度 {detail['rate_arcmin_s']:.1f}′/s")
    return 0


def cmd_passes(args):
    """Ordinary passes for one site + sky charts (with terrain horizon)."""
    ts, eph, ephem_path = load_core(args)
    args.ephem_path = ephem_path
    jd0, jd1, start, end = window_from_args(ts, args)
    if args.oem:
        record = workflow.oem_record(args.oem)
    else:
        record = resolve_tle_records(args)[0]
    dataset = workflow.build_dataset(
        ts, eph, record, args.body, jd0, jd1, ephem_path=ephem_path,
        data_dir=args.data_dir, track_step=args.track_step,
        sat_radius_m=args.sat_radius_m, oem=args.oem, verbose=args.verbose)
    jd0, jd1, start, end = clip_to_track(ts, dataset.sat_track, jd0, jd1,
                                         start, end, record, "passes")
    site = passes_mod.Site(args.lat, args.lon,
                           args.elev if args.elev is not None else 0.0,
                           name=args.site_name or f"{args.lat:+.4f},{args.lon:+.4f}")
    tz_hours = args.tz if args.tz is not None else args.utc_offset

    horizon = None
    dem = None
    if args.terrain:
        dem = terrain.make_dem(getattr(args, "dem_source", "skadi"),
                               data_dir=args.data_dir or "data",
                               zoom=int(getattr(args, "dem_zoom", 13) or 13),
                               verbose=args.verbose)
        try:
            print(f"[terrain] DEM：{dem.describe()}；计算地形遮挡 …")
        except Exception:
            print("[terrain] 计算地形遮挡 …")
        horizon = terrain.terrain_horizon(site.lat, site.lon,
                                          elevation_m=args.elev,
                                          radius_km=args.dem_radius,
                                          az_step_deg=1.0,
                                          step_m=float(getattr(args, "dem_step_m", 45.0)),
                                          dem=dem)
        if horizon["ground_m"] and args.elev is None:
            site.elev_m = horizon["ground_m"]
        print(f"[terrain] 地面高程 {horizon['ground_m']:.0f} m，"
              f"遮挡最大 {horizon['horizon_max']:.1f}°（中位 {horizon['horizon_median']:.1f}°）")

    predictor = passes_mod.PassPredictor(
        ts, dataset.sat_track, dataset.body_track, dataset.body_name,
        dataset.body_radius_km, sat_radius_km=args.sat_radius_m / 1000.0,
        site=site, sun_track=dataset.sun_track)
    print(f"[passes] {dataset.sat_name}，站点 {workflow.site_label(site)}，"
          f"{start:%Y-%m-%d %H:%M} – {end:%Y-%m-%d %H:%M} UTC，扫描中 …")
    pass_list = predictor.passes(jd0, jd1, min_alt=args.min_alt, step_s=args.scan_step,
                                 progress=_cli_progress("passes", args.verbose))

    def horizon_alt(az_deg: float) -> float:
        if horizon is None:
            return -1.0
        hz_az = np.asarray(horizon["az"], dtype=float)
        hz_alt = np.asarray(horizon["alt"], dtype=float)
        return float(np.interp(az_deg, np.append(hz_az, 360.0), np.append(hz_alt, hz_alt[0])))

    def blocked(jd: float) -> bool:
        if horizon is None:
            return False
        alt, az, _ = predictor.altaz(jd)
        return alt < horizon_alt(az)

    header = ("  #  升起(本地)  最高(本地)  落下(本地)  最大高度  方位   距离km  "
              "可见  事件")
    print("\n" + header)
    rows = []
    for i, pr in enumerate(pass_list):
        alt, az, _ = predictor.altaz(pr.culm_jd)
        row = pr.row(ts, tz_hours)
        row["index"] = i + 1
        row["terrain_blocked_culm"] = blocked(pr.culm_jd)
        event = pr.transit or pr.near_miss
        row["event_terrain_blocked"] = blocked(event["jd"]) if event else False
        summary = transit_event_summary(ts, predictor, pr.transit, tz_hours)
        row["event_detail"] = summary
        row.update(event_columns(summary))
        rows.append(row)
        event_label = row.get("event") or "—"
        if event and row.get("event_terrain_blocked"):
            event_label += "（地形遮挡）"
        print(f"  {i + 1:2d}  {row['rise_local']}    {row['culm_local']}    "
              f"{row['set_local']}   {pr.max_alt:5.1f}°  {pr.culm_az:5.1f}°  "
              f"{pr.min_range_km:6.0f}  {'是' if pr.visible else '否':2s}   {event_label}")
    if not pass_list:
        print("  （该时间窗口内没有高于设定高度角的过境）")

    os.makedirs(args.out, exist_ok=True)
    prefix = os.path.join(args.out, f"passes_{args.lat:+.3f}_{args.lon:+.3f}"
                                    f"_{start:%Y%m%dT%H%M}Z")
    with open(prefix + ".json", "w", encoding="utf-8") as fh:
        json.dump({"meta": {**dataset.meta, "site": {"lat": site.lat, "lon": site.lon,
                                                     "elev_m": site.elev_m, "name": site.name},
                            "window_utc": [start.strftime("%Y-%m-%dT%H:%M:%SZ"),
                                           end.strftime("%Y-%m-%dT%H:%M:%SZ")],
                            "tz_hours": tz_hours,
                            "terrain": {k: horizon[k] for k in ("ground_m", "horizon_max",
                                                               "horizon_median", "radius_km")}
                            if horizon else None},
                   "passes": rows}, fh, indent=2, ensure_ascii=False, default=str)
    with open(prefix + ".csv", "w", encoding="utf-8", newline="") as fh:
        import csv as _csv

        # the header comes from the first row; ``event_detail`` is a nested dict
        # and therefore JSON-only (its scalars are already flattened above)
        fieldnames = [key for key in rows[0] if key != "event_detail"] if rows else []
        if fieldnames:
            writer = _csv.DictWriter(fh, fieldnames=fieldnames, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(rows)

    produced = [prefix + ".json", prefix + ".csv"]
    if args.sky != "none" and pass_list:
        from . import panorama as panomod
        from . import plot as plotmod

        stars = None
        try:
            from . import skybackground

            stars = skybackground.load_bright_stars(args.data_dir, verbose=args.verbose)
        except Exception as exc:  # pragma: no cover - optional asset
            print(f"[stars] 星表不可用：{exc}")

        def build_track(idx):
            pr = pass_list[idx]
            rise0, set0 = predictor.horizon_crossings(pr)
            tr = predictor.sky_track(rise0, set0, step_s=args.sky_step)
            tr["color"] = plotmod.SKY_PALETTE[0]
            return tr

        def sky_for(indices, filename, highlight=None):
            tracks_data = []
            selected_passes = []
            for k, idx in enumerate(indices):
                pr = pass_list[idx]
                # sample horizon -> horizon so the chart track ends on the ring
                tr = build_track(idx)
                tr["color"] = plotmod.SKY_PALETTE[k % len(plotmod.SKY_PALETTE)]
                tracks_data.append(tr)
                selected_passes.append(pr)
            lead = selected_passes[highlight] if (
                highlight is not None and highlight < len(selected_passes)) \
                else selected_passes[0]
            local_day = workflow.local_datetime(ts, jd0, tz_hours).strftime("%Y-%m-%d")
            site_text = workflow.site_label(site)
            title = (f"{dataset.sat_name} 天空轨迹 · {site_text}\n"
                     f"{local_day}（{plotmod.tz_label(tz_hours)}）"
                     + ("   含凌事件" if any(p.transit for p in selected_passes) else ""))
            body_cn = "太阳" if dataset.body_name == "sun" else "月球"
            if getattr(args, "figure", "both") in ("polar", "both"):
                produced.append(plotmod.plot_sky_chart(
                    ts, site, body_cn, tracks_data, filename,
                    horizon=horizon, passes=selected_passes, tz_hours=tz_hours,
                    satellite=dataset.sat_name, title=title, highlight=highlight,
                    sun_alt=lead.sun_alt, min_alt=args.min_alt,
                    pass_numbers=[i + 1 for i in indices],
                    stars=stars, star_eph=eph, star_jd=lead.culm_jd))
            if getattr(args, "figure", "both") in ("panorama", "both"):
                for k, idx in enumerate(indices):
                    pr = pass_list[idx]
                    detail = predictor.transit_detail(pr.transit) if pr.transit else None
                    pan_name = filename.replace(".png",
                                                f"_panorama_pass{idx + 1}.png")
                    produced.append(panomod.plot_sky_panorama(
                        ts, eph, site, dataset, [pr], [build_track(idx)], 0,
                        horizon, pan_name, tz_hours=tz_hours, data_dir=args.data_dir,
                        transit_detail=detail, stars=stars, star_eph=eph,
                        verbose=args.verbose))
            # the occultation close-up is its own full-size figure and is emitted
            # whenever a transit occurs, independently of --figure
            for idx in indices:
                pr = pass_list[idx]
                if pr.transit is None:
                    continue
                detail = predictor.transit_detail(pr.transit)
                zoom_name = filename.replace(".png", "_occultation_zoom.png")
                produced.append(panomod.plot_occultation_zoom(
                    ts, eph, site, dataset, detail, horizon, zoom_name,
                    tz_hours=tz_hours, data_dir=args.data_dir,
                    sun_alt=pr.sun_alt, verbose=args.verbose))

        # --select N wins over --sky: draw exactly that pass and nothing else
        for indices, suffix, highlight in sky_jobs(args, pass_list):
            sky_for(indices, prefix + suffix, highlight=highlight)
    print("\n  wrote:")
    for path in produced:
        print("   ", path)
    return 0


def cmd_orbit(args):
    """3-D inertial orbit + 2-D sub-satellite ground track (two PNGs + CSV/JSON)."""
    ts, eph, ephem_path = load_core(args)
    args.ephem_path = ephem_path
    jd0, jd1, start, end = window_from_args(ts, args)
    if args.oem:
        record = workflow.oem_record(args.oem)
    else:
        record = resolve_tle_records(args)[0]
    ds = workflow.build_dataset(
        ts, eph, record, "moon", jd0, jd1, ephem_path=ephem_path,
        data_dir=args.data_dir, track_step=float(getattr(args, "track_step", 1.0)),
        oem=args.oem, verbose=args.verbose)
    jd0, jd1, start, end = clip_to_track(ts, ds.sat_track, jd0, jd1, start, end,
                                         record, tag="orbit")
    tz = float(args.tz) if args.tz is not None else float(args.utc_offset)
    turns = float(args.orbits)
    samples = orbit.build_orbit_samples(ds.sat_track, ts, jd0, jd1,
                                        step_s=float(args.step), orbits=turns,
                                        sun_track=ds.sun_track, name=ds.sat_name)
    if samples.revolutions + 0.01 < turns:
        print(f"[orbit] 注意：窗口/星历只够显示 {samples.revolutions:.2f} 圈"
              f"（请求 {turns:g} 圈）")
    site = None
    if args.lat is not None and args.lon is not None:
        site = passes_mod.Site(float(args.lat), float(args.lon), 0.0,
                               name=args.site_name or "")
    os.makedirs(args.out, exist_ok=True)
    label = workflow.sat_short_label(record)
    tz_label = workflow.tz_label(tz)
    title3, lines3, foot3 = orbit.caption_lines(samples, ts, tz, kind="3d")
    title2, lines2, foot2 = orbit.caption_lines(samples, ts, tz, kind="2d")
    path3d = orbit.plot_orbit_3d(
        samples, os.path.join(args.out, f"orbit3d_{label}.png"), ts, args.data_dir,
        tz_hours=tz, title=title3, subtitle_lines=lines3, footnote=foot3,
        view_elev=float(args.view_elev), view_azim=float(args.view_azim))
    path2d = orbit.plot_ground_track(
        samples, os.path.join(args.out, f"ground_track_{label}.png"), ts, args.data_dir,
        tz_hours=tz, site=site, title=title2, subtitle_lines=lines2, footnote=foot2)
    csv_path = orbit.write_csv(samples, ts,
                               os.path.join(args.out, f"ground_track_{label}.csv"),
                               tz_hours=tz)
    json_path = os.path.join(args.out, f"orbit_{label}.json")
    with open(json_path, "w", encoding="utf-8") as fh:
        json.dump({"meta": samples.meta,
                   "summary": orbit.summary(samples, ts, tz)}, fh, indent=2,
                  ensure_ascii=False, default=str)
    gif_path = None
    if getattr(args, "gif", False):
        gif_path = orbit.export_ground_track_gif(
            samples, ts, args.data_dir,
            os.path.join(args.out, f"ground_track_{label}.gif"),
            tz_hours=tz, site=site, frames=int(args.gif_frames),
            fps=float(args.gif_fps), title=title2, subtitle_lines=lines2,
            footnote=foot2,
            progress=_cli_progress("gif", bool(getattr(args, "verbose", False))))
    print(f"轨道展示：{ds.sat_name}（{record.get('source') or 'TLE'}）")
    print(f"窗口：{start:%Y-%m-%d %H:%M} .. {end:%Y-%m-%d %H:%M} UTC"
          f"（本地 {tz_label}）")
    print("根数：" + orbit.format_elements(samples.elements))
    print(f"显示 {samples.revolutions:.2f} 圈，{samples.n} 个采样点，"
          f"高度 {samples.altitude_min_km:.0f}–{samples.altitude_max_km:.0f} km，"
          f"阳光照射占比 {float(np.mean(samples.sunlit)) * 100.0:.1f}%")
    for path in (path3d, path2d, csv_path, json_path):
        print("输出：", path)
    if gif_path:
        print("输出：", gif_path)
    return 0


def cmd_gui(args):
    from .gui import launch

    return launch(data_dir=args.data_dir, ephem=args.ephem)


def cmd_doctor(args):
    from . import doctor

    return doctor.run(data_dir=getattr(args, "data_dir", None),
                      verbose=getattr(args, "verbose", False))


def cmd_version(args):
    print(f"satocc {__version__}")
    return 0


# ---------------------------------------------------------------------------
# argument parser
# ---------------------------------------------------------------------------

def _add_common(parser, with_window=True):
    parser.add_argument("--data-dir", default=None,
                        help="directory with finals2000A.all / *.bsp (default: ./data)")
    parser.add_argument("--ephem", default=None,
                        help="JPL ephemeris file (de440s.bsp / de421.bsp)")
    parser.add_argument("--cache-dir", default=None,
                        help="TLE cache directory (default: <data-dir>/tle_cache)")
    parser.add_argument("--max-age-h", type=float, default=6.0,
                        help="re-download TLEs older than this many hours (default 6)")
    parser.add_argument("--refresh", action="store_true", help="force a re-download")
    parser.add_argument("-v", "--verbose", action="store_true")
    if with_window:
        parser.add_argument("--start", type=_instant_arg,
                            help="window start, ISO-8601 (UTC unless offset given)")
        parser.add_argument("--end", type=_instant_arg, help="window end, ISO-8601")
        parser.add_argument("--day", type=_day_arg,
                            help="convenience: a whole calendar day YYYY-MM-DD")
        parser.add_argument("--utc-offset", type=float, default=0.0,
                            help="hours east of UTC for --day (e.g. 8 for Beijing)")


def _add_oem_args(parser, help_oem: str = "use a local CCSDS-OEM state-vector file"):
    """Add the OEM options shared by ``band`` / ``local`` / ``passes``."""
    parser.add_argument("--oem", default=None, metavar="PATH",
                        help=help_oem + "（本地 .txt/.oem/.dat）")
    parser.add_argument("--oem-source", choices=("iss", "css"), default=None,
                        metavar="{iss,css}",
                        help="使用官方星历并自动下载/缓存：iss=NASA/JSC 国际空间站 OEM；"
                             "css=中国载人航天工程办公室（CMSEO/BACC）中国空间站 OEM")
    parser.add_argument("--oem-max-age-h", type=float, default=24.0,
                        help="官方 OEM 缓存超过这么多小时就重新下载（默认 24；"
                             "--refresh 强制刷新）")


def _resolve_official_oem(args):
    """Turn ``--oem-source`` into a concrete cached OEM path (CLI helper)."""
    source = getattr(args, "oem_source", None)
    if not source:
        return
    if getattr(args, "oem", None):
        raise SystemExit("satocc: error: 请只给 --oem 或 --oem-source 之一")
    data_dir = getattr(args, "data_dir", None) or os.path.abspath(
        timebase.DEFAULT_DATA_DIR)
    meta = tle.fetch_official_oem(
        source, data_dir=data_dir,
        max_age_h=float(getattr(args, "oem_max_age_h", 24.0)),
        force=bool(getattr(args, "refresh", False)),
        verbose=bool(getattr(args, "verbose", False)))
    args.oem = meta["path"]
    state = "（离线缓存）" if meta.get("stale") else ""
    print(f"[oem] {meta.get('source_label', source)} → {args.oem}{state}", file=sys.stderr)


def build_parser():
    parser = argparse.ArgumentParser(
        prog="satocc",
        description="Compute satellite occultation/transit bands across the Moon and Sun.")
    parser.add_argument("--version", action="version", version=f"satocc {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    p_fetch = sub.add_parser("fetch", help="download / show TLEs or the official OEM ephemerides")
    _add_common(p_fetch, with_window=False)
    p_fetch.add_argument("--norad", help="NORAD catalogue number(s), comma separated")
    p_fetch.add_argument("--intdes", help="international designator, e.g. 1998-067A")
    p_fetch.add_argument("--group", help="CelesTrak group, e.g. stations")
    p_fetch.add_argument("--tle-file", help="read TLEs from a local file instead of the network")
    p_fetch.add_argument("--oem", nargs="?", const="iss", default=None, metavar="{iss,css}",
                         help="下载官方 OEM 星历：iss=NASA/JSC（国际空间站）或 "
                              "css=中国载人航天工程办公室（中国空间站）；不带值等价 iss")
    p_fetch.add_argument("--oem-path", default=None,
                         help="OEM 保存路径（默认 <data-dir>/<官方文件名>）")
    p_fetch.add_argument("--oem-max-age-h", type=float, default=24.0,
                         help="官方 OEM 缓存超过这么多小时就重新下载（默认 24）")
    p_fetch.add_argument("--show-lines", action="store_true", help="print the raw TLE lines")
    p_fetch.set_defaults(func=cmd_fetch, norad=None, intdes=None, group=None, tle_file=None)

    p_band = sub.add_parser("band", help="compute Moon/Sun transit bands")
    _add_common(p_band)
    p_band.add_argument("--norad", help="NORAD catalogue number(s), comma separated")
    p_band.add_argument("--intdes", help="international designator")
    p_band.add_argument("--group", help="CelesTrak group (all satellites in it)")
    p_band.add_argument("--tle-file", help="read TLEs from a local file instead of the network")
    _add_oem_args(p_band, "use a CCSDS-OEM state-vector file (NASA ISS OEM / CMSEO CSS OEM)")
    p_band.add_argument("--body", choices=("moon", "sun"), default="moon")
    p_band.add_argument("--step", type=_positive_float_arg, default=1.0,
                        help="time step of the band samples in seconds (default 1.0)")
    p_band.add_argument("--track-step", type=_positive_float_arg, default=1.0,
                        help="knot spacing of the SGP4 track in seconds (default 1.0)")
    p_band.add_argument("--min-body-alt", type=float, default=5.0,
                        help="discard band samples where the body is below this altitude (deg)")
    p_band.add_argument("--max-width", type=_positive_float_arg, default=200.0,
                        help="discard grazing samples wider than this (km)")
    p_band.add_argument("--sat-radius-m", type=float, default=25.0,
                        help="equivalent silhouette radius of the satellite (m -> km/1000), default 25 m")
    p_band.add_argument("--out", default="out", help="output directory")
    p_band.add_argument("--formats", type=_formats_arg, default=list(_FORMATS),
                        help="comma separated: geojson,csv,kml,json,png")
    p_band.add_argument("--only", action="store_true", help="(reserved) only the first satellite")
    p_band.set_defaults(func=cmd_band, only=False, tle_file=None)

    p_local = sub.add_parser("local", help="predict transits for one observing site")
    _add_common(p_local)
    p_local.add_argument("--norad", help="NORAD catalogue number")
    p_local.add_argument("--intdes", help="international designator")
    p_local.add_argument("--group", help="CelesTrak group")
    p_local.add_argument("--tle-file", default=None)
    p_local.add_argument("--body", choices=("moon", "sun"), default="moon")
    p_local.add_argument("--lat", type=_latitude_arg, required=True)
    p_local.add_argument("--lon", type=_longitude_arg, required=True)
    p_local.add_argument("--step", type=_positive_float_arg, default=5.0,
                         help="过境扫描步长（秒，默认 5）：先按此步长找出站点上空的全部"
                              "过境，再对每次过境按 0.25 s 扫描凌事件（0.6 s 的凌也"
                              "不会漏），最后把最近点细化到 0.01 s")
    p_local.add_argument("--track-step", type=_positive_float_arg, default=1.0)
    p_local.add_argument("--sat-radius-m", type=float, default=25.0)
    p_local.add_argument("--min-body-alt", type=float, default=5.0,
                         help="(保留参数，local 命令按天体是否在地平线上判定)")
    p_local.add_argument("--max-width", type=float, default=200.0)
    _add_oem_args(p_local)
    p_local.add_argument("--out", default="out")
    p_local.set_defaults(func=cmd_local)

    p_passes = sub.add_parser("passes", help="过境预报 + 天空轨迹（含地形遮挡）")
    _add_common(p_passes)
    p_passes.add_argument("--norad", default="25544", help="NORAD catalogue number (默认 25544)")
    p_passes.add_argument("--intdes", default=None)
    p_passes.add_argument("--group", default=None)
    p_passes.add_argument("--tle-file", default=None)
    _add_oem_args(p_passes)
    p_passes.add_argument("--body", choices=("moon", "sun"), default="moon")
    p_passes.add_argument("--lat", type=_latitude_arg, required=True, help="站点纬度 (deg)")
    p_passes.add_argument("--lon", type=_longitude_arg, required=True, help="站点经度 (deg)")
    p_passes.add_argument("--elev", type=float, default=None,
                          help="站点海拔 (m)，默认取 SRTM DEM 高程")
    p_passes.add_argument("--site-name", default="", help="站点名称（图上显示）")
    p_passes.add_argument("--min-alt", type=float, default=10.0,
                          help="最低过境高度角 (deg)，默认 10")
    p_passes.add_argument("--scan-step", type=_positive_float_arg, default=5.0,
                          help="过境扫描时间步长 (s)，默认 5")
    p_passes.add_argument("--sky-step", type=_positive_float_arg, default=1.0,
                          help="天空轨迹采样步长 (s)，默认 1")
    p_passes.add_argument("--sky", choices=("none", "best", "each", "all"), default="best",
                          help="生成天空轨迹图的范围（默认 best）；若同时给了 --select，"
                               "则 --sky 被忽略，只画 --select 指定的那一次")
    p_passes.add_argument("--figure", choices=("polar", "panorama", "both"), default="both",
                          help="天空图样式：polar=圆形天顶图，panorama=参考图式全景图，"
                               "both=两者都出（默认）")
    p_passes.add_argument("--select", type=int, default=None,
                          help="只画第 N 次过境的天空轨迹；优先级高于 --sky"
                               "（同时给出时忽略 --sky），图样式仍由 --figure 控制")
    p_passes.add_argument("--max-sky", type=int, default=4, help="--sky each 时最多画几次")
    p_passes.add_argument("--terrain", dest="terrain", action="store_true", default=True,
                          help="使用 DEM 计算地形遮挡（默认开启）")
    p_passes.add_argument("--no-terrain", dest="terrain", action="store_false",
                          help="不做地形遮挡（平地平线）")
    p_passes.add_argument("--dem-radius", type=_positive_float_arg, default=30.0,
                          help="地形遮挡计算半径 (km)，默认 30")
    p_passes.add_argument("--dem-source", choices=("skadi", "terrarium"), default="skadi",
                          help="DEM 数据源：skadi=SRTM 1″ 1°瓦片（默认）；"
                               "terrarium=AWS Terrarium 瓦片（z13≈30 m，美国等地更细）")
    p_passes.add_argument("--dem-zoom", type=int, default=13,
                          help="--dem-source terrarium 的瓦片层级（11–15，默认 13）")
    p_passes.add_argument("--dem-step-m", type=_positive_float_arg, default=45.0,
                          help="地形地平线的方位向采样步长 (m)，默认 45")
    p_passes.add_argument("--tz", type=float, default=None,
                          help="显示用本地时区（小时，默认同 --utc-offset）")
    p_passes.add_argument("--track-step", type=_positive_float_arg, default=1.0)
    p_passes.add_argument("--sat-radius-m", type=float, default=25.0)
    p_passes.add_argument("--out", default="out")
    p_passes.set_defaults(func=cmd_passes)

    p_out = sub.add_parser("orbit", help="3D 轨道与 2D 星下点轨迹展示")
    _add_common(p_out)
    p_out.add_argument("--norad", default="25544",
                       help="NORAD catalogue number (默认 25544 = ISS)")
    p_out.add_argument("--intdes", default=None)
    p_out.add_argument("--group", default=None)
    p_out.add_argument("--tle-file", default=None)
    _add_oem_args(p_out)
    p_out.add_argument("--orbits", type=_positive_float_arg, default=1.0,
                       help="显示的轨道圈数（默认 1；可 0.5–6）")
    p_out.add_argument("--step", type=_positive_float_arg, default=10.0,
                       help="轨道采样步长（秒，默认 10）")
    p_out.add_argument("--view-elev", type=float, default=22.0,
                       help="3D 视图仰角（度，默认 22）")
    p_out.add_argument("--view-azim", type=float, default=-58.0,
                       help="3D 视图方位角（度，默认 -58）")
    p_out.add_argument("--lat", type=_latitude_arg, default=None,
                       help="可选：在星下点轨迹图上标出的站点纬度")
    p_out.add_argument("--lon", type=_longitude_arg, default=None,
                       help="可选：站点经度")
    p_out.add_argument("--site-name", default="", help="站点名称（图上显示）")
    p_out.add_argument("--track-step", type=_positive_float_arg, default=1.0)
    p_out.add_argument("--gif", action="store_true",
                       help="额外导出星下点轨迹动画 GIF（昼夜分界随时间移动）")
    p_out.add_argument("--gif-frames", type=int, default=48,
                       help="GIF 帧数（默认 48）")
    p_out.add_argument("--gif-fps", type=_positive_float_arg, default=12.0,
                       help="GIF 帧率（默认 12）")
    p_out.add_argument("--tz", type=float, default=None,
                       help="显示用本地时区（小时，默认同 --utc-offset）")
    p_out.add_argument("--out", default="out", help="输出目录（默认 out）")
    p_out.set_defaults(func=cmd_orbit, tle_file=None)

    p_gui = sub.add_parser("gui", help="启动图形界面（鼠标/键盘操作）")
    _add_common(p_gui, with_window=False)
    p_gui.set_defaults(func=cmd_gui)

    p_doctor = sub.add_parser("doctor", help="运行环境/数据/绘图自检（打包版诊断用）")
    p_doctor.add_argument("--data-dir", default=None,
                          help="数据目录（默认：程序自带 data/，源码运行时 ./data）")
    p_doctor.set_defaults(func=cmd_doctor)

    p_ver = sub.add_parser("version", help="print the version")
    p_ver.set_defaults(func=cmd_version)
    return parser


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command in ("band", "local", "passes", "orbit"):
        if getattr(args, "day", None) is None and (
                getattr(args, "start", None) is None or getattr(args, "end", None) is None):
            parser.error("either --day or both --start and --end are required")
    # relative defaults must follow the data dir (portable build: the data dir is
    # next to the executable, not in whatever folder the user happened to be in)
    if hasattr(args, "data_dir"):
        args.data_dir = os.path.abspath(getattr(args, "data_dir", None)
                                        or timebase.DEFAULT_DATA_DIR)
    if getattr(args, "cache_dir", None) is None:
        data_dir = getattr(args, "data_dir", None) or os.path.abspath(
            timebase.DEFAULT_DATA_DIR)
        args.cache_dir = os.path.join(data_dir, "tle_cache")
    if args.command in ("band", "local", "passes", "orbit"):
        try:
            _resolve_official_oem(args)
        except SystemExit:
            raise
        except (OSError, ValueError, RuntimeError) as exc:
            if getattr(args, "verbose", False):
                raise
            print(f"satocc: error: 官方星历获取失败：{exc}", file=sys.stderr)
            return 2
    try:
        return args.func(args)
    except (OSError, ValueError, RuntimeError) as exc:
        if getattr(args, "verbose", False):
            raise
        print(f"satocc: error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())

