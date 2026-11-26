# -*- coding: utf-8 -*-
"""Shared high-level workflow used by the CLI and the GUI.

``open_core`` prepares time scales + ephemeris; ``build_dataset`` turns an
element set (or OEM file) into a fully prepared :class:`Dataset`; and
``overview_texts`` produces the title / subtitle / footnote of the global map.
"""
from __future__ import annotations

import datetime as dt
import json
import math
import os
import re
from dataclasses import dataclass, field

import numpy as np

from . import band, geom, timebase, tle, tracks


def open_core(data_dir: str | None = None, ephem: str | None = None, verbose: bool = False):
    ts, loader = timebase.make_timescale(data_dir, verbose=verbose)
    ephem_path = timebase.find_ephemeris(ephem, data_dir)
    eph = timebase.load_ephemeris(ephem_path, loader)
    return ts, eph, ephem_path


def clip_window(track, jd0: float, jd1: float, margin_s: float = 5.0) -> tuple[float, float, bool]:
    """Intersect a requested time window with an orbit track's coverage.

    TLE-derived tracks always span the requested window, but an OEM ephemeris
    only covers the days after its creation (seven days for the CMSEO CSS OEM,
    fifteen for the NASA ISS OEM).  When a side really is clipped a few seconds
    of margin are kept inside the track, because the light-time iteration
    samples the track slightly *before* the requested instant.  Returns
    ``(jd0, jd1, clipped)``; raises when window and track do not overlap at all.
    """
    lo = float(np.min(track.jd_tt))
    hi = float(np.max(track.jd_tt))
    new0 = max(float(jd0), lo)
    new1 = min(float(jd1), hi)
    clipped = new0 != float(jd0) or new1 != float(jd1)
    if clipped:
        margin = max(0.0, float(margin_s)) / 86400.0
        if new0 == lo:
            new0 = lo + margin
        if new1 == hi:
            new1 = hi - margin
    if new1 <= new0:
        raise ValueError(
            "请求的时间窗口与轨道数据覆盖范围没有交集："
            f"窗口 {jd0:.5f}–{jd1:.5f}，轨道 {lo:.5f}–{hi:.5f}（OEM 只覆盖其发布后的若干天）")
    return new0, new1, clipped


def oem_labels(info: dict) -> tuple[str, str]:
    """Human-readable name / source label for an OEM header dict.

    Recognises the two official ephemerides this tool supports out of the box:
    the NASA/JSC ISS state vectors and the CMSEO/BACC Chinese Space Station
    (CSS / Tiangong) state vectors; anything else falls back to the OEM header.
    """
    object_id = str((info or {}).get("object_id") or "").upper()
    object_name = str((info or {}).get("object_name") or "").upper()
    originator = str((info or {}).get("originator") or "").upper()
    blob = " ".join((object_id, object_name))
    if any(key in blob for key in ("CSS", "KJZ", "TIANHE", "TIANGONG", "天和")):
        return "CSS（中国空间站，官方 OEM）", "CMSEO/BACC OEM"
    if ("ISS" in blob or "ZARYA" in blob or "NASA" in originator or "JSC" in originator):
        return "ISS（ZARYA，NASA/JSC OEM）", "NASA/JSC OEM"
    name = str((info or {}).get("object_name") or "OEM").strip() or "OEM"
    label = str((info or {}).get("originator") or "CCSDS").strip() or "CCSDS"
    return f"{name}（{label} OEM）", f"{label} OEM"


def oem_record(path: str) -> dict:
    """Build the orbit record for a local CCSDS-OEM file (name/source from its header)."""
    info = tle.oem_header(path)
    name, source = oem_labels(info)
    meta_path = path + ".json"
    sidecar = {}
    try:
        with open(meta_path, encoding="utf-8") as fh:
            sidecar = json.load(fh)
    except (OSError, ValueError):
        sidecar = {}
    return {"name": name, "norad": "", "source": source, "url": path,
            "fetched_at": sidecar.get("fetched_at"), "epoch_utc": None,
            "oem_info": info}


def _clean_label(text: str) -> str:
    """File-name-safe label, keeping the historical ``ISS (ZARYA)`` -> ``ISS_ZARYA``."""
    cleaned = str(text or "").replace("(", "").replace(")", "")
    cleaned = re.sub(r"\s+", "_", cleaned.strip())
    cleaned = re.sub(r"[^\w.+-]", "_", cleaned)
    return re.sub(r"_+", "_", cleaned).strip("_")


def sat_short_label(record: dict) -> str:
    """Short ASCII file-name label: ``ISS`` / ``CSS`` for official OEMs, else the name.

    TLE records keep the historical ``ISS (ZARYA)`` -> ``ISS_ZARYA`` spelling so
    that existing output file names stay stable.
    """
    info = record.get("oem_info") or {}
    if info:
        blob = " ".join((str(info.get("object_id") or ""),
                         str(info.get("object_name") or ""))).upper()
        if any(key in blob for key in ("CSS", "KJZ", "TIANHE", "TIANGONG")):
            return "CSS"
        if "ISS" in blob or "ZARYA" in blob:
            return "ISS"
        name = _clean_label(info.get("object_name") or "")
        if name:
            return name
    return _clean_label(record.get("name") or "") or "sat"


def resolve_record(norad: str | int | None = None, oem: str | None = None,
                   tle_file: str | None = None, cache_dir: str = "data/tle_cache",
                   max_age_h: float = 6.0, refresh: bool = False) -> dict:
    if oem:
        if not os.path.isfile(oem):
            raise FileNotFoundError(f"OEM file not found: {oem}")
        return oem_record(os.fspath(oem))
    if tle_file:
        with open(tle_file, encoding="utf-8") as fh:
            records = tle.parse_tle_text(fh.read())
        if not records:
            raise RuntimeError(f"no TLE found in {tle_file}")
        records[0].setdefault("source", "local file")
        return records[0]
    if norad is None:
        raise ValueError("either a NORAD number, an OEM file or a TLE file is required")
    records = tle.fetch_tle(catnr=str(norad), cache_dir=cache_dir,
                            max_age_h=max_age_h, force=refresh)
    return records[0]


@dataclass
class Dataset:
    ts: object
    eph: object
    ephem_path: str
    sat_track: object
    sat_name: str
    body_track: object
    sun_track: object
    body_name: str
    body_radius_km: float
    engine: object
    record: dict
    meta: dict = field(default_factory=dict)

    @property
    def ts_(self):
        return self.ts


def build_dataset(ts, eph, record: dict, body_name: str, jd0: float, jd1: float,
                  ephem_path: str = "", data_dir: str | None = None,
                  track_step: float = 1.0, sat_radius_m: float = 25.0,
                  oem: str | None = None, verbose: bool = False) -> Dataset:
    body_name = body_name.lower()
    sat_name = record.get("name") or f"NORAD {record.get('norad')}"
    if oem:
        sat_track = tracks.read_oem(oem, ts, jd0 - 60.0 / 86400.0, jd1 + 60.0 / 86400.0)
        sat_name = record.get("name") or sat_track.name or "OEM"
        if verbose:
            print(f"[data] OEM track: {sat_track.name} {sat_track.meta.get('start')} .. "
                  f"{sat_track.meta.get('end')}")
    else:
        sat_track, _ = tracks.build_tle_track(record["line1"], record["line2"], ts,
                                              jd0 - 60.0 / 86400.0,
                                              jd1 + 60.0 / 86400.0,
                                              step_s=track_step, name=sat_name)
    earth = eph["earth"]
    pad = 900.0 / 86400.0
    body = {"moon": eph["moon"], "sun": eph["sun"]}[body_name]
    body_track = tracks.build_body_track(body, earth, ts, jd0 - pad, jd1 + pad, step_s=60.0)
    sun_track = (body_track if body_name == "sun"
                 else tracks.build_body_track(eph["sun"], earth, ts, jd0 - pad, jd1 + pad,
                                              step_s=60.0))
    body_radius = geom.MOON_RADIUS_KM if body_name == "moon" else geom.SUN_RADIUS_KM
    engine = band.BandEngine(ts, sat_track, body_track, body_radius, sun_track=sun_track,
                             satellite_radius_km=sat_radius_m / 1000.0,
                             body_name=body_name.capitalize(),
                             satellite_name=sat_name)
    meta = {
        "tle_epoch_utc": record.get("epoch_utc"),
        "source": record.get("source"),
        "tle_url": record.get("url"),
        "fetched_at": record.get("fetched_at"),
        "ephemeris": os.path.basename(ephem_path or ""),
        "track_step_s": track_step,
        "orbit_source": sat_track.meta.get("source"),
        "orbit_creation_date": sat_track.meta.get("creation_date"),
        "orbit_start": sat_track.meta.get("start"),
        "orbit_end": sat_track.meta.get("end"),
    }
    if record.get("oem_info"):
        meta["oem_info"] = record["oem_info"]
    return Dataset(ts=ts, eph=eph, ephem_path=ephem_path, sat_track=sat_track,
                   sat_name=sat_name, body_track=body_track, sun_track=sun_track,
                   body_name=body_name, body_radius_km=body_radius, engine=engine,
                   record=record, meta=meta)


# ---------------------------------------------------------------------------
# figure texts
# ---------------------------------------------------------------------------

def tz_label(tz_hours: float) -> str:
    if abs(tz_hours) < 1e-9:
        return "UTC"
    sign = "+" if tz_hours > 0 else "−"
    value = abs(tz_hours)
    if abs(value - round(value)) < 1e-9:
        return f"UTC{sign}{int(round(value))}"
    return f"UTC{sign}{value:g}"


def local_datetime(ts, jd: float, tz_hours: float = 0.0) -> dt.datetime:
    stamp = dt.datetime.strptime(ts.tt_jd(jd).utc_strftime("%Y-%m-%dT%H:%M:%S"),
                                 "%Y-%m-%dT%H:%M:%S")
    return stamp + dt.timedelta(hours=float(tz_hours))


_BARE_COORDS = re.compile(r"^\s*[-+]?\d+(?:\.\d+)?\s*,\s*[-+]?\d+(?:\.\d+)?\s*$")


def is_bare_coords(site) -> bool:
    """True when the site has no real name (only a coordinate fallback)."""
    name = str(getattr(site, "name", "") or "").strip()
    return not name or bool(_BARE_COORDS.match(name))


def site_label(site) -> str:
    """Human-readable site name.

    ``Site`` falls back to a bare ``"+39.9042,+116.4074"`` when no name was
    supplied; such a fallback is re-rendered with hemispheres so it reads as a
    place instead of a number pair.
    """
    name = str(getattr(site, "name", "") or "").strip()
    if name and not _BARE_COORDS.match(name):
        return name
    lat = float(getattr(site, "lat", 0.0))
    lon = float(getattr(site, "lon", 0.0))
    return (f"{abs(lat):.4f}°{'N' if lat >= 0 else 'S'}, "
            f"{abs(lon):.4f}°{'E' if lon >= 0 else 'W'}")


def overview_texts(bands, ts, meta: dict) -> tuple[str, list[str], str]:
    """Title, subtitle lines and footnote for the global overview map."""
    tz = float(meta.get("utc_offset_hours", 0.0) or 0.0)
    body = str(meta.get("body", "Moon"))
    body_cn = "太阳" if body.lower() in ("sun", "太阳") else "月球"
    band_cn = "凌日带" if body_cn == "太阳" else "凌月带"
    sat = meta.get("satellite") or (bands[0].satellite if bands else "")
    start = meta.get("window_start_jd")
    end = meta.get("window_end_jd")
    windows = ""
    day_label = ""
    if start is not None and end is not None:
        d0 = local_datetime(ts, start, tz)
        d1 = local_datetime(ts, end, tz)
        windows = f"{d0:%Y-%m-%d %H:%M} – {d1:%Y-%m-%d %H:%M}（{tz_label(tz)}）"
        if (d1 - d0) == dt.timedelta(days=1) and d0.time() == dt.time(0, 0):
            day_label = f"{d0:%Y-%m-%d} 当天"
        elif d0.date() == d1.date():
            day_label = f"{d0:%Y-%m-%d}"
        else:
            day_label = f"{d0:%Y-%m-%d} – {d1:%Y-%m-%d}"
    title = f"{sat} {band_cn} · 全球总览"
    if day_label:
        title += f"（{tz_label(tz)} {day_label}）"
    samples = [s for b in bands for s in b.samples]
    lines = []
    if samples:
        d = np.array([s.body_dist_km for s in samples]) / 1e4
        body_radius_km = geom.MOON_RADIUS_KM if body_cn == "月球" else geom.SUN_RADIUS_KM
        rho = np.degrees([math.asin(body_radius_km / s.body_dist_km) for s in samples])
        illum = np.array([s.body_illum for s in samples]) * 100.0
        lines.append(f"{len(bands)} 条{band_cn}中心线 ｜ {sat} ｜ 计算窗口 {windows}")
        radius_note = "" if body_cn == "太阳" else \
            f"，照度 {illum.min():.1f}–{illum.max():.1f}%"
        lines.append(f"{body_cn}：距离 {d.min():.2f}–{d.max():.2f} 万 km，"
                     f"视半径 {rho.min():.3f}–{rho.max():.3f}°" + radius_note)
    if body_cn == "太阳":
        lines.append("同色小字 = 该带起止时刻；粗段 = 可观测（太阳与卫星在地平线上）")
    else:
        lines.append("同色小字 = 该带起止时刻；粗段 = 可观测（月球高度 ≥10° 且太阳高度 ≤−6°）")
    lines.append(f"时间标注为本地时间（{tz_label(tz)}）")
    footnote_parts = ["独立几何预报（非官方预报）"]
    if meta.get("tle_epoch_utc"):
        footnote_parts.append(f"轨道：{meta.get('source') or 'TLE'}，历元 {meta['tle_epoch_utc']}")
    elif meta.get("orbit_creation_date"):
        footnote_parts.append(f"轨道：{meta.get('source') or 'CCSDS OEM'}，"
                              f"创建 {meta['orbit_creation_date']}")
    footnote_parts.append(f"{body_cn}位置：JPL DE421")
    footnote_parts.append("地球定向：IERS finals2000A（含极移）")
    return title, lines, "；".join(footnote_parts)
