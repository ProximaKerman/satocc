# -*- coding: utf-8 -*-
"""Export bands to GeoJSON, CSV, KML and a JSON run summary."""
from __future__ import annotations

import csv
import json
import math
import os
from xml.sax.saxutils import escape as _xml_escape

from . import geom


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def edge_point(sample, geod: geom.Geodesic, side: int):
    """Ground point on one edge of the band at a sample (``side`` is +1/-1)."""
    azimuth = (sample.az_path + 90.0 * side) % 360.0
    return geod.forward(sample.lat, sample.lon, azimuth, sample.half_width_km)


def band_ring(band, geod: geom.Geodesic):
    """Closed ``[lon, lat]`` ring of the band polygon (may cross the dateline)."""
    left = [edge_point(s, geod, +1) for s in band.samples]
    right = [edge_point(s, geod, -1) for s in band.samples]
    points = left + list(reversed(right))
    ring = [[lon, lat] for lat, lon in points]
    if ring and ring[0] != ring[-1]:
        ring.append(list(ring[0]))
    return ring


def centerline_coords(band):
    return [[s.lon, s.lat] for s in band.samples]


def _wrap_lon(lon):
    """Wrap a longitude into ``[-180, 180]``; exact +-180 is left untouched."""
    lon = float(lon)
    if lon > 180.0 or lon < -180.0:
        lon = ((lon + 180.0) % 360.0) - 180.0
    return lon


def _wrap_lon_halfopen(lon):
    """Wrap a longitude into ``[-180, 180)`` (convention used for split pieces)."""
    return ((float(lon) + 180.0) % 360.0) - 180.0


def _wrap_lon_positive(lon):
    """Wrap a longitude into ``(-180, 180]`` (dateline pieces near +180)."""
    value = ((float(lon) + 180.0) % 360.0) - 180.0
    return 180.0 if value == -180.0 else value


def _unwrap_lons(lons):
    out = [float(lons[0])]
    for value in lons[1:]:
        value = float(value)
        while value - out[-1] > 180.0:
            value -= 360.0
        while value - out[-1] < -180.0:
            value += 360.0
        out.append(value)
    return out


def _intersect_edge(a, b, edge):
    """Point where the segment ``a``-``b`` (unwrapped longitudes) meets ``edge``."""
    denom = b[0] - a[0]
    if abs(denom) < 1e-12:
        t = 0.5
    else:
        t = (edge - a[0]) / denom
    t = min(1.0, max(0.0, t))
    return [edge, a[1] + t * (b[1] - a[1])]


def _clip_at_edge(points, edge, keep_below):
    """Sutherland-Hodgman clip: keep ``lon <= edge`` or ``lon >= edge``."""
    if not points:
        return []
    result = []
    n = len(points)
    for i in range(n):
        current = points[i]
        previous = points[i - 1]
        cur_in = (current[0] <= edge) if keep_below else (current[0] >= edge)
        prev_in = (previous[0] <= edge) if keep_below else (previous[0] >= edge)
        if cur_in:
            if not prev_in:
                result.append(_intersect_edge(previous, current, edge))
            result.append(current)
        elif prev_in:
            result.append(_intersect_edge(previous, current, edge))
    return result


def _closed_ring(points, wrap_fn):
    """Wrap/closes one clipped ring; returns ``None`` for degenerate results."""
    if len(points) < 3:
        return None
    wrapped = [[wrap_fn(lon), float(lat)] for lon, lat in points]
    ring = [wrapped[0]]
    for point in wrapped[1:]:
        if point != ring[-1]:
            ring.append(point)
    if ring[0] != ring[-1]:
        ring.append(list(ring[0]))
    if len(ring) < 4:
        return None
    if len({(round(lon, 9), round(lat, 9)) for lon, lat in ring}) < 3:
        return None
    return ring


def split_at_antimeridian(ring):
    """Split a closed ``[lon, lat]`` ring into rings lying inside [-180, 180].

    A ring crossing the antimeridian is clipped against both sides of the map
    **independently** (each clip starts from the un-clipped, unwrapped ring), so
    that neither half of the polygon is lost.  The result is therefore usually
    two rings (``MultiPolygon`` in GeoJSON); rings that do not cross the
    antimeridian are returned unchanged.
    """
    if not ring:
        return []
    lons = _unwrap_lons([p[0] for p in ring])
    # put the unwrapped ring in a canonical 360-degree window centred on lon 0
    shift = 360.0 * math.floor((sum(lons) / len(lons) + 180.0) / 360.0)
    pts = [[lons[i] - shift, float(ring[i][1])] for i in range(len(ring))]
    if pts[0] != pts[-1]:
        pts.append(list(pts[0]))
    lon_min = min(p[0] for p in pts)
    lon_max = max(p[0] for p in pts)
    if lon_min >= -180.0 and lon_max <= 180.0:
        closed = _closed_ring(pts, _wrap_lon)
        return [closed] if closed is not None else []
    if lon_max > 180.0:
        main = _clip_at_edge(pts, 180.0, True)      # lon <= 180: main map piece
        wrapped_side = _clip_at_edge(pts, 180.0, False)  # lon >= 180: wrap piece
        wrapped_side_wrap = _wrap_lon_halfopen       # it lands near -180
    else:  # lon_min < -180
        main = _clip_at_edge(pts, -180.0, False)    # lon >= -180: main map piece
        wrapped_side = _clip_at_edge(pts, -180.0, True)  # lon <= -180: wrap piece
        wrapped_side_wrap = _wrap_lon_positive       # it lands near +180
    rings = []
    for piece, wrap_fn in ((main, _wrap_lon), (wrapped_side, wrapped_side_wrap)):
        closed = _closed_ring(piece, wrap_fn)
        if closed is not None:
            rings.append(closed)
    return rings


def split_line_at_antimeridian(coords):
    """Split a ``[lon, lat]`` polyline where it crosses the antimeridian.

    Returns a list of polylines (each a list of ``[lon, lat]``), every piece
    staying inside a single map side so that no segment spans ~360 degrees.
    """
    if not coords:
        return []
    if len(coords) == 1:
        return [[[_wrap_lon_halfopen(coords[0][0]), float(coords[0][1])]]]
    lons = _unwrap_lons([p[0] for p in coords])
    lats = [float(p[1]) for p in coords]
    pieces = []
    current = [[_wrap_lon_halfopen(lons[0]), lats[0]]]
    for i in range(1, len(lons)):
        prev_raw, cur_raw = lons[i - 1], lons[i]
        prev_wrapped = _wrap_lon_halfopen(prev_raw)
        cur_wrapped = _wrap_lon_halfopen(cur_raw)
        if abs(cur_wrapped - prev_wrapped) <= 180.0:
            current.append([cur_wrapped, lats[i]])
            continue
        # the wrapped longitudes jump: the segment crosses the antimeridian
        if cur_raw > prev_raw:
            edge = 180.0 + 360.0 * math.ceil((prev_raw - 180.0) / 360.0)
            end_edge, start_edge = 180.0, -180.0
        else:
            edge = 180.0 + 360.0 * math.floor((prev_raw - 180.0) / 360.0)
            end_edge, start_edge = -180.0, 180.0
        t = 0.5 if cur_raw == prev_raw else (edge - prev_raw) / (cur_raw - prev_raw)
        t = min(1.0, max(0.0, t))
        cross_lat = lats[i - 1] + t * (lats[i] - lats[i - 1])
        current.append([end_edge, cross_lat])
        pieces.append(current)
        current = [[start_edge, cross_lat], [cur_wrapped, lats[i]]]
    pieces.append(current)
    cleaned = []
    for piece in pieces:
        deduped = [piece[0]]
        for point in piece[1:]:
            if point != deduped[-1]:
                deduped.append(point)
        if len(deduped) >= 2:
            cleaned.append(deduped)
    return cleaned


def _xml(text) -> str:
    return _xml_escape("" if text is None else str(text))


def _iso(ts, jd):
    return ts.tt_jd(jd).utc_strftime("%Y-%m-%dT%H:%M:%SZ")


# ---------------------------------------------------------------------------
# writers
# ---------------------------------------------------------------------------

def write_geojson(bands, ts, path: str, meta: dict | None = None):
    geod = geom.Geodesic()
    features = []
    for index, band in enumerate(bands):
        if not band.samples:
            continue
        summary = band.summary(ts)
        rings = split_at_antimeridian(band_ring(band, geod))
        if len(rings) == 1:
            geometry = {"type": "Polygon", "coordinates": rings}
        elif rings:
            geometry = {"type": "MultiPolygon", "coordinates": [[r] for r in rings]}
        else:
            geometry = None
        if geometry is not None:
            features.append({
                "type": "Feature",
                "properties": {"kind": "band", "index": index, **summary,
                               "tle_epoch_utc": band.meta.get("tle_epoch_utc"),
                               "step_s": band.meta.get("step_s")},
                "geometry": geometry,
            })
        line_pieces = split_line_at_antimeridian(centerline_coords(band))
        if len(line_pieces) == 1:
            line_geometry = {"type": "LineString", "coordinates": line_pieces[0]}
        elif line_pieces:
            line_geometry = {"type": "MultiLineString", "coordinates": line_pieces}
        else:
            line_geometry = None
        if line_geometry is not None:
            features.append({
                "type": "Feature",
                "properties": {"kind": "centerline", "index": index,
                               "satellite": band.satellite, "body": band.body,
                               "start_utc": summary["start_utc"],
                               "end_utc": summary["end_utc"]},
                "geometry": line_geometry,
            })
        best = max(band.samples, key=lambda s: s.body_alt)
        features.append({
            "type": "Feature",
            "properties": {"kind": "best_point", "index": index,
                           "utc": _iso(ts, best.jd_tt),
                           "body_alt_deg": round(best.body_alt, 3),
                           "sun_alt_deg": round(best.sun_alt, 3),
                           "sat_sunlit": bool(best.sat_sunlit),
                           "half_width_km": round(best.half_width_km, 3)},
            "geometry": {"type": "Point", "coordinates": [best.lon, best.lat]},
        })
    collection = {"type": "FeatureCollection",
                  "properties": meta or {},
                  "features": features}
    os.makedirs(os.path.dirname(os.path.abspath(path)) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(collection, fh, ensure_ascii=False, indent=1)
    return path


def write_csv(bands, ts, path: str):
    header = ["band", "satellite", "body", "utc", "jd_tt", "lat_deg", "lon_deg",
              "az_path_deg", "half_width_km", "half_width_full_km", "band_width_km",
              "body_alt_deg", "body_az_deg", "body_dist_km", "body_illum",
              "sat_alt_deg", "sat_dist_km", "sun_alt_deg", "sat_sunlit",
              "residual_arcsec"]
    os.makedirs(os.path.dirname(os.path.abspath(path)) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(header)
        for index, band in enumerate(bands):
            for sample in band.samples:
                writer.writerow([
                    index, band.satellite, band.body, _iso(ts, sample.jd_tt),
                    f"{sample.jd_tt:.9f}", f"{sample.lat:.6f}", f"{sample.lon:.6f}",
                    f"{sample.az_path:.3f}", f"{sample.half_width_km:.4f}",
                    f"{sample.half_width_full_km:.4f}", f"{2 * sample.half_width_km:.4f}",
                    f"{sample.body_alt:.3f}", f"{sample.body_az:.3f}",
                    f"{sample.body_dist_km:.2f}", f"{sample.body_illum:.4f}",
                    f"{sample.sat_alt:.3f}", f"{sample.sat_dist_km:.2f}",
                    f"{sample.sun_alt:.2f}", int(sample.sat_sunlit),
                    f"{sample.residual_arcsec:.6f}",
                ])
    return path


def write_kml(bands, ts, path: str, meta: dict | None = None):
    geod = geom.Geodesic()
    title = meta.get("title", "satocc bands") if meta else "satocc bands"
    lines = ['<?xml version="1.0" encoding="UTF-8"?>',
             '<kml xmlns="http://www.opengis.net/kml/2.2">', "<Document>",
             f"<name>{_xml(title)}</name>"]
    for index, band in enumerate(bands):
        if not band.samples:
            continue
        summary = band.summary(ts)
        description = (f"{summary['start_utc']} .. {summary['end_utc']} "
                       f"width {summary['width_median_km']} km")
        line_pieces = split_line_at_antimeridian(centerline_coords(band))
        for piece_index, piece in enumerate(line_pieces):
            coords = " ".join(f"{lon:.6f},{lat:.6f},0" for lon, lat in piece)
            name = f"band {index} centerline"
            if len(line_pieces) > 1:
                name += f" {piece_index + 1}"
            lines += [f"<Placemark><name>{_xml(name)}</name>"
                      "<styleUrl>#centerline</styleUrl>",
                      f"<description>{_xml(description)}</description>",
                      f"<LineString><tessellate>1</tessellate><coordinates>{coords}</coordinates>"
                      "</LineString></Placemark>"]
        rings = split_at_antimeridian(band_ring(band, geod))
        for ring_index, ring in enumerate(rings):
            outer = " ".join(f"{lon:.6f},{lat:.6f},0" for lon, lat in ring)
            lines += [f"<Placemark><name>{_xml(f'band {index} edge {ring_index}')}</name>",
                      "<styleUrl>#band</styleUrl>",
                      "<Polygon><tessellate>1</tessellate><outerBoundaryIs><LinearRing>"
                      f"<coordinates>{outer}</coordinates>"
                      "</LinearRing></outerBoundaryIs></Polygon></Placemark>"]
    lines += [
        "<Style id='centerline'><LineStyle><color>ff00ffff</color><width>2</width>"
        "</LineStyle></Style>",
        "<Style id='band'><LineStyle><color>ffff0000</color><width>1</width></LineStyle>"
        "<PolyStyle><color>2200ffff</color></PolyStyle></Style>",
        "</Document>", "</kml>"]
    os.makedirs(os.path.dirname(os.path.abspath(path)) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines))
    return path


def write_summary(bands, ts, path: str, meta: dict):
    payload = {"meta": meta, "bands": [band.summary(ts) for band in bands]}
    os.makedirs(os.path.dirname(os.path.abspath(path)) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, ensure_ascii=False, indent=2)
    return path
