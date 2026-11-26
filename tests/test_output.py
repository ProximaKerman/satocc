# -*- coding: utf-8 -*-
"""Tests for the GeoJSON/CSV/KML writers and the antimeridian splitting."""
import csv
import json
import xml.etree.ElementTree as ET

import pytest
from skyfield.api import load

from satocc import band as bandmod
from satocc import geom, output

KML_NS = "{http://www.opengis.net/kml/2.2}"

#: a centreline that crosses the antimeridian from the east side to the west side
DATELINE_LONS = [175.0, 176.0, 177.0, 178.0, 179.0, -179.0, -178.0, -177.0, -176.0, -175.0]
#: the same crossing on the other map side (west -> east across -180)
DATELINE_LONS_SOUTH = [-176.0, -177.0, -178.0, -179.0, 179.0, 178.0, 177.0, 176.0]


@pytest.fixture(scope="module")
def ts():
    return load.timescale()


def make_band(ts, lons, lat=0.0, az_path=90.0, half_width_km=2.0, satellite="SYN"):
    jd0 = float(ts.utc(2026, 1, 1, 0, 0, 0).tt)
    samples = []
    for i, lon in enumerate(lons):
        samples.append(bandmod.Sample(
            jd_tt=jd0 + i / 86400.0, lat=lat, lon=lon, az_path=az_path,
            half_width_km=half_width_km, half_width_full_km=half_width_km * 0.98,
            body_alt=30.0, body_az=200.0, body_dist_km=380000.0, body_illum=0.9,
            sat_alt=40.0, sat_dist_km=420.0, sun_alt=-20.0, sat_sunlit=True,
            residual_arcsec=0.01,
        ))
    return bandmod.Band(satellite, "moon", samples,
                        meta={"tle_epoch_utc": "2026-01-01T00:00:00Z", "step_s": 1.0})


# ---------------------------------------------------------------------------
# split_at_antimeridian
# ---------------------------------------------------------------------------

def test_split_at_antimeridian_keeps_both_sides(ts):
    band = make_band(ts, DATELINE_LONS)
    ring = output.band_ring(band, geom.Geodesic())
    rings = output.split_at_antimeridian(ring)

    assert len(rings) == 2, "a ring crossing the dateline must keep both map sides"
    lons = [lon for ring_pts in rings for lon, _ in ring_pts]
    assert max(lons) > 179.0, "the western side of the ring was dropped"
    assert min(lons) < -179.0, "the eastern side of the ring was dropped"
    for ring_pts in rings:
        assert len(ring_pts) >= 4
        assert ring_pts[0] == ring_pts[-1], "rings must be closed"
        assert all(-180.0 <= lon <= 180.0 for lon, _ in ring_pts)
        # no segment may span the whole map (that would be a rendering streak)
        assert all(abs(ring_pts[i + 1][0] - ring_pts[i][0]) <= 180.0
                   for i in range(len(ring_pts) - 1))


def test_split_at_antimeridian_west_crossing(ts):
    band = make_band(ts, DATELINE_LONS_SOUTH, lat=10.0)
    rings = output.split_at_antimeridian(output.band_ring(band, geom.Geodesic()))
    assert len(rings) == 2
    lons = [lon for ring_pts in rings for lon, _ in ring_pts]
    assert max(lons) > 179.0 and min(lons) < -179.0
    for ring_pts in rings:
        assert ring_pts[0] == ring_pts[-1]
        assert all(-180.0 <= lon <= 180.0 for lon, _ in ring_pts)
        assert all(abs(ring_pts[i + 1][0] - ring_pts[i][0]) <= 180.0
                   for i in range(len(ring_pts) - 1))


def test_split_at_antimeridian_plain_ring_is_returned_unchanged():
    ring = [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0], [0.0, 0.0]]
    rings = output.split_at_antimeridian(ring)
    assert len(rings) == 1
    assert rings[0][0] == rings[0][-1]
    assert all(-180.0 <= lon <= 180.0 for lon, _ in rings[0])


def test_split_at_antimeridian_empty_ring():
    assert output.split_at_antimeridian([]) == []


# ---------------------------------------------------------------------------
# split_line_at_antimeridian
# ---------------------------------------------------------------------------

def test_split_line_at_antimeridian(ts):
    band = make_band(ts, DATELINE_LONS)
    pieces = output.split_line_at_antimeridian(output.centerline_coords(band))
    assert len(pieces) == 2
    for piece in pieces:
        assert all(-180.0 <= lon <= 180.0 for lon, _ in piece)
        assert all(abs(piece[i + 1][0] - piece[i][0]) <= 180.0
                   for i in range(len(piece) - 1))
    start_lons = [piece[0][0] for piece in pieces]
    end_lons = [piece[-1][0] for piece in pieces]
    assert 175.0 in start_lons and -175.0 in end_lons


def test_split_line_plain_is_one_piece():
    coords = [[0.0, 0.0], [1.0, 0.5], [2.0, 1.0]]
    assert output.split_line_at_antimeridian(coords) == [coords]


# ---------------------------------------------------------------------------
# writers
# ---------------------------------------------------------------------------

def test_write_geojson_uses_multipolygon_and_multilinestring(ts, tmp_path):
    band = make_band(ts, DATELINE_LONS)
    path = tmp_path / "bands.geojson"
    output.write_geojson([band], ts, str(path))
    data = json.loads(path.read_text(encoding="utf-8"))
    features = {f["properties"]["kind"]: f for f in data["features"]}
    assert features["band"]["geometry"]["type"] == "MultiPolygon"
    assert len(features["band"]["geometry"]["coordinates"]) == 2
    line = features["centerline"]["geometry"]
    assert line["type"] == "MultiLineString"
    assert len(line["coordinates"]) == 2
    for piece in line["coordinates"]:
        lons = [p[0] for p in piece]
        assert all(abs(lons[i + 1] - lons[i]) <= 180.0 for i in range(len(lons) - 1))
    assert features["best_point"]["geometry"]["type"] == "Point"


def test_write_geojson_plain_band_stays_polygon(ts, tmp_path):
    band = make_band(ts, [10.0, 11.0, 12.0])
    path = tmp_path / "plain.geojson"
    output.write_geojson([band], ts, str(path))
    data = json.loads(path.read_text(encoding="utf-8"))
    kinds = {f["properties"]["kind"]: f["geometry"]["type"] for f in data["features"]}
    assert kinds["band"] == "Polygon"
    assert kinds["centerline"] == "LineString"


def test_write_csv_quotes_names_with_commas(ts, tmp_path):
    band = make_band(ts, [10.0, 11.0], satellite="ISS, (ZARYA)")
    path = tmp_path / "bands.csv"
    output.write_csv([band], ts, str(path))
    with open(path, encoding="utf-8", newline="") as fh:
        rows = list(csv.reader(fh))
    assert len(rows) == 3
    assert all(len(row) == 20 for row in rows), "comma in a name must not add columns"
    assert rows[1][1] == "ISS, (ZARYA)"
    assert rows[2][1] == "ISS, (ZARYA)"


def test_write_kml_escapes_special_characters(ts, tmp_path):
    band = make_band(ts, [10.0, 11.0])
    path = tmp_path / "bands.kml"
    output.write_kml([band], ts, str(path), meta={"title": "ISS & Moon <bands>"})
    root = ET.parse(str(path)).getroot()  # a parse error would fail here
    name = root.find(f"{KML_NS}Document/{KML_NS}name")
    assert name is not None
    assert name.text == "ISS & Moon <bands>"


def test_write_kml_dateline_band_is_valid(ts, tmp_path):
    band = make_band(ts, DATELINE_LONS)
    path = tmp_path / "dateline.kml"
    output.write_kml([band], ts, str(path), meta={"title": "ISS moon"})
    root = ET.parse(str(path)).getroot()
    placemarks = root.findall(f".//{KML_NS}Placemark")
    assert len(placemarks) == 4  # two centreline pieces + two polygon pieces
    for coords in root.iter(f"{KML_NS}coordinates"):
        lons = [float(token.split(",")[0]) for token in (coords.text or "").split()]
        assert all(-180.0 <= lon <= 180.0 for lon in lons)
        assert all(abs(lons[i + 1] - lons[i]) <= 180.0 for i in range(len(lons) - 1))


def test_writers_skip_empty_bands(ts, tmp_path):
    empty = bandmod.Band("ISS", "moon", [], meta={})
    output.write_geojson([empty], ts, str(tmp_path / "empty.geojson"))
    output.write_kml([empty], ts, str(tmp_path / "empty.kml"))
    data = json.loads((tmp_path / "empty.geojson").read_text(encoding="utf-8"))
    assert data["features"] == []
    ET.parse(str(tmp_path / "empty.kml"))
