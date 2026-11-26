# -*- coding: utf-8 -*-
"""Tests for satocc.coords — decimal / DMS latitude & longitude parsing."""
import math

import pytest

from satocc.coords import (format_dms, looks_like_dms, parse_angle, parse_lat,
                           parse_lon)


# ---------------------------------------------------------------------------
# decimal degrees
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("text, expected", [
    ("39.9042", 39.9042),
    ("+39.9", 39.9),
    ("39.9042°", 39.9042),
    (" 39.9042 ", 39.9042),
    ("\u300039.9042\u3000", 39.9042),          # ideographic spaces
])
def test_decimal_lat(text, expected):
    assert parse_lat(text) == pytest.approx(expected, abs=1e-12)


@pytest.mark.parametrize("text, expected", [
    ("-116.4074", -116.4074),
    ("116.4074", 116.4074),
    ("-116.4074°", -116.4074),
])
def test_decimal_lon(text, expected):
    assert parse_lon(text) == pytest.approx(expected, abs=1e-12)


def test_decimal_with_hemisphere_letter():
    assert parse_lat("39.9042 N") == pytest.approx(39.9042, abs=1e-12)
    assert parse_lat("39.9042n") == pytest.approx(39.9042, abs=1e-12)
    assert parse_lon("116.4074W") == pytest.approx(-116.4074, abs=1e-12)
    assert parse_lon("W 116.4074") == pytest.approx(-116.4074, abs=1e-12)


def test_numeric_input_is_accepted():
    assert parse_lat(39.9042) == pytest.approx(39.9042)
    assert parse_lon(-116) == pytest.approx(-116.0)
    assert parse_angle(12.5, "lon") == pytest.approx(12.5)
    with pytest.raises(ValueError):
        parse_lat(95.0)


def test_comma_is_not_a_decimal_point():
    # 39,9042 = 39° + 9042′ → minute out of range, NOT 39.9042
    with pytest.raises(ValueError):
        parse_lat("39,9042")


# ---------------------------------------------------------------------------
# DMS forms required by the spec
# ---------------------------------------------------------------------------

_DMS_CASES = [
    # (text, expected degrees, expected kind)
    ("39°54′15.1″N", 39 + 54 / 60 + 15.1 / 3600, "lat"),
    ("N39°54′15.1″", 39 + 54 / 60 + 15.1 / 3600, "lat"),
    ("116°24′26.6″E", 116 + 24 / 60 + 26.6 / 3600, "lon"),
    ("39°54'15.1\"N", 39 + 54 / 60 + 15.1 / 3600, "lat"),      # ASCII quotes
    ("39°54’15.1”N", 39 + 54 / 60 + 15.1 / 3600, "lat"),      # curly quotes
    ("39°54′15.1″", 39 + 54 / 60 + 15.1 / 3600, "lat"),       # no hemisphere
    ("39°54.252′N", 39.9042, "lat"),                          # decimal minutes
    ("N 39 54.252", 39.9042, "lat"),
    ("39°54′N", 39.9, "lat"),                                 # two groups: deg+min
    ("39°54′", 39.9, "lat"),
    ("N 39°54′", 39.9, "lat"),
    ("39 54 15.1 N", 39 + 54 / 60 + 15.1 / 3600, "lat"),
    ("39:54:15.1", 39 + 54 / 60 + 15.1 / 3600, "lat"),
    ("39d54m15.1s N", 39 + 54 / 60 + 15.1 / 3600, "lat"),
    ("39 54.252 N", 39.9042, "lat"),
    ("-116 24 26.6", -116 - 24 / 60 - 26.6 / 3600, "lon"),
    ("39°54′15.1″n", 39 + 54 / 60 + 15.1 / 3600, "lat"),
    ("39°54′15.1″ N", 39 + 54 / 60 + 15.1 / 3600, "lat"),
]


@pytest.mark.parametrize("text, expected, kind", _DMS_CASES)
def test_dms_variants(text, expected, kind):
    parsed = parse_angle(text, kind)
    assert parsed == pytest.approx(expected, abs=1e-9)


def test_dms_with_tab_separator():
    assert parse_lat("39\t54\t15.1\tN") == pytest.approx(39.904194, abs=1e-6)


def test_fullwidth_characters_are_folded():
    assert parse_lat("Ｎ３９°５４′１５.１″") == pytest.approx(39.904194, abs=1e-6)
    assert parse_lat("３９．９０４２") == pytest.approx(39.9042, abs=1e-12)


def test_english_hemisphere_words():
    assert parse_lat("39 54 15.1 north") == pytest.approx(39.904194, abs=1e-6)
    assert parse_lon("116 24 26.6 west") == pytest.approx(-116.407389, abs=1e-6)


def test_degree_mark_lookalikes():
    assert parse_lat("39º54′15.1″N") == pytest.approx(39.904194, abs=1e-6)
    assert parse_lat("39˚54′15.1″N") == pytest.approx(39.904194, abs=1e-6)


# ---------------------------------------------------------------------------
# hemisphere / sign semantics
# ---------------------------------------------------------------------------

def test_west_makes_negative():
    assert parse_lon("116°W") == pytest.approx(-116.0)
    assert parse_lon("W 116°") == pytest.approx(-116.0)


def test_south_makes_negative():
    assert parse_lat("39°54′15.1″S") == pytest.approx(-39.904194, abs=1e-6)
    assert parse_lat("S 39 54 15.1") == pytest.approx(-39.904194, abs=1e-6)


def test_sign_consistent_with_hemisphere_is_allowed():
    assert parse_lat("-39°S") == pytest.approx(-39.0)
    assert parse_lon("-116°W") == pytest.approx(-116.0)


def test_sign_contradicting_hemisphere_is_rejected():
    with pytest.raises(ValueError):
        parse_lat("-39°N")
    with pytest.raises(ValueError):
        parse_lon("+116°W")


def test_hemisphere_must_match_the_kind():
    with pytest.raises(ValueError):
        parse_lat("116°24′26.6″E")
    with pytest.raises(ValueError):
        parse_lon("39°54′15.1″N")


def test_negative_zero_formats_as_north():
    value = parse_lat("-0.0")
    assert value == 0.0
    assert format_dms(value, "lat").endswith("N")


# ---------------------------------------------------------------------------
# rejected input
# ---------------------------------------------------------------------------

_BAD_LAT = [
    "",                 # empty
    "   ",              # blank
    None,               # missing
    "\u3000",           # ideographic space only
    "N",                # hemisphere only
    "S",
    "E",
    "W",
    "39°60′N",          # minute == 60
    "39°54′60″N",       # second == 60
    "-39°N",            # sign vs hemisphere
    "39°54′15.1″N S",   # two hemispheres
    "N39.9S",           # two hemispheres
    "abc",              # garbage
    "39.9.4",           # two decimal points
    "39-54-15",         # signed minutes
    "39N54",            # hemisphere in the middle
    "39° 54′ 15.1″ X",  # unknown letter
    "39,9042",          # comma is a separator, so 9042 min
    "90°00′00.1″N",     # out of range after combination
    "90.0001",          # out of range
    [],                 # wrong type
    {"lat": 1},         # wrong type
]


@pytest.mark.parametrize("text", _BAD_LAT)
def test_rejects_bad_latitude(text):
    with pytest.raises(ValueError):
        parse_lat(text)


_BAD_LON = ["180.0001", "-180.0001", "W 200°", "E 181°", "116°N", "abc", ""]


@pytest.mark.parametrize("text", _BAD_LON)
def test_rejects_bad_longitude(text):
    with pytest.raises(ValueError):
        parse_lon(text)


def test_error_messages_are_readable_chinese():
    with pytest.raises(ValueError) as info:
        parse_lat("39°60′N")
    message = str(info.value)
    assert message.startswith("纬度")
    assert "分钟" in message and "60" in message

    with pytest.raises(ValueError) as info:
        parse_lat("-39°N")
    message = str(info.value)
    assert "矛盾" in message and "N" in message

    with pytest.raises(ValueError) as info:
        parse_lon("W 200°")
    message = str(info.value)
    assert message.startswith("经度")
    assert "超出范围" in message and "180" in message

    with pytest.raises(ValueError) as info:
        parse_lat("abc")
    assert "无法识别" in str(info.value)

    with pytest.raises(ValueError) as info:
        parse_lat("")
    assert "不能为空" in str(info.value)


def test_parse_angle_validates_kind():
    with pytest.raises(ValueError):
        parse_angle("39", "mars")
    with pytest.raises(ValueError):
        parse_angle("39", None)


# ---------------------------------------------------------------------------
# range limits
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("text, expected", [
    ("90", 90.0), ("-90", -90.0), ("90°00′00″N", 90.0), ("90°00′00″S", -90.0),
])
def test_lat_limits(text, expected):
    assert parse_lat(text) == pytest.approx(expected, abs=1e-12)


@pytest.mark.parametrize("text, expected", [
    ("180", 180.0), ("-180", -180.0), ("179.999999", 179.999999),
])
def test_lon_limits(text, expected):
    assert parse_lon(text) == pytest.approx(expected, abs=1e-12)


# ---------------------------------------------------------------------------
# format_dms
# ---------------------------------------------------------------------------

def test_format_lat_basic():
    assert format_dms(39.9042, "lat") == "39°54′15.1″N"
    assert format_dms(-39.9042, "lat") == "39°54′15.1″S"


def test_format_lon_basic():
    assert format_dms(-116.4074, "lon") == "116°24′26.6″W"
    assert format_dms(116.4074, "lon") == "116°24′26.6″E"


def test_format_zero_is_positive_hemisphere():
    assert format_dms(0.0, "lat") == "0°00′00.0″N"
    assert format_dms(-0.0, "lat") == "0°00′00.0″N"
    assert format_dms(0.0, "lon") == "0°00′00.0″E"
    assert format_dms(-0.0, "lon") == "0°00′00.0″E"


def test_format_limits():
    assert format_dms(90.0, "lat") == "90°00′00.0″N"
    assert format_dms(-90.0, "lat") == "90°00′00.0″S"
    assert format_dms(180.0, "lon") == "180°00′00.0″E"
    assert format_dms(-180.0, "lon") == "180°00′00.0″W"


def test_format_pads_minutes_and_seconds():
    assert format_dms(5.5, "lat") == "5°30′00.0″N"
    assert format_dms(-5.008333333, "lat") == "5°00′30.0″S"


def test_format_rounding_carries_into_minutes_and_degrees():
    assert format_dms(12.99999999, "lat") == "13°00′00.0″N"
    assert format_dms(39.0 + 59 / 60 + 59.96 / 3600, "lat") == "40°00′00.0″N"
    assert format_dms(89.9999999, "lat") == "90°00′00.0″N"


def test_format_decimals_parameter():
    assert format_dms(39.9042, "lat", decimals=0) == "39°54′15″N"
    assert format_dms(39.9042, "lat", decimals=2) == "39°54′15.12″N"
    assert format_dms(39.9042, "lat", decimals=3) == "39°54′15.120″N"


@pytest.mark.parametrize("value, kind", [
    (91.0, "lat"), (-91.0, "lat"), (180.1, "lon"), (-180.1, "lon"),
    (math.nan, "lat"), (math.inf, "lon"),
])
def test_format_rejects_out_of_range_or_non_finite(value, kind):
    with pytest.raises(ValueError):
        format_dms(value, kind)


@pytest.mark.parametrize("decimals", [-1, 10, 1.5, True, "2"])
def test_format_rejects_bad_decimals(decimals):
    with pytest.raises(ValueError):
        format_dms(39.9, "lat", decimals=decimals)


def test_format_rejects_bad_kind():
    with pytest.raises(ValueError):
        format_dms(39.9, "height")


def test_format_rejects_non_numeric():
    with pytest.raises(ValueError):
        format_dms("abc", "lat")
    with pytest.raises(ValueError):
        format_dms(None, "lat")


# ---------------------------------------------------------------------------
# round trips
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("value", [-90.0, -45.5, -0.0, 0.0, 12.3456, 39.9042, 89.9999])
def test_roundtrip_lat_high_precision(value):
    text = format_dms(value, "lat", decimals=6)
    assert parse_lat(text) == pytest.approx(value, abs=1e-9)


@pytest.mark.parametrize("value", [-180.0, -116.4074, 0.0, 116.4074, 179.999999])
def test_roundtrip_lon_high_precision(value):
    text = format_dms(value, "lon", decimals=6)
    assert parse_lon(text) == pytest.approx(value, abs=1e-9)


@pytest.mark.parametrize("value", [-89.9, -39.9042, 0.0, 39.9042, 89.9])
def test_roundtrip_default_precision_is_half_arcsecond(value):
    # default decimals=1 quantises to 0.1″ = 2.78e-5°, so 0.05″ is the bound
    text = format_dms(value, "lat")
    assert parse_lat(text) == pytest.approx(value, abs=1.4e-5)


# ---------------------------------------------------------------------------
# looks_like_dms
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("text", [
    "39°54′15.1″N", "39 54 15.1 N", "39d54m15.1s", "39.9042 N",
    "39°54′15.1″", "116°24′26.6″E", "39°", " Ｎ３９°５４′ ",
])
def test_looks_like_dms_true(text):
    assert looks_like_dms(text) is True


@pytest.mark.parametrize("text", [
    "39.9042", "-116.4074", "+39.9", "", "   ", "39,9042", "39:54:15.1",
])
def test_looks_like_dms_false(text):
    assert looks_like_dms(text) is False


@pytest.mark.parametrize("value", [None, 39.9, [], {}])
def test_looks_like_dms_non_string_is_false(value):
    assert looks_like_dms(value) is False
