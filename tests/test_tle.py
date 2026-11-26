# -*- coding: utf-8 -*-
"""Tests for TLE parsing and the TLE / OEM cache (no network: HTTP is faked)."""
import json
import os

import pytest

from satocc import tle

LINE1 = "1 25544U 98067A   26328.88031538  .00004718  00000+0  91905-4 0  9994"
LINE2 = "2 25544  51.6319 224.8621 0007433  61.9046 298.2693 15.49577477596662"
SAMPLE = "ISS (ZARYA)\n%s\n%s\n" % (LINE1, LINE2)

LINE1B = "1 48274U 21035A   26328.50000000  .00012000  00000+0  22000-3 0  9991"
LINE2B = "2 48274  41.4700 100.0000 0006000  90.0000 270.0000 15.61000000400009"
TWO_SATS = SAMPLE + "CSS (TIANHE)\n%s\n%s\n" % (LINE1B, LINE2B)

CATNR_URL = tle.CELESTRAK_GP_URL + "?CATNR=25544&FORMAT=TLE"

DATA = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")


def _http_ok(url, timeout=30.0):
    return SAMPLE.encode("utf-8")


def _http_fail(url, timeout=30.0):
    raise OSError("simulated offline")


# ---------------------------------------------------------------------------
# parsing
# ---------------------------------------------------------------------------

def test_parse_tle_text_strips_bom():
    records = tle.parse_tle_text("\ufeff" + SAMPLE)
    assert len(records) == 1
    assert records[0]["name"] == "ISS (ZARYA)"
    assert records[0]["norad"] == "25544"


def test_local_iss_tle_has_no_bom_in_name():
    path = os.path.join(DATA, "ISS.tle")
    if not os.path.exists(path):
        pytest.skip("data/ISS.tle not available")
    with open(path, encoding="utf-8") as fh:
        records = tle.parse_tle_text(fh.read())
    assert records
    assert not records[0]["name"].startswith("\ufeff")


def test_parse_tle_text_skips_malformed_lines(capsys):
    bad_epoch = LINE1[:18] + "XX001.00000000" + LINE1[32:]
    text = (SAMPLE
            + "BROKEN\n1 25544U 98067A   26\n2 25544 51\n"
            + "BROKEN2\n" + bad_epoch + "\n" + LINE2 + "\n")
    records = tle.parse_tle_text(text, verbose=True)
    assert len(records) == 1, "the good record must survive, the broken ones skipped"
    assert records[0]["norad"] == "25544"
    assert "skipped" in capsys.readouterr().out


def test_parse_tle_text_empty():
    assert tle.parse_tle_text("") == []
    assert tle.parse_tle_text("   \n\n") == []


def test_parse_cached_age_hours_tolerates_bad_metadata():
    assert tle._parse_cached_age_hours({}) is None
    assert tle._parse_cached_age_hours({"fetched_at": None}) is None
    assert tle._parse_cached_age_hours({"fetched_at": "not-a-date"}) is None
    # a naive timestamp must be interpreted as UTC instead of raising TypeError
    assert tle._parse_cached_age_hours({"fetched_at": "2000-01-01T00:00:00"}) > 1.0e5
    fresh = tle._now_utc().isoformat(timespec="seconds")
    assert abs(tle._parse_cached_age_hours({"fetched_at": fresh})) < 0.01


# ---------------------------------------------------------------------------
# TLE cache
# ---------------------------------------------------------------------------

def test_fetch_tle_writes_cache_and_reuses_it_offline(tmp_path, monkeypatch):
    calls = []

    def ok(url, timeout=30.0):
        calls.append(url)
        return SAMPLE.encode("utf-8")

    monkeypatch.setattr(tle, "_http_get", ok)
    records = tle.fetch_tle(catnr=25544, cache_dir=str(tmp_path), max_age_h=6)
    assert len(records) == 1
    assert records[0]["source"] == "CelesTrak GP"
    assert calls == [CATNR_URL]
    meta = json.loads((tmp_path / "catnr_25544.json").read_text(encoding="utf-8"))
    assert meta["count"] == 1
    assert "fetched_at" in meta
    assert not (tmp_path / "catnr_25544.tle.part").exists()
    assert not (tmp_path / "catnr_25544.json.part").exists()

    monkeypatch.setattr(tle, "_http_get", _http_fail)
    records = tle.fetch_tle(catnr=25544, cache_dir=str(tmp_path), max_age_h=6)
    assert records[0]["source"] == "CelesTrak GP (cache)"
    assert records[0]["stale"] is False


def test_fetch_tle_redownloads_when_meta_timestamp_is_invalid(tmp_path, monkeypatch):
    (tmp_path / "catnr_25544.tle").write_text(SAMPLE, encoding="utf-8")
    (tmp_path / "catnr_25544.json").write_text(
        json.dumps({"url": CATNR_URL, "fetched_at": "not-a-date"}), encoding="utf-8")
    monkeypatch.setattr(tle, "_http_get", _http_ok)
    records = tle.fetch_tle(catnr=25544, cache_dir=str(tmp_path), max_age_h=6)
    assert len(records) == 1
    assert records[0]["source"] == "CelesTrak GP", "an unusable timestamp must force a re-download"
    meta = json.loads((tmp_path / "catnr_25544.json").read_text(encoding="utf-8"))
    assert meta["count"] == 1


def test_fetch_tle_redownloads_when_meta_timestamp_is_naive(tmp_path, monkeypatch):
    (tmp_path / "catnr_25544.tle").write_text(SAMPLE, encoding="utf-8")
    (tmp_path / "catnr_25544.json").write_text(
        json.dumps({"url": CATNR_URL, "fetched_at": "2000-01-01T00:00:00"}),
        encoding="utf-8")
    monkeypatch.setattr(tle, "_http_get", _http_ok)
    records = tle.fetch_tle(catnr=25544, cache_dir=str(tmp_path), max_age_h=6)
    assert records[0]["source"] == "CelesTrak GP", "a stale naive timestamp must re-download"


def test_fetch_tle_redownloads_torn_cache(tmp_path, monkeypatch):
    torn = TWO_SATS[: len(TWO_SATS) - 40]  # second line set truncated mid-way
    (tmp_path / "group_stations.tle").write_text(torn, encoding="utf-8")
    (tmp_path / "group_stations.json").write_text(json.dumps({
        "url": tle.CELESTRAK_GP_URL + "?GROUP=stations&FORMAT=TLE",
        "fetched_at": tle._now_utc().isoformat(timespec="seconds"),
        "count": 2,
    }), encoding="utf-8")
    monkeypatch.setattr(tle, "_http_get", lambda url, timeout=30.0: TWO_SATS.encode("utf-8"))
    records = tle.fetch_tle(group="stations", cache_dir=str(tmp_path), max_age_h=6)
    assert len(records) == 2, "a torn cache (count mismatch) must be re-downloaded"
    assert records[0]["source"] == "CelesTrak GP"


def test_intdes_failure_does_not_query_mirrors_with_none(tmp_path, monkeypatch):
    calls = []

    def fail(url, timeout=30.0):
        calls.append(url)
        raise OSError("simulated offline")

    monkeypatch.setattr(tle, "_http_get", fail)
    with pytest.raises(RuntimeError):
        tle.fetch_tle(intdes="1998-067A", cache_dir=str(tmp_path))
    assert calls, "the CelesTrak URL must still have been tried"
    assert all("None" not in url for url in calls)


# ---------------------------------------------------------------------------
# OEM cache metadata
# ---------------------------------------------------------------------------

def test_fetch_iss_oem_fresh_download_has_zero_age(tmp_path, monkeypatch):
    calls = []

    def ok(url, timeout=120.0):
        calls.append(url)
        return b"DUMMY OEM CONTENT\n" * 50

    monkeypatch.setattr(tle, "_http_get", ok)
    path = str(tmp_path / "ISS.OEM.txt")
    meta = tle.fetch_iss_oem(path, max_age_h=12)
    assert meta["cached_age_hours"] == 0.0
    assert meta["size_bytes"] > 0
    assert os.path.exists(path)
    # re-use of the fresh cache: no second download
    meta = tle.fetch_iss_oem(path, max_age_h=12)
    assert len(calls) == 1
    # a different URL must not silently reuse the cached file
    meta = tle.fetch_iss_oem(path, max_age_h=12, url="https://example.invalid/other.txt")
    assert len(calls) == 2
