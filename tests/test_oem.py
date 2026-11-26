# -*- coding: utf-8 -*-
"""Tests for the official OEM ephemerides (NASA/JSC ISS and CMSEO CSS).

Everything here is offline: the CMSEO page, the zip archive and the state
vectors are synthetic, so the tests do not depend on the website being up.
"""
import io
import json
import os
import zipfile

import numpy as np
import pytest

from satocc import tle, tracks, workflow

DATA = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")
CSS_PAGE_URL = tle.CSS_OEM_PAGE_URL


# ---------------------------------------------------------------------------
# fixtures
# ---------------------------------------------------------------------------

def _oem_text(start_day: int = 1, rows: int = 16, object_name: str = "KJZ",
              object_id: str = "CSS", originator: str = "BACC",
              creation: str = "2026-01-01T00:00:00", step_min: int = 4) -> str:
    """A small but structurally valid CCSDS-OEM file with a circular orbit."""
    lines = [
        f"  CCSDS_OEM_VERS = 2.0",
        f"  CREATION_DATE  = {creation}",
        f"  ORIGINATOR     = {originator}",
        "",
        "  META_START",
        f"  OBJECT_NAME    = {object_name}",
        f"  OBJECT_ID      = {object_id}",
        "  CENTER_NAME    = EARTH",
        "  REF_FRAME      = EME2000",
        "  TIME_SYSTEM    = UTC",
        f"  START_TIME     = 2026-01-{start_day:02d}T00:00:00.000000",
        f"  STOP_TIME      = 2026-01-{start_day:02d}T23:59:59.000000",
        "  META_STOP",
        "",
        "  COMMENT synthetic OEM written by the satocc test-suite",
    ]
    radius = 6790.0
    omega = np.sqrt(398600.4418 / radius ** 3)  # rad/s, circular
    n = max(8, rows)
    for k in range(n):
        t = k * step_min * 60.0
        theta = omega * t
        x, y = radius * np.cos(theta), radius * np.sin(theta)
        vx, vy = -radius * omega * np.sin(theta), radius * omega * np.cos(theta)
        stamp = f"2026-01-{start_day:02d}T{int(t // 3600):02d}:{int((t % 3600) // 60):02d}:{int(t % 60):02d}.000000"
        lines.append(f"  {stamp}  {x:19.9f}  {y:19.9f}  {0.0:19.9f}  "
                     f"{vx:15.11f}  {vy:15.11f}  {0.0:15.11f}")
    lines.append("  END")
    return "\n".join(lines) + "\n"


def _css_html(stamp: str = "20260101000000", month: str = "202601",
              w_id: str = "W020260101000000000001") -> str:
    return f"""
    <html><body>
    <div class="list">
      <span>发布日期：2026-01-01</span>
      <a href="./{month}/{w_id}.zip">CSS_OEM_{stamp}_0001.zip</a>
      <a href="../../index.html">返回</a>
    </div>
    </body></html>
    """


def _zip_payload(oem_text: str, member: str = "CSS_OEM_20260101000000_0001.dat") -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr(member, oem_text)
    return buffer.getvalue()


def _fake_http(monkeypatch, page: str, payload: bytes, calls=None):
    def fake(url, timeout=30.0):
        if calls is not None:
            calls.append(url)
        if url == CSS_PAGE_URL:
            return page.encode("utf-8")
        return payload

    monkeypatch.setattr(tle, "_http_get", fake)


# ---------------------------------------------------------------------------
# page parsing
# ---------------------------------------------------------------------------

def test_parse_css_oem_page_extracts_and_sorts_newest_first():
    html = """
    <a href="./202601/W020260101000000000001.zip">CSS_OEM_20260101060000_0001.zip</a>
    <a href="./202512/W020251225000000000009.zip">CSS_OEM_20251225060000_0001.zip</a>
    <a href="./202601/W020260101000000000002.zip">CSS_OEM_20260101120000_0001.zip</a>
    <a href="../../index.html">首页</a>
    """
    links = tle.parse_css_oem_page(html)
    assert len(links) == 3
    assert [item["stamp"] for item in links] == [
        "20260101120000", "20260101060000", "20251225060000"]
    assert links[0]["url"] == (
        "https://www.cmse.gov.cn/gfgg/zgkjzgdcs/202601/"
        "W020260101000000000002.zip")
    assert links[0]["file"] == "W020260101000000000002.zip"
    assert "CSS_OEM_20260101120000" in links[0]["name"]


def test_parse_css_oem_page_empty_or_unrelated():
    assert tle.parse_css_oem_page("") == []
    assert tle.parse_css_oem_page("<html>没有链接</html>") == []


# ---------------------------------------------------------------------------
# OEM header parsing
# ---------------------------------------------------------------------------

def test_oem_header_parses_css_fields(tmp_path):
    path = tmp_path / "css.dat"
    path.write_text(_oem_text(), encoding="utf-8")
    info = tle.oem_header(str(path))
    assert info["object_id"] == "CSS"
    assert info["object_name"] == "KJZ"
    assert info["originator"] == "BACC"
    assert info["ref_frame"] == "EME2000"
    assert info["time_system"] == "UTC"
    assert info["creation_date"] == "2026-01-01T00:00:00"
    assert info["rows"] == 16
    assert info["size_bytes"] > 0


# ---------------------------------------------------------------------------
# fetching the CSS OEM
# ---------------------------------------------------------------------------

def test_fetch_css_oem_downloads_and_caches(tmp_path, monkeypatch):
    calls = []
    _fake_http(monkeypatch, _css_html(), _zip_payload(_oem_text()), calls)
    path = str(tmp_path / "CSS.OEM.dat")
    meta = tle.fetch_css_oem(path, max_age_h=24.0)
    assert os.path.exists(path)
    assert meta["object_id"] == "CSS"
    assert meta["rows"] == 16
    assert meta["zip_name"].startswith("W")
    assert "CSS_OEM_20260101000000" in meta["name"]
    assert meta["stale"] is False
    assert len(calls) == 2  # page + archive
    # fresh cache: no further network traffic
    meta2 = tle.fetch_css_oem(path, max_age_h=24.0)
    assert len(calls) == 2
    assert meta2["cached_age_hours"] < 0.01  # just fetched
    # the JSON side-car was written and is valid JSON
    sidecar = json.loads(open(path + ".json", encoding="utf-8").read())
    assert sidecar["url"] == meta["url"]


def test_fetch_css_oem_reuses_archive_when_page_unchanged(tmp_path, monkeypatch):
    calls = []
    _fake_http(monkeypatch, _css_html(), _zip_payload(_oem_text()), calls)
    path = str(tmp_path / "CSS.OEM.dat")
    first = tle.fetch_css_oem(path)
    before = open(path, "rb").read()
    # force a page poll (max_age_h=-1) but the link is the same -> no zip download
    again = tle.fetch_css_oem(path, max_age_h=-1.0)
    assert open(path, "rb").read() == before
    assert len(calls) == 3  # page, archive, page
    assert again["url"] == first["url"]
    assert again["stale"] is False


def test_fetch_css_oem_picks_up_a_newer_archive(tmp_path, monkeypatch):
    _fake_http(monkeypatch, _css_html(), _zip_payload(_oem_text()), [])
    path = str(tmp_path / "CSS.OEM.dat")
    tle.fetch_css_oem(path)
    newer_text = _oem_text(rows=24, creation="2026-01-02T00:00:00")
    _fake_http(monkeypatch, _css_html(stamp="20260102060000"),
               _zip_payload(newer_text, "CSS_OEM_20260102060000_0001.dat"), [])
    meta = tle.fetch_css_oem(path, force=True)
    assert meta["rows"] == 24
    assert meta["creation_date"] == "2026-01-02T00:00:00"
    assert "20260102060000" in meta["name"]


def test_fetch_css_oem_offline_falls_back_to_cache(tmp_path, monkeypatch):
    _fake_http(monkeypatch, _css_html(), _zip_payload(_oem_text()), [])
    path = str(tmp_path / "CSS.OEM.dat")
    tle.fetch_css_oem(path)
    sidecar = json.loads(open(path + ".json", encoding="utf-8").read())
    sidecar["fetched_at"] = "2020-01-01T00:00:00+00:00"  # very old
    open(path + ".json", "w", encoding="utf-8").write(json.dumps(sidecar))

    def offline(url, timeout=30.0):
        raise OSError("simulated offline")

    monkeypatch.setattr(tle, "_http_get", offline)
    meta = tle.fetch_css_oem(path, max_age_h=1.0)
    assert meta["stale"] is True
    assert meta["object_id"] == "CSS"
    assert os.path.exists(path)


def test_fetch_css_oem_offline_without_cache_raises(tmp_path, monkeypatch):
    def offline(url, timeout=30.0):
        raise OSError("simulated offline")

    monkeypatch.setattr(tle, "_http_get", offline)
    with pytest.raises(RuntimeError):
        tle.fetch_css_oem(str(tmp_path / "CSS.OEM.dat"), max_age_h=1.0)


def test_fetch_css_oem_rejects_non_oem_archive(tmp_path, monkeypatch):
    _fake_http(monkeypatch, _css_html(), _zip_payload("not an oem", "x.dat"), [])
    with pytest.raises(RuntimeError):
        tle.fetch_css_oem(str(tmp_path / "CSS.OEM.dat"))


# ---------------------------------------------------------------------------
# official-OEM wrapper + record labels
# ---------------------------------------------------------------------------

def test_fetch_official_oem_paths_and_labels(tmp_path, monkeypatch):
    def fake_iss(path, max_age_h=12.0, force=False, url=None):
        return {"url": url, "fetched_at": "2026-01-01T00:00:00+00:00",
                "path": path, "size_bytes": 1}

    def fake_css(path, max_age_h=24.0, force=False, verbose=False, page_url=None):
        return {"url": page_url, "fetched_at": "2026-01-01T00:00:00+00:00",
                "path": path, "size_bytes": 1}

    monkeypatch.setattr(tle, "fetch_iss_oem", fake_iss)
    monkeypatch.setattr(tle, "fetch_css_oem", fake_css)
    iss = tle.fetch_official_oem("iss", data_dir=str(tmp_path))
    css = tle.fetch_official_oem("CSS", data_dir=str(tmp_path))
    assert iss["path"].endswith("ISS.OEM_J2K_EPH.txt")
    assert css["path"].endswith("CSS.OEM.dat")
    assert iss["source_label"] == "NASA/JSC OEM"
    assert css["source_label"] == "CMSEO/BACC OEM"
    with pytest.raises(ValueError):
        tle.fetch_official_oem("tiangong", data_dir=str(tmp_path))


def test_oem_labels_recognise_css_and_iss():
    name, source = workflow.oem_labels({"object_id": "CSS", "object_name": "KJZ",
                                        "originator": "BACC"})
    assert "CSS" in name and "中国空间站" in name
    assert source == "CMSEO/BACC OEM"
    name, source = workflow.oem_labels({"object_id": "1998-067A",
                                        "object_name": "ISS (ZARYA)",
                                        "originator": "NASA/JSC"})
    assert "ISS" in name
    assert source == "NASA/JSC OEM"
    name, source = workflow.oem_labels({"object_name": "TEST", "originator": "ESA"})
    assert name == "TEST（ESA OEM）"
    assert source == "ESA OEM"


def test_oem_record_reads_header_and_sidecar(tmp_path):
    path = tmp_path / "css.dat"
    path.write_text(_oem_text(), encoding="utf-8")
    (tmp_path / "css.dat.json").write_text(
        json.dumps({"fetched_at": "2026-01-01T00:00:00+00:00"}), encoding="utf-8")
    record = workflow.oem_record(str(path))
    assert record["source"] == "CMSEO/BACC OEM"
    assert record["oem_info"]["object_id"] == "CSS"
    assert record["fetched_at"] == "2026-01-01T00:00:00+00:00"
    assert workflow.sat_short_label(record) == "CSS"


def test_sat_short_label_for_iss_and_tle():
    assert workflow.sat_short_label(
        {"name": "ISS (ZARYA)",
         "oem_info": {"object_id": "1998-067A", "object_name": "ISS (ZARYA)"}}) == "ISS"
    # TLE records keep the historical spelling used in existing output file names
    assert workflow.sat_short_label({"name": "ISS (ZARYA)", "norad": "25544"}) == "ISS_ZARYA"
    assert workflow.sat_short_label({"name": "CSS (TIANHE)", "norad": "48274"}) == "CSS_TIANHE"
    assert workflow.sat_short_label({"name": ""}) == "sat"


# ---------------------------------------------------------------------------
# window clipping + reading a CSS-style OEM
# ---------------------------------------------------------------------------

class _FakeTrack:
    def __init__(self, lo, hi):
        self.jd_tt = np.array([lo, hi], dtype=float)


def test_clip_window_no_clipping_for_tle_track():
    track = _FakeTrack(100.0, 200.0)
    jd0, jd1, clipped = workflow.clip_window(track, 100.0, 200.0)
    assert (jd0, jd1, clipped) == (100.0, 200.0, False)


def test_clip_window_narrows_and_keeps_a_margin():
    track = _FakeTrack(100.0, 200.0)
    jd0, jd1, clipped = workflow.clip_window(track, 90.0, 210.0, margin_s=5.0)
    assert clipped is True
    assert abs(jd0 - (100.0 + 5.0 / 86400.0)) < 1e-12
    assert abs(jd1 - (200.0 - 5.0 / 86400.0)) < 1e-12


def test_clip_window_raises_without_overlap():
    track = _FakeTrack(100.0, 200.0)
    with pytest.raises(ValueError):
        workflow.clip_window(track, 300.0, 400.0)


def test_read_oem_accepts_css_style_header(tmp_path):
    from skyfield.api import load

    ts = load.timescale(builtin=True)
    path = tmp_path / "css.dat"
    path.write_text(_oem_text(rows=24), encoding="utf-8")
    track = tracks.read_oem(str(path), ts, jd_start=None, jd_end=None, resample_s=30.0)
    assert track.name == "KJZ"
    assert track.meta["frame"] == "EME2000"
    assert len(track.jd_tt) > 10
    assert np.all(np.isfinite(track.pos))
    assert np.all(np.diff(track.jd_tt) > 0)


@pytest.mark.skipif(not os.path.exists(os.path.join(DATA, "CSS.OEM.dat")),
                    reason="cached CMSEO CSS OEM not available")
def test_real_css_oem_file_headers():
    info = tle.oem_header(os.path.join(DATA, "CSS.OEM.dat"))
    assert info["object_id"] == "CSS"
    assert info["originator"] == "BACC"
    assert info["ref_frame"] == "EME2000"
    assert info["time_system"] == "UTC"
    assert info["rows"] > 1000
    assert info["start_time"] < info["stop_time"]
