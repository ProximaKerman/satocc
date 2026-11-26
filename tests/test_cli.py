# -*- coding: utf-8 -*-
"""Unit tests for the CLI: argument definitions, help texts and output helpers."""
import datetime as dt
import types

import numpy as np
import pytest
from skyfield.api import load

from satocc import cli

_TLE_TEXT = (
    "ISS (ZARYA)\n"
    "1 25544U 98067A   26328.88031538  .00004718  00000+0  91905-4 0  9994\n"
    "2 25544  51.6319 224.8621 0007433  61.9046 298.2693 15.49577477596662\n"
)


@pytest.fixture(scope="module")
def ts():
    return load.timescale()


def _fake_pass(max_alt, visible=True):
    return types.SimpleNamespace(max_alt=max_alt, visible=visible)


def _sky_args(**kwargs):
    base = dict(select=None, sky="best", max_sky=4)
    base.update(kwargs)
    return types.SimpleNamespace(**base)


def _parse_iso_ms(text):
    return dt.datetime.strptime(text, "%Y-%m-%dT%H:%M:%S.%f")


# ---------------------------------------------------------------------------
# fetch --tle-file (offline)
# ---------------------------------------------------------------------------

def test_fetch_parser_accepts_tle_file():
    args = cli.build_parser().parse_args(
        ["fetch", "--tle-file", "data/ISS.tle", "--show-lines"])
    assert args.tle_file == "data/ISS.tle"
    assert args.show_lines is True


# ---------------------------------------------------------------------------
# official OEM flags (NASA/JSC ISS + CMSEO CSS)
# ---------------------------------------------------------------------------

def test_parser_accepts_official_oem_source_for_band_local_passes():
    parser = cli.build_parser()
    for command in ("band", "local", "passes"):
        extra = ["--lat", "39.9", "--lon", "116.4"] if command != "band" else []
        args = parser.parse_args([command, "--oem-source", "css", "--day",
                                  "2026-11-25", "--norad", "48274"] + extra)
        assert args.oem_source == "css"
        assert args.oem is None
        assert args.oem_max_age_h == 24.0


def test_parser_rejects_unknown_official_oem_source():
    with pytest.raises(SystemExit):
        cli.build_parser().parse_args(["band", "--oem-source", "hubble",
                                       "--day", "2026-11-25", "--norad", "48274"])


def test_fetch_parser_accepts_official_oem_choices():
    args = cli.build_parser().parse_args(["fetch", "--oem"])
    assert args.oem == "iss"  # bare --oem keeps the historical ISS behaviour
    args = cli.build_parser().parse_args(["fetch", "--oem", "css",
                                          "--oem-path", "X.dat"])
    assert args.oem == "css"
    assert args.oem_path == "X.dat"


def test_resolve_official_oem_sets_oem_path(tmp_path, monkeypatch):
    from satocc import tle

    calls = []

    def fake_fetch(source, data_dir="data", max_age_h=24.0, force=False, verbose=False):
        calls.append((source, data_dir, max_age_h))
        return {"path": str(tmp_path / "CSS.OEM.dat"), "source_label": "CMSEO/BACC OEM"}

    monkeypatch.setattr(tle, "fetch_official_oem", fake_fetch)
    args = types.SimpleNamespace(oem=None, oem_source="css",
                                 data_dir=str(tmp_path), oem_max_age_h=12.0,
                                 refresh=False, verbose=False)
    cli._resolve_official_oem(args)
    assert args.oem == str(tmp_path / "CSS.OEM.dat")
    assert calls == [("css", str(tmp_path), 12.0)]


def test_resolve_official_oem_rejects_both_flags(tmp_path):
    args = types.SimpleNamespace(oem="X.dat", oem_source="iss",
                                 data_dir=str(tmp_path), oem_max_age_h=24.0,
                                 refresh=False, verbose=False)
    with pytest.raises(SystemExit):
        cli._resolve_official_oem(args)



def test_fetch_reads_local_tle_file(tmp_path, capsys):
    path = tmp_path / "ISS.tle"
    path.write_text(_TLE_TEXT, encoding="utf-8")
    assert cli.main(["fetch", "--tle-file", str(path), "--show-lines"]) == 0
    out = capsys.readouterr().out
    raw = [line for line in out.splitlines() if line.startswith(("1 25544U", "2 25544"))]
    assert len(raw) == 2
    assert raw[0].startswith("1 25544U") and raw[1].startswith("2 25544")
    assert "1 element set(s)" in out


# ---------------------------------------------------------------------------
# help texts (--select priority, local --step)
# ---------------------------------------------------------------------------

def _subparser(name):
    parser = cli.build_parser()
    actions = [action for action in parser._actions if hasattr(action, "choices")]
    return next(action for action in actions if isinstance(action.choices, dict)) \
        .choices[name]


def _action_help(parser, dest):
    return next(action for action in parser._actions if action.dest == dest).help


def test_passes_help_documents_select_priority():
    parser = _subparser("passes")
    sky_help = _action_help(parser, "sky")
    select_help = _action_help(parser, "select")
    assert "--sky" in sky_help and "忽略" in sky_help
    assert "优先级高于 --sky" in select_help
    assert "图样式仍由 --figure 控制" in select_help


def test_local_step_help_is_explicit():
    step_help = _action_help(_subparser("local"), "step")
    assert "过境扫描步长" in step_help
    assert "默认 5" in step_help
    assert "0.25 s" in step_help


def test_fetch_help_mentions_tle_file():
    help_text = _action_help(_subparser("fetch"), "tle_file")
    assert help_text == "read TLEs from a local file instead of the network"


# ---------------------------------------------------------------------------
# transit event summary (millisecond timestamps, JSON-safe scalars)
# ---------------------------------------------------------------------------

class _StubPredictor:
    def __init__(self, detail):
        self._detail = detail
        self.calls = 0

    def transit_detail(self, event):
        self.calls += 1
        return dict(self._detail)


def _detail(jd):
    return {
        "jd": np.array([jd]), "east_arcmin": np.array([0.0]),
        "north_arcmin": np.array([0.0]), "sep_arcmin": np.array([0.01]),
        "sat_alt": np.array([60.0]), "sat_az": np.array([10.0]),
        "body_alt": np.array([60.0]), "body_az": np.array([10.0]),
        "jd_center": jd,
        "jd_ingress": jd - 0.3 / 86400.0,
        "jd_egress": jd + 0.33 / 86400.0,
        "duration_s": 0.63,
        "rate_arcmin_s": 1.234,
        "min_sep_arcmin": 0.01,
        "body_radius_arcmin": 0.26,
    }


def test_format_utc_and_local_ms(ts):
    jd = float(ts.utc(2026, 11, 24, 17, 12, 6).tt) + 0.123 / 86400.0
    utc = cli.format_utc_ms(ts, jd)
    local = cli.format_local_ms(ts, jd, 8.0)
    assert utc.endswith("Z") and len(utc) == len("2026-11-24T17:12:06.123Z")
    assert len(local) == len("2026-11-24T17:12:06.123")
    assert abs((_parse_iso_ms(utc[:-1])
                - dt.datetime(2026, 11, 24, 17, 12, 6, 123000)).total_seconds()) < 0.002
    assert _parse_iso_ms(local) - _parse_iso_ms(utc[:-1]) == dt.timedelta(hours=8)
    assert cli.format_utc_ms(ts, None) == ""
    assert cli.format_local_ms(ts, None, 8.0) == ""


def test_transit_event_summary_is_json_safe(ts):
    jd = float(ts.utc(2026, 11, 24, 17, 12, 6).tt)
    predictor = _StubPredictor(_detail(jd))
    summary = cli.transit_event_summary(
        ts, predictor, {"kind": "transit", "label": "凌月"}, 8.0)
    assert predictor.calls == 1
    assert summary["kind"] == "transit"
    assert summary["label"] == "凌月"
    assert summary["duration_s"] == pytest.approx(0.63)
    assert summary["min_sep_arcsec"] == pytest.approx(0.6)
    assert summary["rate_arcmin_s"] == pytest.approx(1.234)
    assert summary["body_radius_arcmin"] == pytest.approx(0.26)
    for key in ("ingress_utc", "center_utc", "egress_utc"):
        assert not isinstance(summary[key], np.ndarray)
        assert len(summary[key]) == len("2026-11-24T17:12:06.123Z")
    assert summary["ingress_utc"] < summary["center_utc"] < summary["egress_utc"]
    assert _parse_iso_ms(summary["center_local"]) - _parse_iso_ms(
        summary["center_utc"][:-1]) == dt.timedelta(hours=8)
    assert cli.transit_event_summary(ts, predictor, None, 8.0) is None


def test_event_columns_flatten_and_blank():
    empty = cli.event_columns(None)
    assert set(empty) == set(cli._EVENT_COLUMNS)
    assert all(value == "" for value in empty.values())
    summary = {"center_utc": "C", "ingress_utc": "I", "egress_utc": "E",
               "duration_s": 0.63, "min_sep_arcsec": 0.6, "rate_arcmin_s": 1.2}
    cols = cli.event_columns(summary)
    assert cols["event_utc"] == cols["event_center_utc"] == "C"
    assert cols["event_ingress_utc"] == "I" and cols["event_egress_utc"] == "E"
    assert cols["event_duration_s"] == pytest.approx(0.63)
    assert cols["event_min_sep_arcsec"] == pytest.approx(0.6)
    # an event whose ingress/egress fall outside the fine window has no duration
    assert cli.event_columns({"duration_s": None, "center_utc": "C"})[
        "event_duration_s"] == ""


# ---------------------------------------------------------------------------
# --select vs --sky priority (issue: both used to run)
# ---------------------------------------------------------------------------

def test_select_wins_over_sky():
    pass_list = [_fake_pass(20.0 + i) for i in range(5)]
    for sky in ("best", "each", "all"):
        assert cli.sky_jobs(_sky_args(select=2, sky=sky), pass_list) == \
            [([1], "_sky_pass2.png", 0)]
    # out-of-range --select is clamped to the first / last pass, as before
    assert cli.sky_jobs(_sky_args(select=99), pass_list) == \
        [([4], "_sky_pass5.png", 0)]
    assert cli.sky_jobs(_sky_args(select=0), pass_list) == \
        [([0], "_sky_pass1.png", 0)]


def test_sky_modes_without_select():
    pass_list = [_fake_pass(20.0), _fake_pass(35.0), _fake_pass(25.0)]
    assert cli.sky_jobs(_sky_args(sky="best"), pass_list) == \
        [([1], "_sky_best.png", 0)]
    assert cli.sky_jobs(_sky_args(sky="each", max_sky=2), pass_list) == \
        [([0], "_sky_pass1.png", 0), ([1], "_sky_pass2.png", 0)]
    many = [_fake_pass(10.0 + i) for i in range(9)]
    assert cli.sky_jobs(_sky_args(sky="all"), many) == \
        [(list(range(6)), "_sky_all.png", None)]
    # --sky none never draws anything, even together with --select
    assert cli.sky_jobs(_sky_args(sky="none", select=2), pass_list) == []
    assert cli.sky_jobs(_sky_args(), []) == []
