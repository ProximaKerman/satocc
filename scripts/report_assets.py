# -*- coding: utf-8 -*-
"""Build the tables and figures used in ``report/REPORT.md``.

Run after the analysis products exist::

    python -m satocc band ... (ISS moon, CSS moon, ISS sun)
    python manual/method_a.py ... --out out/method_a_full.csv
    python compare/compare_tle_oem.py
    python scripts/validate_apparent.py ...
    python scripts/report_assets.py
"""
from __future__ import annotations

import csv
import datetime as dt
import glob
import json
import os
import shutil
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "out")
REPORT = os.path.join(ROOT, "report")
FIG = os.path.join(REPORT, "figures")
TAB = os.path.join(REPORT, "tables")


def ensure_dirs():
    os.makedirs(FIG, exist_ok=True)
    os.makedirs(TAB, exist_ok=True)


def find_summary(subdir: str) -> str:
    matches = sorted(glob.glob(os.path.join(OUT, subdir, "*_summary.json")))
    if not matches:
        raise FileNotFoundError(f"no summary json under out/{subdir}")
    return matches[0]


def utc_to_beijing(iso: str) -> str:
    stamp = dt.datetime.strptime(iso, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=dt.timezone.utc)
    return (stamp + dt.timedelta(hours=8)).strftime("%m-%d %H:%M:%S")


def bands_table(subdir: str, name: str):
    summary = json.load(open(find_summary(subdir), encoding="utf-8"))
    rows = summary["bands"]
    header = ["#", "start UTC", "end UTC", "start CST", "duration s", "length km",
              "width med km", "width max km", "max alt deg", "best lat", "best lon",
              "dark %", "sunlit %", "observable %"]
    out_rows = []
    for i, b in enumerate(rows):
        out_rows.append([
            i, b["start_utc"], b["end_utc"], utc_to_beijing(b["start_utc"]),
            f'{b["duration_s"]:.0f}', f'{b["length_km"]:.0f}',
            f'{b["width_median_km"]:.2f}', f'{b["width_max_km"]:.2f}',
            f'{b["best_body_alt_deg"]:.1f}',
            f'{b["best_point_lat"]:+.2f}', f'{b["best_point_lon"]:+.2f}',
            f'{100 * b["dark_sample_fraction"]:.0f}',
            f'{100 * b["sunlit_sample_fraction"]:.0f}',
            f'{100 * b["observable_sample_fraction"]:.0f}',
        ])
    with open(os.path.join(TAB, f"{name}.csv"), "w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(header)
        writer.writerows(out_rows)
    with open(os.path.join(TAB, f"{name}.md"), "w", encoding="utf-8") as fh:
        fh.write("| " + " | ".join(header) + " |\n")
        fh.write("|" + "---|" * len(header) + "\n")
        for row in out_rows:
            fh.write("| " + " | ".join(str(v) for v in row) + " |\n")
    return summary, out_rows


def geometry_schematic(path: str):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Circle, Wedge

    fig, ax = plt.subplots(figsize=(9.6, 6.4))
    earth_r = 1.0
    ax.add_patch(Circle((0, 0), earth_r, color="#cfe3f7", ec="#2f6fd0", lw=1.2, zorder=1))
    ax.text(0, -0.22, "Earth\n(WGS84)", ha="center", va="center", fontsize=9, zorder=3)

    # geometry: Moon to the right, ISS above the surface at 20 deg
    moon_d = 9.0
    ax.plot([moon_d], [0.35], marker="o", ms=14, color="#b9b9b9", zorder=4)
    ax.text(moon_d + 0.15, 0.35, "Moon\n384,400 km", fontsize=9, va="center")
    ang = np.radians(55.0)
    iss_r = 1.0 + 400.0 / 6371.0
    iss = np.array([iss_r * np.cos(ang), iss_r * np.sin(ang)])
    moon = np.array([moon_d, 0.35])
    ax.plot(*iss, marker="s", ms=7, color="#d62728", zorder=5)
    ax.text(iss[0] + 0.08, iss[1] + 0.08, "ISS\n400 km", fontsize=9, color="#d62728")

    # line of sight Moon - ISS - observer
    direction = (moon - iss) / np.linalg.norm(moon - iss)
    # observer = first intersection of the line with the Earth circle, behind ISS
    back = -direction
    t = -iss @ back + np.sqrt((iss @ back) ** 2 - (iss @ iss - earth_r ** 2))
    obs = iss + t * back
    ax.plot([iss[0], obs[0]], [iss[1], obs[1]], color="#333333", lw=0.8, ls="--", zorder=2)
    ax.plot([moon[0], iss[0]], [moon[1], iss[1]], color="#333333", lw=0.8, zorder=2)
    ax.plot(*obs, marker="v", ms=7, color="#00b050", zorder=6)
    ax.text(obs[0] - 0.05, obs[1] - 0.28, "observer\n(transit visible)", ha="center",
            fontsize=9, color="#007a37")

    # tangent cone from ISS to the Moon (exaggerated for visibility)
    moon_radius_angle = 0.045  # exaggerated (true: 0.259 deg)
    perp = np.array([-direction[1], direction[0]])
    for sign in (+1, -1):
        edge_dir = np.cos(moon_radius_angle) * direction + sign * np.sin(moon_radius_angle) * perp
        ax.plot([iss[0], iss[0] + edge_dir[0] * 8.0], [iss[1], iss[1] + edge_dir[1] * 8.0],
                color="#8a8a8a", lw=0.7, ls=":", zorder=2)
    ax.annotate("", xy=(obs[0] + 0.02, obs[1] + 0.14), xytext=(iss[0] - 0.02, iss[1] - 0.12),
                arrowprops=dict(arrowstyle="<->", color="#7a4bd0", lw=1.6))
    ax.text((obs[0] + iss[0]) / 2 + 0.12, (obs[1] + iss[1]) / 2 + 0.02,
            "band half-width\n~2-5 km", fontsize=8.5, color="#7a4bd0")

    # exaggerated band on the surface
    ax.add_patch(Wedge((0, 0), 1.035, np.degrees(ang) - 2.0, np.degrees(ang) + 2.0,
                       width=0.035, color="#2f6fd0", alpha=0.9, zorder=7))
    ax.text(1.12 * np.cos(np.radians(ang - 9)), 1.12 * np.sin(np.radians(ang - 9)),
            "transit band\n(not to scale)", fontsize=8.5, color="#2f6fd0")
    ax.annotate("light-time retarded positions used\nfor both the satellite and the Moon",
                xy=(5.8, 1.6), fontsize=8.5)
    ax.set_xlim(-1.6, 10.6)
    ax.set_ylim(-1.5, 2.4)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title("Satellite transit-band geometry (schematic, not to scale)", fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def method_a_figure(csv_path: str, path: str):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = list(csv.DictReader(open(csv_path, encoding="utf-8")))
    cross = np.array([float(r["cross_track_m"]) for r in rows])
    along = np.array([float(r["along_track_m"]) for r in rows])
    half = np.array([float(r["half_diff_m"]) for r in rows])
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 3.8))
    axes[0].hist(cross, bins=80, color="#2f6fd0")
    axes[0].set_title("cross-track centre-line offset")
    axes[0].set_xlabel("metre")
    axes[1].hist(along, bins=80, color="#d62728")
    axes[1].set_title("along-track offset (timing)")
    axes[1].set_xlabel("metre")
    axes[2].hist(half, bins=80, color="#00a050")
    axes[2].set_title("band half-width difference")
    axes[2].set_xlabel("metre")
    for ax in axes:
        ax.set_ylabel("samples")
        ax.grid(True, color="#e5e5e5")
    fig.suptitle("Independent re-computation (Astropy + python-sgp4 + 2-D Newton) vs satocc, "
                 "%d samples" % len(cross), fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=170)
    plt.close(fig)


def ephemeris_figure(json_path: str, path: str):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    data = json.load(open(json_path, encoding="utf-8"))
    labels = ["cross-track\n(band shift)", "along-track\n(timing)", "width difference"]
    med = [abs(data["cross_track_m"]["median"]) / 1000.0,
           abs(data["along_track_m"]["median"]) / 1000.0,
           abs(data["width_diff_km"]["median"])]
    p95 = [data["cross_track_m"]["p95_abs"] / 1000.0,
           data["along_track_m"]["p95_abs"] / 1000.0,
           data["width_diff_km"]["p95_abs"]]
    mx = [data["cross_track_m"]["max_abs"] / 1000.0,
          data["along_track_m"]["max_abs"] / 1000.0,
          data["width_diff_km"]["max_abs"]]
    x = np.arange(len(labels))
    fig, ax = plt.subplots(figsize=(7.6, 4.0))
    ax.bar(x - 0.25, med, width=0.24, label="median", color="#2f6fd0")
    ax.bar(x, p95, width=0.24, label="95th percentile", color="#e8a33d")
    ax.bar(x + 0.25, mx, width=0.24, label="max", color="#d62728")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9)
    ax.set_ylabel("kilometre")
    ax.set_yscale("log")
    ax.legend(fontsize=8)
    ax.grid(True, axis="y", color="#e5e5e5")
    ax.set_title("TLE/SGP4-based band vs NASA/JSC OEM-based band\n"
                 "(%d common samples; TLE epoch %s, OEM created %s)"
                 % (data["samples"], data["tle_epoch_utc"][:16],
                    data["oem_creation_date"][:16]), fontsize=9.5)
    fig.tight_layout()
    fig.savefig(path, dpi=170)
    plt.close(fig)


def comparison_table(method_a_csv: str, apparent_json: str, oem_json: str, path: str):
    rows = []
    if os.path.exists(method_a_csv):
        data = list(csv.DictReader(open(method_a_csv, encoding="utf-8")))
        cross = np.abs([float(r["cross_track_m"]) for r in data])
        along = np.abs([float(r["along_track_m"]) for r in data])
        half = np.abs([float(r["half_diff_m"]) for r in data])
        rows.append(["独立实现（Astropy+sgp4）vs satocc：中心线横向偏移",
                     f"{np.median(cross):.3f}", f"{np.percentile(cross, 95):.3f}",
                     f"{cross.max():.3f}", f"{len(data)} 个样本"])
        rows.append(["独立实现：中心线沿轨迹偏移（计时）",
                     f"{np.median(along):.3f}", f"{np.percentile(along, 95):.3f}",
                     f"{along.max():.3f}", "1 m ≈ 0.13 ms"])
        rows.append(["独立实现：带宽半宽差",
                     f"{np.median(half):.3f}", f"{np.percentile(half, 95):.3f}",
                     f"{half.max():.3f}", "米"])
    if os.path.exists(apparent_json):
        app = json.load(open(apparent_json, encoding="utf-8"))
        rows.append(["视位置校验：中心线夹角",
                     f'{app["centre_separation_arcsec"]["median"]:.4f}',
                     f'{app["centre_separation_arcsec"]["max_abs"]:.4f}',
                     f'{app["centre_separation_arcsec"]["max_abs"]:.4f}',
                     "角秒（应为 0）"])
        rows.append(["视位置校验：带边残差",
                     f'{app["edge_residual_arcsec"]["median"]:.4f}',
                     f'{app["edge_residual_arcsec"]["max_abs"]:.4f}',
                     f'{app["edge_residual_arcsec"]["max_abs"]:.4f}',
                     '角秒（最大约 %.2f m）' % app["edge_meter_equivalent_max"]])
    if os.path.exists(oem_json):
        oem = json.load(open(oem_json, encoding="utf-8"))
        rows.append(["星历差异（TLE vs NASA OEM）：带横向平移",
                     f'{oem["cross_track_m"]["median"] / 1000:.3f}',
                     f'{oem["cross_track_m"]["p95_abs"] / 1000:.3f}',
                     f'{oem["cross_track_m"]["max_abs"] / 1000:.3f}', "km"])
        rows.append(["星历差异：沿轨迹（计时）",
                     f'{oem["along_track_m"]["median"] / 1000:.3f}',
                     f'{oem["along_track_m"]["p95_abs"] / 1000:.3f}',
                     f'{oem["along_track_m"]["max_abs"] / 1000:.3f}',
                     f'max ≈ {oem["timing_equiv_ms"]["max_abs"]:.0f} ms'])
        rows.append(["星历差异：带宽差",
                     f'{oem["width_diff_km"]["median"] * 1000:.2f}',
                     f'{oem["width_diff_km"]["p95_abs"] * 1000:.2f}',
                     f'{oem["width_diff_km"]["max_abs"] * 1000:.2f}', "m"])
    # CSS: CelesTrak TLE vs the official CMSEO/BACC OEM (v0.5.2)
    css_oem_json = os.path.join(OUT, "css_oem_vs_tle.json")
    if os.path.exists(css_oem_json):
        css = json.load(open(css_oem_json, encoding="utf-8"))
        rows.append(["星历差异（CSS TLE vs CMSEO 官方 OEM）：带位置横向",
                     f'{css["delta_best_km"]["median"]:.2f}',
                     f'{css["delta_best_km"]["p95_abs"]:.2f}',
                     f'{css["delta_best_km"]["max_abs"]:.2f}', "km"])
        rows.append(["星历差异：起点时刻",
                     f'{css["delta_start_s"]["median"]:+.1f}',
                     f'{css["delta_start_s"]["p95_abs"]:.2f}',
                     f'{css["delta_start_s"]["max_abs"]:.2f}', "秒"])
        rows.append(["星历差异：带宽",
                     f'{css["delta_width_m"]["median"]:+.1f}',
                     f'{css["delta_width_m"]["p95_abs"]:.1f}',
                     f'{css["delta_width_m"]["max_abs"]:.1f}', "米"])
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("| 校验项 | 中位数 | 95% | 最大 | 单位/备注 |\n")
        fh.write("|---|---|---|---|---|\n")
        for row in rows:
            fh.write("| " + " | ".join(row) + " |\n")


def orbit_table(paths, out_path):
    """Orbit-display table (v0.6): window, revolutions, altitude and elements."""
    rows = []
    for path in paths:
        if not os.path.exists(path):
            continue
        with open(path, encoding="utf-8") as fh:
            data = json.load(fh)
        summary = data.get("summary") or {}
        elements = summary.get("elements") or {}
        window = summary.get("window_local") or ["", ""]
        rows.append([
            summary.get("satellite", "?"),
            (summary.get("source") or "?").replace("|", "/"),
            str(window[0])[:16] + " – " + str(window[1])[11:16],
            f'{summary.get("revolutions", 0.0):.2f}',
            f'{summary.get("altitude_min_km", 0.0):.0f}–'
            f'{summary.get("altitude_max_km", 0.0):.0f}',
            f'a={elements.get("a_km", 0.0):.1f} km',
            f'e={elements.get("ecc", 0.0):.5f}',
            f'i={elements.get("inc_deg", 0.0):.2f}°',
            f'{elements.get("period_s", 0.0) / 60.0:.2f}',
        ])
    if not rows:
        return None
    with open(out_path, "w", encoding="utf-8") as fh:
        fh.write("| 卫星 | 轨道来源 | 窗口（本地） | 圈数 | 高度 km | 半长轴 | 偏心率 | "
                 "倾角 | 周期 min |\n")
        fh.write("|---|---|---|---|---|---|---|---|---|\n")
        for row in rows:
            fh.write("| " + " | ".join(row) + " |\n")
    return out_path


def orbit_frames_figure(path):
    """2×2 strip of ground-track animation frames (moving terminator, v0.6.1)."""
    sys.path.insert(0, ROOT)
    try:
        import matplotlib

        matplotlib.use("Agg")
        from matplotlib.figure import Figure

        from satocc import orbit, tracks, workflow
    except Exception as exc:  # pragma: no cover - optional dependency
        print("orbit frames skipped:", exc)
        return None
    data = os.path.join(ROOT, "data")
    try:
        ts, eph, _ = workflow.open_core(data, verbose=False)
        record = workflow.resolve_record(
            norad="25544", cache_dir=os.path.join(data, "tle_cache"),
            max_age_h=24.0 * 365.0)
        jd0 = float(ts.utc(2026, 11, 25, 16, 0).tt)   # 2026-11-26 00:00 BJT
        track, _ = tracks.build_tle_track(record["line1"], record["line2"], ts,
                                          jd0 - 600 / 86400.0,
                                          jd0 + 2 * 6000 / 86400.0,
                                          step_s=10.0, name=record["name"])
        sun = tracks.build_body_track(eph["sun"], eph["earth"], ts,
                                      jd0 - 1200 / 86400.0,
                                      jd0 + 2 * 6000 / 86400.0, step_s=60.0)
        samples = orbit.build_orbit_samples(track, ts, jd0, orbits=1.5, step_s=10.0,
                                            sun_track=sun, name=record["name"])
    except Exception as exc:  # pragma: no cover - cache / network dependent
        print("orbit frames skipped:", exc)
        return None
    fig = Figure(figsize=(14.0, 7.6), dpi=100)
    indices = [0, samples.n // 3, 2 * samples.n // 3, samples.n - 1]
    for k, index in enumerate(indices):
        ax = fig.add_subplot(2, 2, k + 1)
        orbit.draw_ground_track_snapshot(fig, ax, samples, ts, data,
                                         tz_hours=8.0, index=index)
    fig.suptitle("星下点轨迹动画的四个时刻（本地 UTC+8）：昼夜分界随时间移动，"
                 "虚线 = 该时刻在地影中", fontsize=12.5)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(path, dpi=130, facecolor="white")
    print("wrote", path)
    return path


def main():
    ensure_dirs()
    iss, iss_rows = bands_table("iss_moon", "iss_moon_bands")
    css, css_rows = bands_table("css_moon", "css_moon_bands")
    print(f"ISS bands: {len(iss_rows)}, CSS bands: {len(css_rows)}")

    for src, dst in [
        ("iss_moon/*_map.png", "iss_moon_overview.png"),
        ("iss_moon/*_best_band.png", "iss_moon_best_band_zoom.png"),
        ("iss_moon/*_best_band_profile.png", "iss_moon_band_profile.png"),
        ("css_moon/*_map.png", "css_moon_overview.png"),
        ("iss_sun/*_map.png", "iss_sun_overview.png"),
        ("passes_bj/*_sky_best.png", "sky_chart_terrain.png"),
        ("passes_transit/*_sky_best.png", "sky_chart_transit.png"),
        ("pano_bj/*_sky_pass1_panorama_pass1.png", "sky_panorama_day.png"),
        ("pano_bj/*_sky_pass4_panorama_pass4.png", "sky_panorama_night.png"),
        ("pano_transit/*_panorama_pass1.png", "sky_panorama_transit.png"),
        ("pano_sun/*_panorama_pass1.png", "sky_panorama_sun.png"),
        ("pano_transit/*_occultation_zoom.png", "occultation_zoom_moon.png"),
        ("pano_sun/*_occultation_zoom.png", "occultation_zoom_sun.png"),
        ("css_moon_oem/*_map.png", "css_moon_oem_overview.png"),
        ("css_oem_passes/*_sky_best.png", "sky_chart_css_oem.png"),
        ("orbit_report/orbit3d_*.png", "orbit_3d.png"),
        ("orbit_report/ground_track_*.png", "ground_track.png"),
        ("orbit_report_css/ground_track_*.png", "ground_track_css.png"),
        ("orbit_report_css/orbit3d_*.png", "orbit_3d_css.png"),
        ("gui_smoke/gui_sky_css_oem.png", "gui_sky_css_oem.png"),
        ("gui_smoke/gui_window.png", "gui_screenshot.png"),
        ("gui_smoke/gui_panorama.png", "gui_panorama.png"),
        ("gui_smoke/gui_zoom.png", "gui_zoom.png"),
    ]:
        matches = glob.glob(os.path.join(OUT, src))
        if matches:
            shutil.copyfile(sorted(matches)[0], os.path.join(FIG, dst))

    # the schematic is drawn by scripts/draw_schematic.py
    if not os.path.exists(os.path.join(FIG, "geometry_schematic.png")):
        geometry_schematic(os.path.join(FIG, "geometry_schematic.png"))
    method_a_csv = os.path.join(OUT, "method_a_full.csv")
    if os.path.exists(method_a_csv):
        method_a_figure(method_a_csv, os.path.join(FIG, "method_a_comparison.png"))
    oem_json = os.path.join(OUT, "comparison_tle_oem.json")
    if os.path.exists(oem_json):
        ephemeris_figure(oem_json, os.path.join(FIG, "ephemeris_comparison.png"))
    comparison_table(method_a_csv, os.path.join(OUT, "validate_apparent.json"),
                     oem_json, os.path.join(TAB, "comparison_summary.md"))
    orbit_table([os.path.join(OUT, "orbit_report", "orbit_ISS_ZARYA.json"),
                 os.path.join(OUT, "orbit_report_css", "orbit_CSS.json")],
                os.path.join(TAB, "orbit_elements.md"))
    orbit_frames_figure(os.path.join(FIG, "ground_track_frames.png"))
    print("report assets written to", REPORT)


if __name__ == "__main__":
    main()
