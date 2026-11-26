# -*- coding: utf-8 -*-
"""``satocc doctor``：运行环境 / 数据 / 绘图自检。

便携版的"检查一下"入口：把结果整段复制给开发者，就能判断问题出在环境、
缺数据文件还是显卡/字体。所有检查都是只读的（除了临时目录里写一个测试 PNG）。
"""
from __future__ import annotations

import os
import platform
import sys
import tempfile

PASS = "OK  "
WARN = "WARN"
FAIL = "FAIL"


def _line(status: str, name: str, detail: str = "") -> str:
    return f"[{status}] {name}" + (f" — {detail}" if detail else "")


def _check_imports() -> list[str]:
    lines = []
    for module, label in (("numpy", "numpy"), ("matplotlib", "matplotlib"),
                          ("skyfield", "skyfield"), ("PIL", "Pillow"),
                          ("jplephem", "jplephem"), ("sgp4", "sgp4"),
                          ("pyproj", "pyproj"), ("shapefile", "pyshp")):
        try:
            mod = __import__(module)
            version = getattr(mod, "__version__", "?")
            lines.append(_line(PASS, f"依赖 {label}", str(version)))
        except Exception as exc:  # pragma: no cover - environment dependent
            lines.append(_line(FAIL, f"依赖 {label}", f"{type(exc).__name__}: {exc}"))
    try:
        import tkinter  # noqa: F401

        lines.append(_line(PASS, "依赖 tkinter", f"Tk {tkinter.TkVersion}"))
    except Exception as exc:  # pragma: no cover
        lines.append(_line(FAIL, "依赖 tkinter（GUI 必需）", f"{type(exc).__name__}: {exc}"))
    return lines


def _check_fonts() -> list[str]:
    lines = []
    try:
        from matplotlib import font_manager

        names = {font.name for font in font_manager.fontManager.ttflist}
        preferred = ("Microsoft YaHei", "SimHei", "Noto Sans CJK SC", "Source Han Sans SC",
                     "WenQuanYi Zen Hei", "DengXian", "SimSun")
        found = [name for name in preferred if name in names]
        if found:
            lines.append(_line(PASS, "中文字体", "、".join(found[:3])))
        else:
            lines.append(_line(WARN, "中文字体", "未找到常见中文字体，图上中文可能显示为方框"))
    except Exception as exc:  # pragma: no cover
        lines.append(_line(WARN, "中文字体", f"{type(exc).__name__}: {exc}"))
    return lines


def _check_data(data_dir: str) -> list[str]:
    lines = []
    required = (("finals2000A.all", "IERS 地球定向表"),
                ("de421.bsp", "JPL DE421 星历"))
    for name, label in required:
        path = os.path.join(data_dir, name)
        if os.path.exists(path) and os.path.getsize(path) > 1000:
            lines.append(_line(PASS, f"数据 {name}", f"{os.path.getsize(path) / 1e6:.1f} MB"))
        else:
            lines.append(_line(FAIL, f"数据 {name}（{label}）", "缺失，首次运行需要联网下载"))
    optional = (("stars", "亮星星表目录"), ("moon", "月面底图目录"),
                ("sun", "日面底图目录"), ("ne_110m_land", "Natural Earth 陆地"),
                ("tiles", "站点地图瓦片缓存"), ("dem", "SRTM 地形瓦片缓存"))
    for name, label in optional:
        path = os.path.join(data_dir, name)
        if os.path.isdir(path):
            count = sum(len(files) for _, _, files in os.walk(path))
            lines.append(_line(PASS, f"数据 {name}/（{label}）", f"{count} 个文件"))
        else:
            lines.append(_line(WARN, f"数据 {name}/（{label}）", "未缓存，用到时会联网下载"))
    # NASA Blue Marble Earth texture (used by the 3-D orbit / ground-track views)
    texture = os.path.join(data_dir, "earth", "blue_marble_2048.png")
    if os.path.exists(texture) and os.path.getsize(texture) > 100_000:
        lines.append(_line(PASS, "数据 earth/blue_marble_2048.png（NASA Blue Marble 地球底图）",
                           f"{os.path.getsize(texture) / 1e6:.2f} MB"))
    else:
        lines.append(_line(WARN, "数据 earth/blue_marble_2048.png（NASA Blue Marble 地球底图）",
                           "未缓存；首次 3D 轨道/星下点轨迹展示会联网下载（约 1.5 MB）"))
    # official OEM ephemerides (optional offline caches)
    try:
        from . import tle

        for name, label in (("ISS.OEM_J2K_EPH.txt", "NASA/JSC ISS 官方 OEM"),
                            ("CSS.OEM.dat", "中国载人航天 CSS 官方 OEM")):
            path = os.path.join(data_dir, name)
            if os.path.exists(path) and os.path.getsize(path) > 1000:
                info = tle.oem_header(path)
                lines.append(_line(
                    PASS, f"数据 {name}（{label}）",
                    f"{info.get('object_name') or '?'} / {info.get('object_id') or '?'}，"
                    f"创建 {info.get('creation_date')}，"
                    f"{info.get('rows', 0)} 个状态矢量"))
            else:
                lines.append(_line(WARN, f"数据 {name}（{label}）",
                                   "未缓存；选择官方 OEM 时联网下载"))
    except Exception as exc:  # pragma: no cover
        lines.append(_line(WARN, "官方 OEM 缓存", f"{type(exc).__name__}: {exc}"))
    try:
        probe = os.path.join(data_dir, ".doctor_write_test")
        with open(probe, "w", encoding="ascii") as handle:
            handle.write("ok")
        os.remove(probe)
        lines.append(_line(PASS, "数据目录可写", data_dir))
    except OSError as exc:
        lines.append(_line(FAIL, "数据目录可写", f"{exc}（请把软件解压到用户可写目录）"))
    return lines


def _check_timebase(data_dir: str) -> list[str]:
    lines = []
    try:
        from . import timebase

        ts, _loader = timebase.make_timescale(data_dir, verbose=False)
        utc = ts.utc(2026, 11, 25, 0, 0)
        lines.append(_line(PASS, "时间系统（IERS 极移 + UT1-UTC）",
                           f"UTC->TT offset {float(utc.tt - utc.ut1) * 86400.0:.3f} s"))
    except Exception as exc:  # pragma: no cover
        lines.append(_line(FAIL, "时间系统", f"{type(exc).__name__}: {exc}"))
    try:
        from skyfield.api import load_file

        from . import timebase

        path = timebase.find_ephemeris(None, data_dir)
        ts, _loader = timebase.make_timescale(data_dir)
        eph = load_file(path)
        pos = eph["moon"].at(ts.utc(2026, 11, 25, 0, 0)).position.km
        lines.append(_line(PASS, "星历读取", f"{os.path.basename(path)}，月球位置 "
                                          f"({pos[0]:.0f}, {pos[1]:.0f}, {pos[2]:.0f}) km"))
    except Exception as exc:  # pragma: no cover
        lines.append(_line(FAIL, "星历读取", f"{type(exc).__name__}: {exc}"))
    return lines


def _check_tle(data_dir: str) -> list[str]:
    lines = []
    path = os.path.join(data_dir, "tle_cache", "catnr_25544.tle")
    if not os.path.exists(path):
        lines.append(_line(WARN, "TLE 缓存", "没有缓存；首次运行需要联网从 CelesTrak 获取"))
        return lines
    try:
        from skyfield.api import EarthSatellite

        from . import timebase

        ts, _loader = timebase.make_timescale(data_dir)
        raw = [line.strip() for line in open(path, encoding="utf-8") if line.strip()]
        line1 = next(line for line in raw if line.startswith("1 "))
        line2 = next(line for line in raw if line.startswith("2 "))
        sat = EarthSatellite(line1, line2, "ISS", ts)
        pos = sat.at(ts.utc(2026, 11, 25, 12, 0)).position.km
        lines.append(_line(PASS, "TLE 解析（ISS）",
                           f"历元 {sat.epoch.utc_strftime('%Y-%m-%dT%H:%M:%SZ')}，"
                           f"示例位置 ({pos[0]:.0f}, {pos[1]:.0f}, {pos[2]:.0f}) km"))
    except Exception as exc:  # pragma: no cover
        lines.append(_line(FAIL, "TLE 解析", f"{type(exc).__name__}: {exc}"))
    return lines


def _check_rendering() -> list[str]:
    lines = []
    try:
        import matplotlib

        matplotlib.use("Agg", force=True)
        from matplotlib.figure import Figure

        from . import plot

        plot.configure_fonts()
        fig = Figure(figsize=(3.2, 1.8), dpi=100)
        ax = fig.add_subplot(111)
        ax.text(0.5, 0.5, "中文渲染测试 satocc", ha="center", va="center", fontsize=11)
        ax.set_axis_off()
        out = os.path.join(tempfile.gettempdir(), "satocc_doctor.png")
        fig.savefig(out, dpi=100)
        size = os.path.getsize(out)
        os.remove(out)
        status = PASS if size > 3000 else WARN
        lines.append(_line(status, "Matplotlib 出图", f"{size} B（无界面后端）"))
    except Exception as exc:  # pragma: no cover
        lines.append(_line(FAIL, "Matplotlib 出图", f"{type(exc).__name__}: {exc}"))
    try:
        from . import orbit

        elements = orbit.osculating_elements([7000.0, 0.0, 0.0], [0.0, 7.546, 0.0])
        lines.append(_line(PASS, "轨道展示模块",
                           f"3D 轨道 + 2D 星下点轨迹（合成圆轨道周期 "
                           f"{elements['period_s'] / 60.0:.2f} min）"))
    except Exception as exc:  # pragma: no cover
        lines.append(_line(FAIL, "轨道展示模块", f"{type(exc).__name__}: {exc}"))
    try:
        from . import terrain

        dem = terrain.make_dem("skadi", data_dir=".")
        lines.append(_line(PASS, "地形模块", dem.describe()))
    except Exception as exc:  # pragma: no cover
        lines.append(_line(WARN, "地形模块", f"{type(exc).__name__}: {exc}"))
    return lines


def run(data_dir: str | None = None, verbose: bool = False) -> int:
    """Run all checks and print a report; return 0 when nothing FAILed."""
    from . import __version__

    lines: list[str] = []
    frozen = getattr(sys, "frozen", False)
    lines.append(f"satocc {__version__} 自检报告")
    lines.append(f"  平台: {platform.platform()}")
    lines.append(f"  进程: {'打包版 (frozen)' if frozen else '源码运行'}  "
                 f"可执行文件: {sys.executable}")
    lines.append(f"  当前目录: {os.getcwd()}")
    try:
        from . import timebase

        resolved = os.path.abspath(data_dir or timebase.DEFAULT_DATA_DIR)
    except Exception:
        resolved = os.path.abspath(data_dir or "data")
    lines.append(f"  数据目录: {resolved}")
    lines.append("")

    lines.extend(_check_imports())
    lines.extend(_check_fonts())
    lines.extend(_check_data(resolved))
    lines.extend(_check_timebase(resolved))
    lines.extend(_check_tle(resolved))
    lines.extend(_check_rendering())

    text = "\n".join(lines)
    print(text)
    if verbose:
        return 0
    fails = text.count(f"[{FAIL}]")
    warns = text.count(f"[{WARN}]")
    print("")
    if fails:
        print(f"结论：{fails} 项失败、{warns} 项警告 —— 请把上面的完整输出发给开发者。")
        return 1
    print(f"结论：全部通过（{warns} 项警告）—— 可以直接运行 satocc。")
    return 0
