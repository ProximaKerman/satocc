# -*- coding: utf-8 -*-
"""Build the portable Windows release of satocc (解压即用).

What it does:

1. assembles ``packaging/data_portable`` — the datasets that are shipped with
   the app (DE421, IERS finals2000A.all, TLE cache, star catalogue, body
   images, Natural Earth land, site-map tile cache; **not** the multi-hundred-MB
   DEM caches, which are downloaded on demand);
2. runs PyInstaller with ``packaging/satocc.spec`` (one-folder, console exe);
3. adds the launcher .bat files, ``使用说明.txt``, LICENSE, docs and a
   ``VERSION.txt`` build record;
4. zips the result into ``dist/satocc-<version>-win64-portable.zip`` and prints
   its size + SHA-256.

Usage (from the repository root)::

    python packaging/make_bundle.py [--skip-build]
"""
from __future__ import annotations

import argparse
import datetime as _dt
import hashlib
import os
import shutil
import subprocess
import sys
import zipfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PACK = os.path.join(ROOT, "packaging")
DIST = os.path.join(ROOT, "dist")
BUILD = os.path.join(ROOT, "build")
PORTABLE = os.path.join(PACK, "data_portable")

CORE_FILES = (
    "de421.bsp",
    "finals2000A.all",
    "ISS.OEM_J2K_EPH.txt",
    "ISS.tle",
    "ne_110m_land.zip",
    "ne_110m_coastline.zip",
)
CORE_DIRS = (
    "ne_110m_land",
    "ne_110m_coastline",
    "earth",
    "stars",
    "moon",
    "sun",
    "tiles",
    "tle_cache",
)

README = """satocc v{version} — 卫星凌日/凌月带与过境预报（第一版 · 对外测试）

================================================================
一、怎么运行
================================================================
1) 把整个文件夹解压到任意「可写」目录（例如 D:\\satocc 或桌面）。
   不要在压缩包里直接双击运行，也不必安装 Python。
2) 双击「启动图形界面.bat」→ 打开图形界面。
3) 想先确认环境：双击「本地自检.bat」，会逐项检查并给出结论。

首次运行时 Windows 可能提示「Windows 已保护你的电脑 / 未知发布者」
（本程序没做代码签名）：点「更多信息」→「仍要运行」即可。
个别杀毒软件也可能误报 PyInstaller 打包的 exe，请加入信任。

================================================================
二、第一次试什么（默认已填好 ISS + 北京 + 2026-11-25）
================================================================
* 点左侧「一键计算  (Ctrl+B)」→ 轨道、凌带图、天空轨迹、地形图整套出图；
* 改坐标/日期后再点一次「一键计算」整套重出；各标签页也有单独的「重绘/重新计算」；
* 「凌带图」页的「显示」可切到「局部凌带图（观测点附近）」，
  底图为卫星影像+城市路网（首次需联网缓存，之后离线可用）；
* 看凌越局部放大：把观测点改成 纬度 8.798、经度 74.402（阿拉伯海），
  点「一键计算」，然后切到「天空轨迹」页的「凌越局部放大」；
  右上「局部图取向」可选 地平/天球/镜像，匹配你的实拍相机取向；
* 用官方星历：把「星历来源」改成「官方 OEM：中国空间站（CMSEO）」，日期改 2026-11-26，
  点「一键计算」（首次会联网下载约 0.36 MB 的 CSS OEM；NASA/JSC 国际空间站同理）。
* 「常用点」可保存/删除常用观测点，下次一键切换。
这些日期用的是随包缓存的 TLE/星历，**断网也能算**（官方 OEM 需要先联网下载一次）。

================================================================
三、数据与联网
================================================================
随包自带：JPL DE421 星历、IERS finals2000A.all、ISS/CSS 的 TLE 缓存、
Yale 亮星表、月面/日面底图、Natural Earth 陆地、站点地图瓦片缓存。
* 算「新日期」时需要联网从 CelesTrak 取最新 TLE（偶尔被限速，稍后重试即可）；
* 「星历来源」下拉框可选**官方 OEM 星历**：NASA/JSC（国际空间站）或
  中国载人航天工程办公室（CMSEO/BACC，中国空间站）。
  首次使用会联网下载（CSS OEM ≈ 0.36 MB、覆盖发布后 7 天，每周一/三/五更新），
  之后本地缓存；断网时若有缓存会继续用旧文件。想离线用官方星历：
  先在能上网的机器上 `satocc.exe fetch --oem css`，把 data\\CSS.OEM.dat 一起拷走；
* 站点地形遮挡（SRTM 1″）瓦片按需下载，每个站点约 6–15 MB；
  没网时请取消勾选「使用 DEM 地形遮挡」；
* 所有输出写在程序目录下的 out\\ 里（可随时删除）。

================================================================
四、已知限制（第一版）
================================================================
* 只在 Windows 10/11 64 位、微软雅黑字体下验证过；高分屏缩放可能偏大/偏小，
  可以把窗口最大化或拖大一点。
* 独立几何预报，非官方预报；时刻误差与 TLE 龄期相关（约 1–3 km → 0.1–0.3 s）。
* 没有安装程序：删除软件 = 删除整个文件夹。
* 界面为中文；命令行参数是英文。图形界面里的「日志」标签页会记录每一步。

================================================================
五、出问题了怎么办
================================================================
双击「本地自检.bat」，把窗口里带 [FAIL] / [WARN] 的完整文字（或整个窗口截图）
发回给开发者即可定位：是缺文件、字体、网络，还是显卡/绘图问题。
如果界面能开但计算报错，请把「日志」标签页的内容一并截图发回。
"""

SELFTEST_BAT = r"""@echo off
setlocal
cd /d "%~dp0"
echo ============================================================
echo  satocc environment self-check  (satocc doctor)
echo ============================================================
echo.
"%~dp0satocc.exe" doctor
echo.
echo ------------------------------------------------------------
echo  If anything says FAIL, copy everything above and send it back.
echo ------------------------------------------------------------
pause
"""

GUI_BAT = r"""@echo off
setlocal
cd /d "%~dp0"
start "" "%~dp0satocc.exe" gui
exit /b 0
"""

CLI_BAT = r"""@echo off
setlocal
cd /d "%~dp0"
echo ============================================================
echo  Example: local passes for Beijing on 2026-11-25 (UTC+8)
echo  Output will be written to the out\example folder.
echo ============================================================
"%~dp0satocc.exe" passes --norad 25544 --lat 39.9042 --lon 116.4074 ^
    --site-name Beijing --day 2026-11-25 --utc-offset 8 --tz 8 ^
    --sky best --figure both --out out\example
echo.
if errorlevel 1 (
  echo FAILED - run 本地自检.bat and send the output back.
) else (
  echo Done. See the out\example folder.
)
pause
"""


def _write(path: str, text: str, encoding: str = "utf-8-sig") -> None:
    """Write a helper file with CRLF newlines (Notepad / cmd friendly)."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding=encoding, newline="\r\n") as fh:
        fh.write(text)


def _read_version() -> str:
    sys.path.insert(0, ROOT)
    from satocc import __version__

    return __version__


def _sha256(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _dir_size(path: str) -> tuple[int, int]:
    total = files = 0
    for root, _dirs, names in os.walk(path):
        for name in names:
            total += os.path.getsize(os.path.join(root, name))
            files += 1
    return total, files


# ---------------------------------------------------------------------------
# steps
# ---------------------------------------------------------------------------

def stage_data() -> None:
    """Copy the curated dataset into packaging/data_portable."""
    if os.path.isdir(PORTABLE):
        shutil.rmtree(PORTABLE)
    os.makedirs(PORTABLE)
    data = os.path.join(ROOT, "data")
    for name in CORE_FILES:
        src = os.path.join(data, name)
        if not os.path.exists(src):
            raise FileNotFoundError(f"missing dataset: {src}")
        shutil.copy2(src, os.path.join(PORTABLE, name))
    for name in CORE_DIRS:
        src = os.path.join(data, name)
        if not os.path.isdir(src):
            print(f"  (skip optional {name}/)")
            continue
        shutil.copytree(src, os.path.join(PORTABLE, name))
    total, files = _dir_size(PORTABLE)
    print(f"  staged {files} data files, {total / 1e6:.1f} MB -> {PORTABLE}")


def run_pyinstaller() -> str:
    """Run PyInstaller and return dist/satocc (the built app folder)."""
    for path in (BUILD, os.path.join(DIST, "satocc")):
        if os.path.isdir(path):
            shutil.rmtree(path)
    cmd = [sys.executable, "-m", "PyInstaller", os.path.join(PACK, "satocc.spec"),
           "--noconfirm", "--distpath", DIST, "--workpath", BUILD, "--clean"]
    print("  $ " + " ".join(cmd))
    subprocess.run(cmd, cwd=ROOT, check=True)
    app = os.path.join(DIST, "satocc")
    if not os.path.isdir(app):
        raise RuntimeError(f"PyInstaller did not produce {app}")
    return app


def assemble(app: str, version: str) -> str:
    """Add launchers / docs / licence / build record around the PyInstaller app."""
    release = os.path.join(DIST, f"satocc-{version}-win64-portable")
    if os.path.isdir(release):
        shutil.rmtree(release)
    shutil.move(app, release)

    _write(os.path.join(release, "启动图形界面.bat"), GUI_BAT, encoding="gbk")
    _write(os.path.join(release, "本地自检.bat"), SELFTEST_BAT, encoding="gbk")
    _write(os.path.join(release, "命令行示例.bat"), CLI_BAT, encoding="gbk")
    _write(os.path.join(release, "使用说明.txt"), README.format(version=version))

    licence = os.path.join(ROOT, "LICENSE")
    if os.path.exists(licence):
        shutil.copy2(licence, os.path.join(release, "LICENSE.txt"))
    elif os.path.exists(os.path.join(ROOT, "LICENSE.txt")):
        shutil.copy2(os.path.join(ROOT, "LICENSE.txt"), os.path.join(release, "LICENSE.txt"))

    doc_dir = os.path.join(release, "docs")
    os.makedirs(doc_dir, exist_ok=True)
    for name in ("method.md", "data_sources.md"):
        src = os.path.join(ROOT, "docs", name)
        if os.path.exists(src):
            shutil.copy2(src, doc_dir)

    total, files = _dir_size(release)
    exe = os.path.join(release, "satocc.exe")
    version_lines = [
        f"satocc {version} — portable Windows x64 build (first public test build)",
        f"build time   : {_dt.datetime.now().astimezone().isoformat(timespec='seconds')}",
        f"python       : {sys.version.split()[0]}",
        f"pyinstaller  : {_installed('PyInstaller')}",
        f"files / size : {files + 1} files, {total / 1e6:.1f} MB (before zip)",
        f"satocc.exe   : {os.path.getsize(exe) / 1e6:.2f} MB, sha256 {_sha256(exe)}",
        "",
        "Run 本地自检.bat for a full environment report.",
    ]
    _write(os.path.join(release, "VERSION.txt"), "\n".join(version_lines) + "\n")
    return release


def _installed(name: str) -> str:
    try:
        from importlib import metadata

        return metadata.version(name)
    except Exception:
        return "?"


def zip_release(release: str) -> str:
    zip_path = release + ".zip"
    if os.path.exists(zip_path):
        os.remove(zip_path)
    base = os.path.dirname(release)
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for root, _dirs, names in os.walk(release):
            for name in names:
                full = os.path.join(root, name)
                zf.write(full, os.path.relpath(full, base))
    return zip_path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--skip-build", action="store_true",
                        help="reuse an existing dist/satocc instead of rebuilding")
    parser.add_argument("--no-zip", action="store_true", help="do not create the zip")
    args = parser.parse_args()
    version = _read_version()
    print(f"== building satocc {version} portable package ==")

    if not args.skip_build:
        print("[1/4] staging datasets")
        stage_data()
        print("[2/4] running PyInstaller")
        app = run_pyinstaller()
    else:
        app = os.path.join(DIST, "satocc")
        if not os.path.isdir(app):
            raise SystemExit("--skip-build given but dist/satocc is missing")

    print("[3/4] assembling release folder")
    release = assemble(app, version)
    total, files = _dir_size(release)
    print(f"  {release}  ({files} files, {total / 1e6:.1f} MB)")
    if args.no_zip:
        return 0

    print("[4/4] zipping")
    zip_path = zip_release(release)
    print(f"  {zip_path}  ({os.path.getsize(zip_path) / 1e6:.1f} MB)")
    print(f"  sha256 {_sha256(zip_path)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
