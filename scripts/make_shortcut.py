# -*- coding: utf-8 -*-
"""Create/restore the single satocc desktop shortcut (integrated GUI entry).

Why the icon is *installed* under ``%LOCALAPPDATA%`` instead of being used
straight from ``assets/``:

this repository lives on a DSH workspace volume whose directories carry a
*low integrity* mandatory label.  Windows' shell refuses to load shortcut
icons from low-integrity files (the shortcut silently falls back to the
generic white-page icon), while ordinary application icons live at medium
integrity.  Copying ``satocc.ico`` to a per-user medium-integrity directory
therefore restores the icon on the desktop.

The shortcut itself targets ``pythonw.exe -m satocc gui`` (no console
window), starts in the repository root and is the only satocc shortcut the
script keeps on the desktop: it removes stale ``satocc*.lnk`` duplicates.
"""
from __future__ import annotations

import base64
import os
import shutil
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SHORTCUT_NAME = "satocc 凌日凌月带预报.lnk"
#: icon files that are safe to reference from a .lnk (medium integrity)
ICON_DIR_NAME = "satocc"


def desktop_dir() -> str:
    candidates = [os.path.join(os.path.expanduser("~"), "Desktop"),
                  os.path.join(os.environ.get("USERPROFILE", ""), "Desktop"),
                  os.path.join(os.environ.get("OneDrive", ""), "Desktop")]
    for path in candidates:
        if path and os.path.isdir(path):
            return path
    raise SystemExit("cannot locate the Desktop folder")


def pythonw() -> str:
    exe = sys.executable
    candidate = os.path.join(os.path.dirname(exe), "pythonw.exe")
    return candidate if os.path.exists(candidate) else exe


def app_version() -> str:
    try:
        sys.path.insert(0, ROOT)
        from satocc import __version__

        return __version__
    except Exception:
        return ""


def icon_dir() -> str:
    base = os.environ.get("LOCALAPPDATA") or os.path.join(
        os.path.expanduser("~"), "AppData", "Local")
    return os.path.join(base, ICON_DIR_NAME)


def install_icons() -> tuple[str, str]:
    """Copy the generated icons to a medium-integrity per-user directory."""
    assets = os.path.join(ROOT, "assets")
    ico_src = os.path.join(assets, "satocc.ico")
    png_src = os.path.join(assets, "satocc_icon.png")
    if not os.path.exists(ico_src):
        subprocess.run([sys.executable, os.path.join(ROOT, "scripts", "make_icon.py")],
                       check=True)
    target_dir = icon_dir()
    os.makedirs(target_dir, exist_ok=True)
    ico_dst = os.path.join(target_dir, "satocc.ico")
    png_dst = os.path.join(target_dir, "satocc_icon.png")
    shutil.copyfile(ico_src, ico_dst)
    if os.path.exists(png_src):
        shutil.copyfile(png_src, png_dst)
    # the copy normally inherits medium integrity from %LOCALAPPDATA%; make sure
    try:
        subprocess.run(["icacls", ico_dst, "/setintegritylevel", "Medium"],
                       capture_output=True, check=False)
        if os.path.exists(png_dst):
            subprocess.run(["icacls", png_dst, "/setintegritylevel", "Medium"],
                           capture_output=True, check=False)
    except OSError:
        pass
    return ico_dst, png_dst


def remove_stale_shortcuts(desktop: str, keep: str) -> list[str]:
    removed = []
    for name in os.listdir(desktop):
        lower = name.lower()
        if not lower.endswith(".lnk"):
            continue
        if not lower.startswith("satocc"):
            continue
        path = os.path.join(desktop, name)
        if os.path.abspath(path) == os.path.abspath(keep):
            continue
        try:
            os.remove(path)
            removed.append(path)
        except OSError:
            pass
    return removed


def read_shortcut(lnk_path: str) -> dict:
    ps = f"""
$ProgressPreference = 'SilentlyContinue'
$ws = New-Object -ComObject WScript.Shell
$lnk = $ws.CreateShortcut("{lnk_path}")
"TARGET=" + $lnk.TargetPath
"ARGS=" + $lnk.Arguments
"WORKDIR=" + $lnk.WorkingDirectory
"ICON=" + $lnk.IconLocation
"DESC=" + $lnk.Description
"""
    encoded = base64.b64encode(ps.encode("utf-16-le")).decode("ascii")
    result = subprocess.run(["powershell", "-NoProfile", "-EncodedCommand", encoded],
                            capture_output=True)
    text = result.stdout.decode("utf-8", errors="replace")
    info = {}
    for line in text.splitlines():
        key, _, value = line.partition("=")
        if key.strip().upper() in ("TARGET", "ARGS", "WORKDIR", "ICON", "DESC"):
            info[key.strip().lower()] = value
    return info


def main():
    ico_path, png_path = install_icons()
    target = pythonw()
    arguments = (f'-m satocc gui --data-dir "{os.path.join(ROOT, "data")}" '
                 f'--ephem "{os.path.join(ROOT, "data", "de421.bsp")}"')
    desktop = desktop_dir()
    lnk_path = os.path.join(desktop, SHORTCUT_NAME)
    version = app_version()
    title = f"satocc {version}".strip()
    description = (f"{title} — 卫星凌日/凌月带、过境预报、3D 轨道与星下点轨迹"
                   if version else "satocc — 卫星凌日/凌月带、过境与轨道预报")
    ps = f"""
$ProgressPreference = 'SilentlyContinue'
$ErrorActionPreference = 'Stop'
$ws = New-Object -ComObject WScript.Shell
$lnk = $ws.CreateShortcut("{lnk_path}")
$lnk.TargetPath = "{target}"
$lnk.Arguments = '{arguments}'
$lnk.WorkingDirectory = "{ROOT}"
$lnk.IconLocation = "{ico_path},0"
$lnk.Description = "{description}"
$lnk.WindowStyle = 1
$lnk.Save()
"""
    encoded = base64.b64encode(ps.encode("utf-16-le")).decode("ascii")
    result = subprocess.run(["powershell", "-NoProfile", "-EncodedCommand", encoded],
                            capture_output=True)
    for stream in (result.stdout, result.stderr):
        if stream:
            sys.stdout.write(stream.decode("utf-8", errors="replace"))
            sys.stdout.write("\n")
    if not os.path.exists(lnk_path):
        raise SystemExit("shortcut was not created")
    removed = remove_stale_shortcuts(desktop, lnk_path)
    # ask Explorer to pick up the new icon without a logoff
    try:
        subprocess.run(["ie4uinit.exe", "-show"], capture_output=True, check=False)
    except OSError:
        pass
    info = read_shortcut(lnk_path)
    print("shortcut   :", lnk_path)
    print("target     :", info.get("target", target))
    print("arguments  :", info.get("args", arguments))
    print("working dir:", info.get("workdir", ROOT))
    print("icon       :", info.get("icon", ico_path + ",0"))
    print("icon png   :", png_path)
    print("description:", info.get("desc", description))
    for path in removed:
        print("removed    :", path)
    print("desktop satocc shortcuts:", sum(
        1 for name in os.listdir(desktop)
        if name.lower().endswith(".lnk") and name.lower().startswith("satocc")))


if __name__ == "__main__":
    main()
