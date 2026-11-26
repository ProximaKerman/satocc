# -*- mode: python ; coding: utf-8 -*-
"""PyInstaller spec for the portable satocc release (onedir, console exe).

Build from the repository root::

    python -m PyInstaller packaging\\satocc.spec --noconfirm --distpath dist --workpath build

The bundled dataset is ``packaging/data_portable`` (see packaging/make_bundle.py);
it becomes ``<app>/_internal/data``, which is exactly what
``satocc.timebase.DEFAULT_DATA_DIR`` resolves to in a frozen build.
"""
import os

SPEC_DIR = SPECPATH if "SPECPATH" in globals() else os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(SPEC_DIR)
DATA = os.path.join(SPEC_DIR, "data_portable")

datas = [(DATA, "data"), (os.path.join(ROOT, "assets"), "assets")]

hiddenimports = [
    "matplotlib.backends.backend_tkagg",
    "matplotlib.backends._tkagg",
    "mpl_toolkits.mplot3d",
    "mpl_toolkits.mplot3d.art3d",
    "tkinter",
    "tkinter.ttk",
    "tkinter.filedialog",
    "tkinter.messagebox",
    "tkinter.scrolledtext",
    "jplephem",
    "jplephem.spk",
    "sgp4",
    "sgp4.api",
    "astropy_iers_data",
]

excludes = [
    "pytest",
    "IPython",
    "notebook",
    "jupyter",
    "scipy",
    "pandas",
    "numexpr",
    "setuptools",
    "pip",
    "matplotlib.tests",
    "numpy.f2py",
    "skyfield_data",
]

a = Analysis(
    [os.path.join(SPEC_DIR, "launcher.py")],
    pathex=[ROOT],
    binaries=[],
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=excludes,
    noarchive=False,
)

pyz = PYZ(a.pure, a.zipped_data)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="satocc",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=True,
    disable_windowed_traceback=False,
    icon=os.path.join(ROOT, "assets", "satocc.ico"),
)

coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=False,
    name="satocc",
)
