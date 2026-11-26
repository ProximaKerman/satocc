# -*- coding: utf-8 -*-
"""Tkinter desktop GUI for satocc — mouse/keyboard friendly.

Run with ``python -m satocc gui``.  The window embeds two matplotlib canvases
(global band map and alt-az sky chart), a pass table and a log; all heavy
computation runs in worker threads and the canvases are only touched from the
Tk main thread.
"""
from __future__ import annotations

import datetime as dt
import json
import math
import os
import queue
import sys

import numpy as np
import threading
import time
import traceback

import matplotlib

matplotlib.use("TkAgg")
from matplotlib.backends.backend_tkagg import (FigureCanvasTkAgg,  # noqa: E402
                                               NavigationToolbar2Tk)
from matplotlib.figure import Figure  # noqa: E402

import tkinter as tk  # noqa: E402
from tkinter import filedialog, messagebox, simpledialog, ttk  # noqa: E402

from . import (__version__, coords, orbit, output, panorama, passes as passes_mod,  # noqa: E402
               plot, terrain, timebase, tle, workflow)

APP_TITLE = f"satocc {__version__} — 卫星凌日/凌月带与过境预报"


def _icon_candidates() -> list[str]:
    """Icon files to try for the window/taskbar icon, best compatibility first."""
    paths: list[str] = []
    local = os.environ.get("LOCALAPPDATA")
    if local:  # medium-integrity copy installed by scripts/make_shortcut.py
        paths.extend([os.path.join(local, "satocc", "satocc.ico"),
                      os.path.join(local, "satocc", "satocc_icon.png")])
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    paths.extend([os.path.join(root, "assets", "satocc.ico"),
                  os.path.join(root, "assets", "satocc_icon.png")])
    meipass = getattr(sys, "_MEIPASS", None)
    if meipass:
        paths.extend([os.path.join(meipass, "assets", "satocc.ico"),
                      os.path.join(meipass, "assets", "satocc_icon.png")])
    return [path for path in paths if path and os.path.exists(path)]


def apply_window_icon(root: tk.Tk) -> str | None:
    """Give the Tk window the satocc icon (title bar / taskbar)."""
    for path in _icon_candidates():
        try:
            if path.lower().endswith(".ico"):
                root.iconbitmap(default=path)
                return path
            image = tk.PhotoImage(file=path)
            root.iconphoto(True, image)
            root._satocc_icon = image  # keep a reference alive
            return path
        except Exception:
            continue
    return None


#: terrain data sources offered in the GUI (key, label)
DEM_SOURCES = (("skadi", "SRTM 1″（默认）"), ("terrarium", "AWS Terrarium"))

#: orbit-data sources offered in the GUI
EPHEM_TLE = "TLE（CelesTrak，自动缓存）"
EPHEM_ISS_OEM = "官方 OEM：ISS（NASA/JSC）"
EPHEM_CSS_OEM = "官方 OEM：中国空间站（CMSEO）"
EPHEM_LOCAL_OEM = "本地 OEM 文件…"
EPHEM_SOURCES = (EPHEM_TLE, EPHEM_ISS_OEM, EPHEM_CSS_OEM, EPHEM_LOCAL_OEM)
#: GUI label -> ``tle.OFFICIAL_OEMS`` key
EPHEM_OFFICIAL = {EPHEM_ISS_OEM: "iss", EPHEM_CSS_OEM: "css"}

#: merged "轨道" page: 3-D orbit vs 2-D ground track
ORBIT_VIEW_3D = "3D 轨道（可旋转 / 时间可播放）"
ORBIT_VIEW_2D = "2D 星下点轨迹（动画）"
FRAME_ECI = "地心惯性系 ECI"
FRAME_ECEF = "地心地固系 ECEF"
#: merged "天空轨迹" page: polar chart / panorama / occultation close-up
SKY_POLAR = "天空轨迹（圆形）"
SKY_PANO = "全景图"
SKY_ZOOM = "凌越局部放大"
#: "全球凌带图" page: global overview vs. local map around the selected site
MAP_VIEW_GLOBAL = "全球凌带图"
MAP_VIEW_LOCAL = "局部凌带图（观测点附近）"
ZOOM_FRAME_HORIZON = "地平（天顶朝上）"
ZOOM_FRAME_CELESTIAL = "天球（北天极朝上）"
ZOOM_FRAME_HORIZON_MIRROR = "地平 + 镜像（望远镜正像镜/对角线）"
ZOOM_FRAME_CELESTIAL_MIRROR = "天球 + 镜像"


class SatoccApp:
    def __init__(self, root: tk.Tk, data_dir: str | None = None, ephem: str | None = None):
        self.root = root
        self.data_dir = os.path.abspath(data_dir or timebase.DEFAULT_DATA_DIR)
        self.ephem_arg = ephem
        plot.configure_fonts()
        self.ts = None
        self.eph = None
        self.ephem_path = None
        self.dataset = None
        self.bands: list = []
        self.passes: list = []
        self.sky_tracks: list = []
        self.horizon: dict | None = None
        self.site: passes_mod.Site | None = None
        self.worker: threading.Thread | None = None
        self.queue: queue.Queue = queue.Queue()
        self._export_dir = os.path.abspath("out")
        self._last_meta: dict = {}
        self._sky_context = None
        self._pano_context = None
        self._site_artists = []
        self._site_marker_visible = True
        self.orbit_view_mode = "3d"
        self.sky_view_mode = SKY_POLAR
        self.zoom_frame_var = tk.StringVar(value=ZOOM_FRAME_HORIZON)
        self._orbit_samples = None
        self._orbit_tz = 0.0
        self._orbit_context = None
        self._orbit3d_view = None
        self._ground_anim = None
        self._orbit_index = 0
        self._orbit_playing = False
        self._orbit_after_id = None
        self._orbit_slider_guard = False
        self._overall_active = False
        self._overall_window = (0.0, 1.0)
        self._active_record = None
        self._item_progress_last = {}
        self._item_progress_values = {}
        self._item_progress_draw_at = {}
        self._item_done = set()
        self._worker_local = threading.local()
        self._build_ui()
        self.notebook.bind("<<NotebookTabChanged>>",
                           lambda e: self._redraw_visible_progress(force=True))
        self._load_site_presets()
        self._refresh_sky_options()
        self.root.after(120, self._poll_queue)
        self._start_worker("初始化时间系统与星历…", self._task_open_core)

    # ------------------------------------------------------------------
    # UI construction
    # ------------------------------------------------------------------
    def _build_ui(self):
        root = self.root
        root.title(APP_TITLE)
        root.geometry("1380x900")
        root.minsize(1150, 760)
        try:
            root.state("zoomed")
        except Exception:
            pass
        self._build_menu()

        main = ttk.Frame(root)
        # use grid (not pack) for the top-level layout: the status bar must keep
        # its row reserved from the very first layout pass, otherwise the
        # progress bar only appears after the next re-layout (e.g. tab switch)
        root.columnconfigure(0, weight=1)
        root.rowconfigure(0, weight=1)
        main.grid(row=0, column=0, sticky="nsew")
        main.columnconfigure(1, weight=1)
        main.rowconfigure(0, weight=1)

        # left panel is scrollable: the input column (satellite + site + DEM +
        # time + options + actions) does not always fit on a 1080p screen
        left_outer = ttk.Frame(main)
        left_outer.grid(row=0, column=0, sticky="nsw")
        left_outer.rowconfigure(0, weight=1)
        self.left_canvas = tk.Canvas(left_outer, borderwidth=0, highlightthickness=0,
                                     width=300)
        left_scroll = ttk.Scrollbar(left_outer, orient="vertical",
                                    command=self.left_canvas.yview)
        self.left_canvas.configure(yscrollcommand=left_scroll.set)
        left_scroll.grid(row=0, column=1, sticky="ns")
        self.left_canvas.grid(row=0, column=0, sticky="ns")
        left = ttk.Frame(self.left_canvas, padding=(8, 6))
        left_window = self.left_canvas.create_window((0, 0), window=left, anchor="nw")
        left.columnconfigure(0, weight=1)

        def _on_left_configure(_event=None):
            self.left_canvas.configure(scrollregion=self.left_canvas.bbox("all"))

        def _on_canvas_configure(event):
            self.left_canvas.itemconfigure(left_window, width=event.width)

        left.bind("<Configure>", _on_left_configure)
        self.left_canvas.bind("<Configure>", _on_canvas_configure)

        def _on_wheel(event):
            if self.left_canvas.winfo_height() < left.winfo_reqheight():
                self.left_canvas.yview_scroll(int(-1 * (event.delta / 120)), "units")

        left.bind("<Enter>", lambda _e: self.root.bind_all("<MouseWheel>", _on_wheel))
        left.bind("<Leave>", lambda _e: self.root.unbind_all("<MouseWheel>"))

        right = ttk.Frame(main, padding=(4, 6, 8, 6))
        right.grid(row=0, column=1, sticky="nsew")
        right.columnconfigure(0, weight=1)
        right.rowconfigure(0, weight=1)

        self._build_target_box(left, row=0)
        self._build_site_box(left, row=1)
        self._build_time_box(left, row=2)
        self._build_options_box(left, row=3)
        self._build_actions_box(left, row=4)
        self._build_notebook(right)

        status = ttk.Frame(root, padding=(8, 3))
        status.grid(row=1, column=0, sticky="ew")
        self.progress_var = tk.StringVar(value="")
        ttk.Label(status, textvariable=self.progress_var, width=22, anchor="e").pack(
            side="right", padx=(6, 0))
        self.progress = ttk.Progressbar(status, mode="determinate", maximum=100.0,
                                        length=230)
        self.progress.pack(side="right", padx=(6, 0))
        self.status_var = tk.StringVar(value="就绪")
        ttk.Label(status, textvariable=self.status_var, anchor="w").pack(
            side="left", fill="x", expand=True)

    def _build_menu(self):
        menubar = tk.Menu(self.root)
        file_menu = tk.Menu(menubar, tearoff=0)
        file_menu.add_command(label="保存结果（GeoJSON/CSV/KML/JSON）", accelerator="Ctrl+S",
                              command=self._save_results)
        file_menu.add_command(label="导出凌带 KML…", accelerator="Ctrl+K",
                              command=self._save_band_kml)
        file_menu.add_command(label="保存当前图…", command=self._save_current_figure)
        file_menu.add_separator()
        file_menu.add_command(label="退出", command=self.root.destroy)
        menubar.add_cascade(label="文件", menu=file_menu)
        run_menu = tk.Menu(menubar, tearoff=0)
        run_menu.add_command(label="计算全球凌带", accelerator="Ctrl+B", command=self._run_bands)
        run_menu.add_command(label="计算本地过境 / 天空轨迹", accelerator="F5",
                             command=self._run_passes)
        run_menu.add_command(label="轨道展示（3D 轨道 + 星下点轨迹）", accelerator="F6",
                             command=self._run_orbit)
        menubar.add_cascade(label="计算", menu=run_menu)
        help_menu = tk.Menu(menubar, tearoff=0)
        help_menu.add_command(label="关于", command=self._about)
        menubar.add_cascade(label="帮助", menu=help_menu)
        self.root.config(menu=menubar)
        self.root.bind("<Control-s>", lambda e: self._save_results())
        self.root.bind("<Control-k>", lambda e: self._save_band_kml())
        self.root.bind("<Control-b>", lambda e: self._run_bands())
        self.root.bind("<F5>", lambda e: self._run_passes())
        self.root.bind("<F6>", lambda e: self._run_orbit())

    # -- input panels ---------------------------------------------------
    def _build_target_box(self, parent, row):
        box = ttk.LabelFrame(parent, text="目标卫星", padding=4)
        box.grid(row=row, column=0, sticky="ew", pady=(0, 4))
        box.columnconfigure(1, weight=1)
        ttk.Label(box, text="NORAD 编号").grid(row=0, column=0, sticky="w")
        self.norad_var = tk.StringVar(value="25544")
        self.norad_entry = ttk.Entry(box, textvariable=self.norad_var, width=12)
        self.norad_entry.grid(row=0, column=1, sticky="w", padx=(6, 4))
        quick = ttk.Frame(box)
        quick.grid(row=0, column=2, sticky="e")
        ttk.Button(quick, text="ISS", width=5, command=lambda: self.norad_var.set("25544")).pack(
            side="left")
        ttk.Button(quick, text="CSS", width=5, command=lambda: self.norad_var.set("48274")).pack(
            side="left", padx=(3, 0))
        self.refresh_btn = ttk.Button(box, text="刷新 TLE", command=self._refresh_tle)
        self.refresh_btn.grid(row=1, column=0, columnspan=3, sticky="ew", pady=(5, 0))
        ttk.Label(box, text="星历来源").grid(row=2, column=0, sticky="w", pady=(5, 0))
        self.ephem_source_var = tk.StringVar(value=EPHEM_TLE)
        self.ephem_combo = ttk.Combobox(box, textvariable=self.ephem_source_var,
                                        values=list(EPHEM_SOURCES), state="readonly",
                                        width=24)
        self.ephem_combo.grid(row=2, column=1, columnspan=2, sticky="ew", padx=(6, 0),
                              pady=(5, 0))
        self.ephem_combo.bind("<<ComboboxSelected>>", lambda e: self._on_ephem_source())
        oem_row = ttk.Frame(box)
        oem_row.grid(row=3, column=0, columnspan=3, sticky="ew", pady=(3, 0))
        oem_row.columnconfigure(0, weight=1)
        self.oem_path_var = tk.StringVar(value="")
        self.oem_entry = ttk.Entry(oem_row, textvariable=self.oem_path_var, state="disabled")
        self.oem_entry.grid(row=0, column=0, sticky="ew")
        self.oem_btn = ttk.Button(oem_row, text="…", width=3, state="disabled",
                                  command=self._choose_oem)
        self.oem_btn.grid(row=0, column=1)
        self.tle_info_var = tk.StringVar(value="TLE：未加载")
        ttk.Label(box, textvariable=self.tle_info_var, foreground="#666666").grid(
            row=4, column=0, columnspan=3, sticky="w", pady=(4, 0))

    def _build_site_box(self, parent, row):
        box = ttk.LabelFrame(parent, text="观测点", padding=4)
        box.grid(row=row, column=0, sticky="ew", pady=(0, 4))
        box.columnconfigure(1, weight=1)
        ttk.Label(box, text="纬度").grid(row=0, column=0, sticky="w")
        self.lat_var = tk.StringVar(value="39.9042")
        ttk.Entry(box, textvariable=self.lat_var, width=16).grid(row=0, column=1, sticky="ew",
                                                                 padx=(6, 0))
        ttk.Label(box, text="经度").grid(row=1, column=0, sticky="w")
        self.lon_var = tk.StringVar(value="116.4074")
        ttk.Entry(box, textvariable=self.lon_var, width=16).grid(row=1, column=1, sticky="ew",
                                                                 padx=(6, 0))
        ttk.Label(box, text="可输入 39.9042 或 39°54′15.1″N",
                  foreground="#666666").grid(row=2, column=0, columnspan=2, sticky="w",
                                             pady=(1, 0))
        ttk.Label(box, text="海拔 m").grid(row=3, column=0, sticky="w")
        self.elev_var = tk.StringVar(value="")
        ttk.Entry(box, textvariable=self.elev_var, width=16).grid(row=3, column=1, sticky="ew",
                                                                  padx=(6, 0))
        city = ttk.Frame(box)
        city.grid(row=4, column=0, columnspan=2, sticky="w", pady=(4, 0))
        for name, lat, lon in (("北京", "39.9042", "116.4074"), ("上海", "31.2304", "121.4737"),
                               ("深圳", "22.5431", "114.0579"), ("乌鲁木齐", "43.8256", "87.6168")):
            ttk.Button(city, text=name, width=7,
                       command=lambda la=lat, lo=lon, nm=name: (
                           self.lat_var.set(la), self.lon_var.set(lo),
                           self.site_name_var.set(nm))).pack(
                side="left", padx=(0, 3))
        name_row = ttk.Frame(box)
        name_row.grid(row=5, column=0, columnspan=2, sticky="ew", pady=(4, 0))
        name_row.columnconfigure(1, weight=1)
        ttk.Label(name_row, text="站名").grid(row=0, column=0, sticky="w")
        self.site_name_var = tk.StringVar(value="")
        ttk.Entry(name_row, textvariable=self.site_name_var, width=16).grid(
            row=0, column=1, sticky="ew", padx=(6, 0))
        self.terrain_var = tk.BooleanVar(value=True)
        ttk.Checkbutton(box, text="使用 DEM 地形遮挡", variable=self.terrain_var).grid(
            row=6, column=0, columnspan=2, sticky="w", pady=(4, 0))
        dem_row = ttk.Frame(box)
        dem_row.grid(row=7, column=0, columnspan=2, sticky="ew")
        dem_row.columnconfigure(1, weight=1)
        ttk.Label(dem_row, text="地形源").grid(row=0, column=0, sticky="w")
        self.dem_source_var = tk.StringVar(value=DEM_SOURCES[0][1])
        self.dem_source_combo = ttk.Combobox(
            dem_row, state="readonly", width=13,
            values=[label for _, label in DEM_SOURCES],
            textvariable=self.dem_source_var)
        self.dem_source_combo.grid(row=0, column=1, sticky="ew", padx=(6, 0))
        self.dem_source_combo.bind("<<ComboboxSelected>>", lambda e: self._toggle_dem_zoom())
        r = ttk.Frame(box)
        r.grid(row=8, column=0, columnspan=2, sticky="w")
        ttk.Label(r, text="地形半径 km").pack(side="left")
        self.dem_radius_var = tk.StringVar(value="30")
        ttk.Spinbox(r, from_=5, to=120, increment=5, textvariable=self.dem_radius_var,
                    width=5).pack(side="left", padx=(5, 6))
        ttk.Label(r, text="缩放 z").pack(side="left")
        self.dem_zoom_var = tk.StringVar(value="13")
        self.dem_zoom_spin = ttk.Spinbox(r, from_=11, to=15, increment=1,
                                         textvariable=self.dem_zoom_var, width=4,
                                         state="disabled")
        self.dem_zoom_spin.pack(side="left", padx=(5, 0))
        ttk.Label(box, text="左键选点，右键删除观测点标记",
                  foreground="#1f6feb").grid(row=9, column=0, columnspan=2, sticky="w",
                                             pady=(3, 0))
        presets = ttk.Frame(box)
        presets.grid(row=10, column=0, columnspan=2, sticky="ew", pady=(4, 0))
        ttk.Label(presets, text="常用点").pack(side="left")
        self.site_preset_var = tk.StringVar(value="")
        self.site_preset_combo = ttk.Combobox(
            presets, textvariable=self.site_preset_var, state="readonly",
            width=11, postcommand=self._refresh_site_presets)
        self.site_preset_combo.pack(side="left", padx=(4, 3))
        self.site_preset_combo.bind("<<ComboboxSelected>>",
                                    lambda e: self._apply_site_preset())
        ttk.Button(presets, text="保存", width=4,
                   command=self._save_site_preset).pack(side="left")
        ttk.Button(presets, text="删除", width=4,
                   command=self._delete_site_preset).pack(side="left", padx=(3, 0))

    def _toggle_dem_zoom(self):
        """The zoom level only matters for the terrarium tile source."""
        source = self._dem_source_key()
        self.dem_zoom_spin.configure(state="normal" if source == "terrarium" else "disabled")

    def _dem_source_key(self) -> str:
        label = self.dem_source_var.get()
        for key, text in DEM_SOURCES:
            if text == label:
                return key
        return "skadi"

    def _build_time_box(self, parent, row):
        box = ttk.LabelFrame(parent, text="时间窗口", padding=4)
        box.grid(row=row, column=0, sticky="ew", pady=(0, 4))
        box.columnconfigure(1, weight=1)
        ttk.Label(box, text="日期").grid(row=0, column=0, sticky="w")
        self.date_var = tk.StringVar(value=dt.date.today().isoformat())
        ttk.Entry(box, textvariable=self.date_var, width=12).grid(row=0, column=1, sticky="ew",
                                                                  padx=(6, 0))
        ttk.Label(box, text="天数").grid(row=1, column=0, sticky="w")
        self.days_var = tk.StringVar(value="1")
        ttk.Spinbox(box, from_=1, to=30, textvariable=self.days_var, width=6).grid(
            row=1, column=1, sticky="w", padx=(6, 0))
        ttk.Label(box, text="时区").grid(row=1, column=2, sticky="e", padx=(8, 0))
        self.tz_var = tk.StringVar(value="8")
        ttk.Spinbox(box, from_=-12, to=14, increment=1, textvariable=self.tz_var, width=5).grid(
            row=1, column=3, sticky="e")
        self.body_var = tk.StringVar(value="moon")
        body_row = ttk.Frame(box)
        body_row.grid(row=2, column=0, columnspan=4, sticky="w", pady=(4, 0))
        ttk.Label(body_row, text="天体：").pack(side="left")
        ttk.Radiobutton(body_row, text="月球（凌月）", value="moon",
                        variable=self.body_var).pack(side="left")
        ttk.Radiobutton(body_row, text="太阳（凌日）", value="sun",
                        variable=self.body_var).pack(side="left", padx=(8, 0))
        self.min_alt_var = tk.StringVar(value="10")
        alt_row = ttk.Frame(box)
        alt_row.grid(row=3, column=0, columnspan=4, sticky="w")
        ttk.Label(alt_row, text="过境最低高度角 °").pack(side="left")
        ttk.Spinbox(alt_row, from_=0, to=60, increment=5, textvariable=self.min_alt_var,
                    width=6).pack(side="left", padx=(5, 0))
        self.forecast_var = tk.StringVar(value="可用预报时段：加载 TLE/OEM 后显示")
        ttk.Label(box, textvariable=self.forecast_var, foreground="#666666",
                  wraplength=330).grid(row=4, column=0, columnspan=4,
                                       sticky="w", pady=(3, 0))

    def _build_options_box(self, parent, row):
        box = ttk.LabelFrame(parent, text="计算参数", padding=4)
        box.grid(row=row, column=0, sticky="ew", pady=(0, 4))
        ttk.Label(box, text="凌带步长 s").grid(row=0, column=0, sticky="w")
        self.step_var = tk.StringVar(value="1")
        ttk.Spinbox(box, from_=0.25, to=10, increment=0.25, textvariable=self.step_var,
                    width=5).grid(row=0, column=1, sticky="w", padx=(4, 8))
        ttk.Label(box, text="卫星半径 m").grid(row=0, column=2, sticky="w")
        self.sat_radius_var = tk.StringVar(value="25")
        ttk.Spinbox(box, from_=0, to=100, increment=5, textvariable=self.sat_radius_var,
                    width=5).grid(row=0, column=3, sticky="w", padx=(4, 0))
        ttk.Label(box, text="轨道圈数").grid(row=1, column=0, sticky="w", pady=(4, 0))
        self.orbit_turns_var = tk.StringVar(value="1")
        ttk.Spinbox(box, from_=0.5, to=1000, increment=0.5,
                    textvariable=self.orbit_turns_var,
                    width=6).grid(row=1, column=1, sticky="w", padx=(4, 8),
                                  pady=(4, 0))
        ttk.Button(box, text="整段", width=4,
                   command=self._set_full_orbit_turns).grid(
                       row=1, column=2, sticky="w", pady=(4, 0))
        ttk.Label(box, text="（可覆盖整个预报时段）", foreground="#666666").grid(
            row=1, column=3, sticky="w", pady=(4, 0))

    def _build_actions_box(self, parent, row):
        box = ttk.LabelFrame(parent, text="操作", padding=4)
        box.grid(row=row, column=0, sticky="ew")
        box.columnconfigure(0, weight=1)
        box.columnconfigure(1, weight=1)
        self.btn_all = ttk.Button(
            box, text="一键计算  (Ctrl+B)",
            command=self._run_all)
        self.btn_all.grid(row=0, column=0, columnspan=2, sticky="ew", pady=(0, 1))
        self.btn_bands = self.btn_all
        self.btn_passes = self.btn_all
        self.btn_orbit = self.btn_all
        ttk.Label(box, text="（更改坐标/日期后，再点一次即可整套重出）",
                  foreground="#666666").grid(row=1, column=0, columnspan=2,
                                             sticky="w", pady=(2, 2))
        self.btn_kml = ttk.Button(box, text="导出 KML  (Ctrl+K)",
                                  command=self._save_band_kml)
        self.btn_kml.grid(row=2, column=0, sticky="ew", pady=1, padx=(0, 1))
        self.btn_save = ttk.Button(box, text="保存结果  (Ctrl+S)", command=self._save_results)
        self.btn_save.grid(row=2, column=1, sticky="ew", pady=1, padx=(1, 0))

    # -- right side -----------------------------------------------------
    def _build_notebook(self, parent):
        self.notebook = ttk.Notebook(parent)
        self.notebook.grid(row=0, column=0, sticky="nsew")

        # ================================================================
        # 1. 轨道：3D 完整轨道 + 2D 星下点轨迹（同一页，可切换）
        # ================================================================
        tab_orbit = ttk.Frame(self.notebook)
        self.notebook.add(tab_orbit, text="轨道")
        tab_orbit.rowconfigure(2, weight=1)
        tab_orbit.columnconfigure(0, weight=1)
        orbit_top = ttk.Frame(tab_orbit, padding=(4, 4))
        orbit_top.grid(row=0, column=0, sticky="ew")
        orbit_row1 = ttk.Frame(orbit_top)
        orbit_row1.pack(fill="x")
        ttk.Label(orbit_row1, text="显示：").pack(side="left")
        self.orbit_view_var = tk.StringVar(value=ORBIT_VIEW_3D)
        self.orbit_view_combo = ttk.Combobox(
            orbit_row1, textvariable=self.orbit_view_var, state="readonly",
            values=[ORBIT_VIEW_3D, ORBIT_VIEW_2D], width=25)
        self.orbit_view_combo.pack(side="left", padx=(2, 10))
        self.orbit_view_combo.bind("<<ComboboxSelected>>",
                                   lambda e: self._on_orbit_view_changed())
        ttk.Label(orbit_row1, text="参考系：").pack(side="left")
        self.orbit_frame_var = tk.StringVar(value=FRAME_ECI)
        self.orbit_frame_combo = ttk.Combobox(
            orbit_row1, textvariable=self.orbit_frame_var, state="readonly",
            values=[FRAME_ECI, FRAME_ECEF], width=18)
        self.orbit_frame_combo.pack(side="left", padx=(2, 10))
        self.orbit_frame_combo.bind("<<ComboboxSelected>>",
                                    lambda e: self._on_orbit_frame_changed())
        ttk.Label(orbit_row1, text="轨道圈数：").pack(side="left")
        ttk.Spinbox(orbit_row1, from_=0.5, to=1000, increment=0.5, width=5,
                    textvariable=self.orbit_turns_var).pack(side="left",
                                                           padx=(2, 6))
        ttk.Button(orbit_row1, text="整段", width=4,
                   command=self._set_full_orbit_turns).pack(side="left")
        ttk.Button(orbit_row1, text="重新计算",
                   command=self._redraw_orbit_tab).pack(side="left")
        ttk.Label(orbit_row1, text="（左侧 ③ 按钮计算；3D 可拖动旋转，遮挡实时更新）",
                  foreground="#666666").pack(side="left", padx=(8, 0))

        orbit_row2 = ttk.Frame(orbit_top)
        orbit_row2.pack(fill="x", pady=(3, 0))
        self.orbit_play_btn = ttk.Button(orbit_row2, text="▶ 播放", width=8,
                                         state="disabled",
                                         command=self._orbit_play_toggle)
        self.orbit_play_btn.pack(side="left")
        ttk.Label(orbit_row2, text="速度").pack(side="left", padx=(8, 2))
        self.orbit_speed_var = tk.StringVar(value="1×")
        ttk.Combobox(orbit_row2, textvariable=self.orbit_speed_var,
                     values=["0.5×", "1×", "2×", "4×"], width=4,
                     state="readonly").pack(side="left")
        self.orbit_slider = ttk.Scale(orbit_row2, from_=0.0, to=1.0,
                                      orient="horizontal", length=250,
                                      command=self._on_orbit_slider)
        self.orbit_slider.pack(side="left", padx=(8, 6), fill="x", expand=True)
        self.orbit_time_var = tk.StringVar(value="（尚未计算轨道）")
        ttk.Label(orbit_row2, textvariable=self.orbit_time_var,
                  width=42).pack(side="left")
        ttk.Button(orbit_row2, text="导出 2D 动画 GIF…",
                   command=self._export_ground_gif).pack(side="right")

        orbit_holder = ttk.Frame(tab_orbit)
        orbit_holder.grid(row=2, column=0, sticky="nsew")
        orbit_holder.rowconfigure(0, weight=1)
        orbit_holder.columnconfigure(0, weight=1)
        self._orbit_holder = orbit_holder

        # -- 3D canvas ---------------------------------------------------
        self.orbit3d_frame = ttk.Frame(orbit_holder)
        self.orbit3d_frame.grid(row=0, column=0, sticky="nsew")
        self.orbit3d_frame.rowconfigure(0, weight=1)
        self.orbit3d_frame.columnconfigure(0, weight=1)
        self.orbit3d_fig = Figure(figsize=(10.0, 7.6), dpi=100)
        self.orbit3d_ax = self.orbit3d_fig.add_subplot(111, projection="3d")
        self.orbit3d_ax.text2D(0.5, 0.5, "计算后在此显示 3D 完整轨道\n"
                                         "（可旋转；卫星位置可播放/拖动时间条）",
                               ha="center", va="center", fontsize=12,
                               color="#667788",
                               transform=self.orbit3d_ax.transAxes)
        self.orbit3d_ax.set_axis_off()
        self.orbit3d_canvas = FigureCanvasTkAgg(self.orbit3d_fig,
                                                master=self.orbit3d_frame)
        self.orbit3d_canvas.get_tk_widget().grid(row=0, column=0, sticky="nsew")
        orbit3d_tb = ttk.Frame(self.orbit3d_frame)
        orbit3d_tb.grid(row=1, column=0, sticky="ew")
        self.orbit3d_toolbar = NavigationToolbar2Tk(self.orbit3d_canvas,
                                                    orbit3d_tb)
        self.orbit3d_toolbar.update()

        # -- 2D canvas ---------------------------------------------------
        self.ground_frame = ttk.Frame(orbit_holder)
        self.ground_frame.grid(row=0, column=0, sticky="nsew")
        self.ground_frame.rowconfigure(0, weight=1)
        self.ground_frame.columnconfigure(0, weight=1)
        self.ground_fig = Figure(figsize=(12.6, 7.4), dpi=100)
        self.ground_ax = self.ground_fig.add_subplot(111)
        self.ground_ax.text(0.5, 0.5, "计算后在此显示 2D 星下点轨迹动画\n"
                                      "（昼夜分界随时间移动；虚线 = 该时刻在地影中）",
                            ha="center", va="center", fontsize=12,
                            color="#667788",
                            transform=self.ground_ax.transAxes)
        self.ground_ax.set_axis_off()
        self.ground_canvas = FigureCanvasTkAgg(self.ground_fig,
                                               master=self.ground_frame)
        self.ground_canvas.get_tk_widget().grid(row=0, column=0, sticky="nsew")
        ground_tb = ttk.Frame(self.ground_frame)
        ground_tb.grid(row=1, column=0, sticky="ew")
        self.ground_toolbar = NavigationToolbar2Tk(self.ground_canvas,
                                                   ground_tb)
        self.ground_toolbar.update()
        self.ground_frame.grid_remove()       # default: 3D view

        # ================================================================
        # 2. 天空轨迹：圆形天顶图 / 全景图 / 凌越局部放大（同一页）
        # ================================================================
        tab_sky = ttk.Frame(self.notebook)
        self.notebook.add(tab_sky, text="天空轨迹")
        tab_sky.rowconfigure(2, weight=1)
        tab_sky.columnconfigure(0, weight=1)
        sky_top = ttk.Frame(tab_sky, padding=(4, 4))
        sky_top.grid(row=0, column=0, sticky="ew")
        ttk.Label(sky_top, text="显示：").pack(side="left")
        self.sky_view_var = tk.StringVar(value=SKY_POLAR)
        self.sky_view_combo = ttk.Combobox(
            sky_top, textvariable=self.sky_view_var, state="readonly",
            values=[SKY_POLAR, SKY_PANO], width=20)
        self.sky_view_combo.pack(side="left", padx=(2, 10))
        self.sky_view_combo.bind("<<ComboboxSelected>>",
                                 lambda e: self._on_sky_view_changed())
        ttk.Label(sky_top, text="显示过境：").pack(side="left")
        self.pass_combo = ttk.Combobox(sky_top, state="readonly", width=42,
                                       values=["（先计算本地过境）"])
        self.pass_combo.pack(side="left", padx=(4, 8))
        self.pass_combo.bind("<<ComboboxSelected>>", lambda e: self._redraw_all())
        ttk.Button(sky_top, text="重绘",
                   command=self._redraw_sky_tab).pack(side="left")
        ttk.Label(sky_top, text="局部图取向：").pack(side="left", padx=(8, 0))
        self.zoom_frame_combo = ttk.Combobox(
            sky_top, textvariable=self.zoom_frame_var, state="readonly",
            values=[ZOOM_FRAME_HORIZON, ZOOM_FRAME_CELESTIAL,
                    ZOOM_FRAME_HORIZON_MIRROR, ZOOM_FRAME_CELESTIAL_MIRROR],
            width=18)
        self.zoom_frame_combo.pack(side="left", padx=(2, 8))
        self.zoom_frame_combo.bind("<<ComboboxSelected>>",
                                   lambda e: self._on_zoom_frame_changed())
        ttk.Label(sky_top, text="（局部放大仅在有凌事件时出现）",
                  foreground="#666666").pack(side="left", padx=(8, 0))

        sky_holder = ttk.Frame(tab_sky)
        sky_holder.grid(row=2, column=0, sticky="nsew")
        sky_holder.rowconfigure(0, weight=1)
        sky_holder.columnconfigure(0, weight=1)
        self._sky_holder = sky_holder

        self.sky_frame = ttk.Frame(sky_holder)
        self.sky_frame.grid(row=0, column=0, sticky="nsew")
        self.sky_frame.rowconfigure(0, weight=1)
        self.sky_frame.columnconfigure(0, weight=1)
        self.sky_fig = Figure(figsize=(7.4, 7.6), dpi=100)
        self.sky_ax = self.sky_fig.add_subplot(111)
        self.sky_ax.text(0.5, 0.5, "计算本地过境后在此显示天空轨迹图\n"
                                   "（含 SRTM 地形遮挡与凌事件标记）",
                         ha="center", va="center", fontsize=11, color="#667788",
                         transform=self.sky_ax.transAxes)
        self.sky_ax.set_axis_off()
        self.sky_canvas = FigureCanvasTkAgg(self.sky_fig, master=self.sky_frame)
        self.sky_canvas.get_tk_widget().grid(row=0, column=0, sticky="nsew")
        sky_tb = ttk.Frame(self.sky_frame)
        sky_tb.grid(row=1, column=0, sticky="ew")
        self.sky_toolbar = NavigationToolbar2Tk(self.sky_canvas, sky_tb)
        self.sky_toolbar.update()

        self.pano_frame = ttk.Frame(sky_holder)
        self.pano_frame.grid(row=0, column=0, sticky="nsew")
        self.pano_frame.rowconfigure(0, weight=1)
        self.pano_frame.columnconfigure(0, weight=1)
        self.pano_fig = Figure(figsize=(12.6, 7.4), dpi=100)
        self.pano_ax = self.pano_fig.add_subplot(111)
        self.pano_ax.text(0.5, 0.5, "计算本地过境后在此显示参考图式全景天空轨迹\n"
                                    "（昼夜背景；含地形剖面、事件表与站点高程地形图）",
                          ha="center", va="center", fontsize=11,
                          color="#667788",
                          transform=self.pano_ax.transAxes)
        self.pano_ax.set_axis_off()
        self.pano_canvas = FigureCanvasTkAgg(self.pano_fig, master=self.pano_frame)
        self.pano_canvas.get_tk_widget().grid(row=0, column=0, sticky="nsew")
        pano_tb = ttk.Frame(self.pano_frame)
        pano_tb.grid(row=1, column=0, sticky="ew")
        self.pano_toolbar = NavigationToolbar2Tk(self.pano_canvas, pano_tb)
        self.pano_toolbar.update()
        self.pano_frame.grid_remove()

        self.zoom_frame = ttk.Frame(sky_holder)
        self.zoom_frame.grid(row=0, column=0, sticky="nsew")
        self.zoom_frame.rowconfigure(0, weight=1)
        self.zoom_frame.columnconfigure(0, weight=1)
        self.zoom_fig = Figure(figsize=(8.2, 8.2), dpi=100)
        self.zoom_ax = self.zoom_fig.add_subplot(111)
        self.zoom_ax.text(0.5, 0.5, "计算本地过境后在此显示「凌越局部放大图」\n"
                                    "（仅含凌事件的过境才有此选项）",
                          ha="center", va="center", fontsize=11,
                          color="#667788",
                          transform=self.zoom_ax.transAxes)
        self.zoom_ax.set_axis_off()
        self.zoom_canvas = FigureCanvasTkAgg(self.zoom_fig, master=self.zoom_frame)
        self.zoom_canvas.get_tk_widget().grid(row=0, column=0, sticky="nsew")
        zoom_tb = ttk.Frame(self.zoom_frame)
        zoom_tb.grid(row=1, column=0, sticky="ew")
        self.zoom_toolbar = NavigationToolbar2Tk(self.zoom_canvas, zoom_tb)
        self.zoom_toolbar.update()
        self.zoom_frame.grid_remove()

        # ================================================================
        # 2b. 地形图：观测点卫星出现方位地形判读图（v0.8）
        # ================================================================
        tab_terrain = ttk.Frame(self.notebook)
        self.notebook.add(tab_terrain, text="地形图")
        tab_terrain.rowconfigure(1, weight=1)
        tab_terrain.columnconfigure(0, weight=1)
        terrain_ctrl = ttk.Frame(tab_terrain, padding=(4, 4))
        terrain_ctrl.grid(row=0, column=0, sticky="ew")
        ttk.Label(terrain_ctrl, text="地形半径 km：").pack(side="left")
        ttk.Spinbox(terrain_ctrl, from_=5, to=120, increment=5, width=5,
                    textvariable=self.dem_radius_var).pack(side="left",
                                                           padx=(2, 8))
        ttk.Button(terrain_ctrl, text="重绘地形图",
                   command=self._redraw_terrain_tab).pack(side="left")
        ttk.Button(terrain_ctrl, text="下载/刷新地形数据",
                   command=self._start_dem_download).pack(side="left", padx=(8, 0))
        ttk.Label(terrain_ctrl,
                  text="（地形数据首次下载较慢；下载完成后重算本地过境即可使用地形遮挡）",
                  foreground="#666666").pack(side="left", padx=(8, 0))
        self.terrain_fig = Figure(figsize=(16.2, 10.5), dpi=100)
        self.terrain_ax = self.terrain_fig.add_subplot(111)
        self.terrain_ax.text(0.5, 0.5,
                             "地形判读图\n先计算本地过境（②），再在此查看；"
                             "若地形瓦片未缓存，请点「下载/刷新地形数据」",
                             ha="center", va="center", fontsize=12,
                             color="#667788",
                             transform=self.terrain_ax.transAxes)
        self.terrain_ax.set_axis_off()
        self.terrain_canvas = FigureCanvasTkAgg(self.terrain_fig,
                                                master=tab_terrain)
        self.terrain_canvas.get_tk_widget().grid(row=1, column=0, sticky="nsew")
        terrain_tb = ttk.Frame(tab_terrain)
        terrain_tb.grid(row=2, column=0, sticky="ew")
        self.terrain_toolbar = NavigationToolbar2Tk(self.terrain_canvas,
                                                    terrain_tb)
        self.terrain_toolbar.update()

        # ================================================================
        # 3. 过境列表
        # ================================================================
        tab_passes = ttk.Frame(self.notebook)
        self.notebook.add(tab_passes, text="过境列表")
        tab_passes.rowconfigure(0, weight=1)
        tab_passes.columnconfigure(0, weight=1)
        columns = ("idx", "rise", "culm", "set", "alt", "az", "range",
                   "visible", "event")
        self.tree = ttk.Treeview(tab_passes, columns=columns, show="headings",
                                 height=18)
        headers = {"idx": "#", "rise": "升起", "culm": "最高", "set": "落下",
                   "alt": "最大高度°", "az": "方位°", "range": "距离 km",
                   "visible": "可见", "event": "事件"}
        widths = {"idx": 34, "rise": 90, "culm": 90, "set": 90, "alt": 78,
                  "az": 70, "range": 76, "visible": 50, "event": 160}
        for col in columns:
            self.tree.heading(col, text=headers[col])
            self.tree.column(col, width=widths[col], anchor="center")
        self.tree.grid(row=0, column=0, sticky="nsew")
        scroll = ttk.Scrollbar(tab_passes, orient="vertical",
                               command=self.tree.yview)
        scroll.grid(row=0, column=1, sticky="ns")
        self.tree.configure(yscrollcommand=scroll.set)
        self.tree.bind("<Double-1>", self._on_tree_double_click)
        ttk.Label(tab_passes, text="双击某一行 → 在「天空轨迹」页显示该次过境",
                  foreground="#666666").grid(row=1, column=0, sticky="w",
                                             padx=4, pady=3)

        # ================================================================
        # 4. 日志
        # ================================================================
        tab_log = ttk.Frame(self.notebook)
        self.notebook.add(tab_log, text="日志")
        tab_log.rowconfigure(0, weight=1)
        tab_log.columnconfigure(0, weight=1)
        self.log_text = tk.Text(tab_log, wrap="word", height=12,
                                font=("Consolas", 9))
        self.log_text.grid(row=0, column=0, sticky="nsew")
        log_scroll = ttk.Scrollbar(tab_log, orient="vertical",
                                   command=self.log_text.yview)
        log_scroll.grid(row=0, column=1, sticky="ns")
        self.log_text.configure(yscrollcommand=log_scroll.set)

        # ================================================================
        # 5. 凌带图（保留，放到最后）
        # ================================================================
        tab_map = ttk.Frame(self.notebook)
        self.notebook.add(tab_map, text="凌带图")
        tab_map.rowconfigure(1, weight=1)
        tab_map.columnconfigure(0, weight=1)
        map_ctrl = ttk.Frame(tab_map, padding=(4, 4))
        map_ctrl.grid(row=0, column=0, sticky="ew")
        ttk.Label(map_ctrl, text="显示：").pack(side="left")
        self.map_view_var = tk.StringVar(value=MAP_VIEW_GLOBAL)
        self.map_view_combo = ttk.Combobox(
            map_ctrl, textvariable=self.map_view_var, state="readonly",
            values=[MAP_VIEW_GLOBAL, MAP_VIEW_LOCAL], width=22)
        self.map_view_combo.pack(side="left", padx=(2, 10))
        self.map_view_combo.bind("<<ComboboxSelected>>",
                                 lambda e: self._on_map_view_changed())
        ttk.Label(map_ctrl, text="绘图半径 km：").pack(side="left")
        self.map_radius_var = tk.StringVar(value="50")
        self.map_radius_spin = ttk.Spinbox(map_ctrl, from_=5, to=200,
                                           increment=5, width=5,
                                           textvariable=self.map_radius_var)
        self.map_radius_spin.pack(side="left", padx=(2, 8))
        self.map_radius_spin.configure(state="disabled")
        ttk.Button(map_ctrl, text="重绘",
                   command=self._redraw_bands_tab).pack(side="left")
        ttk.Label(map_ctrl,
                  text="（局部图 = 以观测点为中心的 2×半径 方形区域；地图上单击可改观测点）",
                  foreground="#666666").pack(side="left", padx=(8, 0))
        self.map_fig = Figure(figsize=(10.6, 6.0), dpi=100)
        self.map_ax = self.map_fig.add_subplot(111)
        self.map_ax.text(0.5, 0.5, "计算后在此显示凌带图\n"
                                   "（也可直接在地图上单击选取观测点）",
                         ha="center", va="center", fontsize=12, color="#667788",
                         transform=self.map_ax.transAxes)
        self.map_ax.set_axis_off()
        self.map_canvas = FigureCanvasTkAgg(self.map_fig, master=tab_map)
        self.map_canvas.get_tk_widget().grid(row=1, column=0, sticky="nsew")
        map_tb_holder = ttk.Frame(tab_map)
        map_tb_holder.grid(row=2, column=0, sticky="ew")
        self.map_toolbar = NavigationToolbar2Tk(self.map_canvas, map_tb_holder)
        self.map_toolbar.update()
        self.map_canvas.mpl_connect("button_press_event", self._on_map_click)

        # tab label -> widget (used to switch tabs without hard-coded indices)
        self._tab_labels = {self.notebook.tab(index, "text"):
                            self.notebook.nametowidget(self.notebook.tabs()[index])
                            for index in range(self.notebook.index("end"))}
        # final page order: 轨道 / 凌带图 / 天空轨迹 / 地形图 / 过境列表 / 日志
        for index, label in enumerate(("轨道", "凌带图", "天空轨迹",
                                       "地形图", "过境列表", "日志")):
            if label in self._tab_labels:
                self.notebook.insert(index, self._tab_labels[label])

    def _log(self, message: str):
        self.log_text.insert("end", message.rstrip() + "\n")
        self.log_text.see("end")

    def _set_busy(self, busy: bool, message: str = ""):
        state = "disabled" if busy else "normal"
        for btn in (self.btn_bands, self.btn_passes, self.btn_orbit, self.btn_kml,
                    self.btn_save):
            btn.configure(state=state)
        if busy:
            self.progress.configure(mode="determinate", value=0.0)
            self.progress_var.set("0%")
            self.status_var.set(message or "计算中…")
        else:
            finished = self.status_var.get() in ("计算完成", "完成")
            self.progress.configure(value=100.0 if finished else 0.0)
            self.status_var.set(message or "就绪")
            if message != "完成":
                self.progress_var.set("")
        # flush the pending redraw now: otherwise the progress bar / disabled
        # buttons only become visible when the next unrelated event arrives
        try:
            self.root.update_idletasks()
        except Exception:
            pass

    def _start_worker(self, message: str, target, *args):
        if self.worker is not None and self.worker.is_alive():
            messagebox.showinfo("请稍候", "上一个计算仍在进行。")
            return
        self._set_busy(True, message)
        self._log(f"— {message}")
        # Capture every Tk variable ON THE MAIN THREAD.  Tkinter is not
        # thread-safe: workers must only read this plain snapshot, never the
        # StringVars themselves (doing so froze the GUI with
        # "main thread is not in main loop").
        snapshot = self._collect_inputs()
        local = self._worker_local

        def runner():
            local.snapshot = snapshot
            try:
                target(*args)
            finally:
                local.snapshot = None

        self.worker = threading.Thread(target=self._wrap, args=(runner, ()),
                                       daemon=True)
        self.worker.start()

    def _collect_inputs(self) -> dict:
        """Plain-value snapshot of all user inputs (main thread only)."""
        return {
            "date": self.date_var.get().strip(),
            "days": self.days_var.get().strip(),
            "tz": self.tz_var.get().strip(),
            "lat": self.lat_var.get().strip(),
            "lon": self.lon_var.get().strip(),
            "elev": self.elev_var.get().strip(),
            "site_name": self.site_name_var.get().strip(),
            "body": self.body_var.get(),
            "sat_radius_m": self.sat_radius_var.get().strip(),
            "step_s": self.step_var.get().strip(),
            "min_alt": self.min_alt_var.get().strip(),
            "terrain": bool(self.terrain_var.get()),
            "dem_source": self._dem_source_key(),
            "dem_zoom": self.dem_zoom_var.get().strip(),
            "dem_radius": self.dem_radius_var.get().strip(),
            "orbit_turns": self.orbit_turns_var.get().strip(),
            "norad": self.norad_var.get().strip(),
            "ephem_source": self.ephem_source_var.get(),
            "oem_path": self.oem_path_var.get().strip(),
        }

    def _inp(self, key: str, getter=None):
        """Read a worker snapshot value, falling back to the Tk variable."""
        local = getattr(self, "_worker_local", None)
        snapshot = getattr(local, "snapshot", None) if local is not None else None
        if snapshot is not None and key in snapshot:
            return snapshot[key]
        if getter is not None:
            return getter()
        try:
            inputs = self._collect_inputs()
            if key in inputs:
                return inputs[key]
        except Exception:
            pass
        return getattr(self, key + "_var").get()

    def _wrap(self, target, args):
        try:
            target(*args)
        except Exception as exc:  # pragma: no cover - GUI safety net
            self.queue.put(("error", f"{exc}\n{traceback.format_exc()}"))
        finally:
            self.queue.put(("done", None))

    def _progress_reporter(self, lo: float, hi: float, text: str,
                           items: tuple[str, ...] = ()):
        """Return a ``report(fraction, message)`` that maps 0…1 into lo…hi.

        The bottom status bar shows the **overall** progress during a one-click
        run (``_overall_active``); every task can also emit per-tab progress for
        the plotting area of the tabs it feeds (``items``).  Only distinct
        integer percentages are queued so a tight worker loop cannot flood Tk.
        """
        state = {"pct": -1, "item_pct": -1}

        def report(fraction, message=None):
            try:
                frac = max(0.0, min(1.0, float(fraction)))
            except (TypeError, ValueError):
                return
            pct = int(round((lo + (hi - lo) * frac) * 100.0))
            if self._overall_active:
                wlo, whi = self._overall_window
                bottom = int(round((wlo + (whi - wlo) * frac) * 100.0))
            else:
                bottom = pct
            if bottom != state["pct"]:
                state["pct"] = bottom
                self.queue.put(("progress", (bottom, message or text)))
            if items and pct != state["item_pct"]:
                state["item_pct"] = pct
                for item in items:
                    self.queue.put(("item_progress",
                                    (item, pct, message or text)))

        return report

    # ------------------------------------------------------------------
    # per-tab progress bars (drawn inside the matplotlib plotting area)
    # ------------------------------------------------------------------
    def _figure_canvas(self, fig):
        pairs = (
            (getattr(self, "orbit3d_fig", None), getattr(self, "orbit3d_canvas", None)),
            (getattr(self, "ground_fig", None), getattr(self, "ground_canvas", None)),
            (getattr(self, "map_fig", None), getattr(self, "map_canvas", None)),
            (getattr(self, "sky_fig", None), getattr(self, "sky_canvas", None)),
            (getattr(self, "pano_fig", None), getattr(self, "pano_canvas", None)),
            (getattr(self, "zoom_fig", None), getattr(self, "zoom_canvas", None)),
            (getattr(self, "terrain_fig", None), getattr(self, "terrain_canvas", None)),
        )
        for candidate, canvas in pairs:
            if candidate is fig:
                return canvas
        return None

    def _item_figures(self, item: str):
        if item == "orbit":
            return [self.orbit3d_fig, self.ground_fig]
        if item == "bands":
            return [self.map_fig]
        if item == "passes":
            return [self.sky_fig, self.pano_fig, self.zoom_fig, self.terrain_fig]
        if item == "terrain":
            return [self.terrain_fig]
        return []

    def _show_figure_progress(self, fig, pct: float, text: str):
        try:
            from matplotlib.patches import Rectangle

            fig.clear()
            fig.patch.set_facecolor("#ffffff")
            ax = fig.add_axes([0.12, 0.40, 0.76, 0.10])
            ax.set_xlim(0.0, 100.0)
            ax.set_ylim(0.0, 1.0)
            ax.add_patch(Rectangle((0.0, 0.0), 100.0, 1.0,
                                   facecolor="#e8eef3", edgecolor="#c3ccd6",
                                   linewidth=0.6))
            ax.add_patch(Rectangle((0.0, 0.0), max(0.0, min(100.0, pct)), 1.0,
                                   facecolor="#1f6feb", edgecolor="none"))
            ax.set_axis_off()
            fig.text(0.5, 0.545, f"{text}  {pct:.0f}%", ha="center",
                     va="bottom", fontsize=11, color="#20303f")
            fig.text(0.5, 0.335, "计算完成后会自动绘制此页图像",
                     ha="center", va="top", fontsize=8, color="#7a8590")
            canvas = self._figure_canvas(fig)
            if canvas is not None:
                canvas.draw_idle()
        except Exception:
            pass

    def _item_for_tab(self):
        """Map the active notebook page to its progress item."""
        try:
            label = self.notebook.tab(self.notebook.select(), "text")
        except Exception:
            return None
        return {"轨道": "orbit", "凌带图": "bands",
                "天空轨迹": "passes", "地形图": "terrain"}.get(label)

    def _visible_item_figure(self, item: str):
        """The single figure currently visible on the page for ``item``."""
        if item == "orbit":
            if getattr(self, "orbit_view_mode", "3d") == "2d":
                return self.ground_fig
            return self.orbit3d_fig
        if item == "bands":
            return self.map_fig
        if item == "passes":
            return {SKY_POLAR: self.sky_fig, SKY_PANO: self.pano_fig,
                    SKY_ZOOM: self.zoom_fig}.get(
                        getattr(self, "sky_view_mode", SKY_POLAR),
                        self.sky_fig)
        if item == "terrain":
            return self.terrain_fig
        return None

    def _draw_item_progress(self, item: str):
        value = self._item_progress_values.get(item)
        if value is None:
            return
        pct, text = value
        fig = self._visible_item_figure(item)
        if fig is None:
            return
        self._show_figure_progress(fig, float(pct), text)
        self._item_progress_draw_at[item] = time.monotonic()

    def _redraw_visible_progress(self, force: bool = False):
        """Redraw the progress bar of the currently visible tab (main thread)."""
        item = self._item_for_tab()
        if item is None or item not in self._item_progress_values:
            return
        if item in self._item_done:
            return
        now = time.monotonic()
        if not force and now - self._item_progress_draw_at.get(item, 0.0) < 0.20:
            return
        self._draw_item_progress(item)

    def _show_item_progress(self, item: str, pct: float, text: str,
                            force: bool = False):
        """Store per-item progress; only redraw when that page is visible."""
        if item in self._item_done:
            return                      # the final figure is already drawn
        last = self._item_progress_last.get(item, -1.0)
        if abs(pct - last) < 1.0 and last >= 0:
            return
        self._item_progress_last[item] = pct
        self._item_progress_values[item] = (pct, text)
        if item != self._item_for_tab():
            return                      # hidden tab: draw when user switches to it
        now = time.monotonic()
        if not force and now - self._item_progress_draw_at.get(item, 0.0) < 0.20:
            return
        self._draw_item_progress(item)

    def _begin_item_progress(self, items, text: str):
        """Initial 0 % bar for the visible tab only (main thread)."""
        for item in items:
            self._item_done.discard(item)
            self._item_progress_last[item] = 0.0
            self._item_progress_values[item] = (0.0, text)
        self._redraw_visible_progress(force=True)

    def _redraw_with_progress(self, item: str, func, text: str = "正在重绘"):
        """Per-tab redraw buttons: show the bar briefly, then draw."""
        self._item_done.discard(item)
        self._item_progress_last[item] = 30.0
        self._item_progress_values[item] = (30.0, text)
        self._redraw_visible_progress(force=True)

        def run():
            try:
                func()
            finally:
                self._item_done.add(item)
                self._item_progress_values.pop(item, None)

        self.root.after(15, run)

    def _poll_queue(self):
        try:
            while True:
                kind, payload = self.queue.get_nowait()
                if kind == "log":
                    self._log(payload)
                elif kind == "status":
                    self.status_var.set(payload)
                elif kind == "progress":
                    pct, text = payload
                    self.progress.configure(value=float(pct))
                    self.progress_var.set(f"{pct}%")
                    self.status_var.set(f"{text} … {pct}%" if text else f"{pct}%")
                elif kind == "item_progress":
                    item, pct, text = payload
                    self._show_item_progress(item, float(pct), text)
                elif kind == "item_begin":
                    items, text = payload
                    self._begin_item_progress(tuple(items), text)
                elif kind == "local_tiles_ready":
                    key = payload[0]
                    try:
                        site = self._read_site()
                        radius = max(1.0, float(self._inp("map_radius", lambda: self.map_radius_var.get())))
                        current = (round(site.lat, 5), round(site.lon, 5),
                                   round(radius, 2))
                    except Exception:
                        current = None
                    if (self.map_view_var.get() == MAP_VIEW_LOCAL
                            and current == key):
                        self._redraw_map()
                        self._log("局部凌带图底图（卫星影像+路网）已就绪。")
                elif kind == "tle_info":
                    record = payload[0]
                    self._active_record = record
                    self._refresh_forecast_label()
                    info = record.get("oem_info") or {}
                    if info:
                        self.tle_info_var.set(
                            f"OEM：{record.get('name')}  创建 {info.get('creation_date')}  "
                            f"覆盖 {str(info.get('start_time'))[:16]} – "
                            f"{str(info.get('stop_time'))[:16]} UTC")
                    else:
                        self.tle_info_var.set(
                            f"TLE：{record.get('name')}  历元 {record.get('epoch_utc')}  "
                            f"来源 {record.get('source')}")
                elif kind == "oem_path":
                    self.oem_path_var.set(str(payload))
                    self._active_record = None
                elif kind == "bands":
                    self._on_bands_ready(*payload)
                elif kind == "passes":
                    self._on_passes_ready(*payload)
                elif kind == "orbit":
                    self._on_orbit_ready(*payload)
                elif kind == "dem_ready":
                    self._on_dem_ready(*payload)
                elif kind == "error":
                    self._log("错误：\n" + payload)
                    messagebox.showerror("计算失败", str(payload).splitlines()[0])
                elif kind == "done":
                    self._set_busy(False, "完成")
        except queue.Empty:
            pass
        self.root.after(120, self._poll_queue)

    # ------------------------------------------------------------------
    # input parsing
    # ------------------------------------------------------------------
    def _read_site(self) -> passes_mod.Site:
        lat_text = self._inp("lat").strip()
        lon_text = self._inp("lon").strip()
        try:
            lat = coords.parse_lat(lat_text)
        except ValueError as exc:
            raise ValueError(f"纬度输入有误：{exc}") from None
        try:
            lon = coords.parse_lon(lon_text)
        except ValueError as exc:
            raise ValueError(f"经度输入有误：{exc}") from None
        elev_text = self._inp("elev").strip()
        elev = float(elev_text) if elev_text else 0.0
        name = self._inp("site_name").strip()
        return passes_mod.Site(lat, lon, elev, name=name)

    def _read_window(self):
        day = dt.date.fromisoformat(self._inp("date").strip())
        days = max(1, int(float(self._inp("days"))))
        tz = float(self._inp("tz"))
        start = dt.datetime(day.year, day.month, day.day, tzinfo=dt.timezone.utc) \
            - dt.timedelta(hours=tz)
        end = start + dt.timedelta(days=days)
        in_worker = getattr(getattr(self, "_worker_local", None),
                            "snapshot", None) is not None
        limits = self._forecast_limits(allow_load=in_worker)
        if limits is not None:
            jd_lo, jd_hi, label = limits
            if self.ts is None:
                return start, end, tz
            lo = self.ts.tt_jd(jd_lo).utc_datetime()
            hi = self.ts.tt_jd(jd_hi).utc_datetime()
            if end <= lo or start >= hi:
                raise ValueError(
                    f"所选时间窗口不在预报数据覆盖范围内（{label}）；"
                    f"请把日期调整到 {lo:%Y-%m-%d %H:%M} – {hi:%Y-%m-%d %H:%M} UTC 之间。")
            clipped_start = max(start, lo)
            clipped_end = min(end, hi)
            if clipped_start != start or clipped_end != end:
                self.queue.put(("log",
                                f"预报数据覆盖：{label}；本次窗口已裁剪为 "
                                f"{clipped_start:%Y-%m-%d %H:%M} – "
                                f"{clipped_end:%Y-%m-%d %H:%M} UTC。"))
            start, end = clipped_start, clipped_end
        return start, end, tz

    def _forecast_limits(self, allow_load: bool = True):
        """(jd_min, jd_max, label) of the currently selected data source, or None.

        TLE: centre on the TLE epoch (±7 days of practical propagation validity);
        official/local OEM: the actual file coverage (start/stop metadata).

        ``allow_load=False`` is used on the Tk main thread: it only reads the
        record already delivered by a worker and NEVER triggers a network fetch
        (a slow Celestrak refresh there used to freeze the whole GUI).
        """
        try:
            if self.ts is None:
                return None
            source = self._inp("ephem_source")
            record = getattr(self, "_active_record", None)
            if record is None:
                if not allow_load:
                    return None
                record = self._load_record()
                self._active_record = record
            if source == EPHEM_TLE:
                epoch = record.get("epoch_utc")
                if not epoch:
                    return None
                when = dt.datetime.fromisoformat(str(epoch).replace("Z", "+00:00"))
                jd = float(self.ts.utc(when).tt)
                return jd - 7.0, jd + 7.0, f"TLE 历元 {when:%Y-%m-%d} ±7 天"
            info = record.get("oem_info") or {}
            start_s, stop_s = info.get("start_time"), info.get("stop_time")
            if not start_s or not stop_s:
                return None
            start_dt = dt.datetime.fromisoformat(str(start_s).replace("Z", "+00:00"))
            stop_dt = dt.datetime.fromisoformat(str(stop_s).replace("Z", "+00:00"))
            return (float(self.ts.utc(start_dt).tt), float(self.ts.utc(stop_dt).tt),
                    f"OEM 覆盖 {start_dt:%Y-%m-%d %H:%M} – {stop_dt:%Y-%m-%d %H:%M} UTC")
        except Exception:
            return None

    def _refresh_forecast_label(self):
        if not hasattr(self, "forecast_var"):
            return
        limits = self._forecast_limits(allow_load=False)
        if limits is None:
            self.forecast_var.set("可用预报时段：尚未加载数据源")
            return
        jd_lo, jd_hi, label = limits
        try:
            lo = self.ts.tt_jd(jd_lo).utc_strftime("%Y-%m-%d %H:%M")
            hi = self.ts.tt_jd(jd_hi).utc_strftime("%Y-%m-%d %H:%M")
            self.forecast_var.set(f"可用预报时段：{lo} – {hi} UTC\n（{label}）")
        except Exception:
            self.forecast_var.set(f"可用预报时段：{label}")

    def _set_full_orbit_turns(self):
        """Set the orbit display to the whole requested window (≈15.5 rev/day)."""
        try:
            days = max(1, int(float(self.days_var.get())))
        except (TypeError, ValueError):
            days = 1
        self.orbit_turns_var.set(f"{max(0.5, days * 16.0):g}")
        self._log(f"轨道显示圈数设为整段：{self.orbit_turns_var.get()} 圈"
                  f"（{days} 天窗口，估算值，可按需微调）。")

    # ------------------------------------------------------------------
    # common observation sites
    # ------------------------------------------------------------------
    def _site_presets_path(self) -> str:
        return os.path.join(self.data_dir, "common_sites.json")

    def _load_site_presets(self):
        self._site_presets = {}
        try:
            with open(self._site_presets_path(), encoding="utf-8") as fh:
                data = json.load(fh)
            if isinstance(data, dict):
                self._site_presets = {str(k): dict(v) for k, v in data.items()
                                      if isinstance(v, dict)}
        except FileNotFoundError:
            pass
        except Exception as exc:
            self._log(f"常用观测点读取失败：{exc}")
        self._refresh_site_presets()

    def _save_site_presets(self):
        try:
            os.makedirs(self.data_dir, exist_ok=True)
            tmp = self._site_presets_path() + ".part"
            with open(tmp, "w", encoding="utf-8") as fh:
                json.dump(self._site_presets, fh, ensure_ascii=False, indent=2)
            os.replace(tmp, self._site_presets_path())
        except OSError as exc:
            messagebox.showerror("保存失败", f"常用观测点写入失败：{exc}")

    def _refresh_site_presets(self):
        if not hasattr(self, "site_preset_combo"):
            return
        names = sorted(self._site_presets)
        self.site_preset_combo.configure(values=names)
        if self.site_preset_var.get() not in names:
            self.site_preset_var.set("")

    def _apply_site_preset(self):
        name = self.site_preset_var.get()
        preset = self._site_presets.get(name)
        if not preset:
            return
        self.lat_var.set(f"{float(preset.get('lat', 0.0)):.4f}")
        self.lon_var.set(f"{float(preset.get('lon', 0.0)):.4f}")
        self.elev_var.set(str(preset.get("elev_m", "")))
        self.site_name_var.set(name)
        self._log(f"已选择常用观测点：{name}。更改坐标后点「一键计算」可整套重出。")

    def _save_site_preset(self):
        try:
            lat = coords.parse_lat(self.lat_var.get())
            lon = coords.parse_lon(self.lon_var.get())
        except ValueError as exc:
            messagebox.showerror("观测点无效", str(exc))
            return
        elev_text = self.elev_var.get().strip()
        try:
            elev = float(elev_text) if elev_text else None
        except ValueError:
            elev = None
        default_name = self.site_name_var.get().strip() or f"{lat:.4f},{lon:.4f}"
        name = simpledialog.askstring("保存常用观测点", "名称：", initialvalue=default_name,
                                      parent=self.root)
        if not name:
            return
        self._site_presets[name.strip()] = {"lat": float(lat), "lon": float(lon),
                                            "elev_m": elev}
        self._save_site_presets()
        self._refresh_site_presets()
        self.site_preset_var.set(name.strip())
        self._log(f"已保存常用观测点：{name.strip()}。")

    def _delete_site_preset(self):
        name = self.site_preset_var.get()
        if not name or name not in self._site_presets:
            messagebox.showinfo("常用观测点", "请先选择要删除的常用观测点。")
            return
        if not messagebox.askyesno("删除常用观测点", f"删除「{name}」？"):
            return
        self._site_presets.pop(name, None)
        self._save_site_presets()
        self._refresh_site_presets()
        self._log(f"已删除常用观测点：{name}。")

    def _window_jd(self, start, end):
        t0 = self.ts.utc(start.year, start.month, start.day, start.hour, start.minute,
                         start.second)
        t1 = self.ts.utc(end.year, end.month, end.day, end.hour, end.minute, end.second)
        return float(t0.tt), float(t1.tt)

    # ------------------------------------------------------------------
    # tasks
    # ------------------------------------------------------------------
    def _task_open_core(self):
        ts, eph, ephem_path = workflow.open_core(self.data_dir, self.ephem_arg, verbose=False)
        self.ts, self.eph, self.ephem_path = ts, eph, ephem_path
        self.queue.put(("log", f"星历：{ephem_path}\nIERS 时间尺度就绪（含极移表）"))

    def _refresh_tle(self):
        if self.ts is None:
            return
        source = self.ephem_source_var.get()
        if source in EPHEM_OFFICIAL:
            self._start_worker(f"更新官方星历（{source}）…", self._task_refresh_oem)
        elif source == EPHEM_LOCAL_OEM:
            messagebox.showinfo("本地 OEM", "本地 OEM 文件不会自动更新；请用“…”重新选择文件。")
        else:
            self._start_worker(f"刷新 TLE（NORAD {self.norad_var.get().strip()}）…",
                               self._task_refresh_tle)

    def _on_ephem_source(self):
        """Enable/disable the inputs appropriate to the selected orbit source."""
        source = self.ephem_source_var.get()
        official = EPHEM_OFFICIAL.get(source)
        if source == EPHEM_TLE:
            self.oem_path_var.set("")
            self.oem_entry.configure(state="disabled")
            self.oem_btn.configure(state="disabled")
            self.norad_entry.configure(state="normal")
            self.refresh_btn.configure(text="刷新 TLE", state="normal")
            self.tle_info_var.set("TLE：尚未加载（计算时自动联网或使用缓存）")
        elif official:
            filename = tle.OFFICIAL_OEMS[official][0]
            self.oem_path_var.set(os.path.join(self.data_dir, filename))
            self.oem_entry.configure(state="disabled")
            self.oem_btn.configure(state="disabled")
            self.norad_entry.configure(state="disabled")
            self.refresh_btn.configure(text="更新官方星历", state="normal")
            label = tle.OFFICIAL_OEMS[official][1]
            self.tle_info_var.set(f"官方星历：{label}（计算时自动下载或使用缓存）")
        else:  # a local OEM file
            self.oem_entry.configure(state="normal")
            self.oem_btn.configure(state="normal")
            self.norad_entry.configure(state="disabled")
            self.refresh_btn.configure(text="更新官方星历", state="disabled")
            if not self.oem_path_var.get().strip():
                self.tle_info_var.set("本地 OEM：请用“…”选择 .txt / .oem / .dat 文件")

    def _choose_oem(self):
        path = filedialog.askopenfilename(
            title="选择 CCSDS-OEM 星历文件",
            filetypes=[("OEM / 文本", "*.txt *.oem *.dat"), ("所有文件", "*.*")])
        if path:
            self.oem_path_var.set(path)
            self.ephem_source_var.set(EPHEM_LOCAL_OEM)
            self._on_ephem_source()
            try:
                info = tle.oem_header(path)
            except Exception:
                info = {}
            if info.get("rows"):
                self.tle_info_var.set(
                    f"OEM：{info.get('object_name') or info.get('object_id') or '?'} "
                    f"（{info.get('originator') or '?'}）"
                    f"创建 {info.get('creation_date')}，{info['rows']} 个状态矢量")
            else:
                self.tle_info_var.set(f"OEM：{os.path.basename(path)}（无法解析头部）")

    def _ensure_oem(self):
        """Return the OEM path for the selected source (downloading when needed)."""
        source = self._inp("ephem_source")
        if source == EPHEM_TLE:
            return None
        official = EPHEM_OFFICIAL.get(source)
        if official:
            meta = tle.fetch_official_oem(official, data_dir=self.data_dir,
                                           max_age_h=24.0)
            state = "（离线缓存，可能不是最新）" if meta.get("stale") else ""
            self.queue.put(("oem_path", meta["path"]))
            self.queue.put(("log",
                            f"官方星历 {meta.get('source_label')}：{meta['path']}{state}；"
                            f"创建 {meta.get('creation_date')}，覆盖 "
                            f"{str(meta.get('start_time'))[:16]} – "
                            f"{str(meta.get('stop_time'))[:16]} UTC"))
            return meta["path"]
        path = self._inp("oem_path").strip()
        if not path or not os.path.isfile(path):
            raise FileNotFoundError("本地 OEM 文件不存在，请用“…”选择文件")
        return path

    def _task_refresh_tle(self):
        record = workflow.resolve_record(
            norad=self._inp("norad").strip(),
            cache_dir=os.path.join(self.data_dir, "tle_cache"), refresh=True)
        self.queue.put(("tle_info", (record,)))
        self.queue.put(("log", f"TLE 已更新：{record['name']}，历元 {record['epoch_utc']}，"
                               f"来源 {record.get('source')}"))

    def _task_refresh_oem(self):
        key = EPHEM_OFFICIAL[self._inp("ephem_source")]
        meta = tle.fetch_official_oem(key, data_dir=self.data_dir, max_age_h=24.0,
                                       force=True)
        self.queue.put(("oem_path", meta["path"]))
        self.queue.put(("log",
                        f"官方星历已更新：{meta.get('source_label')}，"
                        f"创建 {meta.get('creation_date')}，"
                        f"{meta.get('rows')} 个状态矢量，"
                        f"覆盖 {str(meta.get('start_time'))[:16]} – "
                        f"{str(meta.get('stop_time'))[:16]} UTC"))

    def _load_record(self) -> dict:
        oem_path = self._ensure_oem()
        self._active_oem = oem_path
        if oem_path:
            record = workflow.resolve_record(oem=oem_path)
            self._active_record = record
            return record
        norad = self._inp("norad").strip()
        if not norad:
            raise ValueError("请填写 NORAD 编号")
        record = workflow.resolve_record(
            norad=norad, cache_dir=os.path.join(self.data_dir, "tle_cache"))
        self._active_record = record
        return record

    def _build_dataset(self, jd0, jd1):
        record = self._load_record()
        self.queue.put(("tle_info", (record,)))
        ds = workflow.build_dataset(
            self.ts, self.eph, record, self._inp("body"), jd0, jd1,
            ephem_path=self.ephem_path, data_dir=self.data_dir, track_step=1.0,
            sat_radius_m=float(self._inp("sat_radius_m")),
            oem=getattr(self, "_active_oem", None))
        self.dataset = ds
        return ds

    def _clip_to_track(self, ds, jd0, jd1):
        """Intersect the requested window with the orbit track (OEM coverage)."""
        jd0, jd1, clipped = workflow.clip_window(ds.sat_track, jd0, jd1)
        if clipped:
            lo = workflow.local_datetime(self.ts, float(ds.sat_track.jd_tt[0]), 0.0)
            hi = workflow.local_datetime(self.ts, float(ds.sat_track.jd_tt[-1]), 0.0)
            self.queue.put(("log",
                            f"注意：所选星历只覆盖 {lo:%Y-%m-%d %H:%M} – "
                            f"{hi:%Y-%m-%d %H:%M} UTC，时间窗已相应收窄。"))
        return jd0, jd1

    def _task_bands(self):
        report = self._progress_reporter(0.02, 1.0, "计算凌带",
                                         items=("bands",))
        report(0.02, "读取轨道数据")
        start, end, tz = self._read_window()
        jd0, jd1 = self._window_jd(start, end)
        ds = self._build_dataset(jd0, jd1)
        jd0, jd1 = self._clip_to_track(ds, jd0, jd1)
        self.queue.put(("log", f"窗口 {start:%Y-%m-%d %H:%M} – {end:%Y-%m-%d %H:%M} UTC"))
        meta = dict(ds.meta)
        meta.update({"satellite": ds.sat_name,
                     "body": "Moon" if ds.body_name == "moon" else "Sun",
                     "window_start_jd": jd0, "window_end_jd": jd1,
                     "utc_offset_hours": tz})
        self._last_meta = meta
        bands = ds.engine.compute_bands(jd0, jd1, step_s=float(self._inp("step_s")),
                                        min_body_alt=5.0, max_width_km=200.0,
                                        progress=self._progress_reporter(0.06, 0.97,
                                                                         "计算全球凌带"))
        for b in bands:
            b.meta.update(meta)
        self.bands = bands
        self.queue.put(("log", f"找到 {len(bands)} 条凌带。"))
        self.queue.put(("bands", (bands, meta, start, end)))
        report(1.0, "计算完成")

    def _dem(self):
        """Build the selected DEM source (falls back to SRTM 1″)."""
        source = self._inp("dem_source", self._dem_source_key)
        zoom = int(float(self._inp("dem_zoom", lambda: self.dem_zoom_var.get()) or 13))
        try:
            return terrain.make_dem(source, data_dir=self.data_dir, zoom=zoom,
                                    verbose=False)
        except Exception:
            return terrain.make_dem("skadi", data_dir=self.data_dir, verbose=False)

    def _task_passes(self):
        report = self._progress_reporter(0.02, 1.0, "计算本地过境",
                                         items=("passes", "terrain"))
        report(0.02, "读取轨道数据")
        start, end, tz = self._read_window()
        jd0, jd1 = self._window_jd(start, end)
        site = self._read_site()
        ds = self._build_dataset(jd0, jd1)
        jd0, jd1 = self._clip_to_track(ds, jd0, jd1)
        self.queue.put(("log", f"观测点：{workflow.site_label(site)}，海拔 {site.elev_m:.0f} m；"
                               f"窗口 {start:%Y-%m-%d %H:%M} – {end:%Y-%m-%d %H:%M} UTC"))
        horizon = None
        self._pass_dem = None
        self._pass_dem_keys = None
        if self._inp("terrain"):
            report(0.06, "检查地形数据")
            step_m = 45.0
            dem = self._dem()
            radius_km = float(self._inp("dem_radius"))
            self._pass_dem = dem
            try:
                dem_label = dem.describe()
            except Exception:
                dem_label = "DEM"
            # Fast cache check: downloading SRTM 1° tiles (~16 MB each) can take
            # minutes on a slow link, which used to freeze the progress bar at 8 %.
            missing = []
            try:
                if isinstance(dem, terrain.DemTiles):
                    keys = dem.required_keys(site.lat, site.lon, radius_km)
                    missing = dem.missing_tiles(keys)
            except Exception:
                missing = []
            self._dem_missing = bool(missing)
            try:
                if isinstance(dem, terrain.DemTiles):
                    self._pass_dem_keys = dem.required_keys(site.lat, site.lon,
                                                            radius_km)
            except Exception:
                self._pass_dem_keys = None
            if missing:
                self.queue.put(("log",
                                f"地形瓦片未缓存（{len(missing)} 块，约 "
                                f"{len(missing) * 16} MB）：为保证出图速度，本次先跳过地形遮挡；"
                                f"可到「地形图」页下载当前站点地形后再计算。"))
                report(0.10, "跳过地形遮挡（DEM 未缓存）")
            else:
                self.queue.put(("log", f"地形数据：{dem_label}；计算遮挡…"))
                report(0.07, "计算地形遮挡")
                self._pass_dem_keys = (dem.setup(site.lat, site.lon, radius_km)
                                       if not isinstance(dem, terrain.DemTiles)
                                       else self._pass_dem_keys)
                horizon = terrain.terrain_horizon(
                    site.lat, site.lon, elevation_m=None,
                    radius_km=radius_km, az_step_deg=1.0,
                    step_m=step_m, dem=dem)
            if horizon is not None and horizon.get("ground_m"):
                site.elev_m = float(horizon["ground_m"])
            if horizon is not None:
                self.queue.put(("log",
                                f"地形：地面高程 {horizon['ground_m']:.0f} m，"
                                f"遮挡最大 {horizon['horizon_max']:.1f}°，"
                                f"中位 {horizon['horizon_median']:.1f}°"))
        self.horizon = horizon
        self.site = site
        report(0.12, "搜索过境")
        predictor = passes_mod.PassPredictor(
            self.ts, ds.sat_track, ds.body_track, ds.body_name, ds.body_radius_km,
            sat_radius_km=float(self._inp("sat_radius_m")) / 1000.0,
            site=site, sun_track=ds.sun_track)
        pass_list = predictor.passes(jd0, jd1, min_alt=float(self._inp("min_alt")),
                                     step_s=5.0,
                                     progress=self._progress_reporter(0.12, 0.52,
                                                                      "搜索过境/凌事件",
                                                                      items=("passes", "terrain")))
        report(0.52, "采样天空轨迹")
        n_pass = max(len(pass_list), 1)
        tracks = []
        for k, pr in enumerate(pass_list):
            tracks.append(predictor.sky_track(
                pr.rise_jd, pr.set_jd, step_s=1.0,
                progress=self._progress_reporter(0.52 + 0.12 * k / n_pass,
                                                 0.52 + 0.12 * (k + 1) / n_pass,
                                                 "采样天空轨迹",
                                                 items=("passes",))))
        pano_tracks, transit_details = [], []
        for k, pr in enumerate(pass_list):
            rise0, set0 = predictor.horizon_crossings(pr)
            report(0.64 + 0.20 * k / n_pass, "采样全景轨迹")
            pano_tracks.append(predictor.sky_track(rise0, set0, step_s=1.0))
            transit_details.append(predictor.transit_detail(pr.transit) if pr.transit else None)
        stars = None
        report(0.86, "读取亮星星表")
        try:
            from . import skybackground

            stars = skybackground.load_bright_stars(self.data_dir)
        except Exception as exc:
            self.queue.put(("log", f"星表不可用（夜间背景将无恒星）：{exc}"))
        self.passes = pass_list
        self.sky_tracks = tracks
        self.predictor = predictor
        self.queue.put(("log", f"共 {len(pass_list)} 次过境"
                               f"（其中可见 {sum(1 for p in pass_list if p.visible)} 次）。"))
        report(0.92, "绘制图表")
        self.queue.put(("passes", (pass_list, tracks, pano_tracks, transit_details, stars,
                                   site, horizon, tz, ds.sat_name, ds.body_name, start)))
        report(1.0, "计算完成")

    def _orbit_turns(self) -> float:
        try:
            return max(0.1, float(self._inp("orbit_turns")))
        except (TypeError, ValueError):
            return 1.0

    def _task_orbit(self):
        """Sample the satellite orbit and hand it to the two orbit tabs."""
        report = self._progress_reporter(0.02, 1.0, "计算轨道展示",
                                         items=("orbit",))
        report(0.02, "读取轨道数据")
        start, end, tz = self._read_window()
        jd0, jd1 = self._window_jd(start, end)
        ds = self._build_dataset(jd0, jd1)
        jd0, jd1 = self._clip_to_track(ds, jd0, jd1)
        report(0.35, "采样轨道")
        turns = self._orbit_turns()
        samples = orbit.build_orbit_samples(
            ds.sat_track, self.ts, jd0, jd1, step_s=10.0, orbits=turns,
            sun_track=ds.sun_track, name=ds.sat_name)
        if samples.revolutions + 0.01 < turns:
            self.queue.put(("log",
                            f"注意：窗口/星历只够显示 {samples.revolutions:.2f} 圈（请求 {turns:g} 圈）。"))
        self.queue.put(("log", f"轨道展示：{ds.sat_name}，{samples.n} 个采样点；"
                               f"{orbit.format_elements(samples.elements)}"))
        self.queue.put(("orbit", (samples, tz, ds.sat_track, ds.sun_track, ds.sat_name,
                                  jd0, jd1)))
        report(1.0, "计算完成")

    # ------------------------------------------------------------------
    # results
    # ------------------------------------------------------------------
    def _on_bands_ready(self, bands, meta, start, end):
        if not bands:
            self._show_map_message("该窗口内没有凌带")
            self._item_done.add("bands")
            return
        self._last_meta = meta
        self._last_map_window = (start, end)
        self._redraw_map()
        self._sig_bands = self._input_signature("bands")
        self._item_done.add("bands")
        self.notebook.select(self._tab_labels["凌带图"])
        mode = self.map_view_var.get()
        self._log(f"凌带图已更新（{mode}）：{len(bands)} 条带。")

    # ------------------------------------------------------------------
    # 凌带图页：全球 / 局部
    # ------------------------------------------------------------------
    def _on_map_view_changed(self):
        local = self.map_view_var.get() == MAP_VIEW_LOCAL
        try:
            self.map_radius_spin.configure(state="normal" if local else "disabled")
        except Exception:
            pass
        self._redraw_map()
        if local:
            self._prefetch_local_basemap()

    def _prefetch_local_basemap(self):
        """Download satellite/road tiles for the local map in a daemon thread."""
        try:
            site = self._read_site()
            radius = max(1.0, float(self._inp("map_radius", lambda: self.map_radius_var.get())))
        except Exception:
            return
        key = (round(site.lat, 5), round(site.lon, 5), round(radius, 2))
        if getattr(self, "_local_prefetch_key", None) == key:
            return
        self._local_prefetch_key = key
        data_dir = self.data_dir

        def worker():
            try:
                from . import minimap

                for provider in ("satellite", "roads"):
                    minimap.build_web_mosaic(
                        site.lat, site.lon, radius, data_dir=data_dir,
                        provider=provider, max_tiles=16, tile_timeout=6.0)
            except Exception as exc:  # pragma: no cover - defensive
                self.queue.put(("log", f"局部底图瓦片下载失败（将保留离线底图）：{exc}"))
            self.queue.put(("local_tiles_ready", (key,)))

        threading.Thread(target=worker, daemon=True).start()

    def _redraw_map(self):
        bands = getattr(self, "bands", None)
        if not bands:
            self._show_map_message("计算后在此显示凌带图\n（可在地图上单击选取观测点）")
            return
        meta = self._last_meta or {}
        local = self.map_view_var.get() == MAP_VIEW_LOCAL
        self.map_fig.clear()
        self.map_ax = self.map_fig.add_subplot(111)
        if local:
            try:
                site = self._read_site()
                self.site = site
            except Exception as exc:
                self._show_map_message(f"观测点无效：{exc}")
                return
            try:
                radius = max(1.0, float(self._inp("map_radius", lambda: self.map_radius_var.get())))
            except (TypeError, ValueError):
                radius = 50.0
            body = meta.get("body", "Moon")
            band_cn = "凌日带" if str(body).lower() in ("sun", "太阳") else "凌月带"
            sat_name = meta.get("satellite", "")
            tz = float(meta.get("utc_offset_hours", 0.0) or 0.0)
            title = f"{sat_name} {band_cn}局部图 · {workflow.site_label(site)}"
            start, end = getattr(self, "_last_map_window", (None, None))
            window = ""
            if start is not None and end is not None:
                window = (f"窗口 {start:%Y-%m-%d %H:%M} – {end:%Y-%m-%d %H:%M} UTC"
                          f"（{plot.tz_label(tz)}）｜")
            lines = [f"{window}中心 {site.lat:.4f}°N, {site.lon:.4f}°E｜"
                     f"范围 ±{radius:g} km（{2 * radius:g} km 方形）"]
            try:
                plot.draw_local_bands(
                    self.map_fig, self.map_ax, bands, self.ts, self.data_dir,
                    site, radius_km=radius, tz_hours=tz, meta=meta,
                    title=title, subtitle_lines=lines,
                    footnote="局部凌带图：以观测点为中心、以绘图半径为半边长；"
                             "地图上单击可重新选点。数据来源同全球凌带图。",
                    allow_download=False)
                # remember the transform used by click-to-move (axes are local km)
                self._local_map_site = (float(site.lat), float(site.lon))
                self._local_map_radius = float(radius)
                self.map_fig.subplots_adjust(left=0.075, right=0.985,
                                             top=0.875, bottom=0.095)
            except Exception as exc:  # pragma: no cover - GUI safety net
                self._show_map_message(f"局部凌带图绘制失败：\n{exc}")
                return
        else:
            title, lines, footnote = workflow.overview_texts(bands, self.ts, meta)
            plot.draw_overview(self.map_fig, self.map_ax, bands, self.ts,
                               self.data_dir, meta=meta, title=title,
                               subtitle_lines=lines, footnote=footnote)
            self.map_fig.subplots_adjust(left=0.06, right=0.995, top=0.885,
                                         bottom=0.075)
        if self.map_view_var.get() != MAP_VIEW_LOCAL:
            self._draw_site_marker()      # world map uses lon/lat coordinates
        self.map_canvas.draw_idle()
        if self.map_view_var.get() == MAP_VIEW_LOCAL:
            self._prefetch_local_basemap()

    @staticmethod
    def _min_body_sep_deg(track) -> float:
        """Minimum angular separation between the satellite and the body (deg)."""
        try:
            alt = np.radians(np.asarray(track["alt"], dtype=float))
            az = np.radians(np.asarray(track["az"], dtype=float))
            balt = np.radians(np.asarray(track["body_alt"], dtype=float))
            baz = np.radians(np.asarray(track["body_az"], dtype=float))
            cos_sep = (np.sin(alt) * np.sin(balt)
                       + np.cos(alt) * np.cos(balt) * np.cos(az - baz))
            return float(np.degrees(np.arccos(np.clip(cos_sep, -1.0, 1.0))).min())
        except Exception:
            return 180.0

    @staticmethod
    def _pass_event_text(pr, sep_deg: float) -> str:
        if pr.transit:
            return pr.transit.get("label", "")
        if pr.near_miss:
            return pr.near_miss.get("label", "")
        if sep_deg < 2.0:
            return f"近距 {sep_deg * 60.0:.1f}′（未凌）"
        return "—"

    def _on_passes_ready(self, pass_list, tracks, pano_tracks, transit_details, stars,
                         site, horizon, tz, sat_name, body_name, start):
        self.tree.delete(*self.tree.get_children())
        separations = [self._min_body_sep_deg(track) for track in tracks]
        self._pass_min_sep_deg = separations
        for i, pr in enumerate(pass_list):
            row = pr.row(self.ts, tz)
            event = self._pass_event_text(pr, separations[i])
            self.tree.insert("", "end", iid=str(i), values=(
                i + 1, row["rise_local"], row["culm_local"], row["set_local"],
                f"{pr.max_alt:.1f}", f"{pr.culm_az:.1f}", f"{pr.min_range_km:.0f}",
                "是" if pr.visible else "否", event or "—"))
        if not pass_list:
            self._sig_passes = self._input_signature("passes")
            self._refresh_sky_options()
            self._show_sky_message("该窗口内没有高于设定高度角的过境")
            self._item_done.update(("passes", "terrain"))
            self.notebook.select(self._tab_labels["天空轨迹"])
            return
        values = []
        for i, pr in enumerate(pass_list):
            sep_deg = separations[i]
            note = ""
            if pr.transit:
                note = f"  {pr.transit.get('label', '凌事件')}"
            elif pr.near_miss:
                note = f"  {pr.near_miss.get('label', '近距掠过')}"
            elif sep_deg < 2.0:
                note = f"  近距 {sep_deg * 60.0:.1f}′（未凌）"
            values.append(f"#{i + 1} 升 {workflow.local_datetime(self.ts, pr.rise_jd, tz):%H:%M:%S} "
                          f"最高 {pr.max_alt:.1f}° "
                          f"落 {workflow.local_datetime(self.ts, pr.set_jd, tz):%H:%M:%S}"
                          + ("  可见" if pr.visible else "") + note)
        values.append("全部过境")
        self.pass_combo["values"] = values
        best = max(range(len(pass_list)),
                   key=lambda k: (pass_list[k].visible, pass_list[k].max_alt))
        self.pass_combo.current(best)
        self._sky_context = (tracks, pass_list, site, horizon, tz, sat_name, body_name)
        self._pano_context = (pano_tracks, transit_details, stars, site, horizon, tz,
                              sat_name, body_name)
        self._redraw_sky()
        self._redraw_panorama()
        self._redraw_zoom()
        self._refresh_sky_options()
        self._show_sky_figure()
        self._sig_passes = self._input_signature("passes")
        self._redraw_terrain_view()
        self._item_done.update(("passes", "terrain"))
        self.notebook.select(self._tab_labels["天空轨迹"])
        self._log(f"过境列表已更新（{len(pass_list)} 次）。双击列表行可在"
                  f"「天空轨迹」页查看该次过境。")

    def _on_orbit_ready(self, samples, tz, track, sun_track, sat_name, jd0, jd1):
        self._orbit_context = (track, sun_track, sat_name, jd0, jd1, tz)
        self._orbit_samples = samples
        self._orbit_tz = tz
        self._draw_orbit_views(samples, tz)
        self._sig_orbit = self._input_signature("orbit")
        self._item_done.add("orbit")
        self.notebook.select(self._tab_labels["轨道"])
        self._log(f"轨道展示已更新：{sat_name}，{samples.revolutions:.2f} 圈，"
                  f"高度 {samples.altitude_min_km:.0f}–{samples.altitude_max_km:.0f} km。"
                  f"可在「轨道」页切换 3D / 2D 视图，播放或拖动时间条，"
                  f"或用 Ctrl+S 保存结果。")

    # ------------------------------------------------------------------
    # drawing
    # ------------------------------------------------------------------
    def _clear_site_marker(self):
        """Remove the observation-site star + label from the world map."""
        for artist in getattr(self, "_site_artists", []):
            try:
                artist.remove()
            except Exception:
                pass
        self._site_artists = []
        self._site_marker_visible = False

    def _draw_site_marker(self):
        if self.map_ax is None or not getattr(self, "_site_marker_visible", True):
            return
        try:
            lat = coords.parse_lat(self.lat_var.get())
            lon = coords.parse_lon(self.lon_var.get())
        except ValueError:
            return
        self._clear_site_marker()
        self._site_marker_visible = True
        star = self.map_ax.plot([lon], [lat], marker="*", markersize=15, color="#e03131",
                                markeredgecolor="white", markeredgewidth=0.8, zorder=20,
                                linestyle="none")[0]
        label = self.map_ax.annotate("观测点", (lon, lat), fontsize=8, color="#e03131",
                                     xytext=(6, 6), textcoords="offset points", zorder=20,
                                     bbox=dict(boxstyle="round,pad=0.12", fc="white",
                                               ec="none", alpha=0.75))
        self._site_artists = [star, label]

    def _on_map_click(self, event):
        if event.inaxes is None or self.map_ax is None:
            return
        if event.xdata is None or event.ydata is None:
            return
        if getattr(event, "button", 1) == 3:
            self._on_map_right_click()
            return
        if self.map_view_var.get() == MAP_VIEW_LOCAL:
            # local map axes are east/north km around ``_local_map_site`` (NOT
            # lon/lat degrees!) — convert the click offsets back to geodetic
            # coordinates before writing them into the input fields.
            centre = getattr(self, "_local_map_site", None)
            if centre is None:
                centre = (coords.parse_lat(self.lat_var.get()),
                          coords.parse_lon(self.lon_var.get()))
            centre_lat, centre_lon = centre
            east_km = float(event.xdata)
            north_km = float(event.ydata)
            cos_lat = max(0.05, math.cos(math.radians(centre_lat)))
            lat = centre_lat + north_km / 110.574
            lon = centre_lon + east_km / (111.320 * cos_lat)
            lon = ((lon + 180.0) % 360.0) - 180.0
        else:
            lon, lat = float(event.xdata), float(event.ydata)
        self.lat_var.set(f"{lat:.4f}")
        self.lon_var.set(f"{lon:.4f}")
        self._site_marker_visible = True
        if self.bands:
            if self.map_view_var.get() == MAP_VIEW_LOCAL:
                self._redraw_map()
            else:
                self._draw_site_marker()
                self.map_canvas.draw_idle()
        self._log(f"已选择观测点：纬度 {lat:+.4f}°，经度 {lon:+.4f}°")

    def _on_map_right_click(self):
        """Right click on the world map deletes the observation-site marker."""
        if not getattr(self, "_site_marker_visible", True):
            return
        self._clear_site_marker()
        self._log("已删除观测点标记（右键）。左键可重新选点。")
        try:
            self.map_canvas.draw_idle()
        except Exception:
            pass

    def _redraw_sky(self):
        if not self._pano_context:
            return
        pano_tracks, transit_details, stars, site, horizon, tz, sat_name, body_name = \
            self._pano_context
        pass_list = self.passes
        idx = self.pass_combo.current()
        body_cn = "太阳" if body_name == "sun" else "月球"
        site_text = workflow.site_label(site)
        try:
            min_alt = float(self.min_alt_var.get())
        except (TypeError, ValueError):
            min_alt = None
        if idx < 0 or idx >= len(pass_list):
            indices = list(range(min(6, len(pass_list))))
            selected = [pass_list[i] for i in indices]
            tr = []
            for k, i in enumerate(indices):
                item = dict(pano_tracks[i])   # horizon -> horizon
                item["color"] = plot.SKY_PALETTE[k % len(plot.SKY_PALETTE)]
                tr.append(item)
            highlight = None
            lead = selected[0]
            title = f"{sat_name} 天空轨迹 · {site_text}（全部过境）"
        else:
            indices = [idx]
            selected = [pass_list[idx]]
            tr = [dict(pano_tracks[idx])]
            tr[0]["color"] = plot.SKY_PALETTE[0]
            highlight = 0
            lead = pass_list[idx]
            title = (f"{sat_name} 天空轨迹 · {site_text}\n"
                     f"{workflow.local_datetime(self.ts, lead.rise_jd, tz):%Y-%m-%d} "
                     f"（{plot.tz_label(tz)}）" + ("   含凌事件" if lead.transit else ""))
            # clarify "path seems to pass through the body" situations: show the
            # true centre-to-centre closest approach (a real transit needs it to
            # be smaller than the body's angular radius)
            try:
                sep_deg = float(self._pass_min_sep_deg[idx])
            except Exception:
                sep_deg = None
            if sep_deg is not None and sep_deg < 5.0 and not lead.transit:
                as_min = sep_deg * 60.0
                title += (f"\n最近角距 {as_min:.1f}′（{body_cn}视半径 "
                          f"{lead.body_radius_deg * 60.0:.1f}′，未凌）")
        self.sky_fig.clear()
        self.sky_ax = self.sky_fig.add_subplot(111)
        self.sky_fig.subplots_adjust(left=0.02, right=0.98, top=0.90, bottom=0.02)
        plot.draw_sky_chart(self.sky_fig, self.sky_ax, self.ts, site, body_cn, tr,
                            horizon=horizon, passes=selected, tz_hours=tz,
                            satellite=sat_name, title=title, highlight=highlight,
                            sun_alt=lead.sun_alt, min_alt=min_alt,
                            pass_numbers=[i + 1 for i in indices],
                            stars=stars, star_eph=self.eph, star_jd=lead.culm_jd)
        self.sky_canvas.draw_idle()

    def _redraw_panorama(self):
        if not self._pano_context or not self.dataset:
            return
        pano_tracks, transit_details, stars, site, horizon, tz, sat_name, body_name = \
            self._pano_context
        idx = self.pass_combo.current()
        if idx < 0 or idx >= len(self.passes):
            # "全部过境" selected: show the most observable pass of the set
            idx = max(range(len(self.passes)),
                      key=lambda k: (self.passes[k].visible, self.passes[k].max_alt))
        try:
            panorama.draw_sky_panorama(
                self.pano_fig, self.ts, self.eph, site, self.dataset,
                [self.passes[idx]], [dict(pano_tracks[idx])], 0, horizon, tz,
                data_dir=self.data_dir, transit_detail=transit_details[idx],
                stars=stars, star_eph=self.eph)
            self.pano_canvas.draw_idle()
        except Exception as exc:  # pragma: no cover - GUI safety net
            self._log(f"全景图绘制失败：{exc}")
            self.pano_fig.clear()
            self.pano_ax = self.pano_fig.add_subplot(111)
            self.pano_ax.text(0.5, 0.5, f"全景图绘制失败：\n{exc}", ha="center",
                              va="center", fontsize=10, color="#a33",
                              transform=self.pano_ax.transAxes)
            self.pano_ax.set_axis_off()
            self.pano_canvas.draw_idle()

    def _on_zoom_frame_changed(self):
        if getattr(self, "_pano_context", None):
            self._redraw_zoom()

    def _redraw_zoom(self):
        """Draw the standalone occultation close-up on its own tab."""
        if not self._pano_context or not self.dataset:
            return
        pano_tracks, transit_details, stars, site, horizon, tz, sat_name, body_name = \
            self._pano_context
        idx = self.pass_combo.current()
        if idx < 0 or idx >= len(self.passes):
            idx = max(range(len(self.passes)),
                      key=lambda k: (self.passes[k].visible, self.passes[k].max_alt))
        detail = transit_details[idx] if idx < len(transit_details) else None
        if detail is None:
            self.zoom_fig.clear()
            self.zoom_ax = self.zoom_fig.add_subplot(111)
            self.zoom_ax.text(0.5, 0.5,
                              f"该次过境没有凌事件\n（选择下拉框里带“凌”的过境可查看放大图）",
                              ha="center", va="center", fontsize=11, color="#667788",
                              transform=self.zoom_ax.transAxes)
            self.zoom_ax.set_axis_off()
            self.zoom_canvas.draw_idle()
            return
        frame_label = self.zoom_frame_var.get()
        frame = "celestial" if "天球" in frame_label else "horizon"
        mirror = "镜像" in frame_label
        try:
            panorama.draw_occultation_zoom(
                self.zoom_fig, self.ts, self.eph, site, self.dataset, detail, horizon,
                tz, data_dir=self.data_dir, sun_alt=self.passes[idx].sun_alt,
                frame=frame, mirror=mirror)
            self.zoom_canvas.draw_idle()
        except Exception as exc:  # pragma: no cover - GUI safety net
            self._log(f"凌越放大图绘制失败：{exc}")
            self.zoom_fig.clear()
            self.zoom_ax = self.zoom_fig.add_subplot(111)
            self.zoom_ax.text(0.5, 0.5, f"凌越放大图绘制失败：\n{exc}", ha="center",
                              va="center", fontsize=10, color="#a33",
                              transform=self.zoom_ax.transAxes)
            self.zoom_ax.set_axis_off()
            self.zoom_canvas.draw_idle()

    # ------------------------------------------------------------------
    # 地形图页（v0.8）
    # ------------------------------------------------------------------
    def _show_terrain_message(self, text: str):
        self.terrain_fig.clear()
        self.terrain_ax = self.terrain_fig.add_subplot(111)
        self.terrain_ax.text(0.5, 0.5, text, ha="center", va="center",
                             fontsize=12, color="#667788",
                             transform=self.terrain_ax.transAxes)
        self.terrain_ax.set_axis_off()
        self.terrain_canvas.draw_idle()
        self._terrain_view_ready = False

    def _start_dem_download(self):
        if self.ts is None or self.eph is None:
            messagebox.showinfo("尚未就绪", "请等星历/时间基准加载完成后再试。")
            return
        try:
            site = self._read_site()
        except Exception as exc:
            messagebox.showerror("观测点无效", str(exc))
            return
        radius = float(self._inp("dem_radius") or 30)
        self._start_worker("下载地形数据（首次可能较慢）…",
                           self._task_download_dem, site, radius)

    def _task_download_dem(self, site, radius_km):
        dem = self._dem()
        try:
            label = dem.describe()
        except Exception:
            label = "DEM"
        self.queue.put(("log", f"地形下载：{label}，半径 {radius_km:g} km；"
                               f"每块 SRTM 1° 约 16 MB，慢速网络可能数分钟…"))
        keys = dem.setup(site.lat, site.lon, radius_km)
        horizon = terrain.terrain_horizon(
            site.lat, site.lon, elevation_m=None, radius_km=radius_km,
            az_step_deg=1.0, step_m=45.0, dem=dem)
        self.queue.put(("dem_ready", (horizon, dem, keys)))
        self.queue.put(("log", f"地形数据就绪：地面高程 {horizon['ground_m']:.0f} m，"
                               f"遮挡最大 {horizon['horizon_max']:.1f}°。"))

    def _on_dem_ready(self, horizon, dem, keys):
        self.horizon = horizon
        self._pass_dem = dem
        self._pass_dem_keys = keys
        if self.site is not None and horizon.get("ground_m"):
            self.site.elev_m = float(horizon["ground_m"])
        self._redraw_terrain_view()
        self.notebook.select(self._tab_labels["地形图"])
        self._log("地形数据已就绪；地形遮挡/可见性可能变化，可重新计算本地过境。")

    def _redraw_terrain_view(self):
        self._terrain_view_ready = False
        if self.dataset is None or self.site is None:
            self._show_terrain_message("先计算本地过境（②）后在此显示地形判读图")
            return
        if getattr(self, "horizon", None) is None:
            self._redraw_terrain_view_placeholder()
            return
        try:
            from . import terrainview
        except Exception as exc:  # pragma: no cover - optional module
            self._show_terrain_message(f"地形判读图模块不可用：{exc}")
            return

        site = self.site
        radius = float(self._inp("dem_radius") or 30)
        idx = self.pass_combo.current() if hasattr(self, "pass_combo") else -1
        passes = getattr(self, "passes", None) or []
        pass_obj = track = None
        if passes:
            if idx < 0 or idx >= len(passes):
                idx = max(range(len(passes)),
                          key=lambda k: (passes[k].visible, passes[k].max_alt))
            pass_obj = passes[idx]
            # The sky_tracks used by the sky chart start at the user's min-alt
            # threshold (default 10°), which would clamp the terrain figure's
            # "first observable" to E≈10°.  Use the geometric horizon crossing
            # track instead so appearance/disappearance can be near 0–2°.
            track = None
            try:
                if self.predictor is not None and pass_obj is not None:
                    rise0, set0 = self.predictor.horizon_crossings(pass_obj)
                    track = self.predictor.sky_track(rise0, set0, step_s=2.0)
            except Exception:
                track = None
            if track is None:
                try:
                    track = self.sky_tracks[idx]
                except Exception:
                    track = None
        dem = getattr(self, "_pass_dem", None) or self._dem()
        keys = getattr(self, "_pass_dem_keys", None)
        body_cn = "太阳" if getattr(self.dataset, "body_name", "moon") == "sun" else "月球"
        ctx = {
            "ts": self.ts,
            "site": site,
            "horizon": self.horizon,
            "dem": dem,
            "dem_keys": keys,
            "radius_km": radius,
            "tz_hours": float(self.tz_var.get() or 0),
            "data_dir": self.data_dir,
            "pass_obj": pass_obj,
            "track": track,
            "satellite": getattr(self.dataset, "sat_name", ""),
            "body_cn": body_cn,
            "title": None,
        }
        try:
            terrainview.draw_terrain_view(self.terrain_fig, ctx)
            self.terrain_fig.subplots_adjust(left=0.035, right=0.985,
                                             top=0.945, bottom=0.045)
            self.terrain_canvas.draw_idle()
            self._terrain_view_ready = True
        except Exception as exc:  # pragma: no cover - GUI safety net
            import traceback

            self._show_terrain_message(f"地形判读图绘制失败：\n{exc}")
            self._log("地形判读图失败：\n" + traceback.format_exc())

    def _redraw_terrain_view_placeholder(self):
        dem = getattr(self, "_pass_dem", None)
        missing = None
        try:
            if isinstance(dem, terrain.DemTiles):
                keys = getattr(self, "_pass_dem_keys", None) or \
                    dem.required_keys(self.site.lat, self.site.lon,
                                      float(self._inp("dem_radius") or 30))
                missing = dem.missing_tiles(keys)
        except Exception:
            missing = None
        if missing:
            self._show_terrain_message(
                f"地形瓦片未缓存（{len(missing)} 块，约 {len(missing) * 16} MB）\n"
                "请点击上方「下载/刷新地形数据」，下载完成后再重绘；\n"
                "也可以让它后台下载后重算本地过境。")
        else:
            self._show_terrain_message(
                "当前没有地形遮挡数据\n请勾选左侧「使用 DEM 地形遮挡」并重算本地过境，"
                "或点「下载/刷新地形数据」")

    # ------------------------------------------------------------------
    # 轨道页：3D/2D 共用时间控制器
    # ------------------------------------------------------------------
    def _orbit_speed(self) -> float:
        text = (self.orbit_speed_var.get()
                if hasattr(self, "orbit_speed_var") else "1×")
        return {"0.5×": 0.5, "1×": 1.0, "2×": 2.0, "4×": 4.0}.get(text, 1.0)

    def _orbit_state_text(self, index: int) -> str:
        samples = getattr(self, "_orbit_samples", None)
        if samples is None or samples.n == 0:
            return ""
        index = max(0, min(samples.n - 1, int(index)))
        if samples.sun_icrs is None:
            return ""
        return "阳光照射" if bool(samples.sunlit[index]) else "地影中"

    def _orbit_time_text(self, index: int) -> str:
        samples = getattr(self, "_orbit_samples", None)
        if samples is None or samples.n == 0:
            return "（尚未计算轨道）"
        index = max(0, min(samples.n - 1, int(index)))
        stamp = orbit._local_str(self.ts, float(samples.jd_tt[index]),
                                 self._orbit_tz, "%Y-%m-%d %H:%M:%S")
        state = self._orbit_state_text(index)
        return stamp + (f"　{state}" if state else "")

    def _stop_orbit_playback(self):
        self._orbit_playing = False
        after_id = getattr(self, "_orbit_after_id", None)
        if after_id is not None:
            try:
                self.root.after_cancel(after_id)
            except Exception:
                pass
            self._orbit_after_id = None
        if hasattr(self, "orbit_play_btn"):
            try:
                self.orbit_play_btn.configure(text="▶ 播放")
            except Exception:
                pass

    def _orbit_play_toggle(self):
        samples = getattr(self, "_orbit_samples", None)
        if samples is None:
            return
        if getattr(self, "_orbit_playing", False):
            self._stop_orbit_playback()
            return
        if getattr(self, "_orbit_index", 0) >= samples.n - 1:
            self._set_orbit_index(0)
        self._orbit_playing = True
        self.orbit_play_btn.configure(text="⏸ 暂停")
        self._orbit_tick()

    def _orbit_tick(self):
        samples = getattr(self, "_orbit_samples", None)
        if samples is None or not getattr(self, "_orbit_playing", False):
            return
        step = max(1, int(round(samples.n / 240.0 * self._orbit_speed())))
        index = min(samples.n - 1, getattr(self, "_orbit_index", 0) + step)
        self._set_orbit_index(index)
        if index >= samples.n - 1:
            self._stop_orbit_playback()
        else:
            self._orbit_after_id = self.root.after(45, self._orbit_tick)

    def _on_orbit_slider(self, value):
        if getattr(self, "_orbit_slider_guard", False):
            return
        if getattr(self, "_orbit_samples", None) is None:
            return
        self._stop_orbit_playback()
        self._set_orbit_index(int(round(float(value))))

    def _set_orbit_index(self, index: int, draw: bool = True):
        samples = getattr(self, "_orbit_samples", None)
        if samples is None or samples.n == 0:
            return
        index = max(0, min(samples.n - 1, int(index)))
        self._orbit_index = index
        try:
            if self._orbit3d_view is not None:
                self._orbit3d_view.update(index)
        except Exception as exc:  # pragma: no cover - GUI safety net
            self._log(f"3D 轨道时间更新失败：{exc}")
        try:
            if self._ground_anim is not None:
                self._ground_anim.update(index)
        except Exception as exc:  # pragma: no cover - GUI safety net
            self._log(f"2D 星下点时间更新失败：{exc}")
        try:
            self._orbit_slider_guard = True
            self.orbit_slider.set(index)
        finally:
            self._orbit_slider_guard = False
        self.orbit_time_var.set(self._orbit_time_text(index))
        if draw:
            if self.orbit_view_mode == "2d":
                self.ground_canvas.draw_idle()
            else:
                self.orbit3d_canvas.draw_idle()

    def _show_orbit_figure(self, mode: str | None = None):
        if mode is not None:
            self.orbit_view_mode = "2d" if mode == "2d" else "3d"
        if self.orbit_view_mode == "2d":
            self.orbit3d_frame.grid_remove()
            self.ground_frame.grid()
            self.orbit_frame_combo.configure(state="disabled")
        else:
            self.ground_frame.grid_remove()
            self.orbit3d_frame.grid()
            self.orbit_frame_combo.configure(state="readonly")
        if getattr(self, "orbit_time_var", None) is not None:
            self.orbit_time_var.set(self._orbit_time_text(
                getattr(self, "_orbit_index", 0)))

    def _on_orbit_view_changed(self):
        mode = "2d" if self.orbit_view_var.get() == ORBIT_VIEW_2D else "3d"
        self._show_orbit_figure(mode)

    def _on_orbit_frame_changed(self):
        if getattr(self, "_orbit_samples", None) is None:
            return
        self._stop_orbit_playback()
        self._rebuild_orbit3d_view()
        self._set_orbit_index(getattr(self, "_orbit_index", 0), draw=False)
        self._show_orbit_figure()
        if self.orbit_view_mode == "3d":
            self.orbit3d_canvas.draw_idle()
        self._log(f"3D 参考系已切换为 {self.orbit_frame_var.get()}。")

    def _rebuild_orbit3d_view(self):
        samples = getattr(self, "_orbit_samples", None)
        if samples is None:
            return
        try:
            elev = float(self.orbit3d_ax.elev)
            azim = float(self.orbit3d_ax.azim)
        except Exception:
            elev, azim = 22.0, -58.0
        frame = "ecef" if self.orbit_frame_var.get() == FRAME_ECEF else "eci"
        title, lines, foot = orbit.caption_lines(samples, self.ts,
                                                 self._orbit_tz, kind="3d")
        title = f"{samples.name} 3D 完整轨道"
        try:
            self._orbit3d_view = orbit.Orbit3DView(
                self.orbit3d_fig, samples, self.ts, self.data_dir,
                tz_hours=self._orbit_tz, frame=frame, title=title,
                subtitle_lines=lines, footnote=foot, view_elev=elev,
                view_azim=azim)
            self.orbit3d_ax = self._orbit3d_view.ax
            self.orbit3d_canvas.draw_idle()
        except Exception as exc:  # pragma: no cover - GUI safety net
            self._orbit3d_view = None
            self._log(f"3D 轨道绘制失败：{exc}")
            self.orbit3d_fig.clear()
            self.orbit3d_ax = self.orbit3d_fig.add_subplot(111, projection="3d")
            self.orbit3d_ax.text2D(0.5, 0.5, f"3D 轨道绘制失败：\n{exc}",
                                   ha="center", va="center", fontsize=11,
                                   color="#a33",
                                   transform=self.orbit3d_ax.transAxes)
            self.orbit3d_ax.set_axis_off()
            self.orbit3d_canvas.draw_idle()

    def _draw_orbit_views(self, samples, tz):
        """Build both orbit views; the visible one is chosen by the display combo."""
        self._orbit_samples = samples
        self._orbit_tz = float(tz)
        self._stop_orbit_playback()
        self._orbit_index = 0
        self._rebuild_orbit3d_view()
        # 2D animated ground track
        site = self.site
        if site is None:
            try:
                site = self._read_site()
                self.site = site
            except Exception:
                site = None
        title2, lines2, foot2 = orbit.caption_lines(samples, self.ts, tz,
                                                    kind="2d")
        title2 = f"{samples.name} 星下点轨迹（动画）"
        try:
            self.ground_fig.clear()
            self.ground_ax = self.ground_fig.add_subplot(111)
            self._ground_anim = orbit.GroundTrackAnimation(
                self.ground_fig, self.ground_ax, samples, self.ts,
                self.data_dir, tz_hours=tz, site=site, title=title2,
                subtitle_lines=lines2, footnote=foot2)
            self.ground_fig.subplots_adjust(left=0.055, right=0.995,
                                            top=0.880, bottom=0.075)
            self.ground_canvas.draw_idle()
        except Exception as exc:  # pragma: no cover - GUI safety net
            self._ground_anim = None
            self._log(f"2D 星下点轨迹绘制失败：{exc}")
            self.ground_fig.clear()
            self.ground_ax = self.ground_fig.add_subplot(111)
            self.ground_ax.text(0.5, 0.5, f"2D 星下点轨迹绘制失败：\n{exc}",
                                ha="center", va="center", fontsize=11,
                                color="#a33",
                                transform=self.ground_ax.transAxes)
            self.ground_ax.set_axis_off()
            self.ground_canvas.draw_idle()
        self.orbit_slider.configure(to=max(1.0, float(samples.n - 1)))
        self._set_orbit_index(0, draw=False)
        self._show_orbit_figure()
        self.orbit_play_btn.configure(state="normal")
        self.orbit3d_canvas.draw_idle()

    def _export_ground_gif(self):
        samples = getattr(self, "_orbit_samples", None)
        if samples is None:
            messagebox.showinfo("没有轨道数据", "请先点左侧“③ 轨道展示”计算一次。")
            return
        path = filedialog.asksaveasfilename(
            title="导出星下点轨迹动画 GIF", defaultextension=".gif",
            initialdir=self._export_dir, initialfile="ground_track_animation.gif",
            filetypes=[("GIF 动画", "*.gif")])
        if not path:
            return
        self._export_dir = os.path.dirname(os.path.abspath(path)) or self._export_dir
        self._start_worker("导出星下点轨迹动画 GIF…", self._task_ground_gif,
                           samples, path, self._orbit_tz)

    def _task_ground_gif(self, samples, path, tz):
        title, lines, foot = orbit.caption_lines(samples, self.ts, tz, kind="2d")
        title = f"{samples.name} 星下点轨迹动画（世界地图）"
        report = self._progress_reporter(0.02, 0.98, "导出动画")
        orbit.export_ground_track_gif(
            samples, self.ts, self.data_dir, path, tz_hours=tz, frames=48,
            fps=12, title=title, subtitle_lines=lines, footnote=foot,
            progress=lambda fraction, message=None: report(
                0.02 + 0.96 * float(fraction), message or "导出动画"))
        report(1.0, "动画已导出")
        self.queue.put(("log", f"星下点轨迹动画已导出：{path}"))

    def _redraw_orbit_views(self):
        """Re-sample the cached track (new revolution count) and rebuild views."""
        if not getattr(self, "_orbit_context", None) or self.ts is None:
            messagebox.showinfo("没有轨道数据", "请先点左侧“③ 轨道展示”计算一次。")
            return
        track, sun_track, sat_name, jd0, jd1, tz = self._orbit_context
        try:
            samples = orbit.build_orbit_samples(
                track, self.ts, jd0, jd1, step_s=10.0,
                orbits=self._orbit_turns(), sun_track=sun_track,
                name=sat_name)
        except Exception as exc:
            messagebox.showerror("重绘失败", str(exc))
            return
        self._draw_orbit_views(samples, tz)
        self._log(f"轨道展示已按 {self._orbit_turns():g} 圈重绘。")

    # ------------------------------------------------------------------
    # 天空轨迹页：圆形/全景/凌越 视图切换
    # ------------------------------------------------------------------
    def _sky_option_values(self) -> list[str]:
        values = [SKY_POLAR, SKY_PANO]
        if any(getattr(p, "transit", None) for p in getattr(self, "passes", [])):
            values.append(SKY_ZOOM)
        return values

    def _refresh_sky_options(self):
        values = self._sky_option_values()
        self.sky_view_combo.configure(values=values)
        if self.sky_view_var.get() not in values:
            self.sky_view_var.set(SKY_PANO if SKY_PANO in values else values[0])
        self._show_sky_figure()

    def _show_sky_figure(self, option: str | None = None):
        if option is not None:
            self.sky_view_var.set(option)
        current = self.sky_view_var.get()
        frames = {SKY_POLAR: self.sky_frame, SKY_PANO: self.pano_frame,
                  SKY_ZOOM: self.zoom_frame}
        for name, frame in frames.items():
            if name == current:
                frame.grid()
            else:
                frame.grid_remove()
        self.sky_view_mode = current

    def _on_sky_view_changed(self):
        if self.sky_view_var.get() == SKY_ZOOM and \
                SKY_ZOOM not in self._sky_option_values():
            self.sky_view_var.set(SKY_PANO)
            messagebox.showinfo("没有凌事件",
                                "当前过境列表中没有凌事件，已切换为全景图。")
        self._show_sky_figure()

    def _input_signature(self, kind: str):
        """Signature of the inputs a tab's data depends on (main thread)."""
        snap = self._collect_inputs()
        common = ("date", "days", "tz", "ephem_source", "norad", "oem_path")
        if kind == "orbit":
            keys = common + ("body",)
        elif kind == "bands":
            keys = common + ("body", "step_s")
        else:  # passes / terrain
            keys = common + ("body", "min_alt", "terrain", "dem_source",
                             "dem_zoom", "dem_radius", "sat_radius_m",
                             "lat", "lon", "elev")
        return tuple(snap.get(key) for key in keys)

    def _tab_data_is_stale(self, kind: str) -> bool:
        signature = self._input_signature(kind)
        return signature != getattr(self, "_sig_" + kind, None)

    def _redraw_orbit_tab(self):
        if self._tab_data_is_stale("orbit") or getattr(self, "_orbit_context", None) is None:
            self._run_orbit()
        else:
            self._redraw_with_progress("orbit", self._redraw_orbit_views, "重算轨道")

    def _redraw_bands_tab(self):
        if self._tab_data_is_stale("bands") or not getattr(self, "bands", None):
            self._run_bands()
        else:
            self._redraw_with_progress("bands", self._redraw_map, "重绘凌带图")

    def _redraw_sky_tab(self):
        if self._tab_data_is_stale("passes") or not getattr(self, "passes", None):
            self._run_passes()
        else:
            self._redraw_with_progress("passes", self._redraw_all, "重绘天空轨迹")

    def _redraw_terrain_tab(self):
        if self._tab_data_is_stale("passes") or not getattr(self, "passes", None):
            self._run_passes()
        else:
            self._redraw_with_progress("terrain", self._redraw_terrain_view,
                                       "重绘地形图")

    def _redraw_all(self):
        self._redraw_sky()
        self._redraw_panorama()
        self._redraw_zoom()
        self._redraw_terrain_view()

    def _on_tree_double_click(self, event):
        item = self.tree.identify_row(event.y)
        if not item or not self.passes:
            return
        idx = int(item)
        if idx < len(self.passes):
            self.pass_combo.current(idx)
            self._show_sky_figure(SKY_PANO)
            self.notebook.select(self._tab_labels["天空轨迹"])
            self._redraw_all()

    def _show_map_message(self, text):
        self.map_fig.clear()
        self.map_ax = self.map_fig.add_subplot(111)
        self.map_ax.text(0.5, 0.5, text, ha="center", va="center", fontsize=12,
                         color="#667788", transform=self.map_ax.transAxes)
        self.map_ax.set_axis_off()
        self.map_canvas.draw_idle()

    def _show_sky_message(self, text):
        self.sky_fig.clear()
        self.sky_ax = self.sky_fig.add_subplot(111)
        self.sky_ax.text(0.5, 0.5, text, ha="center", va="center", fontsize=11,
                         color="#667788", transform=self.sky_ax.transAxes)
        self.sky_ax.set_axis_off()
        self.sky_canvas.draw_idle()

    # ------------------------------------------------------------------
    # actions
    # ------------------------------------------------------------------
    def _run_all(self):
        self._begin_item_progress(("orbit", "bands", "passes", "terrain"),
                                  "一键计算排队中")
        self._overall_active = True
        self._overall_window = (0.0, 0.02)
        self.progress.configure(value=0.0)
        self.progress_var.set("0%")
        self.status_var.set("一键计算：准备中… 0%")
        self._start_worker("一键计算（轨道 + 凌带 + 过境 + 地形）…", self._task_all)

    def _task_all(self):
        """Compute all four products in one worker (used by the single left button)."""
        self.queue.put(("log", "一键计算开始：轨道 → 凌带 → 本地过境/地形图 …"))
        try:
            self._overall_window = (0.02, 0.20)
            self.queue.put(("item_begin", (("orbit",), "计算轨道")))
            self._task_orbit()
            self._overall_window = (0.20, 0.58)
            self.queue.put(("item_begin", (("bands",), "计算凌带")))
            self._task_bands()
            self._overall_window = (0.58, 0.99)
            self.queue.put(("item_begin", (("passes", "terrain"),
                                           "计算本地过境与地形图")))
            self._task_passes()
            self.queue.put(("progress", (100, "一键计算完成")))
            self.queue.put(("log", "一键计算完成。"))
        finally:
            self._overall_active = False
            self._overall_window = (0.0, 1.0)

    def _run_bands(self):
        self._overall_active = False
        self._begin_item_progress(("bands",), "计算凌带")
        if self.ts is None:
            messagebox.showinfo("请稍候", "时间系统仍在初始化。")
            return
        self._start_worker("计算全球凌日/凌月带…", self._task_bands)

    def _run_passes(self):
        self._overall_active = False
        self._begin_item_progress(("passes", "terrain"), "计算本地过境")
        if self.ts is None:
            messagebox.showinfo("请稍候", "时间系统仍在初始化。")
            return
        try:
            self._read_site()
            self._read_window()
        except Exception as exc:
            messagebox.showerror("输入有误", str(exc))
            return
        self._start_worker("计算本地过境与天空轨迹…", self._task_passes)

    def _run_orbit(self):
        self._overall_active = False
        self._begin_item_progress(("orbit",), "计算轨道")
        if self.ts is None:
            messagebox.showinfo("请稍候", "时间系统仍在初始化。")
            return
        try:
            self._read_window()
            turns = self._orbit_turns()
        except Exception as exc:
            messagebox.showerror("输入有误", str(exc))
            return
        self._start_worker(f"计算轨道展示（{turns:g} 圈）…", self._task_orbit)

    def _current_figure(self):
        label = self.notebook.tab(self.notebook.select(), "text")
        if label == "轨道":
            if getattr(self, "orbit_view_mode", "3d") == "2d":
                return self.ground_fig
            return self.orbit3d_fig
        if label == "天空轨迹":
            return {SKY_POLAR: self.sky_fig, SKY_PANO: self.pano_fig,
                    SKY_ZOOM: self.zoom_fig}.get(
                        getattr(self, "sky_view_mode", SKY_POLAR),
                        self.sky_fig)
        if label == "地形图":
            return self.terrain_fig
        return self.map_fig

    def _save_current_figure(self):
        path = filedialog.asksaveasfilename(
            title="保存当前图", defaultextension=".png",
            filetypes=[("PNG 图片", "*.png"), ("PDF", "*.pdf")])
        if not path:
            return
        try:
            self._current_figure().savefig(path, dpi=180)
            self._log(f"图片已保存：{path}")
        except Exception as exc:
            messagebox.showerror("保存失败", str(exc))

    def _save_band_kml(self):
        """Export the computed global bands as a KML file (Google Earth)."""
        if not self.bands:
            messagebox.showinfo("没有凌带", "请先计算全球凌带（Ctrl+B）。")
            return
        default = os.path.join(self._export_dir, "satocc_bands.kml")
        path = filedialog.asksaveasfilename(
            title="导出凌带 KML", defaultextension=".kml",
            initialdir=self._export_dir, initialfile="satocc_bands.kml",
            filetypes=[("KML (Google Earth)", "*.kml")])
        if not path:
            return
        try:
            meta = dict(self._last_meta or {})
            output.write_kml(self.bands, self.ts, path, meta=meta)
            self._export_dir = os.path.dirname(os.path.abspath(path)) or self._export_dir
            self._log(f"凌带 KML 已导出：{path}（{len(self.bands)} 条带）")
            messagebox.showinfo("已导出", f"凌带 KML 已保存到：\n{path}")
        except Exception as exc:
            messagebox.showerror("导出失败", str(exc))

    def _save_results(self):
        has_orbit = getattr(self, "_orbit_samples", None) is not None
        if not self.bands and not self.passes and not has_orbit:
            messagebox.showinfo("没有结果", "请先计算凌带、过境或轨道展示。")
            return
        directory = filedialog.askdirectory(title="选择保存目录", initialdir=self._export_dir)
        if not directory:
            return
        self._export_dir = directory
        stamp = dt.datetime.now().strftime("%Y%m%dT%H%M%S")
        sub = os.path.join(directory, f"satocc_{stamp}")
        os.makedirs(sub, exist_ok=True)
        written = []
        try:
            if self.bands:
                meta = self._last_meta
                prefix = os.path.join(sub, "bands")
                written.append(output.write_geojson(self.bands, self.ts, prefix + ".geojson",
                                                    meta=meta))
                written.append(output.write_csv(self.bands, self.ts, prefix + ".csv"))
                written.append(output.write_kml(self.bands, self.ts, prefix + ".kml", meta=meta))
                with open(prefix + "_summary.json", "w", encoding="utf-8") as fh:
                    json.dump({"meta": meta,
                               "bands": [b.summary(self.ts) for b in self.bands]},
                              fh, indent=2, ensure_ascii=False, default=str)
                written.append(prefix + "_summary.json")
                self.map_fig.savefig(os.path.join(sub, "bands_map.png"), dpi=180)
                written.append(os.path.join(sub, "bands_map.png"))
            if self.passes and self._sky_context:
                tz = self._sky_context[4]
                prefix = os.path.join(sub, "passes")
                with open(prefix + ".json", "w", encoding="utf-8") as fh:
                    json.dump({"site": {"lat": self.site.lat, "lon": self.site.lon,
                                        "elev_m": self.site.elev_m},
                               "passes": [p.row(self.ts, tz) for p in self.passes]},
                              fh, indent=2, ensure_ascii=False, default=str)
                written.append(prefix + ".json")
                self.sky_fig.savefig(os.path.join(sub, "sky_track.png"), dpi=180)
                written.append(os.path.join(sub, "sky_track.png"))
                if self._pano_context:
                    self.pano_fig.savefig(os.path.join(sub, "sky_panorama.png"), dpi=180)
                    written.append(os.path.join(sub, "sky_panorama.png"))
                    pano_tracks, transit_details = self._pano_context[0], self._pano_context[1]
                    idx = self.pass_combo.current()
                    if 0 <= idx < len(transit_details) and transit_details[idx]:
                        self.zoom_fig.savefig(os.path.join(sub, "occultation_zoom.png"),
                                              dpi=200)
                        written.append(os.path.join(sub, "occultation_zoom.png"))
                if getattr(self, "_terrain_view_ready", False):
                    path_terrain = os.path.join(sub, "terrain_view.png")
                    self.terrain_fig.savefig(path_terrain, dpi=180)
                    written.append(path_terrain)
            if has_orbit:
                samples = self._orbit_samples
                tz = getattr(self, "_orbit_tz", 0.0)
                path3d = os.path.join(sub, "orbit_3d.png")
                self.orbit3d_fig.savefig(path3d, dpi=180)
                written.append(path3d)
                path2d = os.path.join(sub, "ground_track.png")
                self.ground_fig.savefig(path2d, dpi=180)
                written.append(path2d)
                written.append(orbit.write_csv(samples, self.ts,
                                               os.path.join(sub, "ground_track.csv"),
                                               tz_hours=tz))
                info_path = os.path.join(sub, "orbit.json")
                with open(info_path, "w", encoding="utf-8") as fh:
                    json.dump({"meta": samples.meta,
                               "summary": orbit.summary(samples, self.ts, tz)},
                              fh, indent=2, ensure_ascii=False, default=str)
                written.append(info_path)
            self._log("结果已保存：\n  " + "\n  ".join(written))
            messagebox.showinfo("已保存", f"结果已保存到：\n{sub}")
        except Exception as exc:
            messagebox.showerror("保存失败", str(exc))

    def _about(self):
        messagebox.showinfo("关于 satocc", (
            f"satocc {__version__}\n\n"
            "卫星凌日/凌月带与本地过境、天空轨迹计算。\n"
            "「轨道」页：3D 完整轨道（可选地心惯性系 / 地心地固系，卫星位置"
            "可播放/拖动时间条）与 2D 星下点轨迹动画（昼夜分界随时间移动）。\n"
            "「天空轨迹」页：圆形天顶图 / 全景图 / 凌越局部放大（仅有凌事件时）。\n"
            "轨道：CelesTrak GP / NASA JSC OEM（ISS）/ 中国载人航天工程办公室 OEM"
            "（中国空间站，BACC）；\n"
            "天体：JPL DE421；地球定向：IERS finals2000A（含极移）；\n"
            "地形：SRTM 1″（Mapzen skadi，默认）或 AWS Terrarium 瓦片。\n"
            "观测点可输入十进制或度分秒（如 39°54′15.1″N）。\n"
            "地图左键选点、右键删除观测点标记。\n\n"
            "独立几何预报，非官方预报；凌带位置主要受 TLE 精度限制（0.2–0.7 km）。"))


def launch(data_dir: str | None = None, ephem: str | None = None) -> int:
    root = tk.Tk()
    try:
        root.tk.call("tk", "scaling", 1.15)
    except Exception:
        pass
    apply_window_icon(root)
    SatoccApp(root, data_dir=data_dir, ephem=ephem)
    root.mainloop()
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(launch())
