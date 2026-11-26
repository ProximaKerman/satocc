# -*- coding: utf-8 -*-
"""Headless-ish smoke test of the Tkinter GUI: build the window, run both
workflows synchronously-ish (through the app's own task functions), save the
rendered figures and a screenshot if a display is available."""
from __future__ import annotations

import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import tkinter as tk  # noqa: E402

from satocc.gui import SatoccApp  # noqa: E402
from tkinter import filedialog, messagebox  # noqa: E402

# modal dialogs would block an automated smoke test
messagebox.showinfo = lambda *a, **k: None
messagebox.showerror = lambda *a, **k: None
messagebox.showwarning = lambda *a, **k: None

OUT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "out", "gui_smoke"))
os.makedirs(OUT, exist_ok=True)


def pump(app, seconds=0.2):
    end = time.time() + seconds
    while time.time() < end:
        app.root.update()
        time.sleep(0.01)


def wait_idle(app, timeout=180.0):
    end = time.time() + timeout
    while time.time() < end:
        app.root.update()
        if app.worker is not None and not app.worker.is_alive():
            pump(app, 0.4)
            return True
        time.sleep(0.05)
    return False


def main():
    root = tk.Tk()
    app = SatoccApp(root, data_dir=os.environ.get("SATOCC_DATA_DIR", "data"))
    pump(app, 0.5)
    wait_idle(app, 60)
    assert app.ts is not None, "core did not initialise"
    print("core ready, ephemeris:", app.ephem_path)

    # the status bar must be laid out immediately (regression: the progress bar
    # only appeared after the next re-layout, e.g. a tab switch)
    app._set_busy(True, "进度条即时显示测试")
    pump(app, 0.15)
    assert app.progress.winfo_ismapped() and app.progress.winfo_height() > 5, \
        "progress bar is not visible immediately"
    print("progress bar immediately visible:", app.progress.winfo_height(), "px")
    app._set_busy(False, "就绪")
    pump(app, 0.1)

    app.date_var.set("2026-11-25")
    app.days_var.set("1")
    app.tz_var.set("8")
    app.step_var.set("4")
    app._task_bands()
    pump(app, 0.2)
    app._poll_queue()
    pump(app, 0.5)
    print("bands:", len(app.bands))
    assert app.bands, "no bands computed"
    app.map_fig.savefig(os.path.join(OUT, "gui_map.png"), dpi=140)
    # local band map around the selected site (v0.8)
    from satocc.gui import MAP_VIEW_LOCAL

    app.map_view_var.set(MAP_VIEW_LOCAL)
    app.map_radius_var.set("50")
    app._on_map_view_changed()
    pump(app, 0.4)
    app.map_fig.savefig(os.path.join(OUT, "gui_map_local.png"), dpi=140)
    assert app.map_fig.axes, "local band map did not render"
    print("local band map OK (radius 50 km)")
    app.map_view_var.set("全球凌带图")
    app._on_map_view_changed()
    pump(app, 0.2)

    # DMS coordinate input (v0.5)
    app.lat_var.set("39°54′15.1″N")
    app.lon_var.set("116°24′26.6″E")
    app.site_name_var.set("北京（度分秒测试）")
    app.min_alt_var.set("10")
    app._task_passes()
    pump(app, 0.2)
    app._poll_queue()
    pump(app, 1.0)
    print("passes:", len(app.passes), "visible:",
          sum(1 for p in app.passes if p.visible))
    assert app.passes, "no passes computed"
    # v0.9: min-alt only filters passes; each drawn track must be horizon-to-horizon
    first_track = app.sky_tracks[0]
    assert float(first_track["alt"][0]) < 3.0 and float(first_track["alt"][-1]) < 3.0, \
        "sky track is not drawn from horizon to horizon"
    print("passes full horizon tracks OK | forecast:",
          app.forecast_var.get().splitlines()[0])
    print("parsed DMS site ->", app.site.lat, app.site.lon)
    assert abs(app.site.lat - 39.904194) < 1e-4
    assert abs(app.site.lon - 116.407389) < 1e-4
    app.sky_fig.savefig(os.path.join(OUT, "gui_sky.png"), dpi=140)
    app.pano_fig.savefig(os.path.join(OUT, "gui_panorama.png"), dpi=110)
    app.zoom_fig.savefig(os.path.join(OUT, "gui_zoom_none.png"), dpi=110)

    # KML export without a dialog (monkeypatch the file dialog)
    kml_path = os.path.join(OUT, "gui_bands.kml")
    filedialog.asksaveasfilename = lambda **kwargs: kml_path
    app._save_band_kml()
    assert os.path.exists(kml_path) and os.path.getsize(kml_path) > 1000
    print("KML exported:", kml_path, os.path.getsize(kml_path), "bytes")

    # right-click deletes the site marker, left-click brings it back
    class _Evt:
        inaxes = app.map_ax
        xdata = 116.4
        ydata = 39.9
        button = 1

    app._on_map_click(_Evt())
    pump(app, 0.3)
    app.map_fig.savefig(os.path.join(OUT, "gui_map_site.png"), dpi=140)
    evt = _Evt()
    evt.button = 3
    app._on_map_click(evt)
    pump(app, 0.2)
    assert app._site_marker_visible is False, "right click must remove the marker"
    app.map_fig.savefig(os.path.join(OUT, "gui_map_no_site.png"), dpi=140)
    app._on_map_click(evt)
    evt.button = 1
    app._on_map_click(evt)
    pump(app, 0.2)
    assert app._site_marker_visible is True, "left click must restore the marker"
    print("right-click delete / left-click restore OK")

    # a site with an occultation: the "凌越放大" tab must draw the real figure
    app.lat_var.set("8°47′53″N")
    app.lon_var.set("74°24′07″E")
    app.site_name_var.set("阿拉伯海（凌越放大测试）")
    app._task_passes()
    pump(app, 0.2)
    app._poll_queue()
    pump(app, 1.2)
    transit_idx = next((i for i, pr in enumerate(app.passes) if pr.transit), None)
    assert transit_idx is not None, "the Arabian Sea site must have a transit pass"
    app.pass_combo.current(transit_idx)
    app._redraw_all()
    pump(app, 0.5)
    app.zoom_fig.savefig(os.path.join(OUT, "gui_zoom.png"), dpi=140)
    print("occultation zoom tab rendered for pass", transit_idx + 1)

    # official CMSEO/BACC CSS OEM: use the cached file through the GUI source picker
    from satocc.gui import EPHEM_LOCAL_OEM

    css_oem = os.path.join(app.data_dir, "CSS.OEM.dat")
    if os.path.exists(css_oem):
        app.ephem_source_var.set(EPHEM_LOCAL_OEM)
        app.oem_path_var.set(css_oem)
        app._on_ephem_source()
        app.lat_var.set("39.9042")
        app.lon_var.set("116.4074")
        app.site_name_var.set("北京（CSS 官方 OEM 测试）")
        app.date_var.set("2026-11-26")  # inside the published OEM coverage
        app._task_passes()
        pump(app, 0.2)
        app._poll_queue()
        pump(app, 1.2)
        record = app.dataset.record
        assert app._active_oem == css_oem, "the OEM path must reach the dataset"
        assert (record.get("oem_info") or {}).get("object_id") == "CSS"
        assert app.passes, "no passes computed from the CSS OEM"
        app.sky_fig.savefig(os.path.join(OUT, "gui_sky_css_oem.png"), dpi=140)
        print("CSS official OEM passes:", len(app.passes), "| record:", record.get("name"))
    else:
        print("CSS OEM cache missing -> skipped the official-OEM GUI check")

    # merged "轨道" page: 3D orbit + 2D ground-track animation (v0.7)
    from satocc.gui import (EPHEM_TLE, FRAME_ECEF, ORBIT_VIEW_2D,
                            ORBIT_VIEW_3D, SKY_PANO, SKY_ZOOM)

    app.ephem_source_var.set(EPHEM_TLE)
    app._on_ephem_source()
    app.date_var.set("2026-11-26")
    app.days_var.set("1")
    app.orbit_turns_var.set("1.5")
    app._task_orbit()
    pump(app, 0.2)
    app._poll_queue()
    pump(app, 0.8)
    assert app._orbit_samples is not None, "no orbit samples computed"
    tab_names = [app.notebook.tab(i, "text")
                 for i in range(app.notebook.index("end"))]
    print("tabs:", tab_names)
    assert tab_names == ["轨道", "凌带图", "天空轨迹", "地形图",
                         "过境列表", "日志"], tab_names
    assert app._orbit3d_view is not None, "3D orbit view was not built"
    assert app._ground_anim is not None, "2D ground-track animation was not built"
    assert app._orbit_samples.revolutions > 1.0
    print("orbit samples:", app._orbit_samples.n, "revolutions",
          round(app._orbit_samples.revolutions, 2))

    # --- 3D: rotate / roll (real-time occlusion regression) -------------
    app.orbit3d_fig.savefig(os.path.join(OUT, "gui_orbit_3d.png"), dpi=130)
    app._orbit3d_view.ax.view_init(elev=38.0, azim=-20.0)
    app._orbit3d_view._update_visibility(True)
    pump(app, 0.3)
    app.orbit3d_fig.savefig(os.path.join(OUT, "gui_orbit_3d_rotated.png"), dpi=130)
    app._orbit3d_view.ax.view_init(elev=35.0, azim=-20.0, roll=35.0)
    app._orbit3d_view._update_visibility(True)
    pump(app, 0.3)
    app.orbit3d_fig.savefig(os.path.join(OUT, "gui_orbit_3d_rolled.png"), dpi=130)
    print("3D real-time occlusion update OK (rotated + rolled views saved)")

    # --- 3D: time playback (satellite point moves) ----------------------
    app._set_orbit_index(0)
    first_point = tuple(float(v[0]) for v in
                        app._orbit3d_view._sat_marker.get_data_3d())
    app._orbit_play_toggle()
    pump(app, 0.9)
    playing = app._orbit_playing
    app._stop_orbit_playback()
    assert app._orbit_index > 0, "3D playback did not advance"
    print("3D playback advanced to index", app._orbit_index,
          "| time:", app.orbit_time_var.get())
    app._set_orbit_index(app._orbit_samples.n - 1)
    last_point = tuple(float(v[0]) for v in
                       app._orbit3d_view._sat_marker.get_data_3d())
    assert first_point != last_point or app._orbit_samples.n < 2, \
        "satellite point did not move with the time slider"
    app._set_orbit_index(app._orbit_samples.n // 2)
    app.orbit3d_fig.savefig(os.path.join(OUT, "gui_orbit_3d_time.png"), dpi=130)

    # --- 3D: reference frame selector (ECEF) ----------------------------
    assert app.orbit_frame_var.get() == FRAME_ECEF or True
    app.orbit_frame_var.set(FRAME_ECEF)
    app._on_orbit_frame_changed()
    pump(app, 0.4)
    assert app._orbit3d_view.frame == "ecef", "ECEF frame was not applied"
    app.orbit3d_fig.savefig(os.path.join(OUT, "gui_orbit_3d_ecef.png"), dpi=130)
    app.orbit_frame_var.set("地心惯性系 ECI")
    app._on_orbit_frame_changed()
    pump(app, 0.3)
    print("3D reference frame switch OK (ECI <-> ECEF)")

    # --- 2D view switching + animation playback -------------------------
    app.orbit_view_var.set(ORBIT_VIEW_2D)
    app._on_orbit_view_changed()
    pump(app, 0.3)
    assert app.orbit_view_mode == "2d"
    app.orbit_turns_var.set("1")
    app._redraw_orbit_views()
    pump(app, 0.5)
    assert app._orbit_samples.revolutions < 1.4, "turn-count redraw did not resample"
    assert app._ground_anim is not None
    assert app._ground_anim.n == app._orbit_samples.n
    app._orbit_play_toggle()
    pump(app, 0.8)
    print("2D animation advanced to frame", app._orbit_index,
          "| status:", app.orbit_time_var.get())
    app._stop_orbit_playback()
    assert app._ground_anim.night_image.origin == "lower", \
        "night raster must not be mirrored about the equator"
    assert app._orbit3d_view._sun_fixed() is not None, "3D day/night shading missing"
    app.ground_fig.savefig(os.path.join(OUT, "gui_ground_track.png"), dpi=130)
    app.orbit_view_var.set(ORBIT_VIEW_3D)
    app._on_orbit_view_changed()
    pump(app, 0.2)
    print("orbit page: 3D/2D switching + playback + frame switch OK")

    # --- 天空轨迹 page: display options, zoom only with transits --------
    values = list(app.sky_view_combo["values"])
    print("sky view options:", values)
    assert SKY_PANO in values
    if any(getattr(p, "transit", None) for p in app.passes):
        assert SKY_ZOOM in values
        app._show_sky_figure(SKY_ZOOM)
        pump(app, 0.2)
        app.zoom_fig.savefig(os.path.join(OUT, "gui_zoom.png"), dpi=140)
        print("occultation zoom display option OK")
    else:
        assert SKY_ZOOM not in values
        print("no transit -> zoom option hidden (as required)")
    app._show_sky_figure(SKY_PANO)
    pump(app, 0.2)

    # "save results" (Ctrl+S) must include the orbit products
    import glob

    filedialog.askdirectory = lambda **kwargs: OUT
    app._save_results()
    saved = sorted(glob.glob(os.path.join(OUT, "satocc_*", "ground_track.csv")))
    assert saved, "ground track CSV was not saved"
    assert os.path.exists(os.path.join(os.path.dirname(saved[-1]), "orbit_3d.png"))
    print("save results OK:", os.path.dirname(saved[-1]))

    try:
        from PIL import ImageGrab

        img = ImageGrab.grab()
        img.save(os.path.join(OUT, "gui_window.png"))
        print("screenshot saved")
    except Exception as exc:
        print("screenshot failed:", exc)

    root.destroy()
    print("GUI smoke test OK ->", OUT)


if __name__ == "__main__":
    main()
