# -*- coding: utf-8 -*-
"""Time scales, Earth orientation and ephemeris loading.

The tool needs three pieces of "infrastructure" data:

* a leap-second table and UT1-UTC / polar-motion values (IERS) so that
  *TT/UTC* and *GCRS/ITRS* conversions are right to the metre;
* a JPL planetary ephemeris (DE421, and DE440 when available) for the
  geocentric position of the Moon and Sun;
* the satellite's own orbit (TLE or CCSDS-OEM).

``skyfield`` bundles the leap-second table; ``astropy-iers-data`` (a normal
dependency of Astropy) ships a recent ``finals2000A.all``.  If neither is
present the code falls back to Skyfield's built-in (frozen) tables, which are
fine for geometry but should not be used for metre-level work.
"""
from __future__ import annotations

import os
import shutil
import sys
import warnings

from skyfield.api import load as _skyfield_load

#: files that may be needed locally, in order of preference
DEFAULT_EPHEMERIS_NAMES = ("de440s.bsp", "de430.bsp", "de421.bsp")

_HERE = os.path.dirname(os.path.abspath(__file__))
if getattr(sys, "frozen", False):  # PyInstaller: data files live next to the package
    DEFAULT_DATA_DIR = os.path.join(getattr(sys, "_MEIPASS", os.path.dirname(_HERE)),
                                    "data")
else:
    DEFAULT_DATA_DIR = os.path.join(os.path.dirname(_HERE), "data")


# ---------------------------------------------------------------------------
# file helpers
# ---------------------------------------------------------------------------

def _atomic_copy_file(src: str, dst: str) -> None:
    """Copy ``src`` to ``dst`` through a temporary file (never half-written)."""
    tmp = dst + ".part"
    try:
        with open(src, "rb") as fsrc, open(tmp, "wb") as fdst:
            shutil.copyfileobj(fsrc, fdst)
        os.replace(tmp, dst)
    except OSError:
        try:
            os.remove(tmp)
        except OSError:
            pass
        raise


def _finals_mjd_bounds(path: str):
    """Return ``(first_mjd, last_mjd)`` of a usable finals2000A.all, else None.

    A file copied during an interrupted write is often truncated (or otherwise
    corrupt); requiring dozens of parsable daily MJD columns and a sane MJD
    range is enough to tell it apart from a real table.
    """
    first = last = None
    count = 0
    try:
        with open(path, "rb") as fh:
            for raw in fh:
                if len(raw) < 15:
                    continue
                try:
                    mjd = float(raw[7:15])
                except ValueError:
                    continue
                if not 30000.0 < mjd < 100000.0:
                    continue
                if first is None:
                    first = mjd
                last = mjd
                count += 1
    except OSError:
        return None
    if count <= 40 or first is None or last is None or last <= first:
        return None
    return first, last


def _candidate_finals_files():
    """Yield candidate ``finals2000A.all`` paths on this machine."""
    env = os.environ.get("SATOCC_FINALS2000A")
    if env:
        yield env
    yield os.path.join(DEFAULT_DATA_DIR, "finals2000A.all")
    try:  # the file shipped with astropy's IERS data package is usually current
        import astropy_iers_data

        yield os.path.join(os.path.dirname(astropy_iers_data.__file__), "data", "finals2000A.all")
    except Exception:
        pass
    try:  # the (possibly stale) copy bundled with skyfield-data
        from skyfield_data import get_skyfield_data_path

        yield os.path.join(get_skyfield_data_path(), "finals2000A.all")
    except Exception:
        pass


def _ensure_finals_file(data_dir: str, verbose: bool = False):
    """Make sure a *valid* finals2000A.all is in ``data_dir``; return its path or None."""
    target = os.path.join(data_dir, "finals2000A.all")
    if os.path.exists(target):
        if _finals_mjd_bounds(target) is not None:
            return target
        warnings.warn(f"IERS file {target!r} is corrupt or truncated; replacing it",
                      RuntimeWarning)
        try:
            os.remove(target)
        except OSError:
            pass
    for candidate in _candidate_finals_files():
        if not candidate or not os.path.exists(candidate):
            continue
        try:
            _atomic_copy_file(candidate, target)
        except OSError as exc:
            warnings.warn(f"could not copy IERS file {candidate!r}: {exc}", RuntimeWarning)
            continue
        if _finals_mjd_bounds(target) is None:
            warnings.warn(f"IERS candidate {candidate!r} is not a usable table; "
                          "trying the next one", RuntimeWarning)
            try:
                os.remove(target)
            except OSError:
                pass
            continue
        if verbose:
            print(f"[timebase] IERS finals2000A.all <- {candidate}")
        return target
    return None


# ---------------------------------------------------------------------------
# public API
# ---------------------------------------------------------------------------

def prepare_data_dir(data_dir: str | None = None, verbose: bool = False) -> str:
    """Make sure an IERS file is available for Skyfield and return the data dir."""
    data_dir = os.path.abspath(data_dir or DEFAULT_DATA_DIR)
    os.makedirs(data_dir, exist_ok=True)
    _ensure_finals_file(data_dir, verbose=verbose)
    return data_dir


def make_timescale(data_dir: str | None = None, verbose: bool = False):
    """Return ``(Timescale, Loader)`` built from the freshest IERS data found.

    Skyfield's ``load.timescale()`` only loads UT1-UTC from the IERS file and
    leaves polar motion at zero.  That would tilt the terrestrial frame by up
    to ~0.3 arcsec, i.e. ~10 m on the ground -- two or three times the width of
    a satellite/Moon transit band -- so the polar-motion table is installed
    here explicitly from the same ``finals2000A.all`` file.
    """
    data_dir = os.path.abspath(data_dir or DEFAULT_DATA_DIR)
    os.makedirs(data_dir, exist_ok=True)
    finals_path = _ensure_finals_file(data_dir, verbose=verbose)
    loader = _skyfield_load
    loader.directory = data_dir
    ts = None
    if finals_path is not None:
        try:
            ts = loader.timescale(builtin=False)
        except Exception as exc:  # pragma: no cover - validated file should load
            warnings.warn(f"falling back to Skyfield's built-in timescale: {exc}",
                          RuntimeWarning)
    else:
        warnings.warn("no usable finals2000A.all found: Earth orientation is using "
                      "Skyfield's built-in (frozen) tables", RuntimeWarning)
    if ts is None:
        ts = loader.timescale()
    if finals_path is not None:
        try:
            from skyfield.data import iers

            with open(finals_path, "rb") as fh:
                finals = iers.parse_x_y_dut1_from_finals_all(fh)
            if len(finals) > 40:
                iers.install_polar_motion_table(ts, finals)
                if verbose:
                    print(f"[timebase] polar motion table: {len(finals)} daily values")
        except Exception as exc:  # pragma: no cover
            warnings.warn(f"could not install IERS polar motion table: {exc}", RuntimeWarning)
    return ts, loader


def _warn_ephemeris_fallback(preference: str, used_path: str) -> None:
    """Tell the user (on stderr) that an explicit ``--ephem`` was not found."""
    try:
        shown = os.path.relpath(used_path)
        if shown.startswith(".."):
            shown = used_path  # keep it unambiguous when outside the working dir
    except ValueError:  # pragma: no cover - different drives on Windows
        shown = used_path
    print(f"[core] warning: ephemeris {preference!r} not found; "
          f"falling back to {shown}", file=sys.stderr)


def find_ephemeris(preference: str | None = None, data_dir: str | None = None) -> str:
    """Locate a JPL ephemeris file, downloading/copying one when necessary.

    A missing ``preference`` never overwrites an existing ephemeris: the usual
    names in ``data_dir`` are tried first, and only when none exists is the
    copy bundled with ``skyfield-data`` placed next to them.  When an explicit
    ``preference`` cannot be found a warning is printed to stderr so that a
    typo in ``--ephem`` is not silently ignored.
    """
    data_dir = os.path.abspath(data_dir or DEFAULT_DATA_DIR)
    os.makedirs(data_dir, exist_ok=True)
    names = list(DEFAULT_EPHEMERIS_NAMES)
    if preference:
        names = [preference] + [n for n in DEFAULT_EPHEMERIS_NAMES if n != preference]
    for name in names:
        path = name if os.path.isabs(name) else os.path.join(data_dir, name)
        if os.path.exists(path):
            if preference:
                requested = (preference if os.path.isabs(preference)
                             else os.path.join(data_dir, preference))
                if os.path.abspath(path) != os.path.abspath(requested):
                    _warn_ephemeris_fallback(preference, path)
            return path
    # skyfield-data ships DE421 (1899-2053) and is a tiny pure-python package
    try:
        from skyfield_data import get_skyfield_data_path

        fallback = os.path.join(get_skyfield_data_path(), "de421.bsp")
    except Exception as exc:
        raise FileNotFoundError(_no_ephemeris_message(names, data_dir)) from exc
    if not os.path.exists(fallback):
        raise FileNotFoundError(_no_ephemeris_message(names, data_dir))
    target = os.path.join(data_dir, "de421.bsp")
    if os.path.exists(target):
        if preference:
            _warn_ephemeris_fallback(preference, target)
        return target  # never overwrite an existing file
    try:
        _atomic_copy_file(fallback, target)
    except OSError as exc:
        raise FileNotFoundError(
            f"could not copy the bundled skyfield-data de421.bsp to {target!r}: {exc}"
        ) from exc
    if preference:
        _warn_ephemeris_fallback(preference, target)
    return target


def _no_ephemeris_message(names, data_dir) -> str:
    tried = ", ".join(repr(name) for name in names)
    return ("no JPL ephemeris found; tried " + tried + f" in {data_dir!r} "
            "(and the copy bundled with skyfield-data); put de440s.bsp or "
            "de421.bsp there or `pip install skyfield-data`")


def load_ephemeris(path: str, loader=None):
    """Load a JPL ``.bsp`` file through Skyfield."""
    loader = loader or _skyfield_load
    return loader(path)


def iers_coverage_warning(data_dir: str | None = None) -> str | None:
    """Human-readable status of the local IERS table (``None`` never returned now)."""
    data_dir = os.path.abspath(data_dir or DEFAULT_DATA_DIR)
    path = os.path.join(data_dir, "finals2000A.all")
    if not os.path.exists(path):
        return "no finals2000A.all found: Earth orientation is using frozen tables"
    bounds = _finals_mjd_bounds(path)
    if bounds is None:
        return f"IERS file {path!r} looks corrupt or truncated: frozen tables will be used"
    _, last = bounds
    # MJD 51544.5 = 2000-01-01T00:00Z
    year = 2000 + (last - 51544.5) / 365.25
    return f"IERS finals2000A.all ends at MJD {last:.1f} (~{year:.1f})"
