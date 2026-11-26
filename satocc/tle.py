# -*- coding: utf-8 -*-
"""Public orbit-data acquisition.

The canonical public, no-authentication source for satellite two-line
elements is CelesTrak's GP data API::

    https://celestrak.org/NORAD/elements/gp.php?CATNR=25544&FORMAT=TLE
    https://celestrak.org/NORAD/elements/gp.php?GROUP=stations&FORMAT=TLE
    https://celestrak.org/NORAD/elements/gp.php?INTDES=1998-067A&FORMAT=TLE

CelesTrak asks users not to hammer the service and to cache results; this
module therefore stores every reply under ``data/tle_cache`` together with a
JSON side-car holding the source URL, fetch time and TLE epoch, and only
re-downloads when the cached element set is older than ``max_age_h``.

For a high-precision ISS ephemeris the NASA/JSC Flight Operations Directorate
publishes an OEM (state vectors in EME2000 every 4 minutes) at::

    https://nasa-public-data.s3.amazonaws.com/iss-coords/current/ISS_OEM/ISS.OEM_J2K_EPH.txt

which is also supported here (see :func:`fetch_iss_oem`).

The China Manned Space Engineering Office (CMSEO, 中国载人航天工程办公室) also
publishes an official OEM for the Chinese Space Station (CSS / Tiangong) on its
"中国空间站轨道参数" page, produced by BACC (北京航天飞行控制中心) and updated
on Mondays, Wednesdays and Fridays::

    https://www.cmse.gov.cn/gfgg/zgkjzgdcs/

The page links a ``CSS_OEM_<timestamp>_0001.zip`` archive whose ``.dat`` member
is a CCSDS-OEM 2.0 file (OBJECT_ID = CSS, REF_FRAME = EME2000, TIME_SYSTEM =
UTC, 4-minute state vectors covering seven days).  :func:`fetch_css_oem` finds
the newest link, downloads/validates it and caches the extracted OEM text next
to the data files, so the CLI and GUI can use it exactly like the NASA OEM.
"""
from __future__ import annotations

import datetime as _dt
import io
import json
import os
import re
import urllib.parse
import urllib.request
import warnings
import zipfile

CELESTRAK_GP_URL = "https://celestrak.org/NORAD/elements/gp.php"
NASA_ISS_OEM_URL = ("https://nasa-public-data.s3.amazonaws.com/"
                    "iss-coords/current/ISS_OEM/ISS.OEM_J2K_EPH.txt")
CSS_OEM_PAGE_URL = "https://www.cmse.gov.cn/gfgg/zgkjzgdcs/"
#: official OEM sources supported by ``fetch_official_oem`` (key -> (file name, label))
OFFICIAL_OEMS = {
    "iss": ("ISS.OEM_J2K_EPH.txt", "NASA/JSC OEM"),
    "css": ("CSS.OEM.dat", "CMSEO/BACC OEM"),
}
#: public re-distributors used only when CelesTrak cannot be reached
FALLBACK_TLE_APIS = (
    ("TLE API (ivanstanojevic.me)", "https://tle.ivanstanojevic.me/api/tle/{catnr}"),
    ("WhereTheISS.at", "https://api.wheretheiss.at/v1/satellites/{catnr}/tles?format=text"),
)
USER_AGENT = "satocc/0.1 (open-source occultation-band calculator; +https://celestrak.org/)"


def _now_utc() -> _dt.datetime:
    return _dt.datetime.now(_dt.timezone.utc)


def _parse_cached_age_hours(meta: dict):
    """Age [h] of a cached resource, or ``None`` when the metadata is unusable."""
    fetched_at = meta.get("fetched_at") if meta else None
    if not fetched_at:
        return None
    try:
        fetched = _dt.datetime.fromisoformat(str(fetched_at))
    except (TypeError, ValueError):
        return None
    if fetched.tzinfo is None:  # old/hand-written metadata without a timezone
        fetched = fetched.replace(tzinfo=_dt.timezone.utc)
    return (_now_utc() - fetched).total_seconds() / 3600.0


def _atomic_write(path: str, data: bytes) -> None:
    """Write ``data`` to ``path`` through a temporary file (never half-written)."""
    tmp = path + ".part"
    try:
        with open(tmp, "wb") as fh:
            fh.write(data)
        os.replace(tmp, path)
    except OSError:
        try:
            os.remove(tmp)
        except OSError:
            pass
        raise


def _http_get(url: str, timeout: float = 30.0) -> bytes:
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return response.read()


def tle_epoch_to_datetime(line1: str) -> _dt.datetime:
    """Decode the epoch field of a TLE line 1 into an aware UTC datetime."""
    field = line1[18:32].strip()
    year2 = int(field[:2])
    doy = float(field[2:])
    year = 2000 + year2 if year2 < 57 else 1900 + year2
    return (_dt.datetime(year, 1, 1, tzinfo=_dt.timezone.utc)
            + _dt.timedelta(days=doy - 1.0))


def parse_tle_text(text: str, verbose: bool = False) -> list[dict]:
    """Parse TLE (2LE or 3LE) text into records with name/norad/epoch.

    Truncated or malformed element sets are skipped (and counted) instead of
    aborting the whole parse -- a partial download must not take everything
    down with it.
    """
    if text.startswith("\ufeff"):
        text = text.lstrip("\ufeff")
    lines = [ln.rstrip("\r\n").lstrip("\ufeff") for ln in text.splitlines() if ln.strip()]
    records = []
    skipped = 0
    i = 0
    while i < len(lines):
        if lines[i].startswith("1 ") and i + 1 < len(lines) and lines[i + 1].startswith("2 "):
            line1, line2, name = lines[i], lines[i + 1], ""
            if i > 0 and not lines[i - 1].startswith(("1 ", "2 ")):
                name = lines[i - 1].strip()
            i += 2
        elif lines[i].startswith("1 "):
            i += 1
            continue
        elif i + 2 < len(lines) and lines[i + 1].startswith("1 ") and lines[i + 2].startswith("2 "):
            name, line1, line2 = lines[i].strip(), lines[i + 1], lines[i + 2]
            i += 3
        else:
            i += 1
            continue
        if len(line1) < 32 or len(line2) < 63:
            skipped += 1
            continue
        try:
            epoch = tle_epoch_to_datetime(line1)
        except (ValueError, IndexError):
            skipped += 1
            continue
        records.append({
            "name": name,
            "norad": line1[2:7].strip(),
            "line1": line1,
            "line2": line2,
            "epoch_utc": epoch.strftime("%Y-%m-%dT%H:%M:%S.%fZ"),
        })
    if skipped and verbose:
        print(f"[tle] skipped {skipped} malformed TLE line set(s)")
    return records


def _cache_paths(cache_dir: str, key: str):
    safe = "".join(c if c.isalnum() or c in "-_." else "_" for c in key)
    return (os.path.join(cache_dir, safe + ".tle"),
            os.path.join(cache_dir, safe + ".json"))


def _fallback_fetch(catnr: str) -> list[tuple[str, str]]:
    """Try the public mirror APIs; return ``[(source, tle_text), ...]``."""
    results = []
    for name, template in FALLBACK_TLE_APIS:
        url = template.format(catnr=catnr)
        try:
            payload = _http_get(url, timeout=20.0).decode("utf-8", "replace")
        except Exception:
            continue
        try:
            if payload.lstrip().startswith("{"):
                data = json.loads(payload)
                text = f"{data['name']}\n{data['line1']}\n{data['line2']}\n"
            else:
                text = payload
            if parse_tle_text(text):
                results.append((name, text))
        except Exception:
            continue
    return results


def fetch_tle(catnr: str | int | None = None, intdes: str | None = None,
              group: str | None = None, cache_dir: str = "data/tle_cache",
              max_age_h: float = 6.0, force: bool = False) -> list[dict]:
    """Download (or reuse) TLEs from CelesTrak, with public-mirror fallbacks.

    Exactly one of ``catnr``, ``intdes`` or ``group`` selects the query.  The
    returned records carry the raw lines plus fetch/epoch metadata.  When no
    network source is reachable the cached element set is returned with
    ``stale=True`` instead of raising (so offline work still works).
    """
    if sum(x is not None for x in (catnr, intdes, group)) != 1:
        raise ValueError("give exactly one of catnr, intdes or group")
    params = {}
    if catnr is not None:
        params["CATNR"] = str(int(catnr))
        key = "catnr_" + str(int(catnr))
    elif intdes is not None:
        params["INTDES"] = intdes
        key = "intdes_" + intdes
    else:
        params["GROUP"] = group
        key = "group_" + group
    params["FORMAT"] = "TLE"
    url = CELESTRAK_GP_URL + "?" + urllib.parse.urlencode(params)

    os.makedirs(cache_dir, exist_ok=True)
    tle_path, meta_path = _cache_paths(cache_dir, key)
    meta = {}
    if os.path.exists(meta_path):
        try:
            with open(meta_path, encoding="utf-8") as fh:
                meta = json.load(fh)
        except (OSError, ValueError):
            meta = {}
    age_h = _parse_cached_age_hours(meta)

    def _cached_records():
        """Records from the cache; empty when the cache is missing or torn."""
        if not os.path.exists(tle_path):
            return []
        try:
            with open(tle_path, encoding="utf-8", errors="replace") as fh:
                records = parse_tle_text(fh.read())
        except OSError:
            return []
        if not records:
            return []
        expected = meta.get("count")
        if expected is not None and len(records) != expected:
            return []  # interrupted/partial cache write: force a re-download
        return records

    fresh = (not force) and meta.get("url") == url and age_h is not None \
        and age_h <= max_age_h
    if fresh:
        records = _cached_records()
        if records:
            for rec in records:
                rec.update({"source": "CelesTrak GP (cache)", "url": url,
                            "fetched_at": meta.get("fetched_at"),
                            "cached_age_hours": age_h, "stale": False})
            return records

    errors = []
    raw = None
    source = "CelesTrak GP"
    if group is None:
        try:
            raw = _http_get(url).decode("utf-8", "replace")
        except Exception as exc:
            errors.append(f"CelesTrak: {exc}")
        if raw is None or not parse_tle_text(raw):
            raw = None
            if catnr is not None:  # the mirrors only know catalogue numbers
                for name, text in _fallback_fetch(str(catnr)):
                    if parse_tle_text(text):
                        raw, source = text, name
                        break
    else:  # group queries only exist at CelesTrak
        try:
            raw = _http_get(url).decode("utf-8", "replace")
        except Exception as exc:
            errors.append(f"CelesTrak: {exc}")

    if raw is not None and parse_tle_text(raw):
        records = parse_tle_text(raw)
        meta = {"url": url, "source": source,
                "fetched_at": _now_utc().isoformat(timespec="seconds"),
                "max_age_hours": max_age_h, "count": len(records)}
        try:
            _atomic_write(tle_path, raw.encode("utf-8"))
            _atomic_write(meta_path, json.dumps(meta, indent=2).encode("utf-8"))
        except OSError as exc:
            warnings.warn(f"could not write TLE cache in {cache_dir!r}: {exc}",
                          RuntimeWarning)
        for rec in records:
            rec.update({"source": source, "url": url,
                        "fetched_at": meta["fetched_at"],
                        "cached_age_hours": 0.0, "stale": False})
        return records

    records = _cached_records()
    if records:
        for rec in records:
            rec.update({"source": (meta.get("source") or "cache") + " (stale)",
                        "url": meta.get("url", url),
                        "fetched_at": meta.get("fetched_at"),
                        "cached_age_hours": age_h, "stale": True})
        return records
    raise RuntimeError("could not download TLEs (" + "; ".join(errors) + ") and no cache exists")


def _read_json(path: str) -> dict:
    """Load a JSON side-car; return ``{}`` when it is missing or corrupted."""
    try:
        with open(path, encoding="utf-8") as fh:
            data = json.load(fh)
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def _write_json(path: str, data: dict) -> None:
    try:
        _atomic_write(path, json.dumps(data, indent=2, ensure_ascii=False).encode("utf-8"))
    except OSError as exc:  # pragma: no cover - read-only data dir
        warnings.warn(f"could not write {path!r}: {exc}", RuntimeWarning)


_OEM_HEADER_KEYS = ("CCSDS_OEM_VERS", "CREATION_DATE", "ORIGINATOR", "OBJECT_NAME",
                    "OBJECT_ID", "CENTER_NAME", "REF_FRAME", "TIME_SYSTEM",
                    "START_TIME", "STOP_TIME", "INTERPOLATION")


def oem_header(path: str) -> dict:
    """Header fields (lower-case keys) and state-vector row count of an OEM file."""
    info = {"path": os.path.abspath(path), "size_bytes": 0, "rows": 0}
    try:
        info["size_bytes"] = os.path.getsize(path)
    except OSError:
        return info
    with open(path, "r", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            stripped = line.strip()
            if not stripped:
                continue
            if "=" in stripped:
                key, _, value = stripped.partition("=")
                key = key.strip().upper()
                if key in _OEM_HEADER_KEYS:
                    info[key.lower()] = value.strip()
                continue
            parts = stripped.split()
            if len(parts) >= 7 and parts[0][:4].isdigit():
                info["rows"] += 1
    return info


def _looks_like_oem(path: str) -> bool:
    try:
        with open(path, "rb") as fh:
            head = fh.read(4096)
    except OSError:
        return False
    return b"CCSDS_OEM_VERS" in head


# ---------------------------------------------------------------------------
# CSS official OEM (CMSEO / BACC)
# ---------------------------------------------------------------------------

_CSS_ANCHOR_RE = re.compile(
    r'href="(?P<href>[^"]*?/(?P<month>\d{6})/(?P<file>W\d+\.zip))"[^>]*>\s*(?P<label>[^<]*)<',
    re.IGNORECASE)
_CSS_NAME_RE = re.compile(r"CSS[_-]?OEM[_-](\d{14})", re.IGNORECASE)


def parse_css_oem_page(html: str, page_url: str = CSS_OEM_PAGE_URL) -> list[dict]:
    """Extract the OEM download links from the CMSEO "中国空间站轨道参数" page.

    The page links the newest ``CSS_OEM_<YYYYMMDDhhmmss>_0001.zip`` archive (in a
    month sub-folder); older files are not enumerated there.  The returned list
    is sorted newest-first by the timestamp inside the link text.
    """
    out: list[dict] = []
    seen = set()
    for match in _CSS_ANCHOR_RE.finditer(html or ""):
        url = urllib.parse.urljoin(page_url, match.group("href"))
        if url in seen:
            continue
        seen.add(url)
        label = (match.group("label") or "").strip()
        stamp = None
        found = _CSS_NAME_RE.search(label) or _CSS_NAME_RE.search(match.group("file"))
        if found:
            stamp = found.group(1)
        out.append({"url": url, "month": match.group("month"),
                    "file": match.group("file"), "name": label or match.group("file"),
                    "stamp": stamp})
    out.sort(key=lambda item: (item.get("stamp") or "", item.get("file") or ""),
             reverse=True)
    return out


def _extract_oem_from_zip(payload: bytes) -> tuple[str, bytes]:
    """Return ``(member_name, oem_bytes)`` from a CMSEO CSS-OEM zip archive."""
    with zipfile.ZipFile(io.BytesIO(payload)) as archive:
        members = [name for name in archive.namelist() if not name.endswith("/")]
        if not members:
            raise RuntimeError("CSS OEM archive is empty")
        preferred = [name for name in members
                     if name.lower().endswith((".dat", ".oem", ".txt"))]
        inner = (preferred or members)[0]
        data = archive.read(inner)
    if b"CCSDS_OEM_VERS" not in data[:4096]:
        raise RuntimeError("CSS OEM archive does not contain a CCSDS OEM file")
    return inner, data


def fetch_css_oem(path: str, max_age_h: float = 24.0, force: bool = False,
                  page_url: str = CSS_OEM_PAGE_URL, verbose: bool = False) -> dict:
    """Download (or reuse) the official CMSEO/BACC Chinese-Space-Station OEM.

    The 轨道参数 page is only polled when the cached file is missing or older
    than ``max_age_h`` (CMSEO publishes on Mondays, Wednesdays and Fridays and
    the file covers seven days).  Network failures fall back to the cached copy
    with ``stale=True``; they only raise when there is no usable cache at all.
    """
    os.makedirs(os.path.dirname(os.path.abspath(path)) or ".", exist_ok=True)
    meta_path = path + ".json"
    meta = _read_json(meta_path)
    age_h = _parse_cached_age_hours(meta)
    has_file = os.path.exists(path) and _looks_like_oem(path)
    if has_file and not force and age_h is not None and age_h <= max_age_h:
        meta.update(oem_header(path))
        meta.update({"path": os.path.abspath(path), "cached_age_hours": age_h,
                     "stale": False})
        return meta

    page_error = None
    links: list[dict] = []
    try:
        html = _http_get(page_url, timeout=60.0).decode("utf-8", "replace")
        links = parse_css_oem_page(html, page_url)
        if verbose:
            print(f"[css-oem] {len(links)} download link(s) on {page_url}")
    except Exception as exc:  # offline / site blocked
        page_error = exc

    if links:
        newest = links[0]
        if has_file and meta.get("url") == newest["url"] and not force:
            # the published archive did not change since the last download
            meta.update(oem_header(path))
            meta.update({"path": os.path.abspath(path), "cached_age_hours": 0.0,
                         "stale": False,
                         "fetched_at": _now_utc().isoformat(timespec="seconds")})
            _write_json(meta_path, meta)
            return meta
        try:
            payload = _http_get(newest["url"], timeout=300.0)
            inner, data = _extract_oem_from_zip(payload)
        except Exception as exc:
            if has_file:  # keep the previous (older) OEM usable
                meta.update(oem_header(path))
                meta.update({"path": os.path.abspath(path), "cached_age_hours": age_h,
                             "stale": True, "error": f"{type(exc).__name__}: {exc}"})
                return meta
            raise RuntimeError(
                f"could not download the CSS OEM from {newest['url']}: {exc}") from exc
        _atomic_write(path, data)
        meta = {
            "page_url": page_url,
            "url": newest["url"],
            "zip_name": newest["file"],
            "member": inner,
            "name": newest.get("name"),
            "fetched_at": _now_utc().isoformat(timespec="seconds"),
            "cached_age_hours": 0.0,
            "stale": False,
        }
        meta.update(oem_header(path))
        _write_json(meta_path, meta)
        if verbose:
            print(f"[css-oem] wrote {path} ({meta['size_bytes']} bytes, "
                  f"{meta.get('rows', 0)} state vectors)")
        return meta

    if has_file:  # offline: keep working with the cached OEM
        meta.update(oem_header(path))
        meta.update({"path": os.path.abspath(path), "cached_age_hours": age_h,
                     "stale": True})
        if page_error is not None:
            meta["error"] = f"{type(page_error).__name__}: {page_error}"
        return meta
    reason = "" if page_error is None else f"（{type(page_error).__name__}: {page_error}）"
    raise RuntimeError(
        f"could not find a CSS OEM download link on {page_url}{reason} and no cached "
        "file exists — check the network, or pass a local OEM file with --oem")


def fetch_iss_oem(path: str, max_age_h: float = 12.0, force: bool = False,
                  url: str = NASA_ISS_OEM_URL) -> dict:
    """Download (or reuse) the NASA/JSC ISS OEM state-vector file."""
    os.makedirs(os.path.dirname(os.path.abspath(path)) or ".", exist_ok=True)
    meta_path = path + ".json"
    meta = _read_json(meta_path)
    age_h = _parse_cached_age_hours(meta)
    fresh = (not force) and os.path.exists(path) and age_h is not None \
        and age_h <= max_age_h and meta.get("url") in (None, url)
    if not fresh:
        raw = _http_get(url, timeout=120.0)
        _atomic_write(path, raw)
        meta = {"url": url, "fetched_at": _now_utc().isoformat(timespec="seconds")}
        _write_json(meta_path, meta)
        age_h = 0.0
    meta.update(oem_header(path))
    meta["path"] = os.path.abspath(path)
    meta["cached_age_hours"] = age_h
    return meta


def fetch_official_oem(source: str, data_dir: str = "data", max_age_h: float = 24.0,
                       force: bool = False, verbose: bool = False) -> dict:
    """Fetch the official OEM of ``source`` (``"iss"`` or ``"css"``) into ``data_dir``.

    Returns the cache metadata (always with ``path`` and the parsed OEM header),
    so callers can feed ``meta["path"]`` to :func:`satocc.tracks.read_oem`.
    """
    key = str(source).strip().lower()
    if key not in OFFICIAL_OEMS:
        raise ValueError(f"unknown official OEM source {source!r}; "
                         f"choose one of {', '.join(sorted(OFFICIAL_OEMS))}")
    filename, label = OFFICIAL_OEMS[key]
    path = os.path.join(os.path.abspath(data_dir), filename)
    if key == "iss":
        meta = fetch_iss_oem(path, max_age_h=max_age_h, force=force)
    else:
        meta = fetch_css_oem(path, max_age_h=max_age_h, force=force, verbose=verbose)
    meta = dict(meta)
    meta.setdefault("path", os.path.abspath(path))
    meta["source_key"] = key
    meta["source_label"] = label
    meta["stale"] = bool(meta.get("stale", False))
    return meta
