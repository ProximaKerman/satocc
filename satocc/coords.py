# -*- coding: utf-8 -*-
"""Latitude / longitude text parsing and formatting.

Public API
----------
``parse_lat(text) -> float``
    Parse a latitude from human text and return decimal degrees in −90…90.
``parse_lon(text) -> float``
    Same for a longitude, in −180…180.
``parse_angle(text, kind) -> float``
    Generic form; ``kind`` is ``"lat"`` or ``"lon"``.
``format_dms(value, kind, decimals=1) -> str``
    Format decimal degrees as e.g. ``39°54′15.1″N`` / ``116°24′26.6″W``.
``looks_like_dms(text) -> bool``
    True when the text contains degree/prime marks or a hemisphere letter
    (used by the GUI to show a "DMS accepted" hint).

Accepted input forms (all case-insensitive, surrounding whitespace ignored)::

    39.9042            -116.4074          +39.9          39.9042°
    39°54′15.1″N       N39°54′15.1″       116°24′26.6″E   39°54'15.1"N
    39°54’15.1”N       39°54′15.1″        39°54.252′N     N 39 54.252
    39 54 15.1 N       39:54:15.1         39d54m15.1s N   39 54.252 N
    -116 24 26.6       39.9042 N          116°W → −116   W 116° → −116

Notes
-----
* Full-width characters are folded with NFKC (``Ｎ３９`` → ``N39``).
* A comma is a **separator only** — ``39,9042`` means 39° plus 9042′ and is
  therefore rejected as an out-of-range minute; it is *not* read as 39.9042.
* A hemisphere letter must not contradict an explicit sign: ``-39°N`` and
  ``+116°W`` are rejected, while ``-39°S`` is consistent and accepted.
* ``0`` is formatted with the positive hemisphere (``0°00′00.0″N``).
"""
from __future__ import annotations

import math
import re
import unicodedata
from typing import Optional

__all__ = ["parse_lat", "parse_lon", "parse_angle", "format_dms", "looks_like_dms"]

# ---------------------------------------------------------------------------
# constants
# ---------------------------------------------------------------------------

_KIND_LIMIT = {"lat": 90.0, "lon": 180.0}
_KIND_NAME = {"lat": "纬度", "lon": "经度"}
_HEMI_NAME = {"lat": ("N", "S"), "lon": ("E", "W")}
_HEMI_LETTER = {"n": ("lat", 1.0), "s": ("lat", -1.0),
                "e": ("lon", 1.0), "w": ("lon", -1.0)}
_HEMI_WORD = {"north": ("lat", 1.0), "south": ("lat", -1.0),
              "east": ("lon", 1.0), "west": ("lon", -1.0)}
_UNIT_WORDS = {"d", "m", "s", "deg", "min", "sec",
               "degree", "degrees", "minute", "minutes", "second", "seconds"}

_LETTER_RE = re.compile(r"[A-Za-z]+")
_NUMBER_RE = re.compile(r"[+-]?\d+(?:\.\d+)?")

#: characters that may remain in the numeric body (separators, markers)
_ALLOWED_BODY_CHARS = set(" \t\r\n,:\u00b0'\"\u2032\u2033")

#: marks that NFKC would otherwise destroy, so replace them *before* folding
_DEGREE_BEFORE = ("\u00ba", "\u02da", "\u2070", "\u25cb")   # º ˚ ⁰ ○
#: prime-like marks (single quote / arc-minute) folded after NFKC
_PRIME_AFTER = ("\u2032", "\u02b9", "\u00b4", "\u2019", "\u2018",
                "\u201b", "\u0060", "\u02bc", "\u2035")
#: double-prime-like marks (double quote / arc-second) folded after NFKC
_DOUBLE_PRIME_AFTER = ("\u2033", "\u2036", "\u201d", "\u201c", "\u201f",
                       "\u3003", "\u02ba", "\u2034")

_HINT = ("（支持写法：39.9042、39.9042°、39°54′15.1″N、N39°54′15.1″、"
         "39:54:15.1、39d54m15.1s N、39.9042 N）")


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def _check_kind(kind: str) -> str:
    if not isinstance(kind, str):
        raise ValueError(f"kind 必须是 'lat' 或 'lon'（收到 {kind!r}）")
    value = kind.strip().lower()
    if value not in _KIND_LIMIT:
        raise ValueError(f"kind 必须是 'lat' 或 'lon'（收到 {kind!r}）")
    return value


def _fail(kind: str, message: str) -> None:
    raise ValueError(f"{_KIND_NAME[kind]}{message}")


def _fail_syntax(kind: str, message: str) -> None:
    _fail(kind, f"{message}{_HINT}")


def _normalize(text: str) -> str:
    """Fold look-alike marks and full-width characters into ASCII markers."""
    s = str(text).replace("\ufeff", "")
    for ch in _DEGREE_BEFORE:
        s = s.replace(ch, "\u00b0")
    s = unicodedata.normalize("NFKC", s)          # Ｎ３９ → N39, ： → :
    for ch in _PRIME_AFTER:
        s = s.replace(ch, "'")
    for ch in _DOUBLE_PRIME_AFTER:
        s = s.replace(ch, '"')
    for ch in _DEGREE_BEFORE:                     # in case NFKC re-created one
        s = s.replace(ch, "\u00b0")
    return s


def _glued_unit(token: str, prev_char: str, has_other_units: bool) -> bool:
    """True when ``token`` is the d/m/s unit letter glued to a number.

    ``15.1s`` is seconds, but ``N39.9S`` is a hemisphere clash — so an upper-case
    ``S`` only counts as a unit when other unit letters make the “39D54M15.1S”
    reading unambiguous.
    """
    low = token.lower()
    attached = prev_char.isdigit() or prev_char == "."
    if len(token) != 1 or low not in ("d", "m", "s") or not attached:
        return False
    if low in ("d", "m"):
        return True                     # d/m are never hemisphere letters
    return token.islower() or has_other_units


def _split_hemisphere(s: str, kind: str) -> tuple[str, Optional[tuple[str, float, str]]]:
    """Strip unit words and at most one hemisphere letter.

    Returns ``(body, (hemi_kind, hemi_sign, hemi_text))``; the hemisphere may be
    attached on either side (``N39°…`` / ``39°…N``) or separated by spaces.
    A lower-case ``s``/``m``/``d`` glued to a number is a unit letter
    (``15.1s`` = seconds), never the South hemisphere.
    """
    tokens = [(m.group(0), m.start(), m.end()) for m in _LETTER_RE.finditer(s)]
    unit_count = sum(1 for tok, _start, _end in tokens if tok.lower() in _UNIT_WORDS)
    # a ready-to-read diagnosis for the common "two hemisphere letters" mistake
    hemi_tokens: list[str] = []
    for token, start, _end in tokens:
        low = token.lower()
        prev_char = s[start - 1] if start > 0 else ""
        if len(token) == 1:
            if low not in _HEMI_LETTER:
                continue
            if _glued_unit(token, prev_char, unit_count > 1):
                continue
        elif low not in _HEMI_WORD:
            continue
        hemi_tokens.append(token)
    if len(hemi_tokens) > 1:
        _fail_syntax(kind, f"里出现了两个半球字母（“{hemi_tokens[0]}”和"
                           f"“{hemi_tokens[1]}”），只能有一个")
    hemi: Optional[tuple[str, float, str]] = None
    spans: list[tuple[int, int]] = []
    for idx, (token, start, end) in enumerate(tokens):
        low = token.lower()
        info = _HEMI_LETTER.get(low) if len(token) == 1 else _HEMI_WORD.get(low)
        prev_char = s[start - 1] if start > 0 else ""
        glued = _glued_unit(token, prev_char, unit_count > 1)
        if info is not None:
            is_edge = (
                (idx == 0 and not any(ch.isdigit() for ch in s[:start]))
                or (idx == len(tokens) - 1 and not any(ch.isdigit() for ch in s[end:]))
            )
            if is_edge and not glued:
                hemi = (info[0], info[1], token)
                spans.append((start, end))
                continue
            if glued:
                spans.append((start, end))      # "15.1s" → the seconds unit
                continue
            if len(token) == 1:
                _fail_syntax(kind, f"里的半球字母“{token}”（第 {start + 1} 个字符）"
                                   f"必须放在整个坐标的最开头或最结尾")
        if low in _UNIT_WORDS:
            spans.append((start, end))
            continue
        _fail_syntax(kind, f"里有无法识别的字母“{token}”（第 {start + 1} 个字符）")
    if not spans:
        return s, hemi
    chars = list(s)
    for start, end in spans:
        for i in range(start, end):
            chars[i] = " "
    return "".join(chars), hemi


def _extract_numbers(body: str, kind: str,
                     hemi: Optional[tuple[str, float, str]]) -> tuple[list[float], int]:
    """Return ``(values, explicit_sign)``; ``explicit_sign`` comes from degrees."""
    matches = list(_NUMBER_RE.finditer(body))
    if not matches:
        if hemi is not None:
            _fail_syntax(kind, f"里只有半球字母“{hemi[2]}”，没有数字")
        _fail_syntax(kind, "里没有找到数字")
    leftover = list(body)
    for match in matches:
        for i in range(match.start(), match.end()):
            leftover[i] = " "
    for i, ch in enumerate(leftover):
        if ch.isspace() or ch in _ALLOWED_BODY_CHARS:
            continue
        if ch in "+-":
            _fail_syntax(kind, f"第 {i + 1} 个字符“{ch}”的位置不对："
                               f"正负号只能放在最前面的度数前")
        if ch == ".":
            _fail_syntax(kind, f"第 {i + 1} 个字符“.”的位置不对：小数点必须紧跟数字")
        _fail_syntax(kind, f"第 {i + 1} 个字符“{ch}”无法识别")
    if len(matches) > 3:
        _fail_syntax(kind, f"里有 {len(matches)} 段数字，最多只支持 度/分/秒 三段")
    values: list[float] = []
    explicit_sign = 0
    for idx, match in enumerate(matches):
        token = match.group(0)
        if idx == 0 and token[0] == "-":
            explicit_sign = -1
        elif idx == 0 and token[0] == "+":
            explicit_sign = 1
        elif idx > 0 and token[0] in "+-":
            _fail_syntax(kind, f"里的分和秒不能带正负号（“{token}”）：只有度数可以带符号")
        values.append(float(token))
    return values, explicit_sign


def _combine(values: list[float], kind: str, explicit_sign: int,
             hemi: Optional[tuple[str, float, str]]) -> float:
    degrees = values[0]
    minutes = values[1] if len(values) >= 2 else 0.0
    seconds = values[2] if len(values) >= 3 else 0.0
    if len(values) >= 2 and not 0.0 <= minutes < 60.0:
        _fail(kind, f"的分钟必须 ≥ 0 且 < 60（解析到 {minutes:g}）；"
                    f"例如 39°60′ 应写成 40°00′")
    if len(values) >= 3 and not 0.0 <= seconds < 60.0:
        _fail(kind, f"的秒必须 ≥ 0 且 < 60（解析到 {seconds:g}）；"
                    f"例如 15′60″ 应写成 16′00″")
    if hemi is not None:
        hemi_kind, hemi_sign, hemi_text = hemi
        if hemi_kind != kind:
            _fail(kind, f"带的是{_KIND_NAME[hemi_kind]}半球字母“{hemi_text}”，"
                        f"不能当作{_KIND_NAME[kind]}使用")
        if explicit_sign and explicit_sign != int(math.copysign(1.0, hemi_sign)):
            _fail(kind, f"的正负号与半球字母“{hemi_text}”矛盾（例如 -39°N、+116°W "
                        f"都是非法写法）：负号和半球字母只能二选一，且方向必须一致")
        sign = hemi_sign
    else:
        sign = float(explicit_sign) if explicit_sign else 1.0
    value = sign * (abs(degrees) + minutes / 60.0 + seconds / 3600.0)
    limit = _KIND_LIMIT[kind]
    if abs(value) > limit + 1e-9:
        _fail(kind, f"超出范围：必须在 -{limit:g}…{limit:g} 之间（解析得到 {value:.6f}）")
    return float(max(-limit, min(limit, value)))


# ---------------------------------------------------------------------------
# public parsing API
# ---------------------------------------------------------------------------

def parse_angle(text: str, kind: str = "lat") -> float:
    """Parse an angle written in decimal degrees or DMS notation.

    Parameters
    ----------
    text : str
        Human text such as ``"39.9042"``, ``"39°54′15.1″N"`` or
        ``"N 39 54 15.1"``.  Plain ``int``/``float`` values are accepted too
        (range-checked).
    kind : {"lat", "lon"}
        Which hemisphere letters and limits apply.

    Raises
    ------
    ValueError
        With a readable Chinese message for anything unparsable.
    """
    kind = _check_kind(kind)
    if isinstance(text, (int, float)) and not isinstance(text, bool):
        value = float(text)
        if not math.isfinite(value):
            _fail(kind, "必须是有限的数值")
        return _check_range(value, kind)
    if text is None:
        _fail_syntax(kind, "不能为空")
    if not isinstance(text, str):
        _fail_syntax(kind, f"必须是文本或数字，收到 {type(text).__name__}")
    if not text.strip():
        _fail_syntax(kind, "不能为空")
    body_text = _normalize(text)
    body, hemi = _split_hemisphere(body_text, kind)
    values, explicit_sign = _extract_numbers(body, kind, hemi)
    return _combine(values, kind, explicit_sign, hemi)


def _check_range(value: float, kind: str) -> float:
    limit = _KIND_LIMIT[kind]
    if abs(value) > limit + 1e-9:
        _fail(kind, f"超出范围：必须在 -{limit:g}…{limit:g} 之间（得到 {value:g}）")
    return float(max(-limit, min(limit, value)))


def parse_lat(text: str) -> float:
    """Parse a latitude (text or number) into decimal degrees, −90…90."""
    return parse_angle(text, "lat")


def parse_lon(text: str) -> float:
    """Parse a longitude (text or number) into decimal degrees, −180…180."""
    return parse_angle(text, "lon")


# ---------------------------------------------------------------------------
# formatting
# ---------------------------------------------------------------------------

def format_dms(value: float, kind: str = "lat", decimals: int = 1) -> str:
    """Format decimal degrees as ``39°54′15.1″N`` (lat) / ``116°24′26.6″W`` (lon).

    ``decimals`` is the number of decimal places on the arc-seconds field
    (0…9, default 1).  Rounding is carried into minutes/degrees, and ``0`` is
    written with the positive hemisphere.
    """
    kind = _check_kind(kind)
    if isinstance(decimals, bool) or not isinstance(decimals, int):
        raise ValueError(f"decimals 必须是 0…9 的整数（收到 {decimals!r}）")
    if not 0 <= decimals <= 9:
        raise ValueError(f"decimals 必须是 0…9 的整数（收到 {decimals}）")
    try:
        number = float(value)
    except (TypeError, ValueError):
        raise ValueError(f"数值无法解析：{value!r}") from None
    if not math.isfinite(number):
        raise ValueError("数值必须是有限值")
    limit = _KIND_LIMIT[kind]
    if abs(number) > limit + 1e-9:
        raise ValueError(f"{_KIND_NAME[kind]}超出范围：必须在 -{limit:g}…{limit:g} 之间"
                         f"（得到 {number:g}）")
    number = max(-limit, min(limit, number))
    hemisphere = _HEMI_NAME[kind][0 if number >= 0.0 else 1]
    factor = 10.0 ** decimals
    total_seconds = round(abs(number) * 3600.0 * factor) / factor
    if total_seconds > limit * 3600.0:
        total_seconds = limit * 3600.0
    degrees = int(total_seconds // 3600.0)
    remainder = total_seconds - degrees * 3600.0
    minutes = int(remainder // 60.0)
    seconds = remainder - minutes * 60.0
    if round(seconds * factor) / factor >= 60.0:
        seconds = 0.0
        minutes += 1
    if minutes >= 60:
        minutes = 0
        degrees += 1
    if degrees > limit:
        degrees, minutes, seconds = int(limit), 0, 0.0
    if decimals:
        whole, fraction = f"{seconds:.{decimals}f}".split(".")
        seconds_text = whole.zfill(2) + "." + fraction
    else:
        seconds_text = f"{int(round(seconds)):02d}"
    return f"{degrees:d}\u00b0{minutes:02d}\u2032{seconds_text}\u2033{hemisphere}"


def looks_like_dms(text) -> bool:
    """True when ``text`` contains degree/prime marks or hemisphere letters."""
    if not isinstance(text, str):
        return False
    normalized = _normalize(text)
    if not normalized.strip():
        return False
    return bool(re.search(r"[\u00b0'\"A-Za-z]", normalized))
