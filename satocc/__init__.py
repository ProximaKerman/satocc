# -*- coding: utf-8 -*-
"""satocc - satellite occultation / transit band calculator.

Open-source (MIT) tool that

1. downloads the latest TLEs for any object (ISS, CSS/Tiangong, ...) from the
   public CelesTrak GP API (with a local cache);
2. combines them with a JPL planetary ephemeris (DE421/DE440) and IERS Earth
   orientation data;
3. computes the global bands on Earth from which the satellite is seen
   crossing the disc of the Moon or the Sun, together with the local
   observing conditions (body altitude, sky darkness, satellite illumination);
4. exports GeoJSON / CSV / KML / PNG maps and per-site predictions.

The geometry and its validation are described in ``docs/method.md``.
"""
from __future__ import annotations

__version__ = "0.9.6"

__all__ = ["__version__"]
