# -*- coding: utf-8 -*-
"""Draw the satocc application icon (assets/satocc.ico).

The icon is generated procedurally (no external art): a dark night sky with
stars, a cratered moon disc and the satellite track crossing it — the visual
language of the panorama charts.
"""
from __future__ import annotations

import math
import os

from PIL import Image, ImageDraw

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "assets", "satocc.ico")
SIZE = 256


def _rounded_background(draw, size: int):
    top = (10, 18, 34)
    bottom = (26, 42, 68)
    for y in range(size):
        f = y / (size - 1)
        color = tuple(int(top[i] * (1 - f) + bottom[i] * f) for i in range(3))
        draw.line([(0, y), (size, y)], fill=color)


def build(size: int = SIZE) -> Image.Image:
    image = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    draw = ImageDraw.Draw(image)
    _rounded_background(draw, size)

    # stars
    stars = [(36, 44), (58, 30), (196, 52), (222, 96), (30, 150), (214, 176),
             (70, 208), (170, 220), (120, 34)]
    for x, y in stars:
        r = 2 if (x + y) % 3 else 3
        draw.ellipse([x - r, y - r, x + r, y + r], fill=(235, 241, 250, 230))

    # moon disc with shading and craters
    cx, cy, radius = 104, 132, 74
    draw.ellipse([cx - radius, cy - radius, cx + radius, cy + radius],
                 fill=(214, 214, 208, 255))
    shade = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    shade_draw = ImageDraw.Draw(shade)
    for i in range(radius, 0, -1):
        f = i / radius
        alpha = int(90 * max(0.0, 0.55 - 0.55 * f))
        shade_draw.ellipse([cx - i, cy - i, cx + i, cy + i],
                           fill=(40, 44, 52, alpha))
    image = Image.alpha_composite(image, shade)
    draw = ImageDraw.Draw(image)
    craters = [(-24, -30, 13), (18, -6, 9), (-6, 26, 7), (34, 28, 11), (-38, 14, 6),
               (6, -38, 5), (44, -22, 5)]
    for dx, dy, r in craters:
        x, y = cx + dx, cy + dy
        draw.ellipse([x - r, y - r, x + r, y + r], fill=(176, 176, 170, 255))
        draw.ellipse([x - r, y - r, x + int(r * 0.6), y + int(r * 0.6)],
                     fill=(199, 199, 193, 255))
    draw.ellipse([cx - radius, cy - radius, cx + radius, cy + radius],
                 outline=(150, 152, 158, 255), width=2)

    # satellite track across the disc (blue arc) + satellite dot
    points = []
    for step in range(41):
        t = step / 40.0
        x = 22 + t * 214
        y = 196 - 92 * math.sin(math.pi * t) - 18 * t
        points.append((x, y))
    draw.line(points, fill=(64, 140, 255, 255), width=6, joint="curve")
    sx, sy = points[-6]
    draw.ellipse([sx - 8, sy - 8, sx + 8, sy + 8], fill=(255, 255, 255, 255),
                 outline=(64, 140, 255, 255), width=3)

    # rounded mask
    mask = Image.new("L", (size, size), 0)
    ImageDraw.Draw(mask).rounded_rectangle([2, 2, size - 3, size - 3], radius=52,
                                           fill=255)
    image.putalpha(mask)
    return image


def main():
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    base = build()
    sizes = [(16, 16), (24, 24), (32, 32), (48, 48), (64, 64), (128, 128), (256, 256)]
    base.save(OUT, format="ICO", sizes=sizes)
    png = os.path.join(os.path.dirname(OUT), "satocc_icon.png")
    base.save(png)
    print("wrote", OUT, os.path.getsize(OUT), "bytes")
    print("wrote", png)


if __name__ == "__main__":
    main()
