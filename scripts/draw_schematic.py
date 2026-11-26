# -*- coding: utf-8 -*-
"""Redraw the geometry schematic used in the report."""
import os

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "report", "figures", "geometry_schematic.png")


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Circle, FancyArrowPatch, Rectangle

    fig, ax = plt.subplots(figsize=(11.5, 5.75))
    ax.add_patch(Circle((0, 0), 1.0, color="#d7e8fb", ec="#2f6fd0", lw=1.3, zorder=1))
    ax.text(0.0, -0.22, "Earth (WGS84)", ha="center", fontsize=10, zorder=3)

    observer = np.array([np.cos(np.radians(35.0)), np.sin(np.radians(35.0))])
    moon = np.array([6.0, 1.2])
    u = (moon - observer) / np.linalg.norm(moon - observer)
    # point where the line of sight leaves the 400 km altitude shell
    a = 1.0
    b = -2.0 * observer @ u
    c = observer @ observer - (1.0 + 400.0 / 6371.0) ** 2
    t = (-b + np.sqrt(b * b - 4 * a * c)) / 2.0
    iss = observer + t * u

    ax.plot([observer[0], moon[0]], [observer[1], moon[1]], color="#222222", lw=1.1, zorder=2)
    ax.add_patch(Circle(moon, 0.30, color="#c8c8c8", ec="#8a8a8a", lw=0.8, zorder=4))
    ax.plot(*iss, marker="s", ms=9, color="#d62728", zorder=6)
    ax.plot(*observer, marker="v", ms=9, color="#00a050", zorder=6)

    perp = np.array([-u[1], u[0]])
    alpha = 0.045  # exaggerated: the true half angle is 0.26 deg
    for sign in (+1, -1):
        edge = np.cos(alpha) * u + sign * np.sin(alpha) * perp
        ax.plot([iss[0], iss[0] + edge[0] * 5.6], [iss[1], iss[1] + edge[1] * 5.6],
                color="#7a4bd0", lw=0.9, ls="--", zorder=2)
        ax.plot([iss[0], iss[0] - edge[0] * 0.13], [iss[1], iss[1] - edge[1] * 0.13],
                color="#7a4bd0", lw=0.9, ls="--", zorder=2)

    ax.annotate("ISS (400 km)\nTLE / OEM orbit", xy=iss, xytext=(0.55, 1.95), fontsize=10,
                color="#d62728", ha="left",
                arrowprops=dict(arrowstyle="->", color="#d62728", lw=0.9))
    ax.annotate("observer on the centre line:\nSatellite and Moon exactly aligned",
                xy=observer, xytext=(-0.25, -1.35), fontsize=9.5, color="#007a37",
                ha="left", arrowprops=dict(arrowstyle="->", color="#007a37", lw=0.9))
    ax.annotate("pencil beam of the lunar disc\n(as seen from the satellite, 0.26°)",
                xy=iss + u * 1.5 + perp * 0.04, xytext=(1.75, 2.25), fontsize=9.5,
                color="#5b32b0", arrowprops=dict(arrowstyle="->", color="#5b32b0", lw=0.8))
    ax.annotate("transit band: 3–20 km wide,\nthousands of km long (exaggerated)",
                xy=observer + np.array([0.06, -0.04]), xytext=(2.3, -1.05), fontsize=9.5,
                color="#2f6fd0", arrowprops=dict(arrowstyle="->", color="#2f6fd0", lw=0.8))
    ax.text(moon[0] + 0.42, moon[1] + 0.02, "Moon\n$3.8\\times10^5$ km", fontsize=10, va="center")
    ax.annotate("", xy=(observer[0] + 0.10 * u[0], observer[1] + 0.10 * u[1]),
                xytext=(observer[0] + 0.01 * u[0], observer[1] + 0.01 * u[1]),
                arrowprops=dict(arrowstyle="<->", color="#111111", lw=1.2))

    inset = ax.inset_axes([0.735, 0.03, 0.185, 0.30])
    inset.add_patch(Circle((0, 0), 1.0, color="#e6e6e6", ec="#8a8a8a", lw=0.8))
    inset.add_patch(Rectangle((-0.075, -0.26), 0.15, 0.08, color="#111111"))
    inset.add_patch(FancyArrowPatch((0.0, -0.72), (0.0, 0.72), arrowstyle="->",
                                    mutation_scale=7, color="#d62728", lw=0.8))
    inset.set_xlim(-1.3, 1.3)
    inset.set_ylim(-1.3, 1.3)
    inset.set_aspect("equal")
    inset.set_xticks([])
    inset.set_yticks([])
    inset.set_title("sky view: crossing takes ~0.5 s", fontsize=7)

    ax.set_xlim(-1.35, 7.4)
    ax.set_ylim(-1.75, 2.65)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title("Satellite transit-band geometry (schematic, not to scale)", fontsize=12)
    fig.tight_layout()
    fig.savefig(OUT, dpi=190)
    plt.close(fig)
    print("wrote", OUT)


if __name__ == "__main__":
    main()
