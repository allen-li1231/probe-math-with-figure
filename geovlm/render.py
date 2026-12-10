"""Render a Config as a textbook-style diagram (PNG)."""
from __future__ import annotations

import math

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from .geometry import circumcircle  # noqa: E402


def normalize(P, rng, circles=(), margin=0.1):
    """Random rotation/reflection, then fit points and circles into [margin, 1-margin]^2.

    Relations are similarity-invariant, so ground truth is unchanged.
    """
    th = rng.uniform(0, 2 * math.pi)
    R = np.array([[math.cos(th), -math.sin(th)], [math.sin(th), math.cos(th)]])
    if rng.random() < 0.5:
        R = R @ np.diag([1, -1])
    pts = {k: R @ v for k, v in P.items()}
    extent = list(pts.values())
    for p, q, r in circles:
        ctr, rad = circumcircle(pts[p], pts[q], pts[r])
        if ctr is not None:
            extent += [ctr + rad * np.array(d) for d in ((1, 0), (-1, 0), (0, 1), (0, -1))]
    arr = np.array(extent)
    lo, hi = arr.min(0), arr.max(0)
    s = (1 - 2 * margin) / (hi - lo).max()
    off = margin + ((1 - 2 * margin) - (hi - lo) * s) / 2
    return {k: (v - lo) * s + off for k, v in pts.items()}


def render(cfg, Pn, path, size_px=512, dpi=100):
    fig = plt.figure(figsize=(size_px / dpi, size_px / dpi), dpi=dpi)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_aspect("equal")
    ax.axis("off")
    kw = dict(color="black", lw=1.4, solid_capstyle="round")

    for g in cfg.lines:  # draw each line group from extreme to extreme
        pts = np.array([Pn[l] for l in g])
        c = pts.mean(0)
        u, s, vt = np.linalg.svd(pts - c)
        d = vt[0]
        t = (pts - c) @ d
        a, b = c + t.min() * d, c + t.max() * d
        ax.plot([a[0], b[0]], [a[1], b[1]], **kw)
    for u, v in cfg.segments:
        ax.plot([Pn[u][0], Pn[v][0]], [Pn[u][1], Pn[v][1]], **kw)
    for p, q, r in cfg.circles:
        ctr, rad = circumcircle(Pn[p], Pn[q], Pn[r])
        if ctr is not None:
            ax.add_patch(plt.Circle(ctr, rad, fill=False, color="black", lw=1.4))

    centroid = np.mean(list(Pn.values()), axis=0)
    for lab, v in Pn.items():
        ax.plot(*v, "o", color="black", ms=3.5)
        d = v - centroid
        n = np.linalg.norm(d)
        d = d / n if n > 1e-6 else np.array([0.0, 1.0])
        ax.text(*(v + 0.035 * d), lab, fontsize=14, ha="center", va="center",
                family="DejaVu Sans")
    fig.savefig(path, dpi=dpi, facecolor="white")
    plt.close(fig)
