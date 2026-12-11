"""Replay construction programs on new triangles; relative/absolute facts; text-determinacy.

A *program* is the coordinate-free text (triangle ABC + construction steps with their
arguments). Replaying it on another random triangle gives another figure with the
*same text*. A fact is **text-fixed** if its truth is identical across many replays
(it follows from the text), otherwise **diagram-only** (it depends on the drawn triangle).
"""
from __future__ import annotations

import itertools
import math

import numpy as np

from .geometry import (_random_triangle, _well_spread, angle_deg, circumcircle, foot,
                       line_intersection, orthocenter, reflect_line)


POINT_ORDER = list("ABCDEFGHJKLMNPRSTUVWXYZ")  # same order as scripts/extract.py


# ----------------------------------------------------------------- replay
def _compute(name, P, args):
    g = [P[a] for a in args]
    if name == "midpoint":
        return (g[0] + g[1]) / 2
    if name == "foot":
        return foot(*g)
    if name == "circumcenter":
        return circumcircle(*g)[0]
    if name == "orthocenter":
        return orthocenter(*g)
    if name == "reflect_point":
        return 2 * g[1] - g[0]
    if name == "reflect_line":
        return reflect_line(*g)
    if name == "parallelogram":
        return g[0] + g[2] - g[1]
    if name == "intersect":
        return line_intersection(*g)
    if name == "parallel_meet":
        p, q, r, s, t = g
        return line_intersection(p, p + (r - q), s, t)
    if name == "circle_second":
        u, v, w, q = g
        ctr, _ = circumcircle(u, v, w)
        if ctr is None:
            return None
        d = q - u
        t = -2 * float((u - ctr) @ d) / float(d @ d)
        return u + t * d
    raise ValueError(name)


def replay(steps, tri):
    """Apply program steps to triangle dict {A,B,C}; None if degenerate/out of range."""
    P = {k: np.asarray(v, float) for k, v in tri.items()}
    for name, X, args in steps:
        x = _compute(name, P, args)
        if x is None or not np.all(np.isfinite(x)) or np.abs(x).max() > 2.5:
            return None
        P[X] = x
    return P if _well_spread(P) else None


def random_replays(steps, rng, n, max_tries=2000):
    out = []
    for _ in range(max_tries):
        if len(out) >= n:
            break
        P = replay(steps, _random_triangle(rng))
        if P is not None:
            out.append(P)
    return out


def canonical(P):
    """Similarity-normalised frame: A=(0,0), B=(1,0), C in the upper half-plane."""
    a, b = P["A"], P["B"]
    d = b - a
    s = 1.0 / np.linalg.norm(d)
    c, si = d[0] * s, d[1] * s
    R = np.array([[c, si], [-si, c]]) * s
    Q = {k: R @ (v - a) for k, v in P.items()}
    if Q["C"][1] < 0:
        Q = {k: v * np.array([1, -1]) for k, v in Q.items()}
    return Q


# ----------------------------------------------------------------- facts
# Each fact: (type, args). Relative types are similarity-invariant (incl. reflection);
# absolute types refer to the image frame (x right, y up) and only make sense on renders.
REL_TYPES = ("between", "sameside", "inside", "longer", "acute")
ABS_TYPES = ("left", "above")


def _side(p, a, b):
    d = b - a
    return float(d[0] * (p[1] - a[1]) - d[1] * (p[0] - a[0])) / float(np.linalg.norm(d))


def fact_value(ftype, args, P):
    """Return (truth: bool, margin: float >= 0). margin is in units of the figure span."""
    if ftype == "between":  # p strictly between q and r (q, r, p collinear by construction)
        p, q, r = (P[x] for x in args)
        d = r - q
        t = float((p - q) @ d) / float(d @ d)
        return 0 < t < 1, min(abs(t), abs(1 - t)) * float(np.linalg.norm(d))
    if ftype == "sameside":  # p, q on the same side of line rs
        p, q, r, s = (P[x] for x in args)
        sp, sq = _side(p, r, s), _side(q, r, s)
        return sp * sq > 0, min(abs(sp), abs(sq))
    if ftype == "inside":  # p strictly inside triangle xyz
        p, x, y, z = (P[a] for a in args)
        s1, s2, s3 = _side(p, x, y), _side(p, y, z), _side(p, z, x)
        inside = (s1 > 0 and s2 > 0 and s3 > 0) or (s1 < 0 and s2 < 0 and s3 < 0)
        return inside, min(abs(s1), abs(s2), abs(s3))
    if ftype == "longer":  # |pq| > |rs|
        p, q, r, s = (P[x] for x in args)
        l1, l2 = np.linalg.norm(q - p), np.linalg.norm(s - r)
        return l1 > l2, abs(math.log(l1 / l2))
    if ftype == "acute":  # angle pqr < 90
        p, q, r = (P[x] for x in args)
        a = angle_deg(p, q, r)
        return a < 90, abs(a - 90) / 90
    if ftype == "left":  # p left of q in the image
        p, q = (P[x] for x in args)
        return p[0] < q[0], abs(p[0] - q[0])
    if ftype == "above":
        p, q = (P[x] for x in args)
        return p[1] > q[1], abs(p[1] - q[1])
    raise ValueError(ftype)


# minimum margins for a fact to be asked about a render (visual legibility)
MARGIN = {"between": 0.06, "sameside": 0.04, "inside": 0.03, "longer": math.log(1.15),
          "acute": 12 / 90, "left": 0.06, "above": 0.06}


def candidate_facts(labels, collinear_triples):
    out = []
    for q, r in itertools.combinations(labels, 2):
        out.append(("left", (q, r)))
        out.append(("above", (q, r)))
    for t in collinear_triples:  # betweenness only along lines that exist by construction
        for i in range(3):
            p = t[i]
            q, r = [x for x in t if x != p]
            out.append(("between", (p, q, r)))
    for (r, s) in itertools.combinations(labels, 2):
        rest = [x for x in labels if x not in (r, s)]
        for p, q in itertools.combinations(rest, 2):
            out.append(("sameside", (p, q, r, s)))
    for tri in itertools.combinations(labels, 3):
        for p in labels:
            if p not in tri:
                out.append(("inside", (p,) + tri))
    segs = list(itertools.combinations(labels, 2))
    for s1, s2 in itertools.combinations(segs, 2):
        out.append(("longer", s1 + s2))
    for q in labels:
        for p, r in itertools.combinations([x for x in labels if x != q], 2):
            out.append(("acute", (p, q, r)))
    return out


def question(ftype, args):
    if ftype == "between":
        p, q, r = args
        return f"Does point {p} lie between points {q} and {r}?"
    if ftype == "sameside":
        p, q, r, s = args
        return f"Are points {p} and {q} on the same side of line {r}{s}?"
    if ftype == "inside":
        p, x, y, z = args
        return f"Is point {p} inside triangle {x}{y}{z}?"
    if ftype == "longer":
        p, q, r, s = args
        return f"Is segment {p}{q} longer than segment {r}{s}?"
    if ftype == "acute":
        p, q, r = args
        return f"Is angle {p}{q}{r} acute?"
    if ftype == "left":
        p, q = args
        return f"In the figure, is point {p} to the left of point {q}?"
    if ftype == "above":
        p, q = args
        return f"In the figure, is point {p} above point {q}?"
    raise ValueError(ftype)
