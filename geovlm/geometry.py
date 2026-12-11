"""Synthetic coordinate-free Euclidean configurations with numeric ground truth.

A configuration starts from a random triangle ABC and applies a few random
construction steps (midpoint, foot of perpendicular, circumcenter, ...). Each
step has a coordinate-free English sentence and a set of *stated* relations
(facts the sentence asserts directly). Every candidate relation among the
labelled points is then checked numerically; true relations that were not
stated are *derived* (they follow logically from the construction, since
accidental coincidences have probability ~0 for random real coordinates).
"""
from __future__ import annotations

import itertools
import math
from dataclasses import dataclass, field

import numpy as np

TOL = 1e-6
LABELS = [c for c in "DEFGHJKLMNPRSTUVWXYZ"]  # skip I, O, Q (look like 1/0)
REL_TYPES = ("col", "perp", "par", "eqlen", "cyc")


# ----------------------------------------------------------------- relation keys
def line_key(p, q):
    return tuple(sorted((p, q)))


def rel_key(rtype, args):
    """Canonical, order-free key for a relation."""
    if rtype == "col":
        return ("col", tuple(sorted(args)))
    if rtype == "cyc":
        return ("cyc", tuple(sorted(args)))
    if rtype in ("perp", "par", "eqlen"):
        l1, l2 = line_key(*args[0]), line_key(*args[1])
        return (rtype, tuple(sorted((l1, l2))))
    raise ValueError(rtype)


# ----------------------------------------------------------------- numeric tests
def _unit(v):
    n = np.linalg.norm(v)
    return v / n


def deviation(rtype, args, P):
    """Return a non-negative deviation from the relation holding (0 == exact).

    Angles in degrees for col/perp/par, relative difference for eqlen/cyc.
    """
    if rtype == "col":
        x, y, z = (P[a] for a in args)
        # max over the three vertices of the angle away from 0/180
        u, v = _unit(y - x), _unit(z - x)
        s = abs(u[0] * v[1] - u[1] * v[0])
        return math.degrees(math.asin(min(1.0, s)))
    if rtype in ("perp", "par"):
        (a, b), (c, d) = args
        u, v = _unit(P[b] - P[a]), _unit(P[d] - P[c])
        cos = abs(float(u @ v))
        ang = math.degrees(math.acos(min(1.0, cos)))  # in [0, 90]
        return 90.0 - ang if rtype == "perp" else ang
    if rtype == "eqlen":
        (a, b), (c, d) = args
        l1, l2 = np.linalg.norm(P[b] - P[a]), np.linalg.norm(P[d] - P[c])
        return abs(l1 - l2) / max(l1, l2)
    if rtype == "cyc":
        w, x, y, z = (P[a] for a in args)
        c, r = circumcircle(w, x, y)
        if c is None:
            return float("inf")
        return abs(np.linalg.norm(z - c) - r) / r
    raise ValueError(rtype)


def holds(rtype, args, P):
    d = deviation(rtype, args, P)
    return d < (1e-4 if rtype in ("col", "perp", "par") else TOL)


# ----------------------------------------------------------------- primitives
def circumcircle(a, b, c):
    ax, ay = a
    bx, by = b
    cx, cy = c
    d = 2 * (ax * (by - cy) + bx * (cy - ay) + cx * (ay - by))
    if abs(d) < 1e-9:
        return None, None
    ux = ((ax**2 + ay**2) * (by - cy) + (bx**2 + by**2) * (cy - ay) + (cx**2 + cy**2) * (ay - by)) / d
    uy = ((ax**2 + ay**2) * (cx - bx) + (bx**2 + by**2) * (ax - cx) + (cx**2 + cy**2) * (bx - ax)) / d
    ctr = np.array([ux, uy])
    return ctr, float(np.linalg.norm(a - ctr))


def foot(p, q, r):
    d = r - q
    t = float((p - q) @ d) / float(d @ d)
    return q + t * d


def reflect_line(p, q, r):
    return 2 * foot(p, q, r) - p


def line_intersection(p1, p2, p3, p4):
    d1, d2 = p2 - p1, p4 - p3
    den = d1[0] * d2[1] - d1[1] * d2[0]
    if abs(den) < 1e-9:
        return None
    t = ((p3[0] - p1[0]) * d2[1] - (p3[1] - p1[1]) * d2[0]) / den
    return p1 + t * d1


def orthocenter(a, b, c):
    return line_intersection(a, foot(a, b, c), b, foot(b, a, c))


def angle_deg(a, b, c):
    """Angle ABC in degrees."""
    u, v = _unit(a - b), _unit(c - b)
    return math.degrees(math.acos(max(-1.0, min(1.0, float(u @ v)))))


# ----------------------------------------------------------------- configuration
@dataclass
class Config:
    P: dict = field(default_factory=dict)  # label -> np.array([x, y])
    sentences: list = field(default_factory=list)
    steps: list = field(default_factory=list)  # (type, new_label, args)
    origin: dict = field(default_factory=dict)  # label -> construction type
    stated: set = field(default_factory=set)
    lines: list = field(default_factory=list)  # list[set[label]] drawn lines
    segments: set = field(default_factory=set)  # drawn segments (label pairs)
    circles: list = field(default_factory=list)  # list[tuple[label,...]] drawn circles (3 defining pts)

    # -- bookkeeping helpers
    def state(self, rtype, args):
        self.stated.add(rel_key(rtype, args))

    def draw_line(self, *labels):
        s = set(labels)
        for g in self.lines:
            if len(g & s) >= 2:
                g |= s
                return
        self.lines.append(s)

    def labels(self):
        return list(self.P)


def _random_triangle(rng):
    while True:
        pts = rng.uniform(-1, 1, size=(3, 2))
        a, b, c = pts
        angs = [angle_deg(b, a, c), angle_deg(a, b, c), angle_deg(a, c, b)]
        sides = sorted(np.linalg.norm(x - y) for x, y in ((a, b), (b, c), (c, a)))
        if min(angs) < 30 or max(angs) > 110:
            continue
        if sides[0] < 0.8 or sides[2] / sides[0] > 2.2:
            continue
        # avoid near-isosceles / near-right triangles (accidental-looking truths)
        if min(abs(x - y) for x, y in itertools.combinations(angs, 2)) < 6:
            continue
        if min(abs(x - 90) for x in angs) < 8:
            continue
        return {"A": a, "B": b, "C": c}


def _noncol(P, a, b, c, min_deg=15):
    return deviation("col", (a, b, c), P) > min_deg and \
        deviation("col", (b, a, c), P) > min_deg and \
        deviation("col", (c, a, b), P) > min_deg


# Each construction: (cfg, rng, new_label) -> bool (True if applied)
def c_midpoint(cfg, rng, X):
    a, b = rng.choice(cfg.labels(), 2, replace=False)
    cfg.P[X] = (cfg.P[a] + cfg.P[b]) / 2
    cfg._args = (a, b)
    cfg.sentences.append(f"{X} is the midpoint of segment {a}{b}.")
    cfg.state("col", (a, X, b))
    cfg.state("eqlen", ((a, X), (X, b)))
    cfg.draw_line(a, X, b)
    return True


def c_foot(cfg, rng, X):
    for _ in range(20):
        p, q, r = rng.choice(cfg.labels(), 3, replace=False)
        if not _noncol(cfg.P, p, q, r):
            continue
        cfg.P[X] = foot(cfg.P[p], cfg.P[q], cfg.P[r])
        cfg._args = (p, q, r)
        cfg.sentences.append(f"{X} is the foot of the perpendicular from {p} to line {q}{r}.")
        cfg.state("perp", ((p, X), (q, r)))
        cfg.state("col", (q, X, r))
        cfg.draw_line(q, r, X)
        cfg.segments.add(line_key(p, X))
        return True
    return False


def c_circumcenter(cfg, rng, X):
    for _ in range(20):
        p, q, r = rng.choice(cfg.labels(), 3, replace=False)
        if not _noncol(cfg.P, p, q, r, 20):
            continue
        ctr, _ = circumcircle(cfg.P[p], cfg.P[q], cfg.P[r])
        cfg.P[X] = ctr
        cfg._args = (p, q, r)
        cfg.sentences.append(f"{X} is the center of the circle passing through {p}, {q}, and {r}.")
        for u, v in itertools.combinations((p, q, r), 2):
            cfg.state("eqlen", ((X, u), (X, v)))
        cfg.circles.append((p, q, r))
        return True
    return False


def c_orthocenter(cfg, rng, X):
    for _ in range(20):
        p, q, r = rng.choice(cfg.labels(), 3, replace=False)
        if not _noncol(cfg.P, p, q, r, 20):
            continue
        h = orthocenter(cfg.P[p], cfg.P[q], cfg.P[r])
        if h is None:
            continue
        cfg.P[X] = h
        cfg._args = (p, q, r)
        cfg.sentences.append(f"{X} is the orthocenter of triangle {p}{q}{r}.")
        cfg.state("perp", ((p, X), (q, r)))
        cfg.state("perp", ((q, X), (p, r)))
        cfg.state("perp", ((r, X), (p, q)))
        for u, v in itertools.combinations((p, q, r), 2):
            cfg.segments.add(line_key(u, v))
        return True
    return False


def c_reflect_point(cfg, rng, X):
    p, q = rng.choice(cfg.labels(), 2, replace=False)
    cfg.P[X] = 2 * cfg.P[q] - cfg.P[p]
    cfg._args = (p, q)
    cfg.sentences.append(f"{X} is the reflection of {p} across point {q}.")
    cfg.state("col", (p, q, X))
    cfg.state("eqlen", ((p, q), (q, X)))
    cfg.draw_line(p, q, X)
    return True


def c_reflect_line(cfg, rng, X):
    for _ in range(20):
        p, q, r = rng.choice(cfg.labels(), 3, replace=False)
        if not _noncol(cfg.P, p, q, r):
            continue
        cfg.P[X] = reflect_line(cfg.P[p], cfg.P[q], cfg.P[r])
        cfg._args = (p, q, r)
        cfg.sentences.append(f"{X} is the reflection of {p} across line {q}{r}.")
        cfg.state("perp", ((p, X), (q, r)))
        cfg.state("eqlen", ((q, p), (q, X)))
        cfg.state("eqlen", ((r, p), (r, X)))
        cfg.draw_line(q, r)
        cfg.segments.add(line_key(p, X))
        return True
    return False


def c_parallelogram(cfg, rng, X):
    for _ in range(20):
        p, q, r = rng.choice(cfg.labels(), 3, replace=False)
        if not _noncol(cfg.P, p, q, r, 20):
            continue
        cfg.P[X] = cfg.P[p] + cfg.P[r] - cfg.P[q]
        cfg._args = (p, q, r)
        cfg.sentences.append(f"{X} is the point such that {p}{q}{r}{X} is a parallelogram.")
        cfg.state("par", ((p, q), (r, X)))
        cfg.state("par", ((q, r), (p, X)))
        cfg.state("eqlen", ((p, q), (r, X)))
        cfg.state("eqlen", ((q, r), (p, X)))
        for u, v in ((p, q), (q, r), (r, X), (X, p)):
            cfg.segments.add(line_key(u, v))
        return True
    return False


def c_intersect(cfg, rng, X):
    if len(cfg.P) < 4:
        return False
    for _ in range(30):
        p, q, r, s = rng.choice(cfg.labels(), 4, replace=False)
        if deviation("par", ((p, q), (r, s)), cfg.P) < 20:
            continue
        x = line_intersection(cfg.P[p], cfg.P[q], cfg.P[r], cfg.P[s])
        if x is None or np.abs(x).max() > 2.5:
            continue
        cfg.P[X] = x
        cfg._args = (p, q, r, s)
        cfg.sentences.append(f"{X} is the intersection of lines {p}{q} and {r}{s}.")
        cfg.state("col", (p, q, X))
        cfg.state("col", (r, s, X))
        cfg.draw_line(p, q, X)
        cfg.draw_line(r, s, X)
        return True
    return False


def c_parallel_meet(cfg, rng, X):
    if len(cfg.P) < 5:
        return False
    for _ in range(30):
        p, q, r, s, t = rng.choice(cfg.labels(), 5, replace=False)
        d = cfg.P[r] - cfg.P[q]
        if deviation("par", ((q, r), (s, t)), cfg.P) < 20:
            continue
        x = line_intersection(cfg.P[p], cfg.P[p] + d, cfg.P[s], cfg.P[t])
        if x is None or np.abs(x).max() > 2.5:
            continue
        cfg.P[X] = x
        cfg._args = (p, q, r, s, t)
        cfg.sentences.append(f"The line through {p} parallel to {q}{r} meets line {s}{t} at {X}.")
        cfg.state("par", ((p, X), (q, r)))
        cfg.state("col", (s, t, X))
        cfg.draw_line(s, t, X)
        cfg.segments.add(line_key(p, X))
        return True
    return False


def c_circle_second(cfg, rng, X):
    for _ in range(30):
        u, v, w = rng.choice(cfg.labels(), 3, replace=False)
        if not _noncol(cfg.P, u, v, w, 20):
            continue
        others = [l for l in cfg.labels() if l not in (u, v, w)]
        if not others:
            return False
        q = rng.choice(others)
        ctr, rad = circumcircle(cfg.P[u], cfg.P[v], cfg.P[w])
        a = cfg.P[u]
        d = cfg.P[q] - a
        # second intersection of line a + t d with circle (t=0 is a)
        t = -2 * float((a - ctr) @ d) / float(d @ d)
        x = a + t * d
        if abs(t) < 0.15 or np.abs(x).max() > 2.5:
            continue
        cfg.P[X] = x
        cfg._args = (u, v, w, q)
        cfg.sentences.append(f"Line {u}{q} meets the circle through {u}, {v}, and {w} again at {X}.")
        cfg.state("cyc", (u, v, w, X))
        cfg.state("col", (u, q, X))
        cfg.draw_line(u, q, X)
        cfg.circles.append((u, v, w))
        return True
    return False


CONSTRUCTIONS = {
    "midpoint": c_midpoint,
    "foot": c_foot,
    "circumcenter": c_circumcenter,
    "orthocenter": c_orthocenter,
    "reflect_point": c_reflect_point,
    "reflect_line": c_reflect_line,
    "parallelogram": c_parallelogram,
    "intersect": c_intersect,
    "parallel_meet": c_parallel_meet,
    "circle_second": c_circle_second,
}


def _well_spread(P, min_frac=0.08):
    pts = np.array(list(P.values()))
    span = (pts.max(0) - pts.min(0)).max()
    if span < 1e-9:
        return False
    d = min(np.linalg.norm(a - b) for a, b in itertools.combinations(pts, 2))
    return d / span >= min_frac


def random_config(rng, n_steps=(3, 5), max_tries=200):
    """Sample a configuration; returns Config with 3 + n_steps points."""
    for _ in range(max_tries):
        cfg = Config(P=_random_triangle(rng))
        for lab in "ABC":
            cfg.origin[lab] = "triangle"
        cfg.sentences.append("Let ABC be a triangle.")
        for u, v in (("A", "B"), ("B", "C"), ("C", "A")):
            cfg.segments.add(line_key(u, v))
        k = int(rng.integers(n_steps[0], n_steps[1] + 1))
        ok = True
        for i in range(k):
            X = LABELS[i]
            names = list(CONSTRUCTIONS)
            for _attempt in range(10):
                name = names[int(rng.integers(len(names)))]
                before = (dict(cfg.P), list(cfg.sentences), set(cfg.stated),
                          [set(g) for g in cfg.lines], set(cfg.segments), list(cfg.circles))
                if CONSTRUCTIONS[name](cfg, rng, X) and _well_spread(cfg.P):
                    cfg.origin[X] = name
                    cfg.steps.append((name, X, tuple(str(v) for v in cfg._args)))
                    break
                # roll back partial step
                cfg.P, cfg.sentences, cfg.stated, cfg.lines, cfg.segments, cfg.circles = before
            else:
                ok = False
                break
        if ok:
            return cfg
    raise RuntimeError("could not sample configuration")


# ----------------------------------------------------------------- relation enumeration
def candidate_relations(labels):
    """All non-trivial relation instances (canonical args) among labels."""
    out = []
    for t in itertools.combinations(labels, 3):
        out.append(("col", t))
    lines = list(itertools.combinations(labels, 2))
    for l1, l2 in itertools.combinations(lines, 2):
        shared = set(l1) & set(l2)
        out.append(("eqlen", (l1, l2)))
        if not shared:  # lines sharing a point: par degenerates to col
            out.append(("par", (l1, l2)))
        out.append(("perp", (l1, l2)))
    for q in itertools.combinations(labels, 4):
        out.append(("cyc", q))
    return out


def stated_line_groups(cfg):
    """Point sets that the text explicitly puts on one line (union of stated col triples)."""
    groups = [set(k[1]) for k in cfg.stated if k[0] == "col"]
    merged = True
    while merged:
        merged = False
        for i, j in itertools.combinations(range(len(groups)), 2):
            if len(groups[i] & groups[j]) >= 2:
                groups[i] |= groups.pop(j)
                merged = True
                break
    return groups


def _alias_of_stated(rtype, args, cfg, groups):
    """True if the relation is a stated one up to renaming points on a stated line.

    E.g. 'D is the foot from A to BC' states AD ⟂ BC; asking AD ⟂ BD is an alias.
    """
    def gid(l):
        for i, g in enumerate(groups):
            if set(l) <= g:
                return ("g", i)
        return ("l",) + tuple(sorted(l))

    if rtype == "col":
        return any(set(args) <= g for g in groups)
    if rtype in ("perp", "par"):
        target = tuple(sorted((gid(args[0]), gid(args[1]))))
        for k in cfg.stated:
            if k[0] == rtype and tuple(sorted((gid(k[1][0]), gid(k[1][1])))) == target:
                return True
    return False


def evaluate(cfg):
    """Return list of dicts for every candidate relation with truth/status/deviation."""
    P = cfg.P
    groups = stated_line_groups(cfg)
    res = []
    for rtype, args in candidate_relations(cfg.labels()):
        # skip degenerate cases
        if rtype == "cyc" and any(holds("col", t, P) for t in itertools.combinations(args, 3)):
            continue
        if rtype in ("perp", "par") and len(set(args[0]) | set(args[1])) == 4 and \
                all(holds("col", t, P) for t in itertools.combinations(set(args[0]) | set(args[1]), 3)):
            continue  # same line
        dev = deviation(rtype, args, P)
        true = holds(rtype, args, P)
        key = rel_key(rtype, args)
        status = ("stated" if key in cfg.stated else "derived") if true else "false"
        alias = bool(status == "derived" and _alias_of_stated(rtype, args, cfg, groups))
        res.append({"rel": rtype, "args": args, "key": key, "label": int(true),
                    "status": status, "alias": alias, "dev": float(dev)})
    return res
