"""Paired dataset for relative vs absolute understanding (same text, two triangles).

Per program (coordinate-free text):
  render r=0: the sampled triangle; render r=1: the program replayed on a new triangle.
  Both renders get an independent random rotation/reflection, so absolute (image-frame)
  facts are unrelated across the pair.
Facts asked on BOTH renders (shared questions):
  rel_fixed : relative fact whose truth is identical on 20 random replays (text decides it)
  rel_diag  : relative fact that differs between the two renders (only the picture decides it)
  abs       : image-frame fact (left/above) that differs between the two renders
Continuous targets per point: image coords, canonical coords (A=(0,0), B=(1,0), C up),
and whether the canonical position is text-fixed.

python scripts/make_dataset_v2.py --n 1200 --seed 1 --out data/v2
"""
from __future__ import annotations

import argparse
import itertools
import json
import os
import sys
from collections import Counter

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from geovlm.geometry import _random_triangle, holds, random_config  # noqa: E402
from geovlm.render import normalize, render  # noqa: E402
from geovlm.scene import (MARGIN, canonical, candidate_facts, fact_value, question,  # noqa: E402
                          random_replays, replay)

QUOTA = {"rel_fixed_T": 2, "rel_fixed_F": 2, "rel_diag": 4, "abs": 2}
MAX_PER_TYPE = 2  # diversity within a class


def min_dist(P):
    return min(np.linalg.norm(a - b) for a, b in itertools.combinations(P.values(), 2))


def make_program(rng, n_replays=20):
    for _ in range(100):
        cfg = random_config(rng)
        steps = [tuple(s) for s in cfg.steps]
        P0 = cfg.P
        P1 = None
        for _ in range(200):
            P1 = replay(steps, _random_triangle(rng))
            if P1 is not None:
                break
        if P1 is None:
            continue
        N0 = normalize(P0, rng, cfg.circles)
        N1 = normalize(P1, rng, cfg.circles)
        if min(min_dist(N0), min_dist(N1)) < 0.07:
            continue
        reps = random_replays(steps, rng, n_replays)
        if len(reps) < n_replays // 2:
            continue
        return cfg, steps, (P0, P1), (N0, N1), reps
    raise RuntimeError("program sampling failed")


def select_facts(labels, raws, norms, reps, rng):
    col = [t for t in itertools.combinations(labels, 3)
           if all(holds("col", t, P) for P in raws)]
    cands = candidate_facts(labels, col)
    rng.shuffle(cands)
    need = dict(QUOTA)
    per_type = Counter()
    out = []
    for ftype, args in cands:
        if not any(need.values()):
            break
        is_abs = ftype in ("left", "above")
        vals = [fact_value(ftype, args, N) for N in norms]  # margins in image units
        if any(m < MARGIN[ftype] for _, m in vals):
            continue
        t0, t1 = vals[0][0], vals[1][0]
        if is_abs:
            cls = "abs"
            if t0 == t1 or not need["abs"]:
                continue
        elif t0 != t1:
            cls = "rel_diag"
            if not need["rel_diag"]:
                continue
        else:
            # text-fixed only if every random replay agrees
            if not all(fact_value(ftype, args, R)[0] == t0 for R in reps):
                continue
            cls = "rel_fixed"
            key = f"rel_fixed_{'T' if t0 else 'F'}"
            if not need[key]:
                continue
        if per_type[(cls, ftype)] >= MAX_PER_TYPE:
            continue
        per_type[(cls, ftype)] += 1
        if cls == "rel_fixed":
            need[key] -= 1
        else:
            need[cls] -= 1
        out.append({"ftype": ftype, "args": list(args), "cls": cls,
                    "labels": [int(t0), int(t1)], "margins": [float(vals[0][1]), float(vals[1][1])]})
    return out, need


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=1200)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--out", default="data/v2")
    ap.add_argument("--size", type=int, default=512)
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)
    os.makedirs(os.path.join(args.out, "images"), exist_ok=True)
    rf = open(os.path.join(args.out, "renders.jsonl"), "w")
    itf = open(os.path.join(args.out, "items.jsonl"), "w")
    stats = Counter()
    pid = rid = iid = 0
    while pid < args.n:
        cfg, steps, raws, norms, reps = make_program(rng)
        labels = list(cfg.P)
        facts, need = select_facts(labels, raws, norms, reps, rng)
        if any(need.values()):
            stats["reject_quota"] += 1
            continue
        desc = " ".join(cfg.sentences) + " The labelled points are " + \
            ", ".join(labels[:-1]) + f", and {labels[-1]}."
        can_reps = [canonical(R) for R in reps]
        can_det = {k: bool(np.std([c[k] for c in can_reps], axis=0).max() < 1e-6) for k in labels}
        rids = []
        for r in (0, 1):
            img = f"images/prog_{pid:05d}_{r}.png"
            render(cfg, norms[r], os.path.join(args.out, img), size_px=args.size)
            can = canonical(raws[r])
            rf.write(json.dumps({
                "render_id": rid, "prog_id": pid, "r": r, "image": img, "description": desc,
                "labels": labels, "points": {k: v.tolist() for k, v in norms[r].items()},
                "points_can": {k: v.tolist() for k, v in can.items()}, "can_fixed": can_det,
                "origin": cfg.origin, "steps": steps,
            }) + "\n")
            rids.append(rid)
            rid += 1
        for f in facts:
            for r in (0, 1):
                itf.write(json.dumps({
                    "item_id": iid, "render_id": rids[r], "prog_id": pid, "r": r,
                    "ftype": f["ftype"], "args": f["args"], "cls": f["cls"],
                    "question": question(f["ftype"], f["args"]), "label": f["labels"][r],
                    "margin": f["margins"][r], "flip": f["labels"][0] != f["labels"][1],
                }) + "\n")
                iid += 1
            stats[f"{f['cls']}:{f['ftype']}"] += 1
        stats["can_fixed_points"] += sum(can_det.values())
        stats["points"] += len(labels)
        pid += 1
    rf.close()
    itf.close()
    json.dump(dict(stats), open(os.path.join(args.out, "stats.json"), "w"), indent=1, sort_keys=True)
    print(f"{pid} programs, {rid} renders, {iid} items")
    for k, v in sorted(stats.items()):
        print(f"  {k}: {v}")


if __name__ == "__main__":
    main()
