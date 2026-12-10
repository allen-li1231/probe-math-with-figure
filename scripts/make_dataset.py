"""Generate figures (PNG) + coordinate-free descriptions + balanced yes/no relation queries.

Usage: python scripts/make_dataset.py --n 2000 --seed 0 --out data/v1
"""
from __future__ import annotations

import argparse
import itertools
import json
import os
import sys
from collections import Counter, defaultdict

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from geovlm.geometry import evaluate, random_config  # noqa: E402
from geovlm.render import normalize, render  # noqa: E402


def question(rel, args, rng):
    def perm(x):
        x = list(x)
        rng.shuffle(x)
        return x

    if rel == "col":
        a, b, c = perm(args)
        return f"Are points {a}, {b}, and {c} collinear?"
    if rel == "cyc":
        a, b, c, d = perm(args)
        return f"Do points {a}, {b}, {c}, and {d} lie on a common circle?"
    l1, l2 = perm(args)
    l1, l2 = "".join(perm(l1)), "".join(perm(l2))
    if rel == "perp":
        return f"Is line {l1} perpendicular to line {l2}?"
    if rel == "par":
        return f"Is line {l1} parallel to line {l2}?"
    if rel == "eqlen":
        return f"Is segment {l1} equal in length to segment {l2}?"
    raise ValueError(rel)


def pick_typed(pool, k, rng):
    """Pick k items from pool, round-robin over relation types for diversity."""
    by = defaultdict(list)
    for r in pool:
        by[r["rel"]].append(r)
    for v in by.values():
        rng.shuffle(v)
    types = list(by)
    rng.shuffle(types)
    out = []
    while len(out) < k and any(by.values()):
        for t in types:
            if by[t] and len(out) < k:
                out.append(by[t].pop())
    return out


def select_items(rels, rng, n_derived=3, n_stated=1):
    stated = [r for r in rels if r["status"] == "stated"]
    deep = [r for r in rels if r["status"] == "derived" and not r["alias"]]
    alias = [r for r in rels if r["status"] == "derived" and r["alias"]]
    # 1 stated + (n_derived-1) deep-derived + 1 alias-derived; backfill from what's left
    trues = pick_typed(stated, n_stated, rng)
    trues += pick_typed(deep, n_derived - 1, rng)
    trues += pick_typed(alias, 1, rng)
    target = n_stated + n_derived
    if len(trues) < target:
        chosen = {r["key"] for r in trues}
        trues += pick_typed([r for r in deep + alias if r["key"] not in chosen], target - len(trues), rng)

    falses = [r for r in rels if r["status"] == "false"]
    want_types = Counter(r["rel"] for r in trues)
    out_f = []
    # near-miss negatives: smallest deviation within the same relation type as a chosen true
    for t, c in want_types.items():
        cand = sorted((r for r in falses if r["rel"] == t), key=lambda r: r["dev"])
        n_near = (c + 1) // 2
        for r in cand[:n_near]:
            out_f.append(dict(r, neg_kind="near"))
    used = {r["key"] for r in out_f}
    rest = [r for r in falses if r["key"] not in used]
    for r in pick_typed(rest, len(trues) - len(out_f), rng):
        out_f.append(dict(r, neg_kind="random"))
    return [dict(r, neg_kind=None) for r in trues] + out_f


def min_dist(Pn):
    return min(np.linalg.norm(a - b) for a, b in itertools.combinations(Pn.values(), 2))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="data/v1")
    ap.add_argument("--size", type=int, default=512)
    args = ap.parse_args()

    rng = np.random.default_rng(args.seed)
    os.makedirs(os.path.join(args.out, "images"), exist_ok=True)
    fig_f = open(os.path.join(args.out, "figures.jsonl"), "w")
    item_f = open(os.path.join(args.out, "items.jsonl"), "w")
    stats = Counter()
    n_items = 0
    fid = 0
    while fid < args.n:
        cfg = random_config(rng)
        Pn = normalize(cfg.P, rng, cfg.circles)
        if min_dist(Pn) < 0.07:  # points too close to label legibly
            stats["reject_close"] += 1
            continue
        rels = evaluate(cfg)
        items = select_items(rels, rng)
        if sum(r["label"] for r in items) < 2:
            stats["reject_few_true"] += 1
            continue
        img = f"images/fig_{fid:05d}.png"
        render(cfg, Pn, os.path.join(args.out, img), size_px=args.size)
        fig_f.write(json.dumps({
            "fig_id": fid, "image": img, "description": " ".join(cfg.sentences),
            "sentences": cfg.sentences, "points": {k: v.tolist() for k, v in Pn.items()},
            "origin": cfg.origin, "steps": cfg.steps,
            "n_true_total": sum(r["label"] for r in rels), "n_candidates": len(rels),
        }) + "\n")
        for r in items:
            pts = sorted(set(itertools.chain.from_iterable(
                r["args"] if r["rel"] in ("perp", "par", "eqlen") else [r["args"]])))
            item_f.write(json.dumps({
                "item_id": n_items, "fig_id": fid, "rel": r["rel"], "args": r["args"],
                "question": question(r["rel"], r["args"], rng), "label": r["label"],
                "status": r["status"], "alias": r["alias"], "neg_kind": r["neg_kind"],
                "dev": r["dev"], "point_origins": [cfg.origin[p] for p in pts],
            }) + "\n")
            n_items += 1
            stats[f"{r['status']}:{r['rel']}"] += 1
            if r["status"] == "derived":
                stats["derived_alias" if r["alias"] else "derived_deep"] += 1
        fid += 1
    fig_f.close()
    item_f.close()
    json.dump(dict(stats), open(os.path.join(args.out, "stats.json"), "w"), indent=1, sort_keys=True)
    print(f"{fid} figures, {n_items} items")
    for k, v in sorted(stats.items()):
        print(f"  {k}: {v}")


if __name__ == "__main__":
    main()
