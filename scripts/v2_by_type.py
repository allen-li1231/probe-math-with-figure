"""Direct-answer behaviour on dataset v2 broken down by class x question type.

python scripts/v2_by_type.py --data data/v2 --feats feats/qwen35_9b_v2 --prefill feats/qwen35_9b_v2_prefill
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--feats", required=True)
    ap.add_argument("--prefill", required=True)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    items = pd.DataFrame([json.loads(l) for l in open(os.path.join(args.data, "items.jsonl"))])
    recs = []
    for cond in ("IT", "T", "I"):
        for name, d in (("first_token", args.feats), ("prefill", args.prefill)):
            lg = np.load(os.path.join(d, cond, "logits.npy"))
            s = lg[:, 0] - lg[:, 1]
            for (c, t), g in items.groupby(["cls", "ftype"]):
                i = g.index.values
                y = g.label.values
                pair = g.assign(ok=((s[i] > 0).astype(int) == y)).groupby(["prog_id", g.args.map(str)]).ok.all()
                recs.append({"cond": cond, "readout": name, "cls": c, "ftype": t, "n": len(g),
                             "acc": float(((s[i] > 0).astype(int) == y).mean()),
                             "auc": float(roc_auc_score(y, s[i])) if len(set(y)) == 2 else float("nan"),
                             "frac_yes": float((s[i] > 0).mean()), "pair_acc": float(pair.mean())})
    df = pd.DataFrame(recs)
    if args.out:
        df.to_csv(args.out, index=False)
    with pd.option_context("display.width", 200, "display.max_rows", 200):
        print(df.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
