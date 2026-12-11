"""Behaviour-only summary (no probes): first-token, prefilled and generated answers.

python scripts/behaviour_report.py --data data/v1 --feats feats/qwen35_9b \
    --prefill-feats feats/qwen35_9b_prefill --gen-dir feats/qwen35_9b_gen --out results/qwen35_9b/behaviour.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from probe import behaviour_metrics, generation_metrics, load_jsonl, subgroup  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--feats", required=True)
    ap.add_argument("--prefill-feats")
    ap.add_argument("--gen-dir")
    ap.add_argument("--cond", nargs="+", default=["IT", "T", "I"])
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    items = load_jsonl(os.path.join(args.data, "items.jsonl"))
    y = np.array([it["label"] for it in items])
    groups = np.array([it["fig_id"] for it in items])
    sub = np.array([subgroup(it) for it in items])
    rel = np.array([it["rel"] for it in items])
    res = {}
    for c in args.cond:
        r = {}
        for name, d in (("first_token", args.feats), ("prefill", args.prefill_feats)):
            if d and os.path.exists(os.path.join(d, c, "logits.npy")):
                done = np.load(os.path.join(d, c, "done.npy"))
                if done.all():
                    r[name] = behaviour_metrics(np.load(os.path.join(d, c, "logits.npy")), y, sub, rel, groups)
        if args.gen_dir and os.path.exists(os.path.join(args.gen_dir, f"gen_{c}.jsonl")):
            r["generate"] = generation_metrics(os.path.join(args.gen_dir, f"gen_{c}.jsonl"))
        res[c] = r
        for k, v in r.items():
            keys = ["acc", "acc_calibrated", "auc", "auc_deep_vs_false", "frac_yes", "yes_no_mass",
                    "parse_rate", "truncated", "mean_tokens", "acc_parsed", "acc_strict", "n",
                    "acc_stated", "acc_derived_alias", "acc_derived_deep", "acc_false_near", "acc_false_random"]
            print(f"{c:2s} {k:11s} " + " ".join(f"{kk}={v[kk]:.3f}" for kk in keys if kk in v), flush=True)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    json.dump(res, open(args.out, "w"), indent=1)


if __name__ == "__main__":
    main()
