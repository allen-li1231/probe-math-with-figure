"""Analyse thinking-mode answers on v2: when do text and image help?

python scripts/analyze_think_v2.py --gen feats/qwen35_9b_v2_think --direct feats/qwen35_9b_v2 \
    --prefill feats/qwen35_9b_v2_prefill --out results/qwen35_9b_v2_think
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import re

import numpy as np
import pandas as pd

TAGS = {
    "coords": r"coordinate|\(0,\s*0\)|let\s+[A-Z]\s*=\s*\(|assign|place [A-Z] at|x-axis",
    "figure": r"\b(?:figure|diagram|image|picture|drawing)\b|looking at|from the (?:plot|sketch)|appears|seems to",
    "assume": r"\bassum|without loss of generality|\bwlog\b|let'?s (?:choose|pick|take)|for (example|instance),? (let|take)|suppose",
    "undetermined": r"depends on|not (?:uniquely )?determined|cannot be determined|can't be determined|not enough information|ambiguous|arbitrary triangle|any triangle",
}


def load(gen_dir):
    rows = []
    final = os.path.join(gen_dir, "gen_final.jsonl")
    if os.path.exists(final):  # budget-forced answers for unfinished chains
        rows = [json.loads(l) for l in open(final)]
    else:
        for p in sorted(glob.glob(os.path.join(gen_dir, "gen_shard*.jsonl"))):
            rows += [json.loads(l) for l in open(p)]
    df = pd.DataFrame(rows).drop_duplicates(["cond", "item_id"])
    if "answer_final" in df:
        df["answer_natural"] = df["answer"]
        df["answer"] = df["answer_final"]
        df["correct"] = df["correct_final"]
    else:
        df["forced"] = False
    for k, pat in TAGS.items():
        df[f"tag_{k}"] = df["think"].str.contains(pat, case=False, regex=True)
    df["correct_strict"] = df["correct"].fillna(0).astype(float)
    df["fact"] = df["ftype"] + ":" + df["args"].map(lambda a: ",".join(a))
    return df


def summarize(df, keys):
    g = df.groupby(keys)
    out = g.agg(n=("item_id", "size"), acc=("correct_strict", "mean"),
                acc_answered=("correct", "mean"), finished=("finished_thinking", "mean"),
                think_med=("think_tokens", "median"), yes=("answer", lambda s: (s == "yes").mean()),
                forced=("forced", "mean"),
                **{f"tag_{k}": (f"tag_{k}", "mean") for k in TAGS})
    return out.reset_index()


def pair_metrics(df):
    recs = []
    for (cond, cls), d in df.groupby(["cond", "cls"]):
        piv = d.pivot_table(index=["prog_id", "fact"], columns="r", values="correct_strict")
        ans = d.pivot_table(index=["prog_id", "fact"], columns="r", values="answer", aggfunc="first")
        both = piv.dropna()
        a = ans.dropna()
        recs.append({"cond": cond, "cls": cls, "pairs": len(both),
                     "pair_both_correct": float((both[0] + both[1] == 2).mean()) if len(both) else np.nan,
                     "pair_same_answer": float((a[0] == a[1]).mean()) if len(a) else np.nan})
    return pd.DataFrame(recs)


def boot_diff(df, cls, c1, c2, n=2000, seed=0, ftype=None):
    """acc(c1) - acc(c2) on the same items, bootstrap over programs."""
    d = df[df.cls == cls]
    if ftype:
        d = d[d.ftype == ftype]
    p1 = d[d.cond == c1].set_index("item_id")["correct_strict"]
    p2 = d[d.cond == c2].set_index("item_id")["correct_strict"]
    common = p1.index.intersection(p2.index)
    if len(common) == 0:
        return None
    prog = d[d.cond == c1].set_index("item_id").loc[common, "prog_id"]
    diff = (p1.loc[common] - p2.loc[common]).groupby(prog).mean()
    cnt = prog.value_counts().loc[diff.index]
    rng = np.random.default_rng(seed)
    ix = np.arange(len(diff))
    bs = [np.average(diff.values[s], weights=cnt.values[s]) for s in (rng.choice(ix, len(ix)) for _ in range(n))]
    return {"cls": cls, "ftype": ftype or "all", "cmp": f"{c1}-{c2}", "n_items": int(len(common)),
            "diff": float((p1.loc[common] - p2.loc[common]).mean()),
            "ci_lo": float(np.percentile(bs, 2.5)), "ci_hi": float(np.percentile(bs, 97.5))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gen", required=True)
    ap.add_argument("--direct", default=None)
    ap.add_argument("--prefill", default=None)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    df = load(args.gen)
    pd.set_option("display.width", 220)
    print(f"{len(df)} generations; finished thinking {df.finished_thinking.mean():.3f}; "
          f"median think tokens {df.think_tokens.median():.0f}\n")

    s1 = summarize(df, ["cond", "cls"])
    s2 = summarize(df, ["cond", "cls", "ftype"])
    pm = pair_metrics(df)
    print("== by condition x class\n", s1.round(3).to_string(index=False), "\n")
    print("== pairs (same text, two drawings)\n", pm.round(3).to_string(index=False), "\n")

    diffs = []
    for cls in ("rel_diag", "rel_fixed", "abs"):
        for c1, c2 in (("IT", "I"), ("IT", "T"), ("I", "T")):
            r = boot_diff(df, cls, c1, c2)
            if r:
                diffs.append(r)
            for ft in sorted(df[df.cls == cls].ftype.unique()):
                r = boot_diff(df, cls, c1, c2, ftype=ft)
                if r:
                    diffs.append(r)
    dd = pd.DataFrame(diffs)
    print("== text help (IT-I) / image help (IT-T, I-T), bootstrap 95% CI over programs\n",
          dd[dd.ftype == "all"].round(3).to_string(index=False), "\n")
    print("== by question type\n", s2.round(3).to_string(index=False), "\n")
    print("== differences by question type\n", dd[dd.ftype != "all"].round(3).to_string(index=False), "\n")

    # direct answers (no reasoning) on the same items
    if args.direct:
        recs = []
        for cond in ("IT", "I", "T"):
            for name, d in (("first_token", args.direct), ("prefill", args.prefill)):
                if not d:
                    continue
                lg = np.load(os.path.join(d, cond, "logits.npy"))
                sub = df[df.cond == cond]
                pred = (lg[sub.item_id.values, 0] > lg[sub.item_id.values, 1]).astype(int)
                sub = sub.assign(direct=(pred == sub.label.values).astype(float))
                for cls, g in sub.groupby("cls"):
                    recs.append({"cond": cond, "cls": cls, "readout": name, "acc_direct": g.direct.mean(),
                                 "acc_think": g.correct_strict.mean(), "n": len(g)})
        dr = pd.DataFrame(recs)
        print("== reasoning vs direct answer on the same items\n", dr.round(3).to_string(index=False), "\n")
        dr.to_csv(os.path.join(args.out, "think_vs_direct.csv"), index=False)

    # natural finish vs forced answer
    nf = df.groupby(["cond", "cls", "forced"]).agg(n=("item_id", "size"), acc=("correct_strict", "mean")).reset_index()
    print("== accuracy: naturally finished (forced=False) vs budget-forced (forced=True)\n", nf.round(3).to_string(index=False), "\n")
    nf.to_csv(os.path.join(args.out, "natural_vs_forced.csv"), index=False)

    # strategy: accuracy conditional on tags
    tag_rows = []
    for (cond, cls), d in df.groupby(["cond", "cls"]):
        for k in TAGS:
            m = d[f"tag_{k}"]
            tag_rows.append({"cond": cond, "cls": cls, "tag": k, "frac": m.mean(),
                             "acc_with": d[m].correct_strict.mean() if m.any() else np.nan,
                             "acc_without": d[~m].correct_strict.mean() if (~m).any() else np.nan})
    tg = pd.DataFrame(tag_rows)
    print("== strategy tags in thinking (fraction, accuracy with/without)\n", tg.round(3).to_string(index=False))

    s1.to_csv(os.path.join(args.out, "by_cond_cls.csv"), index=False)
    s2.to_csv(os.path.join(args.out, "by_cond_cls_type.csv"), index=False)
    pm.to_csv(os.path.join(args.out, "pairs.csv"), index=False)
    dd.to_csv(os.path.join(args.out, "help_diffs.csv"), index=False)
    tg.to_csv(os.path.join(args.out, "strategy_tags.csv"), index=False)


if __name__ == "__main__":
    main()
