"""Layer-wise linear probes vs. behaviour vs. input-only baselines.

For each condition directory produced by extract.py:
  * probe: L2 logistic regression on the final-token residual stream, per layer,
    5-fold GroupKFold by figure (no figure in both train and test)
  * control: same probe trained on within-fold shuffled labels (selectivity)
  * behaviour: zero-shot logit(Yes) - logit(No); accuracy at 0 and AUC
  * baselines (condition-independent text, computed once):
      tfidf    - logistic regression on word n-grams of description + question
      shortcut - gradient-boosted trees on symbolic surface features
                 (relation type, how each queried point was constructed,
                  co-mention of queried points in the same sentence)

Usage:
  python scripts/probe.py --data data/v1 --feats feats/qwen35_9b --cond IT T I --out results/qwen35_9b
"""
from __future__ import annotations

import argparse
import json
import os
import re

import numpy as np
import pandas as pd
import torch
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold

ORIGINS = ["triangle", "midpoint", "foot", "circumcenter", "orthocenter", "reflect_point",
           "reflect_line", "parallelogram", "intersect", "parallel_meet", "circle_second"]
RELS = ["col", "perp", "par", "eqlen", "cyc"]


def load_jsonl(p):
    with open(p) as f:
        return [json.loads(l) for l in f]


def subgroup(it):
    if it["status"] == "derived":
        return "derived_alias" if it["alias"] else "derived_deep"
    if it["status"] == "false":
        return f"false_{it['neg_kind']}"
    return it["status"]


def qpoints(it):
    return sorted(set(re.findall(r"\b([A-Z])\b", it["question"])))


def shortcut_features(items, figs):
    rows = []
    for it in items:
        f = figs[it["fig_id"]]
        pts = qpoints(it)
        sents = f["sentences"][1:]
        co = [sum(bool(re.search(rf"\b{p}\b|{p}(?=[A-Z])|(?<=[A-Z]){p}", s)) for p in pts) for s in sents]
        r = {f"rel_{k}": int(it["rel"] == k) for k in RELS}
        for o in ORIGINS:
            r[f"orig_{o}"] = sum(f["origin"][p] == o for p in pts)
        r["max_comention"] = max(co) if co else 0
        r["n_sent_ge2"] = sum(c >= 2 for c in co)
        r["all_in_one_sent"] = int(any(c == len(pts) for c in co))
        r["n_points_fig"] = len(f["points"])
        r["n_qpoints"] = len(pts)
        rows.append(r)
    return pd.DataFrame(rows).values.astype(np.float32)


def torch_logreg(Xtr, ytr, Xte, wd=1e-2, iters=200, device="cuda"):
    Xtr = torch.as_tensor(Xtr, device=device, dtype=torch.float32)
    Xte = torch.as_tensor(Xte, device=device, dtype=torch.float32)
    mu, sd = Xtr.mean(0, keepdim=True), Xtr.std(0, keepdim=True) + 1e-4
    Xtr, Xte = (Xtr - mu) / sd, (Xte - mu) / sd
    y = torch.as_tensor(ytr, device=device, dtype=torch.float32)
    w = torch.zeros(Xtr.shape[1], device=device, requires_grad=True)
    b = torch.zeros(1, device=device, requires_grad=True)
    opt = torch.optim.LBFGS([w, b], lr=1, max_iter=iters, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        loss = torch.nn.functional.binary_cross_entropy_with_logits(Xtr @ w + b, y) + wd * (w @ w) / 2
        loss.backward()
        return loss

    opt.step(closure)
    with torch.no_grad():
        return (Xte @ w + b).cpu().numpy(), w.detach().cpu().numpy() / sd.squeeze(0).cpu().numpy()


def cv_scores(fit_predict, X, y, groups, n_splits=5):
    s = np.zeros(len(y), dtype=np.float64)
    for tr, te in GroupKFold(n_splits).split(X, y, groups):
        s[te] = fit_predict(tr, te)
    return s


def metrics(score, y, sub, rel, thr=0.0):
    pred = (score > thr).astype(int)
    out = {"acc": float((pred == y).mean()), "auc": float(roc_auc_score(y, score))}
    for g in np.unique(sub):
        m = sub == g
        out[f"acc_{g}"] = float((pred[m] == y[m]).mean())
    for r in np.unique(rel):
        m = rel == r
        out[f"acc_rel_{r}"] = float((pred[m] == y[m]).mean())
        if len(np.unique(y[m])) == 2:
            out[f"auc_rel_{r}"] = float(roc_auc_score(y[m], score[m]))
    # derived-vs-false AUC: can the score separate unstated truths from falsehoods?
    m = np.isin(sub, ["derived_deep", "false_near", "false_random"])
    if m.sum() and len(np.unique(y[m])) == 2:
        out["auc_deep_vs_false"] = float(roc_auc_score(y[m], score[m]))
    return out


def cv_threshold_acc(score, y, groups, n_splits=5):
    """Accuracy when the decision threshold is fit on training folds (removes yes/no bias)."""
    pred = np.zeros(len(y), dtype=int)
    for tr, te in GroupKFold(n_splits).split(score, y, groups):
        cand = np.unique(np.quantile(score[tr], np.linspace(0.01, 0.99, 99)))
        accs = [((score[tr] > c).astype(int) == y[tr]).mean() for c in cand]
        pred[te] = (score[te] > cand[int(np.argmax(accs))]).astype(int)
    return float((pred == y).mean())


def behaviour_metrics(lg, y, sub, rel, groups):
    beh = lg[:, 0] - lg[:, 1]
    bm = metrics(beh, y, sub, rel)
    bm["acc_calibrated"] = cv_threshold_acc(beh, y, groups)
    bm["yes_no_mass"] = float(lg[:, 2].mean())
    bm["top_is_yes_no"] = float(lg[:, 3].mean())
    bm["frac_yes"] = float((beh > 0).mean())
    return bm


def generation_metrics(path):
    rows = [json.loads(l) for l in open(path)]
    df = pd.DataFrame(rows)
    parsed = df[df["answer"].notna()]
    out = {"n": len(df), "parse_rate": float(len(parsed) / max(1, len(df))),
           "truncated": float(df["truncated"].mean()), "mean_tokens": float(df["n_tokens"].mean()),
           "acc_parsed": float(parsed["correct"].mean()) if len(parsed) else float("nan"),
           # unparsed counted wrong
           "acc_strict": float(df["correct"].fillna(0).mean())}
    df["sub"] = [subgroup(r) for r in rows]
    for g, d in df.groupby("sub"):
        out[f"acc_{g}"] = float(d["correct"].fillna(0).mean())
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--feats", required=True)
    ap.add_argument("--cond", nargs="+", default=["IT", "T", "I"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--wd", type=float, default=1e-2)
    ap.add_argument("--layer-stride", type=int, default=1)
    ap.add_argument("--no-control", action="store_true")
    ap.add_argument("--prefill-feats", default=None, help='extract.py --logits-only run with --prefill "The answer is"')
    ap.add_argument("--gen-dir", default=None, help="generate.py output dir")
    args = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    os.makedirs(args.out, exist_ok=True)

    figs = {f["fig_id"]: f for f in load_jsonl(os.path.join(args.data, "figures.jsonl"))}
    items_all = load_jsonl(os.path.join(args.data, "items.jsonl"))
    summary = {}

    for cond in args.cond:
        cdir = os.path.join(args.feats, cond)
        done = np.load(os.path.join(cdir, "done.npy"))
        keep = np.nonzero(done)[0]
        items = [items_all[i] for i in keep]
        y = np.array([it["label"] for it in items])
        groups = np.array([it["fig_id"] for it in items])
        sub = np.array([subgroup(it) for it in items])
        rel = np.array([it["rel"] for it in items])
        print(f"== {cond}: {len(items)} items, base rate {y.mean():.3f}", flush=True)

        # ---- baselines (computed on the same items / folds)
        if "baselines" not in summary:
            texts = [(figs[it["fig_id"]]["description"] + " || " + it["question"]) for it in items]
            Xs = shortcut_features(items, figs)
            tf = TfidfVectorizer(ngram_range=(1, 2), min_df=2, token_pattern=r"(?u)\b\w+\b|[A-Z]")

            def tfidf_fp(tr, te):
                v = tf.fit(np.array(texts, dtype=object)[tr])
                clf = LogisticRegression(C=1.0, max_iter=2000)
                clf.fit(v.transform(np.array(texts, dtype=object)[tr]), y[tr])
                return clf.decision_function(v.transform(np.array(texts, dtype=object)[te]))

            def short_fp(tr, te):
                clf = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05)
                clf.fit(Xs[tr], y[tr])
                p = clf.predict_proba(Xs[te])[:, 1]
                return np.log(p + 1e-9) - np.log(1 - p + 1e-9)

            summary["baselines"] = {
                "majority": float(max(y.mean(), 1 - y.mean())),
                "tfidf": metrics(cv_scores(tfidf_fp, texts, y, groups), y, sub, rel),
                "shortcut": metrics(cv_scores(short_fp, Xs, y, groups), y, sub, rel),
            }
            print("baselines:", json.dumps({k: (v["acc"] if isinstance(v, dict) else v)
                                            for k, v in summary["baselines"].items()}), flush=True)

        # ---- behaviour
        lg = np.load(os.path.join(cdir, "logits.npy"))[keep]
        bm = behaviour_metrics(lg, y, sub, rel, groups)
        extra = {}
        if args.prefill_feats and os.path.exists(os.path.join(args.prefill_feats, cond, "done.npy")):
            pd_done = np.load(os.path.join(args.prefill_feats, cond, "done.npy"))
            if pd_done[keep].all():
                plg = np.load(os.path.join(args.prefill_feats, cond, "logits.npy"))[keep]
                extra["behaviour_prefill"] = behaviour_metrics(plg, y, sub, rel, groups)
        if args.gen_dir and os.path.exists(os.path.join(args.gen_dir, f"gen_{cond}.jsonl")):
            extra["behaviour_generate"] = generation_metrics(os.path.join(args.gen_dir, f"gen_{cond}.jsonl"))

        # ---- probes per layer
        feats = np.load(os.path.join(cdir, "last.npy"), mmap_mode="r")
        L = feats.shape[1]
        rows = []
        rng = np.random.default_rng(0)
        for l in range(0, L, args.layer_stride):
            X = np.asarray(feats[keep, l, :], dtype=np.float32)

            def probe_fp(tr, te, yy=y):
                return torch_logreg(X[tr], yy[tr], X[te], wd=args.wd, device=dev)[0]

            s = cv_scores(probe_fp, X, y, groups)
            row = {"layer": l, **metrics(s, y, sub, rel)}
            if not args.no_control:
                y_sh = rng.permutation(y)
                sc = cv_scores(lambda tr, te: torch_logreg(X[tr], y_sh[tr], X[te], wd=args.wd, device=dev)[0],
                               X, y_sh, groups)
                row["control_acc"] = float(((sc > 0).astype(int) == y_sh).mean())
                row["selectivity"] = row["acc"] - row["control_acc"]
            rows.append(row)
            print(f"[{cond}] layer {l:2d} acc {row['acc']:.3f} auc {row['auc']:.3f} "
                  f"deep {row.get('acc_derived_deep', float('nan')):.3f} "
                  f"ctrl {row.get('control_acc', float('nan')):.3f}", flush=True)
        df = pd.DataFrame(rows)
        df.to_csv(os.path.join(args.out, f"{cond}_layers.csv"), index=False)
        best = df.loc[df["acc"].idxmax()].to_dict()
        summary[cond] = {"n": len(items), "behaviour": bm, **extra, "best_layer": best}
        for k, v in extra.items():
            print(f"[{cond}] {k}: " + json.dumps({kk: round(vv, 3) for kk, vv in v.items()
                                                    if isinstance(vv, float) and not kk.startswith(("acc_rel", "auc_rel"))}), flush=True)
        print(f"[{cond}] behaviour acc {bm['acc']:.3f} (calibrated {bm['acc_calibrated']:.3f}) auc {bm['auc']:.3f} | best probe "
              f"L{int(best['layer'])} acc {best['acc']:.3f} auc {best['auc']:.3f}", flush=True)

    json.dump(summary, open(os.path.join(args.out, "summary.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
