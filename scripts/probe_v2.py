"""Probes for relative vs absolute geometric understanding (dataset v2).

P1 grounding   : name token of point P (cond IT) -> P's image (x, y)          [absolute]
P2 latent frame: name token -> canonical coords (A=(0,0), B=(1,0), C up)      [relative]
     both also from cond T (text only; control) and from the image patch (upper bound);
     R2 pooled and R2_within = how well the *change* between the two renders of the same
     text is predicted (T is <= 0 by construction: identical input).
P3 distances   : structural probe ||M(h_P - h_Q)|| ~ |PQ| (canonical units)
P4/P5 questions: logistic probe on final-token states, by class
     rel_fixed (text decides) / rel_diag (picture decides, flips within pair) / abs (image frame),
     vs the model's own first-token and forced-answer ("The answer is") Yes/No.
All CV is GroupKFold by program (both renders of a program are in the same fold).
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold

sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from geovlm.scene import POINT_ORDER  # noqa: E402
from probe import cv_threshold_acc, torch_logreg  # noqa: E402

DEV = "cuda" if torch.cuda.is_available() else "cpu"
ORIGINS = ["triangle", "midpoint", "foot", "circumcenter", "orthocenter", "reflect_point",
           "reflect_line", "parallelogram", "intersect", "parallel_meet", "circle_second"]
LAMBDAS = [1e-1, 1e0, 1e1, 1e2, 1e3, 1e4]


def load_jsonl(p):
    with open(p) as f:
        return [json.loads(l) for l in f]


# ------------------------------------------------------------------ ridge with inner lambda selection
def _ridge_fit(X, Y, lam):
    mu, sd = X.mean(0, keepdim=True), X.std(0, keepdim=True) + 1e-4
    Xs = (X - mu) / sd
    ym = Y.mean(0, keepdim=True)
    A = Xs.T @ Xs + lam * torch.eye(Xs.shape[1], device=X.device)
    W = torch.linalg.solve(A, Xs.T @ (Y - ym))
    return lambda Z: ((Z - mu) / sd) @ W + ym


def ridge_cv_predict(X, Y, groups, n_splits=5, seed=0):
    X = torch.as_tensor(X, dtype=torch.float32, device=DEV)
    Y = torch.as_tensor(Y, dtype=torch.float32, device=DEV)
    pred = torch.zeros_like(Y)
    for tr, te in GroupKFold(n_splits).split(np.zeros(len(groups)), groups=groups):
        # inner split by group for lambda
        g = np.unique(groups[tr])
        rng = np.random.default_rng(seed)
        val_g = set(rng.choice(g, size=max(1, len(g) // 5), replace=False).tolist())
        m = np.array([gg in val_g for gg in groups[tr]])
        itr, iva = tr[~m], tr[m]
        best, best_lam = -1e9, LAMBDAS[0]
        for lam in LAMBDAS:
            f = _ridge_fit(X[itr], Y[itr], lam)
            r = -((f(X[iva]) - Y[iva]) ** 2).mean().item()
            if r > best:
                best, best_lam = r, lam
        pred[te] = _ridge_fit(X[tr], Y[tr], best_lam)(X[te])
    return pred.cpu().numpy()


def r2(pred, y):
    ss = ((y - y.mean(0)) ** 2).sum(0)
    return float(np.mean(1 - ((pred - y) ** 2).sum(0) / ss))


def within_pair_r2(pred, y, prog, r, key):
    """R2 of predicted vs true change between render 0 and 1 of the same program/point."""
    df = pd.DataFrame({"prog": prog, "r": r, "key": key, "i": np.arange(len(prog))})
    piv = df.pivot_table(index=["prog", "key"], columns="r", values="i").dropna().astype(int)
    i0, i1 = piv[0].values, piv[1].values
    dy, dp = y[i1] - y[i0], pred[i1] - pred[i0]
    return r2(dp, dy), float(np.mean([np.corrcoef(dp[:, j], dy[:, j])[0, 1] if dp[:, j].std() > 1e-9 else 0.0
                                      for j in range(y.shape[1])]))


# ------------------------------------------------------------------ structural distance probe
def distance_probe(H, pts, groups, rid, k=32, steps=1500, n_splits=5):
    """H: [R, Pmax, D] for one layer; pts: [R, Pmax, 2] point coords in the IMAGE frame (one consistent
    unit across renders; within a render the distance ordering equals the canonical one, since the
    two frames differ by a similarity). Returns mean per-render Spearman + within-pair change corr."""
    from scipy.stats import spearmanr
    Rn, Pm, D = H.shape
    pairs = [(i, j) for i in range(Pm) for j in range(i + 1, Pm)]
    I = torch.tensor([p[0] for p in pairs]); J = torch.tensor([p[1] for p in pairs])
    Ht = torch.as_tensor(H, dtype=torch.float32, device=DEV)
    mu = Ht.reshape(-1, D)[torch.as_tensor(~np.isnan(pts[..., 0]).reshape(-1), device=DEV)].mean(0)
    sd = Ht.reshape(-1, D).std(0) + 1e-4
    Ht = (Ht - mu) / sd
    P = torch.as_tensor(np.nan_to_num(pts), dtype=torch.float32, device=DEV)
    valid = torch.as_tensor(~np.isnan(pts[..., 0]), device=DEV)
    dtrue = (P[:, I] - P[:, J]).norm(dim=-1)  # [R, npairs]
    vmask = valid[:, I] & valid[:, J]
    pred = torch.zeros_like(dtrue)
    for tr, te in GroupKFold(n_splits).split(np.zeros(Rn), groups=groups):
        torch.manual_seed(0)
        M = torch.nn.Parameter(torch.randn(D, k, device=DEV) / D ** 0.5)
        opt = torch.optim.Adam([M], lr=3e-3)
        trt = torch.as_tensor(tr, device=DEV)
        for _ in range(steps):
            Z = Ht[trt] @ M
            d = (Z[:, I] - Z[:, J]).norm(dim=-1)
            loss = ((d - dtrue[trt]).abs() * vmask[trt]).sum() / vmask[trt].sum()
            opt.zero_grad(); loss.backward(); opt.step()
        with torch.no_grad():
            Z = Ht[torch.as_tensor(te, device=DEV)] @ M
            pred[te] = (Z[:, I] - Z[:, J]).norm(dim=-1)
    pred, dtrue, vmask = pred.cpu().numpy(), dtrue.cpu().numpy(), vmask.cpu().numpy()
    rho = [spearmanr(pred[i][vmask[i]], dtrue[i][vmask[i]]).correlation for i in range(Rn) if vmask[i].sum() > 3]
    # within pair: renders 2p and 2p+1 share the program; compare changes in pairwise distances
    wp = []
    for a in range(0, Rn - 1, 2):
        m = vmask[a] & vmask[a + 1]
        dp, dt = pred[a + 1][m] - pred[a][m], dtrue[a + 1][m] - dtrue[a][m]
        if m.sum() > 3 and dp.std() > 1e-9:
            wp.append(np.corrcoef(dp, dt)[0, 1])
    return float(np.nanmean(rho)), float(np.nanmean(wp)) if wp else 0.0


# ------------------------------------------------------------------ composition control
def mlp_cv(X, y, groups, n_splits=5, hidden=256, epochs=300, wd=1e-3, seed=0):
    """Small MLP with GroupKFold; returns out-of-fold logits."""
    X = torch.as_tensor(X, dtype=torch.float32, device=DEV)
    yt = torch.as_tensor(y, dtype=torch.float32, device=DEV)
    s = np.zeros(len(y))
    for tr, te in GroupKFold(n_splits).split(np.zeros(len(y)), groups=groups):
        torch.manual_seed(seed)
        tr_t, te_t = torch.as_tensor(tr, device=DEV), torch.as_tensor(te, device=DEV)
        mu, sd = X[tr_t].mean(0), X[tr_t].std(0) + 1e-4
        net = torch.nn.Sequential(torch.nn.Linear(X.shape[1], hidden), torch.nn.GELU(),
                                  torch.nn.Linear(hidden, hidden), torch.nn.GELU(),
                                  torch.nn.Linear(hidden, 1)).to(DEV)
        opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=wd)
        Xtr = (X[tr_t] - mu) / sd
        for _ in range(epochs):
            for idx in torch.randperm(len(tr), device=DEV).split(1024):
                loss = torch.nn.functional.binary_cross_entropy_with_logits(net(Xtr[idx]).squeeze(-1), yt[tr_t][idx])
                opt.zero_grad(); loss.backward(); opt.step()
        with torch.no_grad():
            s[te] = net((X[te_t] - mu) / sd).squeeze(-1).cpu().numpy()
    return s


def item_points(it):
    a = it["args"]
    return [a[0], a[1]] if it["ftype"] in ("left", "above") else list(a)


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--feats", required=True)
    ap.add_argument("--prefill-feats", default=None)
    ap.add_argument("--out", required=True)
    ap.add_argument("--parts", nargs="+", default=["points", "dist", "query"])
    ap.add_argument("--wd", type=float, default=1e-2)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    renders = load_jsonl(os.path.join(args.data, "renders.jsonl"))
    items = load_jsonl(os.path.join(args.data, "items.jsonl"))
    meta = json.load(open(os.path.join(args.feats, "meta.json")))
    layers = meta["layers"]
    summary = {"layers": layers}

    # rows = (render, point)
    rows = [(r["render_id"], lab) for r in renders for lab in r["labels"]]
    rid = np.array([a for a, _ in rows]); lab = np.array([b for _, b in rows])
    kidx = np.array([POINT_ORDER.index(b) for b in lab])
    Rd = {r["render_id"]: r for r in renders}
    prog = np.array([Rd[a]["prog_id"] for a in rid]); rr = np.array([Rd[a]["r"] for a in rid])
    img = np.array([Rd[a]["points"][b] for a, b in rows])
    can = np.array([Rd[a]["points_can"][b] for a, b in rows])
    fixed = np.array([Rd[a]["can_fixed"][b] for a, b in rows])
    origin = np.array([Rd[a]["origin"][b] for a, b in rows])
    key = np.array([f"{b}" for b in lab])

    sources = {}
    for name, fn in (("names_IT", "names_IT.npy"), ("names_T", "names_T.npy"), ("patch", "patch.npy")):
        p = os.path.join(args.feats, fn)
        if os.path.exists(p):
            sources[name] = np.load(p, mmap_mode="r")

    if "points" in args.parts:
        recs = []
        base = np.concatenate([np.eye(len(POINT_ORDER))[kidx], np.array([[o == x for x in ORIGINS] for o in origin], float)], 1)
        nonAB = ~np.isin(lab, ["A", "B"])
        for tname, Y, sel in (("img", img, np.ones(len(rows), bool)), ("can", can, nonAB)):
            pb = ridge_cv_predict(base[sel], Y[sel], prog[sel])
            w = within_pair_r2(pb, Y[sel], prog[sel], rr[sel], key[sel])
            recs.append({"target": tname, "source": "baseline_label+origin", "layer": -1, "r2": r2(pb, Y[sel]),
                         "r2_within": w[0], "corr_within": w[1]})
            for sname, F in sources.items():
                for li, l in enumerate(layers):
                    X = np.asarray(F[rid[sel], kidx[sel], li, :], dtype=np.float32)
                    pr = ridge_cv_predict(X, Y[sel], prog[sel])
                    w = within_pair_r2(pr, Y[sel], prog[sel], rr[sel], key[sel])
                    rec = {"target": tname, "source": sname, "layer": l, "r2": r2(pr, Y[sel]),
                           "r2_within": w[0], "corr_within": w[1]}
                    if tname == "can":  # split by whether the position is fixed by the text
                        for fx in (True, False):  # text-fixed positions have ~0 variance: use RMSE
                            m = fixed[sel] == fx
                            if m.sum() > 20:
                                rec[f"rmse_textfixed_{fx}"] = float(np.sqrt(((pr[m] - Y[sel][m]) ** 2).sum(1).mean()))
                    recs.append(rec)
                    print(f"[P1/P2 {tname}] {sname:9s} L{l:2d} r2 {rec['r2']:.3f} within {w[0]:.3f} (corr {w[1]:.3f})", flush=True)
        df = pd.DataFrame(recs)
        df.to_csv(os.path.join(args.out, "points.csv"), index=False)
        summary["points"] = {f"{t}/{s}": df[(df.target == t) & (df.source == s)].sort_values("r2").iloc[-1].to_dict()
                             for t in df.target.unique() for s in df.source.unique()}

    if "dist" in args.parts:
        Rn = max(Rd) + 1
        Pm = max(len(r["labels"]) for r in renders)
        pts = np.full((Rn, Pm, 2), np.nan)
        for r in renders:
            for b, v in r["points"].items():
                pts[r["render_id"], POINT_ORDER.index(b)] = v
        groups = np.array([Rd[i]["prog_id"] for i in range(Rn)])
        recs = []
        for sname, F in sources.items():
            for li, l in enumerate(layers):
                if li % 2:  # every other kept layer
                    continue
                H = np.nan_to_num(np.asarray(F[:, :, li, :], dtype=np.float32))
                rho, wp = distance_probe(H, pts, groups, np.arange(Rn))
                recs.append({"source": sname, "layer": l, "spearman": rho, "within_corr": wp})
                print(f"[P3 dist] {sname:9s} L{l:2d} spearman {rho:.3f} within {wp:.3f}", flush=True)
        df = pd.DataFrame(recs)
        df.to_csv(os.path.join(args.out, "distance.csv"), index=False)
        summary["dist"] = {s: df[df.source == s].sort_values("spearman").iloc[-1].to_dict() for s in df.source.unique()}

    if "query" in args.parts:
        y = np.array([it["label"] for it in items])
        cls = np.array([it["cls"] for it in items])
        ftype = np.array([it["ftype"] for it in items])
        groups = np.array([it["prog_id"] for it in items])
        ipair = pd.DataFrame({"prog": groups, "q": [json.dumps([it["ftype"], it["args"]]) for it in items],
                              "r": [it["r"] for it in items], "i": np.arange(len(items))})

        def by_class(score, thr=0.0):
            pred = (score > thr).astype(int)
            out = {"acc": float((pred == y).mean())}
            for c in np.unique(cls):
                m = cls == c
                out[f"acc_{c}"] = float((pred[m] == y[m]).mean())
                if len(np.unique(y[m])) == 2:
                    out[f"auc_{c}"] = float(roc_auc_score(y[m], score[m]))
            # pair accuracy for flipping facts: both renders right
            piv = ipair.pivot_table(index=["prog", "q"], columns="r", values="i").dropna().astype(int)
            ok = (pred == y)
            for c in ("rel_diag", "abs"):
                m = cls[piv[0].values] == c
                out[f"pairacc_{c}"] = float((ok[piv[0].values[m]] & ok[piv[1].values[m]]).mean())
            return out

        recs = []
        for cond in ("IT", "T", "I"):
            cdir = os.path.join(args.feats, cond)
            if not os.path.exists(os.path.join(cdir, "last.npy")):
                continue
            F = np.load(os.path.join(cdir, "last.npy"), mmap_mode="r")
            lg = np.load(os.path.join(cdir, "logits.npy"))
            beh = lg[:, 0] - lg[:, 1]
            recs.append({"cond": cond, "readout": "first_token", "layer": -1, **by_class(beh),
                         "acc_calibrated": cv_threshold_acc(beh, y, groups)})
            if args.prefill_feats and os.path.exists(os.path.join(args.prefill_feats, cond, "logits.npy")):
                pl = np.load(os.path.join(args.prefill_feats, cond, "logits.npy"))
                pb = pl[:, 0] - pl[:, 1]
                recs.append({"cond": cond, "readout": "prefill", "layer": -1, **by_class(pb),
                             "acc_calibrated": cv_threshold_acc(pb, y, groups)})
            for li, l in enumerate(layers):
                X = np.asarray(F[:, li, :], dtype=np.float32)
                s = np.zeros(len(y))
                for tr, te in GroupKFold(5).split(X, y, groups):
                    s[te] = torch_logreg(X[tr], y[tr], X[te], wd=args.wd, device=DEV)[0]
                rec = {"cond": cond, "readout": "probe", "layer": l, **by_class(s)}
                recs.append(rec)
                print(f"[P4/P5 {cond}] L{l:2d} acc {rec['acc']:.3f} fixed {rec.get('acc_rel_fixed', 0):.3f} "
                      f"diag {rec.get('acc_rel_diag', 0):.3f} abs {rec.get('acc_abs', 0):.3f} "
                      f"pair(diag) {rec.get('pairacc_rel_diag', 0):.3f}", flush=True)
            for r in recs[-(len(layers) + 2):]:
                if r["readout"] != "probe":
                    print(f"[P4/P5 {cond}] {r['readout']:11s} acc {r['acc']:.3f} fixed {r.get('acc_rel_fixed', 0):.3f} "
                          f"diag {r.get('acc_rel_diag', 0):.3f} abs {r.get('acc_abs', 0):.3f} "
                          f"calibrated {r['acc_calibrated']:.3f}", flush=True)
        df = pd.DataFrame(recs)
        df.to_csv(os.path.join(args.out, "query.csv"), index=False)
        summary["query"] = {}
        for c in df.cond.unique():
            d = df[(df.cond == c) & (df.readout == "probe")]
            summary["query"][c] = {"probe_best": d.sort_values("acc").iloc[-1].to_dict(),
                                   **{rd: df[(df.cond == c) & (df.readout == rd)].iloc[0].to_dict()
                                      for rd in ("first_token", "prefill") if ((df.cond == c) & (df.readout == rd)).any()}}

    if "compose" in args.parts:
        # Is the relation *computable* from what the model encodes about each point?
        # MLP on image-patch states of the 2-4 queried points (role-ordered, zero-padded),
        # vs the same MLP on the true image coordinates (ceiling).
        y = np.array([it["label"] for it in items])
        cls = np.array([it["cls"] for it in items])
        groups = np.array([it["prog_id"] for it in items])
        slots = 4
        coords = np.zeros((len(items), slots * 3), np.float32)
        for n, it in enumerate(items):
            for j, p_ in enumerate(item_points(it)):
                coords[n, 3 * j: 3 * j + 2] = Rd[it["render_id"]]["points"][p_]
                coords[n, 3 * j + 2] = 1
        # one-hot of question type so one MLP serves all classes
        types = sorted({it["ftype"] for it in items})
        onehot = np.array([[it["ftype"] == t for t in types] for it in items], np.float32)
        recs = []

        def report(name, sc, layer=-1):
            pred = (sc > 0).astype(int)
            rec = {"source": name, "layer": layer, "acc": float((pred == y).mean())}
            for c in np.unique(cls):
                m = cls == c
                rec[f"acc_{c}"] = float((pred[m] == y[m]).mean())
            recs.append(rec)
            print(f"[compose] {name:14s} L{layer:3d} acc {rec['acc']:.3f} fixed {rec.get('acc_rel_fixed', 0):.3f} "
                  f"diag {rec.get('acc_rel_diag', 0):.3f} abs {rec.get('acc_abs', 0):.3f}", flush=True)

        report("true_coords", mlp_cv(np.concatenate([coords, onehot], 1), y, groups))
        # two-stage: linearly decode each point's (x, y) from the model's states (cross-fitted by
        # program, as in P1), then ask the same MLP to compute the relation from decoded positions
        prow = {(a, b): n for n, (a, b) in enumerate(rows)}
        for sname in ("patch", "names_IT"):
            if sname not in sources:
                continue
            F = sources[sname]
            for li, l in enumerate(layers):
                if l not in (0, 4, 8, 16, 24, 32):
                    continue
                X = np.asarray(F[rid, kidx, li, :], dtype=np.float32)
                dec = ridge_cv_predict(X, img, prog)  # [rows, 2] out-of-fold decoded positions
                C = np.zeros_like(coords)
                for n, it in enumerate(items):
                    for j, p_ in enumerate(item_points(it)):
                        C[n, 3 * j: 3 * j + 2] = dec[prow[(it["render_id"], p_)]]
                        C[n, 3 * j + 2] = 1
                report(f"decoded_{sname}", mlp_cv(np.concatenate([C, onehot], 1), y, groups), l)
        pd.DataFrame(recs).to_csv(os.path.join(args.out, "compose.csv"), index=False)
        summary["compose"] = recs

    json.dump(summary, open(os.path.join(args.out, "summary.json"), "w"), indent=1, default=float)


if __name__ == "__main__":
    main()
