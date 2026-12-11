"""Feature extraction for dataset v2 (point-level geometry probes).

--mode scene : one pass per render with the description only (no question).
    names_<cond>.npy  [R, Pmax, Ls, D]  state at each label's token in the closing list
                                         "The labelled points are A, B, ..." (cond IT, T)
    patch.npy         [R, Pmax, Ls, D]  image token under each point (IT pass; the image
                                         precedes all text so this is shared with cond I)
    mask.npy          [R, Pmax]
--mode query : one pass per item (description + question), like extract.py
    <cond>/last.npy [N, Ls, D], <cond>/logits.npy [N, 4], <cond>/done.npy
    with --logits-only --prefill "The answer is" for the forced-answer readout.
Ls = layers kept (--layer-stride, default 2 -> 0,2,...,32).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np
import torch
from PIL import Image
from transformers import AutoConfig, AutoModelForImageTextToText, AutoProcessor

sys.path.insert(0, os.path.dirname(__file__))
from extract import IMG_ONLY_DESC, POINT_ORDER, PROMPT, open_mm, yes_no_ids  # noqa: E402


def load_jsonl(p):
    with open(p) as f:
        return [json.loads(l) for l in f]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--mode", choices=["scene", "query"], required=True)
    ap.add_argument("--cond", nargs="+", default=None)
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--layer-stride", type=int, default=2)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--device-map", default="cuda")
    ap.add_argument("--prefill", default="")
    ap.add_argument("--logits-only", action="store_true")
    ap.add_argument("--random-init", action="store_true")
    ap.add_argument("--print-prompt", action="store_true")
    args = ap.parse_args()

    renders = load_jsonl(os.path.join(args.data, "renders.jsonl"))
    items = load_jsonl(os.path.join(args.data, "items.jsonl"))
    if args.limit:
        if args.mode == "scene":
            renders = renders[: args.limit]
        else:
            items = items[: args.limit]
    R = {r["render_id"]: r for r in load_jsonl(os.path.join(args.data, "renders.jsonl"))}

    proc = AutoProcessor.from_pretrained(args.model)
    proc.tokenizer.padding_side = "left"
    tok = proc.tokenizer
    torch.manual_seed(0)
    if args.random_init:
        cfg = AutoConfig.from_pretrained(args.model)
        with torch.device("cuda"):
            model = AutoModelForImageTextToText.from_config(cfg, dtype=torch.bfloat16)
    else:
        model = AutoModelForImageTextToText.from_pretrained(
            args.model, dtype=torch.bfloat16, device_map=args.device_map, use_kernels=False)
    model.eval()
    n_layers = model.config.text_config.num_hidden_layers
    layers = list(range(0, n_layers + 1, args.layer_stride))
    if layers[-1] != n_layers:
        layers.append(n_layers)
    img_tok = model.config.image_token_id
    merge = model.config.vision_config.spatial_merge_size
    os.makedirs(args.out, exist_ok=True)
    json.dump({**vars(args), "layers": layers}, open(os.path.join(args.out, f"args_{args.mode}.json"), "w"), indent=1)
    dev0 = next(model.parameters()).device

    def image(r):
        return Image.open(os.path.join(args.data, r["image"])).convert("RGB")

    def run(texts, images, want_hidden):
        kw = dict(text=texts, return_tensors="pt", padding=True)
        if images:
            kw["images"] = images
        enc = proc(**kw).to(dev0)
        with torch.no_grad():
            out = model(**enc, output_hidden_states=want_hidden, use_cache=False, logits_to_keep=1)
        return enc, out

    # ------------------------------------------------------------------ scene
    if args.mode == "scene":
        conds = args.cond or ["IT", "T"]
        Rn = max(r["render_id"] for r in renders) + 1
        Pmax = max(len(r["labels"]) for r in renders)
        D = model.config.text_config.hidden_size
        mask = open_mm(os.path.join(args.out, "mask.npy"), (Rn, Pmax), np.bool_)
        for r in renders:
            for lab in r["labels"]:
                mask[r["render_id"], POINT_ORDER.index(lab)] = True
        mask.flush()
        json.dump({"order": POINT_ORDER, "layers": layers}, open(os.path.join(args.out, "meta.json"), "w"))
        for cond in conds:
            names = open_mm(os.path.join(args.out, f"names_{cond}.npy"), (Rn, Pmax, len(layers), D), np.float16)
            done = open_mm(os.path.join(args.out, f"names_{cond}_done.npy"), (Rn,), np.bool_)
            patch = None
            if cond == "IT":
                patch = open_mm(os.path.join(args.out, "patch.npy"), (Rn, Pmax, len(layers), D), np.float16)
            # T inputs are identical for the two renders of a program: run r=0, copy to r=1
            todo = [r for r in renders if not done[r["render_id"]] and not (cond == "T" and r["r"] == 1)]
            print(f"[scene {cond}] {len(todo)} renders", flush=True)
            t0 = time.time()
            for b in range(0, len(todo), args.bs):
                batch = todo[b: b + args.bs]
                msgs = [[{"role": "user", "content": ([{"type": "image"}] if cond == "IT" else []) +
                          [{"type": "text", "text": r["description"]}]}] for r in batch]
                texts = [proc.apply_chat_template(m, tokenize=False, add_generation_prompt=False) for m in msgs]
                if args.print_prompt and b == 0:
                    print(texts[0], flush=True)
                enc, out = run(texts, [image(r) for r in batch] if cond == "IT" else None, True)
                hs = [out.hidden_states[l] for l in layers]
                ids = enc["input_ids"]
                for bi, r in enumerate(batch):
                    row = ids[bi].tolist()
                    toks = [tok.decode([t]) for t in row]
                    # closing list: last occurrence of " are" followed by the labels
                    start = max(i for i, t in enumerate(toks) if t.strip() == "are")
                    pos = {}
                    for i in range(start + 1, len(toks)):
                        s = toks[i].strip()
                        if s in r["labels"] and s not in pos:
                            pos[s] = i
                    assert set(pos) == set(r["labels"]), (r["render_id"], pos, toks[start:])
                    for lab, i in pos.items():
                        k = POINT_ORDER.index(lab)
                        v = torch.stack([h[bi, i, :].float().cpu() for h in hs]).numpy().astype(np.float16)
                        names[r["render_id"], k] = v
                        if cond == "T":
                            names[r["render_id"] + 1, k] = v  # r=1 has identical text
                    if patch is not None:
                        p = (ids[bi] == img_tok).nonzero().squeeze(-1)
                        _, gh, gw = enc["image_grid_thw"][bi].tolist()
                        H, W = gh // merge, gw // merge
                        assert p.numel() == H * W
                        for lab, (x, y) in r["points"].items():
                            k = POINT_ORDER.index(lab)
                            rr = min(H - 1, max(0, int((1 - y) * H)))
                            cc = min(W - 1, max(0, int(x * W)))
                            q = int(p[rr * W + cc])
                            patch[r["render_id"], k] = torch.stack(
                                [h[bi, q, :].float().cpu() for h in hs]).numpy().astype(np.float16)
                    done[r["render_id"]] = True
                    if cond == "T":
                        done[r["render_id"] + 1] = True
                if (b // args.bs) % 25 == 0:
                    print(f"[scene {cond}] {b + len(batch)}/{len(todo)} {(b + len(batch)) / (time.time() - t0):.1f} r/s",
                          flush=True)
            names.flush(); done.flush()
            if patch is not None:
                patch.flush()
        return

    # ------------------------------------------------------------------ query
    conds = args.cond or ["IT", "T", "I"]
    yes_ids, no_ids = yes_no_ids(tok)
    N = len(items)
    for cond in conds:
        cdir = os.path.join(args.out, cond)
        os.makedirs(cdir, exist_ok=True)
        done = open_mm(os.path.join(cdir, "done.npy"), (N,), np.bool_)
        lg = open_mm(os.path.join(cdir, "logits.npy"), (N, 4), np.float32)
        feats = None
        todo = [i for i in range(N) if not done[i]]
        print(f"[query {cond}] {len(todo)}/{N}", flush=True)
        t0 = time.time()
        for b in range(0, len(todo), args.bs):
            idx = todo[b: b + args.bs]
            its = [items[i] for i in idx]
            msgs = []
            for it in its:
                r = R[it["render_id"]]
                desc = r["description"] if cond in ("IT", "T") else IMG_ONLY_DESC
                content = ([{"type": "image"}] if cond in ("IT", "I") else []) + \
                    [{"type": "text", "text": PROMPT.format(desc=desc, q=it["question"])}]
                msgs.append([{"role": "user", "content": content}])
            texts = [proc.apply_chat_template(m, tokenize=False, add_generation_prompt=True,
                                              enable_thinking=False) + args.prefill for m in msgs]
            if args.print_prompt and b == 0:
                print(texts[0], flush=True)
            imgs = [image(R[it["render_id"]]) for it in its] if cond in ("IT", "I") else None
            enc, out = run(texts, imgs, not args.logits_only)
            if not args.logits_only:
                last = torch.stack([out.hidden_states[l][:, -1, :].float().cpu() for l in layers], 1)
                if feats is None:
                    feats = open_mm(os.path.join(cdir, "last.npy"), (N,) + tuple(last.shape[1:]), np.float16)
                feats[idx] = last.numpy().astype(np.float16)
            logit = out.logits[:, -1, :].float()
            prob = logit.softmax(-1)
            ly = torch.logsumexp(logit[:, yes_ids], -1)
            ln = torch.logsumexp(logit[:, no_ids], -1)
            mass = prob[:, yes_ids].sum(-1) + prob[:, no_ids].sum(-1)
            top = logit.argmax(-1).tolist()
            top_yn = torch.tensor([float(t in yes_ids or t in no_ids) for t in top], device=logit.device)
            lg[idx] = torch.stack([ly, ln, mass, top_yn], -1).cpu().numpy()
            done[idx] = True
            if (b // args.bs) % 50 == 0:
                print(f"[query {cond}] {b + len(idx)}/{len(todo)} {(b + len(idx)) / (time.time() - t0):.1f} it/s",
                      flush=True)
        if feats is not None:
            feats.flush()
        lg.flush(); done.flush()


if __name__ == "__main__":
    main()
