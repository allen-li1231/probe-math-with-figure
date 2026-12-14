"""Extract residual-stream features + zero-shot Yes/No logits from a Qwen3.5 VLM.

Conditions
  IT : image + coordinate-free description + question
  T  : description + question (no image)
  I  : image + question only (no description; facts must come from the diagram)

Outputs in --out/<cond>/
  last.npy     float16 [N, L+1, D]  residual stream at the final prompt token, all layers
  logits.npy   float32 [N, 4]       [logit(Yes-set), logit(No-set), p(Yes)+p(No), argmax-is-yes-or-no]
  done.npy     bool [N]             resume bookkeeping
Plus (once per figure, from the IT pass) --out/points/:
  pts.npy      float16 [F, Pmax, L+1, D]  hidden state at the image token under each labelled point
  pts_mask.npy bool [F, Pmax]

Usage:
  python scripts/extract.py --data data/v1 --model <path> --out feats/qwen35_9b --cond IT T I
"""
from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np
import torch
from PIL import Image
from transformers import AutoConfig, AutoModelForImageTextToText, AutoProcessor

PROMPT = "{desc}\n\nQuestion: {q} Answer with Yes or No."
IMG_ONLY_DESC = "The figure shows a geometric configuration with labelled points."
POINT_ORDER = list("ABCDEFGHJKLMNPRSTUVWXYZ")


def load_jsonl(p):
    with open(p) as f:
        return [json.loads(l) for l in f]


def build_messages(cond, fig, item):
    desc = fig["description"] if cond in ("IT", "T") else IMG_ONLY_DESC
    text = PROMPT.format(desc=desc, q=item["question"])
    content = []
    if cond in ("IT", "I"):
        content.append({"type": "image"})
    content.append({"type": "text", "text": text})
    return [{"role": "user", "content": content}]


def load_processor(model, template_model=None):
    """AutoProcessor with left padding. If TEMPLATE_MODEL (env) or template_model is given, or the
    model ships no chat template (e.g. a base checkpoint), copy the chat template from that model so
    base and instruct runs see byte-identical prompts."""
    proc = AutoProcessor.from_pretrained(model)
    tmpl = template_model or os.environ.get("TEMPLATE_MODEL")
    if tmpl:
        src = AutoProcessor.from_pretrained(tmpl)
        proc.chat_template = src.chat_template
        proc.tokenizer.chat_template = src.tokenizer.chat_template
        print(f"chat template copied from {tmpl}", flush=True)
    elif getattr(proc, "chat_template", None) is None:
        raise ValueError(f"{model} has no chat template; set TEMPLATE_MODEL")
    proc.tokenizer.padding_side = "left"
    return proc


def yes_no_ids(tok):
    def ids(words):
        out = set()
        for w in words:
            t = tok.encode(w, add_special_tokens=False)
            if len(t) >= 1:
                out.add(t[0])
        return sorted(out)

    return ids(["Yes", "yes", " Yes", " yes", "YES"]), ids(["No", "no", " No", " no", "NO"])


def open_mm(path, shape, dtype):
    if os.path.exists(path):
        return np.lib.format.open_memmap(path, mode="r+")
    return np.lib.format.open_memmap(path, mode="w+", dtype=dtype, shape=shape)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--cond", nargs="+", default=["IT", "T", "I"])
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--limit", type=int, default=0, help="only first N items (smoke test)")
    ap.add_argument("--random-init", action="store_true", help="control: same arch, random weights")
    ap.add_argument("--no-points", action="store_true")
    ap.add_argument("--print-prompt", action="store_true")
    ap.add_argument("--device-map", default="cuda", help='"cuda" (one GPU) or "auto" (split across visible GPUs)')
    ap.add_argument("--prefill", default="", help='text appended to the assistant turn, e.g. "The answer is"')
    ap.add_argument("--logits-only", action="store_true", help="store Yes/No logits only (no hidden states)")
    args = ap.parse_args()

    figs = {f["fig_id"]: f for f in load_jsonl(os.path.join(args.data, "figures.jsonl"))}
    items = load_jsonl(os.path.join(args.data, "items.jsonl"))
    if args.limit:
        items = items[: args.limit]
        figs = {k: v for k, v in figs.items() if k <= items[-1]["fig_id"]}
    N = len(items)

    proc = load_processor(args.model)
    torch.manual_seed(0)
    if args.random_init:
        cfg = AutoConfig.from_pretrained(args.model)
        with torch.device("cuda"):
            model = AutoModelForImageTextToText.from_config(cfg, dtype=torch.bfloat16)
    else:
        model = AutoModelForImageTextToText.from_pretrained(
            args.model, dtype=torch.bfloat16, device_map=args.device_map,
            use_kernels=False)  # hub kernels need network; offline jobs use plain torch
    model.eval()
    img_tok = model.config.image_token_id
    yes_ids, no_ids = yes_no_ids(proc.tokenizer)
    print("yes ids", yes_ids, "no ids", no_ids, flush=True)

    def encode(conds_msgs, images):
        texts = [proc.apply_chat_template(m, tokenize=False, add_generation_prompt=True,
                                          enable_thinking=False) + args.prefill for m in conds_msgs]
        kw = dict(text=texts, return_tensors="pt", padding=True)
        if images:
            kw["images"] = images
        return texts, proc(**kw).to("cuda")

    os.makedirs(args.out, exist_ok=True)
    json.dump(vars(args), open(os.path.join(args.out, "args.json"), "w"), indent=1)
    img_cache = {}

    def get_img(fid):
        if fid not in img_cache:
            img_cache[fid] = Image.open(os.path.join(args.data, figs[fid]["image"])).convert("RGB")
            if len(img_cache) > 512:
                img_cache.pop(next(iter(img_cache)))
        return img_cache[fid]

    # ---------------------------------------------------------------- per-figure point tokens
    pts_done_figs = set()
    pts_mm = pmask = None
    if not args.no_points and "IT" in args.cond:
        pdir = os.path.join(args.out, "points")
        os.makedirs(pdir, exist_ok=True)
        F = max(figs) + 1
        Pmax = max(len(f["points"]) for f in figs.values())
        pts_mm = None

    for cond in args.cond:
        cdir = os.path.join(args.out, cond)
        os.makedirs(cdir, exist_ok=True)
        done = open_mm(os.path.join(cdir, "done.npy"), (N,), np.bool_)
        lg = open_mm(os.path.join(cdir, "logits.npy"), (N, 4), np.float32)
        feats = None
        todo = [i for i in range(N) if not done[i]]
        print(f"[{cond}] {len(todo)}/{N} items to do", flush=True)
        t0 = time.time()
        for b0 in range(0, len(todo), args.bs):
            idx = todo[b0: b0 + args.bs]
            msgs = [build_messages(cond, figs[items[i]["fig_id"]], items[i]) for i in idx]
            images = [get_img(items[i]["fig_id"]) for i in idx] if cond in ("IT", "I") else None
            texts, enc = encode(msgs, images)
            if args.print_prompt and b0 == 0:
                print("----- PROMPT -----\n" + texts[0] + "\n------------------", flush=True)
            with torch.no_grad():
                out = model(**enc, output_hidden_states=not args.logits_only, use_cache=False,
                            logits_to_keep=1)
            if not args.logits_only:
                hs = out.hidden_states  # tuple(L+1) of [B, T, D]
                # layers may live on different GPUs with device_map="auto": gather on CPU
                last = torch.stack([h[:, -1, :].float().cpu() for h in hs], dim=1)  # [B, L+1, D]
                if feats is None:
                    feats = open_mm(os.path.join(cdir, "last.npy"), (N,) + tuple(last.shape[1:]), np.float16)
                feats[idx] = last.numpy().astype(np.float16)
            logit = out.logits[:, -1, :].float()
            prob = logit.softmax(-1)
            ly = torch.logsumexp(logit[:, yes_ids], -1)
            ln = torch.logsumexp(logit[:, no_ids], -1)
            mass = prob[:, yes_ids].sum(-1) + prob[:, no_ids].sum(-1)
            top = logit.argmax(-1)
            top_yn = torch.tensor([t in yes_ids or t in no_ids for t in top.tolist()], device=top.device)
            lg[idx] = torch.stack([ly, ln, mass, top_yn.float()], -1).cpu().numpy()

            # image tokens under each labelled point (identical across queries of a figure
            # because the image precedes all text; computed from IT pass only)
            if cond == "IT" and not args.no_points and not args.logits_only:
                ids = enc["input_ids"]
                grid = enc["image_grid_thw"]  # [B, 3] (t, h, w) in patches before merge
                merge = model.config.vision_config.spatial_merge_size
                for bi, i in enumerate(idx):
                    fid = items[i]["fig_id"]
                    if fid in pts_done_figs:
                        continue
                    pos = (ids[bi] == img_tok).nonzero().squeeze(-1)
                    _, gh, gw = grid[bi].tolist()
                    H, W = gh // merge, gw // merge
                    assert pos.numel() == H * W, (pos.numel(), H, W)
                    stack = torch.stack([h[bi, pos.to(h.device), :].float().cpu() for h in hs], 0)  # [L+1, H*W, D]
                    if pts_mm is None:
                        pts_mm = open_mm(os.path.join(pdir, "pts.npy"),
                                         (F, Pmax, stack.shape[0], stack.shape[-1]), np.float16)
                        pmask = open_mm(os.path.join(pdir, "pts_mask.npy"), (F, Pmax), np.bool_)
                        json.dump({"order": POINT_ORDER, "grid": [H, W]},
                                  open(os.path.join(pdir, "meta.json"), "w"))
                    for lab, (x, y) in figs[fid]["points"].items():
                        k = POINT_ORDER.index(lab)
                        r = min(H - 1, max(0, int((1 - y) * H)))
                        c = min(W - 1, max(0, int(x * W)))
                        pts_mm[fid, k] = stack[:, r * W + c, :].numpy().astype(np.float16)
                        pmask[fid, k] = True
                    pts_done_figs.add(fid)
            done[idx] = True
            if (b0 // args.bs) % 20 == 0:
                el = time.time() - t0
                n = b0 + len(idx)
                print(f"[{cond}] {n}/{len(todo)}  {n / el:.1f} it/s  "
                      "mem " + "/".join(f"{torch.cuda.max_memory_allocated(d) / 2**30:.1f}"
                                        for d in range(torch.cuda.device_count())) + "G", flush=True)
        feats.flush() if feats is not None else None
        lg.flush()
        done.flush()
        print(f"[{cond}] finished in {time.time() - t0:.0f}s", flush=True)
    if not args.no_points and pts_mm is not None:
        pts_mm.flush()
        pmask.flush()


if __name__ == "__main__":
    main()
