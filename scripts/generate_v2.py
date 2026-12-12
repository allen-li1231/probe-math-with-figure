"""Reasoning (thinking mode) on dataset v2: when do text and image help?

Item selection (seeded, identical across shards): --programs programs; per program
--n-diag rel_diag facts, --n-fixed rel_fixed, --n-abs abs, each asked on BOTH renders.
Conditions: IT and I for all classes; T for rel_fixed and rel_diag only (T input is identical
for the two renders, so T also measures sampling noise).

python scripts/generate_v2.py --data data/v2 --model $MODEL --out feats/qwen35_9b_v2_think \
    --shard 0 --nshards 4
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, os.path.dirname(__file__))
from extract import IMG_ONLY_DESC, PROMPT  # noqa: E402
from generate import parse_answer  # noqa: E402


def select(items, programs, n_diag, n_fixed, n_abs, seed):
    rng = np.random.default_rng(seed)
    by_prog = {}
    for it in items:
        by_prog.setdefault(it["prog_id"], []).append(it)
    progs = sorted(rng.choice(sorted(by_prog), size=programs, replace=False).tolist())
    out = []
    for p in progs:
        facts = {}
        for it in by_prog[p]:
            facts.setdefault((it["cls"], it["ftype"], tuple(it["args"])), []).append(it)
        for cls, k in (("rel_diag", n_diag), ("rel_fixed", n_fixed), ("abs", n_abs)):
            keys = sorted(f for f in facts if f[0] == cls)
            pick = rng.choice(len(keys), size=min(k, len(keys)), replace=False)
            for j in sorted(pick.tolist()):
                out += sorted(facts[keys[j]], key=lambda x: x["r"])
    return out


def jobs_for(sel):
    jobs = []
    for it in sel:
        for cond in ("IT", "I", "T"):
            if cond == "T" and it["cls"] == "abs":
                continue
            jobs.append((cond, it))
    return jobs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--programs", type=int, default=64)
    ap.add_argument("--n-diag", type=int, default=2)
    ap.add_argument("--n-fixed", type=int, default=1)
    ap.add_argument("--n-abs", type=int, default=1)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshards", type=int, default=1)
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--max-new", type=int, default=6144)
    ap.add_argument("--no-think", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    renders = {r["render_id"]: r for r in map(json.loads, open(os.path.join(args.data, "renders.jsonl")))}
    items = [json.loads(l) for l in open(os.path.join(args.data, "items.jsonl"))]
    sel = select(items, args.programs, args.n_diag, args.n_fixed, args.n_abs, args.seed)
    jobs = jobs_for(sel)
    # group by condition so batches share a modality; deterministic sharding
    jobs.sort(key=lambda j: ("IT", "I", "T").index(j[0]))
    progs = sorted({it["prog_id"] for _, it in jobs})
    rank = {p: i for i, p in enumerate(progs)}
    mine = [j for j in jobs if rank[j[1]["prog_id"]] % args.nshards == args.shard]  # pairs stay together
    os.makedirs(args.out, exist_ok=True)
    path = os.path.join(args.out, f"gen_shard{args.shard}.jsonl")
    done = set()
    if os.path.exists(path):
        done = {(d["cond"], d["item_id"]) for d in map(json.loads, open(path))}
    todo = [j for j in mine if (j[0], j[1]["item_id"]) not in done]
    from collections import Counter
    print(f"selected {len(sel)} items, {len(jobs)} jobs; shard {args.shard}: {len(mine)} ({len(todo)} todo)",
          dict(Counter((c, it["cls"]) for c, it in mine)), flush=True)

    def prompt(cond, it):
        r = renders[it["render_id"]]
        desc = r["description"] if cond in ("IT", "T") else IMG_ONLY_DESC
        content = ([{"type": "image"}] if cond in ("IT", "I") else []) + \
            [{"type": "text", "text": PROMPT.format(desc=desc, q=it["question"])}]
        return [{"role": "user", "content": content}]

    if args.dry_run:
        return
    from transformers import AutoModelForImageTextToText, AutoProcessor
    proc = AutoProcessor.from_pretrained(args.model)
    proc.tokenizer.padding_side = "left"
    tok = proc.tokenizer
    model = AutoModelForImageTextToText.from_pretrained(
        args.model, dtype=torch.bfloat16, device_map="cuda", use_kernels=False).eval()
    gen_kw = dict(max_new_tokens=args.max_new)
    if args.no_think:
        gen_kw.update(do_sample=False)
    else:  # Qwen-recommended sampling for thinking mode
        gen_kw.update(do_sample=True, temperature=0.6, top_p=0.95, top_k=20)
    t0 = time.time()
    n = 0
    batches = []
    for cond in ("IT", "I", "T"):  # one modality per batch
        sub = [j for j in todo if j[0] == cond]
        batches += [sub[b: b + args.bs] for b in range(0, len(sub), args.bs)]
    with open(path, "a") as f:
        for b, batch in enumerate(batches):
            texts = [proc.apply_chat_template(prompt(c, it), tokenize=False, add_generation_prompt=True,
                                              enable_thinking=not args.no_think) for c, it in batch]
            kw = dict(text=texts, return_tensors="pt", padding=True)
            if batch[0][0] in ("IT", "I"):
                kw["images"] = [Image.open(os.path.join(args.data, renders[it["render_id"]]["image"])).convert("RGB")
                                for _, it in batch]
            enc = proc(**kw).to("cuda")
            torch.manual_seed(args.seed * 100003 + b)
            with torch.no_grad():
                g = model.generate(**enc, **gen_kw)
            new = g[:, enc["input_ids"].shape[1]:]
            for (cond, it), row in zip(batch, new):
                ids = row[row != tok.pad_token_id]
                text = tok.decode(ids, skip_special_tokens=False)
                text = text.replace("<|im_end|>", "").replace("<|endoftext|>", "")
                if not args.no_think:
                    finished = "</think>" in text
                    think, _, final = text.partition("</think>")
                    ans = parse_answer(final) if finished else None
                    think_tokens = len(tok.encode(think, add_special_tokens=False))
                else:
                    finished, think, final, think_tokens = True, "", text, 0
                    ans = parse_answer(final)
                f.write(json.dumps({
                    "item_id": it["item_id"], "render_id": it["render_id"], "prog_id": it["prog_id"],
                    "r": it["r"], "cond": cond, "cls": it["cls"], "ftype": it["ftype"], "args": it["args"],
                    "question": it["question"], "label": it["label"], "answer": ans,
                    "correct": None if ans is None else int((ans == "yes") == bool(it["label"])),
                    "n_tokens": int(len(ids)), "think_tokens": think_tokens, "finished_thinking": finished,
                    "truncated": int(len(ids)) >= args.max_new, "think": think, "final": final,
                }) + "\n")
            f.flush()
            n += len(batch)
            print(f"[shard {args.shard}] {n}/{len(todo)}  {(time.time() - t0) / n:.1f}s/item", flush=True)


if __name__ == "__main__":
    main()
