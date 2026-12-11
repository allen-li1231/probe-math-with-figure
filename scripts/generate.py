"""Free-form answers (the model's natural behaviour, incl. unprompted reasoning) on a subset.

Same prompts as extract.py (thinking disabled). Greedy decoding; the final Yes/No is parsed
from the text. Output: <out>/gen_<cond>.jsonl (resumable).

python scripts/generate.py --data data/v1 --model $MODEL --out feats/qwen35_9b_gen --cond IT T I --n 300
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
from transformers import AutoModelForImageTextToText, AutoProcessor

sys.path.insert(0, os.path.dirname(__file__))
from extract import build_messages, load_jsonl  # noqa: E402

FINAL_PATTERNS = [
    r"answer\s*(?:is|:)\s*\**\s*(yes|no)\b",
    r"\*\*\s*(yes|no)\s*\**",
    r"\\boxed\{\s*(yes|no)\s*\}",
]


def parse_answer(text):
    t = text.lower()
    for pat in FINAL_PATTERNS:
        m = re.findall(pat, t)
        if m:
            return m[-1]
    m = re.findall(r"\b(yes|no)\b", t)
    return m[-1] if m else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--cond", nargs="+", default=["IT", "T", "I"])
    ap.add_argument("--n", type=int, default=300, help="items per condition (same items for all)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--max-new", type=int, default=1536)
    ap.add_argument("--device-map", default="cuda")
    args = ap.parse_args()

    figs = {f["fig_id"]: f for f in load_jsonl(os.path.join(args.data, "figures.jsonl"))}
    items = load_jsonl(os.path.join(args.data, "items.jsonl"))
    rng = np.random.default_rng(args.seed)
    sel = sorted(rng.choice(len(items), size=min(args.n, len(items)), replace=False).tolist())

    proc = AutoProcessor.from_pretrained(args.model)
    proc.tokenizer.padding_side = "left"
    model = AutoModelForImageTextToText.from_pretrained(
        args.model, dtype=torch.bfloat16, device_map=args.device_map, use_kernels=False).eval()
    tok = proc.tokenizer
    os.makedirs(args.out, exist_ok=True)

    for cond in args.cond:
        path = os.path.join(args.out, f"gen_{cond}.jsonl")
        done = set()
        if os.path.exists(path):
            done = {json.loads(l)["item_id"] for l in open(path)}
        todo = [i for i in sel if items[i]["item_id"] not in done]
        print(f"[{cond}] {len(todo)}/{len(sel)} to do", flush=True)
        t0 = time.time()
        with open(path, "a") as f:
            for b in range(0, len(todo), args.bs):
                its = [items[i] for i in todo[b: b + args.bs]]
                msgs = [build_messages(cond, figs[it["fig_id"]], it) for it in its]
                texts = [proc.apply_chat_template(m, tokenize=False, add_generation_prompt=True,
                                                  enable_thinking=False) for m in msgs]
                kw = dict(text=texts, return_tensors="pt", padding=True)
                if cond in ("IT", "I"):
                    kw["images"] = [Image.open(os.path.join(args.data, figs[it["fig_id"]]["image"])).convert("RGB")
                                    for it in its]
                enc = proc(**kw).to(model.device)
                with torch.no_grad():
                    g = model.generate(**enc, max_new_tokens=args.max_new, do_sample=False)
                new = g[:, enc["input_ids"].shape[1]:]
                for it, row in zip(its, new):
                    n_tok = int((row != tok.pad_token_id).sum())
                    text = tok.decode(row, skip_special_tokens=True)
                    ans = parse_answer(text)
                    f.write(json.dumps({
                        "item_id": it["item_id"], "cond": cond, "label": it["label"],
                        "status": it["status"], "alias": it["alias"], "neg_kind": it["neg_kind"],
                        "rel": it["rel"], "answer": ans,
                        "correct": None if ans is None else int((ans == "yes") == bool(it["label"])),
                        "n_tokens": n_tok, "truncated": n_tok >= args.max_new, "text": text,
                    }) + "\n")
                f.flush()
                n = b + len(its)
                print(f"[{cond}] {n}/{len(todo)}  {(time.time() - t0) / n:.1f}s/item", flush=True)


if __name__ == "__main__":
    main()
