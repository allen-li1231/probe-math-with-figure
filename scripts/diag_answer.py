"""Diagnose first-token answers: batch-size/padding effect and what the model actually says.

python scripts/diag_answer.py --data data/v1 --model $MODEL --cond IT --n 16
"""
from __future__ import annotations

import argparse
import os
import sys

import torch
from transformers import AutoModelForImageTextToText, AutoProcessor

sys.path.insert(0, os.path.dirname(__file__))
from extract import build_messages, load_jsonl  # noqa: E402
from PIL import Image  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--cond", nargs="+", default=["IT"])
    ap.add_argument("--n", type=int, default=16)
    ap.add_argument("--bs", type=int, default=4)
    ap.add_argument("--gen", type=int, default=4)
    args = ap.parse_args()

    figs = {f["fig_id"]: f for f in load_jsonl(os.path.join(args.data, "figures.jsonl"))}
    items = load_jsonl(os.path.join(args.data, "items.jsonl"))[: args.n]
    proc = AutoProcessor.from_pretrained(args.model)
    proc.tokenizer.padding_side = "left"
    model = AutoModelForImageTextToText.from_pretrained(
        args.model, dtype=torch.bfloat16, device_map="cuda", use_kernels=False).eval()
    tok = proc.tokenizer

    def enc(cond, its):
        msgs = [build_messages(cond, figs[i["fig_id"]], i) for i in its]
        texts = [proc.apply_chat_template(m, tokenize=False, add_generation_prompt=True,
                                          enable_thinking=False) for m in msgs]
        kw = dict(text=texts, return_tensors="pt", padding=True)
        if cond in ("IT", "I"):
            kw["images"] = [Image.open(os.path.join(args.data, figs[i["fig_id"]]["image"])).convert("RGB")
                            for i in its]
        return proc(**kw).to("cuda")

    def top5(logits):
        p = logits.float().softmax(-1)
        v, ix = p.topk(5)
        return " | ".join(f"{tok.decode([int(t)])!r}:{float(q):.2f}" for q, t in zip(v, ix))

    for cond in args.cond:
        print(f"\n######## {cond}")
        with torch.no_grad():
            single = []
            for it in items:
                out = model(**enc(cond, [it]), use_cache=False, logits_to_keep=1)
                single.append(out.logits[0, -1])
            batched = []
            for b in range(0, len(items), args.bs):
                e = enc(cond, items[b: b + args.bs])
                out = model(**e, use_cache=False, logits_to_keep=1)
                batched += [out.logits[j, -1] for j in range(out.logits.shape[0])]
        for k, it in enumerate(items):
            print(f"[{k}] label={it['label']} {it['status']:8s} {it['question']}")
            print(f"     bs=1 : {top5(single[k])}")
            print(f"     bs={args.bs} : {top5(batched[k])}   maxdiff={float((single[k].float()-batched[k].float()).abs().max()):.2f}")
        for it in items[: args.gen]:
            e = enc(cond, [it])
            with torch.no_grad():
                g = model.generate(**e, max_new_tokens=40, do_sample=False)
            print(f"GEN label={it['label']}: {tok.decode(g[0, e['input_ids'].shape[1]:], skip_special_tokens=False)!r}")


if __name__ == "__main__":
    main()
