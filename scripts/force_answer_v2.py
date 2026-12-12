"""Budget forcing: give every unfinished thinking chain an answer.

For rows whose thinking hit the token budget, feed prompt + thinking + an early-stop phrase +
"</think>\\n\\nThe answer is" and read Yes vs No from the next-token logits (one forward pass).
Finished rows keep their natural answer. Writes <gen>/gen_final.jsonl with
answer_final / correct_final / forced (bool) / forced_margin.

python scripts/force_answer_v2.py --data data/v2 --model $MODEL --gen feats/qwen35_9b_v2_think
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys

import torch
from PIL import Image
from transformers import AutoModelForImageTextToText, AutoProcessor

sys.path.insert(0, os.path.dirname(__file__))
from extract import IMG_ONLY_DESC, PROMPT, yes_no_ids  # noqa: E402

STOP = ("\n\nConsidering the limited time by the user, I have to give the solution based on "
        "the thinking directly now.\n</think>\n\nThe answer is")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--gen", required=True)
    ap.add_argument("--bs", type=int, default=2)
    args = ap.parse_args()
    renders = {r["render_id"]: r for r in map(json.loads, open(os.path.join(args.data, "renders.jsonl")))}
    rows = [json.loads(l) for p in sorted(glob.glob(os.path.join(args.gen, "gen_shard*.jsonl"))) for l in open(p)]
    seen, uniq = set(), []
    for r in rows:
        k = (r["cond"], r["item_id"])
        if k not in seen:
            seen.add(k)
            uniq.append(r)
    rows = uniq
    todo = [r for r in rows if not r["finished_thinking"] or r["answer"] is None]
    print(f"{len(rows)} rows, {len(todo)} need forcing", flush=True)

    proc = AutoProcessor.from_pretrained(args.model)
    proc.tokenizer.padding_side = "left"
    model = AutoModelForImageTextToText.from_pretrained(
        args.model, dtype=torch.bfloat16, device_map="cuda", use_kernels=False).eval()
    yes_ids, no_ids = yes_no_ids(proc.tokenizer)

    def prompt(r):
        rd = renders[r["render_id"]]
        desc = rd["description"] if r["cond"] in ("IT", "T") else IMG_ONLY_DESC
        content = ([{"type": "image"}] if r["cond"] in ("IT", "I") else []) + \
            [{"type": "text", "text": PROMPT.format(desc=desc, q=r["question"])}]
        head = proc.apply_chat_template([{"role": "user", "content": content}], tokenize=False,
                                        add_generation_prompt=True, enable_thinking=True)
        return head + r["think"] + STOP

    forced = {}
    for cond in ("IT", "I", "T"):
        sub = [r for r in todo if r["cond"] == cond]
        for b in range(0, len(sub), args.bs):
            batch = sub[b: b + args.bs]
            kw = dict(text=[prompt(r) for r in batch], return_tensors="pt", padding=True)
            if cond in ("IT", "I"):
                kw["images"] = [Image.open(os.path.join(args.data, renders[r["render_id"]]["image"])).convert("RGB")
                                for r in batch]
            enc = proc(**kw).to("cuda")
            with torch.no_grad():
                lg = model(**enc, use_cache=False, logits_to_keep=1).logits[:, -1].float()
            m = (torch.logsumexp(lg[:, yes_ids], -1) - torch.logsumexp(lg[:, no_ids], -1)).cpu().tolist()
            for r, mm in zip(batch, m):
                forced[(r["cond"], r["item_id"])] = mm
            print(f"[{cond}] {b + len(batch)}/{len(sub)}", flush=True)

    with open(os.path.join(args.gen, "gen_final.jsonl"), "w") as f:
        for r in rows:
            k = (r["cond"], r["item_id"])
            if k in forced:
                ans = "yes" if forced[k] > 0 else "no"
                r.update(forced=True, forced_margin=forced[k])
            else:
                ans = r["answer"]
                r.update(forced=False, forced_margin=None)
            r["answer_final"] = ans
            r["correct_final"] = int((ans == "yes") == bool(r["label"]))
            f.write(json.dumps(r) + "\n")
    print("wrote gen_final.jsonl", flush=True)


if __name__ == "__main__":
    main()
