"""Blank-patch check: is image position linearly readable from patches with NO drawn content?

For each render, the image goes through the VLM (image only; image tokens precede any text,
so their states do not depend on the prompt). Each LM image token covers a 32x32 px cell
(16 px patches, 2x2 merge). A cell is *blank* if every pixel is white. We keep up to K blank
and K non-blank cells per render, save their hidden states (every --layer-stride layer), and
fit a ridge probe cell -> (x, y) of the cell centre, GroupKFold by program.

If blank cells decode position as well as drawn ones, position comes from the encoder's
absolute position embedding, not from drawn content.

python scripts/blank_patch.py --data data/v2 --model $MODEL --out feats/qwen35_9b_blank --n 400
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import pandas as pd
import torch
from PIL import Image
from transformers import AutoModelForImageTextToText, AutoProcessor

sys.path.insert(0, os.path.dirname(__file__))
from probe_v2 import r2, ridge_cv_predict  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=400, help="renders")
    ap.add_argument("--k", type=int, default=16, help="blank and non-blank cells per render")
    ap.add_argument("--layer-stride", type=int, default=2)
    ap.add_argument("--bs", type=int, default=8)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    renders = [json.loads(l) for l in open(os.path.join(args.data, "renders.jsonl"))][: args.n]
    proc = AutoProcessor.from_pretrained(args.model)
    proc.tokenizer.padding_side = "left"
    model = AutoModelForImageTextToText.from_pretrained(
        args.model, dtype=torch.bfloat16, device_map="cuda", use_kernels=False).eval()
    L = model.config.text_config.num_hidden_layers
    layers = list(range(0, L + 1, args.layer_stride))
    img_tok = model.config.image_token_id
    merge = model.config.vision_config.spatial_merge_size
    cell = model.config.vision_config.patch_size * merge
    rng = np.random.default_rng(0)

    feats, meta = [], []
    for b in range(0, len(renders), args.bs):
        batch = renders[b: b + args.bs]
        ims = [Image.open(os.path.join(args.data, r["image"])).convert("RGB") for r in batch]
        texts = [proc.apply_chat_template([{"role": "user", "content": [{"type": "image"}]}],
                                          tokenize=False, add_generation_prompt=False) for _ in batch]
        enc = proc(text=texts, images=ims, return_tensors="pt", padding=True).to("cuda")
        with torch.no_grad():
            out = model(**enc, output_hidden_states=True, use_cache=False, logits_to_keep=1)
        for bi, (r, im) in enumerate(zip(batch, ims)):
            _, gh, gw = enc["image_grid_thw"][bi].tolist()
            H, W = gh // merge, gw // merge
            px = np.asarray(im.convert("L"))
            assert px.shape == (H * cell, W * cell), (px.shape, H, W)
            pos = (enc["input_ids"][bi] == img_tok).nonzero().squeeze(-1)
            blank = np.array([[px[i * cell:(i + 1) * cell, j * cell:(j + 1) * cell].min() >= 250
                               for j in range(W)] for i in range(H)])
            for kind, m in (("blank", blank), ("drawn", ~blank)):
                cells = np.argwhere(m)
                if len(cells) == 0:
                    continue
                cells = cells[rng.choice(len(cells), size=min(args.k, len(cells)), replace=False)]
                for i, j in cells:
                    q = int(pos[i * W + j])
                    feats.append(torch.stack([out.hidden_states[l][bi, q].float().cpu() for l in layers]).numpy()
                                 .astype(np.float16))
                    meta.append({"render_id": r["render_id"], "prog_id": r["prog_id"], "kind": kind,
                                 "x": (j + 0.5) / W, "y": 1 - (i + 0.5) / H})
        print(f"{b + len(batch)}/{len(renders)} renders, {len(meta)} cells", flush=True)
    F = np.stack(feats)
    np.save(os.path.join(args.out, "cells.npy"), F)
    md = pd.DataFrame(meta)
    md.to_csv(os.path.join(args.out, "cells.csv"), index=False)
    print(md.kind.value_counts().to_dict(), flush=True)

    recs = []
    Y = md[["x", "y"]].values
    groups = md.prog_id.values
    for kind in ("blank", "drawn"):
        m = (md.kind == kind).values
        for li, l in enumerate(layers):
            pr = ridge_cv_predict(F[m, li].astype(np.float32), Y[m], groups[m])
            err = np.sqrt(((pr - Y[m]) ** 2).sum(1))
            recs.append({"kind": kind, "layer": l, "r2": r2(pr, Y[m]), "median_err_px": float(np.median(err) * W * cell)})
            print(f"[{kind}] L{l:2d} r2 {recs[-1]['r2']:.3f} median error {recs[-1]['median_err_px']:.1f}px", flush=True)
    # cross-transfer: train on blank, test on drawn (same position code?)
    mb, md_ = (md.kind == "blank").values, (md.kind == "drawn").values
    for li, l in enumerate(layers):
        if l % 8:
            continue
        X = torch.as_tensor(F[:, li].astype(np.float32), device="cuda")
        Yt = torch.as_tensor(Y, dtype=torch.float32, device="cuda")
        from probe_v2 import _ridge_fit
        f = _ridge_fit(X[torch.as_tensor(mb, device="cuda")], Yt[torch.as_tensor(mb, device="cuda")], 1e2)
        pr = f(X[torch.as_tensor(md_, device="cuda")]).cpu().numpy()
        recs.append({"kind": "blank->drawn", "layer": l, "r2": r2(pr, Y[md_])})
        print(f"[blank->drawn] L{l:2d} r2 {recs[-1]['r2']:.3f}", flush=True)
    pd.DataFrame(recs).to_csv(os.path.join(args.out, "blank_patch.csv"), index=False)


if __name__ == "__main__":
    main()
