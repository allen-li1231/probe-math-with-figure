# geo-vlm-probing

Probing Qwen3.5 vision-language models on synthetic, coordinate-free Euclidean geometry.
Goal and hypotheses: see [PLAN.md](PLAN.md).

## Layout
```
geovlm/geometry.py     configurations, constructions, numeric relation checks
geovlm/render.py       diagram rendering
scripts/make_dataset.py  figures + descriptions + balanced yes/no relation queries
scripts/extract.py     hidden states + Yes/No logits (conditions IT / T / I)
scripts/probe.py       layer-wise probes, controls, baselines, behaviour
slurm/run_pilot.sh     runs inside the GPU allocation (checks GPU memory first)
slurm/watch_and_launch.sh  login-node watcher that starts run_pilot.sh when the job starts
```

## Where things run
- Code is managed here (Mac, `~/LFTFS/git-repo/geo-vlm-probing`); `.venv` is CPU-only for data gen / tests.
- GPU work runs on Zaratan inside an A100 allocation (`~/scratch/geo-vlm-probing`),
  env `~/scratch/miniforge3/envs/sgl` (transformers 5.9, torch 2.11),
  models from `/scratch/zt1/project/kpzhang-prj/shared/huggingface/hub`.
- Always check `nvidia-smi` before launching on a shared allocation (`run_pilot.sh` does this).

## Quick start
```bash
.venv/bin/python scripts/make_dataset.py --n 1500 --seed 0 --out data/v1
# on the GPU node
python scripts/extract.py --data data/v1 --model $MODEL --out feats/qwen35_9b --cond IT T I
python scripts/probe.py   --data data/v1 --feats feats/qwen35_9b --cond IT T I --out results/qwen35_9b
```
