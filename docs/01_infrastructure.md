# Infrastructure: models, clusters, environment, jobs

## Model
**Qwen3.5-9B** (`Qwen/Qwen3.5-9B`, architecture `Qwen3_5ForConditionalGeneration`): a natively
multimodal model, 32 language layers, hidden size 4096, hybrid attention (Gated DeltaNet linear
attention + gated full attention). Chosen because it has a built-in vision encoder and runs on the
available GPUs; the user restricted the project to small models (no 27B). Same-architecture sizes
0.8B / 2B / 4B exist for a later size sweep.

Vision/position facts (read from `config.json` and `modeling_qwen3_5.py`, transformers 5.27.1):

| Component | Detail |
|---|---|
| Vision encoder | 27-layer ViT, width 1152, 16-px patches, 2×2 spatial merge → one language token per 32×32 px cell (a 512-px image = 16×16 = 256 image tokens) |
| Absolute position | learned `nn.Embedding(2304)` = 48×48 grid, bilinearly interpolated to the image grid and **added** to patch embeddings (`hidden_states + pos_embeds`) — this is in the residual stream and is linearly readable |
| Relative position | 2D rotary embedding inside ViT attention; interleaved multimodal RoPE in the language model (sections [11, 11, 10], partial rotary 0.25) — affects attention only, not the residual stream |
| DeepStack | `deepstack_visual_indexes = []` (no extra visual injection into LM layers) |

## Clusters
1. **UMD Zaratan** (first attempt). Shared ssh master socket on the Pi; every remote shell takes
   ~4 min to start (module loads), `scp` is instant. A pending interactive A100 allocation was
   cancelled when the login node rebooted (2026-12-11 ~03:10 EST) before it ever started, so no
   compute ran there. The scripts are kept in `slurm/zaratan/`.
2. **UMIACS Nexus, class account** (all results). `-p class -A class`; QoS `default` (1 GPU / 4 CPU /
   32 GB / 3 days), `medium` (2 / 8 / 64 GB / 2 days), `high` (4 / 16 / 128 GB / 1 day); at most 4
   GPUs per user. GPUs: RTX A4000 (16 GB) and **RTX A5000 (24 GB)** — no A100s. Storage: 100 GB
   class-project directory (home is 30 GB, no network scratch). Policy: downloads/installs on the
   login node, all computation inside Slurm jobs.

## Environment (Nexus)
Built with `uv` into the project directory (`slurm/nexus_setup.sbatch`, `slurm/nexus_env.sh`):
Python 3.11, torch 2.14.1+cu126, transformers 5.27.1, accelerate, scikit-learn, pandas, matplotlib,
and later `flash-linear-attention` 0.6.1 (+ `fla-core`, `einops`) installed on the login node after a
dry run confirmed no other package changed. Model weights in `$HF_HOME` inside the project dir.

## Job scripts (`slurm/`)
| Script | Purpose | Resources |
|---|---|---|
| `nexus_setup.sbatch` | build venv, download model | CPU only |
| `nexus_pilot.sbatch` | v1: smoke test, extraction, probes | 2× A5000 (`--device-map auto`) |
| `nexus_behaviour.sbatch` | v1: prefilled-answer logits (`MODE=prefill`), free generation (`MODE=gen`) | 1× A5000 |
| `nexus_diag.sbatch` | first-token / batch-padding diagnostic | 1× A5000 |
| `nexus_v2.sbatch` | v2 steps via `STEP=extract|prefill|probe|blank|think|force` | 1–2× A5000 |
| `nexus_cpu.sbatch` | small CPU analyses | CPU |

Every GPU job first prints `nvidia-smi` and refuses to start unless each allocated GPU has ≥20 GB
free and ≤30 % utilisation (a standing requirement: never risk an OOM on shared hardware).

## Operational lessons
- **Offline jobs + hub kernels:** transformers 5.27 tries to fetch `kernels-community/*` kernels at
  load time; with `HF_HUB_OFFLINE=1` that raises. Fix: `from_pretrained(..., use_kernels=False)`.
- **Linear-attention speed:** without `flash-linear-attention`, Qwen3.5's `chunk_gated_delta_rule`
  falls back to a slow PyTorch path. Installing fla removes that fallback on GPU nodes (verified:
  warning gone, top tokens unchanged to within bf16 noise). The v1 pilot and v2 feature extraction ran
  on the fallback; v1 4k-token generation and all v2 reasoning ran with fla.
- **Batch padding is safe:** batch size 1 vs 4 (left padding) gave identical top tokens, max logit
  difference ≈0.3 (bf16 noise) — checked because hybrid linear attention could have leaked padding.
- **QoS memory cap:** default QoS caps a job at 32 GB; a 48 GB request pends forever
  (`QOSMaxMemoryPerJob`) and `scontrol update` cannot lower it — resubmit.
- **Memory-mapped outputs are pre-allocated**, so disk usage jumps at job start (v2 features: 18 GB).
- **Model splitting:** with `device_map="auto"` hidden states live on different GPUs; gather them on
  CPU before stacking.
