# probe-math-with-figure

Interpretability of a vision-language model (VLM) solving **coordinate-free (synthetic) Euclidean
geometry** problems: what does the model represent about points, lines and their relations, where,
and does it use it? Main model: **Qwen3.5-9B** (`Qwen3_5ForConditionalGeneration`, native vision
encoder); its base checkpoint **Qwen3.5-9B-Base** for comparison. All data is synthetic, so every probe target has exact ground truth.

## Headline findings (Qwen3.5-9B)

| Question | Answer | Where |
|---|---|---|
| Are geometric relations decodable inside the model? | Yes, mid-to-late layers (probe acc 0.79 / AUC 0.87 at layer ~20) — but much of it is facts *stated* in the text | [02](docs/02_pilot_decodability.md) |
| Does the model use them when answering directly? | No — direct Yes/No answers are at chance (0.51–0.55) | [02](docs/02_pilot_decodability.md) |
| Does the diagram add anything when text is present? | No — image+text ≈ text-only in the representation (0.787 vs 0.781) | [02](docs/02_pilot_decodability.md) |
| Does reasoning help? | Yes — free reasoning reaches 0.85 (above the 0.79 probe), mostly by **coordinate bashing**, almost never by looking at the figure | [02](docs/02_pilot_decodability.md) |
| Does it know *where* points are drawn (absolute)? | Yes — image position is in the vision encoder's added 2D position embedding (readable even from **blank** patches, R² 0.93), and each point's **name in the text** is bound to its drawn position (R² 0.85, follows the picture) | [03](docs/03_relative_vs_absolute.md) |
| Does it know relative geometry only the picture decides (longer / same side / acute)? | No when answering directly: final-token probe at chance with text present (0.54), answers at chance by type — although the relation is computable from the model's own decoded positions (0.92). Adding text **suppresses** picture use (0.64 → 0.54) | [03](docs/03_relative_vs_absolute.md) |
| With thinking mode on — when does text / image help? | Image helps only without text (diagram-only 0.68 vs 0.47 text-only; absolute 1.00). Adding text **hurts** picture-decided facts (diagram-only −0.15, absolute −0.09): the model reasons on an assumed triangle and gives the same answer for both drawings 81 % of the time. Text alone is best for text-fixed facts (0.90); adding the image does not help | [04](docs/04_reasoning_v2.md) |
| Does instruction tuning cause any of this? | No, for the representation and direct-answer findings (thinking mode has no base equivalent, so topic 3 is instruct-only) — **Qwen3.5-9B-Base** (identical inputs) shows every pattern: name→position grounding (R² 0.83), picture-only relations at chance with text (0.52), text suppressing the picture, Yes bias. Instruction tuning adds only +0.01–0.05 decodability | [06](docs/06_base_vs_instruct.md) |

## Documentation

| Doc | Topic |
|---|---|
| [docs/00_literature_review.md](docs/00_literature_review.md) | Literature review that motivated the project (Dec 2026) |
| [docs/01_infrastructure.md](docs/01_infrastructure.md) | Models, clusters, environments, job scripts, operational lessons |
| [docs/02_pilot_decodability.md](docs/02_pilot_decodability.md) | Topic 1 — do prior "decodable but not used" findings hold for a VLM? (dataset v1) |
| [docs/03_relative_vs_absolute.md](docs/03_relative_vs_absolute.md) | Topic 2 — absolute vs relative, text-fixed vs diagram-only understanding (dataset v2) |
| [docs/04_reasoning_v2.md](docs/04_reasoning_v2.md) | Topic 3 — reasoning (thinking mode): when do text and image help? |
| [docs/05_limitations_and_next_steps.md](docs/05_limitations_and_next_steps.md) | What is not established, known failures, next experiments |
| [docs/06_base_vs_instruct.md](docs/06_base_vs_instruct.md) | Topic 4 — base vs instruct checkpoint on the topic-2 experiments |
| [docs/reproduce.md](docs/reproduce.md) | Exact commands to regenerate data, features and results |
| [docs/plan_phase1.md](docs/plan_phase1.md) | The original phase-1 plan (kept for the record) |
| [results/README.md](results/README.md) | Index of result files |

## Repository layout

```
geovlm/                 synthetic geometry library
  geometry.py           random triangle + construction steps, numeric relation checks (v1)
  scene.py              program replay on new triangles, canonical frame, relative/absolute facts (v2)
  render.py             textbook-style diagram rendering
scripts/
  data:       make_dataset.py (v1), make_dataset_v2.py (v2, paired renders)
  features:   extract.py (v1), extract_v2.py (v2: name tokens, image patches, questions), blank_patch.py
  generation: generate.py (v1 free answers), generate_v2.py (v2 thinking mode), force_answer_v2.py
  analysis:   probe.py (v1 probes), probe_v2.py (P1–P5 + composition), behaviour_report.py,
              v2_by_type.py, analyze_think_v2.py
  diagnostics: diag_answer.py
slurm/                  UMIACS Nexus job scripts (nexus_*.sbatch, nexus_env.sh); zaratan/ = legacy
results/                curated copies of small result files (CSV/JSON/JSONL), one folder per experiment
docs/                   write-ups (see above)
```

Large artefacts (datasets ~120 MB, hidden-state features ~35 GB) are not in git; they are
deterministic from the seeds in [docs/reproduce.md](docs/reproduce.md).

## Status (2026-12-12)
Topics 1–3 complete for Qwen3.5-9B; topic 4 (Qwen3.5-9B-Base on the topic-2 experiments) complete. Not yet done: smaller Qwen3.5 sizes (4B/2B/0.8B), the "primitives early, relations late"
test, a working distance probe, and causal position-editing experiments.
