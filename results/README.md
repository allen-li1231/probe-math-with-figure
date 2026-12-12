# Results index

Curated copies of small outputs (Qwen3.5-9B). Large features stay on the cluster; see
[../docs/reproduce.md](../docs/reproduce.md) for how each file is produced.

## 01_pilot_v1 — topic 1 ([doc](../docs/02_pilot_decodability.md))
| File | Content |
|---|---|
| `IT_layers.csv`, `T_layers.csv`, `I_layers.csv` | per-layer probe accuracy/AUC, by subgroup and relation type, shuffled-label control |
| `summary.json` | baselines (TF-IDF, shortcut), first-token behaviour, best layer per condition |
| `behaviour.json` | first-token, forced-answer and free-generation (1,536 tokens) behaviour |
| `behaviour_gen4k.json` | image+text free generation with 4,096 tokens |
| `gen/gen_{IT,T,I}.jsonl` | the 300 generated answers per condition (1,536-token budget), with text |

## 02_v2_questions — topic 2, question probes ([doc](../docs/03_relative_vs_absolute.md))
| File | Content |
|---|---|
| `query.csv` | per condition × layer: probe accuracy/AUC by class (text-fixed / diagram-only / absolute), pair accuracy; first-token and forced-answer rows |
| `summary.json` | best layers and behaviour rows |

## 02_v2_points — topic 2, point-level analyses
| File | Content |
|---|---|
| `points.csv` | P1 (image position) and P2 (canonical frame) ridge probes per source × layer: R², within-pair R², RMSE for text-fixed vs free positions |
| `compose.csv` | composition control: MLP on true / decoded positions, by class |
| `blank_patch.csv` | position decoding from blank vs drawn 32-px cells per layer, blank→drawn transfer |
| `behaviour_by_type.csv` | direct-answer accuracy/AUC/Yes-rate/pair accuracy by condition × class × question type |
| `summary.json` | summary of the run (its `dist` entry is the unreliable P3 probe) |

## 03_v2_reasoning — topic 3 ([doc](../docs/04_reasoning_v2.md))
Filled when the thinking-mode run completes: `by_cond_cls*.csv`, `pairs.csv`, `help_diffs.csv`,
`think_vs_direct.csv`, `natural_vs_forced.csv`, `strategy_tags.csv`.

## superseded
Outputs kept for transparency, **not** used for conclusions: first v2 point-probe run (meaningless R²
for zero-variance targets) and both distance-probe (P3) runs (overfit).
