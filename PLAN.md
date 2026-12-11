# Plan — do the "decodable but not used" findings hold for VLMs on synthetic geometry?

Background: `~/reports/Interpretability of LLM geometry reasoning.md` (on the Pi) found no
published probing study of models reading coordinate-free Euclidean problems. Adjacent work
(text CAD probes — Liang et al. 2026, arXiv 2608.17843; VLM encoder probes — CogAlign
2502.11492; "Nodes Are Early, Edges Are Late" 2603.02865; MathVerse/Math Blind) suggests four
conclusions. Phase 1 tests each one on Qwen3.5 VLMs (native vision encoders) with
synthetic coordinate-free problems.

| # | Prior conclusion | Test here | Readout |
|---|---|---|---|
| C1 | Geometric relations are linearly decodable mid-network but the model doesn't act on them | best-layer probe acc/AUC vs zero-shot Yes/No acc/AUC, condition IT | `summary.json` behaviour vs best_layer |
| C2 | Probe signal may be input reading, not computation (GBT on raw inputs ≈ probe) | probe vs `tfidf` and `shortcut` baselines; shuffled-label control; random-init model | baselines, `control_acc`, random-init run |
| C3 | Models lean on text over the diagram | IT vs T vs I, separately for *stated*, *derived* (unstated but implied) and *near-miss false* items | per-subgroup accuracies |
| C4 | Primitives early, relations late; relations not in visual tokens | relation probes on image-token states under the queried points (image precedes text, so these states never see the question) vs final-token probes, per layer | `points/` features (phase 1b) |

## Data (`scripts/make_dataset.py`)
Random triangle ABC + 3–5 coordinate-free construction steps (midpoint, foot of perpendicular,
circumcenter, orthocenter, point/line reflection, parallelogram completion, line intersection,
parallel-through-point meets line, second intersection with circle). Every candidate relation
(collinear, perpendicular, parallel, equal length, concyclic) is checked numerically:
- **stated** — asserted by a sentence;
- **derived** — true, not stated; `alias` = only a renaming along a stated line (e.g. AD⟂BC ⇒ AD⟂BD), `deep` otherwise;
- **false** — `near` (smallest numeric deviation of that relation type, visually tempting) or `random`.
Per figure: 1 stated + 3 derived (2 deep, 1 alias) + matched false items, ≈ 7.8 balanced yes/no items.
Diagrams: random rotation/reflection, only constructed objects drawn, 512 px.

## Conditions (`scripts/extract.py`)
IT image+text · T text only · I image only ("labelled figure"). Thinking disabled, final-token
residual stream at every layer, Yes/No logits. Image-token states under each labelled point are
saved once per figure.

## Probes (`scripts/probe.py`)
L2 logistic regression per layer, 5-fold GroupKFold by figure; shuffled-label control;
TF-IDF and symbolic-shortcut baselines on the same folds; breakdown by subgroup and relation type.

## Models
Small models only for now (27B is too large for the available GPUs).
Qwen3.5-9B (32 layers, d=4096) first, then a size sweep over Qwen3.5-4B / 2B / 0.8B —
all `Qwen3_5ForConditionalGeneration` (native vision encoder), so the pipeline is unchanged.
9B runs split over 2× RTX A5000 on Nexus; ≤4B fits on a single GPU (`--device-map cuda`).

## Phase 2 (after phase 1 numbers)
- Steering: add probe direction at best layer, measure Yes/No flips vs random directions (C1 causal half).
- Conflict condition: text and diagram disagree (e.g. diagram drawn from a perturbed construction).
- Not-to-scale diagrams: does the model read measurements off the picture instead of deducing?
- Label binding: relabel points, test whether probes transfer.
