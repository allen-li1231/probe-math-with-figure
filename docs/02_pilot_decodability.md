# Topic 1 — Do "decodable but not used" findings hold for a VLM? (dataset v1)

## What we asked
The literature review ([00](00_literature_review.md)) found no probing study of models reading
coordinate-free Euclidean problems, but adjacent work suggested four hypotheses:

| # | Prior claim (source) | Our test |
|---|---|---|
| C1 | Geometric relations are linearly decodable mid-network but not used in answers (Liang et al. 2026, CAD text) | best-layer probe vs the model's own answers |
| C2 | Probe signal may be input reading, not computation (a GBT on raw inputs matched the probe) | probe vs text-only baselines and shuffled-label controls |
| C3 | VLMs lean on text over the diagram (MathVerse, Math Blind) | image+text vs text-only vs image-only |
| C4 | Primitives early, relations late (2603.02865) | *not yet tested* (features saved) |

## Why this design
- **Synthetic problems** give exact ground truth for every relation and let us separate facts the
  text *states*, facts it *implies*, and false facts — impossible with benchmark problems.
- **Three input conditions** (IT image+text, T text only, I image only) isolate what each modality
  contributes; identical questions across conditions.
- **Near-miss false items** (the false relation of the same type with the smallest numeric deviation)
  stop a model or probe from winning by "looks roughly perpendicular".
- **Grouped cross-validation by figure** so no figure contributes to both training and testing.
- **Baselines that see only the text** test C2 directly.

## Data (`scripts/make_dataset.py`, seed 0)
Random triangle ABC (angles 30–110°, no near-isosceles/right triangles) plus 3–5 construction steps
drawn from: midpoint, foot of perpendicular, circumcenter, orthocenter, reflection across a point,
reflection across a line, parallelogram completion, intersection of two lines, line through a point
parallel to another meeting a line, second intersection of a line with a circle. Each step is one
coordinate-free sentence ("E is the foot of the perpendicular from A to line BC.").

All candidate relations among labelled points — collinear, perpendicular, parallel, equal length,
concyclic — are checked numerically (tolerance 1e-4° / 1e-6):
- **stated**: asserted by a sentence; **derived**: true but not stated, split into *alias* (only a
  renaming along a stated line, e.g. AD⟂BC ⇒ AD⟂BD) and *deep*;
- **false**: *near-miss* or *random*.

Per figure: 1 stated + 3 derived (2 deep, 1 alias) + an equal number of false items.
**1,500 figures, 11,778 balanced yes/no items.** Diagrams: 512 px, random rotation/reflection, only
constructed objects drawn.

## How
- **Prompt:** `"{description}\n\nQuestion: {question} Answer with Yes or No."` (I condition replaces
  the description with "The figure shows a geometric configuration with labelled points."), Qwen chat
  template, thinking disabled.
- **Features** (`extract.py`): residual stream at the final prompt token, all 33 layers; Yes/No logits.
- **Probes** (`probe.py`): L2 logistic regression per layer (LBFGS, weight decay 1e-2), 5-fold
  GroupKFold by figure; shuffled-label control; baselines on the same folds — TF-IDF over
  description+question, and gradient-boosted trees on symbolic shortcuts (relation type, how each
  queried point was constructed, co-mention of the queried points in one sentence).
- **Behaviour**, three readouts:
  1. first-token Yes−No logit (plus accuracy with a threshold fit on training folds);
  2. *forced answer*: append "The answer is" to the assistant turn, read Yes vs No;
  3. *free generation* on 300 random items per condition (thinking off), final Yes/No parsed; budget
     1,536 tokens, then rerun for IT with 4,096.

A diagnostic (`diag_answer.py`) was needed: with image+text the model's first token is "We" (p≈0.95)
— it starts reasoning unprompted — so readout 1 is a poor measure there; hence readouts 2–3.

## Outcomes

### Probes vs baselines vs behaviour (11,778 items)

| Condition | Best probe | Probe on *deep-derived* | Deep-vs-false AUC | First-token acc / AUC | Forced-answer acc (calibrated) |
|---|---|---|---|---|---|
| Image + text | L20: **0.787** / AUC 0.867 | 0.56 | **0.773** | 0.511 / 0.397 | 0.539 (0.592) |
| Text only | L19: 0.781 / 0.863 | 0.56 | 0.767 | 0.517 / 0.476 | 0.524 (0.532) |
| Image only | L20: 0.692 / 0.757 | 0.58 | 0.689 | 0.530 / 0.566 | 0.545 (0.546) |
| TF-IDF baseline | 0.587 | 0.54 | 0.574 | | |
| Shortcut baseline | 0.588 | 0.62 | 0.585 | | |
| Shuffled-label control | ≈0.50 at every layer | | | | |

Probe accuracy by subgroup (image+text, L20): stated 0.96, alias 0.91, **deep 0.56**, near-miss
false 0.85, random false 0.73. Layer profile: rises from layer ~9, plateaus from 19–20.

### Free generation (image + text, 300 items)

| Budget | Accuracy | Deep-derived | Near-miss false | Truncated | Mean tokens |
|---|---|---|---|---|---|
| 1,536 | 0.727 (parsed) / 0.673 (strict) | 0.72 | 0.51 | 70 % | 1,240 |
| **4,096** | **0.850** | **0.87** | 0.76 | 43 % | 2,681 |

76 % of image+text chains assign coordinates ("coordinate bashing"); only 2 % refer to the figure.
Text-only free answers are 3 tokens long (no reasoning, Yes-biased, 0.52); image-only ones are short
and No-biased (0.57).

### Verdict per hypothesis
- **C1 holds for direct answers**: probes 0.79 vs answers 0.51–0.55. **It does not hold once the model
  reasons**: 0.85 with 4k tokens, above the probe — relations are computed *during* the chain, not
  stored at the question token.
- **C2 partly holds**: probes beat text-only baselines by ~0.2 and controls sit at chance, but most
  of the signal is stated or alias facts (text reading); implied facts are only moderately decodable
  (deep-vs-false AUC 0.77 vs 0.58 for baselines).
- **C3 holds**: with text present the diagram adds nothing decodable (0.787 vs 0.781; deep 0.563 vs
  0.564), although the image alone carries information (0.692; deep 0.584). Behaviourally the image
  mainly *triggers* reasoning, which then ignores the picture.
- **C4**: not tested yet.

Result files: [`results/01_pilot_v1/`](../results/01_pilot_v1/).
