# Topic 2 — Absolute vs relative understanding (dataset v2)

## What we asked
Does the model understand the *relationships* among points and lines, and of which kind? We split
geometric knowledge along two axes:

| | **Text-fixed** (true for every triangle matching the text) | **Diagram-only** (depends on the drawn triangle) |
|---|---|---|
| **Relative** (invariant to moving/rotating/scaling/flipping the picture) | "Does D lie between B and C?" (D = midpoint of BC) | "Is segment AB longer than segment BC?" |
| **Absolute** (image frame) | — (coordinate-free text has no frame) | "In the figure, is D to the left of A?" |

A model that understands should decode text-fixed facts from text alone, diagram-only facts only when
it sees the diagram, and absolute facts only in image conditions. Text-only is therefore a built-in
negative control for the right column.

## Why this design
- **Paired renders**: every construction text is drawn with **two different random triangles**
  (independent random rotations). The text is identical, the picture differs. Any representation that
  changes between the two renders must come from the picture — a counterfactual "swap test" built
  into the data, with text-only guaranteed to score 0 on it.
- **Determinacy by replay**: a fact is *text-fixed* if its truth is the same on 20 random replays of
  the program, otherwise *diagram-only*. This is an operational definition, no hand labelling.
- **Point-level readouts** (not just question tokens) ask *where* the model keeps position: at each
  point's name token in the text, and at the image patch under the point.
- **Visual margins** keep diagram-only facts legible (lengths ≥15 % apart, angles ≥12° from 90°,
  point-to-line distance ≥0.04 of the figure, etc.), so failures are not due to ambiguous drawings.

## Data (`scripts/make_dataset_v2.py`, seed 1)
1,200 programs → 2,400 renders → **24,000 items**. Per program 10 facts, each asked on both renders:
2 text-fixed true, 2 text-fixed false, 4 diagram-only (true in one render, false in the other),
2 absolute (left/above, also flipping). Relation types: between, same side of a line, inside a
triangle, longer than, acute angle; absolute: left of, above. The description ends with
"The labelled points are A, B, C, …" to give every point a clean name token after the full text.

## How
- **Features** (`extract_v2.py`, every 2nd layer 0…32):
  *scene pass* — description only (IT, T): state at each point's token in the closing list, plus
  the image token under each point (shared by IT and I because the image precedes the text);
  *question pass* — final-token states and Yes/No logits for every item in IT, T, I; plus forced-answer
  logits ("The answer is").
- **Probes** (`probe_v2.py`, GroupKFold by program so both renders stay together):
  - **P1 grounding** — ridge from a point's representation to its image (x, y);
  - **P2 latent frame** — ridge to canonical coordinates (A=(0,0), B=(1,0), C above AB);
  - both reported as pooled R² and **within-pair R²** (does the prediction *change* the way the true
    target changes between the two renders?);
  - **P3 distance probe** (‖M(h_P−h_Q)‖ ≈ |PQ|) — see "failures" below;
  - **P4/P5 question probes** — logistic on final-token states, by class; *pair accuracy* = both renders
    right (text-only must be 0 for flipping facts).
- **Composition control** — is a relation *computable* from what the model encodes? Linearly decode
  each point's (x, y) from the model's states (cross-fitted), then train a small MLP on those decoded
  positions to answer the question; compare with the same MLP on true coordinates. Validated on
  synthetic features first (recovers the ceiling exactly when positions are encoded).
- **Blank-patch check** (`blank_patch.py`) — decode position from all-white 32 px cells (no line, dot
  or letter) vs drawn cells, 400 renders × 16 + 16 cells.
- **Behaviour by question type** (`v2_by_type.py`).

## Outcomes

### P1/P2 — where are the points?

| Readout | Image (x,y) R² | within-pair R² | Canonical R² | Canonical within-pair |
|---|---|---|---|---|
| Image patch under the point | 0.98 | 0.98 | 0.08 | −0.08 |
| **Name token, image+text** | **0.85** (L12; 0.76 already at L4) | **0.88** | 0.25 | −0.02 |
| Name token, text only (control) | ≈0 | ≈0 | 0.22 | 0 |
| Label + construction-type baseline | ≈0 | 0 | 0.06 | 0 |

Even canonical positions the text fully determines (e.g. midpoint of AB = (0.5, 0)) are decoded with
RMSE ≈0.6–0.7 |AB|.

### Blank-patch check — is position just the position embedding?

| LM layer | Blank cells R² (median error) | Drawn cells R² (median error) | Blank→drawn transfer R² |
|---|---|---|---|
| 0 (encoder output) | **0.81** (75 px) | 0.90 (36 px) | 0.13 |
| 8 | **0.93** (42 px) | 0.94 (27 px) | 0.69 |
| 16 | 0.92 (47 px) | 0.95 (26 px) | 0.76 |
| 32 | 0.70 (88 px) | 0.82 (49 px) | 0.30 |

Position is readable from patches with no content, so it comes from the encoder's added 2D position
embedding; early language layers make it *more* linearly readable before it fades. The patch "upper
bound" in P1 is therefore close to free; the **name-token binding** (text "D" → where D is drawn) is
the substantive, learned finding.

### P4/P5 — question probes vs behaviour (24,000 items)

| Condition | Readout | Text-fixed acc (AUC) | **Diagram-only** acc (AUC) | Absolute acc (AUC) | Pair acc diag / abs |
|---|---|---|---|---|---|
| Image + text | probe L30 | 0.86 (0.93) | **0.54 (0.55)** | 0.87 (0.94) | 0.14 / 0.75 |
| | first token | 0.51 (0.68) | 0.50 (0.52) | 0.53 (**0.87**) | 0.00 / 0.06 |
| | forced answer | 0.73 (0.83) | 0.51 (0.53) | 0.57 (0.86) | 0.04 / 0.14 |
| Image only | probe L20 | 0.89 (0.96) | 0.64 (0.71) | 0.96 (0.995) | 0.35 / 0.93 |
| | first token | 0.77 (0.84) | 0.53 (0.58) | 0.90 (0.97) | 0.09 / 0.79 |
| | forced answer | 0.81 (0.88) | 0.55 (0.60) | 0.85 (0.97) | 0.14 / 0.70 |
| Text only (control) | probe L18 | 0.86 (0.93) | 0.50 | 0.50 | 0 / 0 |

### Composition control — is the relation computable from the model's own positions?

| MLP input | Overall | Text-fixed | Diagram-only | Absolute |
|---|---|---|---|---|
| True coordinates (ceiling) | 0.98 | 0.99 | 0.97 | 1.00 |
| Positions decoded from patches (L16) | 0.96 | 0.98 | **0.92** | 1.00 |
| Positions decoded from name tokens, IT (L16) | 0.86 | 0.92 | **0.75** | 0.95 |

### Direct answers by question type (image only, the model's best case)

| Diagram-only question | First token acc (AUC) | Forced answer acc (AUC) |
|---|---|---|
| longer | 0.53 (0.60) | 0.57 (0.63) |
| same side | 0.50 (0.57), says Yes 99 % | 0.52 (0.60) |
| acute | 0.49 (0.50) | 0.50 (0.53) |
| inside | 0.66 (0.72) | 0.65 (0.73) |
| between | 0.79 (0.93) | 0.67 (0.93) |
| *absolute above / left* | *0.92 / 0.87* | *0.89 / 0.81* |

With image+text every diagram-only type is at chance and the model says Yes ≈100 % of the time.

### What this means
1. **Absolute position: represented and grounded.** Each point's image position is in the vision
   tokens (position embedding) and is copied onto the point's *name* in the text, tracking the picture.
2. **Relative geometry the picture decides: not computed before answering.** The ingredients
   (positions) are there and an MLP can combine them (0.92), but the final-token state does not
   contain the relation (0.54 with text, 0.64 without) and direct answers are at chance for longer,
   same side and acute. Local, salient relations (between, inside) are partly available.
3. **Text suppresses the picture.** Adding the description lowers diagram-only decodability
   (0.64 → 0.54) and even absolute decodability (0.96 → 0.87).
4. **Answers are biased, not always uninformed.** For absolute questions with image+text the model's
   Yes−No score ranks correctly (AUC 0.87) while accuracy is ~0.53 because it says Yes 95–99 % of the
   time; for diagram-only facts both the probe and the answer are at chance.

### Failures and caveats
- **P3 distance probe failed**: an unregularised 4096×32 map overfits; even on patch states it reaches
  only ≤0.25 Spearman although positions decode at R² 0.98. Excluded from conclusions (files in
  `results/superseded/`). The composition control answers the same question.
- Canonical coordinates are a nonlinear function of several points' positions; low P2 means "no
  explicit shape frame", not "the information is absent".
- "Not computed" = not *linearly* decodable at the decision token; a nonlinear probe there is untested.
- All direct-answer results are without reasoning; see [04](04_reasoning_v2.md).

Result files: [`results/02_v2_points/`](../results/02_v2_points/), [`results/02_v2_questions/`](../results/02_v2_questions/).
