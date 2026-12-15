# Topic 4 — Base vs instruct: does instruction tuning cause the findings?

## What we asked
Topics 2–3 used the instruct checkpoint Qwen3.5-9B. Are its properties — strong grounding of point
names to image positions, no relative geometry before answering, text suppressing the picture, the
Yes bias — products of instruction tuning, or already present after pretraining?

## Why this design
- **`Qwen/Qwen3.5-9B-Base`** has the identical architecture and config (vision config equal, no
  text-config differences), so only the weights differ.
- **Byte-identical inputs**: the instruct chat template is copied onto the base processor
  (`TEMPLATE_MODEL=Qwen/Qwen3.5-9B`, `load_processor` in `extract.py`), so prompts, image tokens and the
  forced-answer suffix are the same token sequences. Any difference is due to the weights.
- **Same dataset, features, probes and seeds** as topic 2 (v2, 24,000 items). Thinking mode (topic 3)
  is not applicable to a base model; the v1 pilot was not rerun (disk space).

Weight spot-check (4 tensors): a mid vision-encoder block is **identical**; the vision position
embedding differs by 0.7 % (relative norm), the vision→language merger by 4 %, a language-model MLP by
7 %. Instruction tuning mostly changed the language model.

## Outcomes

### Point-level probes (best layer)

| Readout | Instruct R² (within-pair) | Base R² (within-pair) |
|---|---|---|
| Name token → image position, image+text | 0.85 (0.88), L12; 0.76 at L4 | 0.83 (0.85), L20; 0.70 at L4 |
| Name token → image position, text only (control) | ≈0 | ≈0 |
| Image patch → position | 0.98 | 0.98 |
| Name token → canonical frame, image+text | 0.25 (−0.02) | 0.21 (−0.03) |
| Blank cells → position, L0 / L8 / L16 / L32 | 0.81 / 0.93 / 0.92 / 0.70 | 0.81 / 0.91 / 0.86 / 0.67 |

### Question probes (best layer) — accuracy (AUC)

| Condition | Model | Text-fixed | Diagram-only | Absolute | Pair acc diag / abs |
|---|---|---|---|---|---|
| Image + text | instruct | 0.86 (0.93) | 0.54 (0.55) | 0.87 (0.95) | 0.14 / 0.75 |
| | base | 0.86 (0.93) | 0.52 (0.53) | 0.82 (0.91) | 0.11 / 0.66 |
| Image only | instruct | 0.89 (0.96) | 0.64 (0.71) | 0.96 (0.995) | 0.35 / 0.93 |
| | base | 0.88 (0.95) | 0.62 (0.67) | 0.95 (0.99) | 0.31 / 0.90 |
| Text only | instruct | 0.86 (0.93) | 0.50 | 0.50 | 0 / 0 |
| | base | 0.87 (0.94) | 0.50 | 0.50 | 0 / 0 |

Text suppression of the picture is present in both and *larger* in base for absolute facts
(image only → image+text: diagram-only 0.64→0.54 instruct, 0.62→0.52 base; absolute 0.96→0.87 instruct,
0.95→0.82 base).

### Composition control (MLP on decoded positions, layer 16)

| Positions decoded from | Instruct: fixed / diag / abs | Base: fixed / diag / abs |
|---|---|---|
| image patches | 0.98 / 0.92 / 1.00 | 0.98 / 0.90 / 1.00 |
| name tokens (image+text) | 0.92 / 0.75 / 0.95 | 0.91 / 0.73 / 0.94 |
| true coordinates (ceiling) | 0.99 / 0.97 / 1.00 | same |

### Direct answers

| Condition, readout | Instruct: fixed / diag / abs (abs AUC) | Base: fixed / diag / abs (abs AUC) |
|---|---|---|
| Image+text, first token | 0.51 / 0.50 / 0.53 (0.87) | 0.50 / 0.50 / 0.51 (0.83) |
| Image+text, forced answer | 0.73 / 0.51 / 0.57 (0.86) | 0.71 / 0.51 / **0.69** (0.84) |
| Image only, first token | 0.77 / 0.53 / **0.90** (0.97) | 0.77 / 0.53 / 0.75 (0.96) |
| Image only, forced answer | 0.81 / 0.55 / 0.85 (0.97) | 0.55 / 0.52 / 0.88 (0.96) |

- The image+text **Yes bias is already in the base model** (first token says Yes 98–100 % on
  diagram-only and absolute questions), so it is not created by instruction tuning.
- Base answers have different, sometimes opposite, biases: after "The answer is" with image only it
  says **No** 88–98 % of the time on diagram-only questions (all types except "between", 53 %), and its
  text-fixed forced accuracy drops to
  0.55 (AUC still 0.86).
- By type (image only), base mirrors instruct: longer, same side and acute at chance (AUC 0.46–0.57);
  between best (forced 0.82, AUC 0.86); inside partly (AUC 0.68).

## Conclusion
Scope: this compares representations (probes) and **direct answers only** — no reasoning. The topic-3
reasoning findings (text hurting picture-decided facts under thinking mode) are measured on the instruct
model only; testing them on the base model would need a different protocol (e.g. a step-by-step
completion prompt).

Within that scope, every qualitative finding of topic 2 is **already present in the base model**: point names bound to
image positions from early layers, no shape-level frame, picture-only relative facts at chance at the
decision token although computable from decoded positions, text suppressing picture use, and a
Yes-biased direct answer with image+text. Instruction tuning gives small, consistent gains in what is
decodable (+0.02 grounding R², +0.05 absolute facts with text, +0.01–0.03 diagram-only) and a cleaner
picture-only absolute answer (first token 0.90 vs 0.75), but neither creates nor closes the gap between
having positions and computing relations.

Result files: [`results/04_base_v2/`](../results/04_base_v2/).
