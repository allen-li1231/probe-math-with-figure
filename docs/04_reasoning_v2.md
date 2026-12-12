# Topic 3 — Reasoning on v2: when do text and image help?

> Status: **complete** (1,408 generations, 2026-12-12). Interim numbers from mid-run are kept at the
> end for the record.

## What we asked
Direct answers on diagram-only facts are at chance ([03](03_relative_vs_absolute.md)). Does explicit
reasoning recover them? And per question class: **when does adding the text help** (image+text vs
image only) and **when does the image help** (image+text vs text only)?

## Why this design
- **Thinking mode in every condition.** With thinking off only image+text reasons spontaneously
  (v1), which would confound "reasoning" with "modality". Qwen3.5's native thinking makes all
  conditions reason.
- **Same items across conditions** and **both renders of each fact**: for diagram-only facts the truth
  flips between renders, so "same answer for both renders" means the reasoning ignored the picture.
- **Text-only is run on identical input for both renders**, so any answer disagreement there is pure
  sampling noise — a built-in noise floor for the pair metric.

## How (`scripts/generate_v2.py`, `force_answer_v2.py`, `analyze_think_v2.py`)
- 64 programs; per program 2 diagram-only, 1 text-fixed and 1 absolute fact, each on both renders
  → 512 items. Conditions: IT and I for all; T for text-fixed and diagram-only (absolute is
  meaningless without the image). **1,408 generations**, sharded by program over 4 A5000s.
- Prompt as in topic 2; `enable_thinking=True`; Qwen-recommended sampling (temperature 0.6, top-p 0.95,
  top-k 20); budget 6,144 new tokens.
- **Budget forcing**: most relative chains did not finish within 6,144 tokens. Instead of a 3× longer
  run, unfinished chains get the saved thinking + "Considering the limited time by the user, I have to
  give the solution based on the thinking directly now. `</think>` The answer is" and Yes vs No is read
  from one forward pass (Qwen's thinking-budget recipe). Natural and forced answers are reported
  separately.
- Analysis: accuracy by condition × class × type; pair metrics (both right; same answer);
  text help = acc(IT) − acc(I), image help = acc(IT) − acc(T), with 95 % bootstrap CIs over programs;
  reasoning vs direct answers on the same items; strategy tags in the thinking (coordinates, figure
  references, assumptions, "cannot be determined").

## Outcomes

### Accuracy with thinking (512 items; unfinished chains budget-forced)

| Condition | Text-fixed | **Diagram-only** | Absolute | Finished naturally (fixed / diag / abs) | Median thinking tokens (abs) |
|---|---|---|---|---|---|
| Image only | 0.82 | **0.68** | **1.00** | 0.30 / 0.20 / 0.95 | 416 |
| Image + text | 0.80 | 0.53 | 0.91 | 0.07 / **0.004** / 0.59 | 3,552 |
| Text only | **0.90** | 0.47 (chance by design) | — | 0.02 / 0.00 / — | — |

Naturally finished chains are far more accurate than forced ones (image only, diagram-only: 0.88 on
49 finished vs 0.64 on 207 forced; all 84 naturally finished image+text chains were correct).

### Does the reasoning follow the picture? (same text, two drawings)

| Condition | Diagram-only: both drawings right | **Same answer for both drawings** | Absolute: both right |
|---|---|---|---|
| Image only | 0.43 | 0.51 | 1.00 |
| Image + text | 0.13 | **0.81** | 0.81 |
| Text only (identical input; sampling-noise floor) | 0.12 | 0.70 | — |

For diagram-only facts the truth flips between the two drawings, so a picture-reading model should
almost never give the same answer twice. With image+text the model gives the same answer **81 %** of
the time — more often than text-only does on *identical* inputs (70 %, pure sampling + forcing noise).
The reasoning ignores the picture as soon as the text is there.

### When does text help? (image+text − image only, 95 % bootstrap CI over programs)

| Class | Δ | CI | Verdict |
|---|---|---|---|
| Diagram-only | **−0.15** | [−0.21, −0.09] | text **hurts** (largest for same side −0.19, acute −0.21) |
| Absolute | **−0.09** | [−0.15, −0.05] | text **hurts**, and inflates thinking 416 → 3,552 tokens |
| Text-fixed | −0.02 | [−0.15, +0.09] | no gain over the picture alone |

Text alone is the best condition for text-fixed facts (0.90; T − I = +0.08, CI [−0.02, +0.17]), but
adding it *to* the picture never improved accuracy.

### When does the image help? (vs text only)

| Class | Image only − text only | Image+text − text only |
|---|---|---|
| Diagram-only | **+0.22** [+0.15, +0.29] | +0.07 [+0.02, +0.12] |
| Text-fixed | −0.08 [−0.17, +0.02] | **−0.10** [−0.21, 0.00] |

The image helps when the answer is only in the picture and no text competes; with the text present its
benefit on diagram-only facts shrinks to +0.07. When the text already decides the answer, adding the
image slightly hurts.

### Does reasoning help vs answering directly? (same items)

| Condition / class | Direct (first token / forced) | Thinking |
|---|---|---|
| Image only, absolute | 0.91 / 0.84 | **1.00** |
| Image only, diagram-only | 0.52 / 0.53 | **0.68** |
| Image + text, absolute | 0.52 / 0.56 | **0.91** |
| Image + text, text-fixed | 0.53 / 0.71 | 0.80 |
| Image + text, diagram-only | 0.50 / 0.52 | 0.53 |
| Text only, text-fixed | 0.64 / 0.73 | **0.90** |

Reasoning turns biased direct answers into correct ones whenever the needed information is in the
channel the model is "listening" to; it does nothing for diagram-only facts when the text is present.

### How it reasons (tags in the thinking)
- Text-only chains say the answer **cannot be determined / depends on the triangle** in 75 % of
  diagram-only cases (correctly), and assign coordinates in 97 %.
- Image+text chains recognise undeterminability only 34 % of the time; 74 % assign coordinates and 97 %
  assume a configuration ("assume…", "let's take…") — they build their own triangle instead of reading
  the drawn one.
- Image-only chains on absolute questions are short (median 416 tokens) and perfect.
- The "refers to the figure" tag fires on ~100 % of image chains (and 37–45 % of text-only ones), so it
  does not discriminate strategies and is not used for conclusions.

### Answer to the question
- **Text helps only when it alone decides the answer and no picture is given.** Added to a picture it
  never helped and hurt on everything the picture decides (diagram-only −0.15, absolute −0.09): it
  switches the model into symbolic/coordinate reasoning on an *assumed* triangle, makes chains much
  longer, and the picture is then ignored (same answer for both drawings 81 %).
- **The image helps when the answer is only in the picture and the text is absent** (diagram-only +0.22,
  absolute perfect). It does not help — slightly hurts — when the text already decides the answer, and
  its benefit almost vanishes once text is added.
- The two modalities do not integrate in reasoning either: each condition is best when only the
  sufficient modality is present.

### Caveats
- Most relative answers are budget-forced at 6,144 thinking tokens (98 % of relative image+text items); naturally
  finished chains are much more accurate, so a larger budget may raise the numbers, mostly for image only.
- Sampling (temperature 0.6) plus forcing gives a 30 % disagreement rate on identical inputs (text only);
  pair metrics should be read against that floor.
- 64 programs; per-type differences with n ≤ 28 have wide intervals ("between" has 2–4 items).

Result files: [`results/03_v2_reasoning/`](../results/03_v2_reasoning/) (`gen_final.jsonl.gz` holds all
1,408 thinking traces with natural and forced answers).

## Interim snapshot (936 of 1,408 generations, before forcing)

| Condition | Class | Finished within 6,144 | Correct (natural) | Mean thinking tokens |
|---|---|---|---|---|
| Image only | absolute | 0.94 | 0.94 | 1,080 |
| Image only | text-fixed | 0.28 | 0.27 | 5,295 |
| Image only | diagram-only | 0.18 | 0.15 | 5,647 |
| Image + text | absolute | 0.59 | 0.59 | 3,447 |
| Image + text | text-fixed | 0.07 | 0.06 | 5,943 |
| Image + text | **diagram-only** | **0.00** | 0.00 | 6,136 |

- When a chain finishes it is almost always correct; **finishing is the bottleneck**.
- **Text makes the model think longer and finish less**, even on absolute questions (3,447 vs 1,080
  tokens; 0.59 vs 0.94 finished).
- With image+text not a single diagram-only chain finished: the model works through the construction
  symbolically instead of reading the picture.

