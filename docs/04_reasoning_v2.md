# Topic 3 — Reasoning on v2: when do text and image help?

> Status: **interim**. The four generation shards were running when this was written; final tables
> are added by `scripts/analyze_think_v2.py` into `results/03_v2_reasoning/` and summarised below
> once available.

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

## Interim outcomes (936 of 1,408 generations, before forcing)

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

## Final outcomes
*(pending — filled in from `results/03_v2_reasoning/` when the run completes)*
