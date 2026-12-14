# Limitations, known failures, next steps

## What is *not* established
- **One model family, one prompt format.** Everything is Qwen3.5-9B (instruct, plus the base checkpoint
  for topic 2 in [06](06_base_vs_instruct.md)) with a single Yes/No prompt. Smaller
  same-architecture models (4B / 2B / 0.8B) are the planned size sweep; larger models were ruled out
  for this phase.
- **"Not used / not computed" means "not linearly decodable at the decision token".** A nonlinear probe
  on the final-token state has not been run.
- **Direct answers vs reasoning.** Most "at chance" statements in topic 2 concern direct answers. With
  thinking the model does better wherever the sufficient modality is alone ([04](04_reasoning_v2.md)),
  but most relative chains were budget-forced at 6,144 tokens; a larger budget is untested.
- **Synthetic, clean diagrams.** Black-on-white renders with one font; no textbook clutter, no
  not-to-scale figures.
- **C4 (primitives early, relations late) is untested**; the image-token features under each point are
  saved for it.

## Known failures
- **Distance (structural) probe P3**: overfits in 4096-d (≤0.25 Spearman even where positions decode at
  R² 0.98). Needs PCA/low-rank or strong regularisation. Excluded from conclusions.
- **First v2 point-probe run** reported R² for text-fixed canonical positions, which have ~0 variance
  (meaningless, −10³¹); replaced by RMSE. Kept in `results/superseded/` for transparency.
- **Free generation truncation**: v1 at 1,536 tokens truncated 70 % of image+text chains (rerun at
  4,096: 43 %); v2 thinking at 6,144 leaves most relative chains unfinished, handled by budget forcing.

## Next steps
0. **Larger thinking budget** (e.g. 16k) on the image-only and image+text diagram-only items to see
   whether naturally finished accuracy (0.88 image-only) holds at scale.
1. **Size sweep** on Qwen3.5-4B / 2B / 0.8B with the cheap point-level probes (P1, blank patch,
   composition) and question probes.
2. **Causal position editing**: shift a point's decoded position along the P1 direction at its name
   token and test whether "Is D left of A?" flips (and whether relative answers change consistently),
   against random directions.
3. **Conflict and not-to-scale diagrams**: text and picture disagree; does the representation follow
   the text (as topic 2 suggests)?
4. **C4**: relation probes on image-token states vs final-token states per layer.
5. **Fix P3** and add a nonlinear final-token probe.
