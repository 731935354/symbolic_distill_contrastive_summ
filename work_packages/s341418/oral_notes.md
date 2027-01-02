# What s341418 should be able to explain

1. **Task:** a dialogue goes in; a short summary supported by that dialogue comes out.
2. **Your method:** maximum-likelihood training increases the probability of tokens in the
   human reference. Unlike teammates' distilled/contrastive methods, it never trains on
   teacher-generated positive or negative summaries.
3. **Objective:** average negative log probability across valid human-target tokens. Teacher
   forcing supplies the preceding correct tokens. Padding is ignored; EOS is included.
4. **E1 contribution:** compare FLAN-T5 small/base with the same data and update budget;
   measure factuality, other quality dimensions and resources. Inspect short/long sources
   because the model sees at most 512 source tokens.
5. **E2 contribution:** give each frozen MLE model an intended positive summary and its
   corruption, and compare full-target length-normalized conditional likelihoods. Analyze
   lexical-edit and length groups. Fluency/frequency can favor a factual error even when
   the sequence is plausible; that is an explanation to investigate, not an assumed result.
6. **No leakage:** remove the known exact overlap; hold out 20 dev and 20 stress dialogues;
   select checkpoints on dev AlignScore; inspect test/stress only after selection is fixed.
7. **Metrics:** AlignScore is an automatic consistency proxy; UniEval measures coherence,
   fluency and relevance; ROUGE measures reference word overlap. Their meanings differ.
8. **Uncertainty:** three pairs from one dialogue are related. Resample 20 dialogue clusters,
   keeping each triplet together. Pair the resamples when comparing sizes. These intervals
   do not measure variation across training seeds.
9. **Limits:** 159 training dialogues, one seed, teacher-label noise, source truncation,
   imperfect metrics and hardware-dependent timings. Do not claim full-paper reproduction.
10. **Evidence:** locate your actual selected step, parameter count, metric values, failure
    examples, code changes and command logs. Explain negative results as carefully as gains.

Prepare approximately three minutes on your own work, then understand how the four other
methods/reference conditions contribute to the two common extensions. All five members
share the professor's overall 20-minute discussion. Review the real tables before giving
numeric answers; this guide deliberately contains no invented scores.

## Code walkthrough

- `data.py:mle_view` removes teacher material before optimization. The source-file
  overlap check uses dialogue text; test reference summaries never enter the loss or
  development checkpoint score.
- `method.py:backward_mle` weights each microbatch by its number of valid target
  tokens. Averaging eight microbatch means equally would implement a different
  objective when target lengths differ.
- `method.py:train` restores the optimizer, scheduler, sampler and random states
  on resume. It evaluates six checkpoints and breaks equal development scores by
  the earlier update. E1/E2 load the selected checkpoint, not automatically step 300.
- `evaluation.py:score_candidates` teacher-forces full candidates and averages
  float32 token log probabilities. It does not compare the text produced by beam search.
- `analysis.py:bootstrap` draws dialogue IDs with replacement and includes all
  three associated pairs. The same draw supports a paired comparison between sizes.

## Team integration still to do together

The independent package can finish before the group submission. On 23–24 December,
s341418 reviews s351677's completed package; on 28 December, s341418 helps check
and edit the shared problem statement/abstract. The supervisor discussion, final
IEEE page budget, group contribution page and official portal submission remain
team responsibilities. Rehearse on 29 December for the final internal delivery on
30 December. Follow the current `PROJECT_PLAN.md` if these dates change.
Do not describe this owner's package as the entire project.

## Actual results to study

- Small/base selected updates: **150/50**, after evaluating all six scheduled checkpoints.
- Test AlignScore: **0.767/0.811**; ROUGE-L: **0.366/0.408**. Base improved all seven
  automatic quality measures while using more parameters, memory and generation time.
- Generation: **0.470/0.656 seconds per example** on the same RTX 2080 Ti, float32,
  batch one, four beams; model loading and metric scoring are excluded.
- Intended-positive preferences: **53/60 and 56/60**. The paired five-percentage-point
  difference has interval **[0, 10] percentage points**, so avoid claiming a clearly
  positive preference effect. The mean likelihood-gap difference has interval
  **[0.073, 0.161]** and describes a different quantity.
- Source-length groups: **692/116/11** examples. Edit groups: **2/11/47** pairs.
  Explain why the smallest groups cannot support confident general conclusions.
- Explain Colin's speaker/cousin swap, Jackson's invented gaming career and the
  intended positive's unsupported statement about an intention to fail. Read all six
  interpretations in `analysis/examples_review.md`; do not memorize scores alone.
