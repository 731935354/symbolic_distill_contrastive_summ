# Method and reproduction notes

The source is a dialogue, and the target is uniformly sampled from four
indexed summaries each time that dialogue is drawn. The pool contains the
human reference and three teacher positives from GPT-3.5 Turbo. The targets
are text from the released dataset. The training code uses a seeded shuffle
of dialogue IDs on each pass and a separate seeded RNG for the target index.

For a dialogue and target, the model predicts the next token conditional
on the dialogue and the preceding gold target tokens. The loss is the mean
negative natural log probability of the gold tokens across eight dialogue
draws per optimizer update. EOS counts toward the loss and padding is
masked. One dialogue is processed at a time and each gradient is weighted
by its valid token count. All model parameters are trainable. AdamW uses
a learning rate of 3e-5 with linear decay, no warmup and a clipping norm
of 1.0. Bias and layer normalization weights are exempt from decay.

SeqDistill uses the same generation loss as the team's human-only MLE
condition with a different pool of targets. The project's 300-update
budget and 159 training dialogues are a low-data adaptation of the paper.
The source limit is 512 tokens, the training target limit is 128 tokens
and final generation uses four beams and at most 128 new tokens. Every
50 updates, development AlignScore determines checkpoint preference.

For E2, we score each full positive and negative candidate by the mean
log probability of its gold tokens conditional on the source (EOS included,
training target truncation disabled). Preference is 1, 0, or 0.5 according
to the sign of the positive-minus-negative gap, with a tie tolerance of
1e-8. A 2,000-repetition bootstrap resamples the 20 dialogue IDs and keeps
all three pairs together. The paired size comparison uses the same draws.

The fixed data and protocol follow the [team plan](../../PROJECT_PLAN.md).
The evaluator wrappers are adapted from the team's s341418 implementation.
The pinned official evaluators and model revisions are in
[`assets.lock.json`](assets.lock.json). The training implementation uses
the standard Hugging Face T5 backbone in Transformers 4.57.3. See
[Zhu et al., §3.1–3.2 and Appendix A.4](https://aclanthology.org/2025.coling-main.302/)
for the teacher and distillation method.
