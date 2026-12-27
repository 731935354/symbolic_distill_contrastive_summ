# Individual contribution · s351677

Draft for the student to review before submitting.

**E1.** I owned the SeqDistill comparison of FLAN-T5-small and FLAN-T5-base
and its analysis of summary lengths, quality and compute use. I set up the
Colab T4 run, checked the evaluator preflight, ran both models, retained the
selected checkpoints in Drive and exported the results. My package records
the fixed four-target sampling procedure, the training settings, selected
checkpoints and test outputs for both sizes.

**E2.** I owned SeqDistill's comparison on the 60 held-out positive/negative
pairs, including token-normalized likelihood, edit and length groups,
dialogue-level uncertainty and the source-based failure analysis.

I used Codex to help implement and test the pipeline, troubleshoot Colab,
verify the exported results and draft the analysis and report. The reported
measurements came from my Colab runs. I am responsible for reviewing the
examples, understanding the method and confirming this statement before
submission.
