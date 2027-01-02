# Individual contribution: s364094

**E1.** I was responsible for MarginContrast. I trained FLAN-T5 small and base in Google Colab, checked that the saved small checkpoint reproduces its summaries after reloading, generated and scored the 819 test summaries for both sizes, and compared quality and cost. I also ran the shared Frozen benchmark for both sizes: test summaries, quality scores and resources.

**E2.** I ran the stress test on the 60 held-out pairs for both sizes. My analysis covers the margin table, the gap and training figures, the lowest-gap pairs, and the comparison with SeqDistill showing that the margin loss widened the gap but corrected few errors. I also ran the stress test on the two frozen models.

**Use of AI.** I used Claude as an assistant throughout this work, including for the code and testing. I ran all experiments and produced all reported measurements in my own Colab sessions. The evaluator wrappers come from s341418's package.
