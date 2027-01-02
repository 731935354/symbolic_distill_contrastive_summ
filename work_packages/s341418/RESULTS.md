# s341418 — measured MLE results

Executed **6 December 2026** on one RTX 2080 Ti, float32, seed 42. Each size used 300 optimizer updates; the same 159/20/20 split and 819-item test set were used. This is the independent MLE package, not completion of the other four team packages.

## E1: quality and resources

All quality scores use a 0–1 scale. Resource intervals exclude downloads and model loading; training includes development evaluation and checkpoint I/O.

| Measurement | Small | Base |
| --- | ---: | ---: |
| AlignScore | 0.7673 | 0.8112 |
| UniEval coherence | 0.8049 | 0.9134 |
| UniEval fluency | 0.8855 | 0.9224 |
| UniEval relevance | 0.6135 | 0.7641 |
| ROUGE-1 F1 | 0.4407 | 0.4929 |
| ROUGE-2 F1 | 0.2048 | 0.2491 |
| ROUGE-L F1 | 0.3659 | 0.4078 |
| Parameters (millions) | 76.961 | 247.578 |
| Model weights (MiB) | 293.605 | 944.467 |
| Training including dev (minutes) | 5.260 | 7.421 |
| Development evaluation (minutes) | 2.469 | 2.946 |
| All 819 generations (minutes) | 6.411 | 8.958 |
| Generation seconds/example | 0.470 | 0.656 |
| Generated tokens/second | 56.477 | 43.590 |
| Peak allocated training GPU memory (GiB) | 1.603 | 4.939 |
| Peak allocated generation GPU memory (GiB) | 0.429 | 1.339 |

The development-selected checkpoints were **small step 150** and **base step 50**. Base scored higher on all seven automatic quality measures while using more memory, storage and generation time. This comparison does not isolate a causal effect of model size from differences between the public pretrained checkpoints.

The source groups contain **692 / 116 / 11** examples for `<=256 / 257–512 / >512` tokens. ROUGE-L declines across these groups for both models. The >512 group is small, and this grouping is not a controlled truncation ablation. Mean AlignScore does not follow the same monotonic pattern. See [source_length.csv](analysis/source_length.csv).

## E2: intended-label preference

| Measurement | Small | Base |
| --- | ---: | ---: |
| Intended positives preferred | 53/60 | 56/60 |
| Mean preference | 0.8833 | 0.9333 |
| 95% dialogue-cluster interval | [0.8000, 0.9667] | [0.8500, 1.0000] |
| Mean normalized likelihood gap | 0.4406 | 0.5573 |

Base minus small preference is **0.05**, with a paired 95% percentile interval **[0.00, 0.10]**. The interval reaches zero; do not describe the preference increase as an established positive effect. The mean-gap difference is **0.1167**, interval **[0.0730, 0.1607]**. Both use 2,000 resamples of the 20 dialogue clusters, keeping each dialogue’s three pairs together.

All preference failures occurred in the high-edit group (47 pairs); the low and medium groups have only two and eleven pairs. Preference for positives was lower when the negative was shorter (small 0.783, base 0.870) than when it was longer (0.941, 0.971). These are descriptive associations, not causal length effects. See [mle_difficulty.csv](analysis/mle_difficulty.csv).

The [source-based review](analysis/examples_review.md) covers the three lowest-gap pairs per size. It identifies speaker/relationship swaps, fabricated events and an ambiguous intended-positive claim about a speaker’s intention. These scores measure agreement with the dataset’s intended labels, not human-verified factual accuracy.

## Evidence and next steps

- [Final tables and figure](analysis/), [report fragment](report.tex), [contribution statement](contribution.md), [oral guide](oral_notes.md).
- Exact reproduction commands and dependency adaptations: [README.md](README.md).
- Unit-check evidence: [validation-final.txt](logs/validation-final.txt). Full acceptance: [completion-check.txt](logs/completion-check.txt).
- Delivery recheck on 12 December: [30 passing checks](logs/validation-2026-12-12.txt) and [full acceptance](logs/completion-check-2026-12-12.txt). These rechecks reuse the original experimental outputs; they are not new training or metric runs.
- Models/checkpoints remain local and ignored by Git; their hashes and exact retraining procedure are included.
- Student review and oral preparation remain necessary. Group peer review, shared IEEE report assembly, supervisor consultation and portal submission remain team work.

Limitations: 159 training dialogues, one seed, 20 stress dialogues, teacher-label noise, automatic metric errors, source/evaluator truncation and hardware-specific timing. No other methods or teacher API generations were added.
