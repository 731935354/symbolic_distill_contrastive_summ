# s341418 contribution statement

## E1 — main assigned contribution: MLE size/resource study

The assigned design is an independent human-reference MLE comparison of FLAN-T5-small
and FLAN-T5-base under the shared fixed budget, plus a source-length analysis.
Implementation: `data.py`, `method.py`, `evaluation.py`, `metric_worker.py`, `analysis.py`
and the reproducible CLI/configuration. Teacher summaries are excluded from MLE targets;
development AlignScore alone selects the checkpoint.

Executed on 6 December 2026: 300 optimizer updates per size, six development evaluations
per size, 819 generated/scored test summaries per size and measured resource intervals.
Selected updates: small 150, base 50. Mean AlignScore: 0.7673/0.8112; ROUGE-L:
0.3659/0.4078. Base improved the seven measured quality scores with increased memory,
model size and generation time. Source-length groups contain 692/116/11 test examples;
the longest group is too small to support a broad truncation claim.

Evidence: [E1 table](analysis/e1_results.csv), [source lengths](analysis/source_length.csv),
[figure](analysis/mle_size_comparison.pdf), both `runs/flan-t5-*/seed-42/` directories,
and the genuine command logs. Implementation commits: `9098491` and `94639ac`.

## E2 — main assigned contribution: MLE preference/difficulty study

The assigned design compares full-summary conditional log likelihood, with valid-token
normalization, fixed tie tolerance, word-edit groups, signed length-difference groups,
and dialogue-cluster bootstrap intervals. `evaluation.py` implements likelihood scoring;
`analysis.py` implements the grouped/paired analyses.

Executed: all 60 held-out pairs for each selected frozen checkpoint. Positive-label
preference was 53/60 for small and 56/60 for base; the paired difference was 0.05 with
a 95% cluster interval of [0.00, 0.10]. Three lowest-gap pairs per size were inspected
against their dialogues in the AI-assisted source review. The examples expose factual
corruptions and some intended-positive ambiguity. They do not constitute a human audit.

Evidence: [E2 table](analysis/e2_results.csv), [difficulty groups](analysis/mle_difficulty.csv),
[paired differences](analysis/paired_size_difference.json),
[source-based examples](analysis/examples_review.md), and each run's `stress_scores.jsonl`
and `stress_summary.json`. Original intended labels were retained.

## Assistance, authorship and student sign-off

AI prepared the code and documentation, executed the local experiments and validation,
and drafted the qualitative interpretations at s341418's request. The study's role and
fixed settings follow the agreed team plan. This document does **not** attest that the
student has already independently reviewed the implementation, performed the runs manually,
or completed the oral preparation. s341418 must review and amend the statement to describe
their actual personal design decisions, understanding and contribution before submission.

Main assigned ownership is the MLE component of both extensions. No ownership is claimed
over teammates' methods, their human audit, or the original paper/evaluator implementations.
Shared report assembly and the professor's final contribution-page format remain team work.
