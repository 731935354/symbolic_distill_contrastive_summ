# SeqDistill results · s351677

Both FLAN-T5 sizes completed 300 updates, six development evaluations, 819
generated test summaries and 60 stress-pair scores. Both runs used seed 42,
FP32 and the same Colab Tesla T4. The aggregate target counts across all 300
updates were 577 human, 580 teacher 0, 615 teacher 1 and 628 teacher 2 for
each size.

## E1 · summary quality, length and cost

| Metric | Small | Base |
|---|---:|---:|
| Selected optimizer update | 200 | 50 |
| Selected development AlignScore | 0.7220 | 0.8980 |
| Test AlignScore | 0.7630 | 0.8268 |
| UniEval coherence | 0.6149 | 0.8784 |
| UniEval fluency | 0.7752 | 0.8966 |
| UniEval relevance | 0.4589 | 0.7432 |
| ROUGE-1 F1 | 0.3781 | 0.4359 |
| ROUGE-2 F1 | 0.1586 | 0.2010 |
| ROUGE-L F1 | 0.3082 | 0.3551 |
| Mean generated words | 36.3 | 33.9 |
| Mean human reference words | 20.0 | 20.0 |
| Trainable parameters | 77.0M | 247.6M |
| Training including development | 9.1 min | 15.1 min |
| Generation of all 819 test summaries | 13.3 min | 17.8 min |
| Peak allocated training GPU memory | 1.65 GiB | 5.05 GiB |

Training times include generation and scoring on the development set.
Checkpoint writes, downloads and final test scoring are outside this timing.
Base scored higher on all seven test metrics. The mean generated summary was
longer than the human reference for both sizes. See the [length distribution](analysis/output_lengths.png)
and [per-example length ratios](analysis/output_length.csv). Forty-one Small
outputs and 22 Base outputs reached the 128-token generation limit.

The [learning curves](analysis/learning_curves.png) show that Base's
development AlignScore declined from 0.8980 at update 50 to 0.8118 at update
300 while training loss fell overall. Small peaked at update 200, at 0.7220.
Falling development AlignScore alongside improving training loss is consistent
with reduced generalization on this metric. The 20-dialogue development split
and single seed limit the conclusion.

At matched model sizes, the team's human-only MLE runs produced shorter
summaries on average: 18.5 words for Small and 20.0 for Base. Relative to MLE,
SeqDistill changed AlignScore by −0.0043 for Small and +0.0156 for Base, and
ROUGE-L by −0.0578 and −0.0527. The experiments used identical test IDs and
the same principal AlignScore settings. Training hardware and software differed.
These are descriptive comparisons of the two implementations. The length shift
may help explain some of the overlap drop. ROUGE alone measures text overlap.
[Team MLE results](https://github.com/kamyarfaz/symbolic_distill_contrastive_summ/blob/123d9063929b6aa8abb37ab4c5ce9e13a5b5e6ac/work_packages/s341418/RESULTS.md)

For test dialogue `13680782`, Small changed who commented on the rain and who
would ask Brian to collect the clothes. Base kept Boris as the person who
would tell Brian, although it omitted Maya's reason for wanting them brought in.
This illustrates one trade-off between factual attribution and coverage.

## E2 · preference for intended positives

| Metric | Small | Base |
|---|---:|---:|
| Intended-positive wins | 55/60 | 57/60 |
| Mean preference | 0.9167 | 0.9500 |
| 95% dialogue-bootstrap interval | [0.8333, 0.9833] | [0.9000, 1.0000] |
| Mean positive minus negative log likelihood | 0.5199 | 0.6335 |

Base had a larger mean likelihood gap by 0.1136 nats per token, with a paired
95% interval of [0.0726, 0.1525]. The corresponding preference difference was
0.0333 with an interval of [0.0000, 0.0833]. The observed two extra wins give
less decisive evidence than the mean gap.

Both models preferred the intended positive for all two low-edit and 11
medium-edit pairs. The five Small losses and three Base losses were in the
47-pair high-edit group. Both models won 20/23 when the negative was shorter.
Small won 32/34 when it was longer and Base won 34/34. The groups are small
and vary in what they change, so this is a descriptive association. The
[source-based review](analysis/examples.md) shows cases with false attribution,
unsupported details and an ambiguous teacher label.

The Markdown tables summarize the actual [E1](analysis/e1_results.csv) and
[E2](analysis/e2_results.csv) exports. E2 measures conditional model preference
for intended labels. It does not measure the factual accuracy of generated
summaries.
