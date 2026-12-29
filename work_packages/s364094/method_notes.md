# Method notes: MarginContrast (s364094)

## Loss

`S(y)` is the average log-probability per valid target token of summary `y`, given the dialogue. The end token is included, padding is excluded.

For each dialogue, one of the four correct summaries (human reference + three teacher positives) is drawn uniformly as the cross-entropy target `R`. The other three form `P`. The three corrupted teacher summaries form `N`.

```
gap  = min S(P) - max S(N)
loss = CE(R) + alpha * max(0, margin - gap)      alpha = 1, margin = 15
```

CE is averaged over all target tokens of the 8 dialogues in an update, the hinge over the 8 dialogues. `R` is removed from `P` by index, so two identical texts would stay distinct.

## Observations about the margin

- Scores are averages per token, so gaps are small: the largest pair gap on the stress set is 1.65. A margin of 15 is therefore never reached.
- The hinge was active for every training dialogue (`active_hinge_fraction` is 1.0 in every update). In practice the loss is `CE - gap + 15`, a constant push that never switches off.
- The margin was fixed by the team plan and was not tuned.

## Differences from the released code

- Standard Hugging Face T5 and a plain PyTorch loop, instead of the authors' custom model and trainer.
- Likelihoods are averaged over valid tokens only. The released trainer averages over the padded length.
- The dialogue is encoded once and the seven candidates are decoded against it.

## Deviations from the team plan

- The experiments were run in a Colab notebook, not through a `run.py` command-line interface.
- Library versions are those of Colab (transformers 5.24.1, torch 2.14.1, Tesla T4), not transformers 4.30.2. SeqDistill (s351677) used the same GPU and torch version with transformers 4.57.3. MLE and PairContrast used other GPUs, so timings must not be compared with them.
- The FLAN-T5 revision was not pinned: the current public version was loaded. The SHA-256 of both fine-tuned checkpoints is in `runs/*/seed-42/config.json`.
- Per-update dialogue IDs were not logged. They follow from the two seeds, `random.Random(42)` for dialogues and `random.Random(43)` for targets.
- The small model was trained on 25 December in an earlier session of the same notebook. Its cell output was not kept, but its full log is in `runs/flan-t5-small/seed-42/`.

## Limitations

- One seed, 159 training dialogues and 20 development dialogues. Checkpoint selection is noisy.
- SAMSum is among the training tasks in the public FLAN code, so FLAN-T5 has probably seen SAMSum training dialogues before. This is not a clean low-data setting.
- Preference on the stress set is agreement with the teacher's labels, not verified factual accuracy.

## Reused code

`alignscore`, UniEval and ROUGE are called through `metric_worker.py` and `setup_assets.py` from `work_packages/s341418`. `split_manifest.json` is identical to the one in that package.
