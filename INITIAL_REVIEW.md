# Initial Code Review

Reviewed at commit `d29d2bc`. This is a static code and data review; training and tests were not run.

## Project structure

- `finetuning/` implements standard sequence-to-sequence fine-tuning for MLE and SeqDistill.
- `margin_contrast/` trains with reference-summary likelihood plus a margin between generated positive and negative summaries.
- `pair_contrast/` adds a contrastive loss over pooled decoder representations alongside the summary-generation loss.
- `evaluation/` contains AlignScore and UniEval wrappers. The README describes G-Eval as a separate evaluation step.

## Data included

- `data/samsum_contrast_200.jsonl` contains 200 examples with `dialogue`, `reference_summary`, and three generated positive/negative summary pairs under `summaries`.
- `data/samsum.test.json` is JSON Lines containing 819 SAMSum test records with `id`, `text`, and `summary` fields.
- The repository does not include the original training and validation splits or a separate contrastive development set, so its included data alone is insufficient to reproduce the documented training runs.
- The baseline expects flat `text` and `summary` columns; the contrastive data uses a nested schema and needs conversion before baseline/SeqDistill training.

## Issues to resolve before running

1. `finetuning/run_summarization.py:55` imports `src.finetuning.trainer`, but this checkout has no `src/` directory.
2. `margin_contrast/margin_contrast_models.py:11` imports `print_gpu_usage` from a missing `utils` module. This import appears unused elsewhere in the repository.
3. The SAMSum branches in `evaluation/align_score.py:48` and `evaluation/unieval.py:55` call `json.load`, which expects one JSON document. The included test file is JSON Lines, so these branches cannot read it as supplied.
4. The MarginContrast README command uses the literal `{OUTPUT_DIR}` placeholder at `README.md:77`. The PairContrast example appends `.jsonl` to `C_DEV_FILE` at `README.md:118`, which can duplicate the extension.
5. The README only specifies `transformers==4.30.2`; there is no complete dependency file, despite imports of other libraries throughout the scripts.

## Reproducibility notes

- The custom trainers generate and save test summaries at each evaluation interval. Use validation results alone for checkpoint and hyperparameter selection.
- The repository LICENSE specifies Apache-2.0; the downloaded paper appendix identifies MIT. Confirm which license should govern the project materials.
