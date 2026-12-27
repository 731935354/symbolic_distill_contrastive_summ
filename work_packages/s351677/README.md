# s351677 SeqDistill

Both model sizes start from independent public FLAN-T5 checkpoints. The full
study uses 300 optimizer updates per size, 20 development examples for checkpoint
selection, 819 final test dialogues and 60 held-out stress pairs.

Open [SeqDistill-clean.ipynb](SeqDistill-clean.ipynb) in Colab, select a GPU
runtime and choose **Run all**. The notebook embeds the training source and
downloads the fixed data and public weights. Setup installs the training
libraries and a separate Python 3.11 evaluator environment
with CUDA PyTorch 2.6 and Transformers 4.30.2. It loads the pinned public
evaluator assets, verifies the shared data and tests all three official metrics.
The notebook pins the team data commit to
`123d9063929b6aa8abb37ab4c5ce9e13a5b5e6ac`.

The measured results and their interpretation are in [RESULTS.md](RESULTS.md).
The [report fragment](report.tex) uses the citation key in [references.bib](references.bib).
The [contribution statement](contribution.md) is a draft for the student to confirm.

The notebook runs the following commands after setup. Run from the repository
root. Set `RAWR_METRIC_PYTHON` to the evaluator environment's Python, install its
`requirements-evaluation.txt` after installing Torch and run
`"$RAWR_METRIC_PYTHON" work_packages/s351677/setup_assets.py`. The notebook also
installs the English spaCy model and NLTK punkt and punkt_tab data.

```bash
python -m pip install -r work_packages/s351677/requirements.txt
python work_packages/s351677/run.py prepare --data-root data
python work_packages/s351677/run.py check --stage data
python work_packages/s351677/run.py preflight --metric-device cuda
for model in small base; do
  python work_packages/s351677/run.py train --model "$model" --seed 42 --device cuda --metric-device cuda || exit
  python work_packages/s351677/run.py predict --model "$model" --seed 42 --device cuda --split test || exit
  python work_packages/s351677/run.py stress --model "$model" --seed 42 --device cuda || exit
  for metric in alignscore unieval rouge; do
    python work_packages/s351677/run.py score --model "$model" --seed 42 --metric "$metric" --metric-device cuda || exit
  done
done
python work_packages/s351677/run.py analyze --seed 42
python work_packages/s351677/run.py check --stage exports
```

Use the same hardware for both sizes. Pass the same `--output-root` to each
experiment command to keep run folders somewhere else. Within a workspace, an
interrupted training command resumes from its last saved 50-update checkpoint.
Finished stages reuse their outputs. If runtime storage is temporary, download
the evidence before closing Colab. The notebook can optionally store both the
weights and the results in your Drive. The result archive excludes weights,
which can be regenerated with the commands above.

The [saved runs](runs/) were exported from Colab. To verify the inputs recorded
in the manifests, checkpoint selection, prediction IDs, score hashes and result
counts in the packaged evidence without weights, run:

```bash
python work_packages/s351677/review/verify_exports.py
```

The package's code matches the 13 source hashes recorded by both runs. The
manifest, checkpoint locations and checkpoint hashes are in the individual run
configurations. Use the export check above after training to check the actual
local checkpoints. This archive keeps only their metadata.

The method follows [Zhu et al., §3.2.1](https://aclanthology.org/2025.coling-main.302/)
and the [team's fixed-budget adaptation](../../PROJECT_PLAN.md#52--s351677-seqdistill-study).
One target is drawn uniformly from the human reference and three teacher
positives at each training draw. Pad tokens are masked from cross-entropy, and
the gradient is weighted by the number of valid target tokens in each
microbatch. Negatives enter only the paired scoring check. Shared split rules
and asset revisions follow the project plan and the MLE package's asset lock.
The metric worker adapts the team's s341418 wrappers for the pinned official
AlignScore-base and UniEval summarization evaluators. It runs in its own
environment. The training code uses Transformers 4.57.3, the version used in
the Colab smoke setup, with standard T5 model loading and decoding. The
development checkpoint with highest mean AlignScore wins, with ties going to
the earlier step. Test and stress generation start only after selection.

The `smoke` command remains available for a two-update trial. The full analysis
exports output-length statistics, an output-length figure, test metrics and
resources, and likelihood preference by edit distance and length. It resamples
whole dialogues for uncertainty intervals. The review packet contains the
three lowest-gap pairs for each model for source-grounded interpretation.
See the completed [example analysis](analysis/examples.md).
