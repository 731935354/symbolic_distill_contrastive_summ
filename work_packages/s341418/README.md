# s341418 — independent MLE study

This package implements the s341418 assignment in [PROJECT_PLAN.md](../../PROJECT_PLAN.md).
It uses standard FLAN-T5 small/base backbones and human-reference cross-entropy, with
independent data preparation, training, generation, evaluation and both extension analyses.
Read [RESULTS.md](RESULTS.md) for the completed measured study and [status.md](status.md)
for command status. Both final runs and package acceptance checks passed on 6–7 December
2026. A pilot is not a final experiment. Student review and group assembly remain.

## Files and ownership

- `data.py`: immutable input checksums, exact-overlap exclusion, deterministic 159/20/20 split, human-only MLE view.
- `method.py`: token-weighted MLE, seeded sampling, six development evaluations, checkpoint selection/reload, generation and full-target likelihood scoring.
- `metric_worker.py`, `evaluation.py`: isolated official AlignScore/UniEval adapters, ID-aligned ROUGE and exports.
- `analysis.py`: source-length groups, factual-error difficulty groups, dialogue-cluster bootstrap, paired size differences and figures.
- `validation.py`, `test_package.py`: acceptance checks and isolated synthetic unit fixtures.
- `config.json`, `assets.lock.json`, `split_manifest.json`: experiment settings and provenance.
- `run.py`: the command interface agreed in the team plan.

No import, checkpoint or generated dataset from another student is required. Upstream
research/code and evaluator sources are attributed in [method_notes.md](method_notes.md).
Only this directory is owned by s341418.

## Environment setup

### Reproducing from a fresh GitHub checkout

Published `runs/` and `pilot/` directories contain measured reference exports, while
their large checkpoints are intentionally absent. Before rerunning the experiments
in a **fresh clone**, move those exports into a reference directory so the commands
can create new run directories. Existing run configurations are deliberately protected
against silent overwrites.

```bash
git clone --branch main https://github.com/kamyarfaz/symbolic_distill_contrastive_summ.git rawr-mle-reproduction
cd rawr-mle-reproduction
RAWR_PACKAGE=work_packages/s341418
mkdir "$RAWR_PACKAGE/reference_artifacts"
mv "$RAWR_PACKAGE/runs" "$RAWR_PACKAGE/reference_artifacts/runs"
mv "$RAWR_PACKAGE/pilot" "$RAWR_PACKAGE/reference_artifacts/pilot"
```

Then follow environment setup, prepare, pilots and final runs below. Compare new
exports with the saved references and review the new interpretations/report. Full
acceptance checks require the locally retrained checkpoints; a clone containing only
published metrics cannot pass the checkpoint-hash checks. To inspect the published
results without reproducing them, simply read `RESULTS.md` and the tracked exports.

Run commands from the repository root. Python **3.11** is used because the released
Transformers 4.30.2/tokenizers 0.13.3 stack predates the system's Python 3.14.
Use an isolated environment; do not install these packages into a system or teammate environment.

```bash
RAWR_PACKAGE=work_packages/s341418
conda create --prefix "$PWD/$RAWR_PACKAGE/.venv" python=3.11.18 pip -y
RAWR_PYTHON="$PWD/$RAWR_PACKAGE/.venv/bin/python"

# CUDA build used for the RTX 2080 Ti. For CPU-only execution use the official
# CPU wheel index instead, and record the changed runtime in the experiment.
"$RAWR_PYTHON" -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124
"$RAWR_PYTHON" -m pip install -r "$RAWR_PACKAGE/requirements-alignscore.txt" -r "$RAWR_PACKAGE/requirements-unieval.txt"
"$RAWR_PYTHON" -m pip install https://github.com/explosion/spacy-models/releases/download/en_core_web_sm-3.7.1/en_core_web_sm-3.7.1-py3-none-any.whl
"$RAWR_PYTHON" -c "import nltk; nltk.download('punkt'); nltk.download('punkt_tab')"
"$RAWR_PYTHON" "$RAWR_PACKAGE/setup_assets.py"
"$RAWR_PYTHON" "$RAWR_PACKAGE/run.py" doctor
```

`requirements.lock.txt`, when present, records the complete installed environment used
for the runs. Install the matching PyTorch wheel first, then that lock to reproduce the
resolved dependencies. `setup_assets.py` checks out the two pinned official evaluator
sources and downloads model weights/configuration/tokenizer files at locked Hugging Face
revisions. Assets and environments are ignored by Git. Downloads use public repositories;
no API generation key or paid service is required. The initial download is several GB.

The official AlignScore source is imported directly from its pinned checkout. Its original
package metadata restricts Torch to versions below 2. This package uses an explicitly
recorded **Torch 2.6 / Lightning 1.9.5 compatibility adaptation**, with actual pilot checks;
it does not claim an unchanged author environment. The worker verifies the official
checkpoint SHA-256 before permitting Lightning to load its non-tensor hyperparameters.
It passes the pinned local RoBERTa path through checkpoint loading. UniEval is also loaded
from the pinned checkout and uses its pinned local summarization checkpoint, with batch size 1.

Separate evaluator environments are supported if needed. Install the relevant requirements,
spaCy/NLTK assets and source checkouts in each, then set the interpreter explicitly:

```bash
export RAWR_ALIGNSCORE_PYTHON=/absolute/path/to/alignscore-environment/bin/python
export RAWR_UNIEVAL_PYTHON=/absolute/path/to/unieval-environment/bin/python
# Without these variables the worker uses the same interpreter as run.py.
```

These are interpreter locations, not additional services. Four CPU threads are used by
default; override with `RAWR_CPU_THREADS` and record the setting. The actual hardware and
software are saved in run metadata.

## Prepare and validate

```bash
RAWR_PACKAGE=work_packages/s341418
RAWR_PYTHON="$PWD/$RAWR_PACKAGE/.venv/bin/python"
"$RAWR_PYTHON" "$RAWR_PACKAGE/run.py" prepare --data-root data
"$RAWR_PYTHON" "$RAWR_PACKAGE/run.py" check --stage data
"$RAWR_PYTHON" -m pytest -q "$RAWR_PACKAGE/test_package.py" "$RAWR_PACKAGE/test_status.py"
```

Both input files are JSON Lines. One augmented dialogue (row 38, corresponding to test
ID `13809894`) is excluded. Hashes/counts must match the team plan exactly. MLE training
receives only the normalized dialogue and its human reference; it does not receive the
teacher summaries or error explanations. Test sources are used only for the prescribed
exact-overlap removal, and test references are not used in training or selection.

## Pilot first

```bash
"$RAWR_PYTHON" "$RAWR_PACKAGE/run.py" pilot --model small --seed 42 --device cuda:0
"$RAWR_PYTHON" "$RAWR_PACKAGE/run.py" pilot --model base --seed 42 --device cuda:0
```

Each pilot performs two optimizer updates on eight training dialogues, selects its
checkpoint on two development dialogues, reloads it, generates/scores development outputs
and evaluates six development contrast pairs. All artifacts stay under `pilot/` and are
excluded from final analyses. The two steps deliberately provide execution evidence, not
an estimate of final model quality. Use `--device cpu` for a CPU pilot if GPU execution fails.
A known NVML warning does not by itself establish that CUDA computation is unavailable;
`doctor` plus an actual forward/backward check are stronger evidence.

## Required final runs

Run the following block once with `RAWR_MODEL=small`, then again with `RAWR_MODEL=base`.
The commands use the same public initial checkpoint, not a pilot-fine-tuned checkpoint.

```bash
RAWR_MODEL=small
"$RAWR_PYTHON" "$RAWR_PACKAGE/run.py" train --model "$RAWR_MODEL" --seed 42 --device cuda:0
"$RAWR_PYTHON" "$RAWR_PACKAGE/run.py" predict --model "$RAWR_MODEL" --seed 42 --split test --device cuda:0
"$RAWR_PYTHON" "$RAWR_PACKAGE/run.py" score --model "$RAWR_MODEL" --seed 42 --metric alignscore --device cuda:0
"$RAWR_PYTHON" "$RAWR_PACKAGE/run.py" score --model "$RAWR_MODEL" --seed 42 --metric unieval --device cuda:0
"$RAWR_PYTHON" "$RAWR_PACKAGE/run.py" score --model "$RAWR_MODEL" --seed 42 --metric rouge --device cpu
"$RAWR_PYTHON" "$RAWR_PACKAGE/run.py" stress --model "$RAWR_MODEL" --seed 42 --device cuda:0
```

There are 300 optimizer updates per size, eight dialogues per effective batch, valid-token
CE averaging, AdamW at 3e-5 and development AlignScore at steps 50/100/150/200/250/300.
Only the earliest checkpoint with maximal development AlignScore can be selected. Negative
results are valid results. Never retune after looking at test/stress outcomes.

A stopped training run can resume from its last saved development interval using the same
command plus `--resume`; if a metric failed after checkpoint saving, that evaluation is
retried before training continues. Saved sampler, optimizer, scheduler and random states
are restored. Run settings/hardware mismatches fail instead of silently mixing runs.
A failed prediction command has not published a completed prediction file; rerunning it
regenerates the whole final generation interval. Completed prediction/metric files are reused
only with matching provenance. An interruption can make training runtime incomplete; the
resource note records this and such timings should not be used for a clean speed ranking.

## Analyze and finish the written evidence

```bash
"$RAWR_PYTHON" "$RAWR_PACKAGE/run.py" analyze --seed 42
"$RAWR_PYTHON" "$RAWR_PACKAGE/run.py" check --stage complete
```

Analysis requires both final runs. It writes:

- `analysis/e1_results.csv`, `analysis/e2_results.csv`;
- `analysis/source_length.csv` for <=256, 257–512 and >512 source tokens;
- `analysis/mle_difficulty.csv` for edit-distance bins and signed summary-length difference;
- `analysis/mle_size_comparison.pdf` and `.png`;
- `analysis/examples_to_review.md`, containing the three lowest-gap pairs per size;
- `report.generated.tex`, with numeric facts taken only from genuine run exports.

Finish the source-based interpretations in `analysis/examples_review.md`, integrate the
verified generated text into `report.tex`, and finalize `contribution.md`. Generated templates
containing `PENDING` are not completion evidence. Re-running analysis preserves the reviewed
files. All confidence intervals resample complete dialogue clusters (2,000 draws, seed 2026),
and base-minus-small differences use paired samples. E2 measures agreement with intended
teacher labels, not human-verified factual accuracy or training-seed robustness.

## Reproduction and deliverables

Each final run directory contains configuration, dev history, logs, selected-checkpoint
hashes, 819 predictions, seven per-example quality scores, resource totals, 60 pair scores
and the E2 summary. Checkpoints are ignored by Git and can be recreated with the commands
above from the unchanged public inputs and locked assets. They remain locally available
under `runs/flan-t5-<size>/seed-42/checkpoints/`; this path alone is not the reproduction method.

Use `run.py status` for a concise evidence-based snapshot and `logs/commands.jsonl` for
command outcomes. The snapshot reads deadlines directly from the repository's current
`PROJECT_PLAN.md`, counts saved E1/E2 rows, reports local checkpoint availability and
shows the latest recorded full acceptance outcome. Refreshing status does not rerun
experiments or establish a new acceptance result. Personal review notes outside the
`BEGIN AUTOMATED STATUS` / `END AUTOMATED STATUS` markers are preserved; an unmarked
legacy file is retained beneath the new snapshot rather than discarded.

Progress reviews in the owner's Codex chat are scheduled every six hours under
`dnlp-s341418-progress-check`. This is a local chat automation, not a GitHub Action or
a dependency needed to reproduce the package. `check --stage complete` intentionally exits nonzero while experiments,
required analyses or report interpretations are missing. Unit-test fixtures are kept in
temporary directories and are never exported as experiment results.

See [oral_notes.md](oral_notes.md) for explanations to study. The final student contribution
and oral understanding require your own review of the code, evidence and limitations.

## Sequential execution helper

After setup and data preparation, `execute.py` runs the same commands in sequence and
stores a separate log for every stage. It stops on the first failure and resumes identical
saved training states on the next invocation:

```bash
"$RAWR_PYTHON" "$RAWR_PACKAGE/execute.py" --phase pilots --device cuda:0
"$RAWR_PYTHON" "$RAWR_PACKAGE/execute.py" --phase experiments --device cuda:0
```

The `experiments` phase finishes by generating analyses. It does not silently mark the
student's written interpretation/review complete. Inspect `logs/pipeline_state.json` and
the listed stage log for progress. Do not start a second pipeline on the same package.
