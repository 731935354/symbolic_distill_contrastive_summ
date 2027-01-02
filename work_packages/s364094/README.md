# s364094: MarginContrast

Fine-tuning FLAN-T5 small and base on 159 SAMSum dialogues with cross-entropy plus a margin loss that pushes correct summaries above corrupted ones.

| File | Content |
| --- | --- |
| `MarginContrast_s364094.ipynb` | All code, in order, with outputs |
| `run.py` | The same code as a command line tool |
| `method_notes.md` | Loss, deviations from the plan, limitations |
| `analysis/` | Result tables, margin table, figures, failure analysis |
| `runs/flan-t5-*/seed-42/` | Logs, test summaries, per-example scores, stress scores |
| `check_results.py` | Recomputes the reported averages from the saved files |
| `report.tex`, `contribution.md`, `status.md` | Report text, contribution statement, current status |

## Results

| | small | base |
| --- | --- | --- |
| AlignScore | 0.779 | 0.839 |
| UniEval coherence / fluency / relevance | 0.694 / 0.802 / 0.508 | 0.878 / 0.882 / 0.724 |
| ROUGE-1 / 2 / L | 0.414 / 0.179 / 0.338 | 0.469 / 0.226 / 0.380 |
| Prefers the correct summary (60 pairs) | 0.917 [0.833, 0.983] | 0.967 [0.917, 1.000] |
| Mean gap | 0.647 [0.511, 0.783] | 0.748 [0.614, 0.876] |
| All 3 correct above all 3 corrupted | 13 / 20 | 16 / 20 |
| Selected update | 250 | 50 |

## Check the results

```bash
python work_packages/s364094/check_results.py
```

## Reproduce

The results were produced with the notebook. `run.py` contains the same code as a command line tool.

**With the notebook:** open it in Google Colab with a T4 GPU and run all cells. It ends the training section with `full_run("base")` only, because small had already been trained. To train small as well, add `full_run("small")` before the reload check. Results are written to `MyDrive/dnlp_margincontrast`.

**With `run.py`:** run these from the repository root on a machine with a GPU. The model needs `transformers==5.24.1` and `torch`. The evaluators need a second environment with older libraries:

```bash
pip install transformers==5.24.1 uv
W=work_packages/s341418
uv venv --python 3.11 evalenv
uv pip install --python evalenv/bin/python torch==2.6.0 -r $W/requirements-alignscore.txt -r $W/requirements-unieval.txt "en_core_web_sm @ https://github.com/explosion/spacy-models/releases/download/en_core_web_sm-3.7.1/en_core_web_sm-3.7.1-py3-none-any.whl"
evalenv/bin/python -c "import nltk; nltk.download('punkt'); nltk.download('punkt_tab')"
evalenv/bin/python $W/setup_assets.py --assets roberta alignscore unieval
```

Then, for `small` and again for `base`:

```bash
R="python work_packages/s364094/run.py"
OUT=rerun
E=evalenv/bin/python

$R check --stage data
$R pilot   --model small --out $OUT --python $E      # optional short trial
$R train   --model small --out $OUT --python $E
$R predict --model small --out $OUT
$R stress  --model small --out $OUT
$R score   --model small --out $OUT --python $E --metric alignscore
$R score   --model small --out $OUT --python $E --metric unieval
$R score   --model small --out $OUT --python $E --metric rouge
```

After both models: `$R analyze --out $OUT`. Existing results are never overwritten, so a rerun needs its own `--out` folder.

`requirements-colab.txt` lists the exact library versions of the original runs.
