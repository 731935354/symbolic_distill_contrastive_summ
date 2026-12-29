# s364094: MarginContrast

Fine-tuning FLAN-T5 small and base on 159 SAMSum dialogues with cross-entropy plus a margin loss that pushes correct summaries above corrupted ones.

| File | Content |
| --- | --- |
| `MarginContrast_s364094.ipynb` | All code, in order, with outputs |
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

1. Open the notebook in Google Colab with a T4 GPU.
2. The notebook ends the training section with `full_run("base")` only, because small had already been trained. To train small as well, add `full_run("small")` before the reload check.
3. Run all cells. Results are written to `MyDrive/dnlp_margincontrast`.

`requirements-colab.txt` lists the exact library versions. The evaluators run in a separate Python 3.11 environment that the notebook creates from the requirement files in `work_packages/s341418`.
