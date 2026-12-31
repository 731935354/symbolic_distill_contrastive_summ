# Frozen FLAN-T5 benchmark

The public FLAN-T5 small and base models, used without any training. Run by s364094.

| File | Content |
| --- | --- |
| `Frozen_baseline.ipynb` | All code, in order, with outputs |
| `runs/flan-t5-*/seed-42/` | Test summaries, per-example scores, stress scores, resources |
| `analysis/frozen_*` | Result tables, margin table, base-minus-small differences |
| `check_frozen.py` | Recomputes the reported averages from the saved files |

## Results

| | small | base |
| --- | --- | --- |
| AlignScore | 0.760 | 0.799 |
| UniEval coherence / fluency / relevance | 0.782 / 0.879 / 0.621 | 0.889 / 0.907 / 0.761 |
| ROUGE-1 / 2 / L | 0.442 / 0.201 / 0.365 | 0.482 / 0.244 / 0.403 |
| Prefers the correct summary (60 pairs) | 0.883 [0.800, 0.967] | 0.933 [0.867, 0.983] |
| Mean gap | 0.414 [0.300, 0.517] | 0.526 [0.411, 0.635] |
| All 3 correct above all 3 corrupted | 6 / 20 | 12 / 20 |
| Seconds per summary (Tesla T4) | 0.54 | 0.79 |

Base minus small on the 819 test summaries: AlignScore +0.039 [0.019, 0.059], ROUGE-L +0.038 [0.028, 0.048]. Brackets are 95% bootstrap intervals.

## Notes

- FLAN-T5's own training data includes the SAMSum training split, so "frozen" means no training in this project, not that the task is new to the model.
- The exact Hugging Face revision was not recorded. The stress scores match s360905's separate run, which used a pinned revision, to within 1e-5.

## Check the results

```bash
python work_packages/frozen/check_frozen.py
```

## Reproduce

Open the notebook in Google Colab with a T4 GPU and run all cells. Results are written to `MyDrive/dnlp_frozen`.
