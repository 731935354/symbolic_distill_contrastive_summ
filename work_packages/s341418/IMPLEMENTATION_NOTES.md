# Implementation and execution notes

## 6 December 2026

- Scope: only s341418's MLE package, under `work_packages/s341418/`.
- Eight-hour progress review created: `dnlp-s341418-progress-check`, active in this chat.
- Input preparation and checks passed: 159 train / 20 dev / 20 stress / 819 test;
  exactly one overlap excluded, matching the team protocol.
- First focused validation run: **21 passed**. See `test_package.py` and validation logs.
- Isolated Python 3.11 environment created. Torch 2.6.0+cu124 and Transformers 4.30.2.
- `nvidia-smi` cannot initialize NVML because kernel module 595.99.02 and NVML 595.112
  differ. The user offered to restore the local GPU.
- Subsequent **actual CUDA forward/backward execution succeeded on the RTX 2080 Ti**;
  the synthetic probe is recorded in `logs/gpu_probe.json`. No system driver was changed.
  NVML's warning alone did not establish that CUDA computation was blocked.
- Public model/evaluator assets are downloaded and pinned in `assets.lock.json`.
- The small pilot passed training, checkpoint reload, all three metrics and six dev pairs.
  Its first UniEval attempt found missing `prettytable`; version 3.12.0 was installed
  and added to the setup requirements. The successful retry is preserved in the log.
- Both real GPU pilots passed end to end. `logs/small.pilot.log` and `logs/base.pilot.log`
  preserve the commands and outcomes. The final experimental status is in `status.md`.
- Final experiments started at 18:59 UTC on 6 December. Implementation commit: `9098491`,
  pushed on the personal `work/s341418` branch. Model weights/environments are ignored.
- Pilot generation took about 0.28 s/example (small) and 0.42 s/example (base) on two dev
  examples; these are feasibility checks only. Complete 819-item intervals determine E1
  timings. Both packages fit the local RTX 2080 Ti; no compute blocker is currently observed.
- All 21 focused checks and `pip check` passed after installing the metric dependencies.

## Reproducibility limits

The package may be implementation-complete before experiments finish. Never treat
unit fixtures or the two-update development pilot as final evidence. Resource measurements
use PyTorch's allocated-memory counters and synchronized timing; these do not claim total
board memory or power measurements from NVML. See `method_notes.md` for dependency adaptations.

## Final measured delivery — 7 December 2026

- The sequential final pipeline completed at **19:37 UTC on 6 December**, about
  **37.9 minutes** after starting. No final-run restart or training failure occurred.
- Both sizes completed 300 updates, all six development evaluations, 819 generated
  test summaries, all seven quality scores and 60 held-out contrast scores.
- Selected checkpoints: small update 150; base update 50. Selection used development
  AlignScore only. Both final runs used the same RTX 2080 Ti, float32 and seed 42.
- Source-length tables, edit/length difficulty tables, paired bootstrap summaries,
  the compact figure, six source-based example interpretations, report fragment and
  contribution statement are present. See `RESULTS.md` for measured findings.
- Final focused validation: **21 passed** (`logs/validation-final.txt`); dependency
  check: **no broken requirements**. The full acceptance command returned `complete`
  for two models, 819 predictions per model and 60 stress pairs per model
  (`logs/completion-check.txt`). These checks were actually executed.
- The logs contain a tokenizer warning during the intentional *untruncated length
  measurement*. Model inputs are independently tokenized with truncation at 512;
  the warning does not mean overlength tensors were passed to the summarizer.
- The initial missing UniEval dependency was resolved before final experiments. CUDA
  completed both experiments despite the recorded NVML mismatch. No missing compute
  resource currently blocks this package; no driver changes were made by the agent.
- No additional training is required for the assigned baseline. A repeat on this
  machine took about 38 minutes for the full execution pipeline, excluding setup,
  download time and qualitative writing; this is a measured reference, not a guarantee.
- The implemented experimental package was completed ahead of its individual
  deadline. Student sign-off/oral preparation and shared peer review/report edits
  remain. The original delivery dates were superseded by the 8 December revision
  of `PROJECT_PLAN.md`; use that file's current schedule. The other four packages
  have not been assessed here.
- Professor requirements were rechecked against `Projects2026-2027.pdf`: report in
  English/IEEE LaTeX with the 4+3+1 page limits, distinct main contribution to both
  extensions, mandatory final contribution page and understanding of the full project.
  This package does not claim supervisor approval, final group submission or a grade.

## Status and delivery maintenance — 12 December 2026

- Reused the completed 6 December experiments and their original provenance.
- Corrected the CLI status generator to read the current team deadlines, report
  actual artifact counts/checkpoint presence, and retain the owner's review notes.
  The latest recorded acceptance check is displayed separately from the latest command.
- Updated current delivery/oral guidance for 22 December individual delivery,
  23–24 December peer review, recovery through 27 December, report assembly on
  28 December, rehearsal on 29 December and final delivery on 30 December.
- Changed the existing progress-review automation to every six hours. No duplicate
  automation or training pipeline was started.
- Executed `python -m pytest -q work_packages/s341418/test_package.py
  work_packages/s341418/test_status.py` with the package interpreter: **30 passed**
  in 5.57 seconds. Nine new status regressions cover changing plan dates, preservation
  of owner notes, missing/duplicate artifacts, absent plans and malformed markers.
  Evidence: `logs/validation-2026-12-12.txt`.
- Executed `run.py check --stage complete` again against the existing real artifacts:
  **complete**, two models, 819 predictions and 60 stress pairs per model. The check
  revalidated data, checkpoint hashes, development selection, output IDs/counts and
  numerical consistency. Evidence: `logs/completion-check-2026-12-12.txt` and the
  timestamped command journal. Training and evaluation metrics were not rerun.
- The package interpreter's `pip check` reported **no broken requirements**.
