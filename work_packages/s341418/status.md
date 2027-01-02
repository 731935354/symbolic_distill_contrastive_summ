<!-- BEGIN AUTOMATED STATUS -->
# s341418 MLE status

Snapshot updated: 2026-12-11T23:34:25.373676+00:00

## Current schedule

Source: [PROJECT_PLAN.md](../../PROJECT_PLAN.md); its current schedule takes precedence.

- **Individual packages due:** **22 December 2026, 18:00 Europe/Rome**
- **Recovery window for required fixes:** **25–27 December 2026**
- **Final deadline for the complete project:** **30 December 2026, 18:00 Europe/Rome**

## Experiment evidence

| Model | Training / local checkpoint | E1 metrics | E2 pair rows |
| --- | --- | --- | --- |
| small | trained; checkpoint present | complete; 819 predictions / 819 scores | 60 rows / 60 unique pairs (expected 60) |
| base | trained; checkpoint present | complete; 819 predictions / 819 scores | 60 rows / 60 unique pairs (expected 60) |

This snapshot reads saved metadata and row counts; it does not rerun training, metrics or acceptance checks.

## Latest recorded full acceptance check

{"time": "2026-12-11T23:33:57.354671+00:00", "argv": ["check", "--stage", "complete"], "status": "succeeded", "result": {"status": "complete", "models": 2, "predictions_per_model": 819, "stress_pairs_per_model": 60}}

## Latest command

{"argv": ["status"], "status": "succeeded", "result": {"status_file": "/home/k_faz/Desktop/DNLP/symbolic_distill_contrastive_summ/work_packages/s341418/status.md"}}

## Completion rules

- Code and automated checks do not substitute for the two real model experiments.
- Run `check --stage complete` to find missing outputs and report interpretations.
- Required pipeline and exact commands: [README.md](README.md).
- Current environment details and blockers: [IMPLEMENTATION_NOTES.md](IMPLEMENTATION_NOTES.md).
- The report and contribution statement must distinguish AI-assisted code from student-reviewed analysis.
<!-- END AUTOMATED STATUS -->

## Owner notes and delivery checklist — 12 December 2026

Progress checks run **every six hours** in the Codex chat under
`dnlp-s341418-progress-check`. The existing automation was updated on 12 December;
its reviews inspect evidence and do not start duplicate training.

Edit personal review notes below this heading. The CLI replaces only the marked
automated block above and preserves these notes.

- [x] Independent loader, fixed input hashes and disjoint 159/20/20 split.
- [x] Human-only MLE implementation, saved/reloaded small and base checkpoints.
- [x] E1: 819 predictions and all seven quality scores per size; resource and source-length tables.
- [x] E2: 60 pairs per size; edit/length groups, dialogue-cluster intervals and six qualitative interpretations.
- [x] Figure, 239-word LaTeX report fragment, contribution statement, reproduction and oral notes.
- [x] The 7 December validation recorded 21 passing checks and full acceptance.
- [x] On 12 December, all 30 checks passed, including nine status regressions;
  full acceptance passed again against the saved real checkpoints and outputs.
  See [validation](logs/validation-2026-12-12.txt) and
  [acceptance](logs/completion-check-2026-12-12.txt).
- [ ] s341418 personally reviews the implementation, evidence and contribution statement for oral defense.
- [ ] Peer review on 23–24 December: s341418 reviews s351677's delivered package.
- [ ] Shared report edits on 28 December; archive review and oral rehearsal on 29 December.
- [ ] Supervisor consultation and official submission, following the professor's brief.

No mandatory local implementation or experiment remains pending. Both final runs
completed on 6 December. Actual pipeline time was approximately 38 minutes, excluding
downloads/setup and interpretation. No unresolved compute dependency blocks the completed
package. Student review and shared finishing work remain; the other four packages have
not been assessed here. Use the current schedule displayed above.

Measured results: [RESULTS.md](RESULTS.md). Detailed execution/dependency history:
[IMPLEMENTATION_NOTES.md](IMPLEMENTATION_NOTES.md).
