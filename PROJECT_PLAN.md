# RAWR — DNLP project plan

- **Team:** 32, RAWR
- **Topic:** T2 — Text Summarization / Paraphrasing
- **Member order:** s341418 → s351677 → s364094 → s360905 → s359602
- **Revised:** 8 December 2026
- **Independent work starts:** 6 December 2026, for all five members
- **Individual packages due:** **22 December 2026, 18:00 Europe/Rome**
- **Recovery window for required fixes:** **25–27 December 2026**
- **Final deadline for the complete project:** **30 December 2026, 18:00 Europe/Rome**

## 1. Working arrangement

**All five members can start immediately.** The member order above is the order in which the assignments are listed; it is not a sequence of waiting periods.

Each person owns an end-to-end study: local data loading, their method, experiments, evaluation, analysis and report text. Their required inputs are the files already in this repository and public pretrained checkpoints. No individual package requires another member's unfinished code, generated data, trained checkpoint, metric service or report section.

Everyone follows the fixed protocol in this document and exports results in the same format. The final team report combines the completed packages. That final assembly is shared work; it does not prevent anyone from completing their individual study independently.

### Quick assignment map

| Order | Student | Independent study | Required model runs | Package due |
| --- | --- | --- | --- | --- |
| 1 | **s341418** | MLE; source-length analysis; factual-error preference | Small + base fine-tuning | **22 Dec** |
| 2 | **s351677** | SeqDistill; output-length analysis; factual-error preference | Small + base fine-tuning | **22 Dec** |
| 3 | **s364094** | MarginContrast; loss implementation; margin analysis | Small + base fine-tuning | **22 Dec** |
| 4 | **s360905** | PairContrast; representation objective; representation/preference analysis | Small + base fine-tuning | **22 Dec** |
| 5 | **s359602** | Frozen-model benchmark; metric disagreement; label audit | Small + base inference only | **22 Dec** |

Everyone contributes implementation, experiments and analysis to **both E1 and E2**, then supplies their own report text and contribution statement. Target workload is **40 focused hours each**, including shared final assembly; unattended computation is additional. Equal effort is an estimate, reviewed on 13 and 18 December.

**30 December is the final internal deadline.** Deliver individual packages on 22 December so that peer review, recovery, report assembly and oral preparation fit before the final deadline. Use 25–27 December to recover missing required work and address review findings. This revision supersedes previous internal schedule dates, including those in the earlier team PDF plan. The professor's official submission rule remains separate.

**Carry completed work forward.** The five assignments, equal-effort budget, data splits, model settings, evaluation rules and protocol identifiers remain unchanged. Review existing artifacts before scheduling remaining work; do not rerun completed experiments solely because the deadline moved. Each owner updates their own `status.md` with completed work, remaining tasks and the revised dates.

### How each student should use this file with AI

1. Give the AI **this entire Markdown file**, not just the task table. Copy the prompt under your own student ID in Section 5.
2. Give it access to the team repository and, if available, `Projects2026-2027.pdf` and `2025.coling-main.302.pdf`. These PDFs are in the project workspace but are not assumed to be tracked in Git. The paper link is in Section 9.
3. Have the AI inspect and implement **only your package**, following Sections 4 and 6. It must provide the command interface described here, preserving completed work and implementing any missing pieces. Determine what already exists from that package's files and genuine run artifacts.
4. Provide your available computing environment. The AI can prepare code and documentation while downloads or GPU access are being arranged. It must identify unavailable resources and give exact remaining commands, rather than claim an unexecuted experiment succeeded.
5. Read and understand the implementation, review genuine outputs and complete your contribution statement. AI assistance does not replace the professor's requirement that you explain your own work and the project at the oral discussion.

Each package needs only existing repository data, public model/evaluator downloads and its owner's compute access. It must not import another student's package or require a teammate's checkpoint, data conversion or metric service. Local adapters may reuse upstream code with attribution.

## 2. Professor's requirements

**The governing brief is `Projects2026-2027.pdf`.** The proposed organization, deadlines and experiments must follow that brief and any subsequent clarification from the professor.

| Requirement | Application in this plan |
| --- | --- |
| Assigned T2 paper | Understand and implement methods from *Factual Dialogue Summarization via Learning from Large Language Models*. |
| Extensions absent from the original paper | Propose E1 and E2 below. Discuss the revised scope with Lorenzo Vaiani at consulting; novelty here means an additional study beyond this paper, not a claim of novelty across the research literature. |
| Distinct individual contribution | Each member is the main contributor for their own method-specific component of **both extensions**. Record design, implementation and experiments without overlapping claims of main ownership. |
| Reproducibility | Include dependency versions, data/model references, configuration, commands, seeds, logs and results. |
| Report | English LaTeX using the IEEE conference template: maximum **4 main pages**, up to **3 pages for bibliography/appendices**, and up to **1 page for the mandatory individual-contribution statement**, placed last. Include the repository link. |
| Oral discussion | All five members attend and understand their own contribution and the full project. Prepare within the stated 20-minute overall discussion. |
| Official submission | Submit report and code through the Didactic Portal at least one week before the examination session ends. |

The grading categories are report (2 points), reproducibility (1), oral discussion (2), extensions (3), and individual contribution (2). Each extension can earn up to 1.5 extension points; the proposed studies do not guarantee full marks.

**30 December 2026, 18:00 Europe/Rome, is our final internal deadline.** The equal-effort estimate and the specific experimental choices below are team planning decisions, not additional professor requirements. Check the chosen examination session's official submission date separately and meet it if it is earlier.

## 3. Goal and research questions

Build and analyze dialogue summarizers that produce informative summaries supported by the source conversation. The paper transfers textual knowledge from a large teacher through positive summaries and factually corrupted negatives.

| Study | Training signal |
| --- | --- |
| MLE | Human reference summaries and cross-entropy. |
| SeqDistill | Human references plus teacher-generated positive summaries and cross-entropy. |
| MarginContrast | Generation loss plus a margin separating positive and negative summary likelihoods. |
| PairContrast | Generation loss plus contrastive learning on decoder representations. |
| Frozen checkpoint benchmark | Public pretrained checkpoints used without project fine-tuning; a separate reference condition. |

### E1 — Student size and efficiency

Compare [FLAN-T5-small](https://huggingface.co/google/flan-t5-small) and [FLAN-T5-base](https://huggingface.co/google/flan-t5-base) within each member's study. Measure factuality and other quality dimensions alongside time, peak GPU memory, model size and generation speed.

**Question:** How does student size change quality and resource use for each training method and for the frozen reference condition?

The paper evaluates large student model families. This proposed within-family small/base study extends that setup. Repeating the paper's existing data-size or contrastive-pair-count experiments alone would not constitute this extension.

### E2 — Sensitivity to factual errors

Use a common held-out set of the released positive/negative summary pairs. Each member scores both alternatives using their own checkpoints and analyzes when the model prefers the intended positive summary.

**Question:** Does the model distinguish an intended factual summary from its corrupted version, and how does that preference change with student size and the amount of textual editing?

This is a proposed study of the student models' likelihood preferences and negative difficulty. It is separate from changing the number of contrastive pairs or repeating the paper's final generated-summary evaluation. No new teacher API calls or another member's data generator are needed.

## 4. Fixed inputs available to everyone

Use the existing repository files as the common starting point. Each member implements the small loader/adaptor needed by their own method. Reusing an available helper is optional; finishing a package must not require a helper that another person has yet to write.

| File | Contents | SHA-256 |
| --- | --- | --- |
| `data/samsum_contrast_200.jsonl` | 200 dialogues with a human reference and three positive/negative summary pairs each. | `0d0ed8923cc2cd1066e58292b7d1f8c5b5af1fc68f67d4f127a66c2db5383020` |
| `data/samsum.test.json` | 819 test records, stored as JSON Lines despite the `.json` extension. | `020c2fc43360a2c5d4655cf32e818f2ca48c3511dcd3a0433b74ebae19e2061f` |

### Deterministic split protocol

The 6 December data inspection found **one exact dialogue overlap after line-ending/outer-whitespace normalization**: augmented row 38 (1-based) also occurs as test ID `13809894`. Exclude that augmented record before building the experimental splits. This exact-match check does not establish that all semantic or near duplicates are absent.

Everyone independently follows these rules:

1. Parse both files as JSON Lines.
2. Normalize dialogue text by replacing `\r\n` with `\n`, then applying `strip()`; preserve internal spacing and case.
3. Remove augmented records whose normalized dialogue appears in the test file. Compare source text only; test reference summaries are not used to select training data or tune models.
4. For each remaining record, compute the hexadecimal SHA-256 of the UTF-8 string `"rawr-2026-v2\n" + normalized_dialogue`. Use this as its stable ID and sorting key.
5. Sort ascending by that key. The **first 159 records are training**, the **next 20 are development**, and the **last 20 are the E2 stress set**.
6. Keep all references and generated variants of one dialogue in its assigned split. The stress set contains **60 positive/negative pairs**. Never train on its dialogues or use it for checkpoint selection.
7. Use the 819-record test file for final generated-summary evaluation. Retain its original IDs in prediction exports.

This protocol is fully specified now; no member needs to wait for a split manifest from another person. Each package exports its own manifest so that matching inputs can be checked during final assembly.

The mandatory study is a **low-data adaptation**, not an exact numerical reproduction of the paper's full-data experiments. Larger datasets, new augmentation and additional architectures are optional after the independent packages are complete.

## 5. Five independent work packages — exact student instructions

Each student completes **five parts**: prepare inputs, implement the owned method, run E1, run E2, and deliver evidence/documentation. Follow the common command and output contracts in Section 6. Work on a personal branch, for example `work/s341418`, and keep new files inside the assigned directory. Do not edit another member's package or make shared source repairs a prerequisite.

Read the upstream implementation to understand it. A small local implementation around the standard Hugging Face model is acceptable when it is clearer than repairing the custom trainer; it must implement the specified objective and document differences from the paper/released code. Preserve attribution for reused code. Do not implement all four methods in your package.

### 5.1 — s341418: MLE study

**Owned directory:** `work_packages/s341418/` · **method ID:** `mle` · **due:** 22 Dec.

**Read first:** paper Sections 3.2 and 4 and Appendix A.4; `finetuning/run_summarization.py`, `finetuning/trainer.py`, and `INITIAL_REVIEW.md`.

1. **Prepare:** implement the Section 4 loader, split manifest and a training view containing only `dialogue → reference_summary`. Teacher positives/negatives must never become MLE training targets; reserve the held-out pairs for E2.
2. **Implement:** create a standalone T5 training/generation runner with cross-entropy over valid human-target tokens. The existing runner has a `src.finetuning.trainer` import with no `src/` directory, input-extension assumptions and test-generation coupling. Repair these locally or use standard `Seq2SeqTrainer` with a local adapter. Training and checkpoint selection must work without reading test targets. Save and reload a usable summarization checkpoint.
3. **E1:** train small and base from their public checkpoints with the common settings. Generate and score all 819 test dialogues. Implement `analysis.py` to group test items by the **untruncated token length of the prefixed source**: `<=256`, `257–512`, and `>512`. Export counts, mean AlignScore and ROUGE-L per group and size to `analysis/source_length.csv`; explain the 512-token input truncation and keep empty groups explicit.
4. **E2:** score all 60 held-out pairs with each frozen MLE checkpoint. Report the shared edit-distance bins and additional groups by `negative_words - positive_words`: negative shorter, equal length, negative longer. Export `analysis/mle_difficulty.csv`. Inspect three lowest-gap pairs per size, tie-breaking by dialogue ID/pair index, and explain actual factual errors or uncertain labels from their source dialogue.
5. **Deliver:** all common artifacts, an E1 size/resource table, an E2 preference table, the two analysis CSVs, one compact figure, `report.tex`, `contribution.md` and `status.md`. Explain why token prediction trained only on human references may still favor a fluent factual error; do not assume the experiment will show improvement.

**Completion evidence:** two genuine MLE checkpoints; 819 predictions and 60 stress rows per size; no teacher-target training; runnable setup/prepare/train/predict/score/stress/analyze commands; documented length analyses.

**Copy this prompt to AI together with the whole file:**

```text
I am s341418 in team RAWR. Read the entire attached PROJECT_PLAN.md and
implement only work_packages/s341418/ for the MLE assignment in Section 5.1.
Follow the common data, experiment, command, output and deadline contracts.
Complete all five assigned parts, including both model sizes, both extensions,
source-length and factual-error difficulty analyses, and my report fragment.
Inspect the repository first, implement and validate my package, then run the
required experiments on available compute. Record genuine commands/results.
If compute or a dependency is unavailable, finish independent code/docs, explain
the exact blocker and remaining command, and mark the experiment incomplete.
Do not wait for or implement another member's package. Explain my objective,
changes, findings and limitations so I can defend the work at the oral exam.
```

### 5.2 — s351677: SeqDistill study

**Owned directory:** `work_packages/s351677/` · **method ID:** `seqdistill` · **due:** 22 Dec.

**Read first:** paper Section 3.2.1 and Appendix A.4; `finetuning/run_summarization.py`, `finetuning/trainer.py`, and the nested augmented data schema.

1. **Prepare:** independently implement the common split. For each training dialogue build an indexed target pool of four items: the human reference followed by the three `pos` summaries. Negatives and error explanations are not generation targets. Keep all variants in the dialogue's split.
2. **Implement:** create your own CE runner from the public pretrained checkpoint, with no dependency on s341418's MLE checkpoint/code. On each training-dialogue draw, sample one of the four targets uniformly with a seeded RNG. Keep the same number of dialogue draws/optimizer updates as the other methods; do not turn four targets into four times the training budget. Log target-source counts to `analysis/target_sampling.json`. Resolve the baseline runner issues described in 5.1 locally.
3. **E1:** train and evaluate small/base using the common settings. Export `analysis/output_length.csv` with mean prediction/reference word lengths, mean per-example length ratio and ROUGE-1/2/L by size. Produce a length-distribution figure and discuss overlap and factuality together; low ROUGE alone is not proof of poor factuality.
4. **E2:** score all 60 pairs for both sizes and produce `analysis/seqdistill_difficulty.csv` using the common bins and summary-length differences. Inspect the three lowest-gap pairs per size and explain whether lexical fluency, length or teacher-label uncertainty could explain the preference; these are interpretations of examples, not causal proof. Include actual texts/IDs in `analysis/examples.md`.
5. **Deliver:** the common artifacts plus target-sampling counts, output-length analysis, E2 analysis/examples, one compact figure and your method/results/contribution text.

**Completion evidence:** two checkpoints trained from public weights with the four-target sampling rule; 819 predictions and 60 stress rows per size; measured sample counts, independently runnable code and both owned analyses.

**Copy this prompt to AI together with the whole file:**

```text
I am s351677 in team RAWR. Read the entire attached PROJECT_PLAN.md and
implement only work_packages/s351677/ for SeqDistill in Section 5.2.
Follow every common contract. Implement seeded uniform sampling of the human
reference plus three teacher-positive targets, without increasing the agreed
optimizer budget. Start from public checkpoints, not a teammate's MLE model.
Complete all five parts, both sizes and extensions, output-length and factual
error analyses, real result exports, reproduction instructions and report text.
Validate the implementation and run on available compute. If something cannot
run, record the precise blocker/remaining commands and mark missing results.
Do not depend on other packages. Explain the method and evidence for my oral.
```

### 5.3 — s364094: MarginContrast study

**Owned directory:** `work_packages/s364094/` · **method ID:** `margincontrast` · **due:** 22 Dec.

**Read first:** paper Section 3.2.2, Equations 2–3 and Appendix A.4; all files in `margin_contrast/`.

1. **Prepare:** implement the common split and a dialogue-grouped collator. For each draw, sample the CE target `R` uniformly from the human reference plus three positives. The remaining three indexed targets form `P`; the three `neg` summaries form `N`. Exclude the selected target by index, preserving other candidates even if strings repeat. Do not put negatives into CE targets.
2. **Implement:** use `L = L_CE + alpha * mean_dialogue(max(0, margin + max(S(N)) - min(S(P))))`. `S` is the valid-token-normalized conditional log-likelihood from Section 6; `L_CE` follows the common CE convention. Defaults: **alpha=1.0, margin=15.0**, an explicitly fixed choice from the paper's search values, without a new grid search. Log CE, contrast loss and active-hinge fraction separately. Fix local import/class mismatches (`MarginContrastTrainer` versus the defined `SeqUnlikelihoodTrainer`), the unused missing `utils` import, padding normalization and CE/positive-set separation. A standard T5 model plus custom loss avoids inheriting broken generation paths. If retaining custom model code, preserve standard T5 attention masks and generation behavior. Record all decisions in `method_notes.md`.
3. **E1:** train small/base, reload the selected checkpoints, generate all 819 predictions and score them. Measure resources for the actual multi-candidate objective; batch size counts dialogues, not the seven candidate targets.
4. **E2:** export the common 60 pair scores per size. Also create `analysis/margins.csv`, one row per stress dialogue and model: minimum of its three teacher-positive scores, maximum of its three negative scores, their difference, and whether that difference reaches the configured training margin. Plot pair-gap distributions by size. Inspect three lowest-gap pairs per size. The E2 group uses the three supplied teacher positives; no random CE target is selected at evaluation.
5. **Deliver:** common artifacts, documented loss/padding corrections, loss curves, `analysis/margins.csv`, a gap figure, source-grounded examples and your report/contribution text. Explain both the sign preference and the larger training-margin threshold; they measure different conditions.

**Completion evidence:** the loss matches the written formula, uses valid-token normalization and excludes the CE target from `P`; two reloadable models; 819 predictions, 60 pair rows and 20 margin rows per size; no test-set checkpoint selection.

**Copy this prompt to AI together with the whole file:**

```text
I am s364094 in team RAWR. Read the entire attached PROJECT_PLAN.md and
implement only work_packages/s364094/ for MarginContrast in Section 5.3.
Inspect the released code and paper equations/Appendix A.4 before implementing.
Follow the stated CE-target separation, valid-token likelihood normalization,
loss constants and common experiment/output contracts. Document corrections.
Complete all five parts, both model sizes and extensions, margin-distribution
analysis, actual outputs, reproduction commands and my report fragment.
Validate training, reload and generation on available compute. Record blockers
and unfinished runs honestly. Do not require another member's code or results.
Explain the loss and empirical conclusions so I can defend my contribution.
```

### 5.4 — s360905: PairContrast study

**Owned directory:** `work_packages/s360905/` · **method ID:** `paircontrast` · **due:** 22 Dec.

**Read first:** paper Section 3.2.2, Equation 4 and Appendix A.4; all files in `pair_contrast/`.

1. **Prepare:** implement your own common split and grouped collator. Sample CE target `R` from the four indexed positive candidates, use the other three as `P`, and use the three teacher negatives as `N`. Seed Python, NumPy and PyTorch **before** constructing models/datasets or sampling targets. The released dataset sampling must not occur before seeding.
2. **Implement:** add a projection head and a contrastive loss to a standard T5 backbone, or repair the local copied implementation. For each candidate, mask padding, average the last decoder hidden states at valid target positions, then apply a two-layer `d_model → d_model → d_model` MLP with tanh. Apply the MLP **after pooling**, as described in the paper. Use cosine similarity, **temperature=1.0** and **alpha=1.0**. For each ordered positive pair `(i,j)`, `i != j`, compute `-log(exp(cos(h_i,h_j)/temperature) / sum_{k in P union N, k != i} exp(cos(h_i,h_k)/temperature))`; average over the six ordered positive pairs, then over dialogues. Add common CE on `R`. Only candidates of the same dialogue share a denominator; exclude self-pairs and the CE-only candidate. Use stable log-sum-exp. Document this explicit averaging convention against Equation 4's notation and the released implementation. Fix the trainer import (its class is in the trainer module), masks and any custom T5 forward/generation issues. Save the projection weights/configuration along with the backbone.
3. **E1:** train small/base and evaluate the same 819 test dialogues. Include projection parameters in training-size accounting, and report backbone-only generation size separately. Confirm reload restores the projection for E2 representation analysis and the backbone for ordinary generation.
4. **E2:** compute the shared likelihood preference on all 60 pairs per size, using LM logits rather than the projection head. Additionally, on each of the 20 stress dialogues, obtain projected representations of the three teacher positives and three negatives. Export `analysis/representation.csv` with mean positive–positive cosine (three unordered pairs), mean positive–negative cosine (nine pairs), their difference and the mean of the three likelihood gaps. Inspect three dialogues with the largest representation gap and identify whether likelihood preferences agree. Describe disagreements without treating representation separation as guaranteed factual generation.
5. **Deliver:** common artifacts, `method_notes.md`, loss curves, representation analysis/figure, examples and your report/contribution text. State the difference between training in representation space and evaluating generated text/likelihood.

**Completion evidence:** proper masks and per-dialogue contrast sets, gradients through backbone/projection, no self-pair or CE-target contamination, two fully reloadable models, 819 predictions/60 stress rows/20 representation rows per size, and both extension analyses.

**Copy this prompt to AI together with the whole file:**

```text
I am s360905 in team RAWR. Read the entire attached PROJECT_PLAN.md and
implement only work_packages/s360905/ for PairContrast in Section 5.4.
Read the paper and upstream code. Implement the specified pooled decoder
representations, projection, per-dialogue contrast masks, target separation,
seed handling and loss convention, documenting differences from upstream.
Complete all five parts, small/base training, E1 generation/resource evaluation,
E2 likelihood and representation analyses, real outputs and my report text.
Validate gradients, checkpoint reload and generation; run on available compute.
If blocked, provide exact remaining commands and an honest incomplete status.
Do not depend on another package. Explain the objective/results for my oral.
```

### 5.5 — s359602: Frozen-model benchmark and metric analysis

**Owned directory:** `work_packages/s359602/` · **method ID:** `frozen` · **due:** 22 Dec.

**Read first:** paper Sections 4–5 and Appendix A.3; `evaluation/align_score.py`, `evaluation/unieval.py`, and the official evaluator instructions linked in Section 6.

1. **Prepare:** independently implement the common data loader/manifest and public small/base checkpoint loading. The included test file is JSON Lines with `text` as the source column. Evaluation joins must use record IDs; a matching row count alone is insufficient.
2. **Implement:** create a frozen inference and likelihood-scoring runner, evaluator adapters, a resource benchmark and local result aggregation. No optimizer step or fine-tuning is allowed in this reference condition. Resolve UniEval's external `utils`/`metric` imports through a documented checkout/environment; do not invent replacement scores. Make `aggregate.py` accept any list of completed run directories with the common schema and reject incompatible settings or duplicate run IDs. Demonstrate it with your own two runs; it must not require the other four packages.
3. **E1:** generate/score all 819 test items for each frozen size. Export `analysis/frozen_efficiency.csv` with the required resource/quality measurements, plus paired 95% bootstrap intervals for base-minus-small AlignScore and ROUGE-L over the same test IDs. Use 2,000 resamples, seed 2026; these intervals measure evaluation-sample uncertainty, not training-seed variability.
4. **E2:** produce the common 60 likelihood pair scores per model. Independently score the 120 supplied positive/negative summaries against their dialogues with AlignScore and save `analysis/alignscore_pairs.jsonl` (60 rows: dialogue ID, pair index, positive score, negative score, gap, preference). Compare each frozen model's preference with AlignScore in a 3-by-3 table of positive/tie/negative decisions, including paired dialogue-bootstrap intervals for their agreement-rate difference. Save `analysis/metric_disagreement.csv`. **Manual label audit:** use all three pairs from the first ten stress dialogues in stable-ID order (30 pairs). Prepare an audit sheet; the student reads the dialogue and marks each summary `supported`, `unsupported` or `uncertain`, with a short source-based reason. Save `analysis/label_audit.csv`. AI may prepare the sheet but must not fabricate human annotations. Identify this as a single-reviewer audit; report counts and examples without changing the common evaluation labels.
5. **Deliver:** common artifacts, aggregation instructions, frozen-efficiency analysis, metric comparison, uncertainty results, completed human audit and report/contribution text. Explain metric limitations and what the frozen baseline contributes to both extensions.

**Completion evidence:** two genuinely frozen model evaluations; 819 predictions/60 stress rows per size; AlignScore results for all 60 pairs; 30 audited pairs; reproducible bootstrap/aggregation commands and a completed independent report fragment. A package that only combines teammates' outputs does not satisfy this assignment.

**Copy this prompt to AI together with the whole file:**

```text
I am s359602 in team RAWR. Read the entire attached PROJECT_PLAN.md and
implement only work_packages/s359602/ for Section 5.5. This is a standalone
frozen small/base benchmark, not a service waiting for other students' results.
Complete all five parts: inputs, inference/metric/aggregation implementation,
E1 quality/resources with paired uncertainty, E2 likelihood-versus-AlignScore
comparison, and evidence/reproduction/report files. Follow the common contracts.
Create the fixed 30-pair audit sheet for me to annotate and analyze my actual
annotations; never describe AI-generated labels as my human review.
Validate and run available experiments. Record unavailable resources and exact
remaining commands. Explain the method and limitations for my oral discussion.
```

### Contribution matrix

| Member | Distinct main contribution to E1 | Distinct main contribution to E2 |
| --- | --- | --- |
| **s341418** | MLE small/base study and source-length analysis. | MLE likelihood-preference and difficulty analysis. |
| **s351677** | SeqDistill small/base study and output-length analysis. | SeqDistill likelihood-preference and failure analysis. |
| **s364094** | MarginContrast small/base study. | MarginContrast preference and margin-distribution analysis. |
| **s360905** | PairContrast small/base study. | PairContrast preference and representation/generation failure analysis. |
| **s359602** | Frozen small/base inference and resource benchmark. | Frozen-model versus AlignScore discrimination, uncertainty and label audit. |

Common evaluation rules are shared infrastructure. Main ownership is claimed for the distinct method-specific implementation, experiment and analysis, not for duplicating a common metric formula.

## 6. Common contract for every student's AI

These are implementation requirements for every package, not evidence that training, tests or experiments have run. Determine completion from the owner's actual artifacts and logs. The AI should implement missing interfaces in its owner's directory and explain any necessary environment adjustment.

### 6.1 Inputs, environments and training settings

**Data schema:** each augmented JSONL row contains `dialogue`, `reference_summary`, and `summaries`, a list of three objects containing `pos`, `neg`, and `factual_errors_of_neg`. Test JSONL rows contain `id`, `text`, and `summary`. Use the source and summaries as text, never error explanations as model input. Implement the hashes/split rules in Section 4 exactly; stop preparation on a hash/count mismatch and explain it instead of silently creating another split. Keep source files unchanged.

| Setting | Required value |
| --- | --- |
| Experiment protocol | `rawr-fast-2026-12-06`; split protocol remains `rawr-2026-v2` |
| Models | `small` = `google/flan-t5-small`; `base` = `google/flan-t5-base` |
| Initial weights | Public checkpoint independently for each method/size; record resolved model and tokenizer revisions |
| Random seed | **42** for the mandatory runs; seed Python, NumPy, CPU/CUDA PyTorch before initialization and data sampling |
| Model input | Literal prefix `summarize: ` followed by normalized dialogue; source limit **512 tokens**, including special tokens |
| Training targets | Limit **128 tokens**, including EOS; padding labels set to `-100` |
| CE convention | Mean negative log-likelihood over valid CE-target tokens, including EOS and excluding padding/decoder-start; no label smoothing |
| Optimizer | AdamW, learning rate `3e-5`, betas `(0.9, 0.999)`, epsilon `1e-8`, weight decay `0.01`; exclude bias and normalization weights from weight decay |
| Budget | **300 optimizer updates**, effective batch **8 dialogues**, linear learning-rate decay, zero warmup, gradient clipping norm `1.0` |
| Starting microbatch | 1 dialogue, gradient accumulation 8 on one device; record actual settings and preserve effective dialogue batch size |
| Precision | FP32 default; any necessary change recorded explicitly and kept consistent within a size comparison |
| CE target sampling | MLE: human only. Other trained methods: uniform choice from human + three positives on each dialogue draw, using a seeded target RNG separate from source sampling |
| Contrast set | For Margin/Pair: three remaining positive candidates, excluding chosen CE target by index, plus three negatives |
| Loss constants | Margin: alpha `1.0`, margin `15.0`. Pair: alpha `1.0`, temperature `1.0`; no mandatory hyperparameter search |
| Development | Generate the **20 dev dialogues** at updates 50, 100, 150, 200, 250 and 300; score with the same AlignScore setting as final evaluation |
| Checkpoint choice | Highest mean dev AlignScore; earliest update wins ties. Record all six dev scores and the selected update; retain/reload the selected checkpoint |
| Final decoding | `do_sample=False`, `num_beams=4`, `max_new_tokens=128`, `length_penalty=1.0`, `early_stopping=True`; no additional minimum-length/repetition constraint |
| Frozen condition | Same public checkpoints, input/decoding and evaluation, **zero optimizer steps**, no dev-based checkpoint selection |

The released code targets `transformers==4.30.2`. Start with a compatible isolated environment, specify Python/PyTorch/CUDA versions and pin the complete working dependency set. If a library upgrade is needed, document it and its effect. Use separate evaluator environments if their dependencies conflict. Include installation commands and external source revisions in the package README; do not assume the root README is sufficient.

Disable recurring test generation in the original custom trainers. Training and selection use **train/dev only**. Pilot E2 scoring uses dev pairs; final E2/test outputs are produced only after configuration and checkpoint selection are frozen. Do not select settings or an extra checkpoint because it looks better on test/stress.

There are **eight mandatory fine-tuning runs** (four methods × two sizes) and **two frozen inference runs**. E2 reuses these checkpoints. Seeds 43/44, additional architectures/datasets, full-paper-scale training, new negative generation and paid G-Eval calls are **outside the required December delivery**. Complete the required analyses before considering any extra work. The small dataset, fixed constants and single seed must be disclosed as limits of the adaptation.

### 6.2 Quality evaluation and resource accounting

Every owner implements their own working evaluator adapters. They may optionally reuse an already working helper, but cannot wait for s359602 to build one.

- **AlignScore:** use the official **AlignScore-base** weights, `model='roberta-base'`, `evaluation_mode='nli_sp'`; record the checkpoint hash, code revision and spaCy model/version. Follow the [official installation and checkpoint instructions](https://github.com/yuh-zha/AlignScore#installation), including the sentence-segmentation dependency. This is an automatic consistency score, not a measured percentage of true facts.
- **UniEval:** use the official summarization evaluator (`unieval-sum`) for **coherence, fluency and relevance**. Its `utils` and `metric` imports come from the [UniEval repository](https://github.com/maszhongming/UniEval#get-multi-dimenisonal-scores). Record the resolved model/code revision. Do not substitute the dialogue-response evaluator merely because the source documents are dialogues.
- **ROUGE:** save per-example ROUGE-1, ROUGE-2 and ROUGE-L F1, with stemming disabled, and report their arithmetic means. Record the library version/tokenization settings. Use ROUGE-L, not ROUGE-Lsum under the same name.
- **Inputs/scales:** supply the full original dialogue to quality evaluators, generated text as the candidate and the human test summary where a reference is required. Retain scores on the **0–1 scale**, including ROUGE; display percentage conversions only with explicit labels. Join predictions/references by ID and reject missing/duplicated IDs. Keep 819 per-example score rows per model.

For E1 record: trainable/total parameters, model-weight bytes excluding optimizer/cache files, training wall time (including dev evaluation, with dev time also reported separately), final-generation wall time, mean seconds per generated example, generated tokens/second, and peak allocated GPU memory separately for training and generation. Count generated tokens excluding padding/decoder-start, including EOS. For frozen models, training fields are `null` with reason `not_applicable`.

Use inference batch size **1** and four untimed dev examples as warm-up. Synchronize CUDA around timing; exclude loading, downloads and metric scoring from the timed generation interval. Measure the complete 819-item generation run and record hardware, precision and software. CPU GPU-memory fields are `null`, not zero. Each owner compares small/base on the same hardware/settings. Do not rank speed across different GPUs, precision or batch sizes. Eval-model memory is separate from summarizer memory; unload models between stages if needed.

### 6.3 E2 likelihood and uncertainty — exact definitions

Use the **20 held-out stress dialogues and all their 60 pairs**, preserving pair indices `0, 1, 2` from the source list. Use the same prefixed/512-token source as generation. Score the **full candidate summary**, without the training-time 128-token target cutoff, so a corruption at the end is not silently discarded. Record full target token counts; reduce scoring batch size if needed.

For a summary `y`, teacher-force the correct decoder inputs and compute:

```text
S(y | dialogue) = sum(log p(y_t | dialogue, y_<t)) / valid_target_token_count
log probabilities: natural logarithm; include EOS; exclude padding/decoder-start
padding mask: labels != -100; use float32 log-softmax for scoring

gap = S(positive) - S(negative)
preference = 1.0 if gap > 1e-8
             0.0 if gap < -1e-8
             0.5 otherwise
```

Run the model in evaluation mode with gradients disabled. Do not use beam-search sequence scores, unconditional likelihood, an evaluator score, or PairContrast cosine similarity as a substitute for this conditional LM score.

Tokenize words for length/difficulty with Python `text.split()` (case and punctuation preserved). Define `edit_ratio = word_Levenshtein(pos, neg) / max(len(pos_words), len(neg_words), 1)`. Bins are `low` for `<=0.15`, `medium` for `>0.15 and <=0.30`, and `high` for `>0.30`. Report each bin's count, mean gap and mean preference. A lower edit ratio means greater lexical similarity; it is only a proxy for semantic difficulty. Preserve empty groups as count zero with undefined means, not fabricated observations.

Every package reports overall mean gap/preference and **95% percentile bootstrap intervals**, using 2,000 resamples and seed 2026. Sample the 20 dialogue IDs with replacement and carry all three pairs together on each draw. For base-minus-small differences, use the same resampled dialogue IDs for both models. Do not treat 60 pairs as 60 independent dialogues. With only 20 source dialogues, subgroup results are exploratory; bootstrap intervals do not establish training-seed robustness.

These are **agreement rates with the teacher's intended contrast labels**, not verified factual accuracy. s359602's audit is an independent analysis of their reliability and does not change anyone else's labels or constitute a prerequisite.

### 6.4 Directory layout and command interface to implement

Use the exact owned directory. Each package should have this structure; supporting Python modules can be added inside it:

```text
work_packages/<student_id>/
  README.md                 # exact setup, run and reproduction instructions
  requirements.txt          # pinned working training/inference environment
  requirements-alignscore.txt
  requirements-unieval.txt  # or equivalent pinned files + external checkout setup
  run.py                    # command interface below
  data.py                   # input validation, split and method-specific views
  method.py                 # owned method/model/loss or frozen inference
  evaluation.py             # metric adapters and E2 scoring
  analysis.py               # method-specific tables/figures and bootstrap
  config.json               # complete default settings, paths and resolved assets
  split_manifest.json       # generated from the unchanged common input files
  method_notes.md           # equations, borrowed code and documented deviations
  report.tex                # ~200–250 words, no standalone document wrapper
  contribution.md           # main ownership in E1 and E2, implementation/results
  status.md                 # completed commands, run status, blockers and next action
  analysis/                 # owned analyses, CSVs, figures, examples
  runs/flan-t5-small/seed-42/
  runs/flan-t5-base/seed-42/
```

Each run directory stores its resolved `config.json`, logs, checkpoint locator, `predictions.jsonl`, `per_example_scores.jsonl`, `metrics.json`, `stress_scores.jsonl`, and `stress_summary.json`. Store model weights outside Git or in an ignored local checkpoint subdirectory; provide a durable location/hash or an exact retraining command. A lone local absolute path is insufficient for another person to reproduce the experiment. Keep temporary environments, caches and large weights out of the committed package; local ignore rules belong inside the owned directory.

**Required CLI behavior:** `prepare` reads the root data and exports the manifest; `pilot` exercises the full local pipeline using train/dev only; `train` saves/selects a checkpoint; `predict` generates final test outputs from that checkpoint; `score` runs one named evaluator; `stress` writes E2 rows; `analyze` builds both-size summaries/figures; `check` checks the relevant acceptance criteria. All commands support `--help`, report failures clearly and resolve paths relative to the repository/package, not the original author's home directory. Repeated commands must not silently overwrite a different configuration's results. Keep pilot artifacts in a separate `pilot/` location.

**Command contract — the AI must make these commands work.** Run from the repository root, replacing only the student ID and using the environments documented in that package:

```bash
# Example ID; each student replaces this with their own ID.
RAWR_STUDENT=s341418
RAWR_PACKAGE="work_packages/$RAWR_STUDENT"

python "$RAWR_PACKAGE/run.py" prepare --data-root data
python "$RAWR_PACKAGE/run.py" check --stage data
python "$RAWR_PACKAGE/run.py" pilot --model small --seed 42
python "$RAWR_PACKAGE/run.py" pilot --model base --seed 42

# Execute the following block for small, then repeat with RAWR_MODEL=base.
RAWR_MODEL=small
python "$RAWR_PACKAGE/run.py" train --model "$RAWR_MODEL" --seed 42
python "$RAWR_PACKAGE/run.py" predict --model "$RAWR_MODEL" --seed 42 --split test
python "$RAWR_PACKAGE/run.py" score --model "$RAWR_MODEL" --seed 42 --metric alignscore
python "$RAWR_PACKAGE/run.py" score --model "$RAWR_MODEL" --seed 42 --metric unieval
python "$RAWR_PACKAGE/run.py" score --model "$RAWR_MODEL" --seed 42 --metric rouge
python "$RAWR_PACKAGE/run.py" stress --model "$RAWR_MODEL" --seed 42

# After both model sizes have completed:
python "$RAWR_PACKAGE/run.py" analyze --seed 42
python "$RAWR_PACKAGE/run.py" check --stage complete
```

For **s359602**, omit `train`: `predict` and `stress` load the frozen public checkpoint. Their package also implements `audit prepare`, `audit summarize`, `metric-compare`, and `aggregate.py --run-dirs <one-or-more-run-directories>`. Document the order: prepare audit sheet, student annotates it, summarize annotations; run `metric-compare` after the two model stress runs. `analyze` may generate provisional tables before the human audit is complete, but `check --stage complete` must report the missing audit.

Additional command contract for s359602, after setting `RAWR_PACKAGE=work_packages/s359602`:

```bash
python "$RAWR_PACKAGE/run.py" audit prepare
# The student completes analysis/label_audit.csv before the next command.
python "$RAWR_PACKAGE/run.py" audit summarize
python "$RAWR_PACKAGE/run.py" metric-compare --seed 42
python "$RAWR_PACKAGE/run.py" analyze --seed 42
python "$RAWR_PACKAGE/aggregate.py" --run-dirs "$RAWR_PACKAGE/runs/flan-t5-small/seed-42" "$RAWR_PACKAGE/runs/flan-t5-base/seed-42"
python "$RAWR_PACKAGE/run.py" check --stage complete
```

The audit CSV must contain `dialogue_id`, `pair_index`, `positive_label`, `negative_label`, `positive_reason`, `negative_reason`, `reviewer`, and `review_date`; prepare text/source references for annotation alongside it. Allowed labels are `supported`, `unsupported`, `uncertain`. Empty annotations are not completed reviews.

The README must include exact environment activation/interpreter commands for each `score` call. Multiple environments are acceptable; a command that silently runs with missing external modules is not complete. A chat-only AI that cannot access files/run commands should provide the implementation and exact execution instructions, explicitly distinguish unexecuted work, and ask for the relevant logs instead of inventing outputs.

### 6.5 Export schema and completion checks

Use UTF-8 JSON/JSONL, finite numbers and JSON `null` for unavailable measurements; never serialize NaN. Every final run has `schema_version="rawr-results-v1"`, `protocol="rawr-fast-2026-12-06"`, `student_id`, `method`, `model`, `seed=42`, and `run_id="<student_id>__<method>__flan-t5-<size>__seed42"` in its metadata. Allowed method IDs: `mle`, `seqdistill`, `margincontrast`, `paircontrast`, `frozen`. Put those identifiers in row exports too, or include `run_id` and resolve them through the adjacent run config.

| File | Required fields / contents |
| --- | --- |
| `config.json` | Metadata above; source Git commit; full model/tokenizer revisions; data hashes; split version; all training/decoding/loss settings; selected checkpoint/update; hardware/software; evaluator revisions/hashes and units; actual seed count; documented deviations. |
| `split_manifest.json` | `protocol`, source-file hashes, normalization rule, full stable IDs for train/dev/stress, test IDs, excluded augmented rows/test matches and counts. Expect 159/20/20 and 819. |
| `predictions.jsonl` | Exactly 819 rows per size, ordered as the test file: `run_id`, `id`, `prediction`, `generated_tokens`, `source_tokens_before_truncation`, `source_truncated`. |
| `per_example_scores.jsonl` | Exactly 819 joined rows: `run_id`, `id`, `alignscore`, `unieval_coherence`, `unieval_fluency`, `unieval_relevance`, `rouge1`, `rouge2`, `rougeL`, `prediction_words`, `reference_words`. Intermediate files can contain `null`; completed files cannot omit required quality scores. |
| `metrics.json` | Metadata; `status` (`complete` or `incomplete`); `n_test`; `quality` means with exactly the seven score keys above; `resources` with measurements from 6.2; `metric_versions`; `units`; `limitations`. Missing resources use `null` plus an explicit reason, never invented timing. |
| `stress_scores.jsonl` | Exactly 60 rows per size, sorted by stable dialogue ID then pair index: `run_id`, `dialogue_id`, `pair_index`, `positive_score`, `negative_score`, `gap`, `preference`, `edit_ratio`, `edit_bin`, `positive_words`, `negative_words`, `positive_tokens`, `negative_tokens`. |
| `stress_summary.json` | `n_dialogues=20`, `n_pairs=60`, overall means, 95% CIs, bin counts/means, bootstrap seed/repetitions, the tie tolerance, and base-minus-small paired differences when both sizes are available. |
| `analysis/` | Assigned CSVs, at least one E1 table and one E2 table, one compact figure per owner, example IDs/texts with explanations, and commands/configuration that recreate these outputs. |
| `report.tex` | Owned method, E1/E2 setup/findings and limitations; about half a final main-report page with compact table/figure references. Final assembly selects figures rather than forcing every figure into the four-page main report. |
| `contribution.md` | Separate E1/E2 entries stating personal ideas/design, owned code, executed experiments and analysis; link to files, commits and genuine runs; describe AI assistance honestly. |
| `status.md` | Checklist of completed parts; actual commands/exit outcomes; compute estimate; missing resources; clear code-complete versus experiment-complete status. |

**Validation requested from each student's implementation AI:** add and run focused checks for schema/hash/counts, split disjointness, target membership, padding-aware loss, deterministic seed handling, gradients where training applies, checkpoint reload and generation, and correct output row/ID counts. Use toy calculations only to validate objectives and label them as checks; never put toy results into experimental tables. Log validation commands/results. This plan-editing task itself does not run these future tests or any training.

Package completion requires all mandatory runs/analyses and the assigned human audit where applicable. Producing scripts alone is **code completion**, not **experiment completion**. Negative findings are valid results; fabricated improvements or silently missing metrics are not.

## 7. Schedule — everyone starts together

All dates are **December 2026**, with deadlines at **18:00 Europe/Rome**. Every individual milestone applies to all five members in parallel.

| Date | What every member completes |
| --- | --- |
| **8–10 Dec** | Review progress since the original 6 Dec start. Read the brief and paper; finish any missing environment setup, data preparation and split manifest; record compute access and remaining tasks in `status.md`. Raise the proposed E1/E2 scope with Lorenzo Vaiani at the 9 Dec consulting session listed in the brief, subject to the course calendar. |
| **11–13 Dec** | Finish the owned implementation and short end-to-end pilots using train/dev only: objective or frozen inference, checkpoint reload, generation, AlignScore, UniEval, ROUGE and likelihood scoring. Benchmark both model sizes. By **13 Dec**, record measured runtime, the estimated cost of remaining runs and any blockers. Preserve evidence from already completed pilots/runs. |
| **14–18 Dec** | Complete both mandatory E1 configurations and all 819 test predictions/scores per size. Select trained checkpoints using development results only. Finish the owned E1/resource analysis; review remaining effort on **18 Dec**. Use the 16 Dec consulting session listed in the brief for unresolved methodology questions, subject to the course calendar. |
| **19–21 Dec** | Finish E2 for both sizes, uncertainty estimates, owned analyses, example inspection and the assigned human audit where applicable. Prepare the report fragment, contribution statement and reproduction instructions. |
| **22 Dec** | **Individual delivery by 18:00:** all five members deliver their complete independent package, including code, environments, configurations, genuine results, plots/tables, report text and exact reproduction commands. Record any missing evidence explicitly. |
| **23–24 Dec** | Each member reviews one delivered package using the rotation below; each owner addresses findings in their own directory. Use the 23 Dec consulting session listed in the brief for unresolved scope/interpretation questions, subject to the course calendar. |
| **25–27 Dec, if needed** | Recover missing required results and resolve review findings. Close required fixes by **27 Dec, 18:00**, leaving time for final assembly. This is contingency time within the 30 Dec deadline. |
| **28 Dec** | Combine final tables and report fragments; compile the IEEE report; check page limits, contribution ownership, citations and reproducibility references. |
| **29 Dec** | Review the assembled code/report/result archive and rehearse the oral discussion together. Every member verifies their own figures, findings and contribution statement. Resolve remaining presentation or packaging issues. |
| **30 Dec** | **Final internal delivery by 18:00:** complete code, report, results and reproduction package, with all five members' contributions included and oral preparation complete. |

**Feasibility gate on 13 December; progress review on 18 December:** use measured compute and evaluator timings to plan all remaining work. Include training, six development evaluations, final generation, final scoring and E2 where applicable; reserve time for failures. If the measured budget cannot meet 22 December, record the affected tasks immediately and agree recovery actions that finish by 27 December. Microbatches of one dialogue with gradient accumulation, memory-saving model settings, evaluation in separate environments and resuming saved work are the first remedies. Do not silently drop a model size, metric, extension or student contribution. Any necessary scope change must be recorded here and discussed with the team/professor; an incomplete run remains incomplete. The recovery window does not extend the final 30 December deadline.

### Equal workload budget

| Work | Hours per member |
| --- | ---: |
| Paper, design, environment and data preparation | 4 |
| Owned implementation and end-to-end pilot | 12 |
| E1 runs, scoring and owned analysis | 8 |
| E2 runs, scoring and owned analysis | 8 |
| Report, reproduction guide, review and final assembly | 8 |
| **Total** | **40** |

Budget the same **40 focused hours per member** across the longer calendar, counting work already completed; approximately 2–3 hours on 15–20 active workdays is a planning guide, plus unattended compute. Each person schedules their own hours around the shared milestones. The simpler MLE/SeqDistill objectives are balanced by additional analyses; s359602 replaces training implementation with benchmark, metric-comparison, audit and aggregation implementation. Contrastive owners spend more implementation time on objectives and checkpoint/generation compatibility. Rebalance optional detail on 13 and 18 December if actual effort differs; do not transfer one person's entire extension contribution to another.

### Shared finishing work without a research dependency

- **Review rotation on 23–24 Dec:** s341418 reviews s351677; s351677 reviews s364094; s364094 reviews s360905; s360905 reviews s359602; s359602 reviews s341418. Reviews happen after independent package delivery.
- **Report assembly on 28 Dec:** everyone supplies a ready-to-include LaTeX fragment and a concise contribution paragraph. s341418 checks the problem statement/abstract; s351677 checks experimental settings and data; s364094 checks loss equations; s360905 checks results/conclusions; s359602 checks tables/captions and reproducibility references. Each supplies edits; no one is assigned all of the team's writing.
- Use a shared assembly session on **28 Dec** and an archive review/oral rehearsal on **29 Dec**. Each member verifies their own results and rehearses a roughly 3-minute explanation, leaving time for questions within the 20-minute overall discussion. All members confirm final readiness by **30 Dec, 18:00 Europe/Rome**.

## 8. Final assembly and completion criteria

A member's package is independently complete when all of the following hold:

- [ ] It starts from the fixed available inputs and does not require an unfinished teammate artifact.
- [ ] It includes both student sizes, the owner's E1 and E2 results, and reproducible commands.
- [ ] It contains genuine outputs, actual run counts and documented limitations.
- [ ] Its report fragment and contribution statement are ready to combine.

The final team package additionally requires:

- [ ] All five independently completed packages and matching result schemas.
- [ ] A combined comparison that separates training methods, frozen reference models, hardware differences and metric-version differences.
- [ ] A concise English IEEE-format LaTeX report within the professor's page limits, with an approximately 250-word abstract, problem formalization, methodology, experiments, conclusions and lessons learned.
- [ ] A mandatory final-page contribution statement identifying each member's main part of both extensions.
- [ ] Source code, data/model references, configurations, seeds, logs, checkpoint locations and reproduction commands.
- [ ] Preparation by all five members for the mandatory oral discussion.

Final report assembly necessarily combines completed work. It is not assigned as s359602's sole research contribution or as a service required by the other four packages. Each member supplies finished text/results and shares the final assembly workload.

If a package cannot be completed, document the missing evidence and address the scope with the team/professor; do not replace absent results with invented or fixture values. The rest of the members can continue their independent studies.

## 9. Resources and sources

Compute access remains an individual setup requirement. The local NVIDIA tool reported a driver/library mismatch during the 5 December review; each owner should check their own environment during the pilot. No package is assigned another member's environment as a prerequisite.

- **Professor's brief:** `Projects2026-2027.pdf`, supplied in the DNLP workspace and through course materials; it governs the project requirements.
- **Paper:** Rongxin Zhu, Jey Han Lau and Jianzhong Qi. [Factual Dialogue Summarization via Learning from Large Language Models](https://aclanthology.org/2025.coling-main.302/). COLING 2025, pp. 4474–4492, including the appendices.
- **Team repository:** [kamyarfaz/symbolic_distill_contrastive_summ](https://github.com/kamyarfaz/symbolic_distill_contrastive_summ). The 8 Dec schedule revision supersedes the internal deadlines in `59d443e` and earlier team plans; the independent assignments and experimental protocol remain as specified above.
- **Upstream:** [731935354/symbolic_distill_contrastive_summ](https://github.com/731935354/symbolic_distill_contrastive_summ); inherited implementation reviewed from `d29d2bc`.
- **Checkpoints:** Google's [FLAN-T5-small](https://huggingface.co/google/flan-t5-small) and [FLAN-T5-base](https://huggingface.co/google/flan-t5-base).
- **Membership:** supplied official-assignment roster for Team 32, RAWR.

This is a proposed independent-work organization under the professor's brief. Record agreed changes to scope and experimental settings here so all five packages remain interpretable together.
