# MLE method and attribution

## Research source

Rongxin Zhu, Jey Han Lau and Jianzhong Qi (COLING 2025),
[Factual Dialogue Summarization via Learning from Large Language Models](https://aclanthology.org/2025.coling-main.302/),
Section 3.2 and Appendix A.4. The inherited repository is
[731935354/symbolic_distill_contrastive_summ](https://github.com/731935354/symbolic_distill_contrastive_summ),
reviewed from `d29d2bc`. The root Apache-2.0 license and original attribution remain in place.

This owner package is a new local implementation around standard Hugging Face T5;
it does not copy the broken baseline trainer. It follows the human-reference MLE
objective, not SeqDistill, MarginContrast or PairContrast.

For effective batch B with human target tokens y and valid-token counts n:

`L = -sum_{example in B} sum_{valid t} log p(y_t | source, y_<t) / sum_{example in B} n`.

A microbatch contains one dialogue. Its token-mean loss is multiplied by
`n / total_valid_tokens_in_the_eight_dialogue_batch` before backward. Thus gradient
accumulation computes the stated valid-token average even when targets differ in length.
EOS contributes; padding and decoder-start do not. Standard T5 shifts labels internally,
so decoder masks and generation behavior remain those of the library implementation.

## Deliberate departures and upstream problems avoided

- The original `src.finetuning.trainer` import references a nonexistent package. This
  package imports only its own modules and standard dependencies.
- The original custom trainer generates test summaries at each evaluation. This loop
  reads only training/dev records for optimization/selection; test generation is separate.
- The repository's test `.json` file is JSONL, and its source key is `text`. The new loader
  explicitly parses JSONL and all evaluator joins validate IDs.
- The professor's brief governs report/contribution requirements; model sizes, low-data
  splits and the compressed budget are team choices. This is not a numeric reproduction
  of the original large-model, full-dataset 15,000-update study.
- Normalized teacher-forced E2 scores use full summary targets, so a corruption beyond
  the 128-token training cutoff is not silently discarded. Source truncation remains 512.
- The seed, length groups, edit bins, tie tolerance, bootstrap unit and evaluator settings
  match `PROJECT_PLAN.md`. One seed does not characterize training variability.

## Dependencies and evaluator adaptations

- Standard T5: [Transformers 4.30 T5 documentation](https://huggingface.co/docs/transformers/v4.30.0/model_doc/t5).
- AlignScore source, MIT: [yuh-zha/AlignScore](https://github.com/yuh-zha/AlignScore), pinned
  to `a0936d5afee642a46b22f6c02a163478447aa493`.
- UniEval source, MIT: [maszhongming/UniEval](https://github.com/maszhongming/UniEval), pinned
  to `d33e7b6cfebe97b2bafe435adbd818230d5a416a`.
- The official evaluator implementations are loaded from ignored external checkouts;
  their source licenses stay with those checkouts. Local subclasses pin model locations
  and UniEval batch size without changing the scoring equations or question templates.
- The original AlignScore dependency metadata expects Torch <2. This package instead
  uses a documented inference compatibility adaptation on Torch 2.6 / Lightning 1.9.5;
  model hashes and real metric-pilot outcomes must accompany this choice.
- An official legacy Lightning checkpoint is loaded with non-tensor metadata only after
  its hash matches the locked public download. This is scoped to the metric worker.
- Empty generated summaries produce a clear neural-evaluator error rather than an invented
  score; any observed case must be documented and addressed as a protocol decision.

AI assisted implementation and analysis preparation. The student must review changes,
understand the results and accurately state their actual contribution at submission.

## Evaluator input limits

The quality adapters receive the complete normalized source dialogue. UniEval retains
its official 1,024-token input limit, which includes the question/template and context;
long inputs can therefore be truncated inside that evaluator. AlignScore uses its
published `nli_sp` segmentation/chunking procedure. The summarizer's separate 512-token
source limit is the basis of the E1 source-length analysis. Differences between those
limits and automatic evaluator errors should be considered when interpreting long inputs.
