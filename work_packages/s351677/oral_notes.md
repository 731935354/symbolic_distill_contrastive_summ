# Oral preparation · SeqDistill

- **Question.** How does model size affect factual dialogue summarization
  under SeqDistill? What changes compared with a human-only MLE target?
- **Method.** Both students start from public, instruction-tuned FLAN-T5
  weights. Full fine-tuning uses one uniformly sampled target per dialogue
  draw, from one human and three GPT-3.5 Turbo summaries. The optimizer
  budget is equal for both sizes.
- **Checkpoint selection.** Fit on 159 dialogues. Select by AlignScore on
  20 different development dialogues every 50 updates. Small selected
  step 200 and Base step 50. Both still ran all 300 updates.
- **E1.** On 819 test chats, Base scores higher and costs more to run.
  SeqDistill generates longer summaries than MLE, with lower ROUGE-L in both
  sizes but higher AlignScore for Base in this run.
- **E2.** Give the model two full candidate summaries and compare their
  log probabilities per token. This tests pair preference. It differs from
  generating a new summary and then measuring its factual support.
- **Example.** Both sizes preferred a false statement saying Colin was
  Courtney's cousin. Troy says Colin is his cousin. The pair also varies
  in length and wording, which complicates the interpretation.
- **Limits.** One seed, modest development and stress sets, noisy teacher
  labels and automatic metrics. The bootstrap groups the three pairs per
  dialogue and does not measure variation across training seeds.
