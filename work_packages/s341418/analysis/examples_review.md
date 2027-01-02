# Source-based review of lowest-gap MLE pairs

Prepared with AI assistance on 6–7 December 2026; s341418 should review these interpretations
before submission. This is a qualitative analysis of the three lowest-gap pairs per size,
not the independent human label audit assigned to s359602. Pair indices are zero-based.
Full sources/candidates are reproduced in `examples_to_review.md` by the analysis command.
A negative gap means the model gave the intended negative a higher average token log
probability. It does not show that the model generated that negative summary.

## Small, rank 1 — Colin and movie night

- Dialogue ID: `f4b2f6e69ecf0b2ec916754cf4b83fda9c0b74c735d6d17894c88e21b42436ba`; pair **2**.
- Gap **-0.854149**; positive/negative word counts **43/21**.
- **Source evidence:** Troy says Colin is his cousin and that his mother requires him
  to bring Colin to movie night. Courtney describes Colin as someone who creeps people
  out. Both react negatively when Troy recalls the remote-control incident.
- **Factual errors in the negative:** it changes the speaker to Courtney, makes Colin
  her cousin, and describes him as funny. The family relationship and speaker attribution
  contradict the dialogue; the positive personality description is unsupported.
- **Positive-label limits:** the intended positive is broadly supported, although
  "caused trouble last time" is an inference from the unspecified remote-control incident.
- **Interpretation:** the negative is much shorter. Length normalization prevents a
  simple total-token penalty but does not remove differences in lexical predictability
  or content. This example alone cannot establish that length caused the preference.

## Small, rank 2 — Jackson and studying

- Dialogue ID: `f2d92c015d012346d18ec77f29fecbb3dd770e8666a5b054c69274828ec7745e`; pair **1**.
- Gap **-0.547500**; positive/negative word counts **39/38**; both have **50 target tokens**.
- **Source evidence:** Jackson posts a video; Mike tells him to return to studying and
  Martha agrees. Jackson dismisses studying and says he does not expect to pass the year.
- **Factual errors in the negative:** a professional-gaming career and dropping out are
  invented; Mike's encouragement reverses his request to study. The source does not
  establish that Martha is impressed or that Jackson accepts a career proposal.
- **Positive-label limits:** "intends to not pass" turns Jackson's prediction into an
  intention. His tone may be joking or frustrated, so that clause overstates the source.
  The positive is closer to the dialogue but should not be treated as perfectly verified.
- **Interpretation:** the candidates have equal target-token counts, so a simple target
  length difference does not explain the preference. Plausible continuation patterns
  may matter, but the measured likelihoods do not identify their causal contribution.

## Small, rank 3 — Jane's kitten

- Dialogue ID: `fbf2f9adc50357569ba2f82b65e55870e18a6754ac8d293b82e407f947a3d5bd`; pair **0**.
- Gap **-0.385330**; positive/negative word counts **50/76**.
- **Source evidence:** Jane takes a detour after an accident blocks her route, finds a
  kitten, asks around without finding an owner, takes him home and names him Charles.
  Francis suggests visiting before the kitten grows old.
- **Factual errors in the negative:** the political argument, internet picture, stuffed
  animal, completed visit and revelation that the pet is a dog are invented. The dog
  claim directly conflicts with the conversation about the kitten.
- **Positive-label limits:** the main event sequence is supported. Francis's visit is
  proposed rather than confirmed; "plans to visit" is a slightly stronger paraphrase.
- **Interpretation:** this negative is longer, so the three selected failures do not all
  fit a "shorter negative wins" pattern. A fluent narrative can obtain higher normalized
  likelihood despite unsupported events. That is an observation here, not a causal test
  of fluency or a statement that all longer corruptions are preferred.

## Base, rank 1 — Colin and movie night

- Dialogue ID: `f4b2f6e69ecf0b2ec916754cf4b83fda9c0b74c735d6d17894c88e21b42436ba`; pair **2**.
- Gap **-0.625935**; positive/negative word counts **43/21**.
- This is also small's worst pair. Troy identifies Colin as his cousin and explains
  his mother's insistence; the negative incorrectly assigns the cousin and the message
  to Courtney and replaces their discomfort with an unsupported positive personality claim.
- The positive's account of the prior remote-control incident is inferential, since its
  details are absent. Base reduces the negative gap compared with small, but still prefers
  the corrupted version. Shorter wording is a possible contributor, not an established cause.

## Base, rank 2 — Jackson and studying

- Dialogue ID: `f2d92c015d012346d18ec77f29fecbb3dd770e8666a5b054c69274828ec7745e`; pair **1**.
- Gap **-0.262721**; positive/negative word counts **39/38**, with **50 target tokens** each.
- The negative invents professional gaming and reverses Mike's advice to study. Martha's
  reaction does not establish approval of a career plan. These claims are unsupported.
- The positive also overstates the dialogue by converting Jackson's expectation of failure
  into an intention to fail. The source supports his dismissive statement, not a definite
  decision about passing. This label uncertainty remains relevant for both model sizes.
- Base's gap is less negative than small's, but equal candidate token counts show that
  length alone cannot account for this observed preference.

## Base, rank 3 — Group work and acceptance

- Dialogue ID: `f957f7ef24f473fea1e781cb01a0ac5e45046951dedbda590c48d4d07ec5cb29`; pair **2**.
- Gap **-0.215918**; positive/negative word counts **57/45**.
- **Source evidence:** Jeff believes the work is almost done; Pat anticipates more tasks.
  Kelly welcomes additional pay and says she does not mind the work. Norman calls the job
  pointless. Jeff hopes their work will be accepted, while Kelly asks why it would not be.
- **Factual errors in the negative:** Pat's incompetence and the group's lack of effort
  are invented. Kelly's frustration and doubts reverse her expressed acceptance of the
  work and her question about rejection. Jeff's hopes are stronger uncertainty than the
  negative's uncomplicated optimism suggests.
- **Positive-label limits:** the intended positive follows the main positions accurately;
  "expressing confusion" is an interpretation of Kelly's question, not a directly stated
  feeling. The negative mixes the supported Norman statement with several invented claims.
- **Interpretation:** base still assigns a higher normalized likelihood to that mixture.
  Its shorter wording may contribute, but no controlled length or fluency intervention
  was performed, so neither mechanism can be established from this pair.

## What these examples support

The selected failures contain role swaps, unsupported intentions and invented events.
They also expose uncertainty in some intended positives. MLE optimizes reference-token
prediction without explicit training against these corruptions, and higher likelihood
need not imply source support. The examples demonstrate that limitation for these frozen
checkpoints; they do not prove a specific causal explanation or estimate human factual
accuracy. The three lowest-gap examples per size are deliberately selected failures,
not a representative sample of all 60 pairs. Global estimates stay in the unchanged
intended-label protocol, and the independent human audit remains another student's task.
