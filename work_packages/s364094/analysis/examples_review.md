# Failure analysis on the stress pairs

`worst_pairs.md` holds the full text of the three lowest-gap pairs per model.

## Which pairs are wrong

| Dialogue, pair | small | base | What the corrupted summary changes |
| --- | --- | --- | --- |
| f4b2f6e6, 2 (Troy and Colin) | wrong | wrong | Colin becomes Courtney's cousin and "really funny" |
| f957f7ef, 2 (group work) | wrong | wrong | Pat becomes incompetent, Kelly becomes frustrated |
| fbf2f9ad, 0 (Jane's kitten) | wrong | correct | An argument about politics and a dog are invented |
| f2d92c01, 0 (Jackson's video) | wrong | correct | Jackson is confident he will pass, the video is a motivational speech |
| f2d92c01, 1 (Jackson's video) | wrong | correct | Same dialogue, second pair |

## Compared with SeqDistill

SeqDistill uses the same targets without the margin loss.

- The gap is larger in 56 of 60 pairs for small and in all 60 for base.
- Small fails on exactly the same five pairs. Base corrects one of SeqDistill's three errors.
- The gap grew least on the third of pairs that were hardest for SeqDistill (small +0.07, base +0.09) and most on the easiest third (small +0.20, base +0.14).

A possible reason is that the margin of 15 is never reached, so the loss keeps pushing on easy dialogues. This was not tested.

## Label quality

The teacher's error note for f2d92c01, pair 0 mentions a funny cat video and a heated argument. Neither is in the dialogue. The teacher labels are therefore not fully reliable.
