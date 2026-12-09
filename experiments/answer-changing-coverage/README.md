# When a repeat changes the answer

[Workshop catalog](../README.md) · [Replay](REPRODUCE.md) · [Qualification rule](gates.json) · [Baseline results](results/baseline.json) · [Late diagnostic](results/late.json) · [Verdict-order audit](VERDICT-ORDER.md)

Does revisiting the same situation with a different correct answer teach
an evidence-selection rule sooner than revisiting it with a harmless
surface change? The first requirement is an ordinary baseline that learns
the rule across starts. This pilot did not meet that requirement.

## Matched design

Each example shows two conflicting receipt verdicts and a supplied
left/right pointer. The answer is the selected verdict. A separate A/B
tag has no effect on the correct answer. Withhold all key names across
splits. On evaluation, a world passes only if the model answers correctly
for both pointer choices under both tags. This rules out always
returning the same verdict for a given world. It does not test unmarked
identity matching or unrestricted paraphrase.

Across 32 training blocks, use 128 new worlds per block. The first four
updates in each block are identical in both streams. The next four
revisit the same worlds in the same slots. In the proposed treatment the
pointer changes and so does the answer. In the ordinary baseline only
the irrelevant tag changes. Both pack to 8,192 rows, 4,096 shared first
exposures, and 96 applied answer/EOS targets per update. Every
query × tag × correct-answer cell occurs four times in each update
of both arms. Native packing and observation verified the masked
optimizer payloads; the treatment was prepared but not trained.
This design changes which world–query combinations are supervised, so
it is not just an example-order comparison.

## Result

Two 1,192,896-parameter baselines each ran 256 updates on a B70
(24,576 applied targets each), with seeds 853 and 857 and the same
optimizer-visible inputs, labels, and masks between starts. This is
not a same-seed runtime replay. Model Lab
`6b488cbdbc7796ed57d0d386e35608e60de0acbe`, PyTorch `2.15.0+xpu`,
BF16 training and CPU FP32 exact readout. All 256 optimizer batches in
each run matched the declared batch traces. An initial auditing error
stopped both first attempts before any optimizer update; the corrected
receipt hashes the trainer's masked labels and active position mask.

| Development checkpoint | Seed 853, strict worlds /64 | Seed 857, strict worlds /64 |
| ---: | ---: | ---: |
| 192 | 2 | 0 |
| 200¹ | 0 | 0 |
| 208¹ | 32 | 0 |
| 216¹ | 64 | 0 |
| 224¹ | 64 | 4 |
| 232¹ | 64 | 0 |
| 240¹ | 64 | 0 |
| 248¹ | 64 | 0 |
| 256 | 64 | 30 |

¹ Later CPU reads of previously saved checkpoints, on the same
development panel. These did not change the prespecified qualification rule.
The full [baseline trajectory](results/baseline.json) starts at update 0.

The extra reads located one transition: seed 853 went from none to half
to all worlds in sixteen updates, and remained at 64/64 through cutoff.
Seed 857 never reached the 58/64 threshold. Matching exposure therefore
did not make acquisition timing reproducible at this budget. This is
a useful bracket for one initialization, not evidence of a universal
threshold or of an effect of answer-changing revisits.

**Decision:** Do not run the treatment at this cutoff. No confirmation
examples were scored. Use genuinely different evidence to qualify a
baseline before investing in a treatment comparison. Preserve the eight-update
checkpoints: scoring a sparse grid hid the partial state.

## What the strict score did not test

The [frozen verdict-order audit](VERDICT-ORDER.md) adds the missing
agreement cases. At update 216, seed 853 got 64/64 conflicting worlds,
but 0/512 single-edit agreement items: it returned the opposite of
the common visible verdict on every item. Seed 857's 30 endpoint passes
were all in one of the two verdict orders. Future selection comparisons
should require both orders and agreement before interpreting a strict
score as a general rule. This does not change the original gate.
