# Do small models learn addition sooner when the answer runs in carry order?

[Workshop catalog](../README.md) · [Replay](REPRODUCE.md) · [Gate](gate.json) · [Results](results/result.json)

The carry-first readout did not give a reproducible advantage in these two
matched starts. By cutoff, three of four runs answered at least 93% of test
items exactly; none qualified across **all eight** carry patterns at two
successive saves. This is a single-operation measurement, preceding any
test of a grouping cue.

## What changed

Both arms see identical two-operand, three-digit addition problems. The
ordinary arm emits the four-digit sum with the most significant digit first.
The other emits units first, then tens, hundreds and thousands. Decode both
to ordinary integers for interpretation. Token counts, answer masks, and
labels as a multiset per item match; only the order of the four digit targets
changes. Greedy free generation must get the whole answer right for both
orders of each held-out operand pair.

The exact source balances the 8 combinations of outgoing carries.
Training has 10,240 unordered operand families, 1,280 per carry pattern.
Development has 512 disjoint families, each shown in both operand orders.
Validation and confirmation are also disjoint. The confirmation panel
stays unscored. [Native audit](REPRODUCE.md#materialize-and-verify) compares
the actual packed masks and positions. The observer verified all 4,096
applied batches (1,310,720 targets) in each cell. The two within-seed
starting weight files matched byte for byte.

Models are 14,553,984 trainable parameters: six width-384 layers, six heads
and FFN width 1,536. Four distinct Arc Pro B70s ran BF16 training with
Model Lab `6b488cbdbc7796ed57d0d386e35608e60de0acbe` and PyTorch
`2.15.0+xpu`; native exact development readout was CPU FP32.
This native adaptation of [Teaching Arithmetic to Small Transformers](https://arxiv.org/abs/2307.03381)
uses independently generated data, a different training/runtime recipe,
and stricter carry-stratum qualification. It is not an exact replication
of their published benchmark.

## Acquisition and remaining errors

| Order / start | Pairs at 2,048 /512 | Pairs at 3,072 /512 | Final pairs /512 | Final items /1,024 | Weakest final carry pattern /64 |
| --- | ---: | ---: | ---: | ---: | ---: |
| normal / 937 | 402 | 418 | 468 | 966 | 54 |
| normal / 941 | 385 | 449 | 383 | 853 | 31 |
| reverse / 937 | 384 | 443 | 449 | 958 | 50 |
| reverse / 941 | 207 | 398 | 493 | 1002 | 57 |

The ordinary arms led both matched pairs at update 2,048. Final
rankings disagreed across starts. The strongest endpoint, reverse
941, averaged 493/512 pairs but had 57/64 on the weakest carry pattern;
its previous save also missed. The frozen bar was 58/64 **in every
pattern** at two consecutive saved checkpoints and retention through the
cutoff. The ordinary 941 run lost 66 exact pairs from updates 3,072 to
4,096, so more updates did not monotonically improve this metric.

All 317 endpoint errors still had the correct four-digit format.
[Error slice](results/errors.json): 291 were exactly ±10, ±100 or
±1,000 away from the true sum. Only eight matched removing every
carry. Correctness is concentrated near decimal place boundaries;
the error distribution by itself cannot identify an internal carry
mechanism. A focused next assay could separate carry-specific work
from other addition by testing a single column's verified carry-in
against a same-format sham, on fresh matched problems. Do not
automatically promote digit reversal or reopen the earlier grouping
treatment. No evidence-bit arm was run here.

## Fresh tens-column positive control

Four single-field variants per world cross a units edit that changes the
incoming carry and a hundreds edit that leaves the tens answer unchanged.
All 320 prompts were outside the union of the earlier source families,
including all operand swaps. No previous confirmation predictions were read.
Replay frozen reverse-output checkpoints on CPU and score the decoded tens
digit exactly in all four variants. The two starts went 79→79/80 and
66→76/80 from updates 3,072 to 4,096. Both cleared the local 72/80 end gate;
one had room to improve at the earlier save. This qualifies a **single
column**, not general addition. A learned cue has not yet been tested.
See [local readout](results/tens-control.json) and [replay](TENS-CONTROL.md).

[Matched carry-bit follow-up](CARRY-BIT.md): both cue endpoints used the
bit; neither start qualified earlier than its sham control.
