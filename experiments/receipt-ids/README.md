# Can the model match an ID without a supplied pointer?

[Workshop catalog](../README.md) · [Exact replay](REPRODUCE.md) · [Protocol](results/protocol.json) · [Results](results/result.json)

The [receipt-pointer pilot](../receipt-pointer/README.md) established
that this 4.52M model can read an externally supplied selection. This
comparison takes the pointer away. Each receipt and query reserves
exactly two token slots:

| Arm | First slot | Second slot |
| --- | --- | --- |
| Atomic first | Unique ID | Constant filler |
| Atomic second | Constant filler | Same unique ID |
| Compound | Shared first component | Shared second component |

All three arms see the same example order, verdicts, target tokens,
loss masks, model settings and seed. Each starts from the same verified
weights and trains on one B70 in BF16. The compound identities
cover an eight-by-eight grid. In every case the two candidates share
exactly one component; half share the first and half the second. A
single-coordinate matching rule must tie on one stratum. Which row
is newer, the displayed order, verdict assignments and the unrelated
tag are all balanced independently of the queried match.

The 128 training, 32 validation and 64 held-out pairs are disjoint
from each other and from the previous receipt study; the 64 keys
themselves all appear in training. Every held pair contributes 32
conflict cases and 32 agreement cases. Count a strict pass only if all
32 cases in the relevant scope are exact. The endpoint gate was at
least 58/64 for conflict and agreement, including at least 29/32 in
each collision stratum. These are familiar IDs in new pairings, not
claims about unseen aliases.

The native audit verifies the matched token layouts after packing.
The atomic and compound arms necessarily use different subtoken
frequency distributions and vocabularies. The reciprocal atomic
placements test positional sensitivity, but do not make ID length
the only interpretation of a gap. No model-size or abstention claim
follows from this single seed.

## Result: shortening the identifying field did not rescue matching

| Arm | Strict conflicts at 49,152 targets | At 98,304 | At 147,456 | Familiar conflicts at endpoint |
| --- | ---: | ---: | ---: | ---: |
| Atomic first | 0/64 | 0/64 | 0/64 | 0/16 |
| Atomic second | 0/64 | 0/64 | 0/64 | 0/16 |
| Compound | 0/64 | 0/64 | 0/64 | 0/16 |

All three arms got **64/64** strict agreement groups at all three saves
and **16/16** on familiar agreement at the endpoint. On every held
conflict at the endpoint, all three emitted `fail`, for exactly 1,024
of 2,048 correct items but zero complete groups. The familiar panel
used eight actual training pairs per shared-slot stratum and every
presentation from those pairs. The endpoint result is not merely a
failure to transfer to new pairs.

**Decision.** Stop the atomic-versus-compound branch at this budget.
Do not infer a universal size or tokenization limitation, and do not
advance abstention. A separate matched check can move the query before
the records to test an earlier opportunity to use it; preserve the
already qualified supplied-pointer control.

Run IDs: `mol-receipt-ids-atomic_first-619-b70`,
`mol-receipt-ids-atomic_second-619-b70`, and
`mol-receipt-ids-compound-619-b70`. All finished on December 9 UTC.
Model Lab `6b488cbdbc7796ed57d0d386e35608e60de0acbe`, PyTorch
2.15.0+xpu; CPU FP32 for exact evaluation. The documented rebuild
reproduced protocol and native pack fingerprints. No new architecture
or optimization settings were introduced.

## Does putting the query first help?

The compound arm used the order `Record / Record / Checkpoint / Tag`.
A final one-variable check moved `Checkpoint` to the front. The exact
ordered examples, answers and checkpoint IDs were reused. Native
packing verified equal token multisets per row, equal total lengths
and identical supervision. The repeat used the same B70 as the
compound reference and the same initial weights and train budget.
This measures the net effect of query placement, not its mechanism.

It scored **0/64 strict conflicts at all three saves**, and **64/64
agreement**. The conflict output was always `fail`. The difference in
when the requested ID became visible therefore did not rescue the
tested model and format. Close this direct-ID branch instead of
running more permutations or scaling it. Run:
`mol-receipt-query-first-619-b70`, completed December 9 UTC.
[Exact replay](QUERY-FIRST-REPLAY.md) · [Result](results/query-first-result.json)
