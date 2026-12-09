# How much width does the receipt-pointer task need?

[Workshop catalog](../README.md) · [Replay](REPRODUCE.md) · [Results](results/result.json) · [Pointer-swap diagnostic](results/flip-result.json)

Compare hidden width 128 against 256 on the qualified explicit
receipt-pointer task. Both cores have five layers, eight heads, a
3:1 FFN expansion ratio, and the same tokenizer, optimizer settings,
native packed examples, supervision, budgets and held-out prompts.
Head dimensions accordingly change from 32 to 16. This is a single
width-policy comparison under the existing optimization recipe, not
an estimate of the minimum possible parameter count.

| Seed | 4,524,800: first observed strict conflict pass | 1,197,440: first observed strict conflict pass |
| --- | ---: | ---: |
| 619 | 64 updates | 128 updates |
| 773 | 128 updates | 256 updates |

The table uses the same predeclared grid in both widths. An earlier
CPU diagnostic put the wide seed-773 pass at step 96, between grid
points. All arms stayed at 64/64 strict agreement and finished at
64/64 strict conflict. The smaller core averaged fewer seconds per
optimizer update, but not fewer cumulative optimizer seconds at
the reported passing checkpoints (about 3.1 vs. 2.1 and 5.1 vs.
2.7, using the observed step-96 figure for wide seed 773). These
are descriptions of recorded runs under different co-load, not a
controlled wall-time benchmark.

Both widths also passed 64/64 joint conflict groups for each seed
when the pointer was flipped with the checkpoint ID fixed. They
changed the answer to the verdict in the newly marked receipt.
That establishes the same tested behavior at the smaller width,
not an internal mechanism or unmarked ID matching.

**Decision.** Keep both verified specimens. Do not treat 4.52M as
necessary or claim that a smaller core is automatically faster to
qualification. The useful next shape check compares depth and width
at nearly the same parameter count, rather than sweeping widths.

Model Lab commit `6b488cbdbc7796ed57d0d386e35608e60de0acbe`;
PyTorch 2.15.0+xpu. Narrow run IDs:
`mol-pointer-width128-{619,773}-b70`. The wide ordinary reference
is from [the support-preserving allocation study](../receipt-pointer-allocation/README.md).
The exact native training and validation arrays matched byte for byte
for both sizes and seeds; each narrow run used its wide counterpart's
physical B70.
