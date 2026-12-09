# Learning a new receipt operation while retaining old answers

[Mathematics of Learning](../mathematics-of-learning/README.md) · [Replay](REPRODUCE.md) · [Protocol](protocol.json) · [Results](results/result.json)

Can one small supervised update teach OR to a model that already
answers two operands and their conjunction? Both
[4.52M AND parents](../receipt-pointer-composition/README.md) passed
16/16 worlds in each legacy scope: seed 619 at step 1,024 and seed 773
at step 512. Native verification matched each child's zero-step weights
to its parent. The optimizer and data cursor started fresh.

Train on 3,456 rehearsal examples and 1,152 OR examples from eight
original support worlds; validation uses eight disjoint worlds. Each
child uses 24,576 applied targets over 256 updates on one Intel Arc
Pro B70 at Model Lab commit 6b488cbdbc7796ed57d0d386e35608e60de0acbe.
Training finished within 35 seconds of launch. Scoring, verification,
and collection brought total local elapsed time to 142 seconds. For
each score, a held world passes only if every applicable answer is
right. The gate requires 15/16 worlds in all ten scopes of the 9,216-prompt
panel at the cutoff, in both starts.

Before tuning, direct D passed only the all-fail OR scope. Exact OR of
frozen A and B and De Morgan reuse passed all four OR scopes without
weight updates. D is a new supervised marker.

| Parent seed | Child steps | A | B | AND pass/fail/short/missing | OR pass/fail/short/missing |
| --- | ---: | ---: | ---: | --- | --- |
| 619 | 32 | 0 | 0 | 16 / 0 / 0 / 0 | 0 / 0 / 0 / 0 |
| 619 | 64 | 0 | 0 | 16 / 0 / 0 / 0 | 0 / 0 / 0 / 0 |
| 619 | 128 | 16 | 0 | 0 / 16 / 0 / 0 | 0 / 16 / 0 / 16 |
| 619 | 256 | 16 | 0 | 16 / 16 / 16 / 16 | 16 / 16 / 16 / 16 |
| 773 | 32 | 16 | 4 | 16 / 0 / 16 / 16 | 0 / 16 / 0 / 0 |
| 773 | 64 | 16 | 0 | 14 / 16 / 0 / 16 | 0 / 16 / 0 / 0 |
| 773 | 128 | 16 | 0 | 16 / 16 / 16 / 16 | 0 / 16 / 0 / 0 |
| 773 | 256 | 16 | 0 | 16 / 16 / 16 / 16 | 0 / 16 / 0 / 16 |

Neither child met the joint gate. Seed 619 first passed all new
OR scopes between the 128 and 256 saves but missed 160 of 2,304
right-operand items; seed 773 missed 64 of those items, plus 160
determinate OR and 83 short-circuit OR items. All 224 wrong B answers
equaled both the A and the OR answers in their contexts, which cannot
identify the cause. Both original models got every B item right.

## The old answer was still accessible through another route

On the same development worlds, swap the two bundles and query A.
This preserves the evidence relevant to the original B query.
Changing only the query to A without swapping is the sham. The
swap restored all 224 missing B answers without changing weights or
breaking any formerly correct result: both children went from 0/16
to 16/16 complete worlds. The sham was 864/2,304 items and 0/16
worlds at both parents and children, repairing none of the errors.
The frozen parents already passed the swap. This isolates an
observable problem with the B interface; it does not prove a
mechanism or turn the adaptation into a pass.
[Diagnostic scores and hashes](results/right-route.json).

There is no rehearsal-only or fresh-optimizer-only control. The
joint effect is measured, but the cause of interference remains
open. Close the recipe at this budget and retain exact composition
of the qualified frozen operands for this typed task.
