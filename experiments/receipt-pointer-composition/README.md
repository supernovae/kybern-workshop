# Can a known failure settle the result when the other check is unknown?

[Workshop catalog](../README.md) · [Native replay](REPRODUCE.md) · [Protocol](results/protocol.json) · [Direct results](results/result.json) · [Frozen operand replay](results/operand-replay.json)

The [single-bundle task](../receipt-pointer-selectivity/README.md)
qualified answering only when the displayed evidence settles a
verdict. We put two such bundles in one prompt. There is a separate
query for each operand and a third query for their conjunction. The
target is `pass` only if both branches pass, `fail` if either must
fail, and `skip` only if the joint verdict is still undecidable.
The model must distinguish **at least one certain failure** from
merely having an indeterminate operand.

We trained two fresh 4.52M starts on exhaustive truth tables for 32
training worlds and validated on eight. Six exact conditions cover
16 held worlds whose local record pairs do not occur in train or
validation. There are 6,912 held presentations. The source oracle
independently checks all answers. The cutoff requires at least 15/16
complete worlds in each condition in both seeds at update 1,024.

## Direct short-circuiting was not stable

| Seed | Step | Left / right | Both pass | Both determinate fail | Known fail + unknown | Jointly unresolved |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 619 | 512 | 16/16 each | 16/16 | 16/16 | 2/16 | 16/16 |
| 619 | 1,024 | 16/16 each | 16/16 | 16/16 | 16/16 | 16/16 |
| 773 | 512 | 16/16 each | 16/16 | 16/16 | 16/16 | 16/16 |
| 773 | 1,024 | 16/16 each | 16/16 | 16/16 | 12/16 | 16/16 |

At 128 updates, seed 619 scored 16/16 on the short-circuit slice
while failing both operand gates and every other conjunction scope.
That early slice alone did not establish rule acquisition. At 512
and 1,024, both operands were correct across all held worlds in the
same context; this localized the remaining error to combining them
in a direct answer, rather than to the separately read operands.

The 28 errors at seed 619 step 512 were false skips with the
**left** branch definitively failing. The four at seed 773 step
1,024 were false skips with the **right** branch definitively
failing. An exact AND of the two generated operand answers repaired
all 32, without retraining. The wrapper uses two model calls per
context; we measured accuracy, not the resulting latency or whether
a model internally ran that exact rule. A consumer that already has
both typed operands can combine them deterministically.

## Targeted weighting: one bounded check

Both arms have the same 13,824 distinct source presentations,
27,648 slots, the same answer sequence and supervision masks, and
identical validation and held panels. The control repeats every row
twice. The weighted arm reallocates 640 duplicate slots from
determinate failures to matching short-circuit failures. The typed
verdict stays `fail`; only the passing branch's selector changes
from L/R to U. Both sides receive the same number of extra slots.
This tests whether extra opportunities on one exact failure case
help; it is not a novelty or general-diversity intervention.

The prespecified practical gate requires at least 15/16 on all
scopes at the cutoff in both seeds, reliable short-circuiting at
512 and 1,024 without damage to other scopes, and an improvement
over the matched ordinary arm.

| Seed | Ordinary short-circuit groups at 512 / 1,024 | Weighted at 512 / 1,024 |
| --- | ---: | ---: |
| 619 | 13/16 · 16/16 | 7/16 · 16/16 |
| 773 | 16/16 · 16/16 | 16/16 · 16/16 |

All four arms reached 16/16 on all six scopes by 1,024 in this
follow-up. The weighted arms had better non-short-circuit stability
at 512, but the targeted case was **worse** in one seed and tied
in the other. The promotion gate was not met. At step 512 the
actual short-circuit encounters increased from 755 to 1,129 in
seed 619 and from 749 to 1,141 in seed 773. That is more exposure,
not more new source facts: all arms had encountered the same 640
distinct targeted rows by the endpoint.
[Targeted scores](results/weighted-result.json) · [Native exposure recount](results/weighted-short-exposure.json).

**Decision.** No further short-circuit weighting sweep. Preserve
the exact typed composition baseline. The ordinary doubled support
was sufficient at this budget in both starts, but differences
between the original and repeated-support experiments are not an
isolated causal estimate of replay.

## Frozen control for an OR extension

On the two qualified original snapshots (619 at 1,024 and 773 at
512), a previously unsupervised D query does not qualify OR.
It passed the all-false scope only (16/16, versus 0/16 on each
other scope). Two external controls got 16/16 in all four scopes
in both seeds: OR applied to the already-generated typed operands,
and De Morgan reuse of the AND replies from complemented inputs.
The latter is a deterministic input/output rewrite, not a model
discovering OR. It establishes a zero-training reference for a
small direct-operator adaptation in the same setting.
[Frozen OR control](results/or-cold-result.json).

Model Lab `6b488cbdbc7796ed57d0d386e35608e60de0acbe`, runtime BF16
XPU with native CPU FP32 exact readout. Original IDs:
`mol-pointer-composition-{619,773}-b70`. Weighting:
`mol-composition-dose-{ordinary,weighted}-{619,773}-b70`.
Both documented source/packing replays matched the run hashes.
