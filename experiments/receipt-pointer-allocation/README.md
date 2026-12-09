# Does spending more training on disagreements teach a pointer rule faster?

[Workshop catalog](../README.md) · [Native replay](REPRODUCE.md) · [Extreme allocation](results/result.json) · [Support-preserving allocation](results/weighted-result.json)

The [receipt-pointer pilot](../receipt-pointer/README.md) established that
a 4.52M model can report the verdict from a supplied row pointer. In this
test a receipt pair may agree, in which case the pointer does not change
the correct verdict, or disagree, in which case it does. We ask whether
putting more of a fixed budget into disagreements makes the model learn
that rule earlier without losing correctness on agreement.

If both verdicts and the pointer are visible, the pointer determines the
answer. If the pointer and requested ID are hidden, a predictor that sees
both verdicts can guess correctly on all agreement rows and at most half
the conflicting ones in this balanced design. Its item ceiling is
(1-p/2) at conflict fraction (p). A disagreement supplies one bit
of conditional answer information and an agreement supplies zero. This
does not make repeated conflict prompts independent bits or new facts.

Each experiment compares equal budgets, initialization within seed,
answer tokens and supervision positions. Model Lab trained the unchanged
model in BF16 on separate Arc Pro B70 devices and used CPU FP32 for
native exact eval. Held answers use a frozen 64-pair development panel
disjoint from train/validation pairs and earlier receipt studies (half
share a suffix, half share neither key component). The follow-up keeps
that panel for direct comparisons, rather than claiming an independent
panel replication.

## Removing agreement entirely made the rule slower and less reliable

The 50% training stream has 8,192 distinct presentations. The 100%
stream has 4,096 distinct presentations repeated twice: it keeps the
selected row, query and order intact and changes only the other row's
verdict in the agreement examples. The positive-control verdict, source
worlds and loss masks remain unchanged.

| Applied targets | Ordinary strict conflict | Conflict-only strict conflict | Ordinary strict agreement | Conflict-only strict agreement |
| ---: | ---: | ---: | ---: | ---: |
| 3,072 | 0/64 | 0/64 | 64/64 | 0/64 |
| 6,144 | 64/64 | 0/64 | 64/64 | 0/64 |
| 12,288 | 64/64 | 0/64 | 64/64 | 0/64 |
| 24,576 | 64/64 | 0/64 | 64/64 | 0/64 |
| 49,152 | 64/64 | 64/64 | 64/64 | 0/64 |

Even on the second clock, the 100% arm did not simply experience too
few conflicts. At **8,192 actual conflict encounters**, both arms had
seen all 4,096 distinct conflict prompts across the same 128 source
worlds. Ordinary was at 64/64 strict conflicts (512 updates); the
conflict-only arm was at 0/64 (256 updates). At its endpoint the
conflict-only arm got 672/2,048 agreement items and zero complete
agreement groups. On its training support, copying the marked row
and inverting the unmarked verdict are equally good rules. That is
an identifiability warning, not a diagnosis that the model used a
particular shortcut. [Native exposure recount](results/decisive-exposure.json).

The result rules out the tested 100% allocation as a useful default,
not a modest weighting that keeps every case.

## Keeping every example avoids the failure, but did not move the gate

The follow-up uses exactly the same 8,192 distinct prompts in both
arms. The ordinary arm gives every prompt weight 2. The 75% arm
gives agreements weight 1 and disagreements weight 3. Thus both
streams have 16,384 applied slots per complete loader pass. Slots have
the same answer, source world, record order, tag and query in both arms.
That controls which examples exist in training, not when each unique
example is first encountered in the native shuffle.

| Seed | First observed strict conflict pass, 50% | First observed strict conflict pass, 75% | Endpoint agreement, both |
| --- | ---: | ---: | ---: |
| 619 | 64 updates | 64 updates | 64/64 |
| 773 | 128 updates | 128 updates | 64/64 |

Both seeds ended at 64/64 in both scopes. Seed 773 did show a transient
lead at step 64 (0/64 vs. 20/64 complete conflict groups; 1,618 vs.
1,808 of 2,048 individual conflicts). The held-out item signal did not
move the predeclared gate. An exploratory check used the saved step
96, without another train: both arms were already at 64/64. The
seed-619 crossing is only localized to (32, 64], seed 773 to (64, 96]
for both arms. These ties bound the resolution of this check; they do
not prove the trajectories are identical.

At step 64, the exact native conflict counts for 50% and 75% were
1,038 vs. 1,522 (seed 619) and 1,044 vs. 1,551 (seed 773). Those are
encounters; distinct conflict prompts were respectively 972 vs. 1,342
and 974 vs. 1,348. [Full recount](results/weighted-decisive-exposure.json)
· [Post hoc midpoint](results/weighted-midpoint.json).

**Decision.** Keep the balanced mix as the control. Do not promote 75%
weighting or run a fraction sweep based on the transient item lead.
The failure from removing all agreement and the tie when keeping every
example are separate results. Next test the width requirement on this
qualified task instead of inflating the sampling experiment.

Model Lab commit `6b488cbdbc7796ed57d0d386e35608e60de0acbe`,
PyTorch 2.15.0+xpu. The two extreme-allocation run IDs are
`mol-pointer-coverage-ordinary-619-b70` and
`mol-pointer-coverage-enriched-619-b70`. The four follow-up runs use
`mol-pointer-dose-{ordinary,weighted}-{619,773}-b70`. Both documented
build blocks independently reproduced the native protocol and input
fingerprints, with no accelerator replay required.
