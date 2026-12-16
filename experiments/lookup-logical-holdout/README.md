# Can a tiny model combine a trained rule in a logically unseen pair?

[Workshop experiments](../README.md) · [Predecessor](../sparse-canary-qualification/DENSITY.md) · [Reproduction](REPRODUCE.md)

**Result:** the held-logic runs retained **30/30** complete groups for
known logic under new names, but scored **2/30 and 0/30** for genuinely
withheld logical combinations. The same-size full-support controls
scored **30/30** for both. The ordinary validation score was near perfect
for all four. The continuation probabilities measured on the actual
held-out problem clearly separated them.

## What this test changes

The earlier experiment held out names but showed all 32 binary logic
tuples. This experiment removes an entire neighborhood in the same
binary task. Let the first map be `a`, the second be `b`, and answer
`b[a[p]]`. For the pair `a=(0,1), b=(0,1)`, hold out that pair and its
four one-entry edits for **both** query positions `p`. This removes
10/32 canonical input tuples, leaving 22. Every one of the four map
forms still occurs in both roles; the exact logic test is not balanced
over every primitive or nuisance feature.

The full and held-logic arms use the same 1,197,440-weight architecture,
matched initial weights by seed, 192,000 supervised targets, WSD
schedule, and identical masks and validation bytes. In the 8% ordinary
stream, replace the 1,600 R optimizer rows with held tuples by sampled
allowed rows of the **same name pair, query position and answer**.
The only changed inputs are those R rows; 62,400 other rows are
identical, including all literal-copy I rows. R stays at 5,120 rows.
This replacement changes the frequency of retained tuples, so it is a
support-at-fixed-budget comparison, not an independent test of each
primitive's frequency. The native training array audit verified exactly
the requested indices. The passive validation pack was unchanged and
no adaptive saving or stopping used it.

## Frozen results

The original new-name development families supply two 30-group slices:
one around the withheld map pair, and one around the opposite pair and
its four edits (all seen in both optimizer streams). Both use matching
name families. Each exact group requires base, query flip, and all four
one-entry edits to be correct. Group count is not a count of independent
logical tuples. Both full-support controls and the seen-logic slice of
both held-logic runs cleared 27/30 at cutoff, as did all literal-copy
controls. Only the held-logic slice failed. Neither held-logic run
sustained 27/30 at any fixed checkpoint. Seed 619 reached 24/30 at
1,536 and dropped to 2/30 on each of the last three fixed reads.

| Seed | Optimizer support | Native validation perplexity | Seen-logic groups | Held-logic items | Held-logic groups | Held-logic verdict NLL (nats) |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 619 | full | 1.000000035 | 30/30 | 180/180 | 30/30 | <0.000001 |
| 619 | holdout | 1.000000040 | 30/30 | 147/180 | 2/30 | 0.993 |
| 631 | full | 1.000000003 | 30/30 | 180/180 | 30/30 | <0.000001 |
| 631 | holdout | 1.000012470 | 30/30 | 124/180 | 0/30 | 0.518 |

The native validation check reads the first 16 batches of eight rows.
Those 128 rows are **all ordinary one-hop A receipts** (384 supervised
targets); neither two-hop R nor literal I was sampled. There is no
contradiction in nearly perfect perplexity for that sampled task and
wrong answers elsewhere. A separate CPU ranking pass calculates the
**full-vocabulary negative log probability of the exact two-token
verdict continuation** on the shared 180 held-logic items, using the
native scores and verified token boundaries. Renormalizing over only
the two offered verdicts gives almost the same NLL at cutoff (0.993
and 0.517 for the held-logic arms), so this gap is not merely probability
mass leaking to off-list outputs. At cutoff, both models still got
30/30 on each final-map edit slot, but only 12/30 and 6/30 on the
query flip. This pattern is behavioral, not a claim about internal
circuits.

[Exact results and checkpoint hashes](result.json) ·
[Packed input audit](packed.json) · [Frozen protocol](protocol.txt).
The two held-logic runs trained to the predeclared cutoff in 60–61
seconds each on one B70; no new full-support runs were needed. No
confirmation data were read.

## What this adds, and what it does not

[Compound-divergence evaluation](https://arxiv.org/abs/1912.09713)
already established the value of separating novel combinations from
novel primitives. [Metric sensitivity of emergence](https://arxiv.org/abs/2304.15004)
already shows how thresholded measurements can create apparent jumps.
[Chinchilla](https://arxiv.org/abs/2203.15556) studies compute allocation
and loss; this fixed-size, fixed-exposure check does not test that
scaling result. The contribution here is a reproducible matched
counterexample to **using an easy or incomplete validation sample as
a capability certificate**, not a new generalization principle.
Probability scoring on the relevant inputs did expose the gap; strict
groups show why a high item average is not sufficient either.

**Decision:** close the tested recipe without claiming a new lever or
a failure of scaling laws. If a future intervention deserves a test,
its claim is that at *fixed* size, targets and optimizer, it improves
both the probability of valid answers and strict transfer on a
predeclared logical holdout while retaining known behaviors. Compare
against an ordinary dose baseline instead of treating a sharp score
jump as the mechanism.
