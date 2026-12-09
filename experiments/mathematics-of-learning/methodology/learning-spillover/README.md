# Does resolving one task change how another is learned?

[Structural Learning Spectroscopy](../structural-learning-spectroscopy.md) · [Audit and replay](REPLAY.md) · [Retained evidence](evidence.json) · [Sparse-canary dropout comparison](SPARSE-CANARY.md)

The causal contrast is **training** with source-verified assistance on A versus
a matched sham on A, while B receives identical exposures. At evaluation,
hold the help on B fixed or absent. Changing what a frozen model can access
is a different intervention, not evidence about learning rate.

## What the retained evidence identifies

We re-read 36 existing native answer receipts, four shards per condition
at each of the 49,152, 98,304 and 147,456 applied-target saves. Each receipt
hash, checkpoint, target count, item IDs and accepted answers matched the
published [supplied-pointer](../../../receipt-pointer/results/result.json)
or [unmarked pilot](../../../receipt-binding/results/result.json).
The fixed grouping and source difficulty split are shared versus different
checkpoint suffixes (32 worlds of each per scope). This is the retained
seed 619, not an independent replicate.

| Existing comparison | What it measures | What it cannot identify |
| --- | --- | --- |
| Explicit valid pointer, matched irrelevant marker, and prior no-marker run | On conflicts, valid: 64/64 complete worlds at every save. Sham and no-marker: 0/64 at every save. Sham still got 1,100/2,048 items correct at the middle save. | Removing the inference obstacle changes A. The supplied pointer does not show learning unmarked ID comparison. The prior no-marker run is a historical reference, not another newly randomized arm. |
| Agreement in the same three runs | **All nine cells have 2,048/2,048 items and 64/64 complete worlds**. Difficulty-adjusted coherence is undefined at perfect scores. Disagreement separates arms, but agreement is preserved at every observed save. | Times to acquisition before the first save and retention after the tested exposure are unobserved. Agreement is not an independent B with a separately controlled curriculum. |
| [Selective receipt pair](../../../receipt-pointer-selectivity/README.md) | Both fresh seeds already passed all four scopes at their first scored save, including unsupported conflicts and supported agreements. | Not a matched valid/sham training contrast for B and no observed acquisition interval. |
| [Direct and composed conjunction](../../../receipt-pointer-composition/results/operand-replay.json) | Exact composition of frozen operand outputs repairs all 32 short-circuit errors on already qualified operands. | An inference-time assist is not a learning benefit; prior targeted weighting changed allocation. |
| [Retained OR/route intervention](../../../receipt-pointer-or-adaptation/results/right-route.json) | Swapping equivalent evidence to the left route restores all 224 lost right-route answers with weights fixed; a query-only sham recovers none. | An accessibility intervention does not show preserved route behavior, recovered training, or the gradient mechanism behind the loss. |

The sole nondegenerate adjusted coherence in the pointer conflict audit
was sham at update 1,024: about −5.33e−14 with zero complete worlds. This
tiny excess relative to a 32-slot product is not evidence of usable
association. All other conflict cells have zero normalization headroom
from a never-correct or fully certain set of slots. The item and world
counts are the useful comparisons here. These receipts expose output
behavior and provenance, not matched task-labelled A/B gradients,
representation rank, or interventions on internal activations. Do not
substitute overall gradient norm, a different study or an inferred cause.

**Carry sanity check.** For 100 uniformly weighted ordered decimal units
pairs, units alone are uniform. An observer given only the source-derived
carry can guess the units correctly in 19/100 (10 no-carry pairs yielding
9 and 9 carry pairs yielding 0), versus 10/100 without the bit. The
units should remain invariant under a scoped carry operation, but that
does not make them marginally independent of the cue on ordinary
arithmetic inputs. Output order does not remove this statistical link.
Do not relabel the existing arithmetic units result as independent B.

## Capability interaction matrix

Let an entry be the informative-minus-sham change in B's held-out success
curve at matched applied training targets and matched B exposures. Carry
an uncertainty or censoring label, the assistance used at evaluation,
and measured elapsed/compute costs with that entry. Equal terminal
accuracy does not rule out an early gain or a late loss.

| Upstream change | A with and without help | Independent B: unassisted plain lookup | Dependent B: new two-receipt composition |
| --- | --- | --- | --- |
| Supply the existing L/R receipt pointer | Large scoped assistance on A; agreement preserved at ceiling | Unmeasured: no byte-matched B stream | Unmeasured: frozen external composition only |
| Supply the selected verdict to remove already-solvable ordinary pointer readout | Future primary row: verify the source bit and compare common neutral A probes | **Future primary cell.** Positive or negative change in B with identical exposures; no extra cue on B | Optional second readout on fresh compositions. Compare direct, supported by equal oracle A, and deterministic composition separately. |
| Keep A outputs fixed and move evidence to a known route at inference | Accessibility control, demonstrated in OR adaptation | Not a training contrast | Not a training contrast |

## Smallest future discriminating A/B, not launched

Use the existing scoped receipt-pointer lesson as A: an ordinary L/R
pointer and both verdicts stay visible in **both** arms, so the no-help
task is not the failed ID-binding experiment. On selected A rows alone,
give one token coding the source-computed *selected verdict* or a
frequency- and position-matched sham. This removes the need to read
that verdict on those rows; the bit can legitimately reveal A's
intermediate answer, not any answer to B. In a common subset of A rows use
the same neutral marker in both arms, so a neutral-slot A test is not
pure format shift.

Use one learnable plain word/list lookup assay as independent B. Start
from native recipes that show non-ceiling strict acquisition on newly
paired inputs (the [crossed lookup study](../../../lookup-learning-order/README.md)
is a sourcing lead, not a guarantee for this mixture). Do not add a
new composition curriculum. Freeze B family split, text, masks, loss
weights and row order, and require **byte-identical B microbatches at
identical optimizer positions**; the cue cannot appear in B prompts.
On A rows keep the original evidence, target, loss mask, padding,
sequence lengths, and exposures fixed. Counterbalance the sham; verify
against target-conditioned cue-only shortcuts and same slot encoding.
Verify exposure using actual packed batches, not only source counts.

A single paired start can qualify wiring; the smallest useful comparison
is two paired starts (four runs total) with identical initialization
within each pair, model, optimizer, order, save grid, and planned compute.
Use the existing small qualified regime. Before launch, freeze a dense
early checkpoint grid and one fixed late retention readout, plus
ordinary A/B qualification and B's meaningful advancement/regression
bar on untouched development families. If the sham B is already at
ceiling at the first nonzero save or never learns through the cutoff,
the comparison cannot estimate a stable acquisition advantage. Do not
scale or tune the holdout to obtain one.

- **Primary:** plot B's exact item and strict group learning versus actual
  B-applied targets and elapsed/compute budget, with source-defined
  difficulty and normalized coherence as diagnostics. Require a consistent
  signed early difference and no later loss to call a durable benefit.
  Equal performance within the uncertainty of a tiny screen is not
  proof of no effect; state the margin and power before claiming equivalence.
- **Separation:** on the same weights, score A with a correct cue and with
  the common neutral slot; keep B unassisted. On a new composition readout,
  compare model-generated A versus supplying the *same* correct A to both
  models. A B advantage that disappears with common evaluation assistance
  is not necessarily change in B's downstream operation. Keep exact
  scope/invariant and composition gates apart from coherence.
- **Competing explanations:** earlier, retained unassisted B is consistent
  with liberated capacity or less interference, not proof of either.
  Better assisted A with unchanged unassisted B is consistent with local
  substitution. Worse unassisted A or B, or an advantage that reverses
  under novel composition or at the late save, is consistent with
  starvation, dependency, or delayed limitations. Behavioral changes
  arbitrate the next test; geometry does not.
- **Mechanism only after a behavioral result:** compare matched, held
  A/B gradient vectors (norm and alignment separately, same checkpoint
  exposure), a fixed activation-rank readout, and targeted accessibility
  interventions on the discriminating scope. Do not equate gradient
  cosine or rank with reuse or better learning. [Standley et al.](https://proceedings.mlr.press/v119/standley20a.html)
  and [Yu et al.](https://proceedings.neurips.cc/paper_files/paper/2020/hash/3fe78a8acf5fda99de95303940a2420c-Abstract.html)
  supply multitask comparisons and interference diagnostics, not proof
  that receipt or word cues behave the same way.

No new model calls were made in this audit. Nothing is queued, and no
prior branch is reopened.
