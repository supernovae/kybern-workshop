# Structural Learning Spectroscopy

[Thesis](../THESIS.md) · [Status](../STATUS.md) · [Findings](../LEARNINGS.md) · [Native group scoring](https://github.com/supernovae/model-lab/pull/889)

This is a measurement direction across MOL-01, MOL-04, MOL-05, MOL-06,
MOL-08 and MOL-09, not a new experiment ladder. First ask what changes and what
must stay unchanged. Then ask whether making any prerequisite explicit saves
enough work to pay for preparing, verifying and serving it. Ordinary learning
may win.

## Boundaries and existing instruments

| Question | Use now | Do not infer, or build only if needed |
| --- | --- | --- |
| Is the relationship correct, and was it delivered? | Workshop finite oracles and proof; native prepared-data hashes, actual optimizer batches, answer masks, checkpoint and tokenizer identities. | A correct specification does not ensure the delivered input or neural response is correct. Separate source proof, wire audit and behavior. |
| Does the model do the right thing throughout a world? | Native exact answers, ranking and typed-decision groups, existing checkpoint-condition pairs; optional whole-answer groups are the first new slice in [Model Lab #889](https://github.com/supernovae/model-lab/pull/889). | Group categories do not prove causality or measure components of a single output. Keep the existing study-owned component verifier until a second real assay needs reusable component checks. |
| When did a capability stabilize? | Saved-generation eval, existing dashboard evaluation curves, and [eval-distribution](https://github.com/supernovae/model-lab/pull/888) on one exact panel. Separate directly observed behavior, acquisition intervals, losses and recoveries. | A pass first seen at a save is not an exact acquisition time. Keep assisted and unassisted paths separate. Do not mix arm-specific panel digests. |
| What changes inside a model? | Existing checkpoint, activation, gradient, GRMC and Engram observers and memory bypass. Compare actual behavior under meaningful edits and a sham before fitting representation probes. | Do not turn alignment, overlap, rank, or correlation into an internal mechanism; require a matched intervention and prospective untouched validation. |
| What is a transition worth? | Existing native run/exposure, parameter, runtime and cost receipts; add actual amortized preparation, verification, storage and serving costs in the Workshop protocol. Use same-resource and same-quality comparisons separately. | No universal exchange rate for GPU time, CPU time, RAM and NVMe. No savings estimate against a baseline that never qualifies. |
| Can two pieces compound or conflict? | Put prerequisites, outputs and allowed effects in a study fixture first. Use exact primitive, composition, ordinary shortcut, sham and collateral-effect controls, then evaluate on fresh worlds. | No global graph registry, observer fleet or new execution engine. If an edge requires an unavailable measurement, mark it unqualified rather than estimate it from adjacent marginals. |

Workshop owns applicability, semantic relationships, known exceptions,
reference verifiers and missing, wrong, contradictory or inapplicable states.
Predeclare which of these distinguish competing explanations. Do not reuse
confirmation worlds to refine the cue. Record the scientific scope, exact input
and version, condition, matched control and allowed invariants with each
readout. No invariant becomes an architectural promise until enforced by
construction at the intended interface.

## Calibration and retained result

For a decimal transition with independent inputs `a,b,low in 0..9` and
`carry in {0,1}`, define the output as the three decimal columns of
`10*(a+b+carry) + low`. Both carry settings are valid. Changing carry
must move the upper number by exactly one while preserving `low`.
That upper number includes both tens and higher overflow: carry may
legitimately cause rollover. This is not the contradictory-cue arithmetic
problem from Workshop #218.

An exact enumeration of 2,000 states in 1,000 paired worlds gives:

| Reference behavior | Exact directed effect | Lower digit preserved | Joint |
| --- | ---: | ---: | ---: |
| Exact scoped transition | 1,000/1,000 | 1,000/1,000 | 1,000/1,000 |
| Correct upper transition with collateral low-digit edit | 1,000/1,000 | 0/1,000 | 0/1,000 |
| Inert carry | 0/1,000 | 1,000/1,000 | 0/1,000 |

The finite reference has 100 rollover worlds. The upper equation and the
independent decimal representation agree on every world; these counts are
source calibration, not evidence that a neural model learned the rule.
The native Lab controls separately demonstrate an ordinary shortcut,
individually correct primitives with failed composition, and the identical
28/32 item scores whose complete worlds are 7/8 and 4/8. Categories allow
one improvement to remain visible while a different requirement regresses.

We also replayed the [existing carry development panel](https://github.com/supernovae/kybern-workshop/blob/00a32b611b8f62bdd8c24892a73152517f86249e/experiments/arithmetic-addition-carry/CARRY-BIT-REPRODUCE.md)
using the retained cue-937 endpoint on FP32 CPU. All 320 item rows and
accounting fields reproduced exactly after declaring the original 80
four-item groups. The checkpoint got **281/320 exact full sums** and
**58/80 worlds with every full sum correct**. A separate count from the
saved item verdicts agreed. The earlier **65/80 tens-only** result is a
different predicate and is unchanged. No training, switch of gate, or
confirmation-set scoring took place.

### Native replay of the instrument

Use Model Lab `6385782986486db9dacc3f455fa24aa55332c5c4`. Reuse the development inputs
`cue.development.answers.json` and `tens-control/groups.json` from the
linked carry recipe and the verified retained checkpoint. Use a relocated
run store or a scratch copy if preserving the original evaluation directory.

```sh
python - "$CARRY/cue.development.answers.json" "$SOURCE/tens-control/groups.json" grouped.json <<'PY'
import json, sys
from pathlib import Path
source, groups, output = map(Path, sys.argv[1:])
panel = json.loads(source.read_text())
members = json.loads(groups.read_text())
assert len(members) == 80 and all(len(ids) == 4 for ids in members.values())
panel["groups"] = [
    {"id": key, "category": "full-sum-world", "members": ids}
    for key, ids in sorted(members.items())
]
output.write_text(json.dumps(panel, sort_keys=True, separators=(",", ":")) + "\n")
PY
klab eval mol-carrybit-cue-937 --runs-dir "$RELOCATED_RUNS" \
  --checkpoint "$VERIFIED_CUE_937_STEP_4096" --backend cpu \
  --answers grouped.json > grouped-receipt.json
```

- Checkpoint SHA-256: `8a2941790ccdf5a60be1b514f8231de2c07297a5c78cf93630498c0faf713dcc`.
- Original declaration SHA-256: `66f344c861c0891c2fed2df320389f7d2fa5cf5fd8f16eb61a08791c9d7d2898`.
- Grouped declaration SHA-256: `88fa203cbea4c19a172f936b9951f88f4e085c701a5dacce142de5108338311f`.
- Expect `answers.overall.correct == 281` and `answers.groups.categories["full-sum-world"].correct == 58`. The group annotations change the declaration hash but never the prompts. This is a retained-artifact replay, not proof another machine has identical weights.

## Next discriminating question

Can a model already qualified on the local arithmetic operation obey an
independent carry argument while preserving the lower digit? Calibrate
ordinary, supplied-state, inert and spillover controls on the **same**
valid factorized worlds. First try a frozen positive control if the interface
actually matches; otherwise qualify an ordinary learner on an untouched
development panel before spending training to measure an intervention.
Do not feed mislabeled carry to a regular addition task and present that
as a valid-input capability test. No new GPU run is implied by the scorer.

For PEMDAS, declare the candidate parse trees and the grammar scope before
counting bits. In the restricted unparenthesized case `2 + 3 * 4`, two
binary trees become one under the precedence rule: log2(2/1) = 1 bit of
cardinality reduction relative to that candidate set, not one bit of
additional Shannon information conditioned on the expression and fixed
grammar. It does not execute the selected tree. Record encoded tokens,
preparation and runtime separately. On a learnable assay, measure whether
correctly supplied structure changes the acquisition trajectory at equal
quality. Test verified decimal and fraction primitives separately before
trying a matched 2×2 decimal/fraction support contrast. Report conditional
success on correct prerequisites and real end-to-end scores, never multiply
marginals as if independent.

Before any confirmatory run, write down the specific expected effect,
comparison scale, jointly required non-regressions, budget, and what changes
the decision. A factorial interaction is a difference of differences, not
proof of synergy on a different scale. Log prospective predictions and their
errors separately from post-hoc explanations. If the ordinary measure wins
or the new measurement cannot distinguish its controls, preserve that result.

[Structural coherence calibration](structural-coherence/README.md) shows why joint correctness must keep pooled difficulty, intended effects, invariants, and composition separate.
