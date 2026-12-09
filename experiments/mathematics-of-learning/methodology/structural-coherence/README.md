# Structural coherence is a diagnostic, not a qualification

[Structural Learning Spectroscopy](../structural-learning-spectroscopy.md) · [Native scorer](https://github.com/supernovae/model-lab/pull/890) · [All saved readouts](readout.json)

## The measurement and its null

For a declared world with ordered answer slots, let Q be the fraction of
worlds with every slot correct, L the product of pooled slot accuracies,
and U the smallest slot accuracy. Report Q, the correct-member-count
histogram, every slot marginal, Q−L, and (Q−L)/(U−L). Preserve negative
excess and report undefined when U=L. This can happen with all wrong or
all right, or when only one slot is nonconstant. Do not compare normalized
ratios across very different headroom without showing Q, L and U.

When worlds vary in latent difficulty but have equal per-slot probability
inside each world, conditional independence yields E[p(world)^k], not
E[p(world)]^k. Convexity makes the former no smaller. With different
world-level probabilities per slot, use the conditional products directly;
Jensen's simple equal-slot argument need not apply. As a concrete example,
75% of worlds at p=.98 and 25% at p=.5725 give pooled p=.878125,
pooled p^4=.59460, and an independent-within-world Q=.71863, close to
the observed .725. That mixture is an illustration, not a fitted difficulty
model or an explanation verified on the carry runs.

The exact native calibration enumerates two equal strata of 256
four-slot worlds, with p=.75 and p=.25 respectively and independent slots
inside each stratum. Q=82/512, pooled L=.0625 and pooled normalized excess
is about .223. Conditioning on the source strata makes L=82/512 and excess
exactly zero. A shortcut that always emits zero for the rule 2*x is entirely
wrong for x=1 though it is right at x=0. All four slots agree about
correctness in each world and normalized coherence reaches 1; the shortcut
fails the intended change. Coherence measures association, not mathematical
correctness, preservation of scope, or composition.

With declared strata, sum each stratum's product and minimum weighted by
its fraction of worlds, and normalize against those adjusted bounds.
Independently permute each slot's correctness vector inside its stratum.
This preserves slot marginals and gives a conditional null distribution, not
uncertainty across trained models. The reported mean Monte Carlo error is
simulation error; tails assume exchangeability within the source strata.
A significant upper tail against one stratification does not rule out finer
difficulty, dependent worlds, predictable formatting, or a shared shortcut.
See [Hemerik and Goeman on random permutation tests](https://doi.org/10.1007/s11749-017-0571-1).

## Retrospective carry replay

Use **all 32 saved development receipts**: both cue arms and both shams on
the common eight-save grid and the 80 matched worlds. The arm declarations
have different hashes; retain them. Verify receipt bytes against the
[published carry ledger](https://github.com/supernovae/kybern-workshop/blob/00a32b611b8f62bdd8c24892a73152517f86249e/experiments/arithmetic-addition-carry/results/carry-bit.json),
and independently verify both panels have the same operand tuples and
arithmetic answer key for every item ID. Slots follow the original
world's declared order. Use a single source-defined split: tens operands
sum to nine (a change of incoming carry propagates into hundreds),
8 worlds, versus all others, 72. This is not an exhaustive latent-difficulty
model. Run 1,999 within-stratum permutations with seed 4351.

| Start and arm at update 4,096 | Correct sums /320 | Complete worlds /80 | Pooled L | Conditional L | Conditional normalized excess | Units correct in all four /80 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 937 cue | 281 | 58 | .59264 | .59135 | .572 | 78 |
| 937 sham | 309 | 73 | .86923 | .86878 | .538 | 80 |
| 941 cue | 320 | 80 | 1 | 1 | undefined | 80 |
| 941 sham | 225 | 42 | .23613 | .24773 | .787 | 56 |

For 937 cue, Q=.725 against a conditional permutation interval
[.55,.6375], with upper tail 1/2,000. The carry split did not
eliminate the association; it also did not uniquely favor the cue.
The 937 sham passed 15 more complete worlds with *lower* normalized
coherence. The 941 sham passed 42 worlds and has the largest defined
endpoint excess; 941 cue got every answer right and has no headroom.
This is a useful warning against ranking methods by normalized coherence.

To compare at matched exposure, keep all 16 within-start, cue/sham saves.
To also match individual accuracy or an invariant, check the exact counts
at those same saves; do not pick flattering slices after inspection.
There are no nonzero saves with matched individual accuracy. The only
nonzero matched units counts are 80/80 at 937 step 3,072 and 941 step
1,536; individual accuracy still differs. This narrower units check
uses the original valid prompts: both choices of the irrelevant
hundreds edit must preserve the correct units. It is **not** a measure
of scope under a freely intervened carry. At step zero the only exact
three-way matches are at the floor and uninformative. The retained
runs do not identify an acquisition-speed advantage at matched
accuracy and invariant qualification.

## Replay and next decision

Use Model Lab `a23cddc74ca25b1d2ec43a8ca713d8d2b36d332e` with the existing CPU environment. Run
on saved receipts; no new forwards, training or confirmation-set reads:

```sh
python - "$CARRY_BIT_RUN_ROOT" "$PINNED_RECIPE/results/carry-bit.json" > full-coherence.json <<'PY'
"""Re-score pinned carry-bit development receipts; no model calls."""

import hashlib
import json
import re
import sys
from pathlib import Path

from klab.evaluation.coherence import summarize_coherence

root, expected = map(Path, sys.argv[1:])
published = json.loads(expected.read_text())
reference = {
    condition: {
        str(row["step"]): (row["eval_sha"], row["complete_sums"])
        for row in trajectory["history"]
    }
    for condition, trajectory in published["results"].items()
}


def read(path):
    data = path.read_bytes()
    return json.loads(data), hashlib.sha256(data).hexdigest()


groups, group_sha = read(root.parent / "tens-control" / "groups.json")
assert len(groups) == 80 and all(len(x) == 4 for x in groups.values())
panels, gold, row_args = {}, {}, {}
for arm in ("cue", "sham"):
    panel, digest = read(root / f"{arm}.development.answers.json")
    panels[arm] = digest
    inputs = {}
    targets = {}
    for row in panel["items"]:
        prompt = row["prompt"].splitlines()[0]
        pattern = r"Add: ([0-9]) ([0-9]) ([0-9]) \+ ([0-9]) ([0-9]) ([0-9])"
        match = re.fullmatch(pattern, prompt)
        assert match, prompt
        inputs[row["id"]] = tuple(map(int, match.groups()))
        targets[row["id"]] = row["accepted"][0]
    if row_args:
        assert row_args == inputs and gold == targets
    row_args, gold = inputs, targets
assert set(gold) == {member for members in groups.values() for member in members}

# A units-to-tens carry propagates into hundreds exactly when the two
# tens digits sum to nine. The split uses source operands, never output.
strata = {}
for world, members in groups.items():
    tens_sums = {row_args[m][1] + row_args[m][4] for m in members}
    assert len(tens_sums) == 1
    strata[world] = (
        "propagates_into_hundreds" if tens_sums == {9} else "does_not_propagate"
    )


def units(value):
    return (
        value[0]
        if isinstance(value, str) and re.fullmatch(r"[0-9]( [0-9]){3}", value)
        else None
    )


result = {}
for condition, trajectory in sorted(reference.items()):
    arm, seed = condition.split("-")
    for step, (digest, exact) in sorted(
        trajectory.items(), key=lambda pair: int(pair[0])
    ):
        r, h = read(root / condition / f"{step}.eval.json")
        assert h == digest
        identity = r["identity"]
        pack = r["answers"]
        assert identity["step"] == int(step)
        assert identity["tokens_seen"] == 320 * int(step)
        assert identity["config"]["seed"] == int(seed)
        assert pack["sha256"] == panels[arm]
        rows = {x["id"]: x for x in pack["items"]}
        assert len(rows) == len(pack["items"]) == len(gold) == 320
        assert set(rows) == set(gold)
        assert all(rows[key]["accepted"] == [answer] for key, answer in gold.items())
        worlds = {
            w: tuple(rows[key]["correct"] for key in ids) for w, ids in groups.items()
        }
        assert sum(map(sum, worlds.values())) == exact == pack["overall"]["correct"]
        readout = summarize_coherence(worlds, strata=strata, draws=1999, seed=4351)
        lower_scope = sum(
            all(
                units(rows[key]["normalized_answer"]) == units(gold[key]) for key in ids
            )
            for ids in groups.values()
        )
        item = {
            "step": int(step),
            "applied_targets": identity["tokens_seen"],
            "correct_items": exact,
            "units_correct_worlds": lower_scope,
            "checkpoint_sha256": identity["checkpoint_sha256"],
            "receipt_sha256": h,
            **readout,
        }
        result.setdefault(condition, []).append(item)
matched = []
for seed in ("937", "941"):
    for cue, sham in zip(result["cue-" + seed], result["sham-" + seed], strict=True):
        assert cue["applied_targets"] == sham["applied_targets"]
        matched.append(
            {
                "seed": int(seed),
                "step": cue["step"],
                "applied_targets": cue["applied_targets"],
                "item_match": cue["correct_items"] == sham["correct_items"],
                "invariant_match": cue["units_correct_worlds"]
                == sham["units_correct_worlds"],
            }
        )
print(
    json.dumps(
        {
            "schema_version": 1,
            "panel_sha256": panels,
            "group_sha256": group_sha,
            "strata_source_counts": {
                label: list(strata.values()).count(label)
                for label in sorted(set(strata.values()))
            },
            "matched_fixed_saves": matched,
            "conditions": result,
        },
        sort_keys=True,
        indent=2,
    )
)
PY
```

The root is the prepared carry-bit experiment directory with both
development panels, the per-step native receipts, and the sibling
`tens-control/groups.json` from the [carry replay](https://github.com/supernovae/kybern-workshop/blob/00a32b611b8f62bdd8c24892a73152517f86249e/experiments/arithmetic-addition-carry/CARRY-BIT-REPRODUCE.md).
The retained original receipts predate native groups, so the replay joins
their item verdicts to the original study's hashed group map. It does not
rewrite their panel IDs. On the native grouped 937 cue receipt from
Workshop #219 the CLI reproduced the same marginals, joint score,
adjusted values, and every permutation statistic. The full replay SHA-256
is `9fcb8268537fc5eed6ff549f3c3b505090afe7e404443302acd733d778ccd271`; the compact JSON lists its row columns
and retains each native receipt hash.

The live question remains whether useful structure is acquired earlier
and preserves scope on fresh, valid interventions. Predeclare a
qualification panel and meaningful matching grid before any new run;
require an ordinary positive control. Do not promote or reopen the
old carry comparison on the basis of excess alone. No GPU sweep was run.
