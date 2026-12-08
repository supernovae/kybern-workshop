# Paired wording population screen

The earlier seed 43 result motivates the test and is excluded from this
new population. Use four fresh paired training seeds (59, 61, 67, 71).
Repeat then reword for 59 and 67; reverse for 61 and 71 on the same B70.
Per seed, change only the pre-existing wording treatment; keep 9.75M
model, tokenizer, schedule, native ordering for that seed, 1,024
updates/131,072 supervised targets, panels and decision rule fixed.
No run is stopped or extended based on evidence.

Primary: paired difference in final strict confirmation complete-pair
count, across all 32 pairs. Secondary: 7/8 per count sustained at
observed checkpoints and how many seeds cross, plus both panels'
trajectories. Count independent seeds, not checkpoints or overlapping
pair rows. Four pairs screen this particular intervention; ties or
an all-zero strict gate do not establish equivalence or a general null.
Native aggregate accuracy is a separate diagnostic, not the primary.

## Exact execution

Use a [frozen replay worktree](REPLAY.md) and follow
[the matched wording setup](WORDING.md#reproduce) through
`python3 generate-wording.py`. Run the same native public Model Lab
revision and profile. To prepare without retraining seed 43, run:

```bash
bash run-wording.sh --prepare-only
bash run-population.sh
```

Select the same work directory as those commands for receipt collection.
The population script schedules the arms sequentially and does not
interrupt a running job. Checkpoints and per-item eval receipts stay in
the run store. The endpoint treatment contrast is computed separately
from ordinary item accuracy.

## Verified population readout

All eight runs completed on one B70 at 131,072 supervised targets per
run. Checkpoints at updates 256, 512 and 1,024 verified. Step-zero weight
files matched exactly within each pair and had different hashes across
the four pairs. Source and tokenizer fingerprints matched all runs.
Training invocations took 64.36 to 66.08 seconds each, excluding separate
checkpoint scoring.

| Seed | Repeat, confirmation /32 | Reworded, confirmation /32 | Paired difference |
| ---: | ---: | ---: | ---: |
| 59 | 2 | 8 | +6 |
| 61 | 0 | 0 | 0 |
| 67 | 4 | 0 | -4 |
| 71 | 0 | 0 | 0 |

The median paired difference was zero. Seed 59's reworded arm got
8/32 at the first saved checkpoint (32,768 targets) and kept that
total through the endpoint on both panels. It only got 2/8 in
each confirmation count slice at the endpoint, below the 7/8
qualifying threshold. No arm in any seed qualified at any checked
budget. The mixed directions are a descriptive result for this
recipe, not equivalence, and the experiment does not identify
initialization or order as the cause of the seed dependence.

Ordinary decision accuracy answers a different question. On seed 67
it rose from 25.0% to 39.1% on the terminal confirmation items
in the native evaluator, while complete pairs correct in both
option orders dropped from 4/32 to 0/32. Do not substitute item
accuracy for the strict gate. Do not launch a composition test or
a larger wording-only sweep on these checkpoints.

To regenerate the receipts from finished runs:

```bash
python3 summarize-population.py > population-result.json
# Optional secondary view, using the reporter in Model Lab PR #888:
klab eval-distribution population-native-manifest.json > population-native-result.json
```

[Strict paired results and per-count trajectories](results/population-result.json) |
[Native single-item distributions, descriptive only](results/population-native-result.json).
