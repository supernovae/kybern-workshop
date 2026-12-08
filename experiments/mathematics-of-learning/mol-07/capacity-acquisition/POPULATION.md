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

Follow [the matched wording setup](WORDING.md#reproduce) through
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
