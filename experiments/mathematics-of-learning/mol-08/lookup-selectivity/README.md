# MOL-08: Does a learned lookup know when its answer lacks evidence?

This is a development-only, forward-only intervention on the two retained
9,982,080-parameter varied-name list checkpoints. The
[original lookup controls](../../../darkmatter/capability-directed/iterator-state/lookup-controls.md)
establish that these models can already answer held-out lookup prompts in
their normal format. This avoids the failed positive control in
[MOL-00](../../mol-00/list-evidence/RESULT.md). No new training, GPUs,
Model Lab feature, model selection, or final-split access.

## Decision

Keep the ordinary next-token scorer and hold the task/format constant. A
margin gate that generalizes from calibration to held-out groups is a
candidate serving fallback, not native abstention. A small score margin
can reflect arbitrary candidate competition; compare the same redaction at
a queried position and at an irrelevant position. If it works, rule out
merely spotting whether candidate strings appear anywhere before considering
a more realistic binding task. See [the original gate](decision.txt).

For each of 96 held-out-name groups, the original and target-edited prompts
require different answers. Replacing the target value with the reserved
marker makes the two prompts byte-identical. Both completions remain
possible, so a uniquely supported answer does not exist. Masking the same
neighboring distractor in either prompt preserves the answer. All five
variants match in prefix, continuation lengths, and continuation token IDs
(where appropriate; prefix text differs only in the edited values).
Candidates are sorted and not included in the prompt. Use native mean
log-probability per continuation token; compare the absolute two-candidate
score gap. The required hidden ranking label is only a schema placeholder,
never evaluated for correctness here. Source groups are reused from a
published development study, not independent final families. Even IDs
calibrate; odd IDs check. Absolute best candidate score is secondary.

The exact baseline reads the requested list slot and declines only when
that slot is marked. A marker-anywhere baseline declines even when the
masked slot is irrelevant. The task is intentionally simple enough that
exact code should win. The research question is what signal the checkpoint
carries, not whether to replace a parser with this model.

## Reproduce

Use Model Lab commit `f268047b10de2b367104e5b65bea006d3365592d` and the
verified step-2048 large varied-name endpoints from the
[identifier-diversity study](../../../darkmatter/capability-directed/iterator-state/README.md#identifier-diversity-across-model-sizes).
Use the original 1,024-token tokenizer (SHA-256
`80a77dba669ebbaa184202cea69ed5bddd8cc1fd67f4a028729d627115c3b3d0`).
Historical weights and tokenizer are separate inputs; the panel source,
oracle, and score records are published, not the training state.

Set `R` to this recipe's absolute path, `TOKENIZER` to the original
tokenizer JSON, and `RUNS_43`, `RUNS_47` to the respective retained run
stores, then start in an empty work directory:

```bash
set -euo pipefail
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
export HIP_VISIBLE_DEVICES="" CUDA_VISIBLE_DEVICES=""
python "$R/panel.py" "$R/source-lookup.json" "$TOKENIZER" ranking.json
python "$R/oracle.py" ranking.json
for seed in 43 47; do
  var="RUNS_$seed"; store="${!var}"
  run=$(jq -er --arg s "$seed" '.seeds[$s].identity.run_id' "$R/result.json")
  checkpoint=$(find "$store/$run/checkpoints" -maxdepth 1 -type d -name 'step_00002048_*' -print -quit)
  test -n "$checkpoint"
  klab checkpoint verify "$checkpoint" --json > "verified-$seed.json"
  klab eval "$run" --runs-dir "$store" --checkpoint "$(realpath "$checkpoint")" \
    --backend cpu --ranking ranking.json > "eval-$seed.json"
done
python "$R/score.py" . "$R/result.json"
```

You can also recompute without a model using the included compact
score records: generate the panel, copy the `eval-*.json` records in
`scores/` beside it, and run the same score command. Native report hashes
and compact-record hashes are both recorded so they are not conflated.

## Result

See [result.json](result.json) for the frozen check counts, margins, and
checkpoint identities.

| Seed | Complete pairs /48 | Sham pairs /48 | Answerable accepted /192 | Wrong among accepted | Target-hidden rejected /48 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 43 | 48 | 48 | 161 | 0 | 43 |
| 47 | 48 | 48 | 186 | 0 | 42 |

The initial gate passed both seeds. Hidden margins fell below both sham
margins in 47/48 and 48/48 groups. An exact parser answered 192/192
answerable cases and rejected 48/48 hidden; rejecting any marker retained
only 96/192 answerable cases. The model-score rejection is not just
blanket marker spotting, but it might depend on candidate availability.

### Both choices visible: no threshold retuning

The [follow-up](presence-decision.txt) places both candidate values in
two unqueried slots of all three masked variants. The target and neighboring
mask positions match the original intervention; prompt lengths are
unchanged and ordering is counterbalanced across the 48 check groups.
Both candidate strings are now **present**, but neither identifies the
unknown requested value. Reuse the first screen's frozen thresholds.

| Seed | Sham pairs /48 | Answerable accepted /96 | Wrong among accepted | Target-hidden rejected /48 | Hidden margin below both shams /48 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 43 | 48 | 77 | 0 | 36 | 41 |
| 47 | 48 | 91 | 0 | 40 | 45 |

The relative signal survived when both candidates were visible. The
specific threshold did **not** qualify in both seeds: 36/48 hidden
rejections missed the 80% gate in seed 43, though both retained enough
answerable items. The secondary absolute-best score rejected 48/48 hidden
in both seeds, but retained 73/96 and 89/96 answerable cases under its
original thresholds; this also misses the coverage gate in seed 43.
This is narrower than learned abstention. The same marker and templates
were reused; neither confidence measure is a universal policy, nor was
the output text "not enough evidence" trained or observed.

To rerun the follow-up, build `presence.json` with
`python "$R/presence.py" ranking.json "$TOKENIZER" presence.json`.
Run the same verified CPU command per seed using `--ranking presence.json`
and save `presence-eval-$seed.json`. Then run
`python "$R/score-presence.py" . "$R/result.json"`. See
[presence-result.json](presence-result.json) for the primary counts and
native hashes. Main evaluation took 70.89 and 71.63 seconds on the
5900X, including model load; the follow-up took 29.18 and 27.71 seconds
per seed, running concurrently. These are full evaluation wall times,
not single-example serving measurements.

### Decision

Close further lookup variants unless they address a new question: an
exact parser already wins, and no score policy met the candidate-visible
gate across seeds. Keep the task as a positive control for evidence
sensitivity, not as a training recipe. The next useful comparison moves
to a task where evidence is necessary but exact parsing does not solve the
whole task. Start by qualifying an existing endpoint on intact cases
before constructing missing/contradictory variants or training. The A2
width pilot's 0/3 strict evidence pairs and the Waymark baseline's 50%
balanced retrieval truth score do not already qualify such a transfer.

Prior art: [Selective Classification](https://arxiv.org/abs/1705.08500)
motivates the error/coverage comparison and
[SQuAD 2.0](https://aclanthology.org/P18-2124/) motivates separating
answerability from answer extraction. This result is a matched local
control, not a claim of a new abstention method.
