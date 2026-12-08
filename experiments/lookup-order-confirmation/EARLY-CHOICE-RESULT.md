# Early lookup selection: the cheap baseline won

The [frozen four-start screen](EARLY-CHOICE-PROTOCOL.md) compared the
same two flat-rate streams on one ROCm backend, with identical batch
membership and 4,096 updates (786,432 supervised targets) per arm.
Both arms of each start shared byte-identical step-zero weights. All
eight applied-batch and rate traces matched; the early choices were
hashed before any endpoint scoring. A second aggregation reproduced
both decisions and results byte for byte.

| Start | Reference novel /64 | Reordered novel /64 | Change | Familiar reference / reordered | Informative? |
| ---: | ---: | ---: | ---: | ---: | :--- |
| 211 | 16 | 55 | +39 | 60 / 62 | Yes |
| 223 | 54 | 50 | −4 | 62 / 64 | No |
| 227 | 61 | 12 | −49 | 62 / 64 | Yes |
| 229 | 54 | 47 | −7 | 64 / 62 | Yes |

The crossover repeated at a flat rate on fresh starts. Both arms passed
54/64 familiar in every pair. Three of the four starts met the
prespecified seven-pair novelty threshold. This is evidence for a
fixed-schedule by initialization interaction on this assay; it is
not an estimate across schedules or devices.

| Rule at update 1,024 | Choices for 211, 223, 227, 229 | Novel pairs lost on informative starts (lower is better) |
| --- | --- | ---: |
| Higher correct-vs-foil margin | reordered, reference, reference, reordered | 7 |
| Higher strict calibration exact score | reference, reference, reference, reordered | 46 |
| Lower ordinary validation loss | reference, reference, reordered, reference | 88 |
| Lower mean preclip gradient norm | reference, reference, reference, reference | 39 |
| **Lower weight displacement, 512 to 1,024** | **reordered, reference, reference, reference** | **0** |
| Always reference | reference, reference, reference, reference | 39 |
| Always reordered | reordered, reordered, reordered, reordered | 56 |

The ranking probe beat loss and either fixed order but **failed its
advance gate**: a simpler baseline did better. Lower checkpoint
displacement picked the better order on all three informative starts,
and also on the smaller fourth contrast. It was a declared comparator,
but promoting it after seeing these scores makes this a candidate, not
a validation on another schedule. Weight displacement is the distance
between two checkpoints in the same parameterization; it is not the
length traveled, an invariant representation score, or proof that
suppressing updates helps.

[Machine-readable scores, choices, and fingerprints](results/early-choice.json).
The probe used 128 held-out calibration prompts (8,704 candidate
continuation scores per trajectory, with repeated correct choices).
On this host, the native CPU ranking invocations took approximately
181–219 s per arm, inferred from the prior arm's completion and rank
report timestamps when no training wait intervened. Exact calibration
used 128 generations and took 6.7–8.7 s, inferred from the two report
timestamps. Both estimates include CLI overhead and reflect concurrent
work on this host; neither is a portable timing guarantee.

## Compute decision

A single fixed order uses 4,096 updates. Starting both orders, choosing
at 1,024 and continuing only one would use 5,120 updates (983,040
targets), before probe and resume overhead. That is 25% more updates
than a fixed order and 37.5% fewer than completing both (8,192).
This experiment completed both to score the counterfactual; it did not
realize those savings. Predictive regret is not qualified models per
device-hour. Do not build the costly margin detector or scale that
screen. Confirm the cheap displacement rule on new starts and a new
intact-batch permutation before drawing a practical recommendation.

## Native replay

Use the pinned Lab and both flat streams from
[the flat-rate recipe](FLAT-LR-RESULT.md#reproduce). On the same ROCm
backend and profile, derive one donor per starting seed from
`flat-reference.yaml` and run through one update to produce its
step-zero checkpoint. Both arms for that seed then use the same
verified donor via `--promote`. Keep each arm's flat config untouched:

~~~sh
for start in 211 223 227 229; do
  klab config derive flat-reference.yaml --set "seed=$start" --output "early-donor-$start.yaml"
  klab data prepare "early-donor-$start.yaml"
  klab train "early-donor-$start.yaml" --require-prepared \
    --run-id "early-choice-donor-$start" --runtime-profile "$PROFILE" --stop-after-step 1
  donor=(work/runs/early-choice-donor-"$start"/checkpoints/step_00000000_gen_*)
  test "${#donor[@]}" = 1
  klab checkpoint verify "${donor[0]}" --json
  # Counterbalance run position across starts; it does not change either stream.
  if [ "$start" = 211 ] || [ "$start" = 229 ]; then arms=(reference chronology)
  else arms=(chronology reference); fi
  for arm in "${arms[@]}"; do
    klab train "flat-$arm.yaml" --require-prepared \
      --run-id "early-choice-$start-$arm" --runtime-profile "$PROFILE" --promote "${donor[0]}"
  done
done
~~~

For the receipt, run the existing read-only optimizer observer and
record the `optimizer/grad_norm` returned at every applied update
from 513 through 1,024; the logging database samples, rather than
retains, this full window. Verify batch and group-rate receipts
against the flat controls. Compute L2 displacement on matching
checkpoint tensor names at 512 and 1,024 in CPU float64. The
ordinary validation-loss baseline is the native receipt at 1,024.

For each run, `klab eval ... --checkpoint STEP_1024 --backend cpu`
with the published calibration `--answers` declaration and the
fixed 64-label split `--ranking` declaration gives the early
readouts. Lock the choices before scoring exact final-generation
results at 4,096. Score strict pairs only when both members pass.

In the scorer, set `CAL` to the absolute Workshop recipe path and
`RUNS` to the absolute native run-store path. Materialize the fixed
ranking declaration once:

~~~sh
python - "$CAL/assets/early-choice/answers.json" early-cal-ranking.json <<'PY'
import json, sys
from pathlib import Path
panel = json.loads(Path(sys.argv[1]).read_bytes())
labels = [repr(a+"_"+b) for a in "abcdefgh" for b in "mnpqrstw"]
rows = []
for item in panel["items"]:
    answer, = item["accepted"]
    wrong = [label for label in labels if label != answer]
    for j in range(0, len(wrong), 15):
        rows.append(dict(id=f"{item['id']}~{j//15}", category=item["category"],
                         prefix=item["prompt"], candidates=[answer, *wrong[j:j+15]], answer=answer))
assert len(rows) == 640
with Path(sys.argv[2]).open("x") as f:
    json.dump(dict(schema_version=1, name="mol-early-choice-cal-64-v1", items=rows), f, sort_keys=True)
    f.write("\n")
PY
klab eval "$CELL" --runs-dir "$RUNS" --checkpoint "$STEP1024" --backend cpu \
  --ranking early-cal-ranking.json > calibration-ranking.json
klab eval "$CELL" --runs-dir "$RUNS" --checkpoint "$STEP1024" --backend cpu \
  --answers "$CAL/assets/early-choice/answers.json" > calibration-exact.json
# Repeat for every arm, then commit/hash all choices before final scoring.
klab eval "$CELL" --runs-dir "$RUNS" --checkpoint "$STEP4096" --backend cpu \
  --answers "$CAL/assets/answers.json" > final-exact.json
~~~
