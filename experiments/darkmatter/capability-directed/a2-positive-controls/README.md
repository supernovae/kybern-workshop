# A2 positive control: copying and integer comparisons

Can the promoted A2 checkpoint learn literal copying and distinguish `<` from
`<=` before we spend another run comparing packing? This follows the
[parent checkpoint controls](https://github.com/supernovae/kybern-workshop/pull/175).
The previous packing study's one-shot final was not reopened.

## Run

`a2-positive-controls-s43` used Model Lab commit
`d657c71b26bb56faaa07818dce408e63b470c68d`. It started from the 300,154,880-target
`g1-300m-a2-fast-weights` parent with a fresh optimizer. The model, tokenizer
and B70 training path stayed fixed: four Arc Pro B70s, XPU ZeRO-2, BF16 with
BF16 stochastic rounding for master weights, compiled blocks and FlexAttention,
and 131,072 applied targets/update at sequence length 4,096. The child used
Muon/AdamW with a 32-step warmup and WSD peaks of 0.002 and 0.00004.

The single deterministic-authored lesson stream used about 25% lessons and
75% replay of the parent's background source. The first 100M stream positions
were approximately 4.13M copy, 6.96M equal, 13.92M unequal and 75.01M
background. These are nominal token counts, not unique tokens or per-source
loss-mask counts. The authored training integers span -1023 to 1023 and exclude
multiples of 11. Development cases use those withheld multiples; the
background corpus may contain the same numerals. The test is therefore held
out from the authored lessons, not a claim of all-source numeral exclusion.

With local inputs bound, the run sequence was:

```sh
klab config validate run.json --kind run
klab data prepare run.json --cold-verify
klab train run.json --require-prepared --run-id a2-positive-controls-s43 \
  --runtime b70-dm --promote "$A2_PARENT_CHECKPOINT" --stop-after-step 763
klab eval "$RUN_ID" --runs-dir "$RUN_STORE" --checkpoint "$CHECKPOINT" \
  --runtime b70-dm --answers "$DEV_ANSWERS"
klab eval "$RUN_ID" --runs-dir "$RUN_STORE" --checkpoint "$CHECKPOINT" \
  --runtime b70-dm --ranking "$DEV_RANKING"
```

The authored source bundle and scored prompts are local inputs; this record is
not a self-contained rerun. The [result](results/positive-controls-100m.json)
contains their input digests and the checkpoint digests.

## Results

Both prompts must be correct for a pair to count. Each column has 64 pairs.
FP32 native scoring used greedy exact answers without candidate choices as
the primary outcome; binary candidate ranking was recorded separately.

| Added targets | Copy | Plain unequal | Plain equal | Python unequal | Python equal |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0 (parent) | 0 | 0 | 0 | 0 | 0 |
| 20,054,016 | 10 | 29 | 0 | 33 | 2 |
| 50,069,504 | 60 | 30 | 25 | 31 | 4 |
| 100,007,936 | 64 | 32 | 28 | 51 | 9 |

At 100M every greedy answer was a valid binary label. The Python equality
deficit remained in candidate ranking (9/64 pairs), so formatting alone does
not explain it. As a secondary diagnostic, mean Python log-score preference
for `1` moved by +0.372 nats from the `<` prompt to the `<=` prompt
on equality pairs, versus +0.251 nats on unequal controls, whose answers
should stay the same. At 50M those shifts were +1.622 and +1.540. Operator
sensitivity alone does not establish a reliable rule.

The preset minimum of 48/64 greedy pairs in **each** cell was not met. The
curve supports acquisition of copying and partial comparison on this stream.
It does not isolate lesson dose, background replay or packing effects, and
does not establish transfer to composed arithmetic or new program families.
The four points are one trajectory, not four independent seeds.

## Decision

The verified full-state checkpoint at step 763 followed an intentional stop;
the declaration still schedules 200,015,872 targets. A bounded 150M readout
(step 1145) is the next diagnostic if continuing, using the same recipe and
stream. Resume with the same run ID and `--resume --stop-after-step 1145`
instead of another promotion. The resume path was available, not exercised
in this run. Keep the 200M option and the original one-shot final untouched
until the development comparison supports spending on them.
