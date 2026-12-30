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
| 150,077,440 | 64 | 39 | 31 | 51 | 15 |
| 200,015,872 | 64 | 50 | 10 | 31 | 40 |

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
These checkpoints are from one trajectory, not independent seeds.

## Full-state continuation to 150M

The step-763 stop was planned. The declaration still schedules 200,015,872
targets. The trainer required a fresh run ID, but resumed model, optimizer,
schedule, RNG and data cursor from the verified full-state checkpoint:

```sh
klab train run.json --require-prepared --run-id a2-positive-controls-s43-r150 \
  --runtime b70-dm --resume "$CHECKPOINT_100M" --stop-after-step 1145
```

At 150M the same development panel showed gains on three of four comparison
cells; Python unequal stayed at 51/64 and copying stayed at 64/64. Python
equality moved from 9 to 15/64 correct flips, 54 to 49/64 identical answers
under both operators, and 1 to 0/64 reversed flips. All labels were valid
binary answers. Strict ranking also moved from 9 to 15/64 on Python equality.
The all-cells 48/64 gate still failed. This is enough to score the prepared
200M endpoint, not enough to revisit packing or open the original final split.
See the [150M result](results/positive-controls-150m.json).

## 200M endpoint

A second full-state resume, `a2-positive-controls-s43-r200`, consumed the rest
of the original prepared stream without changing the recipe or optimizer
schedule. Its verified endpoint was step 1526. On the same development panel,
plain unequal improved from 39 to 50/64 and Python equality from 15 to 40/64.
Plain equality fell from 31 to 10/64, and Python unequal from 51 to 31/64.
Copying stayed at 64/64. The four comparison cells combined fell from 136 to
131/256; the 48/64 per-cell gate still failed. All answers were binary, and
strict ranking moved in the same direction in each comparison cell.

This is a redistribution of errors in one seed, not a general comparison
gain. The 150M-to-200M interval also includes the scheduled end of training,
so the change cannot be attributed to token count alone. Do not extend this
recipe or revisit packing on this evidence. A cheaper next discriminator is
to rescore both checkpoints on a new development panel, matching integer sign
and token length, crossing plain and Python rendering with equality and signed
distances (including one apart). The original unequal panel omitted gaps 1
through 10 by construction. The original one-shot final stays unopened.
See the [200M result](results/positive-controls-200m.json).

## Forward-only operator diagnostic

The original panel's Python equality gain was accompanied by exactly as many
new net false flips: correct flips increased from 15 to 40/64 and false flips
on unequal operands from 7 to 32/64. The difference stayed at 8/64. The
operator-induced change in log odds for label 1 separated equal from unequal
pairs less well (AUROC 0.577 to 0.516, where 0.5 is chance).

The fresh development panel evaluated the same 150M and 200M checkpoints,
without optimizing any weights. It holds the format fixed around 32 signed
integer anchors (16 per sign). For each anchor, renderer and operator, the
prompts have equal tokenizer lengths across signed gaps 0, +/-1 and +/-12.
Nonzero pairs each contain one withheld and one lesson-eligible operand, not a
claim about exposure in the background corpus. Exact original prompts are
excluded. The 640 prompts and aggregate-only readout are digest-bound in the
[gap receipt](results/operator-gap-probe.json). No original final prompts were
used.

| Format | Correct flips at equality /32 | False flips at gap 1 /64 | False flips at gap 12 /64 |
| --- | ---: | ---: | ---: |
| Plain | 14 to 6 | 27 to 11 | 29 to 10 |
| Python | 8 to 22 | 10 to 48 | 11 to 45 |

All predictions were binary and there were no reverse flips. On Python the
operator log-odds shift was close to chance for distinguishing equality from
inequality at either distance (near: 0.504 to 0.479 AUROC; wide: 0.502 to 0.493).
The new panel reproduces the opposite behavior by rendering, and the Python
false-flip jump is not confined to near misses. This is evidence of an
operator response that depends on rendering, not improved equality
discrimination. It is one checkpoint lineage, not a causal attribution to the
optimizer, the token budget, or the lesson mix. If testing another curriculum,
make false flips on unequal examples a separate outcome, not a cost hidden by
a higher equality score.

## Matched operator-invariance lessons

Two seed-43 B70 runs started from byte-identical promoted 150M weights with
fresh, matched optimizers. Each trained for 153 steps (20,054,016 targets).
Only the grouping of the same individual Python comparison prompts changed.
In the paired arm, both operators appeared on the same unequal operands, so
the correct label was invariant. The shuffled control paired the first prompt
with a different operand pair, permuting the second prompts within matching
length/sign buckets. The control's two gold answers happened to match in
14,808 of 29,592 pairs. The packed audit verified identical tokens outside
second prompts, the exact token multiset of second prompts, the same 4,896
block positions, and no modified lesson split across a block boundary.
The modified slots totaled 1,006,208 packed positions in each arm.

Same gap development panel as above. Scores are strict exact greedy pairs.
For unequal items a false flip is any label change when only the operator is
changed. The historical one-shot final was not used.

| Step | Arm | Python equality both right /32 | Python false flips at gap 1 /64 | Python false flips at gap 12 /64 |
| ---: | --- | ---: | ---: | ---: |
| 77 | Shuffled | 14 | 22 | 27 |
| 77 | Paired | 17 | 23 | 28 |
| 153 | Shuffled | 15 | 24 | 29 |
| 153 | Paired | 24 | 38 | 37 |

Pairing failed the endpoint criterion (fewer false flips at both distances,
no more than 2/32 equality pairs lost, and no unequal accuracy or validity
regression). All outputs were binary, but both-right Python unequal accuracy
fell from 38 to 26/128. The operator response was no better at separating
equality from inequality: at the endpoint, its AUROC was 0.521 vs 0.476
at gap 1 and 0.543 vs 0.491 at gap 12 (shuffled vs paired). The equality
gain alone would have selected the arm with more boundary errors.

This measures one grouping intervention, one dose, one checkpoint and seed;
it does not refute explicit invariance supervision. A different hypothesis
would encode both cases in the same format: the answer changes for equal
operands, and holds for unequal operands. Re-run against a matched control
rather than adding more of this pairing recipe. See the
[aggregate training and evaluation receipt](results/operator-invariance-20m.json).

## ROCm micro-model: teach the condition explicitly

A separate approximately 10M-parameter answer-only micro-model tested whether
a supervised change bit would transfer to unhinted single-query comparisons.
Each training group has two individual comparisons and one joint comparison.
The two arms differ only in the first supervised bit in the joint response:
the control repeats the strict comparison result, while the treatment predicts
whether switching operators changes the answer. Training operands exclude
multiples of 11; each held-out unequal query has a withheld anchor and a
lesson-eligible second operand. Training gaps are 2, 4, 8, 16, or 32;
development gaps are 1 and 12 in both directions, plus equality. This does
not reuse the B70 panel or the original one-shot final.

Saved masks matched: 49,152 supervised targets per full packed epoch, with
only 4,096 auxiliary token values different. Each run used 768 steps and
3,145,728 packed positions. Native supervised target counts matched between
arms within seed (65,534 for seed 43 and 65,554 for seed 47 at step 768).
Both arms started with byte-identical weights within seed.

| Seed | Step | Auxiliary target | Equality both right /64 | False flips at gap 1 /128 | False flips at gap 12 /128 | Unequal both right /256 |
| ---: | ---: | --- | ---: | ---: | ---: | ---: |
| 43 | 384 | Strict result | 64 | 128 | 128 | 0 |
| 43 | 384 | Answer changes | 63 | 126 | 126 | 1 |
| 47 | 384 | Strict result | 64 | 128 | 128 | 0 |
| 47 | 384 | Answer changes | 64 | 128 | 128 | 0 |
| 43 | 768 | Strict result | 62 | 119 | 105 | 15 |
| 43 | 768 | Answer changes | 64 | 124 | 117 | 5 |
| 47 | 768 | Strict result | 64 | 128 | 128 | 0 |
| 47 | 768 | Answer changes | 64 | 128 | 128 | 0 |

All single-query outputs were binary. Both arms already scored at or near
ceiling on equality at step 384, while usually flipping on unequal inputs.
At the endpoint, the conditional bit did not improve unhinted comparisons:
one seed regressed on unequal pairs and the other was unchanged. Exact joint
output on the trained response format was partial, so this does not establish
that a successfully learned conditional abstraction fails to transfer.
This is a negative result for this auxiliary target, architecture and budget,
not a reason to extrapolate to the B70 model. A next diagnostic should first
verify reliable discrimination of equal from unequal with the auxiliary bit
scored by itself, before asking whether it helps an unhinted query.
See the [ROCm aggregate receipt](results/rocm-conditional-auxiliary.json).

### Post-hoc check: did the added bit itself learn?

Rescoring the saved joint responses by field required no inference or training.
All 2,560 joint outputs were valid three-bit strings. On the conditional arm
the first bit caught just 13/64 equal cases for seed 43 and 20/64 for seed 47
at the endpoint, while falsely flagging 21/256 and 38/256 unequal cases.
Overall first-bit accuracy was 248/320 and 238/320, below the 256/320 from
always saying the answer does not change. Balanced accuracy was about 56%
and 58% (50% for the constant baseline), so this was a weak signal, not a
reliable condition. At step 384, seed 43 always predicted no change.

The final two bits also depended strongly on operand order. For seed 47 in
the conditional arm, both comparison bits were correct on 29/128 negative-gap
and 92/128 positive-gap items at step 384, versus 110/128 and 0/128 at step
768. The strict-result control also ended at 0/128 on positive-gap items.
These observations do not identify a causal dependency between fields.
The threshold for testing transfer from a learned auxiliary condition was
not met. The [field-level aggregate receipt](results/rocm-conditional-fields.json)
binds this post-hoc breakdown to the original evaluation files.
