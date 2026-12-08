# Rare evidence calibration

Two sources can give the best possible classifier the same score while
providing very different amounts of useful evidence. This CPU control
calibrates the [Deep Well](learning-dynamic-range.md) distinction between
how often a cue appears and how reliable it is when it appears. No
model was trained and this does not measure retention or adaptation.

## Exact source

The hidden answer side is a fair bit. It is independent of the two
distinct candidate values. A hint is present with probability *f*,
independent of the answer. When present it reports the right side
with probability *q*, symmetrically for both sides. The only visible
selector evidence is the hint: **L** names the left side, **R** the right,
and **C** supplies no hint. There is no lookup index in the prompt.

For *q* at least one half, a Bayes classifier gets
`1/2 + f(q − 1/2)` correct in expectation. The hint carries
`f[1 − h₂(q)]` bits per world, where h₂ is binary entropy. With no
hint the posterior is one half. A deterministic tie rule can still get
half the hidden labels right; that is not justified retrieval.

| Cue | Present | Correct when present | Oracle accuracy | Information about answer, bits/world |
| --- | ---: | ---: | ---: | ---: |
| Absent | 0 | n/a | 50% | 0 |
| Rare, reliable | 1/8 | 1 | 56.25% | 0.125 |
| Common, weak | 1 | 9/16 | 56.25% | 0.0113006 |
| Common, reliable | 1 | 1 | 100% | 1 |

The equal-accuracy pair differs by about elevenfold in information.
Only the rare reliable arm supports perfectly accurate selective
answers, at 12.5% coverage. The common weak arm supports a small
shift in probability on every row, not certainty about any row. Use
a proper score such as log loss, cue-specific calibration and
coverage at a fixed error rate in addition to exact open-answer
scores. Do not treat a misleading hint as an instruction to answer
incorrectly. The [receipt](rare-evidence-source-audit.json) also varies
presence at fixed quality and quality at fixed presence.

## Verified serialization

Use the pinned tokenizer and assistant-only template in the [lookup
reproduction](../../lookup-order-confirmation/REPRODUCE.md), but remove
the exact lookup index. The ordered label ring is
`a_m, b_n, c_p, d_q, e_r, f_s, g_t, h_w`. Pair each with the label
one position ahead for training and three positions ahead for
validation, wrapping around. No unordered pair occurs in both sets;
both sides of both sets use every label exactly once.

For each pair, and for each hidden side, enumerate 128 total weight:
`128 f q` reports of the correct side, `128 f(1−q)` of the opposite
side, then `128(1−f)` of C. Use the appropriate weight in this order;
zero-weight records are omitted. Render the user turn as
`Choices: ['a_m', 'b_n']` followed by a newline and `Hint: L` (or R
or C). The assistant turn is the single-quoted selected value. Emit
format-v2 chat JSONL with `loss_mode: assistant_only` and sorted keys.
The 2,048 rows per split represent exact multiplicities across just
eight candidate contexts; they aren't 2,048 independent observations.
Candidate-only—including a baseline that memorizes the whole pair—gets
exactly 50%, by construction in every arm. The serialized posterior
agrees with the analytic oracle for **each** observed prompt, not only
in aggregate.

Using native `klab data prepare`, the four headline arms packed to
2,048 rows and 12,288 supervised targets per split at sequence length
64. All had 31 nonpadding inputs per row and identical supervision
masks. L, R, and C change exactly one prompt token under the pinned
tokenizer; an initial N placeholder failed this equality and was
discarded before packing. Recomputing the oracle from the **actual
packed prefix and target tokens** reproduced all eight arm/split
scores. For replay, derive from the flat reference recipe, set the
train and validation paths to the generated JSONL, cap both at 2,048
documents and 131,073 source tokens, and keep the tokenizer and isolated
assistant supervision unchanged.

## What this earns

A neural version first needs a sufficiently varied **always-correct**
positive control in the same format and exact free answers on new
candidate pairs. Use paired L/R swaps and a fixed irrelevant edit to
separate using evidence from reacting to surface changes. Keep
common-weak and blank rows as noisy and unidentifiable controls; they
cannot qualify the neural positive control. If the question is whether
a model keeps a *rare relationship in its weights*, add a source with
a stable hidden fact and independently vary observations of that fact
across contexts. This fixture instead varies visible evidence for
one query. It establishes an analytic measurement contrast and a
reproducible serialization, not a reason to scale a model.

## Frozen neural positive control

The [widened qualification fixture](rare-evidence-positive-plan.json)
uses all 64 values from the eight-by-eight label grammar, with training
candidate pairs formed by cyclic distances 1 through 20, validation
at distance 21, and a held-out exact panel at distance 27. Use both
reliable hints L/R with both irrelevant tags A/B for every pair. Print
a third line `Tag: A` or `Tag: B` after the hint. Only one prompt
token changes in either matched edit; train, validation and holdout
share no unordered candidate pair. The holdout retains the same
label vocabulary so the test isolates how the hint is used.

Use the same native lookup model, flat-rate optimizer, tokenizer and
assistant-only template. Disable no instrumentation and change no
architecture. Train only the common-perfect condition with independent
seeds 271 and 277 on ROCm, for 1,536 updates (294,912 supervised targets)
each. Score held-out exact responses at 512, 1,024 and 1,536. A quad
earns credit only if both hints produce the correct selection under
both tag values. At least 58/64 endpoint quads **in both runs** qualifies
this interface for further evidence-channel tests. No weak, rare or
absent hint models are planned for this check. A failure leaves the
neural interface unqualified; it does not contradict the source math.

Both starts passed; see the [results and exact native
replay](rare-evidence-positive-result.md).
