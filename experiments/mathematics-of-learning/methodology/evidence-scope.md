# Check evidence coverage before training

Two independent checks answer different questions. The exact source
fixture asks whether a shortcut can fit the training observations.
The checkpoint replay asks whether a learned response survives an
unchanged task written in a different order. Neither tests rare-fact
acquisition or recommends a model architecture.

## A balanced dataset can still hide a perfect shortcut

Make a four-slot lookup: the layout is one of the four rotations of
`0011`, the request names one slot, and the answer is that slot's value.
Add three irrelevant binary lamps. Cross layout, requested slot, lamp
vector, option order, and two wording presentations. Keep rows by one
of these rules:

- **Sham:** the correct answer bit equals the first lamp.
- **Balanced-looking:** the answer bit equals the parity of all three lamps.
- **Paired:** if `a` is the left cyclic shift of the layout and `q`
  the zero-based requested slot, keep `(q − a) mod 4` in `{0,2}`.

Every arm has 256 presentations and 128 answers of each label. With
either entire layout or requested slot available separately, the
joint counts of the visible fields (lamps, wording and answer order)
are identical across arms. Using two orders of the same wording
blocks doubles distinct prompts from 128 to 256 without changing
any source shortcut ceiling. The observed whitespace count is 5,376
words including answers per arm; this is not a model-token match.

| Source arm | Best score using any one lamp | Best score using all lamps | Perfect lamp-only rules, out of 256 | Exact lookup |
| --- | ---: | ---: | ---: | ---: |
| Sham | 256/256 | 256/256 | 1 | 256/256 |
| Balanced-looking | 128/256 | 256/256 | 1 | 256/256 |
| Paired | 128/256 | 128/256 | 0 | 256/256 |

For a concrete witness, use layout `ka, ka, ru, ru`, lamps `000`
and unchanged options. Query the first slot and the answer is `ka`;
query the third and it is `ru`. The paired arm includes both; the
balanced-looking arm includes only the answer allowed by the lamps.
With both lookup fields visible the source oracle is perfect. In the
paired arm, omitting either the queried key or the entire layout still
caps the best score at 128/256, even if the rule sees the other field,
all lamps, wording, and option order. Reserving the two
never-seen alternating layouts `0101` and `1010` gives the same
source ceilings on a distinct set of 256 presentations.

To reproduce the audit from the finite recipe, group rows by the
fields available to the shortcut and sum the larger label count in
each group. This is an exact best possible deterministic score on the
declared rows. There are `2^8 = 256` maps of three lamps to a binary
answer. No model was trained; the proof excludes a specified family
of shortcuts, not every alternative lookup algorithm.

Even a predictor that uses both fields need not learn lookup. For
the cyclic layouts, the intended rule returns 1 at relative offsets
2 and 3. An alternative returns 1 at offsets 1 and 2. Both fit all
paired training offsets (0 and 2), but disagree at both missing
offsets (1 and 3). Test the missing combinations and the new
alternating layouts separately before claiming the model acquired
the rule.


## A perfect learned cue can be tied to layout

Reuse the [reliable-hint controls](rare-evidence-positive-result.md)
at update 1,536. The same 64 novel value-pair worlds each have two
decisive hint values and two irrelevant tag values. Rearrange only
the three unchanged prompt lines; keep `Result:` last, the candidate
order and the gold answer fixed, and the same native greedy CPU
scoring limit (12 generated tokens). The frozen decision required
both originals to replay perfectly, then evaluated all six orders
against the historical 58/64 strict-world bar. A world is correct
only if all four prompts are correct.

| Order (C=Choices, H=Hint, T=Tag) | Hint token offset (zero-based) | Seed 271 worlds / items | Seed 277 worlds / items |
| --- | ---: | ---: | ---: |
| CHT, original | 21 | 64/64 · 256/256 | 64/64 · 256/256 |
| CTH, swap hint and tag | 27 | 48/64 · 224/256 | 0/64 · 127/256 |
| THC, swap the other two fields | 9 | 0/64 · 9/256 | 0/64 · 23/256 |
| HCT | 3 | 0/64 · 60/256 | 0/64 · 73/256 |
| HTC | 3 | 0/64 · 4/256 | 0/64 · 24/256 |
| TCH | 27 | 0/64 · 23/256 | 1/64 · 96/256 |

All prompts remained 31 tokens. The noncue swap kept Hint as the
second field but moved its absolute token offset from 21 to 9, so it
is not a position-matched control. CTH and TCH hold the exact hint
offset fixed and still give different results. Neither says which
circuit failed. Failures include off-list answers, not merely
consistently picking the left candidate. The result bounds robustness
of these retained checkpoints, not all cue-based learners.

### Replay the field-order check

Rebuild `panel.json` and `quads.json` using the original recipe and set
`D` to the resulting scratch directory. Run the panel transformation
below; the compact receipt binds original and variant digests. Replay
the two already verified checkpoints with native Model Lab. For the
precise published path, use the pinned Lab `read_answers`,
`load_run(..., "cpu", expected_checkpoint_sha256=...)`, and
`score_answers` with the resulting panel and digest. Require the
original 64/64 in both starts before running the changed layouts.
Count a world using all four item IDs from `quads.json`.

~~~sh
python3 - "$D" <<'PY'
import itertools, json, pathlib, sys

root = pathlib.Path(sys.argv[1])
original = json.loads((root / "panel.json").read_bytes())
for p in itertools.permutations("CHT"):
    name = "".join(p)
    if name == "CHT":
        continue
    items = []
    for old in original["items"]:
        c, h, t, tail = old["prompt"].splitlines()
        assert tail == "Result:"
        fields = dict(C=c, H=h, T=t)
        items.append({**old, "prompt": "\n".join([*(fields[k] for k in p), tail])})
    out = dict(original, name=f"reliable-hint-field-order-{name.lower()}-v1",
               split="development", items=items)
    (root / f"{name}.json").write_text(json.dumps(out, sort_keys=True) + "\n")
PY
~~~

Native CPU replays took about 58 seconds of summed evaluator time.
[Measured receipt](evidence-scope-result.json) includes checkpoint
digests, panel hashes, exact source tallies, and per-order token offsets.

**Decision:** Check nuisance fields jointly, and hold layout shifts
apart from answer-changing evidence. Reserve source families before
development; no training or architecture recommendation follows from
these two diagnostics.

Nearby prior art distinguishes [counterfactual augmentation in
training](https://iclr.cc/virtual_2020/poster_Sklgs0NFvr.html) from
[contrast sets for evaluation](https://aclanthology.org/2020.findings-emnlp.117/).
The exact ceilings here apply only to this lookup fixture.

A separate training lane ran the [ordinary lookup qualification](ordinary-default-reserved.md) with prospectively held suffix families; it did not qualify for a rarity test.
