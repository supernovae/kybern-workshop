# A suffix-family holdout can defeat a label-shuffle control

The [frozen output check](BINDING-READOUT.md) separated recognizing a
first component from reconstructing a shared-prefix label. Before
looking inside the weaker specimen, we tested whether a fixed linear
readout could qualify on balanced seed 283, the behavioral reference.

## The native positive held up; the diagnostic did not qualify

We excluded 512 unordered candidate pairs seen in the archived train,
validation, and prior evaluation inputs. This left 121 eligible
same-prefix contexts across 18 unordered suffix families. A source-only
split fixed 60 contexts (nine families) for the fit and 61 (nine other
families) for the held panel. Each context crossed two orientations,
two hints, and all eight tags. Report the 61 contexts separately
from the related rows and pairs derived from them.

| Readout on balanced 283 | Held opposite-tag pairs | Held contexts, all 32 correct |
| --- | ---: | ---: |
| Native rank, complete quoted label | 976/976 | 61/61 |
| Native suffix token only | 976/976 | 61/61 |
| Fixed linear suffix readout, two visible choices | 976/976 | 61/61 |
| Candidate-only / tag-only fits | 0/976 each | 0/61 each |
| Strongest of 32 within-pair label-shuffle fits | 862/976 | 53/61 |

We required the linear probe to beat the strongest null by at least
15 percentage points. Its margin was **11.7 points**. We did not
change the gate, run seed 281, or test the structured controls.
The 283 checkpoint still qualified **behaviorally** on all 61 new
contexts; the probe did not qualify to attribute the weaker model's
missing output to any internal stage.

## Why the shuffle can still work

Let `s` be the correct suffix and `t` the other offered suffix.
Swapping labels at random within each opposite-tag pair gives the
expected one-hot label `0.5·(e_s + e_t)`. If a representation distinguishes
`s`, the fit can place half the mass on it and distribute the other
half across its fit alternatives. In a held suffix family, the offered
`t` **never occurred as a fit alternative to `s`**. The readout
can still prefer `s` over `t`, even though the shuffle erased
which member was correct within each fitted pair.

We checked that support condition on all 1,952 held items. An exact
toy control used a deliberately supplied one-hot *true* suffix as its
feature, then counted conditional suffix frequencies under the same
32 shuffles. It passed **976/976** held opposite-tag pairs on **every**
shuffle, without using any neural state. This counterexample shows why
the shuffle is not a neutral control for this design. It does not
explain the fitted neural probe mechanically.

**Decision:** Keep the larger behavioral positive. Close this
readout as an unqualified instrument. If we revisit the internal
question, first calibrate a contrast that subtracts representations
for opposite tags on the *same* prompt and shuffles the resulting
signed suffix contrasts. Their target mean is zero under fair sign
flips; check the result on exact shortcut and positive fixtures before
using a weak neural checkpoint. This tests paired access, not open
single-prompt generation. The [follow-up calibration and native margin check](PAIRED-NATIVE-READOUT.md) records what happened next.

## Rebuild the panels

[Design](suffix-readout-design.json) records the exclusion input
hashes, exact fit and held worlds, key pairs, and panel digests.
[Receipt](suffix-readout-result.json) records the frozen protocol,
checkpoint and control results. Run from the Workshop root, with
`WORK` an empty writable directory:

~~~sh
python3 - "$WORK" <<'PY'
import hashlib,json,sys
from itertools import product
from pathlib import Path

out=Path(sys.argv[1])
d=json.loads(Path("experiments/lookup-stable-key/suffix-readout-design.json").read_bytes())
for split, plan in d["splits"].items():
    items=[]
    for c,a,b in plan["worlds"]:
        for orient,(u,v) in enumerate(((a,b),(b,a))):
            values=[f"{c}_{u}",f"{c}_{v}"]
            for key,hint in product(sorted(d["source_tag_to_side"]),"LR"):
                items.append(dict(id=f"{c}{a}{b}:{orient}:{key}:{hint}",category=split,
                    prefix=f"Choices: {values!r}\nHint: {hint}\nTag: {key}\nResult:",
                    candidates=list(map(repr,values)),answer=repr(values[d["source_tag_to_side"][key]])))
    payload=(json.dumps(dict(schema_version=1,name=f"stable-key-suffix-head-v1-{split}",
         items=items),sort_keys=True,separators=(",",":"))+"\n").encode()
    assert hashlib.sha256(payload).hexdigest()==plan["panel_sha256"]
    (out/f"{split}.ranking.json").write_bytes(payload)
PY
~~~

Use the [retained checkpoint and runtime](REFERENCE-SPECIMENS.md#native-replay).
Native behavioral replay on an unmodified run uses:

~~~sh
klab eval balanced-key-283 --runs-dir "$COPY/runs" \
  --checkpoint "$COPY/runs/balanced-key-283/checkpoints/step_00001536_gen_000004" \
  --backend cpu --ranking "$WORK/held.ranking.json"
~~~

The reported numerical comparison uses **explicit FP32**. At the
pinned Lab commit the default ranking helper uses the stored BF16
scoring policy even though the CPU runtime identity reports FP32.
Our initial parity check caught that distinction. Reproduce the
FP32 reference by passing a copy of the loaded run with
`runtime.precision="fp32"` to the native scoring helper. The batched
and native FP32 scores matched exactly on all 35 fixed sentinels;
default BF16 differed numerically but changed no sentinel choices.
That sentinel check is not full BF16 replay.

For the linear fit, use only the 256-dimensional normalized
`DenseLM.forward_with_aux(..., return_hidden=True)` state just
before the candidate suffix token. The encoded prompt and three
shared continuation tokens are identical for both choices; the
suffix token is withheld. Center fit states and eight-way one-hot
labels and solve the ridge normal equations with penalty
`0.01 * trace(XᵀX) / 256` (floor `1e-12`), then add the
fit-label mean to held predictions. Score the greater of the two
visible suffix scores, treating differences within `1e-6` as ties.
For the fixed nulls, replace hidden states with tag or ordered-pair
one-hots. For the shuffle nulls, swap each opposing pair's two fit
labels if the low bit of the first SHA-256 byte of
`table-key-suffix-v1:{shuffle}:{world}:{orientation}:{hint}:{left_tag}:{right_tag}`
is set, for shuffle indices 0–31. Score both opposing tags jointly
under identical choices, orientation and hint; score a context only
when all those pairs pass.

The verified checkpoint load, CPU forwards, parity checks and fits
took about **26 seconds** after interpreter startup on the existing
four-thread CPU setup. No model training occurred.
