# Does ordinary exposure qualify two-hop lookup?

[Initial qualification](README.md) · [Native replay](REPRODUCE.md) · [Program status](../mathematics-of-learning/STATUS.md)

**Question:** Did too little practice prevent the related canary from
learning in the ordinary mixture, even though the model could emit many
correct answers? Test 1% vs. 8% ordinary two-hop targets on the same
1,197,440-parameter core, with no informative cues. The 8% setting was
chosen before training as a single substantial exposure contrast, not as
an optimum.

## What changed

Replace 4,480 of 64,000 background A rows with seven additional copies of
each of the 640 existing R rows. Swap 35 instances per answer in each
1,000-row block, using spread-out positions and the fixed seed in
[the replay recipe](REPRODUCE-DENSITY.md). This adds **no distinct R examples**. Related
targets rise from 1,920 to 15,360; total targets remain 192,000, and all
1,920 independent-copy targets stay in the exact same rows. The remaining
rows, complete sequence of supervised output IDs and packed validation
are byte-identical. The [pack audit](density-packed.json) reproduced
byte-for-byte in a second scratch directory. The two step-zero weight
files share SHA-256
`9d5689fa6f1142cd5e85d5be622c6ed4688ca075a048772e85bfecb77041b8e2`.
Model, optimizer schedule and development cases are unchanged. This is a
mixture-exposure contrast, not a way of varying repetition independently
of the background rows it replaces or of the batches they change.

## What the development split actually holds out

The 30 development name pairs are disjoint from the 20 training name
pairs, and the generator checks for duplicate rendered prompts. But
every training name pair contains all 32 binary input tuples
`(p, a0, a1, b0, b1)`; the 8% arm only repeats them. All 24 evaluated
logical rows per development family are therefore present in training
after stripping the names. A 32-entry lookup built from one training
name pair passes all 120 strict development groups. That constructive
alternative says what the assay cannot rule out, not what the network
learned. The contrast measures unassisted transfer to held-out
**name-pair combinations under a fully seen truth table**, not
extrapolation to unseen logical combinations. The observed edit
fidelity and the matched acquisition comparison still stand.

<details>
<summary>Rebuild the source-only lookup counterexample</summary>

```python
from itertools import product

bits = (0, 1)
pairs = lambda offsets: [(i, (i + d) % 10) for d in offsets for i in range(10)]
train, dev = pairs((0, 1)), pairs((2, 3, 4))
assert len(train) == 20 and len(dev) == 30 and not set(train) & set(dev)

def oracle(t):
    p, a0, a1, b0, b1 = t
    return (b0, b1)[(a0, a1)[p]]

# The generator gives every training pair this same logical support.
table = {t: oracle(t) for t in product(bits, repeat=5)}
assert len(table) == 32
strict = 0
for w, _ in enumerate(dev):
    rows = []
    for p, a0, b0 in product(bits, repeat=3):
        if p ^ a0 ^ b0 != w % 2:
            continue
        base = (p, a0, 1 - a0, b0, 1 - b0)
        group = [base] + [tuple(x ^ (j == k) for j, x in enumerate(base)) for k in range(5)]
        rows.extend(group)
        strict += all(t in table and table[t] == oracle(t) for t in group)
    assert len(rows) == len(set(rows)) == 24 and set(rows) <= table.keys()
assert strict == 120
print("30 unseen name pairs, 24/24 seen logical rows per pair, lookup: 120/120 groups")
```

</details>

## Matched seed 619

| Update | 1% R groups /120 | 8% R groups /120 | 1% I groups /30 | 8% I groups /30 |
| ---: | ---: | ---: | ---: | ---: |
| 0 | 0 | 0 | 0 | 0 |
| 32 | 0 | 0 | 28 | 30 |
| 64 | 0 | 0 | 30 | 30 |
| 128 | 15 | 0 | 30 | 30 |
| 256 | 6 | 5 | 0 | 27 |
| 512 | 0 | 93 | 30 | 19 |
| 768 | 0 | 120 | 30 | 30 |
| 1024 | 42 | 120 | 30 | 30 |
| 1536 | 71 | 120 | 30 | 30 |
| 1952 | 4 | 120 | 30 | 30 |
| 1984 | 24 | 120 | 30 | 30 |
| 2000 | 23 | 120 | 30 | 30 |

At 8%, two-hop lookup passed from the first scored save at or above
update 768 and stayed at 120/120 through cutoff; the unchanged 1% arm
peaked at 71/120 and closed at 23/120. The base plus answer-changing
first-hop query-flip pair at cutoff rose from **24/120 to 120/120**.
This is not just more individual correct answers: all six declared
intervention slots were exact at 768 and thereafter in the denser run.

Independent copy did not qualify as an acquisition-rate assay. It was
already 30/30 at the first nonzero 8% save, dipped to 19/30 at 512, and
returned to 30/30. An early ceiling or a later recovery is not a measured
initial acquisition interval. Training took 56 seconds including startup
on one B70, plus 16 seconds for verified CPU scoring. The first crossing
is interval-censored, and 1% never passed. Do not compute a speedup as if
both first crossings were observed.

[Native 8% readout](density-r08-seed619.json) · [Native 1% readout](result.json).
No confirmation evaluation and no cue training. Repeating the same
examples can help a small model acquire this rule on new pairs, but this
single matched seed does not separate the effects of order, dose and
reduced competing A exposure or establish a general learning law.

## Matched seed 631: acquisition replicated, retention failed

The same packed files were replayed at seed 631 with checkpoint cadence
eight for both arms. Step-zero weight bytes matched within the seed
(SHA-256 `75afca2440934d496928ef3d62fb981b982d245b7d492a7d69bfbe0e7ca45c7d`).
The earlier reads disambiguate initial literal-copy acquisition.

| Update | 1% R groups /120 | 8% R groups /120 | 1% I groups /30 | 8% I groups /30 |
| ---: | ---: | ---: | ---: | ---: |
| 0 | 0 | 0 | 0 | 0 |
| 8 | 0 | 0 | 0 | 0 |
| 16 | 3 | 0 | 0 | 0 |
| 24 | 0 | 0 | 26 | 2 |
| 32 | 1 | 0 | 0 | 0 |
| 64 | 1 | 6 | 30 | 30 |
| 128 | 7 | 0 | 30 | 30 |
| 256 | 0 | 0 | 30 | 30 |
| 512 | 0 | 85 | 30 | 30 |
| 768 | 2 | 120 | 30 | 29 |
| 1024 | 0 | 120 | 30 | 30 |
| 1536 | 83 | 120 | 30 | 30 |
| 1952 | 96 | 120 | 30 | 30 |
| 1984 | 82 | 118 | 30 | 30 |
| 2000 | 33 | 106 | 30 | 30 |

The 8% model again cleared the related threshold at the 768 observation,
with 85/120 at 512 and 120/120 at 768 and 1,024. The 1% comparator peaked
at 96/120, finishing at 33/120. Copy under both arms was below threshold
at 32 and above at 64 and 128. However, the 8% model finished at 106/120,
two short of qualification. The extra saved CPU checks at 1,960, 1,968,
1,976 and 1,992 reveal 120, 120, 54 and 111 exact groups, respectively.
At the 1,976 dip all 124 misses were valid but wrong verdicts; both
final-map edit slots remained perfect. The fixed endpoint stays fixed.

[1% native readout](density-r01-seed631.json) ·
[8% native readout](density-r08-seed631.json) ·
[Diagnostic late scores](density-late-seed631.json)

## Retention check: one equal-budget cooldown

Test a late schedule change rather than another density or size sweep.
Keep the existing 8% pack per seed, 2,000 updates, all 192,000 supervised
targets and the same panel. Keep LR at 0.001 after the identical warmup
through step 1,536, then apply native WSD square-root decay over 464
updates to a 0.0001 floor. Require byte-identical initial and step-1,536
weights against each flat control before attributing differences to
the cooldown. Require at least 108/120 related groups on every scored
late save (1,952 through 2,000 at stride 8), plus the existing sustained
acquisition and independent-copy gates. Earlier reads for seed 619 are
additive. This is a bounded stability test on known starts, not a fresh
population claim or permission to tune multiple schedules.

### Cooldown result

Both 8% starts met both acquisition gates and finished **120/120 R, 30/30 I**.
They each stayed 120/120 R at all seven scored late saves. For seed 631,
the matched flat-LR run fell to 54/120 at update 1,976 and 106/120 at cutoff;
cooldown was 120/120 at both. Seed 619's flat run already passed where
measured; cooldown preserved it. Both cooldowns matched their respective
flat model's step-zero and step-1,536 weight bytes. This checks the
intervention's prefix, not the identity of every saved optimizer file.

| Seed | Step-1,536 weight file SHA-256 | R first observed pass, sustained at next save | I first observed pass, sustained at next save |
| --- | --- | ---: | ---: |
| 619 | `691528fc1fe21999d1215c664306b64181812b0942eae3975335f4f1666e3acd` | 768 | 32 |
| 631 | `14a7fbf11e3c7e3e0046153cb1ef9f3f6085a0dd61d8a56affbb2668296fe635` | 768 | 64 |

Seed 619's copy passed first in (24, 32] but dipped to 19/30 at 512
before recovering; seed 631's first pass was in (32, 64].
The R pass occurred in (512, 768] for both. Do not erase the known
early copy regression when comparing subsequent treatments. Time to
train was 58–61 s per cooldown run on one B70, not an estimate of
training savings.

[619 native readout](density-wsd-seed619.json) ·
[631 native readout](density-wsd-seed631.json). Historical A-side
[neutral-cue development replay](density-a-neutral.json) also got
64/64 agreement and 64/64 opposing worlds at cutoff for each start,
with all 4,096 items exact per start. That is not an untouched test.

**Decision:** use this 8% related, 1% independent, late-cooldown ordinary
mix as the two-start control for the next matched cue test. It
qualifies the development assay, not the value of a cue, the optimal
density, or a result for natural text. Do not use confirmation for
selection. Preserve the exact canary bytes and follow the same
endpoint, especially the copy dip. No further density or size sweep is
needed to qualify this comparison.

## Reproduce

Follow the portable [density replay](REPRODUCE-DENSITY.md), which
uses the same documented Model Lab runner and immutable pack receipts.
