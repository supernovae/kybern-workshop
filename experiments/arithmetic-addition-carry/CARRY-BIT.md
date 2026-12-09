# A verified carry bit was used but did not reliably speed learning

[Addition baseline](README.md) · [Fresh tens control](TENS-CONTROL.md) · [Native replay](CARRY-BIT-REPRODUCE.md) · [Frozen gate](carry-gate.json)

We supplied the units-to-tens carry as one token on identical
three-digit addition training examples. The sham was a balanced,
irrelevant token in the same slot. Both were trained from scratch with
two matched starts, 14,553,984 parameters, and 4,096 accepted native
updates (1,310,720 supervised targets) per run. The four Arc Pro B70s
ran BF16; FP32 CPU scored saved checkpoints. Model Lab
`6b488cbdbc7796ed57d0d386e35608e60de0acbe`; PyTorch `2.15.0+xpu`.
Within seed, initial weight bytes matched. The aligned native batches
used identical trained target arrays and masks; the only training
input differences were cue-token substitutions.

## Source, delivery, and model are separate checks

- **Source.** All 810,000 ordered pairs of unsigned three-digit integers
  passed an independent carry formula and exact tens check. The bit alone
  scores at most 10% over this uniform finite domain. The [proof and
  replay](CARRY-BIT-REPRODUCE.md#source-check-independent-of-any-model)
  can be reused for this specification across checkpoints.
- **Delivery.** The native packing audit checks the slot, unaffected
  inputs, target tokens and masks. It must be repeated if the tokenizer
  or representation changes. The initial audit used the validation row
  count when bounding training differences; no optimizer ran until the
  corrected check passed.
- **Model.** On 80 matched development worlds, a complete world requires
  the right tens digit through both a carry-changing units edit and an
  irrelevant hundreds edit. Scores and acquisition have to be checked
  for each new checkpoint.

## The cue did not clear the acquisition gate

| Start | Sham / cue first two-save pass | Sham / cue endpoint worlds /80 | Sham / cue full sums /320 |
| --- | --- | ---: | ---: |
| 937 | 2,048 / not reached | 77 / 65 | 309 / 281 |
| 941 | 2,048 / 2,048 | 60 / 80 | 225 / 320 |

A pass means at least 72/80 worlds at successive saves; the usefulness
gate also requires the cue to get there earlier in both starts, retain
its performance, and not regress the non-tens digits at cutoff. The
second start in the cue arm learned sooner at some intermediate
snapshots (e.g. 44/80 vs 0/80 at 512) but did not pass the sustained bar
earlier. The first start missed it entirely. Do not treat the best last
checkpoint as a repeatable time-to-capability gain. No independent
confirmation was scored. [Exact trajectories](results/carry-bit.json)

## Frozen diagnostic: the cue changed the model's computation

For endpoint cases with a correct original tens digit, keep operands
fixed and invert just the supplied token. Then count predictions that
move to the tens digit implied by the inverted carry (`+1` or `-1`,
mod 10). The underlying arithmetic answer never changes; this tests
whether the model uses the token, not whether a wrong token should be
trusted. Native prompt lengths remained unchanged.

| Start | Cue followed inverted carry | Sham moved to the analogous digit |
| --- | ---: | ---: |
| 937 | 245/291 | 0/316 |
| 941 | 320/320 | 0/268 |

The trained cue has a measurable directional effect in both endpoints.
This result does not prove that a particular internal algorithm is
present or that enabling the cue earlier reliably helps acquisition.
Keep the source and delivery checks. Close this training contrast at
the tested budget rather than promoting the cue, scoring confirmation,
or rerunning the same ladder bigger. A new experiment should distinguish
whether the supplied state saves learning work when a downstream
operation already has reliable support, not merely whether a model can
learn to trust a flag. [Frozen diagnostic receipt](results/carry-bit-swap.json)

## Post-hoc check: does the entire answer respect the carry interface?

Use the same saved endpoint generations, keeping only cases where the
original **full sum** was correct. With operands held fixed, a deliberately
inverted carry into the tens position would change the modular computation
by `+10` (for 0→1) or `−10` (for 1→0), leaving units unchanged. If the
tens digits sum to nine, it also changes the block above tens. This is a
behavioral check under a contradictory cue, not a new gold standard for
arithmetic. No new model calls or confirmation outputs were used.

| Start | Units stayed fixed, all eligible | Correct upper-block change, boundary only | Full signed-10 change, boundary only |
| --- | ---: | ---: | ---: |
| Cue 937 | 1/281 | 27/28 | 0/28 |
| Cue 941 | 3/320 | 32/32 | 0/32 |
| Sham 937 | 309/309 | 0/31 | 0/31 |
| Sham 941 | 225/225 | 0/16 | 0/16 |

For example, cue 941 answered `495 + 604` correctly as `1099`.
Inverting the bit gave `1100`, not the compositional counterfactual
`1109`: the higher digits responded, but it rewrote the units too.
The upper block often behaved coherently, so the result is not merely a
local tens substitution. Still, neither endpoint implemented an isolated
carry override on these boundary cases. This does not undermine correct-cue
arithmetic; it limits what an intervention on a learned cue can guarantee.
If units must be invariant, the interface needs to enforce or verify that
invariant. No training decision changes. [Saved-output receipt](results/carry-bit-full-swap.json)
