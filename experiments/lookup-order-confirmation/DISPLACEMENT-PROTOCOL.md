# Does checkpoint movement predict transfer on a new shuffle?

The [four-start screen](EARLY-CHOICE-RESULT.md) was a negative result
for the expensive ranking detector. Lower checkpoint displacement
picked the better endpoint even on the one contrast below the
materiality cutoff. This follow-up tests that declared baseline, not
a new model-fitting or mechanism claim.

## Frozen decision before training

- Cross starts **233, 239, 241 and 251** with the original reference
  and one new, independently sampled intact-batch chronology on ROCm.
  Keep the first 64 updates identical and shuffle the remaining
  parts of each 256-update window with Python
  `random.Random(2026120823)`, following
  [the existing recipe](CHRONOLOGY-REPRODUCE.md) with that seed.
  Both arms use the same batch membership, post-warmup rate of 0.001,
  input tokens, 4,096 audited updates, 786,432 applied targets and
  512-update save cadence. Verify byte-identical starting weights.
- Choose the arm with smaller Euclidean change in all saved model
  weights between 512 and 1,024, with tensors matched by name and the
  difference and reduction evaluated on CPU in float64. This is the
  unchanged rule from the previous screen. Compare lower ordinary
  validation loss at 1,024, lower mean preclip gradient norm over
  updates 513–1,024 and both fixed choices; all ties use reference.
  Exposure is identical. Hash the choices before scoring endpoints.
- Primary: the same frozen 64 familiar and 64 novel exact pairs,
  to isolate new starts and shuffle from a panel change. Only starts
  with both familiar scores at least 54/64 and an absolute novel
  difference at least 7/64 enter the regret sum. At least three
  informative starts and strictly lower regret than each comparator
  are required. Report all arms, changes, and the qualified subset.
- Secondary: a fresh exact panel with the same answer grammar and
  family/position balance. Its novel value sets are disjoint from
  the earlier calibration and primary endpoint sets, and prompts
  do not overlap training or validation. Score it with the **same**
  choices, filters, and metrics. If the primary fails, do not salvage
  the claim with the secondary. If the primary passes but the
  secondary does not meet the same gate, report a panel-bound lead
  rather than promoting a rule about acquisition.
- If the rule fails, stop this norm-search branch. If both panels
  pass, use the result to design a new comparison at equal device
  time against the best fixed order; do not alter the optimizer or
  ship an automatic selection rule. The measured L2 displacement
  can depend on the parameterization and does not establish a
  beneficial update size or causal mechanism.

[Audited new order](assets/displacement/order-contract.json) ·
[Secondary prompts](assets/displacement/answers.json) ·
[Exact pair groups](assets/displacement/pairs.json) ·
[Panel overlap and fingerprints](assets/displacement/panel-contract.json).

Prepare the flat reference and new chronology via the published
chronology and flat-rate recipes, with the new shuffle seed for
the chronology arm only. Reuse the early-choice donor and native run
commands with these four starts and the two declared arms. No
ranking pass is needed. At 4,096, replay both panels with
`klab eval "$CELL" --runs-dir "$RUNS" --checkpoint "$STEP4096" --backend cpu --answers "$PANEL"`.

[Completed comparison and decision](DISPLACEMENT-RESULT.md).
