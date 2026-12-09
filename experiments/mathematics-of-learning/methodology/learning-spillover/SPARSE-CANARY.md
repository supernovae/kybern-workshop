# Sparse canaries: does early structural help pay off without the cue?

[Learning spillover](README.md) · [Structural Learning Spectroscopy](../structural-learning-spectroscopy.md) · [Thesis](../../THESIS.md)

**State:** source-only preflight. No neural mixed-stream control is qualified;
no training or new checkpoint scoring is queued. This extends the spillover
hypothesis to a related task with new combinations and retains an independent
canary as a control. It does not reopen carry or arithmetic grouping.

## Question and smallest candidate

Does making A's local selection explicit make the first **sustained,
unassisted** success on previously unseen combinations in a related task
cheaper? Does that change the trajectory of a separately generated task that
does not require the selection? Acquisition, use at inference, and retention
are different outcomes.

- **A, ordinary selection:** keep the verified ordinary L/R pointer and both
  visible verdicts from the receipt task; never ask the known-unqualified direct
  receipt-ID question. On A only, a new token provides the source-computed
  selected verdict (a legitimate intermediate answer for the downstream task).
  It can give away A's supervised answer. Assisted A alone is not evidence of
  learned selection or transfer.
- **R, related canary:** use the selected binary value from a first bundle as
  the index into a separately generated second bundle. Report the second
  verdict. Retain the ordinary query, both bundles and no helpful tag in R
  throughout training and primary evaluation. Balance disagreements in both
  bundles, display/position and verdict marginals; agreement-only shortcuts
  must fail the decisive groups. Keep the component forms in training, but
  hold out combinations of the two bundle families and reserve disjoint
  development and confirmation families. Check projected family overlaps and
  reciprocal swaps, not just prompt hashes. A new spelling alone is not a
  new composition.
- **I, independent canary:** use a length- and output-matched single visible
  literal-copy task with no competing route or A-derived inputs. Generate it
  with an independent seed and disjoint world/key families; verify that no A
  cue or provenance identifier predicts I's answer. It is independent of the
  tested routing operation by construction, not of general copy/output skills.
  Require its own early, non-ceiling acquisition window. Hold its bytes and
  exposure fixed as strictly as R.

The [retained 1.20M receipt control](../../../receipt-pointer-width/README.md)
passed ordinary pointer-following in both starts; the 4.52M control gives a
qualified alternative if needed for non-ceiling measurement, not a commitment
to scale. [Existing direct conjunction](../../../receipt-pointer-composition/README.md)
was unstable despite qualified operands, and the carry treatment did not
reliably advance its gate. They do not qualify the two-hop canary. A reference
implementation can execute both hops exactly and is the benchmark for this
structured interface; the neural question is transfer per unit of training,
not whether the model should replace that implementation.

## Three arms, one dropout rate

| Arm | Additional A slot | R and I stream |
| --- | --- | --- |
| Ordinary/sham | Balanced cue-shaped sham on 80% of A presentations; neutral missing sentinel on the same 20% schedule as the dropout arm. The ordinary pointer remains visible. | Identical untagged bytes, masks, positions and order. |
| Permanent informative | Correct source cue on every A presentation. The ordinary pointer remains visible. | Identical. |
| Informative, ~20% dropout from inception | Correct source cue on 80%; neutral missing sentinel on the fixed 20%. The ordinary pointer remains visible. | Identical. |

Dropout means omitting **information**, not deleting the token or masking an
answer. Use one reserved, measured one-token neutral sentinel and one frozen
assignment over A presentations, balanced within source difficulty and
outcome strata and across fixed exposure blocks. Audit realised application
after packing/repetition, including masked targets. Match sham cue
frequencies and position to the informative cue on unmasked rows and verify
that conditional on a relevant stratum it does not select an answer by
itself. An ordinary control with a sham slot is not necessarily equivalent
to a native no-slot format; the no-slot test is a separate format probe, not
the primary treatment. Report both pairwise contrasts: informative dropout
versus same-mask sham tests information; permanent informative versus dropout
tests withholding it. Permanent informative versus same-mask sham changes
both information and availability.

Start the design at 1% of actual applied supervised targets for each
canary, counted separately, only if compatible with a measurable acquisition
window. Report nonpadding inputs, distinct examples and repeats, B/R/I targets
as applicable, per-update positions and actual applied doses; never replace
missing or unreliable 1% evidence with an asserted result. No rate sweep.
Freeze native model, init per seed, optimizer, ordering, cadence, shape,
masks and budgets. Verify the packed/optimizer exposure traces match after projecting out only the
A cue slots, including native context isolation from neighbouring A rows.
Keep original per-arm hashes as well. A single start can check wiring;
two matched starts (six runs) are the smallest useful directional screen, not a population claim.
Qualify ordinary R and I on a fresh development panel with an observed
below-to-above transition before treating the contrast as informative.
Choose the smallest already qualified core that can observe that window.
Priors about cheaper training do not override a failed assay.

## Readouts and decisions

- Freeze exact answer groups and source-defined difficulty strata (e.g. whether
  each bundle agrees, plus position or rendering families if the sample
  supports them), symmetric answer-changing pairs, irrelevant edits, a common
  early save grid and a fixed late readout before training. Require actual
  exact item and strict joint passes, directed-effect fidelity, invariants,
  and new-combination accuracy; report item marginals, complete-world counts,
  signed difficulty-adjusted coherence and uncertainty/undefined states as
  diagnostics. Do not count tagged and untagged panels as the same evidence.
  Never interpret null-like coherence as random prediction or high coherence
  as structural fidelity.
- Report each arm's first observed pass sustained through at least the next
  save, acquisition intervals and right-censoring. Freeze practical
  non-regression margins for unassisted A and I, late retention and essential
  strata; no selected checkpoint matching or equivalence claim from a small
  null screen. Evaluate A with valid, neutral and wrong cues on the same model.
  Dropout is not corruption. A wrong redundant token does not alter the
  answer under the original evidence; score following the supplied cue
  separately from correctness. Test wrong cues on frozen models, not as an
  extra training condition.
- If only tagged performance improves, record interface utility or
  dependence, not internalization. An earlier untagged R pass that does not
  persist at the fixed late read or breaks invariants is not a durable gain.
  Improvement limited to R is consistent with scoped transfer; changes to I
  indicate broader spillover or interference, not proof of a mechanism.
  A permanently tagged R control is optional **after** this comparison if
  it would distinguish a usable shared interface from internalization.
  Tag only a prerequisite, never the final R answer, and preserve both
  cue-free evaluation and the original untagged training contrasts.
- A 3–5× advance and substantial savings after withdrawal are competing
  **predictions**, not expected results or gates. Compare applied targets,
  update counts, actual backend time and end-to-end cost to equal sustained
  unassisted quality. Report preparation, cue generation/verification, model
  scoring, any cue-free continuation, and recurring inference assistance
  separately so users can include the appropriate costs. No point speedup
  estimate unless both arms qualify; give bounds only when observed
  acquisition intervals support them. Fixed-rate dropout is not an
  annealing schedule. If a durable benefit repeats, a short identical
  cue-free continuation of each arm from a fixed checkpoint can measure true
  training withdrawal; include all that compute in any savings claim.
- Only a repeated useful result licenses a follow-up on the number of
  independently composable dimensions. Hold the primitives and measurement
  fixed, predeclare how joint coverage and difficulty grow, and compare
  cost-to-gate across at least three feasible levels on paired starts.
  Report normalization by primitive exposure, target count and measured
  compute. A similar ratio across levels supports a scoped constant-factor
  improvement; a changing ratio warrants replication, not an asymptotic
  scaling-law claim.

These comparisons use native exact/grouped evaluation, saved native training
records and [difficulty-adjusted coherence](https://github.com/supernovae/model-lab/pull/890);
no new Model Lab feature is required. [Learning using privileged information](https://jmlr.csail.mit.edu/papers/v16/vapnik15b.html)
and [curriculum learning](https://icml.cc/2009/papers/119.pdf) motivate the
distinction between help during training and behavior after removal. Neither
establishes the proposed compute gain on this neural task.

## Reproduced source-only calibration

With first values `A=[a0,a1]`, final values `B=[b0,b1]` and a visible
query bit `p`, the unique source answer is `B[A[p]]`. The 32 binary worlds
include 8 where both bundles disagree. Flipping only the query must flip the
answer in exactly those 8. Flipping the selected final value changes all
32 answers. Flipping either current unselected value or an irrelevant tag
changes none. In the decisive stratum, even the best rule missing the query,
the first bundle, or the final bundle reaches only **8/16** across the
tag-balanced presentations; the exact source rule gets **16/16**. This is
an oracle check on scoped shortcuts, not a rendered-token, packed-batch,
or neural positive control. It does not prove the eventual data lack every
shortcut. Re-run with the actual domain generator and use the frozen native
panels before launch.

**Reduced-field negative control.** On the eight worlds where both bundles
disagree, `a1=a0 XOR 1` and `b1=b0 XOR 1`, so `p XOR a0 XOR b0`
gets 8/8 bases and 8/8 query-flip pairs without reading either second
entry. It gets 20/32 across all base worlds. On a six-item group per
decisive base (original, query flip, and one selected and one unselected
edit in each bundle), this shortcut gets **2/8** complete groups; the
exact reference gets **8/8**. Score the exact reference and this shortcut
on the same rendered groups at native preflight. Derive each edit from the
original base, and keep it in that base's difficulty stratum and group,
even if the edit itself turns disagreement into agreement. Report per-edit
strata separately rather than dropping those rows from the joint test.

Do not use more all-disagree binary hops as the scaling axis: they collapse
to XOR of the query with each bundle's first entry. Even allowing agreements,
every map of a single Boolean value has form `v0 XOR ((v0 XOR v1) AND q)`,
and its composition with another such map is still one affine bit map.
The replay checks 2,728 inputs over one to five hops; closure gives the
same result at every depth. This does not rule out bounded learning work on
the scoped task. It rules out treating hop count or raw combination count
as evidence of a growing representational requirement. A later scaling test
must define its independently varying structure and audit reduced summaries
against the actual held-out support.

```sh
node <<'JS'
const bits = [0, 1];
function need(ok, why) { if (!ok) throw new Error(why); }
function answer(p, a, b) { return b[a[p]]; }
const counts = {
  worlds: 0, decisive: 0, pointerEffect: 0, selectedFinalEffect: 0,
  unselectedFirstInvariant: 0, unselectedFinalInvariant: 0, tagInvariant: 0,
  bestInDecisive: {}
};
const readouts = {
  pointerOnly: (p, a, b, tag) => [p, tag],
  noUpstreamQuery: (p, a, b, tag) => [...a, ...b, tag],
  noFirstBundle: (p, a, b, tag) => [p, ...b, tag],
  noFinalBundle: (p, a, b, tag) => [p, ...a, tag],
  resolvedRouteWithoutFinalBundle: (p, a, b, tag) => [a[p], tag],
  fullUnassisted: (p, a, b, tag) => [p, ...a, ...b, tag]
};
const hist = Object.fromEntries(Object.keys(readouts).map(name => [name, new Map()]));
const flip = (pair, i) => pair.map((value, index) => value ^ Number(index === i));
for (const p of bits) for (const a0 of bits) for (const a1 of bits)
for (const b0 of bits) for (const b1 of bits) {
  const a = [a0, a1], b = [b0, b1];
  const y = answer(p, a, b);
  const independent = (a0 !== a1 ? a0 ^ p : a0) ? b1 : b0;
  need(y === independent, "reference mismatch");
  const decisive = a0 !== a1 && b0 !== b1;
  need((y !== answer(p ^ 1, a, b)) === decisive, "query effect");
  need(y !== answer(p, a, flip(b, a[p])), "selected final value effect");
  need(y === answer(p, flip(a, p ^ 1), b), "unselected first value spill");
  need(y === answer(p, a, flip(b, a[p] ^ 1)), "unselected final value spill");
  counts.worlds++;
  counts.decisive += Number(decisive);
  counts.pointerEffect += Number(decisive);
  counts.selectedFinalEffect++;
  counts.unselectedFirstInvariant++;
  counts.unselectedFinalInvariant++;
  // Render tag as the last field of this source tuple, which is not an
  // operand. These are source controls, not native prompts.
  const source = row => answer(row[0], row.slice(1, 3), row.slice(3, 5));
  need(source([p, ...a, ...b, 0]) === source([p, ...a, ...b, 1]), "tag spill");
  counts.tagInvariant++;
  if (decisive) for (const tag of bits) for (const [name, read] of Object.entries(readouts)) {
    const k = read(p, a, b, tag).join("");
    const h = hist[name].get(k) ?? [0, 0];
    h[y]++;
    hist[name].set(k, h);
  }
}
for (const [name, table] of Object.entries(hist)) {
  counts.bestInDecisive[name] = [...table.values()].reduce((n, h) => n + Math.max(...h), 0);
}
need(counts.worlds === 32 && counts.decisive === 8, "world balance");
for (const [name, score] of Object.entries(counts.bestInDecisive)) {
  need(score === (name === "fullUnassisted" ? 16 : 8), name + ": unexpected shortcut ceiling");
}
const parity = (p, a, b) => p ^ a[0] ^ b[0];
const audit = {
  bases: 0, strata: {}, decisiveBases: 0, decisiveQueryPairs: 0,
  editedGroups: 0, oracleGroups: 0
};
for (let word = 0; word < 32; word++) {
  const [p, a0, a1, b0, b1] = Array.from({length: 5}, (_, i) => (word >> i) & 1);
  const a = [a0, a1], b = [b0, b1];
  const base = [p, a, b];
  const stratum = a0 === a1 ? "first-agree" : "first-disagree";
  const key = stratum + (b0 === b1 ? "/final-agree" : "/final-disagree");
  const record = audit.strata[key] ?? [0, 0];
  const correct = row => parity(...row) === answer(...row);
  record[0] += Number(correct(base));
  record[1]++;
  audit.strata[key] = record;
  audit.bases += Number(correct(base));
  if (a0 === a1 || b0 === b1) continue;
  const queryEdit = [p ^ 1, a, b];
  const variants = [base, queryEdit,
    [p, flip(a, p), b], [p, flip(a, p ^ 1), b],
    [p, a, flip(b, a[p])], [p, a, flip(b, a[p] ^ 1)]
  ];
  // Labels use the independent affine form; edits are from the base, not
  // cumulative. Do not detach variants that cross to a different stratum.
  const gold = ([q, u, v]) => {
    const next = u[0] ^ ((u[0] ^ u[1]) & q);
    return v[0] ^ ((v[0] ^ v[1]) & next);
  };
  audit.decisiveBases += Number(correct(base));
  audit.decisiveQueryPairs += Number([base, queryEdit].every(correct));
  audit.editedGroups += Number(variants.every(correct));
  audit.oracleGroups += Number(variants.every(row => answer(...row) === gold(row)));
}
need(audit.bases === 20 && audit.decisiveBases === 8 && audit.decisiveQueryPairs === 8,
  "reduced-field parity controls changed");
need(audit.editedGroups === 2 && audit.oracleGroups === 8, "group control changed");
const tables = [[0,0],[0,1],[1,0],[1,1]];
let chainChecks = 0;
function checkChains(chain, depth) {
  if (depth) {
    for (const table of tables) checkChains([...chain, table], depth - 1);
    return;
  }
  let offset = 0, slope = 1;
  for (const [v0, v1] of chain) {
    const m = v0 ^ v1;
    offset = v0 ^ (m & offset);
    slope = m & slope;
  }
  for (const p of bits) {
    const direct = chain.reduce((q, values) => values[q], p);
    need(direct === (offset ^ (slope & p)), "affine composition mismatch");
    chainChecks++;
  }
}
for (let depth = 1; depth <= 5; depth++) checkChains([], depth);
need(chainChecks === 2728, "chain enumeration changed");
counts.reducedFieldParity = audit;
counts.affineChainChecks = chainChecks;
console.log(JSON.stringify(counts));
JS
```
