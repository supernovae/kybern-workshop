# What we learned and what it changed

[Program](README.md) | [Current handoff](STATUS.md) | [Experiment card](EXPERIMENT-CARD.md)

Use this index for conclusions that change a decision. Keep detailed measurements with the recipe. IDs remain stable if a later experiment supersedes a decision.

| ID | Lesson and scope | Evidence | Decision / when to revisit |
| --- | --- | --- | --- |
| MOL-07-L-LOGICAL-SUPPORT | Under matched model, targets and schedule, holding out canonical logic rather than names left both seen-logic controls at 30/30 but reduced held-logic groups to 2/30 and 0/30. Ordinary validation sampled only one-hop rows and missed the gap; task-specific verdict likelihood exposed it. | [Matched logical holdout](../lookup-logical-holdout/README.md) | Close the current assay. Require canonical support checks, scoped probabilities and joint outcomes before promoting any learning lever. |
| MOL-02-L-CUE-DEPENDENCE | At identical two-hop exposure and compute, both permanent-cue runs crossed the unassisted held-out name-pair threshold later, and both used the wrong cue on all opposing items. Twenty-percent missing-cue training preserved unassisted A but did not accelerate R over sham. | [Matched cue comparison](../sparse-canary-qualification/CUE.md) | Require a wrong-cue intervention before claiming reliable use and an acquisition trajectory before claiming acceleration; close this cue recipe without confirmation. |
| MOL-02-L-DOSE-STABILITY | At identical total targets the 8% ordinary mix repeated the same 640 two-hop worlds and passed sooner than either 1% run could demonstrate. A flat-LR 8% run then lost reliability; a matched prefix with late decay retained exact results on all seven scored late saves. | [Native density and retention checks](../sparse-canary-qualification/DENSITY.md) | Use 8% with decay as the scoped positive control, not a universal dose or schedule. Test untagged transfer before recommending a cue. |
| MOL-05-L-COHERENCE | Pooled correctness association can appear under conditional independence. An exact heterogeneous fixture loses its positive excess after stratification; on the saved carry panel, both cue and sham retain association and higher normalized excess need not mean more correct worlds. | [Stratified coherence audit](methodology/structural-coherence/README.md) | Report slot marginals, feasible headroom, difficulty-adjusted null and strict scope separately; do not select a training winner. |
| MOL-05-L-SCOPE | Whole-answer item accuracy does not tell how many counterfactual worlds pass. The retained carry replay reproduced all 320 item rows; 281 exact full sums corresponded to 58/80 complete worlds. | [Native grouped replay](methodology/structural-learning-spectroscopy.md#calibration-and-retained-result) | Keep named group counts alongside item counts. Do not substitute them for the tens-only or scoped intervention predicate. |
| MOL-00-L01 | In the noiseless six-factor calibration, 23 observations are enough only if the declared 23-column design has full rank. Three random draws gave 23, 23 and 22; deliberately fixing one sign gave 16. This is not an observed label saving. | [MOL-00.1](mol-00/results/2026-12-07.md) | Measure the random recovery curve before paying for a special sampler. |
| MOL-00-L02 | More fitted structure does not help independent labels; with a known higher-order law, the additive fit misses structure even when identifiable. Training fit, rank and untouched prediction answer different questions. | [MOL-00.1](mol-00/results/2026-12-07.md) | Keep both negative controls when testing neural acquisition. Revisit only after a predeclared correlated or noisy world changes the assumption. |
| MOL-00-L03 | Both one-update dense CPU Try arms trained and scored, which qualifies the wiring only. | [Native Try receipt summary](mol-00/results/2026-12-07.md#native-cpu-wiring-check) | Reuse native Try for a real neural follow-up; do not promote an architecture from this smoke result. |
| MOL-00-L04 | On one fresh eight-state holdout, uniform recovery rose from 7/16 at 23 labels to 13/16 at 25 and 15/16 at 28. One label-blind design recovered at 23. This is the first tested passing random budget, not a universal rate or a neural result. | [MOL-00.2, readout](mol-00/rank-curve/RESULT.md) | Stop scanning this cube. Carry a uniform control into a tiny neural acquisition test; keep the trainer default unchanged. |
| MOL-00-L05 | Label-blind rank screening recovered in 8/8 streams at the same 23 labels; the first unscreened proposal recovered in 4/8. Greedy has lower analytical noise gain under an independent observation-noise model. | [MOL-00.3](mol-00/rank-screen/RESULT.md) | Close noiseless rank sweeps. Carry screened uniform as the strong control when the basis is known; retain greedy only for a live robustness question. |
| MOL-00-L06 | The first neural assay failed its positive control: exact generation all length-limited, ranking at chance even in reconstructed training contexts. | [MOL-00.4](mol-00/neural-positive/RESULT.md) | Verify targeted supervision before claiming a coverage effect. Do not scale this assay on loss alone. |
| MOL-00-L07 | Verified matched supervision did not qualify the binary-copy learner; intact copy rows and explicit answer loss still scored at chance. | [MOL-00.5](mol-00/answer-supervision/RESULT.md) | Close this assay and use an already learnable neural fixture. |
| MOL-00-L08 | A perfect holdout fit can still get unsupported predictions right: two legal rules agree at every observed mask and disagree at three test masks. A decisive observation, but not a sham, resolves the disagreement. | [Exact witnesses](mol-00/rank-curve/IDENTIFIABILITY.md) | Test selective prediction and acquisition on the queries themselves, not full-rule recovery alone. |
| MOL-00-L09 | One specified query needs exactly 3 additive or 7 pairwise observations on the declared noiseless cube, fewer than full-rule recovery. The query-specific plans do not imply shared data savings, and omitted interactions invalidate the certificate. | [Exact query coverage](mol-00/query-coverage/RESULT.md) | Close noiseless cube sweeps; test useful evidence contrasts on a learned fixture. |
| MOL-00-L10 | A prompt legend by itself dropped complete-fact accuracy from 14/24 to 2/24 and 3/24 in the retained lookup checkpoints. | [List evidence contrast](mol-00/list-evidence/RESULT.md) | Test selective answering inside a task the model already knows, not via a new prompt format. |
| MOL-00-L11 | At matched labels, repeating the smallest face always lost to broad coverage under independent noise. A query-directed shell could beat broad coverage, but the pairwise advantage disappeared when repeated reads shared the same fixed label error. | [Noisy evidence](mol-00/noisy-evidence/RESULT.md) | Separate new measurements from repeated training exposures. Close cube variants until a real acquisition problem motivates one. |
| MOL-07-L01 | In the retained inequality probe, identifying the requested operands was a bottleneck before composition could be tested. Preserving the trained atomic prompt restored both atomics to 192/192 worlds in seed 43; seed 47 did not qualify standalone. Exact projection plus AND is not learned conjunction. | [Predicate reuse and format control](mol-07/predicate-reuse/README.md#keep-the-trained-atomic-prompt-format) | Qualify single decisions and in-context operand selection before attributing failures to composition. Use a fresh capacity-trained control for confirmation. |
| MOL-08-L01 | In a learned lookup, hiding the queried value rather than a neighbor reduced confidence, even with both candidate strings present elsewhere. The frozen margin policy missed the harder rejection gate in one seed. | [Lookup selectivity](mol-08/lookup-selectivity/README.md) | Keep as a positive control. Use exact binding where available; do not ship a generic confidence cutoff or train another lookup variant by default. |
| MOL-08-L02 | Both fresh starts used a reliable visible choice cue on novel candidate pairs, reaching 64/64 strict quads by update 1,024. At 512, they differed (61/64 and 26/64). The four-way check includes an irrelevant edit. | [Reliable-hint qualification](methodology/rare-evidence-positive-result.md) | Use as a positive control. Keep cue use separate from retention of a rare relationship or justified abstention. |
| MOL-08-L03 | Stable key training passed 64/64 groups in trained contexts but 0/64 on the frozen transfer panel. A one-token change to the unselected value broke all 226 and 218 cases that passed the original and same-class control in the two starts. | [Stable key and irrelevant neighbor](../lookup-stable-key/RESULT.md) | Audit component-level correlations even when held-out pairs are disjoint. Remove the suffix relationship under matched exposure before testing rarer facts. |
| MOL-08-L04 | Balanced pairings at the same exposure changed strict transfer 68→256/256 in one start and 53→76/256 in another. The weaker checkpoint often generated the correct first component and the wrong full label. | [Matched balanced pairs](../lookup-stable-key/BALANCED-RESULT.md) | Keep both trajectories as controls, score complete binding, and stop the palette sweep without treating the one-seed rescue as general. |
| MOL-08-L05 | Preserve both levels of acquisition. One start gives a scoped behavioral positive; another exposes the gap between selecting a first component and binding a complete answer. Each has a same-start structured control. | [Four reference trajectories](../lookup-stable-key/REFERENCE-SPECIMENS.md) | Compare matched checkpoints and interventions without retraining or assuming that the positive case reveals an internal mechanism. |
| MOL-08-L06 | A visible-copy rule lifted balanced 281 from 68 to 220/224 strict groups when the first component identified one label. On randomized shared-prefix groups it stayed at zero with just two visible choices under teacher forcing, while 283 was perfect. | [Frozen readout](../lookup-stable-key/BINDING-READOUT.md) | Use deterministic reconstruction when the key uniquely identifies a value. Test whether intermediate states carry the missing selection signal before blaming only the last layer or proposing a memory design. |
| MOL-08-L07 | Balanced 283 passed all 61 new shared-prefix contexts, but a family-held-out shuffle fit still passed 862/976 paired decisions. The split removes the held foil from conditional fit support; a source-only counterexample passed every shuffle. | [Suffix readout calibration](../lookup-stable-key/SUFFIX-READOUT.md) | Preserve the behavioral positive. Retire this shuffle as a neutral control; no inference about seed 281 before a paired contrast qualifies. |
| MOL-08-L08 | Paired native scores moved toward the right joint answer on 457/488 crosses in balanced 281, but all four native choices were correct on only 40/488. Balanced 283 passed both in 488/488. An exact signed fixture, separately, still got perfect shuffled fits. | [Paired native margin check](../lookup-stable-key/PAIRED-NATIVE-READOUT.md) | Track evidence response separately from correct decisions along matched checkpoints. Do not infer hidden binding from the failed fitted controls. |
| MOL-08-L09 | In the same held panel, balanced 283 passed both gates by 512 updates; balanced 281 passed the score-direction gate only after 1,024 and did not pass the four-choice gate. At 1,024 its direction was correct on 350/488 crosses and its four decisions on 0/488. | [Matched-exposure native replay](../lookup-stable-key/PAIRED-NATIVE-READOUT.md#at-matched-exposure-the-two-starts-learned-at-different-rates) | Diagnose which per-order margins fail before interpreting direction as reliable binding. Two selected starts do not estimate how often this happens. |
| MOL-08-L10 | At balanced 281's endpoint, 200 of 457 positive crosses moved correctly in just one choice order; 217 of the 257 moving correctly in both still failed to beat a preference in at least one order. | [Per-order native margin decomposition](../lookup-stable-key/PAIRED-NATIVE-READOUT.md#a-cue-can-move-both-orders-in-the-right-direction-and-still-lose) | Track per-order margins and joint correct decisions. Close the diagnostic panel before testing any new training intervention. |
| MOL-08-L11 | A supplied row pointer gave 64/64 strict receipt conflicts at 49,152 targets versus 0/64 with a matched irrelevant cue in the same start. Holding the ID fixed and changing the pointer flipped 2,048/2,048 conflict answers at the endpoint. | [Explicit receipt pointer](../receipt-pointer/README.md) | Treat row selection and ID matching as separate skills. Resolve typed IDs exactly; if testing neural ID matching, keep the qualified pointer assay as a separate control. |
| MOL-08-L12 | Two single-token placements, a compound baseline, and a query-first variant all got 0/64 strict receipt conflicts at every save. The three ID arms also got 0/16 familiar conflicts. | [Receipt-ID comparison](../receipt-ids/README.md) | Close this direct-ID recipe, keep the supplied-pointer positive, and move coverage testing to a learned assay. No universal tokenization or capacity claim. |
| MOL-02-L01 | In the receipt-pointer task, replacing all agreements delayed strict conflict success from 64 to 512 updates and left zero strict agreements. Keeping all examples with 75% conflict exposure retained both scopes but did not cross the gate earlier in either seed. | [Allocation and exact exposure clocks](../receipt-pointer-allocation/README.md) | Retain ordinary sampling for this assay; distinguish repeated decisive encounters from new information and skip a fraction sweep. |
| MOL-04-L01 | At the same data and optimizer recipe, a 1.20M width-128 core acquired supplied-pointer following in both starts. Both widths passed the frozen pointer swap. The narrower core's passing checkpoints were later than the 4.52M reference. | [Receipt-pointer width](../receipt-pointer-width/README.md) | Keep both reference regimes. Compare one depth/width allocation with nearly equal total parameters; do not infer a universal size floor or a speedup. |
| MOL-04-L02 | At a 0.38% parameter difference, a two-layer, width-192 candidate tied the five-layer control at step 128 in one seed and moved 256→128 in the other. Both cleared the same frozen pointer swap. | [Receipt-pointer shape](../receipt-pointer-shape/README.md) | Keep the compact shape as an assay baseline. No universal depth claim or further shape sweep justified. |
| MOL-08-L13 | With the requested ID masked, the trained model in two seeds answered every supplied-selector case and no-selector agreement, and skipped only no-selector conflicts. All four scopes were 64/64 by the first scored save. | [Receipt-pointer selectivity](../receipt-pointer-selectivity/README.md) | Keep the evidence boundary explicit. Test short-circuit conjunction next; do not infer open-world confidence or unmarked ID binding. |
| MOL-07-L02 | With separately correct operands, direct conjunction still falsely skipped a known failure with an unknown second branch. Exact combination of saved operands repaired the qualified-snapshot errors. Extra targeted repeats did not improve the matched stability gate. | [Two-bundle composition](../receipt-pointer-composition/README.md) | Keep deterministic typed composition as a reference and do not sweep these weights. Distinguish new direct operator training from external reuse. |

## Learning paths and readout limits

- **Visible-choice ranking can fix expression while leaving selection wrong.**
  On the separate B70 ordinary control, all 187 out-of-list answers
  ranked correctly, but the same 64 wrong visible answers stayed wrong.
  The 224/256 strict groups missed the 232/256 bar.
  Preserve order and family slices before promoting a decoder fix.
  [Same-panel diagnostic](methodology/ordinary-default-reserved.md#frozen-two-choice-follow-up).

- **Lookup crossover (pilot).** At equal corpus and endpoint budget, the
  same order switch moved fresh novel strict scores 64→8/64 for one
  initialization and 37→64/64 for another. Familiar scores were near
  ceiling. These were fresh prompts on the same four trained models,
  not independent trajectory evidence.
  [Pilot](../lookup-learning-order/RESULT.md) ·
  [Crossed confirmation](../lookup-order-confirmation/README.md).
- **Order sensitivity replicated; sign reversal did not.** New starts
  at equal exposure changed by −1, −41, −38 and +2 strict novel pairs
  out of 64 after the same order switch. The preset threshold needed
  a +7 as well as a −7. An exact same-cell ROCm replay checked repeatability;
  a separate B70 pair gave a much smaller drop than its matched ROCm
  comparison. Start 103's eventual winner also had worse loss and worse
  exact behavior at update 512. Do not choose an early training path
  from a single loss/behavior snapshot or treat devices as exchangeable.
  [Confirmation and replay](../lookup-order-confirmation/RESULT.md).
- **A selected old order contrast replays from public inputs.** For
  start 79, both order-specific final weights and answers exactly match
  the original endpoints, including the 35→64/64 novel gain. Public
  reconstruction and the new save cadence reproduce that old effect;
  this is not evidence about its frequency across unseen starts.
  [Positive anchor](../lookup-order-confirmation/POSITIVE-ANCHOR.md).
- **The same applied schedule swap can reverse across selected starts.**
  The reciprocal ROCm matrix gave +25 and −41 novel exact pairs out of
  64 for order 113→127, while 83→89 helped both starts. Familiar
  performance stayed 64/64. This confirms an interaction on these
  controls, not its frequency across starting weights or its mechanism.
  [Reciprocal test](../lookup-order-confirmation/SCHEDULE-BRIDGE.md).
- **Intact optimizer batches can produce opposite outcomes when moved.**
  With batch membership, within-window exposures, and warmup fixed,
  a shared batch permutation moved novel pairs by +37 and −63 at the
  two selected starts, with familiar controls at 64/64. Reference
  repacking preserved byte-for-byte checkpoints. The intervention
  still allowed batch-specific learning-rate placement to change;
  no optimizer-state mechanism has yet been identified.
  [Chronology test](../lookup-order-confirmation/CHRONOLOGY-RESULT.md).
- **Position-dependent learning rates are not necessary for chronology.**
  At the same start and with the same two batch streams, the permutation
  changed novel exact pairs by +37 under cosine decay, but −31 with a
  flat rate after warmup. Flat-rate familiar scores were 64/64 and
  63/64. Do not promote either batch order as a universal curriculum;
  next test whether switching order late in training can recover the
  held-out behavior.
  [Flat-rate control](../lookup-order-confirmation/FLAT-LR-RESULT.md).
- **The halfway switch did not rescue the weaker lookup path.**
  At the same start and flat rate, changing only the second-half
  chronology produced 61/64 versus the 64/64 reference-start control
  and 30/64 versus the 33/64 reordered-start control. Midpoint
  weights, optimizer state and receipts matched the proper controls.
  Test whether an early readout can pick an order on untouched
  starts rather than relying on this late switch.
  [Midpoint comparison](../lookup-order-confirmation/MIDPOINT-RESULT.md).
- **An early, simpler baseline beat the full-answer margin.** Across
  four new starts with the same two flat-rate batch streams, novel
  effects were +39, −4, −49 and −7 out of 64. Lower weight movement
  from update 512 to 1,024 missed zero better-endpoint pairs across
  the three informative starts, versus seven for the exhaustive margin
  and 88 for ordinary loss. The margin failed its gate. The weight
  signal is a candidate to verify on unseen schedules, not a mechanism
  or a compute-efficiency claim.
  [Early-choice result](../lookup-order-confirmation/EARLY-CHOICE-RESULT.md).
- **Early weight movement broke on an independent shuffle.** All four
  paired contrasts qualified and both exact panels agreed on the
  winner for each start. Lower displacement selected three wrong
  winners on each panel and lost 63 novel pairs versus 30/35 for
  always using the reference. The cheaper predictor failed; the
  chronology effect itself survived. Close the norm-selection branch
  rather than fitting a new proxy to these endpoints.
  [Confirmation](../lookup-order-confirmation/DISPLACEMENT-RESULT.md).
- **Batch grouping changed acquisition on a matched corpus.** The
  grouped arm remained ahead after 2,224 identical updates. Two
  qualified pairs improved +30/+36 novel on the primary panel and
  +23/+38 on a fresh-value panel. The remaining interleaved arm failed
  familiar lookup, so the frozen recipe-advancement gate did not pass.
  Keep the qualified transfer evidence; merely regrouping a fixed
  corpus is not adding observations.
  [Grouping pilot](../lookup-batch-grouping/RESULT.md).
- **Grouping's step-zero gradient effect was not task-specific.**
  The raw means matched the same full-window gradient; the projected
  variability fell more on a sham than on the held-out task in both
  starts. This does not explain the earlier learning difference. The
  source audit also showed the novel offsets were absent, not rare.
  [Diagnostic and source audit](../lookup-batch-grouping/PROJECTION.md).
- **Equal oracle accuracy concealed different evidence.** The rare
  perfect and common weak hint channels both score 56.25% in the
  exact source, but carry 0.125 and 0.01130 bits per row. Native
  packed prefixes reproduce the source oracle. Use proper scores
  and coverage, not pooled accuracy alone; no neural result yet.
  [Calibration](methodology/rare-evidence-calibration.md).
- **Foils distinguish ranking from expression.** On the frozen MOL-02
  seed-47 endpoints, adding familiar values absent from the prompt
  collapsed strict ranking from 93→3/96 (repeat) and 95→0/96
  (second query). The correct answer is usually outranked in the larger
  set, so greedy decoding alone cannot account for the gap.
  [MOL-02](mol-02/reciprocal-query-coverage/README.md#can-the-novel-answer-beat-familiar-completions).

- **An old answer can remain accessible through another route.**
  In the [OR adaptation](../receipt-pointer-or-adaptation/README.md),
  moving the same right-hand evidence into the A interface recovered
  all 224 B errors at the two endpoints; changing only the command
  recovered none. Test access before claiming the model erased or
  preserved an internal representation.

- **Agreement is not evidence of applicability.** In the
  [source precedence replay](../receipt-live-override/README.md),
  removing the assumption of an eligible record broke direct U on
  all agreeing unsupported worlds. A separate eligibility check
  solved that boundary without another weight update.

- **A similar weight move can favor the opposite answer.** In the
  [local batch-order control](../lookup-local-order/README.md),
  fixed-gradient AdamW and native weight differences had cosine
  above 0.90 for both histories, but the fixed-gradient comparison
  predicted the wrong preference direction in one. Neither local
  order improved the original strict-pair score.

- **Canceling candidate preference can expose partial selection.**
  A [fixed position swap](../lookup-stable-key/POSITION-SWAP.md)
  raised balanced 281 from 4 to 26 of 61 complete worlds, compared
  with five for the matched hint control. It missed the gate and adds
  a second model call, so prefer exact source resolution when available.

## Learnability watchlist

Measure the boundary for a specified task, representation, architecture and
training budget. A threshold is conditional, not a minimum imposed by
gradient descent. Keep **measured signal**, **unresolved**, and **ruled out
in this setting** distinct; failed positive controls cannot rule out an axis.

| Dimension | What the evidence currently says | What could change the call |
| --- | --- | --- |
| Minimum width | **Unresolved.** The 29K assay did not qualify. The [identifier-diversity runs](../darkmatter/capability-directed/iterator-state/README.md#identifier-diversity-across-model-sizes) qualify some 4.5M and 9.98M settings but have seed and data effects; a parameter count alone is not a width bracket. | At one exposure schedule and qualified task, vary width with depth fixed; verify with a longer exposure point and a small tuning control before calling a capacity boundary. |
| Minimum depth | **Unresolved.** [Single-operator composition](../darkmatter/capability-directed/iterator-state/README.md#standard-library-composition-emitted-versus-consumed-counts) failed to qualify the value primitives. That is not a depth limit. | Establish both primitives first. Then compare depth or repeated applications with an architecture-matched control on unseen compositions; distinguish physical depth and recurrent passes. |
| Information coverage | **Signal, not an adopted recipe.** In the new 9.98M paired screen, strict novel-value endpoints changed 61→1 and 2→84 of 96 when repeating a prompt was replaced by rearranging irrelevant values. Opposite directions across seeds rule out promotion of this treatment, not informative coverage generally. | Diagnose what each run learned before adding seeds or another data arm. Do not equate new input arrangements with new independent labels. |
| Gradient dynamics | **Mechanism measured; acquisition effect unresolved.** [TinyStories](../tinystories/gradient-routing/README.md) found a different first effective update from the same starting function, but no reliable loss benefit. | Align cue-conditioned gradients and realized updates to behavior just before and after a verified acquisition point; compare against matched shams, not gradient norm alone. |
| Sparse capacity | **Unresolved substitution.** [Phase 3E](../darkmatter/ablations/phase3d-device-engram-reader.md#pkm-can-a-supplied-value-affect-the-answer) separated a working readout control from weak natural memory evidence. Occupancy and fitted payloads do not prove learned recall. | At matched usable quality and budget, check whether increasing memory recovers missing no-context recall in a smaller core without hurting independently qualified composition. |
| Training exposure | **Measured effects, no universal plateau.** Existing checkpoint curves separate fit from transfer: scores can still rise late, and the ordering changes with seed and exposure. | Report applied targets, unique observations, repeats and elapsed time to a sustained target. Extend exposure only where an existing curve and positive control make the extra rung interpretable. |
| Representation rank | **Loss signal in head ablation; behavior link unverified.** [LM head bottleneck](../tinystories/lm-head-bottleneck/README.md) changed head rank and measured loss; even a full-rank factorization changed optimization. | Measure task-conditioned effective rank on paired held-out prompts near acquisition, then perturb matched directions at fixed norm and verify a change in behavior. Treat rank alone as descriptive. |

Cross-domain experiments should start with two representations of the same
oracle and evidence. Only after that comparison can changing the underlying
task identify a different source of difficulty. See the [experiment card](EXPERIMENT-CARD.md#when-measuring-learnability)
for the separate recall, abstraction and composition curves.
