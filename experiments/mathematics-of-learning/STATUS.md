# Current research status

## Current decision: test training-only cue spillover against a qualified control

The [matched density and retention tests](../sparse-canary-qualification/DENSITY.md)
qualify the 8% related / 1% independent ordinary mix with a late
cooldown. At identical total targets, both 8% starts learned related
lookup by the 768 check; 1% did not qualify. Flat LR did not retain the
capability on one start. The matched cooldown preserved 120/120 at
each of seven late reads, both starts. Independent copy has an
observed acquisition interval in both, with a known seed-619 midrun dip.

Next, compare permanently informative and roughly 20% missing A cues
against the exact sham bytes, paired by initialization, with unchanged
R and I streams and no change to the schedule. Audit the packed cue
slot first. Measure unassisted R, independent I and unassisted A
separately. Keep confirmation untouched until development adjudication.
Do not infer mechanism from this qualification or tune density/schedule
by looking at confirmation.

## Prior decisions: separate partial selection from reliable binding

The [native addition qualification](../arithmetic-addition-carry/README.md)
reached 493/512 exact operand pairs in its strongest paired endpoint, but
no start cleared every carry stratum for two consecutive saves. Ordinary
and least-significant-first output had different winners by start, and
most remaining misses are sized like a single decimal carry. Do not
promote the readout format or revive the unqualified grouping test. The [matched carry-bit comparison](../arithmetic-addition-carry/CARRY-BIT.md)
is complete. Both endpoints used the cue directionally, but neither
start showed an earlier sustained qualification over sham. Keep the
independent source check; do not promote the training contrast.

The [matched layout coverage screen and B70 repeat](../cue-layout-coverage/README.md#b70-repeat-and-untaught-field-order)
both learned the second taught order (0/64 to 63/64 on ROCm, and
0/64 to 61/64 on B70). The B70 repeat dropped the original order
from 64 to 57/64 at the endpoint, missing its gate, and an untaught
third order from 32 to 0/64. Do not promote mixed layouts as a default
or use this cue assay to qualify rare-exception training. For a typed
interface, [the source audit](../cue-layout-coverage/README.md#source-audit-normalize-field-names-preserve-choice-order)
normalized all 3,072 variants to identical scored inputs. Normalize
field order while preserving ordered values. Test serving integration
only if using this adapter in a real interface.

The [batch-grouping pilot](../lookup-batch-grouping/RESULT.md) found
earlier and lasting learning on the selected assay. On the two starts
where both arms qualified, grouping raised novel accuracy by +30/+36
on the primary panel and +23/+38 on the secondary. At start 79 the
interleaved arm failed familiar lookup. The recipe is not promoted.

The [frozen-weight diagnostic](../lookup-batch-grouping/PROJECTION.md)
verified equal window means. Variability along the lookup direction
did not fall more than matched sham directions at step zero.
Do not turn this into an AdamW mechanism or run another schedule,
optimizer or norm sweep on this evidence. Retain the demonstrated
chronology and grouping effects separately.

The [rare-evidence source](methodology/rare-evidence-calibration.md)
passed the exact oracle and native packing checks. Its
[reliable-hint positive](methodology/rare-evidence-positive-result.md)
passed in both ROCm starts: 64/64 strict quads by update 1,024 and again
at 1,536. This qualifies visible cue use. Keep these endpoints as
controls; neither their success nor the source oracle measures a
rare relationship stored in weights.

The [stable-key control](../lookup-stable-key/RESULT.md) did not qualify
for a rarity experiment. Both stable starts got 0/64 strict groups on
the frozen novel test. The same weights fit training prompts and partly
transferred when training and validation shared a suffix relation. In a
paired diagnostic, changing the unselected candidate's suffix broke
all 226/226 and 218/218 cases that passed the original and same-class
one-token edit. The correct answer did not change.

The [balanced-pair comparison](../lookup-stable-key/BALANCED-RESULT.md)
kept model and token budget fixed. Seed 283 went from 68/256 to 256/256
strict groups; seed 281 went from 53/256 to 76/256. For seed 281,
449 of 467 out-of-list answers started with the correct first
component. The recipe missed the two-start gate. Keep the successful
checkpoint and the partial success as known-world diagnostics; do not
run another palette or rarity sweep.

The [frozen output readout](../lookup-stable-key/BINDING-READOUT.md)
restored balanced 281 from 68 to 220/224 different-prefix groups by
copying the unique visible match. Both randomized orientations still
gave 0/24 reciprocal tag pairs on shared prefixes under two-choice
teacher forcing. Balanced 283 got 24/24 each. Strong prefix selection
sometimes suffices for an interface; it does not imply a reliable
complete association in the model output.

The [suffix readout calibration](../lookup-stable-key/SUFFIX-READOUT.md)
confirmed balanced 283 on 61 new same-prefix contexts. The linear
readout passed 976/976 paired decisions, but the strongest shuffled
fit got 862/976 and missed the required null separation. A
family-held-out support counterexample explains why the shuffle can
work even with its labels flipped. We did not evaluate 281 or change
the gate. The behavioral result is valid; the internal contrast is
unqualified.

The [signed fixture and native margin check](../lookup-stable-key/PAIRED-NATIVE-READOUT.md)
rejected another fitted null before using neural states: a perfect
signed source fixture could not beat four perfect shuffles. A
separate no-fit result on the two balanced endpoints shows seed 281
moved its native scores in the correct joint direction in 457/488
crosses while winning all four native decisions in only 40/488.
Seed 283 passed both in 488/488. This is observable response to the
evidence, not proof of a hidden mechanism or corrected output.

The [matched-exposure replay](../lookup-stable-key/PAIRED-NATIVE-READOUT.md#at-matched-exposure-the-two-starts-learned-at-different-rates)
shows both gates already passed at update 512 in seed 283. Seed
281 had 350 correct directions and zero strict crosses at 1,024;
it passed direction only at 1,536. Time resolution is the saved
checkpoint interval and there is no new association fit.

The [per-order margin decomposition](../lookup-stable-key/PAIRED-NATIVE-READOUT.md#a-cue-can-move-both-orders-in-the-right-direction-and-still-lose)
distinguishes two failures at the 281 endpoint. Of 457 crosses with
correct aggregate movement, 200 had it in one order only. Of the
257 correct in both orders, 217 still failed to overturn the score
preference in at least one order. At 1,024, one-order movement
accounted for most aggregate positives. The qualified 283 checkpoint
moved correctly and ranked both tags right in both orders throughout.

**Decision:** Close the retained-checkpoint measurement on this panel.
Use strict counterfactual choices and per-order score movements as
separate metrics. A new training comparison needs untouched worlds
and a learnable baseline. Separate answer-changing coverage from
extra surface wordings at matched exposure, with predeclared
controls. Do not tune a correction on the diagnostic panel, infer
a hidden mechanism, or add memory on this evidence. A rare-exception
study still requires a separately qualified ordinary-default control.

The separate [B70 ordinary-default control](methodology/ordinary-default-reserved.md#frozen-two-choice-follow-up)
missed its gate (134/256 free generation; 224/256 two-choice ranking on
the same panel). Ranking fixed all 187 out-of-list completions and left
64 wrong visible selections, all in one shared-prefix suffix family
and one display order. Close the output-constraint rescue on this
endpoint. Do not start rare-exception training or tune on this panel.

**Spillover remains unmeasured.** A [read-only check of the saved pointer receipts](methodology/learning-spillover/README.md) confirms agreement at ceiling in all nine cells, not matched learning of a second skill. The first useful next contrast is informative versus sham help on A with byte-identical independent B at the same optimizer positions. No intervention or training scheduled.

## Earlier lookup and predicate results

- **MOL-08 lookup diagnostic complete.** [Frozen-checkpoint result](mol-08/lookup-selectivity/README.md): the same-length decisive and sham edits leave the known task intact. Simple confidence gating passed first, but missed the two-seed bar after both candidate answers were visible as distractors. The exact parser was perfect on the scoped task. This measures a usable signal, not native refusal.
- **Prune:** No training for another abstention-marker variant, generic score threshold, or Model Lab feature is justified by this result. Keep the lookup as a positive control and move on rather than searching for a favorable threshold.
- **Existing transfer candidates screened:** The A2 width pilot got 0/3 strict evidence pairs. In a no-forward receipt audit, Waymark v2 Stage 2a selected checkpoint `step_00001164_gen_000005` got 163/320 single judgments, 8/160 strict pairs, and 0/160 pairs correct across option orders on the counterfactual development panel; OOD retrieval balanced accuracy was 50%. The earlier rotated and pair-trained endpoints got 159/320 and 160/320 respectively on the 320-item panel. Do not count calibrated confidence or raw retrieval accuracy as task qualification. Stage 2a summary SHA-256: `cc55d98330c57cc98c14457970e3271b8d1949dc7c15131c62c9ad4129f08818`. A new evidence-transfer test needs a checkpoint that first passes intact, family-held-out comparisons; none of these receipts clears it.
- **MOL-01/02 B70 screen complete:** [Acquisition trajectories](mol-01/lookup-acquisition/README.md). Matched distractor variation moved novel-value strict generation in opposite directions, 61→1 and 2→84 of 96 at the terminal budget. Do not promote this data treatment. With two candidate continuations, relative ranking was already 90/96 and 91/96 for seed 47 by 98,304 targets, when neither arm emitted a correct strict pair. At the terminal checkpoint, both arms got 90/96 for seed 43 and 94/96 for seed 47. The two-choice assay tests a different ability from open generation; it is not proof of fully learned lookup.
- **Early four-way scoring complete.** At 98,304 targets, seed 47 ranked 86/96 and 91/96 strict pairs correctly across all four visible values with 0/96 free-emission pairs; seed 43 got 14/96 and 23/96 constrained. At 196,608 targets the corresponding four-way counts were 91/96, 94/96, 44/96 and 69/96. The early separation is real for seed 47, not just a two-choice artifact or a universal acquisition threshold.
- **Surface check complete:** On the same frozen repeat endpoints and token-matched prompts, tuple syntax retained 79/96 and 77/96 strict pairs. Against comma-list controls, the losses were 5/96 and 16/96, so the preset large two-seed penalty did not replicate. Keep the readout distinction; skip more delimiter sweeps.
- **Predicate reuse diagnosis complete:** [MOL-07 truth table](mol-07/predicate-reuse/README.md). Seed 43's 144/192 direct joint was always-zero, and seed 47 missed standalone qualification. Preserving the trained atomic suffix while both pairs were visible recovered both atoms on 192/192 worlds for seed 43 (114/192 for seed 47). This identifies a prompt/operand-selection problem before composition can be isolated; skip depth and scale sweeps off this result.
- **Earlier proposed transfer check:** Can we qualify two independent transfer constraints under one stable prompt format? The [published Microlab fixture](../../examples/relational-knowledge-microlab/counterfactuals/README.md) replayed all 24 oracle worlds through native CPU tools (audit SHA-256 `cf9c8d6938e2bb008af17d3873bc58ad2b0b811ace7ed1d358d1b3ea4cc87027`). Use the simulator and isolated single-boundary development cases to choose and preflight a learnable model, then reserve a matched pair-of-constraints evaluation with each primitive also scored in the identical context. The public counterfactual development suite is historical; freeze new untouched families before model selection. No repeat of missing capacity checkpoints or an architecture/depth claim until those controls qualify.
- **Independent transfer qualification complete:** [MOL-07 transfer boundaries](mol-07/transfer-boundaries/README.md). At 131,072 applied targets only 4/13 full matched grids passed, below 11/13; four of eight primitive/cell counts missed 90%. A public Model Lab CPU replay matched 1,904 endpoint ranking credits. Joint scoring was skipped.
- **Operand-marking comparison complete:** [MOL-07 marked operands](mol-07/transfer-boundaries/operand-marking/README.md). Matched exposure and initialization, one seed: 1/13 to 8/13 full grids and 5/21 to 17/21 equal-sum contrasts. The untagged reference scored 4/13 and 8/21. The marked arm still missed the gate on one balanced cell and the full grids. No joint score or scale change.
- **Crossed endpoint result:** On the marked checkpoint, replacing valid tags with the length-matched neutral tags returned to 1/13 grids and 5/21 equal-sum contrasts; the same checkpoint on valid tags did 8/13 and 17/21. This is inference-time tag reliance under conflicting cues, not evidence that removing tags is equivalent.
- **Close the transfer-tag branch:** At matched budget, [half-tag training](mol-07/transfer-boundaries/operand-marking/README.md#can-tags-help-only-during-training) scored 0/13 grids and 4/21 equal-sum contrasts on neutral tags, versus 1/13 and 5/21 for the neutral-trained control. The earlier valid-tag advantage was not robust to conflicting tags and did not carry into this mixture. Do not tune tag fraction or scale this assay without a new mechanism and qualified positive control.
- **Iterator ranking replay complete:** [Frozen Python endpoints](mol-07/iterator-ranking/README.md) did not improve over exact emission when ranking every visible value plus exhaustion. The non-exhausted islice scores were 10-22/115 and takewhile 67-78/126. Do not interpret the failed single-call controls as a composition ceiling or retune these retained models.
- **Reciprocal query coverage complete:** [MOL-02 trajectory](mol-02/reciprocal-query-coverage/README.md). Replacing the second duplicate with a different question did not accelerate acquisition across seeds. Terminal novel free emission declined 61 to 5 and 2 to 0 /96; four-choice rank moved 89 to 73 and 93 to 95. Both arms use the stricter development split, minus 13 familiar world groups whose value multiset was encountered in training. Skip query-dose and size sweeps.
- **Prefix-foil replay complete:** [MOL-02 expanded candidate result](mol-02/reciprocal-query-coverage/README.md#can-the-novel-answer-beat-familiar-completions). On seed 47, adding familiar out-of-list values reduced repeat from 93/96 to 3/96 and second-query from 95/96 to 0/96. Four-way scoring is evidence of relative discrimination on the displayed set, not unrestricted name production. Do not run another query-density, label-diversity, or width sweep to chase this assay.
- **Follow-up to the training and scoring boundary:** [Portable value-binding calibration](mol-07/value-binding/README.md) separates exact typed binding, free emission, and candidate ranking. The public CPU rebuild verified the fixture; its training smoke was not evidence of learned transfer.
- **Deferred:** Preserve the PKM native-write and reader receipts without launching further PKM runs while neural acquisition is the active priority.
- **DarkMatter application:** Prefer exact binding where state is typed. Do not substitute a confidence threshold for verified run state or infer that a lower loss conferred evidence sensitivity.

## Closed calibration and assay history

- **Closed calibration branch (T1/T4/T5):** The cube distinguishes full-rule identification, one-query evidence, and noise-sensitive acquisition. This does not establish a neural data-efficiency gain.
- **Evidence:** [MOL-00.1](mol-00/results/2026-12-07.md) qualified the analytical instrument. [MOL-00.2](mol-00/rank-curve/RESULT.md) separated correct predictions from coefficient identification. [MOL-00.3](mol-00/rank-screen/RESULT.md) got 8/8 full-rank recoveries with rank-screened uniform at 23 labels vs. 4/8 first draws. [MOL-00.4](mol-00/neural-positive/RESULT.md) failed the neural positive control even under forced-choice digit scoring.
- **Resolved / pruned:** Stop noiseless rank and intermediate-budget sweeps; no bespoke greedy sampler for this setting. Greedy's conditional noise advantage stays a separate lead. Combine the first MOL-01/02 acquisition checks; defer model-shape, memory, retention and cross-family variants until the assay is interpretable.
- **Competing explanations:** Both held at chance in exact packed contexts as well as isolated prompts. This weakens a prompt-only or stopping-only explanation; the subsequent matched supervision test did not qualify the assay. Noise, misspecification and unknown bases remain distinct.
- **New evidence:** [Exact paired worlds](mol-00/rank-curve/IDENTIFIABILITY.md) show why perfect scores can hide missing evidence. One decisive observation resolves three ambiguities; a matched sham does not. [MOL-00.5](mol-00/answer-supervision/RESULT.md) verified shared context and answer targets, but neither full-token nor masked copy learned at this budget. Close this neural assay without calling it a negative result on sampling.
- **Query-specific bound:** [MOL-00.6](mol-00/query-coverage/RESULT.md) proves 3 observations are necessary and sufficient for one unseen additive query, 7 for pair interactions, under the declared noiseless basis with all other inputs available. The face plan does not reduce a common held-out panel to that budget; an unmodeled interaction breaks its guarantee.
- **Retained checkpoint check:** [List evidence](mol-00/list-evidence/RESULT.md) failed qualification at both seeds. Plain lookup got 14/24 each, and identical complete facts with an abstention legend got 2/24 and 3/24. Do not use the missing-case counts to infer evidence sensitivity.
- **Noisy evidence:** [MOL-00.7](mol-00/noisy-evidence/RESULT.md) finds broad coverage beats repeatedly measuring the smallest identifiable face at all matched budgets. Query-directed allocation cuts pairwise variance at 24 independent measurements, but ties broad coverage with fixed label errors. Stop the cube branch; no additional scaling or neural rerun warranted.
- **Reopen when:** A concrete data-acquisition task has a defined query, measurement costs, and a justified noise model. A separate learned evidence probe requires an established insufficient-evidence response vocabulary and an unchanged positive control. The retained yes/no reserve checkpoint does not qualify it.
- **Resources / blockers:** Local CPU and GPU are available for the research program. Use the smallest scientifically informative design, not the smallest possible model. Use B70s when they shorten acquisition experiments, and CPU for exact audits or comparable cheap forwards. No paid compute or new infrastructure. This failed assay does not block mathematical work.
- **DarkMatter:** No architecture, corpus-policy or scale-up recommendation from calibration.


## Reproduction debt

- Historical capacity endpoint weights were not recovered. The inequality
  replay is a distinct diagnostic; do not represent it as capacity
  replication.
- The historical lookup acquisition receipts and exact evals permit
  replay with matching checkpoints. The public tree does not reproduce
  the original training materialization (generator inputs, tokenizer fit
  input, and exact permutation/packing stream). Keep this limitation on
  claims from the historical runs; do not search further as a substitute
  for a new qualification run.
- A subsequent confirmatory study must regenerate its training and
  validation inputs from pinned public inputs and commands, record native
  control configs and seeds, and verify an independently rebuilt run's
  receipt and held-out eval. Publish that work separately from this PR.

## Current open questions

See the [decision matrix](OPEN-QUESTIONS.md). The [unmarked checkpoint
pilot](../receipt-binding/README.md) had no strict passes on conflict;
the [explicit receipt pointer](../receipt-pointer/README.md) restored
64/64 complete groups by 49,152 targets while the matched sham got 0/64.
Flipping the pointer with the ID fixed flipped all 2,048 conflict
answers toward the marked receipt. This qualifies pointer following
in one start, not unmarked ID selection.

**Close this branch at the tested budget.** The [receipt-ID comparison](../receipt-ids/README.md)
matched all settings, the source worlds and supervision while changing a
compound ID to one informative token in either slot. All three arms got
0/64 strict held conflicts and 0/16 familiar conflicts. The separate
query-first check also got 0/64. Neither shortening the informative
field nor moving the query before the receipts rescued this 4.52M assay.
Use an exact join for typed receipts. Keep unsupported-answer testing
gated on a task with genuinely learned complete-evidence behavior.

**Close the tested allocation contrast.** In the [pointer allocation
study](../receipt-pointer-allocation/README.md), training only on
disagreements was slower and lost agreement, including under a
second clock counting actual decisive encounters. Keeping every
example and weighting disagreements from 50% to 75% preserved both
scopes but did not cross the acquisition gate earlier in either of
two starts. One intermediate advantage was real but resolved before
the next passing save. Do not start a fraction sweep on this result.

**Width control qualified at both sizes.** The [width contrast](../receipt-pointer-width/README.md)
kept the same task and optimizer recipe. The 1.20M core cleared both
scopes and followed the flipped pointer in both seeds, but its first
passing saves were later than at 4.52M (128 versus 64 and 256 versus
128 on the fixed grid). Parameter savings did not automatically
reduce observed training time to the pass. Do not treat 4.52M as a
requirement or infer a general minimum from this experiment.

**Close the tested shape contrast.** The [two-layer, width-192
candidate](../receipt-pointer-shape/README.md) has 0.38% fewer
parameters than the qualified five-layer, width-128 core. It tied
the first observed strict pass in one seed and reached it at 128
instead of 256 updates in the other, with both shapes passing the
frozen pointer flip and retaining agreement. Keep it as a compact
assay baseline: this is a two-seed shape comparison, not a general
depth effect. Do not run an additional size or shape sweep here.

**Selective answering qualified with known evidence boundaries.**
The [receipt-pointer selectivity experiment](../receipt-pointer-selectivity/README.md)
hid the requested ID in every case. Both seeds correctly answered all
known-selector and no-selector agreement groups, and skipped all
genuinely ambiguous no-selector conflicts (64/64 in each condition,
at every scored save). This is a trained rule in a controlled setting,
not unmarked ID recovery or general confidence calibration.

**Conjunction and targeted weighting are complete.** In the
[two-bundle assay](../receipt-pointer-composition/README.md), both
same-context primitive probes passed before a direct conjunction
was reliably correct on short-circuit failures. Exact AND of the two
saved operand answers repaired all scoped errors at qualified saves.
In one matched support-preserving weighting check, both ordinary
and weighted arms qualified by cutoff in both starts. Targeting
short-circuit repeats did not improve the decisive gate: one seed
was worse at the intermediate checkpoint. No further weighting or
size sweep on this evidence.

**Close direct OR adaptation at the tested budget.** The
[OR study](../receipt-pointer-or-adaptation/README.md) missed the joint
gate in both starts. One child cleared all four new scopes, the other
two, and both lost the old B scope. Moving the same right-hand evidence
into the A interface recovered all 224 B misses without changing
weights; the marker-only sham recovered none. Retain the successful
frozen exact OR reference. Do not sweep this truth table again.

**Close the typed precedence control (MOL-06/08).** The
[stored and current evidence replay](../receipt-live-override/README.md)
qualified exact precedence and the frozen readout on 64 fresh
receipt pairs in both starts. When both records were ineligible,
the old U marker failed every world where those records agreed.
A typed no-evidence guard handled that boundary without training.
This is a system control, not learned resolution of which source
applies.

**Close the current real receipt candidate (MOL-06/10/12).** The
[published DarkMatter records](../darkmatter/resident-first/README.md#first-matched-quality-screen-narrow-overtook-wide-on-the-short-loss-panel)
separate wall time, matched targets, and two validation panels.
At the same target count, 577.61 versus 494.37 seconds gives
14.41% less time or 16.84% more targets per second. Those numbers
are computable directly; they do not establish better coding.
Each checkpoint got 0/3 repairs and no full evidence pair.
The pack-wide [loss follow-up](../darkmatter/resident-first/FULL-VALIDATION.md)
did not measure capability. Keep deterministic metric lookup and
reject the stronger claim; this source does not qualify a training test.

**Found a local chronology effect (MOL-05/09), not an order recipe.**
The [native A→B/B→A control](../lookup-local-order/README.md)
changed mean preference above exact-repeat noise in two histories
of one start, without an exact-pair gain over the parents.
Frozen-gradient AdamW largely aligned with the real weight
difference but predicted the opposite behavioral change in one
history. Do not use this alignment or the local average margin to
pick a training order. This control starts with empty moments.

**Close the position-swap decoder at this gate.** The
[stable-key checkpoint audit](../lookup-stable-key/POSITION-SWAP.md)
found that removing some candidate-identity preference improved
balanced 281 from 4/61 to 26/61 complete worlds, versus 5/61 for the
second-call hint control, short of the 31-world threshold. The
positive checkpoint retained 61/61, but it already reached ceiling
at the first nonzero save, and the weaker checkpoint never qualified.
No new independent evidence panel or targeted training intervention
is qualified here.

**Close the arithmetic grouping qualification at this budget.** The
[frozen ordinary baselines](../arithmetic-grouping/README.md) scored 0/88
and 1/88 exact bracket pairs at cutoff, with fewer than 12% exact taught
atomic answers in both. The source and matched token audit passed, but
no neural positive qualified. Keep the useful/sham cue arms unrun. A
revisit needs exact ordinary arithmetic on compatible inputs before
making a claim about grouping or redundant parse features.

**Next gate:** Reopen with a source-grounded task that has a verified,
non-ceiling exact acquisition interval, a directional intervention,
and genuinely fresh controls. Until then no GPU run is queued.
The overall research program and unaddressed questions remain open.

## Structural instrumentation follow-through

[Native whole-answer groups](methodology/structural-learning-spectroscopy.md)
now distinguish individual passes from complete counterfactual worlds in
Model Lab #889. The retained carry endpoint reproduced all 320 item rows:
281 correct full sums, 58/80 fully correct worlds. This is a verified
scorer replay, not a new model qualification and not the tens-only gate.
The next candidate is an independently variable carry interface with a
verified lower-digit invariant. Do not reopen prior cue or grouping runs.

The [stratified coherence audit](methodology/structural-coherence/README.md) re-scored all 32 carry development receipts. Both cue and sham showed clustering of correct answers after the source carry-stratum adjustment; there was no informative nonzero save matched on exposure, individual accuracy, and lower-digit qualification. Keep coherence descriptive and do not reopen the training contrast.
