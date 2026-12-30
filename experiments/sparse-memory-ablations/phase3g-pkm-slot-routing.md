# DarkMatter A2: did learned PKM rows get read? (Phase 3G)

**Decision:** Do not scale the Phase 3F repeat-and-write recipe. Query routing changed substantially between training and evaluation, and forcing recently used slots back into the query did not recover reliable recall. Routing stability is not enough by itself to explain this result.

## Checkpoint and route replay

This reuses the four-B70 A2 endpoint and packed stream from [Phase 3F](https://github.com/supernovae/kybern-workshop/pull/184), with no training. On one B70, the scorer replayed 656 sampled occurrences in their original 4,096-token blocks. It sampled 32 facts per dose at k=1, 4, 16, and 64, at most two occurrences per twenty-update window. Replay used the preceding saved checkpoint (0, 20, 40 or 60); the held-tag development query used step 80. These are reconstructed forward lookups, not step-exact trainer traces or measured gradients. The unchanged observer reproduced the uninstrumented forward output.

For each query the score is the probability mass assigned to slots also selected in each replay, compared within the same layer/loop call and averaged across six calls. Other-fact donors are matched within dose and restricted to the same counts and update windows on each comparison. Percentages below use the resulting matched samples; intervals bootstrap 32 query facts per dose, conditional on this donor bank and seed.

| New exposures | Replays | Same fact | Other fact | Difference, percentage points (95% interval) |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 32 | 38.88% | 38.51% | +0.38 [-0.73, +1.43] |
| 4 | 117 | 37.04% | 37.12% | -0.08 [-0.81, +0.67] |
| 16 | 251 | 37.62% | 37.50% | +0.12 [-0.26, +0.47] |
| 64 | 256 | 37.18% | 37.15% | +0.02 [-0.33, +0.34] |

## Changing context or checkpoint

For the 32 k64 facts (256 occurrences), changing only the snapshot while replaying identical packed tokens retained 48.44% of endpoint routing weight. At the fixed endpoint, changing from packed context to the common evaluation prefix, with the training tag preserved, retained 53.85%. Changing only the tag inside the common prefix retained 94.22%. On a common tag and prefix, changing the fact retained 83.20%. These are separate comparisons, not additive causes. Held-tag queries and packed cues both at step 80 matched 53.79% for the same fact versus 53.27% for another (+0.52 points, interval [-0.54, +1.49]). Pure checkpoint drift does not account for the lack of specificity.

## Would supplying the old route rescue the answer?

For 16 disjoint reciprocal pairs formed within the same 32 facts, the scorer gave each held query the six slot-ID lists from its latest sampled packed occurrence at step 80. A fixed donor permutation supplied a different fact with a nearby sample time. Only first-answer slot IDs changed; query routing weights were retained. A same-ID replay reproduced natural scores. The full comparison was repeated after replacing the value pool with the exact parent table. This is an oracle read intervention; it does not test what would happen if training routes were stabilized from the start.

Every condition got **0/16** strict first-token and full-answer pairs. The learned pool's correct-over-foil margin improved by +0.0059 nats with same-fact versus donor routes for the first token (95% paired interval [-0.0146, +0.0254]); adjustment for the parent pool yielded +0.0098 [-0.0039, +0.0225]. The corresponding whole-answer adjusted difference was +0.0104 [-0.0031, +0.0233]. This panel does not establish native value writing under a correct route. The natural-routing parent and learned value paths both kept their original checkpoint weights on disk.

A smaller next test is whether answer gradients on the same PKM values point in consistent directions across occurrences, compared with other facts. That distinguishes a weak or conflicting value-writing signal from an address-only failure. [Large Memory Layers with Product Keys](https://arxiv.org/abs/1907.05242) and [UltraMemV2](https://arxiv.org/abs/2508.18756) motivate tracking selection and utilization; their aggregate results do not resolve the per-fact write/read question here.

## A native-sized write works in isolation, not across this fact mix

At the fixed endpoint, last-call first-token NLL gradients with respect to the retrieved value vector aligned across occurrences of the same fact (mean cosine 0.938 for two packed occurrences, 0.936 packed versus held prefix), while different facts averaged close to zero. After accounting for sparse routing weights, the corresponding whole-pool cosines were 0.703 and 0.643. The same-fact comparison also shares an answer token. These local endpoint derivatives are a directional check, not evidence about the full training gradient or its accumulation.

A checkpoint-only intervention then computed the negative NLL-gradient direction from **one packed occurrence per fact** and applied it to the value rows that occurrence selected in the last call. The wrong-direction control used a fact with a different answer token, the same destination rows, and matched displacement. Queries retained natural routing. All effects are measured on held-tag development queries; the external holdout remains untouched.

| Intervention | Nominal per-row RMS cap | Correct minus wrong write, first-token margin | Correct write minus untouched |
| --- | ---: | ---: | ---: |
| Apply 32 directions together, 91 distinct rows | 0.000117 (observed pool median) | +0.0010 [-0.0039, +0.0059] | -0.0010 [-0.0068, +0.0049] |
| Apply 32 directions together, 91 distinct rows | 0.00549 (observed pool 99th percentile) | -0.0010 [-0.0088, +0.0078] | -0.0068 [-0.0156, +0.0029] |
| Apply one direction at a time in a fresh copy of the pool | 0.00549 | **+1.0771 [1.0010, 1.1553]** | **+0.5410 [0.5000, 0.5840]** |

Brackets resample the 16 reciprocal cue pairs. The isolated test's two members are separate table interventions, not a simultaneous paired success. At the 99th-percentile cap the isolated correct write produced 24/32 positive first-token margins and 5/32 first-token top-1 predictions, versus 9/32 and 2/32 for the wrong write and 16/32 and 2/32 untouched. No condition yielded an exact top-1 span. The simultaneous arm did not materially worsen the 128-item algorithmic control at the native-sized caps. These interventions start from the same trained checkpoint, write in memory only, and leave the weights on disk untouched.

The two write tests differ in how they combine and normalize row deltas as well as in the number of facts written together. The measured split is cause to test simultaneous load at fixed per-fact write strength, not yet proof that overlapping destinations alone caused it. A follow-up should compare low- and high-overlap groups at the same size, and compare clipped versus summed 32-fact writes, before proposing new training.

## Fixed-strength concurrency and a separate-address control

Each fact kept the contribution used in its isolated write, then we summed contributions for groups of different sizes. The main comparison clipped only the resulting row update back to the same historical 99th-percentile cap. Groups were formed before scoring by minimizing or maximizing weighted training-route overlap within their size.

| Simultaneous facts | Mean first-token margin gain over untouched, low/high overlap |
| ---: | ---: |
| 1 | +0.5410 |
| 2 | +0.3740 / +0.3799 |
| 4 | +0.2764 / +0.2559 |
| 8 | +0.1582 / +0.1523 |
| 16 | +0.0381 / +0.0615 |
| 32 | +0.0039 [-0.0049, +0.0127] |

Without clipping, the 32-fact gain was approximately zero [-0.0146, +0.0146], despite peak row RMS increasing to 0.03138. No group yielded an exact span. The trend tracks simultaneous load in this intervention, not the low-versus-high overlap grouping consistently. Clipping is not sufficient to explain the outcome.

A second positive control kept a single 32-entry side bank, with one private value per exact four-token cue and no answer token in the address. The last native PKM read stayed in place and the additional side-read weight was capped at that of its strongest coalesced native slot. At the 99th-percentile cap, correct versus wrong values improved first-token margin by +0.0273 [0.0215, 0.0342], with 0/16 strict pairs and 0/32 exact spans in every condition. This exact-key intervention is not a learned router or a reproduction of the isolated multi-slot write. It shows cue-addressed direction specificity but does not yet show a useful recall win or qualify a larger run.

## A disjoint item cohort reproduces the gain, and a cue swap explains it

A second random sample of 32 k64 facts excluded every fact in the first routing study. It used the same trained model and repeated the replay and write interventions without changing settings. This tests new items, not a new training seed. The isolated 99th-percentile write improved the first-token margin by **+0.5684 nats** [0.5156, 0.6250] versus untouched and **+1.1377** [1.0322, 1.2490] versus a wrong write. First-token top-1 rose from 1/32 to 6/32; exact spans remained 0/32. The mean first-token margin gain dropped to +0.0020 with 32 simultaneous capped writes, and to zero with their unclipped sum.

For the cue-swap control, we kept the write and the two answer tokens fixed and changed only which fact the prompt asked for. A factual association should favor the write's target more when the prompt asks for its fact. It did not:

| Cohort | Gain for written answer, own cue | Gain for same answer, different cue | Own-minus-different difference, 95% interval |
| --- | ---: | ---: | ---: |
| First 32 facts | +0.5410 | +0.5332 | +0.0078 [-0.0078, +0.0234] |
| Second 32 facts | +0.5684 | +0.5664 | +0.0020 [-0.0195, +0.0234] |

The isolated write reproduced as **answer steering** across distinct items, not as a recovered fact-specific association. That explains why an own-cue-only readout is insufficient and why multiple reciprocal facts can cancel in the aggregate. These results do not establish that shared PKM cannot learn associations, or that each simultaneously written fact was erased. A small follow-up should use cue selectivity as the primary measure and test how much of the steering comes from reads before the cue versus the reads that follow it.

## Where the steering enters

On the second cohort, editing only the token position that predicts the first answer, across all six native lookup calls, reproduced the global table edit: +0.5693 nats with the own cue and +0.5674 with the competing cue. Editing only earlier positions was approximately zero. Editing only the last lookup at that position gave +0.2129 and +0.2158. Restricting all six onset edits to the own cue yielded +0.5693 versus zero, but the cue selection is supplied by the test and does not establish that the model learned it.

Scoring all 32 cues under each single write, the average diagonal gains were +0.5303 and +0.5654 nats across the two cohorts; the summed off-diagonal effects were -0.6748 and -0.4854. The actual unclipped joint means were -0.0039 and 0.0000. The differences between the measured and linearly predicted means were inconclusive, and per-cue prediction errors were large (RMSE 1.52 and 1.35 nats). The cue-fixed writes have broad effects that can offset isolated gains, but a linear sum does not model individual joint outcomes well.

## Small value-only fitting control

We froze the trunk and natural router at the same endpoint and fit first-answer value deltas at the final PKM lookup. Both arms used the same 64 taught facts, two 129-token crops from real packed occurrences per fact, 128 steps of 16 examples, a fresh matched Adam optimizer, and the same 178 native value rows with the observed 99th-percentile row RMS cap. Ordinary vocabulary cross-entropy and reciprocal correct-versus-foil ranking saw exactly the same inputs. Training foil pairs differed from evaluation foil pairs. This was an in-memory fit on a fixed checkpoint and location, not full pretraining or a broad-loss test.

| Condition | Strict first-token reciprocal pairs | Strict full-span reciprocal pairs | Teacher-forced exact span |
| --- | ---: | ---: | ---: |
| Untouched | 1/32 | 1/32 | 0/64 |
| Cross-entropy, step 128 | 2/32 | 1/32 | 0/64 |
| Reciprocal contrast, step 128 | 3/32 | 1/32 | 0/64 |

The step-128 mean first-token margin difference was -0.0024 nats for contrast versus cross-entropy, with a paired 95% interval [-0.0078, +0.0029]; both arms remained at 3/64 first-token top-1. Changing only the value-training objective did not establish a selective effect. This leaves the routing hypothesis open, as the fit could not change the actively selected destinations.

## Cue identity is recoverable when training and test contexts are aligned

At the same checkpoint, we fit a 64-way ridge readout with two examples per fact and no answer tokens in its inputs. The feature is the hidden state **one token before the first-answer prediction**, immediately before the last PKM query projection. We compared how the two examples were presented, keeping all evaluation cues fixed. The standardized training examples used earlier training tags and reference examples excluded from both evaluation prefixes. The second evaluation prefix uses different references; the short condition removes the reference prefix.

| Context used to fit the readout | Held tag and original reference format | Different references in the same format | Short cue |
| --- | ---: | ---: | ---: |
| Two natural packed crops | 8/64 | 5/64 | 1/64 |
| Two standardized reference contexts | 64/64 | 64/64 | 1/64 |
| Two short cue contexts | 1/64 | 3/64 | 61/64 |
| One packed crop and one standardized context | 59/64 | 60/64 | 2/64 |

The earlier cue position matters: in the standardized condition, the actual projected query at the answer-prediction position got 10/64 and 12/64 on the two reference prefixes. The table measures **identity of already taught cues**, not answers or generalization to new facts. The context comparisons change format as well as length, so they cannot isolate length alone. They do provide a stronger target for routing than simply increasing the number of write steps.

## Learned cue routing with a separate value bank

A small linear router fit on standardized long and short examples identified 63/64, 62/64, and 61/64 taught cue IDs on the original-reference, different-reference, and short development contexts. A fixed threshold calibrated on a separate unknown set accepted 27, 25 and 37 of those IDs, all correct. It accepted none of 128 different unknown cues in each context. This reports the measured tradeoff on these cue families, not general-purpose abstention.

With each learned address serving a correct first-answer value rather than a swapped donor, allocating one native slot's worth of read weight gave a modest lift. Giving the separate bank the full native read weight while retaining the native lookup increased strict first-token pairs on the original-reference panel from **1/32 to 9/32** (correct address supplied by the test: 19/32). The different-reference and short panels reached 5/32 and 6/32 from zero. The learned gate produced no exact two-token top-1 spans in this first-token-only test. The full-weight addition is an extra memory channel, not an equal-compute native improvement.

A second fit learned a shared value per cue with both answer tokens supervised, at the last PKM call. The 96-step in-memory fits used matched examples at the historical cap and a larger stress cap. At the historical cap, learned routing raised strict full-span pairs from 1/32 to 5/32 on the original-reference panel, 2/32 to 5/32 on the other-reference panel, and 0/32 to 6/32 on the short panel. Exact top-1 answers were 0/64, 2/64 and 2/64 respectively (untouched: zero in all three). These are small results from known cue identities and the same frozen base, not an independently trained model or a case for a 100M run.

## Repeating the learned read across the six native calls

At the historical cap, repeating the learned bank read at all six calls and both prediction positions yielded more complete answers than the last-call-only setup. Both designs used matched token schedules and the same frozen A2 model. A second fit used the remaining 64 k64 facts, disjoint from all prior routing probes, with a new example-order seed. It is replication across item sets and fitting schedules, not across base-model training seeds.

| Cohort and read mode | Original-reference exact | Different-reference exact | Short-context exact |
| --- | ---: | ---: | ---: |
| First 64, untouched | 0/64 | 0/64 | 0/64 |
| First 64, last call | 0/64 | 2/64 | 2/64 |
| First 64, all six calls | 4/64 | 4/64 | 5/64 |
| Disjoint 64, untouched | 0/64 | 0/64 | 0/64 |
| Disjoint 64, last call | 0/64 | 0/64 | 0/64 |
| Disjoint 64, all six calls | 2/64 | 2/64 | 5/64 |

Strict full-span reciprocal pairs with all six calls were 9/32, 9/32, and 12/32 on the first cohort versus 1/32, 2/32, and 0/32 untouched. On the disjoint cohort they were 9/32, 11/32, and 17/32 versus 0/32, 1/32, and 3/32. In the disjoint cohort the gate accepted zero unknowns in the two long contexts and 2/128 in the short context; swapped values produced one exact answer on the original-reference context and none on the others.

This is genuine selectivity evidence for the bounded learned side bank under these formats, not yet a broad pretraining improvement. The next tests should change cue syntax and position, preserve unknown-cue checks, and compare a small native training variant against both regular A2 and a simple exact-key baseline before considering a larger token budget.

## Changing the cue syntax

The bank above was fit only with the assignment delimiter. Changing held syntax to a one-token delimiter preserved learned cue selection (63/64 raw correct; 27/64 accepted, all correct). With two-token delimiters, looking immediately before the prediction instead read a delimiter token; it accepted zero. A delimiter-aware locator restored the same 27/64 accepted IDs for both two-token formats without being supplied the entity's identity or the answer. It is a grammar rule, not a learned locator.

| Held delimiter, using the entity-position read | Untouched strict full-span pairs | Learned bank strict full-span pairs | Learned bank exact top-1 |
| --- | ---: | ---: | ---: |
| Original assignment | 1/32 | 9/32 | 4/64 |
| Equals word | 3/32 | 7/32 | 0/64 |
| Colon | 1/32 | 7/32 | 2/64 |
| Maps to | 2/32 | 8/32 | 0/64 |
| Value is | 0/32 | 3/32 | 0/64 |

The locator recovered the address without reliably recovering the answer outside the original syntax. These controls show two separate problems and motivate a small matched format-curriculum check before changing the main training run.

## Matched delimiter curriculum

We held the cue locator and base model fixed, matched steps, cue examples, prefixes, two supervised target tokens, physical sequence widths, and the value cap. One arm fit values on assignment syntax; the other rotated assignment, colon and maps-to syntax. The equals-word and value-is forms were omitted from both fits.

| Evaluation syntax | Strict span pairs: assignment-only / mixed | Exact spans: assignment-only / mixed |
| --- | ---: | ---: |
| Original assignment | 9/32 / 6/32 | 4/64 / 1/64 |
| Colon | 7/32 / 5/32 | 2/64 / 1/64 |
| Maps to | 8/32 / 8/32 | 0/64 / 0/64 |
| Held equals word | 7/32 / 6/32 | 0/64 / 0/64 |
| Held value is | 3/32 / 4/32 | 0/64 / 0/64 |

No unknown cue was accepted on this panel. The mixed curriculum did not solve held-format exact recall at the matched budget, and it lost some accuracy in the original format. This tests a two-token fitted bank and a specific syntax mix; it does not settle whether broader mixed-format pretraining helps.

## Shared versus separate values for the two answer positions

At equal fit steps, supervised tokens, value-vector RMS cap, and read sites, we compared one value per cue shared across both answer tokens with two values specialized by answer position. The second arm doubles bank parameters, so this is a test of the combined capacity and position change, not a capacity-matched ablation.

| Evaluation syntax | Strict span pairs: shared / split | Exact spans: shared / split |
| --- | ---: | ---: |
| Original assignment | 7/32 / 9/32 | 3/64 / 6/64 |
| Colon | 7/32 / 8/32 | 1/64 / 5/64 |
| Maps to | 7/32 / 8/32 | 0/64 / 0/64 |
| Held equals word | 7/32 / 7/32 | 0/64 / 1/64 |
| Held value is | 2/32 / 3/32 | 0/64 / 0/64 |

This is a small improvement in complete answers under familiar or closely related syntax. It does not resolve broad syntax transfer. A disjoint item repeat and a locator that does not know the delimiter are the next checks.

## Disjoint position fit and delimiter-free selection

On the second 64 facts, splitting the two answer-position values moved strict full-span pairs from 8 to 11 on assignment, 3 to 6 on colon, and 8 to 12 on held value-is (out of 32). Exact spans did not increase on assignment (1/64 in each arm); colon and value-is each reached 1/64 from zero. A parameter-matched control that applied one fixed alternating sign transform to the second read did not reproduce the independently fitted split-value gain. This tests only one transform, not all compact parameterizations.

A causal locator that scanned the last eight available tokens and chose the largest cue confidence margin produced the same accepted set and recall counts as the supplied delimiter locator on all five forms: 27/64 accepted taught cues, all correct, and zero accepts out of 128 unknown cues per form. Raw identity accuracy was lower (49/64 versus 63/64); the equivalence is at this calibrated operating point. This removes the test-specific delimiter input for routed items without resolving the gap in full-answer transfer.

## How much of the value reaches the reader?

Using the delimiter-free gate, we compared unit read gain to two scalars (one per answer position) fitted on the original assignment-format training contexts. Everything else was matched. The learned gains reached 3.05 and 3.11 times unit gain; the stored vectors still used the historical RMS cap, but effective read amplitude did not. The user-supplied model checkpoint remains unchanged.

| Evaluation syntax | Strict span pairs: fixed / fitted gain | Exact spans: fixed / fitted gain |
| --- | ---: | ---: |
| Original assignment | 10/32 / 11/32 | 6/64 / 9/64 |
| Colon | 8/32 / 12/32 | 5/64 / 9/64 |
| Maps to | 8/32 / 13/32 | 0/64 / 0/64 |
| Held equals word | 7/32 / 9/32 | 1/64 / 2/64 |
| Held value is | 3/32 / 6/32 | 0/64 / 2/64 |

All swapped-donor exact counts were zero. The gate still accepted 27 known cues and zero of 128 unknowns per format. This suggests the read amplitude is a bottleneck in the side bank, but co-fitting and amplitude changed together. A disjoint cohort now compares joint gain learning with post-fit gain and gain fixed during training, using the gains selected by the first fit before scoring the new cohort.

## Independence check: gain at training time versus after fitting

On the second 64 facts, the same disjoint-cohort bank fit got more exact answers with the preset gains from the first cohort. Applying those gains only after fitting helped, but fitting the values with the gains was stronger. Jointly learning two new gains did not beat the preset fit.

| Evaluation syntax | Unit gain | Gain applied after fitting | Preset gain during fitting | Joint gain fit |
| --- | ---: | ---: | ---: | ---: |
| Original assignment | 1/64 | 9/64 | 13/64 | 12/64 |
| Colon | 1/64 | 4/64 | 9/64 | 9/64 |
| Maps to | 0/64 | 0/64 | 0/64 | 0/64 |
| Held equals word | 0/64 | 0/64 | 1/64 | 1/64 |
| Held value is | 1/64 | 1/64 | 2/64 | 2/64 |

The fixed gain study controls in-memory fitting of the bank; it does not establish that base-model training would produce the same behavior. Wrong-value controls yielded no exact spans in the preset and joint arms. The scanner on this disjoint cohort accepted 39/64 taught cues, of which 37 were correct, and **6/128 unknowns** per tested syntax. The earlier zero-unknown observation did not replicate; that uncertainty is a blocker for treating the stronger read as a general capability.

See the [Phase 3H qualification plan](phase3h-native-memory-qualification.md) for the next matched native training comparison.

## Risk and recall after recalibration

Calibrating the same scanner on disjoint unknown cues in several contexts reduced false accepts without refitting the memory. On the second 64 taught facts, the same preset-gain bank retained 10/64 exact original answers (previous gate: 13/64), 1/64 and 2/64 exact on the two held delimiters (unchanged), and 14/64 exact in the short context (previous gate: 20/64). Unknown accepts on the main context dropped from 6/128 to 0/128; in the short context they dropped from 8/128 to 1/128. Known-cue accepts dropped from 39 to 28 and from 50 to 39, respectively. All accepts of known cues were correct at the stricter gate in these splits. There is no claim of zero population risk.
