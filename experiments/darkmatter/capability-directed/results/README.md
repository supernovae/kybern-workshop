# DarkMatter capability experiment results

Record each completed, failed, or inconclusive iteration here. Add the
question, treatment and control, seed, Lab revision, data and evaluation
digests, run and checkpoint IDs, measured cost, outcome, and the decision
that followed. Keep the measured per-condition results and learning curves
alongside the summary. Keep weights, raw corpora, and full working directories
in the run store.

## 2026-11-30 local ROCm series

The training runs used one RX 7900 XTX under WSL2 ROCm, PyTorch 2.15.0+rocm10.0,
and FP32. The teacher-format comparisons used a pinned local Qwen2.5-Coder
7B via Ollama. The synthetic typed-decision experiments used verified actions
from the scripted simulator policy. All model comparisons here use one seed.

| Iteration | Measurement | Outcome | Evidence |
| --- | --- | --- | --- |
| CPU and ROCm capability smoke | Dense and lexical Engram runs, 16 targets per arm | Each of six checkpoint observations per backend scored 0/30. | [CPU record](2026-11-30-cpu-smoke.md) · [ROCm record](2026-11-30-rocm-smoke.md) |
| Policy-synthesis rehearsal | 984,000 parameters, 1,024 training targets per continuation, and 414 validation targets | The parent and both arms completed 0/4 fresh episodes. The fixture produced no changed program pair. | [Native run and evaluation summary](2026-11-30-policy-rehearsal.json) |
| Local teacher output | Eight workflows, two source conditions, and one revision each | Ordinary text produced 32/32 invalid programs, JSON-object decoding 28/32, and the prototype simulator schema 0/32. The schema selected programs completed 16/32 episodes per source condition. No pair qualified for student training. | [Collection receipts and attempt diagnostics](2026-11-30-teacher-output.json) · [Lab #816](https://github.com/supernovae/model-lab/pull/816) |
| Engram recall | Dense and hybrid matched at 65,536 tokens. The hybrid was also scored with Engram bypassed. | Every condition scored 1/16 each on recall, retrieval, and override at the endpoint. Hybrid held-out loss was 1.1757 versus 1.1816 dense. | [Named checkpoint trajectory](2026-11-30-engram-recall.json) |
| Typed decisions | 910,464 parameters. A 1,048,576-target bootstrap followed by two 4,096-target continuations. | Held-out action accuracy ranged from 6.7% to 7.9% at 7.8% chance. All four checkpoints completed 0/48. Training-state scores also stayed near chance. | [Run summary](2026-11-30-typed-decisions.json) · [Episode outcomes](2026-11-30-typed-rollouts.csv) · [Recipe](../typed-decision-rocm/README.md) |
| Two-choice positive control | Same bootstrap, label-only loss, two state views and two learning rates | At `0.0003`, both views fit 64/64. On fresh views, full state scored 19/64 and named-item state 53/64. Both views stayed at chance at `0.002`. | [Panels, protocol digests, and learning curves](2026-11-30-two-choice-control.json) |
| Action widening | Same parent, 32 training and 32 fresh layouts, two visible items in both arms, and 16,384 option-label targets per arm | With two choices, fresh accuracy was 96/128 with 24/32 states correct in every presentation. With four, it was 33/128 with 2/32 states correct in every presentation. | [Matched protocol and calibration curves](2026-11-30-action-width.json) |
| Item-first action choice | Same widening layouts and parent, with equal label budgets and a second comparison at equal case exposure | Item-first improved fresh accuracy over the flat readout at both comparisons. Confidence and accuracy still diverged. | [Matched protocol and scores](2026-11-30-item-first.json) |
| Shared item scoring and focused verbs | Four matched readouts on mixed-family development data, plus leave-one-family-out tests under two initializations | Shared scoring alone led fresh-layout accuracy within the mixed split. Focusing the verb view reduced action accuracy with either item readout. | [Mixed and family holdout curves](2026-11-30-shared-item.json) |
| Paired repeat and inventory transfer | Three paired minibatch-order seeds and a new evaluation-only inventory family | Shared scoring's advantage on familiar layouts averaged 1.3 points and varied by seed. Inventory scores stayed close to chance. Showing the rules did not improve the mean in either arm. | [Paired scores, intervals, and curves](2026-11-30-paired-inventory-transfer.json) |
| Inventory learnability | Verified inventory supervision and independent controls for item eligibility and verb choice | The four-way policy and item eligibility stayed near chance. The conditional verb control fit and transferred with the correct item supplied. | [Learning curves and controls](2026-11-30-inventory-learnability.json) |

## Findings by arm

### Teacher output and execution

| Decoding | Invalid responses | Source-access completion | Interface-only completion | Eligible student pairs |
| --- | ---: | ---: | ---: | ---: |
| Ordinary text | 32/32 | 0/32 | 0/32 | 0 |
| JSON object | 28/32 | 0/32 | 4/32 | 0 |
| Prototype simulator schema | 0/32 | 16/32 | 16/32 | 0 |
| Native Lab schema integration check | 0/8 | 0/8 | 0/8 | 0 |

The first three rows use the same eight workflows. The native integration
check uses two workflows. Constraining the schema removed formatting and
filter errors in this pilot. Execution quality and paired student transfer
remain open. [Collection records](2026-11-30-teacher-output.json)

### Engram and typed-action controls

| Engram condition at 65,536 training tokens | Recall | Retrieval | Override | Held-out training loss |
| --- | ---: | ---: | ---: | ---: |
| Dense | 1/16 | 1/16 | 1/16 | 1.1816 |
| Hybrid enabled | 1/16 | 1/16 | 1/16 | 1.1757 |
| Same hybrid checkpoint, bypassed | 1/16 | 1/16 | 1/16 | Unmeasured |

The Engram panel stayed near floor. A learnable recall control and a stronger
transfer panel are needed before drawing a memory conclusion.
[Checkpoint curves](2026-11-30-engram-recall.json)

| Typed decision checkpoint | Held-out action accuracy | Training-view accuracy | Fresh rollouts completed |
| --- | ---: | ---: | ---: |
| Random initialization | 6.7% | Unmeasured | 0/48 |
| Shared bootstrap | 7.9% | 8.7% | 0/48 |
| Single-view continuation | 6.9% | 9.1% | 0/48 |
| Rotated-option continuation | 7.1% | 7.9% | 0/48 |

Held-out action chance was 7.8%. These runs motivated a smaller fit control
before changing the rollout procedure. [Run and layout records](2026-11-30-typed-decisions.json)

### What learned in the two-choice fit control

| State shown | Learning rate | Training views correct | Fresh views correct | Fresh states correct in both orders |
| --- | ---: | ---: | ---: | ---: |
| Full | 0.002 | 32/64 | 32/64 | 0/32 |
| Named item | 0.002 | 32/64 | 32/64 | 0/32 |
| Full | 0.0003 | 64/64 | 19/64 | 4/32 |
| Named item | 0.0003 | 64/64 | 53/64 | 26/32 |

All rows use 16,384 choice targets. The lower rate enabled training fit in
both views. Focusing on the named item improved fresh-state accuracy at that
rate. Some fresh errors became more confident with training.
[Learning curves and shorter run](2026-11-30-two-choice-control.json)

### Widening and item-first selection

| Readout | Supervised labels | Case presentations | Training views correct | Fresh views correct | Fresh states correct in every presentation | Mean fresh confidence | Fresh NLL |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Flat two-way | 16,384 | 16,384 | 124/128 | 96/128 | 24/32 | 96.9% | 2.88 |
| Flat four-way, matched cases | 8,192 | 8,192 | 124/128 | 35/128 | 1/32 | 89.7% | 4.84 |
| Flat four-way, matched labels | 16,384 | 16,384 | 128/128 | 33/128 | 2/32 | 97.5% | 6.97 |
| Item-first, then verb | 16,384 | 8,192 | 100/128 | 57/128 | 9/32 | 78.0% | 2.46 |

Both widening arms saw the same two items, and each case had one verified
progress-making action. The additional two choices acted on the second item
and made no progress. The flat four-way baseline reproduced its prior
scores. The item-first arm received two labels per case and chose both item
and verb at evaluation. On fresh views it chose the correct item 86/128
times. Given the true item, it chose the correct verb 74/128 times.

Item-first improved accuracy and reduced overconfidence against both
four-way controls in this seed. Its 44.5% fresh accuracy and 78.0% confidence
still leave a gap. It also takes two greedy forwards per action compared
with one for the flat readout. The diagnostic used 32 underlying states per
split, and it exercised no closed-loop episodes. Next, compare shared
per-item scoring and a focused verb view on fresh families, then test
closed-loop success if choice transfer and confidence improve.
[Widening curves](2026-11-30-action-width.json) · [Item-first curves](2026-11-30-item-first.json)

### Shared item scores and focused verb state

Each arm used the same 910,464-parameter backbone, seed 41, and 16,384
choice labels over 8,192 case presentations. Shared scoring used one
balanced yes-or-no item label per training presentation and scored both
items at inference. The focused verb prompt kept the goal and candidate
item's state. A greedy action uses two forwards with the pair readout and
three with shared item scoring.

| Mixed-family readout | Training views correct | Fresh views correct | Fresh states correct in every order | Mean fresh confidence | Fresh NLL |
| --- | ---: | ---: | ---: | ---: | ---: |
| Pair of items, full verb state | 100/128 | 57/128 | 9/32 | 78.0% | 2.46 |
| Shared item scoring, full verb state | 112/128 | 62/128 | 11/32 | 81.1% | 2.27 |
| Pair of items, focused verb state | 35/128 | 30/128 | 0/32 | 27.8% | 1.40 |
| Shared item scoring, focused verb state | 87/128 | 40/128 | 7/32 | 53.9% | 1.28 |

The pair baseline reproduced the prior item-first curves. Shared scoring
alone gained five fresh views in one seed and added a forward per action.
It selected the right item on 80/128 fresh views versus 86/128 for the pair
baseline. With the true item supplied, verb accuracy was 92/128 versus
74/128. The shared model updates both stages of the same backbone, so the
whole-action difference includes learning effects in both stages.

### Family holdout

The continuation checks fit on one family and score the other on fresh
layouts. The parent for these rows had already seen both simulator families.
The stricter check starts from random weights and uses the same fixed
tokenizer, which was fitted on both families.

| Family held out from the continuation | Readout | Fresh views correct | Fresh states correct in every order | Mean fresh confidence |
| --- | --- | ---: | ---: | ---: |
| Build and test | Pair, full verb state | 12/64 | 0/16 | 97.9% |
| Build and test | Shared scoring, focused verb state | 26/64 | 0/16 | 91.9% |
| Targeted rerun | Pair, full verb state | 8/64 | 0/16 | 94.3% |
| Targeted rerun | Shared scoring, focused verb state | 19/64 | 0/16 | 85.5% |

| Family held out from training from random weights | Readout | Fresh views correct | Fresh states correct in every order | Mean fresh confidence |
| --- | --- | ---: | ---: | ---: |
| Build and test | Pair, full verb state | 15/64 | 0/16 | 98.3% |
| Build and test | Shared scoring, focused verb state | 26/64 | 0/16 | 50.3% |
| Targeted rerun | Pair, full verb state | 19/64 | 0/16 | 96.9% |
| Targeted rerun | Shared scoring, focused verb state | 14/64 | 0/16 | 78.7% |

The combined variant improved build-and-test transfer from random weights
and lost ground on targeted rerun. Four-choice chance is 16/64. Each
family has 16 underlying layouts with four option presentations each.
The family tests change both item scoring and verb context together.
Confirm these effects with additional seeds and isolate each change on a
new task family before returning to closed-loop rollouts.
[All curves and source digests](2026-11-30-shared-item.json)

### Paired seed repeat and inventory transfer

The repeat keeps the same 910,464-parameter bootstrap and tokenizer. Three
paired seeds change minibatch order. Pair and shared scoring each use the
full verb state and 16,384 supervised labels per arm. Seed 41 also checks
reproducibility against the earlier scores.

The new inventory family uses reserve and store actions. Reserving consumes
shared capacity. Storing requires a scanned item with an existing
reservation and works even when no unreserved slots remain. A deterministic
transition supplies the reference action. Each state has exactly one action
that makes progress. The model trains on the original simulator families.
The two inventory conditions score the same 32 fresh layouts with four
option orders each and differ only in whether the rules are shown.

| Training order seed | Familiar layouts, pair | Familiar layouts, shared | Inventory, pair | Inventory, shared | Inventory with rules, pair | Inventory with rules, shared |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 41 | 57/128 | 62/128 | 28/128 | 36/128 | 27/128 | 28/128 |
| 43 | 52/128 | 48/128 | 31/128 | 32/128 | 25/128 | 36/128 |
| 47 | 50/128 | 54/128 | 33/128 | 43/128 | 32/128 | 32/128 |
| Mean accuracy | 41.4% | 42.7% | 24.0% | 28.9% | 21.9% | 25.0% |

| Panel | Mean shared minus pair | 95% paired interval |
| --- | ---: | ---: |
| Familiar layouts | +1.3 points | −8.3 to +10.9 points |
| Inventory | +4.9 points | −4.2 to +14.1 points |
| Inventory with rules | +3.1 points | −8.7 to +14.9 points |

Four-choice chance is 25%. These intervals describe variation across three
minibatch orders with a shared parent and fixed panels. Option orders
within each state are correlated. Even the strongest inventory arm averaged
28.9% accuracy. Requiring the answer to be correct in every option order
gave 0/32 for the pair arm across all inventory runs and 0–8/32 for shared
scoring. The next control should establish that the model can learn the
shared-capacity rule from verified decisions and transfer to new layouts
within that family. Closed-loop evaluation and scale-up remain open.
[Paired curves and panel digests](2026-11-30-paired-inventory-transfer.json)

### Inventory learnability

Both readouts started at the same 910,464-parameter bootstrap and used seed
41 and 16,384 supervised labels. Training used 32 verified layouts with 22
distinct item-state combinations. It included 7 layouts at capacity zero,
13 at one, and 12 at two. The reference action was balanced across the two
items and two verbs. The original 32 inventory layouts had already been
evaluated in the zero-shot pilot and stayed out of training. Their item states
also stayed out of training.

The capacity probe uses a separate set of 16 item states. Each version has
the same correct action and option orders. Only the free-slot value changes
from two to three. Value three was absent from training. This probe measures
stability across positive capacities. Whether the model responds when
capacity crosses zero remains open.

| Four-way readout | Training views correct | Original inventory views correct | Capacity two | Capacity three |
| --- | ---: | ---: | ---: | ---: |
| Pair, before training | 32/128 | 32/128 | 16/64 | 16/64 |
| Pair, after training | 39/128 | 27/128 | 15/64 | 15/64 |
| Shared, before training | 27/128 | 33/128 | 17/64 | 17/64 |
| Shared, after training | 34/128 | 28/128 | 16/64 | 16/64 |

Four-way chance is 25%. All endpoint scores were 0/32 on the original
panel when an action had to be correct in every option order. This result
shows a failure to fit the training choices, so the near-chance capacity
scores provide little evidence about extrapolation.

| Two-choice control after training | Training views correct | Original inventory views correct | Capacity two | Capacity three |
| --- | ---: | ---: | ---: | ---: |
| Can the candidate item make progress? | 64/128 | 64/128 | 32/64 | 32/64 |
| Reserve or store, given the correct item | 128/128 | 128/128 | 64/64 | 64/64 |

Each binary arm used 16,384 labels from the same parent. Both query formats
show the named item's state and the shared slot count. Binary chance is
50%. The eligibility control stayed at chance even on the training views.
The verb control got both answer orders right throughout the test panels.
The oracle item supplies eligibility, and its reservation status
distinguishes the two valid verbs for these cases. The verb result therefore
leaves the precondition check unproven. Focused queries can repeat across
disjoint two-item layouts. All 32 original test verb queries match training
inputs after focusing. Capacity-three queries have a new capacity value.

A useful next control is to pair the same item with zero and positive free
capacity and require the eligibility answer to change only when the reserve
precondition changes. Keep those pairs separate from the policy training
panel. [Curves, panel hashes, and focused-query overlap](2026-11-30-inventory-learnability.json)

### Inventory eligibility across zero capacity

For each layout, the named item's state, the other item, and the question
stay fixed. Reserve eligibility should flip when a free slot opens.
Eligibility to store with an existing reservation should stay true, and
eligibility for a blocked item should stay false. The simulator supplies
the reference answers. A pair earns credit if both capacities are correct
in both answer orders.

The 48 training layouts pair zero with one or two. The 24 held-out
development layouts each appear at zero, one, and three. Every layout is
exclusive to its split. The exact named-item states are also exclusive for
reserve and blocked items. The two store controls reuse named-item states
in different layouts because each item ID has only one eligible store state.

The ROCm run promoted the same dense bootstrap through Model Lab's native
assistant-only trainer, with 759 updates and 32,768 supervised targets. That
is about 43 passes over the usable targets from 192 rendered training views.
The native objective also supervises the reply ending, so its target count uses a
different unit from the earlier answer-only labels.

| Panel at step 759 | Reserve must flip | Store stays eligible | Blocked stays ineligible |
| --- | ---: | ---: | ---: |
| Training, zero to assigned positive count | 0/24 | 0/12 | 0/12 |
| Held out, zero to one | 0/12 | 0/6 | 0/6 |
| Held out, zero to unseen three | 0/12 | 0/6 | 0/6 |

The parent and all 13 saved continuation generations scored zero fully
correct pairs on all three panels. Endpoint isolated view accuracy was
50% on both splits.

The packed training loss prompted a same-checkpoint context check. Of 189
supervised choice positions in full training blocks, 122 had their complete
question inside the same block. The CPU check scored those same 122 labels
with and without the preceding tokens.

| Continuation step | Original packed context | Isolated question | Different prefix at the same position |
| --- | ---: | ---: | ---: |
| 0 | 65/122 | 65/122 | 64/121 |
| 64 | 57/122 | 57/122 | 57/121 |
| 759 | 122/122 | 65/122 | 81/121 |

At step 759, all 121 examples with a replaceable prefix were correct with
their original prefix. Replacing it changed 40 predictions while preserving
the question, answer options, and position. This run shows that low loss on
the packed examples can overstate fit on standalone questions. A matched
run with independent examples isolated is the next control. This is one
training seed and gives no closed-loop or final-test evidence.
[Checkpoint curves and panel hashes](2026-11-30-inventory-capacity.json),
[ROCm recipe](../typed-decision-rocm/README.md#inventory-capacity-pairs),
[Model Lab context isolation follow-up](https://github.com/supernovae/model-lab/issues/817).

### Match supervised exposure across chat packing modes

Both ROCm arms used the same 910,464-parameter parent, the same rendered
conversations, both option orders, seed 41, a constant learning rate of
0.0003, and 32,768 supervised targets. The isolated arm gave each full
conversation its own 512-position row and masked padding. Model Lab's
regression also checked that replacing a preceding conversation leaves the
later row's tokens, targets and logits unchanged.
[Model Lab isolation change](https://github.com/supernovae/model-lab/pull/818)

| Endpoint metric | Contiguous | Isolated |
| --- | ---: | ---: |
| Training answer views correct | 96/192 | 96/192 |
| Held-out answer views correct | 72/144 | 72/144 |
| Held-out reserve pairs correct, capacity zero to one | 0/12 | 0/12 |
| Held-out reserve pairs correct, capacity zero to three | 0/12 | 0/12 |
| Held-out mean probability change under option rotation | 0.9973 | 0.0444 |
| Held-out mean negative log likelihood over both orders | 3.3345 | 0.6941 |
| Optimizer updates | 759 | 2,048 |
| Optimizer update time on the RX 7900 XTX | 16.6 s | 45.3 s |
| Prepared train and validation arrays | 249,992 bytes | 676,362 bytes |

Both modes also scored zero on the store and blocked stability controls at
the endpoint. Reserve accuracy stayed at zero under the full-pair metric
at every saved checkpoint. Tokenization preserved all 192 capacity and
answer-order comparisons without identical prompts with conflicting labels.
Isolation reduced answer-letter sensitivity. Its held-out
loss was close to the uniform binary loss of 0.6931, and it failed to fit
the isolated training questions. The comparison matches supervised targets
and uses one training seed. Update counts and elapsed compute differ, and
there was no closed-loop or final evaluation.

Keep isolation for the next fit check. Start with a capacity-only decision
and verify fit in both option orders before composing it with item state.
[Checkpoint curves, data digests, and costs](2026-11-30-chat-isolation.json),
[matched ROCm recipe](../typed-decision-rocm/README.md#compare-contiguous-and-isolated-training).

### Capacity-only fit and transfer

The prompt supplied only `unreserved_slots`. The answer
was yes for positive counts and no for zero. Training used twelve wordings,
each shown at zero and either one or two, and both answer orders. Eight
new wordings tested zero against both seen counts and two new counts, three
and seven. A separate test used the training wordings with new positive
counts and reused the matching zero-count training questions as controls.

All three continuations used the same 910,464-parameter bootstrap, isolated
128-position rows, 2,048 updates, and 32,768 supervised targets per seed.
Optimizer update time ranged from 43.8 to 46.6 seconds on the RX 7900 XTX.
The bootstrap scored zero on every full-pair panel. A pair earns credit if
both counts are correct under both answer orders.

| Seed | Training pairs | Training wording, count 3 | Training wording, count 7 | New wording, counts 1 and 2 | New wording, counts 3 and 7 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 41 | 12/12 | 12/12 | 12/12 | 16/16 | 16/16 |
| 43 | 0/12 | 0/12 | 0/12 | 0/16 | 0/16 |
| 47 | 12/12 | 12/12 | 12/12 | 16/16 | 16/16 |

Two seeds transferred the same binary rule to every combination tested.
Seed 43 scored zero training pairs at every saved checkpoint. At its
endpoint, mean yes probability was about 0.5 for both zero and positive
counts on training wordings. The runs share data, parent and hardware.
The score spread measures sensitivity to the training seed
on this fixture. Wording and count pairs share questions, so their scores
do not supply independent samples for uncertainty estimates.

Training fit also hid changes in transfer. Seed 41 scored 12/12 on
training pairs at every scored checkpoint from 8,192 targets onward.
Its new-wording score at count seven went from 6/8 to 2/8 to 0/8 before
reaching 8/8 at the endpoint. Seed 47 first passed every pair at 16,384
targets, then missed one pair for each unseen count on training wording
at 24,576 targets. Track the held-out curves alongside fit.

Check the failed seed under a matched optimizer change before combining
capacity with item eligibility. The experiment covers one schema field and
one synthetic rule. Item binding, execution, and sealed final tasks remain
open. [Per-seed checkpoint curves and costs](2026-11-30-capacity-only.json),
[ROCm recipe](../typed-decision-rocm/README.md#capacity-only-fit-check).

### Recover seed 43 with a short warmup

The candidate ramps the learning rate over 32 updates, then uses the
original 0.0003 rate. The archived seed-43 run supplies the zero-warmup
control. Both runs use the same 910,464-parameter parent, exact prepared
data, scoring panel, and 32,768 supervised targets. The effective run
configurations differ only in `optimizer.warmup_steps`.

| Endpoint metric | Zero warmup | 32-update warmup |
| --- | ---: | ---: |
| Training pairs | 0/12 | 12/12 |
| Training wording, unseen counts 3 and 7 | 0/24 | 24/24 |
| New wording, seen counts 1 and 2 | 0/16 | 16/16 |
| New wording, unseen counts 3 and 7 | 0/16 | 16/16 |
| Optimizer update time on the RX 7900 XTX | 46.6 s | 43.1 s |

Both answers in each pair had to be correct in both option orders.
The warmup run passed every pair at 8,192 targets, its first measured
checkpoint after training started, and at all three subsequent checkpoints.
Warmup recovered fit and transfer for the seed selected after its earlier
failure. Carry the fixed schedule into a replication across seeds before
composing the capacity rule with item eligibility. Item binding and
execution remain open. [Matched curves and costs](2026-11-30-capacity-warmup32.json),
[ROCm recipe](../typed-decision-rocm/README.md#warm-up-the-seed-43-capacity-only-run).

### Replicate the 32-update warmup

Seeds 41 and 47 kept the same parent, prepared arrays, optimizer after
warmup, seed, and 32,768-target budget as their archived controls. Seed 43
comes from the earlier recovery run. The comparison pins the same capacity
panel and checks both answer orders at each count.

| Seed | Training pairs, zero warmup | Training pairs, warmup | New-wording pairs, zero warmup | New-wording pairs, warmup |
| --- | ---: | ---: | ---: | ---: |
| 41 | 12/12 | 12/12 | 32/32 | 32/32 |
| 43 | 0/12 | 12/12 | 0/32 | 32/32 |
| 47 | 12/12 | 12/12 | 32/32 | 32/32 |

The next table counts supervised targets at the first saved checkpoint
that passed every pair, then at the first checkpoint that kept passing
every pair through the fixed endpoint.

| Seed | First full pass, zero warmup | First full pass, warmup | Sustained full pass, zero warmup | Sustained full pass, warmup |
| --- | ---: | ---: | ---: | ---: |
| 41 | 32,768 | 16,384 | 32,768 | 16,384 |
| 43 | None observed | 8,192 | None observed | 8,192 |
| 47 | 16,384 | 8,192 | 32,768 | 32,768 |

Seed 41's earliest full pass moved earlier even though it had scored zero
training pairs at 8,192 targets under warmup. Seed 47 passed every pair at
8,192, then kept 12/12 training pairs while its new-wording score at count
seven dropped to 0/8 at both intermediate checkpoints. It recovered to 8/8
at the endpoint. The earliest passing checkpoint can therefore overstate
how long transfer holds.

Three of three warmup runs passed every endpoint pair, compared with two
of three zero-warmup runs. The same three seeds and development questions
were used for both arms. Seed 43 was selected after its earlier failure.
Seeds 41 and 47 verify retention of the endpoint on the two earlier
successes. The experiment supports using this warmup for the next
small-model composition pilot. Its performance on fresh seeds, full
inventory decisions, and closed-loop tasks remains open.
[Matched curves and costs](2026-11-30-capacity-warmup-replication.json),
[ROCm recipe](../typed-decision-rocm/README.md#replicate-warmup-on-seeds-41-and-47).

### Reserve preconditions at fixed positive capacity

A 910,464-parameter dense bootstrap was continued on an RX 7900 XTX
with the simulator at one free slot. An approved, unstored, unreserved
item could be reserved regardless of its scan flag. Each ROCm seed
used 32 linear warmup updates, then a constant 0.0003 learning rate.

| Final checkpoint | Train cases | New wording cases | Approval flips | Stored flips | Reserved flips | Scan stability (seen flag patterns) | Unseen blocker pairs | Capacity (new wording pairs) | New wording NLL |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Original bootstrap | 0/48 | 0/64 | 0/16 | 0/16 | 0/16 | 0/32 | 0/64 | 0/32 | 0.562 |
| 41 | 0/48 | 0/64 | 0/16 | 0/16 | 0/16 | 0/32 | 0/64 | 0/32 | 0.689 |
| 43 | 0/48 | 0/64 | 0/16 | 0/16 | 0/16 | 0/32 | 0/64 | 0/32 | 0.644 |
| 47 | 0/48 | 0/64 | 0/16 | 0/16 | 0/16 | 0/32 | 0/64 | 0/32 | 0.699 |
| Flat-state 41 | 0/48 | 0/64 | 0/16 | 0/16 | 0/16 | 0/32 | 0/64 | 0/32 | 0.651 |


| Seed | Fresh-wording cases at 0 / 8,192 / 16,384 / 24,576 / 32,768 targets | First complete fresh pass | Sustained from | Train invocation | Optimizer updates |
| --- | --- | ---: | ---: | ---: | ---: |
| 41 | 0 / 0 / 0 / 0 / 0 (of 64 per checkpoint) | none | none | 76.84 s | 2048 |
| 43 | 0 / 0 / 0 / 0 / 0 (of 64 per checkpoint) | none | none | 77.17 s | 2048 |
| 47 | 0 / 0 / 0 / 0 / 0 (of 64 per checkpoint) | none | none | 75.16 s | 2048 |

0/3 nested seeds passed every development check at the endpoint.
A case required the right label in both option orders. A pair required
both cases to pass. The wordings were new, but eight visible flag states
overlap training; the eight truly new flag combinations all have multiple
blockers, so the unseen slice is not a complete test of rule composition.
These reused development seeds do not constitute a final evaluation.

Cost is host wall time around each train invocation, including setup and
checkpointing. Optimizer seconds are separately recorded. Each seed used
32,768 supervised targets and 1,048,576 padded input positions. Attended
token totals, device-busy time, FLOPs and energy were not measured. No
teacher or paid compute was used.


The flat-state screen changed only the state representation. It shortened
the mean rendered prompt by seven tokens. Seed 41 fresh-wording cases
were 0 / 0 / 0 / 0 / 0 (of 64 per checkpoint); the train invocation took
74.84 s. One seed is diagnostic.

The score table reports canonical-order NLL; option-order variation,
NLL gain per 1,000 supervised targets and additional pairs are in the record.

The nested-state model had no both-order train or reworded fit at the endpoint in any seed. Flattening only the input state, with seed 41 matched, yielded 0/48 training cases and 0/64 fresh-wording cases at the endpoint. The model has not reliably learned the item precondition component, so neither composition nor a scale jump has been tested. Next compare the existing assistant-only objective with Model Lab #819 decision_kl on the same trainer revision, parent and panel. Only one of the four supervised positions per row carries the decision letter; the other three are template or EOS tokens. That makes the objective a testable candidate, not an established cause. Keep the capacity-only positive control isolated from these findings.

[All checkpoint scores, cost and hashes](2026-11-30-item-reserve-fixed-capacity.json)
[Recipe and panel specification](../typed-decision-rocm/README.md#reserve-preconditions-at-fixed-capacity).

### Matched reserve objective: assistant-only versus decision-only

The same 910,464-parameter parent and nested-state data ran on ROCm for
2,048 updates (8,192 decision presentations) per arm and seed. The six
arms used the same Model Lab revision, 32 linear warmup updates and
four rows per update. Packed inputs matched byte for byte. Preparation
retained identical prompts, labels, order and oversampling across modes.
Assistant-only supervises a four-token reply over the full vocabulary;
the decision-only arm supervises only the answer letter and normalizes
over the two legal options. This is a test of the combined objective
change, not an isolation of masking from normalization.

The table reports the endpoint. Canonical order is fixed at A=no, B=yes.
Balanced accuracy weights eligible and ineligible cases equally on the
64-case fresh-wording slice; always-no scores 50% balanced accuracy
and zero valid flag flips. Each flag-flip pair requires both the
eligible and the corresponding blocked case to be correct. Those
three columns use the canonical interface only. Strict both-order
correctness is an extra test of how the model binds labels, not a
requirement on a deployment that never swaps them.

| Arm | Seed | Both orders: train | Both orders: fresh | Canonical balanced | Swapped balanced | Approval flips | Stored flips | Reserved flips | Canonical NLL |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Bootstrap | - | 0/48 | 0/64 | 50.0% | 50.0% | 0/16 | 0/16 | 0/16 | 0.562 |
| assistant_only | 41 | 0/48 | 0/64 | 50.0% | 50.0% | 0/16 | 0/16 | 0/16 | 0.689 |
| decision_kl | 41 | 0/48 | 0/64 | 50.0% | 50.0% | 0/16 | 0/16 | 0/16 | 0.645 |
| assistant_only | 43 | 0/48 | 0/64 | 50.0% | 50.0% | 0/16 | 0/16 | 0/16 | 0.644 |
| decision_kl | 43 | 0/48 | 0/64 | 50.0% | 50.0% | 0/16 | 0/16 | 0/16 | 0.690 |
| assistant_only | 47 | 0/48 | 0/64 | 50.0% | 50.0% | 0/16 | 0/16 | 0/16 | 0.699 |
| decision_kl | 47 | 0/48 | 0/64 | 50.0% | 50.0% | 0/16 | 0/16 | 0/16 | 0.669 |

Both-order fresh-wording cases at the five fixed updates (0 / 512 /
1,024 / 1,536 / 2,048; out of 64 per checkpoint):

- assistant_only seed 41: 0 / 0 / 0 / 0 / 0; 76.6 s train invocation.
- decision_kl seed 41: 0 / 0 / 0 / 0 / 0; 84.6 s train invocation.
- assistant_only seed 43: 0 / 0 / 0 / 0 / 0; 76.3 s train invocation.
- decision_kl seed 43: 0 / 0 / 0 / 0 / 0; 83.6 s train invocation.
- assistant_only seed 47: 0 / 0 / 0 / 0 / 0; 76.6 s train invocation.
- decision_kl seed 47: 0 / 0 / 0 / 0 / 0; 85.0 s train invocation.

- assistant_only: 0/3 endpoints and 0/3 seeds at any saved update passed all fresh both-order checks. 0/3 passed the full canonical fresh panel at the endpoint.
- decision_kl: 0/3 endpoints and 0/3 seeds at any saved update passed all fresh both-order checks. 0/3 passed the full canonical fresh panel at the endpoint.

Decision-only minus assistant-only canonical NLL by seed: 41: -0.044, 43: +0.047, 47: -0.030 nats per case. A lower value is better. These are descriptive paired measures, not evidence of reliable efficacy.

These are development fixtures, with eight fresh visible flag states that
overlap training and eight unseen visible states with multiple blockers.
The capacity-only retention scores, scan-invariance pairs, unseen
combinations, order variation, and checkpoints are in the machine-readable
record. Invocation timing includes setup and writes; device energy and
GPU-busy time were not measured. No teacher or paid compute was used.

A separate fixed-interface diagnostic would expose only the four typed
flags and two fixed semantic outputs. Compare directly to
`approved and not stored and not reserved` at positive capacity. Verify
that changing a relevant bit flips the output where it should, while
changing scan state does not. Hold out flag combinations, including some
where the decision changes; do not treat a collection of negatives as
an answer-changing test. The deterministic reference passed all 176 labeled reserve rows, without
using a model or reading the question wording. This is an oracle with
access to the schema, not a benchmark of language understanding. The model needs to justify itself on a task for which that
reference is not sufficient. Do not conflate this diagnostic with
wording generalization or arbitrary option binding.

This is not a test of [Zhang et al., arXiv:2611.34656](https://arxiv.org/html/2611.34656#S4).
Their coding agent has source access during development and produces a
frozen executable policy. Here the 910K decoder has only labeled
examples and executes no synthesized program. A source-visible versus
interface-only authoring comparison with frozen-policy rollouts belongs
in the separate [policy-synthesis track](../../post-training/policy-synthesis/README.md).
The null result here identifies neither a minimum model size nor a
failure of policy synthesis. The existing
[local 7B source-access pilot](2026-11-30-teacher-output.json) measured
16/32 successful episodes per condition with constrained output on
developer workflows, with no qualifying student pairs. It did not test
the reserve policy, nor did it reproduce the paper's author or benchmarks.
The same tiny bootstrap learned a simpler
[two-choice named-item control](2026-11-30-two-choice-control.json);
its best fresh-view result was 53/64 in that one-seed control.

Keep the broader scaling question open. This 2,048-update continuation
does not compare **base-training efficiency**. That requires a shared
start and architecture, matched compute, ordinary text versus
mechanism-derived examples and counterexamples, and transfer to unseen
rule families. Separately, to test **post-training interaction savings**,
compare ordinary supervised examples against verified policy/revision
traces, then give both branches the same RL recipe. Compare rollouts,
accelerator time, and teacher/verification cost at matched held-out
quality. Neither test is answered by repeating the reserve objective at
a larger parameter count.

[Full result](2026-12-01-item-reserve-matched-decision-loss.json) and [recipe](../typed-decision-rocm/README.md#matched-reserve-objective-comparison).
