# Iterator state: can a small model compose two rules?

**Status: this ROCm study series is complete.** Small models learned parts of the
task, but none of the tested lesson rewrites established reliable transfer
across unseen iterator compositions. The full 256M Python study is separate.

Start here:

- [Original iterator pair and its controls](#seed-41-results): the
  paired study did not clear the transfer floor.
- [Identifier diversity](#identifier-diversity-across-model-sizes): held-out
  names benefited at roughly 10M parameters across both seeds, but results
  were mixed at 4.5M and did not establish general iterator reasoning.
- [Ordering and selection](#answer-changing-pair-proximity): corrected
  co-batching did not give a repeatable benefit. A [separate selection
  study](contrast-selection/README.md) showed a partial rename benefit without
  reliable complete transfer.
- [Literal breadth](literal-breadth/README.md): the shared-seen recall gate
  failed; the final recombination panel was not evaluated.
- [Standalone lookup](#do-inline-position-labels-make-index-lookup-learnable):
  neither digit labels nor a separate letter-key alphabet produced a reliable
  benefit over the corresponding control.

See the [24.576M pilot](../python-semantics/diagnostic-24576m-status.md) for the
matched ordinary-versus-structured comparison and the
[historical artifact index](../python-semantics/historical-artifacts.md) for
the original inputs and helpers. The original protocol and chronological
record below use their contemporaneous thresholds and decisions.

## Teach the pieces, reserve the interaction

| Split | Program families | What to measure |
| --- | --- | --- |
| Teach A | Two names share one iterator; a fresh iterator over the same list has independent state. Use direct assignment, iter(existing_iterator), and direct advancement with next. | Which cursor moved and which values remain? |
| Teach B | With independent inputs, ordinary zip is lazy, reads left to right, and emits only complete pairs. Use equal and unequal finite input lengths. | What does zip emit and when does it stop? Do not show a surviving cursor after the terminating fetch. |
| Development | New values and fresh program shapes for A and B. Separate direct cursor-observation controls and public toy witnesses. | Are both primitives learnable at this scale, or is the model at the floor? |
| Final composition | Reorder two unequal inputs to zip, then inspect the longer iterator through an alias. Reserve the entire residual-after-zip family, even without an alias, from both arms and from model selection. | Does the model get both answers right when output length stays fixed but residual state changes? |

Also reserve equal-length and fresh-independent-iterator controls, answer-preserving name/wording edits, and reversed answer-option order. Keep the public examples below out of the final panel. Final instances vary branching, syntax and queried state, with authored distractors; changing only literals does not create a new program family. Audit the ordinary stream for both residual-after-zip examples and close copies before locking data.

A development control was checked on CPython 3.14.4. Let a be an iterator over [10, 20, 30], let b be an iterator over [1], and let alias refer to a. With a fresh setup for each call:

| Drain | Complete pairs emitted | Remaining through alias |
| --- | ---: | --- |
| zip(a, b) | 1 | [30] |
| zip(b, a) | 1 | [20, 30] |

The second fetch on the longer iterator succeeds before the first order discovers that b is exhausted; in the reversed order the exhausted b is encountered first. Fresh values with lengths four and two gave the same contrast. The emitted **count**, not the ordering of the tuple values, is the matched shortcut control. The [language notes](https://github.com/python/cpython/blob/df793163d5821791d4e7caf88885a2c11a107986/Doc/library/functions.rst#L2134-L2166) and [pinned CPython implementation](https://github.com/python/cpython/blob/df793163d5821791d4e7caf88885a2c11a107986/Python/bltinmodule.c#L2993-L3038) anchor the oracle. Report the actual evaluation interpreter and use plain, non-strict zip in this experiment.

## One intervention: how the same evidence is written

Generate both views from one bounded state record: the same program, facts, observed intermediate states, outcome and contrast. Render them as (A) prose and (B) a labeled state trace. Neither arm gets extra observations, extra examples, a different answer target, or the test prompt format. Build the records from a small authored operation grammar and check against running CPython in Model Lab isolation. Reject an oracle that cannot catch wrong controls: alias-as-copy, no partial read at the stopping boundary, and right-to-left consumption. Keep object identity and cursor movement as explicit separate fields. Keep case IDs and hashes for semantic content, the two renders and source anchors.

Use one small dense decoder near 1M parameters from scratch with the same configuration, shared tokenizer fitted without final data (balanced across the two layouts), and initialization within each seed pair. Three paired seeds are the confirmation plan; one pair can check fit, resume and whether the primers move above the floor. Do not introduce Engram, PKM or an adaptive data policy into this comparison. Use one common background stream in both arms, with examples consuming a proposed 25% of supervised targets. This is deliberate concentration for this test, not a change to either broad recipe.

**Proposed planning envelope, not measured supply:** 2,048 supervised targets per update; score at updates 0, 32, 64, 128 and 256, up to 524,288 supervised targets per arm. At nonzero checkpoints this requires 16,384, 32,768, 65,536 and 131,072 cumulative lesson targets per arm. Build at least 16,384 unique packed lesson targets in each arm, with at least 64 distinct behavioral transition signatures across both teaching groups, before committing that envelope. Define signatures from state changes and operation paths, invariant to name and mere value substitutions. If cases recur, count each appearance as a declared training exposure (at most eight per case; no filler or copies presented as unique). With less usable supply, stop and report it; do not silently lower the learning signal. The 1M size is a learnability probe, not a proposed DarkMatter architecture.

Use a common ordinary stream in the same consumed order and match paired case IDs/exposures, supervised targets and lesson positions by checkpoint. Fit natural render lengths into matched groups; do not add supervised padding or clip away outcomes. Log total processed tokens separately. Replay the actual sampler on both packs since matching file order did not match checkpoint exposure in the earlier study. For a runnable follow-up, implement any missing paired layout or audit facility in Model Lab, not an experiment-local script. Verify a short real-data resume before scheduling training.

## Score the capability, then decide

Primary: both residual answers correct on each held-out contrasting pair, using the same neutral prompt and exact ordered-list scoring. Report pass counts and per-family results, plus answer-ranking margin on correct vs. matched wrong residuals as a diagnostic. Separately report seen-shape recall, fresh-value primitive scores, answer-preserving edits and ordinary held-out loss. Treat code generation as optional follow-up only once residual prediction clears the controls.

Freeze and report final families, scorer, thresholds and baselines before training. Score the final panel once at the preselected endpoint; use development panels for the learning curves. Compare with majority and no-partial-fetch heuristics (which should fail the strict contrast) and a CPython oracle (which should pass). Proposed promotion bar: at least +10 percentage points strict composition score in the trace condition on median paired seed, gain on at least two of three seeds, and neither primitive loses more than five points on the median seed. Report all seed and family counts even if the bar is missed. If both models remain near control on primitives, call the run undertrained or the task inaccessible at this setting; do not interpret it as evidence against structured data. If primitives improve but composition does not, report that distinction. A positive comparison earns a separate near-10M replication; it does not justify a larger DarkMatter run by itself.

**Work remaining before a run:** author and validate the disjoint case sets, count usable matched supply, prove the packed exposure and resume, then agree on the actual run budget. No model was trained for this design.

## Qualification update

The typed lesson generator produced 331 distinct primer transitions (264
iterator identity, 67 zip-output-only), all agreeing with CPython. The
composition check covered 24 development and 48 separate proposed final
contrasts; both orders passed the numeric oracle and differed on the residual
while keeping the emitted pair count fixed. These checks use only generated
programs from the bounded grammar. The final scorer and controls still need
a locked isolated replay; no final items were used to fit the provisional
tokenizer.

Using the same draft tokenizer for both renderings and a fixed menu of natural
sentence and trace layouts, 146 cases had equal-length renderings with EOS.
A deterministic exact grouping found 32 disjoint groups of 512 lesson targets,
for **16,384 unique matched targets per arm** from 130 distinct transitions
(76 identity, 54 zip output), without filler. Model Lab's ordered, unpadded
document loader reproduced exactly 512 lesson and 1,536 common sentinel
targets in each provisional update. This is a loader and supply check, not a
training pack. The shared tokenizer still has to be fit with the real shared
background, then the pack and exact counts must be verified again. No model
or broad experiment configuration changed; no GPU job started.

## First pair launched: seed 41

The native 1,024-entry tokenizer fit included pinned CPython background and
balanced render variants, with no validation or final-panel data. Native
tokenization matched the planning token IDs on all source rows. After the
real-background fit, 129 distinct lesson transitions filled 32 exact
512-target lesson groups; each appears eight times in the declared schedule.
Both Model Lab packs contain 524,288 targets in 256 updates of 2,048 targets:
131,072 lesson targets and 393,216 common background targets. The ordered
loader check compared every update, verified identical background token
order (SHA-256
`4fc8ea922f52f40aaedc3db1c865e3ff2c528db00fca783b81baccec87048ee9`),
and verified identical ordinary validation arrays. The whole-document
lengths also match at every row, so both arms have the same input shapes.

The separate qualification stopped the prose run at update 2 and resumed
as an explicit child. At update 4, the child and uninterrupted control
matched on all 47 weight tensors, optimizer state, cursor, step and 8,192
targets. An initial same-run-ID attempt was rejected before training; the
supported child-run resume path passed. The development panel has 72 items
including 24 two-order pairs; the final panel has 96 items, forming 48 pairs
across the two held-out composition layouts. The trusted oracle passed
both panels in Bubblewrap and rejected swapped answers. Final cases and
answers are not published here.

The first pair runs on a Radeon RX 7900 XTX using an approximately
1M-parameter dense model with BF16 and SDPA. The exact Model Lab revision at
launch is `f268047b10de2b367104e5b65bea006d3365592d`. Run IDs are
`iterator-prose-seed41` and `iterator-trace-seed41`, queued in that order on
the same device at 03:56 UTC. This is one paired seed for learnability, not
confirmation. Neither broader Python experiment changed.

## Seed 41 results

Both runs reached 256 updates / 524,288 targets and their selected endpoint
checkpoints passed the native full-state verification. Prose ran from
03:56:27 to 03:57:27 UTC; trace ran from 03:57:27 to 03:58:28 UTC. The same
native CPU evaluator scored the named checkpoint generations after training.

| Measurement | Prose | Trace |
| --- | ---: | ---: |
| Ordinary validation loss at update 256 (nats/target) | 4.415646 | 4.386277 |
| Final strict residual pairs, both orders correct | 0/48 | 0/48 |
| Final exact answer items | 0/96 | 0/96 |
| Final answers yielding an integer list | 0/96 | 0/96 |
| Final ranking, individual two-choice cases | 48/96 | 48/96 |
| Final ranking, strict both orders | 0/48 | 0/48 |

Each arm scored zero strict final pairs in both families (0/24 comprehension,
0/24 branch loop). On the 72-item development answer panel, neither arm
produced a correct answer at initialization or at updates 32, 64, 128 or 256.
The separate endpoint ranking diagnostic used each contrast's two exact lists
under the same prompts, so it did not require generating answer syntax. Both
arms were at individual chance and never preferred the correct list in both
orders; the mean symmetric answer margins were respectively +0.00058 and
+0.00060 nats. The simple identity ranking control also yielded zero strict
pairs out of four in both arms. Prose selected the correct zip count four
times and trace none, but that control always had the same correct count,
so it cannot distinguish a constant guess from learning.

The slightly lower ordinary validation loss for the structured arm did not
carry over to the target behavior. Neither model reliably demonstrated
the simpler aliasing rule, and forcing a choice did not uncover residual
transfer. This is an inconclusive low-budget learnability result for the
representation question, not evidence against structured training in
general. Before committing another GPU pair, build a balanced primitive
control whose correct count varies, then require the primitives to clear
that control before judging the composition result. Keep the broader
recipes unchanged.

Endpoint weight SHA-256: prose
`41b2e3d0db9b30d8268ebdde3bca166bc02c8eece6329ab340487e1649db1fb0`,
trace
`5cb2219fb54a193811f3e0171504af90c0b90f9434a8f8d288ddc49c3af586f0`.
Answer-panel SHA-256: development
`d3408f4f0f32ff0cc7afb5532a3821370146556bbc444ec7a3ee2ee33ed33e4c`,
final
`0886cd3ae73de51ab45b475693630a02afb37b3857d22ec88ac8c096dc57df05`.
The private final cases and per-item model outputs are not part of this record.

### Post-hoc ranking diagnostic (no retraining)

Reanalysis of the original final ranking receipt found no score ties and
the same preferred list for both program orders in all 48 contrasts in
each arm. Preferences could still move without switching winners. For the
two candidate lists A and B, where A is correct on the left and B on the
right, subtract the right prompt's score(A) minus score(B) from the left
prompt's score(A) minus score(B). This cancels a fixed preference for a
list, but still includes other differences between the two contexts.
Each score is the native mean token log probability, not a calibrated
probability for the whole list. Positive shifts on the final panel were
12/24 comprehension and 13/24 branch loop for prose, versus 17/24 and
8/24 for trace (25/48 overall for each arm). These are descriptive
counts, not independent replications.

A separate exploratory CPU-only check rescored the same two endpoints
on 32 fresh alias-next pairs and 32 fresh zip-output pairs, each in
neutral question, prose completion, and structured-trace completion
formats. Each format had the same code and answer choices for a given
case. The prefixes stopped before the queried observation; alias-next
included the earlier, shared next() result. Zip's correct tuple count
varied from one to four, and each pair used the same two candidate
outputs with correctness reversed. The oracles were evaluated directly
in CPython. The original locked panel and scores were not changed.

| Checkpoint / prompt format | Alias both / positive shifts | Zip both / positive shifts |
| --- | ---: | ---: |
| Prose / neutral | 0 / 13 | 0 / 22 |
| Prose / prose | 0 / 16 | 0 / 22 |
| Prose / trace | 0 / 20 | 0 / 17 |
| Trace / neutral | 0 / 12 | 0 / 9 |
| Trace / prose | 0 / 13 | 0 / 16 |
| Trace / trace | 1 / 7 | 0 / 22 |

Each denominator is 32. Exact zero shifts do not count as positive.
A training-style prefix did not restore reliable primitive behavior.
Some zip comparisons moved in the correct direction more often in
matched format, but no zip pair switched to both correct. No claim of a
learned effect follows from these exploratory comparisons: a change in
input length or other surface cues could move rankings, initialization
was not rescored on these probes, and all results use the same seed.

### Direct-practice positive control (seed 41)

One new scratch ROCm run kept the original model, tokenizer, optimizer,
256 updates and 524,288 training targets. Instead of ordinary replay
and the prose/trace lessons, all targets were drawn from study-authored
code/result completions with direct practice on both primitives.
Model Lab used its ordinary contiguous packing, not the original
document-isolated batches. This is a deliberately easier learnability
check, not a third representation arm or a one-variable causal ablation.

The generator produced 20,000 unique candidate documents (5,000 contrast
pairs per primitive) with a fixed shuffling seed. Model Lab consumed a
budget-bounded packed prefix. CPython verified both outcomes of every
contrast. Aliasing changes one binding and flips which label the second
iterator returns after advancing the first. Zip flips the correct count
between adjacent values from one to four and varies which argument is
shorter. Both candidates are offered for each side, and the answer is
omitted from the prefix. Full training texts, evaluation texts and the
loss-validation split do not overlap. Each score below is the number of
pairs where the correct answer strictly outranked the alternative in both
cases; ties do not pass.

| Panel | Alias at init | Alias at step 256 | Zip at init | Zip at step 256 |
| --- | ---: | ---: | ---: | ---: |
| Fresh cases, same format, disjoint numeric range for zip | 1/48 | 1/48 | 0/48 | 16/48 |
| Renamed bindings, disjoint numeric range for zip | 0/48 | 3/48 | 0/48 | 2/48 |
| Exploratory: fresh cases with training-range zip values | 1/48 | 0/48 | 0/48 | 12/48 |

Neither primitive exceeded 2 strict pairs on the first two panels at any
of the intermediate checkpoints (32, 64, 128). On the exploratory
training-range zip panel, 48/48 pairs shifted scores in the correct
direction at the endpoint, versus 25/48 at initialization, but only
12/48 crossed the decision boundary in both directions. The zip contrast
changes the shorter input's length and may also change the token count;
the shift is evidence of sensitivity in this restricted template, not
proof of executing the rule. Renamed bindings also change numeric range
on zip, so the drop cannot be attributed only to renaming. Alias remained
near its initialization behavior. Neither cleared the proposed 44/48
per-family gate on the first two panels, so no composition training was
launched and neither broader recipe changed.

Run ID: iterator-primitive-positive-seed41. Native full-checkpoint
verification passed at step 256. Weight SHA-256:
d83056c4dde3845910f531a429cf8dc5d20a869ea7df404a9d9b38c6a05b6f18.

### Matched rename, numeric-range, and copy probes (no retraining)

The direct-practice checkpoint and its own initialization were rescored
on CPU. For zip, a fresh block of 48 contrasts was crossed with two
identifier sets (training names or renamed) and two literal ranges
(two-digit training-range values or those same values plus 100).
Underlying list shapes, output choices, and which argument shortened
were fixed within each four-way block. Separately, 48 fresh alias
contrasts were matched on labels and correct choices with two easier
probes: read a fixed list index with no iterator, or repeat the value of
an explicitly assigned variable. CPython verified all 672 answers.
No full labeled row duplicates the training, validation, or prior
direct-practice evaluation panels. This is an exploratory, single-seed
ranking check; the original final transfer panel was not used.

| Probe | Strict pairs at init | Strict pairs at step 256 | Correct-direction shifts at step 256 |
| --- | ---: | ---: | ---: |
| Zip, original names and range | 0/48 | 15/48 | 48/48 |
| Zip, original names and shifted range | 0/48 | 16/48 | 33/48 |
| Zip, renamed and original range | 0/48 | 1/48 | 23/48 |
| Zip, renamed and shifted range | 0/48 | 0/48 | 22/48 |
| Aliasing | 0/48 | 1/48 | 21/48 |
| Fixed list index | 0/48 | 2/48 | 28/48 |
| Explicit value copy | 2/48 | 0/48 | 29/48 |

A strict pass requires the right answer to outrank its alternative on
both sides (ties fail). Directional counts use the same signed score
difference as above and are not counts of successful decisions.
Renaming had a much larger effect on strict zip scores in this panel
than changing the number range alone. A number-range change did reduce
the directional signal, even with the original names. Renaming may
also change tokenization or position; this does not isolate the internal
cause. Neither copy probe reliably passed, so alias failure cannot be
localized to state tracking alone. The copy query forms were not
explicitly practiced; their failure is not proof the architecture
cannot copy. There is no evidence here to justify the composition run
at this budget. Neither broader recipe changed.

Panel SHA-256:
31108a4453e6bbd6c0eeea5216ffb8d0bdca7cec262bc73d12a8dc96de754743.

### Copy-first ROCm control (seed 41)

A fresh run kept the same small model, tokenizer, optimizer, and 256
updates / 524,288 targets. The training set directly practiced two
code/result formats: select a named binding from four assignments, or
select one of four list elements by index. Target position and values
varied. There were 9,600 unique training documents, evenly split by
task, and 512 disjoint validation documents. The packed training store
had 421,930 tokens including boundaries; the target budget therefore
exceeded the size of one pass. There were no iterator training rows.

CPython verified the labels. On each of 384 held-out pairs, swapping two
values reverses which of the same two answer candidates is correct.
Full prefixes are disjoint from training and validation. Fresh cases
use new combinations of practiced names and output label strings;
the other cells replace names, label strings, or both. A pair counts
only if both rankings are correct with no tie.

| Test condition | Binding init / step 256 | List index init / step 256 |
| --- | ---: | ---: |
| Fresh combinations | 1 / 2 | 1 / 0 |
| Renamed variables | 1 / 0 | 0 / 0 |
| Held-out label strings | 0 / 0 | 2 / 1 |
| Renamed plus held-out strings | 3 / 0 | 0 / 1 |

Each cell has 48 pairs. The endpoint got 4/384 strict pairs, compared
with 8/384 at initialization. Individual two-choice accuracy was
386/768 at the endpoint. No cell passed more than one pair at update 64
or 128. A supplemental endpoint check on 96 exact training rows per
task ranked the correct answer on 53/96 bindings and 43/96 list
indexes (46/96 and 42/96 on separate validation rows). So the
paired failure is not confined to new variable names or label strings.
Ordinary validation loss reached 0.48514 nats/target, which did not
establish success on the answer behavior.

The pre-set advance condition was at least 44/48 strict pairs in each
copy cell. It did not pass, so the held-back iterator probe was not
scored and no further training launched. This is evidence about this
budget, objective and model, not a lower bound on the architecture.
Before returning to prose versus traces, a useful next diagnostic
would compare ordinary loss with answer-weighted loss on the same
copy corpus, optionally including a tiny fixed-set overfit check.
The broader recipes remain unchanged.

Run: iterator-copy-first-seed41. Full native verification passed for
the endpoint. Weight SHA-256:
2308354f0aed4cb480b13052cf3110d947f1ee05cc40e9651a89b8c7bfaa3e08.
Copy ranking panel SHA-256:
9ab300644cbaf8222579652a0b72c91d20d723177f21916154a11b3ad924af00.

### Matched copy-loss comparison and fixed-set check (seed 41)

The fixed-set check used answer-only supervision and 128 updates on a
32-row source. An audit of the packed windows found 21 rows with the
entire prompt and answer in one used window, one prompt cut at a window
boundary, and 10 rows beyond the full-block tail that were never exposed.
The model ranked the correct answer on 14/15 fully exposed bindings and
4/6 fully exposed list indexes (18/21 combined). The other 11 rows are
not part of that memorization claim. This shows some in-sample fit, not
perfect memorization under this schedule.

The full comparison used the exact 9,600 copy documents from the
previous run. A loss mask was declared using Model Lab's native
supervision path; the rendered texts, packed train and validation
arrays, and initial weights were identical between arms. The all-token
arm also reproduced the previous endpoint weights byte-for-byte.
Both arms ran 256 updates over the same seeded order of 1,024 blocks
(524,288 packed positions). All-token loss counted every target position;
answer-only loss counted 65,697 completion and end-of-document targets,
matching the count reconstructed from the packed mask and batch order.
Each prepared training block had at least one supervised target, so the
mask did not change the eligible block order.

| Endpoint probe | All-token loss | Answer-only loss |
| --- | ---: | ---: |
| Strict held-out answer-flip pairs | 4/384 | 5/384 |
| Individual held-out two-choice items | 386/768 | 384/768 |
| Supplemental seen bindings | 53/96 | 50/96 |
| Supplemental seen list indexes | 43/96 | 53/96 |

Both objectives remained near chance on individual choices and almost
never selected both correct answers in a pair. A one-pair strict
difference on one seed is not a meaningful rescue. The two ordinary
validation losses apply to different supervised positions and should
not be directly compared. The fixed-set check shows the pipeline can
fit some specific rows with repeated exposure, while focusing loss on
the answer alone did not make the broader 524K-position run generalize.
The held-back iterator transfer panel was not scored. No broader
recipe was changed.

All three endpoints passed native full-checkpoint verification.
Answer-only endpoint weight SHA-256:
314faf6c24ad8963a9035019178c7df68a5c99c855286c926a13dcc5f43cce47.
Full combined ranking panel SHA-256:
e0f11086a0c3a8178e91587de48ef9a84117f6976b381e8149f959c411eb4fdc.

### Copy capacity and exposure ladder (seed 41)

The same 9,600 copy documents were trained from scratch at 1,197,440,
4,524,800, and 9,982,080 model parameters. Depth and head dimension
were unchanged; width, FFN width, and head count increased together.
The same tokenizer, optimizer settings, seed, document order and
answer-plus-EOS supervision were used throughout. Unlike the earlier
contiguous runs, this ladder gives each document an isolated 64-slot
window. The pack audit retained all 9,600 training and 512 validation
rows with no padding supervised. Each width completed 2,048 updates,
65,536 row exposures and 360,673 supervised targets. The 4,194,304
allocated sequence slots include padding; the experiment matches data
exposure, not FLOPs. Comparing ladder widths is controlled; comparing
this ladder to the earlier run changes both isolation and dose.

Strict pair scores at the 2,048-update endpoint:

| Parameters | Fresh binding | Fresh index | Renamed binding | Renamed index | New labels, all cells | Seen individual |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1.20M | 7/48 | 4/48 | 10/48 | 6/48 | 0/192 | 129/192 |
| 4.52M | 47/48 | 43/48 | 12/48 | 34/48 | 9/192 | 189/192 |
| 9.98M | 12/48 | 27/48 | 5/48 | 23/48 | 6/192 | 158/192 |

Fresh and renamed columns use label strings that occur in training.
New-label columns aggregate both name conditions and both task families.
For a fixed trajectory subset (the same 96 familiar-label pairs at
every observation, including the endpoint), strict counts were:

| Parameters | 256 | 512 | 1,024 | 1,536 | 2,048 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1.20M | 13 | 7 | 7 | 11 | 14 |
| 4.52M | 9 | 6 | 11 | 60 | 61 |
| 9.98M | 5 | 4 | 10 | 23 | 37 |

For 4.52M, the same 96 seen-item subset rose from 57/96 at update
1,024 to 86/96 at 1,536 and 95/96 at 2,048. The mean signed change
in candidate-score difference on the 96 familiar-label pairs rose
from +0.015 to +0.843 to +1.806 nats per scored token across those
checkpoints. The ranking shift and near-transfer improvement are
therefore not solely an artifact of thresholding. The seen and
held-out gains overlap, rather than showing a sustained period of
near-perfect training fit followed much later by held-out learning.
This is not evidence of classic grokking. The 9.98M arm did not
outperform the 4.52M arm at matched exposure and this shared optimizer
schedule. The single-seed result supports width- and dose-dependent
learning in this setup, not a monotone capacity threshold. No arm
passed the broad transfer gate, and no iterator or curriculum run
was launched. Keep the original broader plans unchanged.

All three final checkpoints passed native full-state verification.
The trajectory panel SHA-256 is
ed4fac4f6ce404a16bce6376d5382fab7e991d2b9266379618775f839cd7d0fd.

### Two-seed replication and nearest-value-first curriculum

Seeds 43 and 47 replicated the 4.52M arm at 2,048 updates. Each
was paired with a scratch treatment with byte-identical initial
weights. The treatment moved rows with values nearer to the query
earlier within each task, only during the first 300 updates. Binding
and list-index task identity matched at every row slot. At update 300
the first-epoch row multiset is identical, and the remaining 55,936
row identities match in order. The token and supervision arrays were
audited against this row plan. The final answer-plus-EOS counts match
within each pair (360,689 and 360,681). Up to update 256 the treatment
has a different prefix of examples by design; supervised target
counts differ by 22 and 13, respectively, at that checkpoint.

Numbers below are strict both-correct pairs. Fresh uses familiar names
and labels in unseen examples. The other columns vary the names, the
answer label strings, or both. Each cell contains 96 pairs.

| Seed and arm | Fresh | Renamed | New labels | Both changed |
| --- | ---: | ---: | ---: | ---: |
| 41 baseline | 90 | 46 | 5 | 4 |
| 43 baseline | 68 | 42 | 4 | 5 |
| 43 order curriculum | 93 | 60 | 8 | 6 |
| 47 baseline | 93 | 57 | 9 | 3 |
| 47 order curriculum | 95 | 60 | 9 | 3 |

Fresh trajectory on the same fixed 48-pair subset at every checkpoint:

| Seed and arm | 256 | 512 | 1,024 | 1,536 | 2,048 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 43 baseline | 2 | 3 | 21 | 25 | 34 |
| 43 order curriculum | 23 | 5 | 31 | 46 | 46 |
| 47 baseline | 1 | 4 | 31 | 46 | 46 |
| 47 order curriculum | 23 | 8 | 39 | 46 | 48 |

Both treatments showed an initial lift in strict pairs and compatible
signed margins (fresh +0.72/+1.05 at step 256, versus -0.01/+0.02
for their baselines). Much of that lift had receded at 512. Both
treatments led at 1,024; the endpoint is the appropriate comparison
for durable improvement. Seed 47's baseline already approached the
ceiling in the familiar condition. Do not treat early gains alone as
evidence of earlier stable generalization or classic grokking.

The original new-label test is also an output-vocabulary shift:
11 of 12 label strings contain at least one token piece never used
in a supervised training answer. A separate exploratory panel used
new strings assembled entirely from trained answer pieces, with
equal token counts between candidate answers within each pair and
the same semantics across the name contrast. CPython verified the
answers. Performance is still limited even with this control:

| Seed and arm | Familiar names | Renamed |
| --- | ---: | ---: |
| 41 baseline | 34/96 | 12/96 |
| 43 baseline | 14/96 | 7/96 |
| 43 order curriculum | 39/96 | 14/96 |
| 47 baseline | 38/96 | 12/96 |
| 47 order curriculum | 39/96 | 16/96 |

The controlled result is for reordering one epoch, not for prose
versus traces or for arbitrary curricula. The recombined and original
new-label panels use different examples and should not be interpreted
as a causal estimate of the token-vocabulary effect. No arm passed
the broad transfer gate. The next discriminating intervention is a
matched label-diversity comparison at this width, with unseen label
strings formed from trained answer pieces locked before training.
A larger model is not yet warranted. No iterator composition was
launched. The four endpoints passed full checkpoint verification.

Recombined panel SHA-256:
7de15d88403c3c195680bc012f125eec72618ac414b51367451627c14546735c.

## Whole-label diversity: recognizing a value is not the same as emitting it

Teacher-free language controls at **4,524,800 parameters** on the 5900X
ROCm host. Two seeds (43, 47), each with a narrow and a wide arm. Model,
tokenizer, optimizer, initialization (same-seed checkpoint weight hash),
row shapes, task and query positions are matched. Each arm receives
65,536 examples over 2,048 updates: 4,194,304 window positions and
393,216 supervised answer/EOS targets. An audit of the native prepared
arrays verified identical supervision masks and the same multiset of
supervised token IDs in each aligned group of eight rows.

The labels have two token pieces separated by an underscore. In the
narrow arm each first piece has one fixed second piece (8 labels);
in the wide arm it can occur with six second pieces (48 labels). Each
piece has the same marginal exposure. The final two combinations per
first piece (16 whole labels) never occur in training prompts or answers.
The known-identifier and renamed-identifier versions are otherwise
identical. CPython validates the expected answer for each counterfactual
swap, and no evaluation program is an exact training prompt. Binding
and list-index controls contribute half the pairs in each cell.

**Strict pair accuracy at 2,048 updates.** Each entry is correct on
both sides of the value swap. Ranking chooses between two candidates
on the full set (96 pairs per cell). Greedy generation shows neither
candidate and scores the exact first-line answer (24 prespecified pairs
per cell, 12 tokens maximum). These are distinct measurements.

| Seed | Label support | Evaluation | Shared / known IDs | Shared / renamed IDs | New / known IDs | New / renamed IDs |
|---:|---|---|---:|---:|---:|---:|
| 43 | narrow | Rank | 96/96 | 49/96 | 96/96 | 48/96 |
| 43 | narrow | Greedy | 24/24 | 11/24 | 0/24 | 0/24 |
| 43 | wide | Rank | 96/96 | 56/96 | 87/96 | 53/96 |
| 43 | wide | Greedy | 24/24 | 9/24 | 3/24 | 0/24 |
| 47 | narrow | Rank | 96/96 | 34/96 | 88/96 | 33/96 |
| 47 | narrow | Greedy | 24/24 | 7/24 | 0/24 | 0/24 |
| 47 | wide | Rank | 96/96 | 50/96 | 70/96 | 34/96 |
| 47 | wide | Greedy | 24/24 | 12/24 | 0/24 | 0/24 |

All final checkpoints passed the native verifier. These outcomes only
describe direct Python binding/index probes with synthetic two-piece
values: they are not evidence of general code generation or iterator
state tracking. A separate dose/width comparison reuses the same
training pools and evaluation keys; a second pass is additional
exposure, not additional unique data. The locked ranking panel SHA-256
is `e002f39ccf8ec0216f5172e8a95e934b845a26fa8337db1f7bcd8b7a5423bc68`.

The narrow models can frequently pick the right novel string from two
choices without being able to emit it. With known variable names,
neither narrow model generated a single exact novel answer on the
greedy subset (0/48 items for each seed), even though the first piece
was correct on 48/48 and 43/48 items. The wide mixture generated 13/48
and 4/48 novel answers in that cell. The improvement in individual
answers did not translate into reliable paired generalization, and
all four arms scored 0/24 paired with both novel labels and renamed
identifiers. This separates two failure modes: finding/copying the
right value under a rename and producing previously unseen combinations
without candidates. Raising candidate rank alone does not solve either.

## Repeated practice, model width, and identifier diversity

At seed 43, crossed the same two label pools with widths 256 and 384
(4,524,800 and 9,982,080 parameters). All four trained for 4,096 updates
under the same horizon and AdamW schedule (0.001 peak, 0.0001 floor,
16 warmup steps). The second pass repeats the same pool in a new order,
not new examples. Endpoints all processed 786,432 supervised targets;
training invocations lasted 146–150 seconds on the same ROCm setup,
including setup and terminal outputs but excluding separate scoring.

| Width | Label support | New / known ID rank | New / renamed ID rank | New / known ID greedy | New / renamed ID greedy |
|---:|---|---:|---:|---:|---:|
| 256 | Narrow | 96/96 | 55/96 | 0/24 | 0/24 |
| 256 | Wide | 96/96 | 55/96 | 23/24 | 10/24 |
| 384 | Narrow | 96/96 | 51/96 | 0/24 | 0/24 |
| 384 | Wide | 92/96 | 62/96 | 19/24 | 8/24 |

At equal final exposure, the wider label pool improved actual generation
at both widths. The wider model did not improve the hard greedy metric
under this optimizer configuration, although its ranking was better
with the wide pool on the renamed cell. This width result is a
single-seed screen, not a capacity bound. The 4.5M wide run at the
previous 2,048-update horizon was 3/24 and 0/24 on those greedy cells;
the learning-rate schedule also changes with horizon, so the two final
checkpoints alone do not identify a pure exposure effect. Intermediate
ranking was scored at 2,048 for narrow and 2,304 for wide because of
different periodic checkpoint placement; those are not matched-step
comparisons.

The identifier follow-up keeps the wide label pool and the original
4.5M/2,048-update setup. In both arms half the examples use the
original identifiers and half are systematically renamed. This
modified half uses either eight fixed or 48 recombined two-piece
identifiers with matched rendered length. It leaves the locked
test identifiers unseen. Verification found identical packed
supervision masks and identical target token sequences in paired
arms, and CPython checked the renamed prompts.

| Seed | New identifier support | Shared / known ID greedy | New / known ID greedy | New / renamed ID rank | New / renamed ID greedy |
|---:|---|---:|---:|---:|---:|
| 43 | Fixed | 0/24 | 0/24 | 41/96 | 0/24 |
| 43 | Mixed | 5/24 | 0/24 | 43/96 | 0/24 |
| 47 | Fixed | 4/24 | 0/24 | 45/96 | 0/24 |
| 47 | Mixed | 7/24 | 0/24 | 52/96 | 0/24 |

The wider identifier pool helped ranking modestly relative to the
length-matched control, but neither mixture solved generation under
joint shift. Both sacrificed familiar-case performance relative to
the unmodified 2,048-update wide arms (24/24). The latter comparison
changes how much practice remains in the original naming styles and
does not isolate the effect of identifier diversity. None of these
results establish iterator-state composition.

### Second seed and within-run generation

The matched 4.5M pair repeated at seed 47 and 786,432 supervised
targets. Narrow vs wide, direct greedy generation was **0 vs 9/24**
for unseen values with familiar identifiers, and **0 vs 7/24** with
unseen values and renamed identifiers. At seed 43 these contrasts
were 0 vs 23/24 and 0 vs 10/24. The direction replicated, but
the magnitude varied substantially. On the same seed-43 4,096-update
wide run, scoring the earlier update-2,304 checkpoint gave
24/24 and 9/24 in these cells, versus 23/24 and 10/24 at the end.
The signal was already present by the earlier checkpoint and was
not a late jump in the second half. These trials test practice on
the same examples and do not measure the value of fresh examples.

### Fresh contexts versus replay and full-panel generation

The exposure control uses the wide label pool at 4.5M, seed 43, and
4,096 updates. The first 65,536 rows are identical. In the second half,
replay uses the same 65,536 examples in a new order; fresh uses 65,536
new distractor arrangements instead. It introduces neither new target
labels nor new identifier forms, and excludes evaluation prompts.
Paired packing retains the same supervised positions and answer token
IDs in both arms; each sees 786,432 supervised targets. Both final
checkpoints passed native verification. On the prespecified 24-pair
greedy subset, replay to fresh changed 23/24 to 22/24 for new values
with familiar identifiers, and 10/24 to 12/24 under joint shift. The
latter two-choice rank changed from 55/96 to 60/96.

All eight final checkpoints were then scored without candidates on all
384 locked pairs (768 prompts, 96 pairs per cell). Scores require
both answers exact on the first line with a 12-token limit. This is
the full panel from which the earlier greedy subset was drawn, not
an independent replication. The answer manifest SHA-256 is
`08c4b6bd312b0cb3f5ed3ec61a04edc6cf4f70848250f2311e86546985524a7e`.

| Parameters | Seed | Pool / second pass | Shared / known IDs | Shared / renamed IDs | New / known IDs | New / renamed IDs |
|---:|---:|---|---:|---:|---:|---:|
| 4.5M | 43 | Narrow | 96/96 | 41/96 | 0/96 | 0/96 |
| 4.5M | 43 | Wide | 96/96 | 44/96 | 95/96 | 43/96 |
| 4.5M | 47 | Narrow | 96/96 | 34/96 | 0/96 | 0/96 |
| 4.5M | 47 | Wide | 96/96 | 48/96 | 41/96 | 24/96 |
| 10M | 43 | Narrow | 96/96 | 38/96 | 0/96 | 0/96 |
| 10M | 43 | Wide | 96/96 | 51/96 | 84/96 | 33/96 |
| 4.5M | 43 | Wide, replay control | 96/96 | 44/96 | 95/96 | 43/96 |
| 4.5M | 43 | Wide, fresh distractors | 96/96 | 47/96 | 93/96 | 45/96 |

Under a matched token budget, coverage of actual value combinations
was the clearest lever for generating withheld combinations. The
same-direction 4.5M seed replication shows substantial variability
in effect size, and applying both value and identifier shifts still
breaks most pairs. A wider model at the shared optimizer settings
did not improve joint strict generation in the one seed tested.
The fresh second pass changed the joint score by only two pairs
with a slight loss on the familiar-identifier cell; this one-seed
control tests distractor variation, not useful unique data in
general. It does not establish an exposure threshold or rule out
a benefit from better task-relevant data or larger models.

No arm met the joint-generation gate (77/96 strict pairs), so this
is evidence for limited value recombination on direct lookup, not for
iterator composition or a reason to increase width again on the
same probe. The next discriminating experiment is a direct,
CPython-checked iterator-state positive control with seen-template,
unseen-value, renamed-identifier, and withheld-program evaluations.
Separate directly taught subskills from composition; compare a
state-annotation mixture with an exposure-matched control before
scaling based on the transfer result. The wider Python-semantics
training pair is separate and was not run here.


## Direct iterator-state positive control

Two independent 4,524,800-parameter runs (seeds 43 and 47) trained
from scratch on ROCm for 2,048 updates each, with the same 305,832
supervised targets per run. Each training set used 32,768 distinct
prompts, split approximately evenly across predicting the next
iterator index, retrieving a list value at a supplied index, and
predicting the next value with no index supplied. The training code
used one direct template, 48 two-piece labels, four sets of variable
names, and one or two advances. This is a directly supervised positive
control, not a matched comparison of enrichment against plain code.

CPython verified 288 alias-versus-independent pairs. Each pair changes
one binding, which changes the next cursor and expected value. Both
answers must be right to pass a pair. The three families are direct
binding before advancing, binding after advancing, and aliasing through
a third variable. The latter two templates were never trained. Each
family crosses familiar vs. withheld value combinations and familiar
vs. renamed variables; all exact evaluation prompts were excluded from
training and validation. The cursor score checks the raw first token
(stripped of spacing) against the tokenizer-verified single-token
answer: the generic exact-text scorer also expects a terminator and
flags one-token completions as incomplete. Value scoring uses exact
first-line output under a 12-token budget. No answer choices are shown.

Each cell below gives strict passes out of 24 pairs as
**cursor / correct index supplied / next value without a hint**.

| Code family | Values | Names | Seed 43 | Seed 47 |
|---|---|---|---:|---:|
| direct | known | familiar | 24 / 24 / 24 | 24 / 24 / 24 |
| direct | known | renamed | 0 / 0 / 0 | 0 / 0 / 0 |
| direct | novel | familiar | 24 / 24 / 24 | 24 / 24 / 24 |
| direct | novel | renamed | 0 / 0 / 0 | 0 / 0 / 0 |
| late | known | familiar | 10 / 15 / 12 | 0 / 7 / 17 |
| late | known | renamed | 1 / 0 / 0 | 7 / 0 / 0 |
| late | novel | familiar | 10 / 16 / 12 | 0 / 9 / 14 |
| late | novel | renamed | 0 / 0 / 0 | 7 / 0 / 0 |
| chain | known | familiar | 5 / 0 / 0 | 0 / 2 / 0 |
| chain | known | renamed | 1 / 1 / 0 | 0 / 0 / 0 |
| chain | novel | familiar | 4 / 0 / 0 | 0 / 2 / 0 |
| chain | novel | renamed | 0 / 0 / 0 | 0 / 0 / 0 |

On direct code with familiar names, both seeds generalize to unseen
value combinations (24/24 without hints). Moving a binding after the
advance gives some no-hint transfer with familiar names; neither seed
gets a single complete pair through a third alias or after renaming.
On the late template, seed 43 passes both component prompts but fails
the no-hint answer on six pairs (three familiar-value and three
novel-value). Seed 47 shows the opposite aggregate pattern on that
template: it sometimes gives the right value but fails the explicit
cursor prompt. These views do not consistently identify a separable
composition failure.

Crucially, changing only the supplied index to the other side's
cursor yielded **0/288** pairs that followed the supplied index in
either seed. On direct code with familiar names, the response still
matched the true next values on **25/48** pairs for seed 43 and
**48/48** for seed 47. Thus success with a correct hint does not
establish index-conditioned copying. The next discriminating control
is to vary the requested index independently of iterator state during
training and verify the answer flips when only that index changes.
Cross this with name/order variation and keep a separate structural
holdout. These results show narrow learned behavior and partial
transfer, not a model capacity ceiling or general Python ability.

Both final checkpoints passed full native integrity verification.
Answer manifest SHA-256:
- cursor: `f763c6e5420140c9feeb963283178b790462e1a39fa05bd41041d60674f9334b`
- oracle: `c743debc81dd2255ac739d8c03d7d2175ccca58dd2bffd496f32a20f3d690055`
- end: `ebaa62412280b973aac0b3f8d669cc4ffbffe47e56cd3c5dc9097868e3449d01`
- wrong_oracle: `356986c1c7862c09fd9cc68a71fd852a721436ffab5b2f660bce6206ad1a8947`

## Independent requested-index training

Can the model learn to obey a supplied list index even when that index
disagrees with the iterator's next position, and does it help when the
index is not supplied?

Two scratch 4,524,800-parameter arms per seed (43 and 47) ran on ROCm
with matching initial weights within each seed, identical packed
supervision masks, and 2,048 updates / 305,824 supervised targets
per run. Each arm used 32,768 unique prompts over two passes.
Both arms used the same programs and the same 10,924 cursor and 10,924
unhinted next-value examples. For the other 10,920 examples, the tied
arm always requested the true cursor; the independent arm requested
each index (0, 1, 2) approximately equally at each cursor state.
Rotating list values balanced the answer-token multiset. Per-row token
lengths matched. A separate 384-example set was used for validation.

CPython supplied the answers. Each held-out view has 288 strict pairs
(576 prompts). Both sides must be correct: only the requested index
changes in the index view; only the alias/independent binding choice
changes in the cursor and unhinted views. The late family binds after
the advance; the third-alias chain is held out as a program family.
Novel values recombine seen pieces into unseen complete strings.
Renamed prompts use held-out identifier sets. Cursor was scored on the
exact first token, and values on the native exact first-line result.

Each cell reports **cursor / requested index / unhinted value**,
with 24 pairs per view.

| Family | Values | Names | Tied 43 | Independent 43 | Tied 47 | Independent 47 |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| direct | known | familiar | 24 / 0 / 24 | 24 / 4 / 24 | 24 / 0 / 24 | 24 / 0 / 24 |
| direct | known | renamed | 0 / 0 / 0 | 0 / 1 / 1 | 0 / 0 / 0 | 0 / 0 / 0 |
| direct | novel | familiar | 24 / 0 / 24 | 24 / 0 / 20 | 24 / 0 / 24 | 24 / 0 / 19 |
| direct | novel | renamed | 0 / 0 / 4 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 |
| late | known | familiar | 24 / 0 / 24 | 24 / 9 / 24 | 24 / 0 / 24 | 24 / 0 / 24 |
| late | known | renamed | 0 / 0 / 0 | 0 / 3 / 0 | 0 / 0 / 0 | 0 / 0 / 0 |
| late | novel | familiar | 24 / 0 / 24 | 24 / 0 / 19 | 24 / 0 / 24 | 24 / 0 / 21 |
| late | novel | renamed | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 |
| chain | known | familiar | 4 / 0 / 0 | 5 / 6 / 0 | 6 / 0 / 0 | 3 / 0 / 0 |
| chain | known | renamed | 0 / 0 / 0 | 3 / 2 / 0 | 0 / 0 / 0 | 0 / 0 / 0 |
| chain | novel | familiar | 4 / 0 / 0 | 5 / 0 / 0 | 6 / 0 / 0 | 3 / 0 / 0 |
| chain | novel | renamed | 0 / 0 / 0 | 3 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 1 |

Independent-index supervision produced **25/288** correct index pairs
for seed 43 versus **0/288** tied, but **0/288** for both arms in seed
47. Neither seed passed any index pair with a novel value. The ability
to follow the supplied index did not replicate.

Without a hint, the familiar-name direct and late templates with
known values stayed at **48/48** in all four runs. With familiar names
and novel values, both tied runs scored **48/48** across those two
templates, versus **39/48** and **40/48** after independent-index
training. Each arm/seed passed at most one unhinted chain pair and at
most four unhinted renamed pairs. The intervention did not improve
unhinted transfer under these conditions; this does not establish a
capacity limit or tell us how the model represented the iterator.

A useful next control is lookup-only training, holding out names and
value combinations, followed by a matched mixture comparison only if
lookup itself replicates. This separates failure to learn the lookup
from interference with the iterator tasks.

All four terminal checkpoints passed full native integrity
verification. Answer-manifest SHA-256:
- cursor: `8ca60e99c589c35dca1cdeb585382376b85d03e0614677050d894c472adf5d76`
- index: `a2925f3df483fc2a99371806ac083462e7b7c1d6e5f2524265fe776cfe5c470a`
- end: `acab57aad75b072e7751c240b7d4c3a68afb2fc9822191e16c60177ae3202ce9`


## Standalone list lookup

This positive control kept the same program context and index question
as the independent-index arm, but trained only on requested-index
answers. It did not train on cursor prediction or unhinted next values.
Both 4,524,800-parameter models started from the same initial weights
as their respective mixture runs (seeds 43 and 47). Across two passes
each saw 32,768 unique lookup prompts, including all 10,920 lookup
prompts from its earlier independent-index arm plus 21,848 new,
CPython-checked prompts. Requested indices 0/1/2 appeared
10,944/10,944/10,880 times per pass. Training and the separate
384-example validation set excluded exact programs on the final panel.
The optimizer, tokenizer, and 2,048-update schedule stayed fixed.
The number of lookup examples and supervised targets did not: the
standalone runs saw 393,216 supervised targets instead of 305,824.

Scoring reused the locked 288-pair requested-index panel above.
Only the requested index changes within each pair. Both answers must
match the CPython answer using the native exact first-line scorer.
Step 768 was used instead of 1,024 because it was the closest
checkpoint retained by both runs, selected before scoring. All four
scored checkpoints passed full native integrity verification.

| Seed | Step | Supervised targets | Strict pairs / 288 | Individual prompts / 576 |
| --- | ---: | ---: | ---: | ---: |
| 43 | 768 | 147,456 | 1 | 138 |
| 43 | 2048 | 393,216 | 60 | 250 |
| 47 | 768 | 147,456 | 33 | 154 |
| 47 | 2048 | 393,216 | 159 | 399 |

Final strict pairs by slice (24 pairs per cell):

| Family | Values | Names | Seed 43 | Seed 47 |
| --- | --- | --- | ---: | ---: |
| direct | known | familiar | 8 | 24 |
| direct | known | renamed | 1 | 0 |
| direct | novel | familiar | 9 | 24 |
| direct | novel | renamed | 3 | 3 |
| late | known | familiar | 11 | 24 |
| late | known | renamed | 1 | 5 |
| late | novel | familiar | 10 | 24 |
| late | novel | renamed | 0 | 5 |
| chain | known | familiar | 9 | 23 |
| chain | known | renamed | 0 | 5 |
| chain | novel | familiar | 6 | 21 |
| chain | novel | renamed | 2 | 1 |

Both seeds improved over the previous independent-index mixture
(**25 to 60/288** and **0 to 159/288**). At the endpoint,
direct and late templates scored **43/192** and **109/192**;
the unseen third-alias chain scored **17/96** and **50/96**.
For novel values under familiar names the direct and late templates
scored **19/48** and **48/48**; the held-out chain scored **6/24**
and **21/24**. Renaming remained the bigger problem: across all
families **53/144** and **140/144** with familiar names fell to
**7/144** and **19/144** with held-out names.

The lookup behavior can appear at this size, including transfer to
new value combinations, but its strength is seed-dependent and
does not reliably survive renaming. The supplied-index control
does not measure unhinted iterator-state inference. It also does not
separate lookup exposure from interference by the other objectives.
A within-program rename test with matched token lengths would isolate
identifier sensitivity before another mixture comparison.


## Token-position-matched renaming

The earlier familiar and renamed slices did not share exact programs.
This eval-only comparison uses the same two verified standalone
lookup endpoints at step 2,048, with no training or checkpoint edits.
There are 192 fresh programs, balanced over direct, late, and unseen
third-alias families and known versus novel value combinations
(32 per cell). For each program we independently score two different
requested indices in the familiar-name version and in an otherwise
identical version with unseen names. CPython verifies the same
answers across name versions and different answers across the two
indices. Both indices must be answered correctly for a strict pass.

The 768 prompts exclude exact programs in either seed's training,
development validation, and the prior index panel. Replacements span
277 distinct identifiers not used as variable names in training.
The original tokenizer must give the same absolute token slots for
each identifier role and identical token IDs elsewhere, including
the query and list contents outside identifier spans. No padding or
token shifts are introduced. This tests the subset of renames with
matching token positions, not arbitrary identifier lengths.

| Family | Values | Seed 43 familiar → renamed | Seed 47 familiar → renamed |
| --- | --- | ---: | ---: |
| direct | known | 10 → 8 / 32 | 32 → 13 / 32 |
| direct | novel | 12 → 7 / 32 | 32 → 18 / 32 |
| late | known | 6 → 3 / 32 | 32 → 16 / 32 |
| late | novel | 9 → 7 / 32 | 32 → 16 / 32 |
| chain | known | 13 → 13 / 32 | 28 → 20 / 32 |
| chain | novel | 11 → 6 / 32 | 28 → 20 / 32 |

Overall: **61 → 44/192** (seed 43) and **184 → 103/192**
(seed 47). The paired changes were 17 and 81 previously correct
pairs lost, respectively, with no new strict passes after renaming.
Seed 47 stayed at **64/64** on novel values with familiar names
across direct and late programs but retained only **34/64**
after renaming those same programs. It still passed **40/64** on
renamed chains. Renaming hurt without moving the tokens, but lookup
was not wholly dependent on the familiar names. This does not
identify the internal mechanism or imply a parameter ceiling.

Next test: use a fixed number of the same underlying programs and
two matched lookup curricula, training with the original names in
one arm and varying names in the other. Hold out a separate set of
identifier strings and keep the training budgets and seeds matched.

Answer-manifest SHA-256: `ca422e1e935c3a308876ad7160c15a43fbeeb76987ad5cac74e98b7ffb54c417`


## Identifier diversity across model sizes

Eight scratch ROCm runs cross 4,524,800 and 9,982,080 parameters,
seeds 43 and 47, and fixed versus varied identifiers. The 5-layer
larger model increases width 256 to 384, heads 8 to 12, and FFN width
768 to 1,152. This is a width-and-head scaling comparison at equal
target exposure, not equal training FLOPs or an optimized size sweep.
Initial weights match between arms within size and seed.

Both arms use the same 32,768 underlying programs, order, values,
requested indices, and CPython answers. Only name spellings vary;
identifier token slots and all other token IDs match. The varied
arm uses 294 new training names; the evaluation uses a disjoint
81-name pool. The original list name is always replaced in the
varied arm; other names may be retained where a matching replacement
is unavailable. Canonicalizing variable names excludes duplicate
programs and matches to development/evaluation programs. Native
packed supervision masks are identical: 196,608 answer targets per
pass and 393,216 total over 2,048 updates.

The held-out panel uses the same 192 underlying programs as the
rename control and new position-matched renamed variants. A pair
passes only if changing the requested index produces both correct
answers. The 128 exact training prompts are a separate, single-answer
measure; a high score there cannot distinguish memorization from
learning the rule. They come from the first 128 source rows, so this
measure describes that probe, not full-corpus recall.

| Params | Seed | Names in training | Step | Exact train /128 | Familiar /192 | Unseen names /192 | Both name variants /192 | Unseen names + novel values /96 | Unseen names + novel values + new chain /32 |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4.52M | 43 | fixed | 512 | 14 | 1 | 1 | 1 | 0 | 0 |
| 4.52M | 43 | fixed | 1024 | 109 | 67 | 68 | 63 | 6 | 2 |
| 4.52M | 43 | fixed | 1536 | 108 | 77 | 70 | 67 | 5 | 3 |
| 4.52M | 43 | fixed | 2048 | 127 | 100 | 92 | 91 | 9 | 4 |
| 4.52M | 43 | varied | 512 | 20 | 0 | 0 | 0 | 0 | 0 |
| 4.52M | 43 | varied | 1024 | 118 | 127 | 119 | 115 | 54 | 13 |
| 4.52M | 43 | varied | 1536 | 125 | 165 | 163 | 160 | 77 | 22 |
| 4.52M | 43 | varied | 2048 | 127 | 175 | 166 | 166 | 79 | 22 |
| 4.52M | 47 | fixed | 512 | 29 | 0 | 0 | 0 | 0 | 0 |
| 4.52M | 47 | fixed | 1024 | 113 | 128 | 108 | 105 | 51 | 15 |
| 4.52M | 47 | fixed | 1536 | 128 | 181 | 165 | 165 | 83 | 24 |
| 4.52M | 47 | fixed | 2048 | 128 | 181 | 156 | 156 | 81 | 24 |
| 4.52M | 47 | varied | 512 | 50 | 18 | 18 | 17 | 0 | 0 |
| 4.52M | 47 | varied | 1024 | 63 | 29 | 27 | 27 | 0 | 0 |
| 4.52M | 47 | varied | 1536 | 111 | 71 | 70 | 65 | 1 | 0 |
| 4.52M | 47 | varied | 2048 | 122 | 132 | 128 | 124 | 42 | 14 |
| 9.98M | 43 | fixed | 512 | 43 | 3 | 2 | 1 | 0 | 0 |
| 9.98M | 43 | fixed | 1024 | 104 | 64 | 47 | 44 | 2 | 1 |
| 9.98M | 43 | fixed | 1536 | 128 | 101 | 79 | 78 | 14 | 2 |
| 9.98M | 43 | fixed | 2048 | 128 | 109 | 88 | 87 | 19 | 2 |
| 9.98M | 43 | varied | 512 | 90 | 37 | 42 | 35 | 4 | 3 |
| 9.98M | 43 | varied | 1024 | 125 | 97 | 94 | 89 | 19 | 3 |
| 9.98M | 43 | varied | 1536 | 127 | 132 | 130 | 121 | 51 | 10 |
| 9.98M | 43 | varied | 2048 | 128 | 146 | 144 | 138 | 62 | 17 |
| 9.98M | 47 | fixed | 512 | 27 | 1 | 1 | 1 | 0 | 0 |
| 9.98M | 47 | fixed | 1024 | 80 | 46 | 46 | 44 | 0 | 0 |
| 9.98M | 47 | fixed | 1536 | 110 | 70 | 65 | 57 | 7 | 1 |
| 9.98M | 47 | fixed | 2048 | 120 | 95 | 76 | 73 | 14 | 4 |
| 9.98M | 47 | varied | 512 | 98 | 63 | 62 | 53 | 10 | 1 |
| 9.98M | 47 | varied | 1024 | 127 | 154 | 162 | 152 | 76 | 18 |
| 9.98M | 47 | varied | 1536 | 128 | 167 | 169 | 165 | 82 | 20 |
| 9.98M | 47 | varied | 2048 | 128 | 166 | 169 | 165 | 85 | 21 |

At 4.52M, varied names improved held-out-name strict pairs for seed 43
(**92→166/192**) but hurt seed 47 (**156→128/192**). Seed 43 got the
same 127/128 exact training prompts in both arms despite the transfer
gap. At 9.98M both seeds improved (**88→144** and **76→169/192**).
That gain was already visible at step 512 (**2→42** and **1→62/192**);
at 4.52M it was not consistent across time and seeds. With varied
names, scaling from 4.52M to 9.98M improved seed 47 at the endpoint
but hurt seed 43. Scaling alone is not a monotonic fix in these runs.

Even the stronger 9.98M varied run got just **21/32** on the combined
unseen-name, novel-value, held-out-chain slice. The test is about
following an explicitly supplied list index, not about inferring
iterator state unaided. Two seeds are insufficient to establish a
universal diversity or scaling result. The next bounded comparison
reuses these endpoints and adds a 50% replacement arm at both widths.
That tests whether keeping some original spellings retains the gain
without the regressions of full replacement.

Shared transfer-manifest SHA-256: f863ef4c4af9a92919e03f26f889d73661369b1c89a6b4f25f0ae4b77ac8be4d


## Half-dose name diversity

The 50% arm reuses the same 32,768 ordered programs and answers. It
takes the renamed version of exactly half the rows in each of 48
strata (original list name, program shape/length, requested index).
Packed supervision masks match the 0% arm exactly, and initial
weights match within each size and seed. Same 393,216 supervised
targets, four checkpoints, and shared held-out panel. The exact
training-item score uses each arm's own rendering of the same
128 selected underlying rows.

| Params | Seed | Step | Exact train /128 | Familiar /192 | Unseen names /192 | Both name variants /192 | Unseen names + novel values /96 | Unseen names + novel values + new chain /32 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4.52M | 43 | 512 | 14 | 0 | 0 | 0 | 0 | 0 |
| 4.52M | 43 | 1024 | 30 | 0 | 1 | 0 | 0 | 0 |
| 4.52M | 43 | 1536 | 96 | 52 | 52 | 49 | 0 | 0 |
| 4.52M | 43 | 2048 | 119 | 75 | 73 | 73 | 2 | 1 |
| 4.52M | 47 | 512 | 24 | 0 | 0 | 0 | 0 | 0 |
| 4.52M | 47 | 1024 | 81 | 38 | 39 | 35 | 0 | 0 |
| 4.52M | 47 | 1536 | 117 | 95 | 92 | 89 | 14 | 6 |
| 4.52M | 47 | 2048 | 124 | 124 | 125 | 120 | 38 | 10 |
| 9.98M | 43 | 512 | 28 | 0 | 0 | 0 | 0 | 0 |
| 9.98M | 43 | 1024 | 75 | 46 | 44 | 42 | 16 | 3 |
| 9.98M | 43 | 1536 | 126 | 177 | 174 | 173 | 87 | 25 |
| 9.98M | 43 | 2048 | 127 | 183 | 179 | 178 | 90 | 27 |
| 9.98M | 47 | 512 | 26 | 0 | 0 | 0 | 0 | 0 |
| 9.98M | 47 | 1024 | 96 | 51 | 47 | 46 | 2 | 1 |
| 9.98M | 47 | 1536 | 102 | 60 | 56 | 55 | 2 | 2 |
| 9.98M | 47 | 2048 | 109 | 70 | 69 | 67 | 2 | 1 |

Endpoint strict held-out-name scores, ordered **0% / 50% / 100%**:

| Params | Seed | Unseen names /192 | Unseen names + novel values + new chain /32 |
| --- | ---: | ---: | ---: |
| 4.52M | 43 | 92 / 73 / 166 | 4 / 1 / 22 |
| 4.52M | 47 | 156 / 125 / 128 | 24 / 10 / 14 |
| 9.98M | 43 | 88 / 179 / 144 | 2 / 27 / 17 |
| 9.98M | 47 | 76 / 69 / 169 | 4 / 1 / 21 |

The halfway mixture did not reliably interpolate between the
endpoints. At 9.98M it produced the best endpoint on the hardest
slice (27/32, seed 43), but the other seed fell to 1/32. Full
variation is the only dose tested here that improved both 9.98M
seeds over fixed names. It also showed earlier gains: at step 512
the two 100% arms already passed 42 and 62/192 unseen-name pairs,
while both 50% arms passed zero. A single matched data draw with two
initializations cannot tell us whether the reversal is a stable
training-distribution interaction. Do not choose 50% from the one
best run or infer a monotonic dose curve.

This changes the fraction of rows carrying an alternate spelling,
not supervision weights or the density of deliberately paired
answer-changing examples. The separate familiar-role swap uses
existing weights to test whether the model relies on a particular
name filling a role.


## Familiar identifier role swap

A separate eval-only diagnostic used 96 fresh, canonically held-out
programs. Each program had three presentations: original names,
a consistent exchange of the list name "data" and iterator name "x",
and two held-out spellings in those same positions. The other names,
program, answers and two requested indices were unchanged. CPython
verified answers; the tokenizer verified the same name-role token
slots and all non-name token IDs. Only this familiar list-to-iterator
exchange worked across all three program families without shifting
positions. The original spellings are familiar by design for the
0% and 50% arms, not necessarily for 100%.

All twelve existing endpoint checkpoints verified; no training.

| Params | Seed | Name variation | Original /96 | Swap /96 | New spellings /96 | Swap losses / gains | New spelling losses / gains |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4.52M | 43 | 0% | 59 | 59 | 54 | 2 / 2 | 6 / 1 |
| 4.52M | 43 | 50% | 40 | 42 | 38 | 0 / 2 | 3 / 1 |
| 4.52M | 43 | 100% | 94 | 94 | 94 | 0 / 0 | 0 / 0 |
| 4.52M | 47 | 0% | 94 | 94 | 75 | 0 / 0 | 19 / 0 |
| 4.52M | 47 | 50% | 79 | 78 | 78 | 4 / 3 | 1 / 0 |
| 4.52M | 47 | 100% | 71 | 70 | 72 | 1 / 0 | 0 / 1 |
| 9.98M | 43 | 0% | 59 | 55 | 49 | 4 / 0 | 10 / 0 |
| 9.98M | 43 | 50% | 96 | 96 | 96 | 0 / 0 | 0 / 0 |
| 9.98M | 43 | 100% | 71 | 71 | 71 | 1 / 1 | 1 / 1 |
| 9.98M | 47 | 0% | 54 | 50 | 50 | 5 / 1 | 6 / 2 |
| 9.98M | 47 | 50% | 43 | 39 | 42 | 5 / 1 | 1 / 0 |
| 9.98M | 47 | 100% | 91 | 91 | 91 | 1 / 1 | 0 / 0 |

Across the twelve checkpoints, exchanging the two spellings changed
the strict total by at most four pairs in either direction. In the
4.52M fixed seed 47, the original and swapped versions both passed
94/96 with no paired losses, while the new spellings lost 19 pairs.
In the 9.98M full-variation arms, all three totals matched within each
seed, but some individual outcomes moved. This argues against a
strong dependency on that specific familiar name carrying a fixed
role, and makes new-spelling robustness a better target than
role balancing alone. It does not identify a token-level mechanism
or generalize to untested identifiers, contexts or token lengths.

Manifest SHA-256: a13771ca70ec42cd5fd6d26880b8a3d4d3f46c3fbdcf392e8ff180edec56913d


## Answer-changing pair proximity

Four 9.98M scratch runs use the same 16,384 programs, with two
distinct CPython-verified requested indices and answers per program.
Each arm sees the same 32,768 rows twice, with matching initial
weights within seed, 2,048 updates, and 393,216 supervised targets.
The multiset is identical within 512-row blocks. In the near arm the
two versions share a 32-row update; in the far arm the partner is
eight updates away. Rows are isolated contexts and optimized with
the same token loss, so neither sees both versions in its prompt.

**Invalid first attempt.** Model Lab shuffles packed rows again when
sampling updates. File order alone delivered only 11 and 19
co-batched pairs (of 16,384 each pass) for seed 43 near versus 9 and
15 far, and 16 and 14 near versus 15 and 15 far for seed 47. The first
runs are retained for audit and excluded from the comparison.
The correction materializes both passes and inverse-permutes the
prepared rows using the exact runtime sampler. Verification walked
every actual batch position, confirmed exact source input IDs and
answer masks, and found **32,768 vs 0** co-batched pair occurrences
per near/far run.

| Seed | Partner | Step | Exact train /128 | Familiar /192 | Held-out names /192 | Both names /192 | Held-out names + novel values /96 | Held-out names + novel values + chain /32 |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 43 | far | 512 | 69 | 26 | 25 | 25 | 0 | 0 |
| 43 | far | 1024 | 68 | 34 | 35 | 31 | 0 | 0 |
| 43 | far | 1536 | 95 | 54 | 54 | 52 | 0 | 0 |
| 43 | far | 2048 | 126 | 142 | 141 | 139 | 50 | 16 |
| 43 | near | 512 | 60 | 8 | 8 | 8 | 0 | 0 |
| 43 | near | 1024 | 68 | 11 | 10 | 10 | 0 | 0 |
| 43 | near | 1536 | 71 | 14 | 12 | 12 | 0 | 0 |
| 43 | near | 2048 | 72 | 13 | 13 | 11 | 0 | 0 |
| 47 | far | 512 | 34 | 1 | 1 | 1 | 0 | 0 |
| 47 | far | 1024 | 117 | 109 | 107 | 106 | 25 | 7 |
| 47 | far | 1536 | 127 | 122 | 120 | 117 | 31 | 7 |
| 47 | far | 2048 | 128 | 138 | 135 | 135 | 41 | 9 |
| 47 | near | 512 | 88 | 63 | 60 | 58 | 3 | 2 |
| 47 | near | 1024 | 114 | 117 | 119 | 115 | 37 | 11 |
| 47 | near | 1536 | 127 | 159 | 161 | 158 | 67 | 18 |
| 47 | near | 2048 | 127 | 165 | 162 | 162 | 67 | 19 |

Co-batching did not reliably improve transfer. On held-out names
the near arm finished **13 vs 141/192** for seed 43, but
**162 vs 135/192** for seed 47. The exact-training probe for seed 43
also fell (72 vs 126/128), suggesting a broader learning failure
under this setup rather than just worse generalization. Seed 47
finished at 127 vs 128/128 on the same training probe and was ahead
on renamed programs from step 512. These results apply to local
clustering under independent token loss. They do not test adding
more distinct contrasts or supplying an explicit pairwise loss.


## Dictionary overwrite and irrelevant writes

This changes the Python behavior being tested, not the model size. Four
scratch runs use 9,982,080 parameters, two matched initialization seeds
(43 and 47), and two passes over 32,768 aligned, CPython-verified programs.
Both arms train on direct assignment only. In the shortcut arm the final
write always targets the queried key. In the balanced arm 16,352 of
32,768 final writes target the other key. The first and last written values
are exchanged across two-row groups so the answer multiset is identical.
The native packed supervision masks match elementwise (196,608 targets
per pass), and all 16 scored checkpoints report the expected target count
(393,216 per run at 2,048 updates). Initial weight files match within each
seed. No other mix or architecture change was tested.

The independently generated evaluation set has 256 fresh triples, 16
per cell of direct/alias, familiar/unseen spelling, practiced/novel whole
value labels, and assignment/untrained dictionary update method. A flip
requires correct answers on both sides of changing the final write's key.
An invariant requires correct answers on both versions that write the
irrelevant key with different values. Joint requires all three. A separate
128-row probe scores exact training examples; some labels necessarily
differ between arms. A correct answer on one row is not triple success.

| Seed | Arm | Update | Exact train /128 | Flip /256 | Invariant /256 | Joint /256 |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 43 | shortcut | 512 | 128 | 0 | 0 | 0 |
| 43 | shortcut | 1024 | 128 | 0 | 0 | 0 |
| 43 | shortcut | 1536 | 128 | 0 | 0 | 0 |
| 43 | shortcut | 2048 | 128 | 0 | 0 | 0 |
| 43 | balanced | 512 | 44 | 0 | 17 | 0 |
| 43 | balanced | 1024 | 45 | 0 | 8 | 0 |
| 43 | balanced | 1536 | 54 | 0 | 12 | 0 |
| 43 | balanced | 2048 | 51 | 1 | 9 | 1 |
| 47 | shortcut | 512 | 128 | 0 | 0 | 0 |
| 47 | shortcut | 1024 | 128 | 0 | 0 | 0 |
| 47 | shortcut | 1536 | 128 | 0 | 0 | 0 |
| 47 | shortcut | 2048 | 128 | 0 | 0 | 0 |
| 47 | balanced | 512 | 45 | 0 | 11 | 0 |
| 47 | balanced | 1024 | 46 | 0 | 8 | 0 |
| 47 | balanced | 1536 | 52 | 0 | 11 | 0 |
| 47 | balanced | 2048 | 65 | 0 | 8 | 0 |

### Terminal joint scores by held-out slice

The slices overlap; each single-axis slice is 128 triples. The
direct/familiar/practiced/assignment cell is the simplest 16-triple slice.

| Seed | Arm | Simplest /16 | Direct /128 | Alias /128 | Unseen name /128 | Novel value /128 | Update syntax /128 |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 43 | shortcut | 0 | 0 | 0 | 0 | 0 | 0 |
| 43 | balanced | 1 | 1 | 0 | 0 | 0 | 0 |
| 47 | shortcut | 0 | 0 | 0 | 0 | 0 | 0 |
| 47 | balanced | 0 | 0 | 0 | 0 | 0 | 0 |

### What the checkpoints actually returned

In the simplest held-out slice, count exactly which of the two written
values the model returned, whether or not that value was correct.
These counts only use the relevant and original irrelevant members (16
each), not the third member of each triple.

| Seed | Arm | Final key | First value | Last value | Other |
| ---: | --- | --- | ---: | ---: | ---: |
| 43 | shortcut | relevant | 0 | 16 | 0 |
| 43 | shortcut | irrelevant | 0 | 16 | 0 |
| 43 | balanced | relevant | 7 | 8 | 1 |
| 43 | balanced | irrelevant | 8 | 7 | 1 |
| 47 | shortcut | relevant | 0 | 16 | 0 |
| 47 | shortcut | irrelevant | 0 | 16 | 0 |
| 47 | balanced | relevant | 5 | 10 | 1 |
| 47 | balanced | irrelevant | 5 | 10 | 1 |

The shortcut checkpoints fit the observed training answers by copying the
last written value, and fail the paired test despite that high score.
Balancing the final key makes that heuristic unreliable. The resulting
near-floor joint scores and incomplete fit on seen examples do not show
that the model reliably switches the selected value with the key. This
is a failed positive control at this budget and representation, not
evidence that the model learned a rule that later stopped transferring,
or that additional parameters or data cannot help. The balanced arm also
sees a branch entirely missing from the shortcut arm, so this comparison
does not by itself isolate training contrast density.

A separate limit on the prior proximity experiment: the near updates
contained 16 distinct underlying programs per 32-row update, while the
far updates contained 32. Thus placement of answer-changing partners and
the number of distinct contexts per update changed together. Equal
512-row multisets do not eliminate that difference.

## Dictionary write-position diagnostic

Two 9.98M scratch runs keep the balanced run's 32,768 programs and
split, two passes and 2,048 updates. We compare every initial weight
file against its matching full-value seed. Instead of generating the
value, the model is explicitly asked to emit 1 for the first write or
2 for the last. Positions are extracted from the CPython-verified
answers. There are 65,536 supervised targets per pass and 131,072
per final checkpoint; this changes the prompt, answer representation,
and supervised target count, so it is not a token-matched causal
comparison with the full-value runs. All eight checkpoints and 896
assessment IDs per checkpoint were verified.

On each held-out triple the correct positions are (2, 1, 1).
Always predicting 1 gets the two irrelevant variants right but scores
zero joint passes; always predicting 2 also scores zero joint passes.

| Seed | Update | Exact seen /128 | Flip /256 | Invariant /256 | Joint /256 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 43 | 512 | 114 | 152 | 256 | 152 |
| 43 | 1024 | 116 | 188 | 236 | 188 |
| 43 | 1536 | 116 | 188 | 234 | 186 |
| 43 | 2048 | 122 | 190 | 214 | 190 |
| 47 | 512 | 67 | 0 | 256 | 0 |
| 47 | 1024 | 61 | 0 | 0 | 0 |
| 47 | 1536 | 67 | 0 | 256 | 0 |
| 47 | 2048 | 67 | 0 | 256 | 0 |

At the final checkpoint seed 43 got 110/128 direct, 80/128 alias,
100/128 unseen-name, 90/128 novel-value and 93/128 untrained update
syntax triples right. These slices overlap. Seed 47 emitted 1 for all
768 terminal test rows and had zero joint passes at every checkpoint.
This shows the simplified answer format can expose a capability one
initialization learned, not that it reliably learns or emits the actual
value across seeds.

### Query-retarget control

In the original generator the query always names the first written
key, so the model could compare two writes and ignore the query. Reuse
the irrelevant-write version of all 256 held-out programs, where the
two writes target different keys. Ask for either key without changing
either write. Repeat both queries with the initial dictionary literal
reversed. CPython verifies the value on all 1,024 prompts. An all-four
pass requires following both queries in both initialization orders.

| Seed | Original order: ask first /256 | Original order: ask last /256 | Reversed: ask first /256 | Reversed: ask last /256 | All four /256 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 43 | 214 | 213 | 214 | 224 | 170 |
| 47 | 256 | 0 | 256 | 0 | 0 |

The seed-43 result is not explained by a fixed first-write or
initializer-position heuristic: it followed both changed queries in
both initialization orders for 170 programs. Seed 47 did not. This
does not establish how the model implements the behavior, whether it
extends to more than two writes, or whether the simpler response will
improve plain value prediction if taught alongside it.

## Does teaching the write first improve plain value prediction?

Four 9.98M scratch runs, with seed 43 and 47 paired, use the same
32,768 balanced dictionary programs and two passes. On 16,384
programs both arms train on a plain Python value answer; the other
16,384 have the same auxiliary prompt and the same correct position
and value, but differ in which answer component comes first.
The auxiliary half is stratified by the correct write position.
Prepared supervision masks match elementwise, at 212,992 targets
per pass and 425,984 per final checkpoint. This tests the order of
the two auxiliary targets, not whether enrichment in general beats
an equal-budget value-only baseline.

The primary test does not ask for a write number. It uses the same 256 held-out
triples (768 prompts) as the previous full-value study. For fresh triples
a flip means both answer-changing variants are correct, invariance
means both irrelevant-write variants are correct, and joint requires all
three. Seen exact rows with and without the auxiliary prompt are counted
separately. The final column independently scores the same held-out
triples with both answer components requested. The historical no-auxiliary reference finished at 1/256 and
0/256 joint, but had a different exposure and target budget.

| Seed | Auxiliary answer order | Update | Seen plain /67 | Seen auxiliary /61 | Flip /256 | Invariant /256 | Joint /256 | Held-out auxiliary joint /256 |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 43 | value-first | 512 | 25 | 10 | 0 | 11 | 0 | 0 |
| 43 | value-first | 1024 | 29 | 13 | 0 | 17 | 0 | 0 |
| 43 | value-first | 1536 | 30 | 19 | 0 | 7 | 0 | 0 |
| 43 | value-first | 2048 | 24 | 16 | 0 | 12 | 0 | 0 |
| 43 | slot-first | 512 | 3 | 2 | 0 | 1 | 0 | 0 |
| 43 | slot-first | 1024 | 17 | 41 | 1 | 7 | 0 | 11 |
| 43 | slot-first | 1536 | 30 | 54 | 6 | 17 | 5 | 25 |
| 43 | slot-first | 2048 | 40 | 60 | 16 | 23 | 11 | 27 |
| 47 | value-first | 512 | 19 | 9 | 2 | 23 | 1 | 0 |
| 47 | value-first | 1024 | 29 | 23 | 0 | 21 | 0 | 1 |
| 47 | value-first | 1536 | 27 | 42 | 0 | 28 | 0 | 7 |
| 47 | value-first | 2048 | 33 | 50 | 0 | 34 | 0 | 8 |
| 47 | slot-first | 512 | 21 | 16 | 0 | 8 | 0 | 0 |
| 47 | slot-first | 1024 | 16 | 30 | 1 | 5 | 0 | 0 |
| 47 | slot-first | 1536 | 24 | 49 | 0 | 12 | 0 | 16 |
| 47 | slot-first | 2048 | 29 | 52 | 0 | 18 | 0 | 18 |

Terminal joint slices overlap. The simplest cell is direct, familiar
name, practiced value, and assignment. Each single-axis slice contains
128 triples.

| Seed | Auxiliary answer order | Simplest /16 | Direct /128 | Alias /128 | Unseen name /128 | Novel value /128 | Update method /128 |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 43 | value-first | 0 | 0 | 0 | 0 | 0 | 0 |
| 43 | slot-first | 5 | 7 | 4 | 3 | 0 | 0 |
| 47 | value-first | 0 | 0 | 0 | 0 | 0 | 0 |
| 47 | slot-first | 0 | 0 | 0 | 0 | 0 | 0 |

Putting the write number first improved the prompted two-part task in
both seeds (0 to 27 and 8 to 18), but did not yield repeatable
improvement in plain value prediction (0 to 11 and 0 to 0). None of
the 11 plain passes used novel whole values or the untrained update
method. The common target order changed what could be generated when
the prompt asked for an explanation; it did not establish a general
benefit on the answer-only task. The comparison does not settle model
size, additional exposure, or whether supervised values would improve
under a different representation.

### Next decision: test on a different corpus

Close this two-write generator series rather than increasing width or
tuning the same held-out panel. For a new pretraining A/B, draw examples
from pinned, license-cleared Python reference and standard library
examples, with executable CPython witnesses for expected outputs. Hold
out whole source families, not just variable names or literal values.
For example, exercise consumption and exhaustion on some iterator APIs
and reserve other APIs and compositions for test. In both arms keep
ordinary Python exposure, packed tokens, update count, seeds and
value-only query formats the same. Add source-derived state transitions
to one arm at a matched target budget; use a length-matched ordinary
example control. Score answer-only behavior separately from explanation,
including counterfactual answer changes and irrelevant edits. Check that
both arms learn a basic in-domain control before reading lack of transfer
as a ceiling, and keep this as a plan, not a result from the current run.

Separate three evaluations so a missing rule cannot look like a failure
to combine known rules:

1. **Primary, no hint:** new compositions of individually taught
   operators; hold out the composition and enclosing source families.
2. **Withheld operator with a contract:** give both arms the same correct
   contract and test application. On development cases, change the
   contract so it should change the result, to detect ignored hints.
3. **Withheld operator without a contract:** report prior API knowledge
   separately. Claim strict withholding only after auditing the ordinary
   background for the API's implementation, documentation, examples and
   near-duplicates; otherwise say it was withheld only from lessons.

Declare whether the treatment supplies an additional state fact or just
presents the same facts differently. A claim about representation needs
the same facts in both arms, including any facts only one format makes
easy to read.

**Development witness, not a held-out example.** Starting from a fresh
iterator over [1, 2, 3, 4, 5] each time, fully consuming islice with
(start, stop, step) of (0, 3, 4) and (0, 4, 4) emits [1] in both
cases, but the remaining inputs are [4, 5] and [5]. Changing only the
second call's step to 5 leaves both its output and remainder unchanged.
The emitted length is therefore not enough to guess how much source
was consumed. Verified on CPython 3.14.4 against the
[pinned islice contract](https://github.com/python/cpython/blob/df793163d5821791d4e7caf88885a2c11a107986/Doc/library/itertools.rst#L467-L508).
Keep this witness and its variants out of the scored evaluation. No
model training or evaluation was performed for this design update.

## Standard-library composition: emitted versus consumed counts

Four paired 9.98M scratch runs use 32,768 generated single-operator
programs, equally split between islice and takewhile, on CPython
3.14.4. Half the examples teach the same plain next item in both
arms. The other half supervise how many items the completed call
produces or how many it consumes from the source. This adds different
facts and changes auxiliary label frequencies, not just representation.
Program order, supervised masks, the token budget and per-seed initial
weights match. This diagnostic uses real library operators with generated
programs; it is not the broad Python corpus or a claim to evaluate unseen
APIs. Source contracts are pinned in the previous design section.

The value-only held-out panel gives 128 new single calls per operator
and 256 fresh composition triples, with no composition examples in
training. A triple changes the residual next item once and preserves
it once. All 256 keep the per-call output counts fixed; 192 keep all
visible output values fixed as well. Guessing consumption from number
of emitted items gets zero joint passes by construction. Split assignment
happens by underlying input vector, not individual prompt. The 9 sentinel
denotes exhaustion and never occurs in source values.

| Seed | Auxiliary count | Update | Seen value /69 | Seen count /59 | Single islice /128 | Single takewhile /128 | Flip /256 | Invariant /256 | Joint /256 | Same visible outputs /192 |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 43 | emitted | 512 | 24 | 45 | 25 | 22 | 0 | 23 | 0 | 0 |
| 43 | emitted | 1024 | 29 | 51 | 29 | 55 | 0 | 29 | 0 | 0 |
| 43 | emitted | 1536 | 34 | 55 | 30 | 68 | 0 | 14 | 0 | 0 |
| 43 | emitted | 2048 | 36 | 57 | 31 | 71 | 2 | 23 | 1 | 1 |
| 43 | consumed | 512 | 19 | 54 | 26 | 22 | 0 | 29 | 0 | 0 |
| 43 | consumed | 1024 | 26 | 55 | 28 | 40 | 1 | 32 | 1 | 1 |
| 43 | consumed | 1536 | 38 | 56 | 30 | 72 | 0 | 25 | 0 | 0 |
| 43 | consumed | 2048 | 39 | 57 | 36 | 78 | 0 | 29 | 0 | 0 |
| 47 | emitted | 512 | 20 | 45 | 27 | 17 | 0 | 29 | 0 | 0 |
| 47 | emitted | 1024 | 19 | 50 | 35 | 43 | 0 | 31 | 0 | 0 |
| 47 | emitted | 1536 | 30 | 51 | 25 | 62 | 1 | 22 | 0 | 0 |
| 47 | emitted | 2048 | 32 | 54 | 23 | 67 | 0 | 21 | 0 | 0 |
| 47 | consumed | 512 | 20 | 48 | 33 | 15 | 0 | 35 | 0 | 0 |
| 47 | consumed | 1024 | 24 | 50 | 39 | 64 | 0 | 21 | 0 | 0 |
| 47 | consumed | 1536 | 39 | 51 | 27 | 75 | 0 | 23 | 0 | 0 |
| 47 | consumed | 2048 | 37 | 55 | 29 | 79 | 1 | 20 | 1 | 0 |

| Seed | Auxiliary count | Slice then slice, first edit /64 | Slice then slice, second edit /64 | Take then slice, second edit /64 | Slice then take, first edit /64 |
| ---: | --- | ---: | ---: | ---: | ---: |
| 43 | emitted | 0 | 0 | 1 | 0 |
| 43 | consumed | 0 | 0 | 0 | 0 |
| 47 | emitted | 0 | 0 | 0 | 0 |
| 47 | consumed | 1 | 0 | 0 | 0 |

Single-call majority baseline (islice): 18/128.

Single-call majority baseline (takewhile): 20/128.

### Frozen-checkpoint follow-up: count versus next value

On the same 256 held-out single-call programs, replace only the final
query with each arm's trained count question. Score both questions
using the same saved checkpoint. The code oracle evaluates each call
with CPython and checks its residual iterator; no weights are changed.
Count labels differ between arms, so compare each with its own label
majority, not the other arm's count accuracy.

| Seed | Auxiliary | API | Count correct /128 | Count majority /128 | Next item correct /128 | Both correct /128 | Next item correct given count correct |
| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: |
| 43 | emitted | islice | 128 | 51 | 31 | 31 | 31/128 |
| 43 | emitted | takewhile | 113 | 66 | 71 | 71 | 71/113 |
| 43 | consumed | islice | 128 | 18 | 36 | 36 | 36/128 |
| 43 | consumed | takewhile | 121 | 66 | 78 | 76 | 76/121 |
| 47 | emitted | islice | 128 | 51 | 23 | 23 | 23/128 |
| 47 | emitted | takewhile | 114 | 66 | 67 | 67 | 67/114 |
| 47 | consumed | islice | 126 | 18 | 29 | 29 | 29/126 |
| 47 | consumed | takewhile | 118 | 66 | 79 | 79 | 79/118 |

Explicit consumed-count predictions generalized much better than plain
next-item predictions. For islice, the count can be read from the stop
argument in this start-zero, fully drained setup: the 128/128 and
126/128 counts do not imply a general internal iterator simulation.
Removing the 13 exhausted islice cases, which all four models answered
correctly, leaves next-item accuracy at 18/115 and 10/115 for the
emitted-count seeds, versus 23/115 and 16/115 for consumed-count seeds.
Takewhile next-item accuracy is higher in both arms, but still far
from a strong control. The 0–1/256 strict composition outcomes do not
isolate a failure of composition when the component value task itself
is weak. This does not bound what more capacity or data can do.

The next useful comparison is to teach index-to-value retrieval
directly, without asking the model to infer a cursor, and check
whether that transfers to answer-only single calls at a matched
budget before another composition or width sweep.

## Does standalone index supervision transfer to iterator values?

Two new 9.98M runs replace the original consumed-count auxiliaries
with a direct zero-based source-index question on the same eight-item
list. The requested index is independent of the iterator operation and
balanced across 0–7 (2,048 examples each). The other half of training
remains identical. The consumed-count run supplies a paired control
for each seed. Program order, packed masks, byte-identical initial
weights per seed, steps and 131,072 supervised targets match.

The fresh panel uses disjoint input vectors and 128 CPython-verified
single calls per API. The primary task still asks for the plain next
value, no hint. The secondary tests the exact training question format,
supplying the true index and a different one on the same source list;
both values must be correct. The explicit prompt is out-of-distribution
for the consumed-count arm. Exhausted cases are separated in the
primary and excluded in the secondary because no source index is valid.

islice: 112 nonexhausted; nonexhausted majority 17.
takewhile: 123 nonexhausted; nonexhausted majority 23.

| Seed | Lesson | Update | islice next /128 | islice next nonexhausted | islice both indices | takewhile next /128 | takewhile next nonexhausted | takewhile both indices |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 43 | consumed | 512 | 28 | 12/112 | 0/112 | 19 | 15/123 | 0/123 |
| 43 | consumed | 1024 | 37 | 21/112 | 0/112 | 39 | 39/123 | 0/123 |
| 43 | consumed | 1536 | 36 | 20/112 | 0/112 | 68 | 64/123 | 0/123 |
| 43 | consumed | 2048 | 39 | 23/112 | 0/112 | 74 | 70/123 | 0/123 |
| 43 | retrieval | 512 | 30 | 14/112 | 0/112 | 22 | 18/123 | 0/123 |
| 43 | retrieval | 1024 | 26 | 10/112 | 0/112 | 27 | 27/123 | 0/123 |
| 43 | retrieval | 1536 | 28 | 12/112 | 0/112 | 45 | 44/123 | 0/123 |
| 43 | retrieval | 2048 | 29 | 13/112 | 0/112 | 60 | 56/123 | 0/123 |
| 47 | consumed | 512 | 34 | 18/112 | 0/112 | 21 | 17/123 | 0/123 |
| 47 | consumed | 1024 | 35 | 19/112 | 0/112 | 66 | 62/123 | 0/123 |
| 47 | consumed | 1536 | 34 | 18/112 | 0/112 | 75 | 71/123 | 0/123 |
| 47 | consumed | 2048 | 36 | 20/112 | 0/112 | 79 | 75/123 | 0/123 |
| 47 | retrieval | 512 | 32 | 16/112 | 0/112 | 27 | 23/123 | 0/123 |
| 47 | retrieval | 1024 | 27 | 11/112 | 0/112 | 36 | 32/123 | 0/123 |
| 47 | retrieval | 1536 | 34 | 18/112 | 0/112 | 41 | 37/123 | 0/123 |
| 47 | retrieval | 2048 | 35 | 19/112 | 0/112 | 54 | 50/123 | 0/123 |

| Seed | API (nonexhausted) | Retrieval wins | Consumed wins | Both right | Both wrong |
| ---: | --- | ---: | ---: | ---: | ---: |
| 43 | islice | 11 | 21 | 2 | 78 |
| 43 | takewhile | 0 | 14 | 56 | 53 |
| 47 | islice | 14 | 15 | 5 | 78 |
| 47 | takewhile | 2 | 27 | 48 | 46 |

The independent index lesson did not establish the intended skill:
neither seed answered both explicit-index variants correctly on
any held-out input at any measured checkpoint. At the terminal check,
the answer stayed identical despite the index change on 100/112 and
109/112 islice inputs, and on 114/123 and 118/123 takewhile inputs.
No reliable no-hint benefit followed; most notably, the nonexhausted
takewhile scores fell from 70 to 56 and 75 to 50 out of 123.
This replaces consumed-count supervision with a different objective,
not an estimate of the benefit of adding retrieval to it. Since the
new arm did not learn explicit indexing, this result does not test
whether a learned indexing skill would transfer.

Next, qualify the indexing task itself with and without inline
position labels before trying to bridge it back to iterator state.
A labeled win would show that the external representation makes the
lookup easier, not that raw positional indexing has been learned.

## Do inline position labels make index lookup learnable?

Four 9.98M scratch runs used the same 32,768 distinct eight-value
lists, questions, answers and order for both arms. One adds the
zero-based index before each value; the other puts the same neutral
digit 9 everywhere. The packed masks and initial weights matched
within seed, with 2,048 updates and 131,072 supervised targets.
This is a standalone lookup diagnostic, without iterator calls.

On each of 192 unseen lists, change the requested index and require
both answers to be exact. A separate labeled-only panel uses one
unseen permutation of the labels: retrieving by key and retrieving by
ordinal produce different answers on every row.

| Seed | Markers | Update | Both indices /192 | Key under permutation /128 | Ordinal under permutation /128 |
| ---: | --- | ---: | ---: | ---: | ---: |
| 43 | neutral | 512 | 1 | n/a | n/a |
| 43 | neutral | 1024 | 5 | n/a | n/a |
| 43 | neutral | 1536 | 17 | n/a | n/a |
| 43 | neutral | 2048 | 38 | n/a | n/a |
| 43 | labeled | 512 | 0 | 12 | 13 |
| 43 | labeled | 1024 | 0 | 7 | 17 |
| 43 | labeled | 1536 | 0 | 17 | 10 |
| 43 | labeled | 2048 | 0 | 18 | 14 |
| 47 | neutral | 512 | 0 | n/a | n/a |
| 47 | neutral | 1024 | 3 | n/a | n/a |
| 47 | neutral | 1536 | 6 | n/a | n/a |
| 47 | neutral | 2048 | 20 | n/a | n/a |
| 47 | labeled | 512 | 0 | 14 | 13 |
| 47 | labeled | 1024 | 0 | 16 | 18 |
| 47 | labeled | 1536 | 0 | 12 | 13 |
| 47 | labeled | 2048 | 1 | 12 | 15 |

Digit labels did not help. The constant-marker controls continued to
improve through the final checkpoint, reaching 38/192 and 20/192,
versus 0/192 and 1/192 with labels. The alternative-order test did
not show a strong preference for the label or the ordinal. This is
not evidence that useful structure in general is harmful: this
particular format used the same digits for addresses and data,
while the neutral marker never occurs in the payload. The next
discriminating control is to make addresses and values visibly
different, keeping the questions, answers, data order and budget
matched within the comparison. That tests an address-format
hypothesis, not whether labels transfer into plain Python.

## Separate the key alphabet from the value alphabet

Repeat the paired standalone comparison with letter keys and a
letter query in both arms, retaining the numeric values, list order,
target labels, training and held-out list identities. Informative
markers are a, b, c, d, e, f, g, i; the neutral marker is z. The
tokenizer gives the selected markers equivalent widths on these
examples. Same 9.98M architecture, matched masks and initialization
within seed, 2,048 updates and 131,072 supervised targets.

| Seed | Markers | Update | Both indices /192 | Key under permutation /128 | Ordinal under permutation /128 |
| ---: | --- | ---: | ---: | ---: | ---: |
| 43 | neutral | 512 | 0 | n/a | n/a |
| 43 | neutral | 1024 | 0 | n/a | n/a |
| 43 | neutral | 1536 | 0 | n/a | n/a |
| 43 | neutral | 2048 | 0 | n/a | n/a |
| 43 | labeled | 512 | 0 | 12 | 13 |
| 43 | labeled | 1024 | 0 | 7 | 17 |
| 43 | labeled | 1536 | 0 | 17 | 10 |
| 43 | labeled | 2048 | 0 | 18 | 14 |
| 47 | neutral | 512 | 0 | n/a | n/a |
| 47 | neutral | 1024 | 0 | n/a | n/a |
| 47 | neutral | 1536 | 1 | n/a | n/a |
| 47 | neutral | 2048 | 9 | n/a | n/a |
| 47 | labeled | 512 | 0 | 14 | 13 |
| 47 | labeled | 1024 | 0 | 15 | 19 |
| 47 | labeled | 1536 | 11 | 9 | 25 |
| 47 | labeled | 2048 | 6 | 12 | 33 |

There was no repeatable retrieval benefit. The labeled seed 43
generated the same digit (2) for all 384 terminal pair prompts,
despite an independently verified checkpoint. Seed 47 showed limited
index sensitivity but no advantage on the terminal pair test.
With permuted labels it matched the original position more often
than the moved key (33 versus 12 out of 128), not strong retrieval
by either rule. The numeric and letter experiments differ in both
input and query markers, so this is not a pure test of token
collision. Separating the symbols as done here was insufficient.

Do not make the broader pretraining experiment contingent on one
successful lookup template. Close this format sweep. The next useful
step is a source-backed readiness audit for a small pretraining
comparison: report ordinary versus paired lesson capacity by family
and use existing CPython and Exercism witnesses to qualify a behavior
panel beyond iterator state. Do not shrink the proposed 24.576M or
256M recipe, count generated repetitions as new source-backed
lessons, or interpret this run as a proof about capacity.
