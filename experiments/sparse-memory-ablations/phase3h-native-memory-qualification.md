# DarkMatter A2: native cue memory qualification plan (Phase 3H)

Status: **matched development trial complete; do not promote to 100M targets.** The [Phase 3G checkpoints](phase3g-pkm-slot-routing.md) found a repeatable improvement from a separate cue-addressed reader. They did not establish that native PKM learned these facts, and full-answer transfer to new wording remained weak. Do not promote the 100M-target run based on the checkpoint probes.

## Small matched trial

Use the Phase 3F A2 compilation profile and the same verified parent. Start with at most 80 updates (10,485,760 supervised targets) per arm, same seed and fresh optimizer. Keep token stream, data order, validation, packing, native PKM and Engram, hardware, and optimizer schedule matched. Record changed parameters and extra read bandwidth. The first pair should share one starting model; any follow-up with a different RNG seed from that same parent is only a continuation-seed replication, not independent pretraining.

1. **Native A2:** leave its sparse reads and optimizer unchanged.
2. **Cue-addressed arm:** leave native PKM intact and add an opt-in causal selective read with two answer-position values. Fit address supervision only on typed training cue spans. Addresses and abstention must be selected from the causal input at inference; neither a fixture ID nor a gold boundary may be injected. Initialize no knowledge in the new bank: copy the same native A2 weights and start from zero additional value contribution. Surface selected cue, confidence, read strength, and whether the bank changed the answer. Keep the first training comparison narrow; do not add a new trunk, special optimizer, or altered data mix in the same pair.

Before starting the pair, on CPU validate a zero-bank identity, disjoint items/templates, no target-in-input leakage, separate calibration, bank reset and wrong-value controls. On B70, verify one forward/backward, compiled identity within the declared precision, initialization and checkpoint resume identity. Do not publish unimplemented configuration fields as working commands. Use Model Lab for runnable components and Workshop for declarations and results.

## Evaluation and scale decision

- **Primary:** greedy full answer on seen facts presented in held query families, plus strict reciprocal pairs with both cues and both answers correct. Report first-token margin only as a diagnostic. Contrast learned values, exact initialized-bank reset and deranged values without changing the router or trunk.
- **Selectivity:** a calibrated unknown/ambiguous cue stream with plausible distractor and evidence-swap cases. Publish recall at fixed wrong-accept rate, not just the rate of abstaining. Report active widths/reads, useful answers per GPU-hour, and ordinary validation and unseen algorithmic probes. Check exact-match metrics after removing oracle boundaries.
- **Baselines:** unchanged A2 and a plain exact-key dictionary or typed canonicalizer that can decline unmatched cues. Report recall separately when syntax is possible to normalize mechanically. To justify a learned route over the dictionary, include phrases, variable placement and competing cues where literal matching cannot decide which record is requested.
- **Decision:** require improvement in complete-answer recall across more than one held phrase family, a matched direction across a second training continuation, attribution to the learned bank, and comparable wrong-accept and broad-validation behavior before recommending 100M targets. Run the untouched external panel only after the development decision is frozen. If exact answers remain sparse or only formulaic cues improve, report that limitation rather than extending the same recipe.

## Prototype verification

A standalone implementation of the causal cue lookup and answer-phase value read passed CPU zero-init, bounded-read, prefix-causality, finite-gradient, state round-trip and inference-label rejection checks. A synthetic fixture with typed cue and phase labels learned to select at new cue positions and reject its constructed negative cases. A B70 smoke test matched eager and compiled forward routing and residuals and verified finite BF16 zero-bank backward. These standalone checks are distinct from A2 training.

## Native preflight and restart audit

The isolated research branch explicitly declares the new reader in the model
tensor inventory and the SHA-256 of the training-only label file in the
scientific configuration. Both arms use the same prepared A2 input bytes and
epoch order. Among 2,560 blocks the packed labels contain 8,192 address cues,
16,384 prediction positions and 10,240 sampled background negatives. Labels
are not passed to validation or generation.

The four-B70 two-update smoke saved and verified full state. The promoted
model preserved every inherited tensor bit for bit; the added reader has
396,291 parameters and started with a zero value bank. All four new tensors
changed, including 222 of the 256 address-by-answer-position rows. Movement
is not evidence that it recalled a fact.

The step-2 restore exactly reproduced weights, initial validation loss and
all 267 checked optimizer/RNG state tensors. After one additional update the
resumed and uninterrupted weights differed (96 tensors, maximum absolute
difference 0.02148), and two uninterrupted runs also differed (96 tensors,
maximum 0.01953). The run uses the existing nondeterministic BF16 recipe.
The comparison therefore starts both arms uninterrupted, from the same
parent and at the same token budget; it does not claim bitwise-equivalent
optimization across launches.

The first unassisted scoring pass is development only. Five phrasing forms
include previously examined Phase 3G families. It counts unsupported accepts
per unknown cue family rather than multiplying the denominator by the five
renderings, and compares an unordered literal matcher with a stronger,
typed final-query parser. That parser is explicitly given the artificial
query grammar, not case answers. A sealed confirmation remains separate.


## Matched results: no exact recall

Both arms completed 80 updates and 10,485,760 supervised targets with
verified endpoints. Their shared weights were bitwise identical at step 0.
All 256 address-by-position bank rows subsequently changed. The table uses
greedy generation of both target tokens without supplying a gold key, phase,
or answer. The development prompt families share the same 128 identifiers
and are not five independent samples.

| Wording | Exact A2 / reader (out of 128) | Known admits / wrong address | Unsupported unknown admits (out of 128) |
| --- | ---: | ---: | ---: |
| assignment | 0 / 0 | 128 / 96 | 128 |
| colon | 0 / 0 | 127 / 95 | 128 |
| maps_to | 0 / 0 | 0 / 0 | 0 |
| equals | 0 / 0 | 24 / 13 | 16 |
| value_is | 0 / 0 | 0 / 0 | 0 |

Neither arm got a strict reciprocal pair right. An unsupported read is a
bank event, not a claim that the resulting text was correct or that it
explicitly abstained. Counting each unknown identifier once across the five
renderings, the reader admitted 128/128 plain unknowns and 103/128 unknowns
with a taught distractor. The deterministic final-query parser got all
known queries right and refused all unknown queries in this artificial
grammar; the unordered matcher did not handle competing cues.

Broad validation loss was 5.81789 vs 5.81042 nats, and
the 128-item algorithmic token loss was 10.8225 vs
10.3806 nats (A2 vs reader). Median logged training throughput
after step 10 was 46,098 vs
45,263 targets/s, about
1.8% lower with the reader.
These validation results are one continuation, not a capability or scale
endorsement. The working set was 187.55M active trunk/adapter parameters and
151.07M native sparse parameters plus 0.396M reader parameters for the
candidate. The A2 reference estimate is 2.014 GFLOP/token at 4,096 context;
candidate compiled FLOP count and memory traffic were not separately measured.

### Correct address supplied as a diagnostic

Giving the reader the correct address and answer phase at the trained gain
of 3 (without supplying the gold answer for greedy generation) still got
0/128 exact on each of three development wordings. It did consistently
improve teacher-forced answer-token likelihood relative to a zero bank or a
deranged assignment, so the learned value vectors contain address-specific
signal. Correct routing alone at this gain is insufficient.

| Wording | Zero bank NLL | Correct address NLL | Wrong address NLL |
| --- | ---: | ---: | ---: |
| assignment | 5.8043 | 5.4594 | 5.8027 |
| equals | 6.2485 | 5.9040 | 6.2473 |
| value_is | 6.8291 | 6.4845 | 6.8262 |

All values in nats per answer token. These are oracle routing measurements,
not autonomous extraction. The paired, fully unassisted result stays 0.

### Amplifying the supplied-address read

Holding every learned weight fixed, multiplying the bounded read residual
beyond its trained gain of 3 exposed a second bottleneck. With the correct
address and answer phase supplied externally, the exact counts were:

| Wording | Gain 3 | Gain 6 | Gain 12 | Gain 24 | Wrong address, gain 24 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Assignment | 0/128 | 2/128 | 17/128 | 64/128 | 0/128 |
| Equals | 0/128 | 0/128 | 1/128 | 22/128 | 0/128 |
| Value is | 0/128 | 0/128 | 0/128 | 1/128 | 0/128 |

This is a dose-response diagnostic for the stored value direction, not a
recommended gain. The model still does not know when to open the bank or
which row to read; amplification would also amplify incorrect reads. Even
with the right row, one unfamiliar phrasing remains almost entirely
unsolved. Do not interpret this as a routing fix or as a 100M qualification.

### Which token contains the cue?

A separate address-head diagnostic kept A2 frozen and replaced equally many
background negative examples with unknown cues in the same query syntax.
At a threshold set on disjoint unknown identifiers, neither fit admitted
a single known cue when it had to scan all 12 positions. At a calibration
budget of 16/128 unknown families, the scanner still got only 6-8/128 known
addresses per clean wording and admitted 6-8/128 unknown families on the
diagnostic panel. Training-fit accuracy was 100% in both conditions and
did not predict transfer.

At the supplied entity position, the query-shaped negatives yielded 48/128
correct addresses, with no unknown family admitted at the zero-calibration
threshold. Adding a competing taught cue reduced that to 11-12/128.
Wordings after this supplied position produce the same causal hidden state;
those counts are not independent transfer across wordings.

A learned position head on the same frozen features found the entity position
on 88-106/128 clean queries for two unseen operators, and 122-125/128 with a
distractor. It did not reliably translate that into right-address reads:
7-8/128 without a distractor and 2/128 with one, both at zero observed
unknown-family admits. The fixed one-token offset got 48/128 right on the
matching operator and 0/128 on the longer operator. These fits use two head
initializations over the same checkpoint, not two independent training runs.

**Branch decision.** The bank has information, but a correct query location,
correct address, and sufficient output strength are separate requirements.
Further budget on this exact-key reader is not the next experiment. Keep the
typed lookup as a positive control and test whether the model can select the
governing record and decline missing evidence when both plausible records
share the same identifier. That tests an actual selection problem rather
than asking a learned scanner to beat a dictionary at dictionary lookup.

## Follow-on evidence selection smoke

Each of three synthetic receipt layouts contained 128 matched triples.
Both records shared the same identifier, so a key-only lookup could not
select one. The exact rule was mechanically checked: choose a qualifying
record with a count strictly above the threshold, or neither. Within a
triple, change only the record statuses or counts. The frozen A2 chose
A on all 384 cases in every layout, even under forced choice. It got
128/384 individual cases by label balance, 0/128 complete triples and
misattributed 128/128 neither cases. Unconstrained top-1 was zero.

A small linear head fitted frozen A2 features using one layout and disjoint
synthetic IDs. With mean pooling over the last 32 positions, it got
22-23/128 strict triples on the same layout with new IDs, all driven by
status changes. The shuffled-label controls got at most 1/128 there.
It got no complete quantity triple and no complete triple in any of
three altered layouts, including one with the same vocabulary but reordered
fields. On that reordered layout the mean-pooled head abstained on all
unsupported cases but still got no complete triple. These are readout
fitting seeds on one checkpoint, not model-training replicas.

No finding warrants a 100M trial. Use typed checks for exact counts and
attributes in working systems. The experiment is closed at this budget;
larger-run work can proceed on runtime integrity and evidence tooling
without relying on a learned receipt selector.
