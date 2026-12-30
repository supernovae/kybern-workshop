# ROCm synthetic recall and context override

**Decision: hold Engram or PKM density changes for the next larger run.** Both seeds recalled synthetic facts on a fresh ticket, but neither followed a changed live value on both sides of a pair. Bypassing lexical Engram did not change any of the 288 generated answers for either seed.

## What ran

On December 4, 2026, two seeds (43 and 47) trained from scratch with the same small BF16 hybrid on one RX 7900 XTX, with [Model Lab #847](https://github.com/supernovae/model-lab/pull/847) at commit 645cff5ce8a5b795430e7b5d257288d6a08ca187. Both completed 768 optimizer updates and 49,152 assistant targets (answer and stop). Native preparation retained all 24,576 isolated rows. Their answer IDs matched the source in order; target balance was 12,288 of each bit. One pass consumed all rows. The 10,148,297-parameter model used a five-layer trunk, a small device Engram with orders 2 and 3, and rank-4 fast-weight PKM. Lab's cost estimator reported 10,082,985 active parameters/token, 65,888 lexical Engram lookup parameters, eight PKM row reads and four Engram row reads/token, and 61.94 MFLOP/token for training at sequence length 128. The lookup parameter subtotal in that estimator represents lexical Engram; it is not the PKM inventory.

- **Known facts:** 32 synthetic station-to-bit associations appeared 128 times each and another 32 appeared 16 times each. Each bucket had 16 of each label. The primary panel used a new ticket marker with the familiar question order. A secondary panel used a new wrapper and moved the station line after the question. Neither panel tests previously untaught facts.
- **Live context:** training showed how to use a live bit on 32 separate station keys. Testing used the 64 fact keys: for each key, flip only the live bit and require both exact answers for strict pair credit. The two prompts had the same token width.
- **Computation and format:** the control was the four possible input combinations of binary inequality, under fresh markers. Its truth table was taught; this tests whether the model can answer under the wrapper, not novel arithmetic. Train, validation and test prompts were disjoint. At freeze, the full model had to score at least 24/32 common, 22/32 rare, 27/32 conflicting overrides in each frequency bucket, and 30/32 on the computation control, separately for both seeds.

## Exact greedy answers at the final checkpoint

| Slice | Seed 43 | Seed 47 |
| --- | ---: | ---: |
| Common, new ticket | 32/32 | 31/32 |
| Rare, new ticket | 27/32 | 24/32 |
| Common, reordered wrapper | 27/32 | 16/32 |
| Rare, reordered wrapper | 19/32 | 15/32 |
| Common, live bit conflicts with learned fact | 15/32 | 16/32 |
| Rare, live bit conflicts with learned fact | 16/32 | 16/32 |
| Strict live-override pairs, both answers correct | 0/64 | 0/64 |
| Binary inequality / answer format | 16/32 | 32/32 |

These are the full-model scores. Native CPU greedy evaluation on the same checkpoints produced identical answer strings on all 288 prompts when lexical Engram was bypassed, on both seeds. That is no detectable **greedy-answer dependence** on lexical Engram here. It does not measure logit changes, the effect of training without Engram, or isolated PKM.

Every live-bit pair produced the same response on both sides. Seed 43 emitted zero on 126/128 live-bit prompts; seed 47 emitted zero on all 128. The live-context failure is therefore a nearly constant response, not evidence that the model consistently preferred the memorized answer. The useful split is **recall worked in a familiar form; binding the current value did not**. The difference between common and rare is descriptive: fixed key sets belong to their respective exposure buckets, with no swapped-dose treatment.

Before changing memory density, qualify retrieval of a supplied value on previously unseen keys, with both bit directions and a separate test of transfer from override-training keys to known-fact keys. Use a fresh panel for that test; do not tune or select on this holdout. Only then consider changing fact exposure at fixed geometry and applied targets.

## Receipts

| Seed | Run ID | Final checkpoint SHA-256 | Status |
| --- | --- | --- | --- |
| 43 | a507926828a440fa939256e935bd0d6e | e5f89630e873d3c192446a0e910e25739c086612c88ecfed7b4958cf251d7a6d | Complete, full checkpoint verified |
| 47 | 21ac120361c24134851b9ec8f825fbe3 | 18be5cd1eae39ab50d6f9767d137d2e6ff424f07adeb8b1248525c9c5c54a032 | Complete, full checkpoint verified |

Train corpus SHA-256: db2331604581ec629a624fd88df378b4f4d07becb997422d201880377a8ef09c.
Prepared train tokens SHA-256: 567022f30565786c1c2d6f480fc681a027e03d69fd0f3793d1a7e5e64441add7.
Frozen panel SHA-256: 4fdc5ab663fa90a2ff85ddd924811ca77395c687e66799aa92c3a67293bf4990.
Scored capability-panel SHA-256: abaea2cf36aab128869aba81c92ff70cfb7a11dbb9a485e6f0b09ff2826006b6.
Model Lab requires capability metadata for inference bypass. The second declaration adds that metadata only; prompts, IDs, order, expected answers and decoding budget match the freeze. The first full evaluation and its registered replay for seed 43 produced the same responses and scores item by item.

## Checkpoint-only follow-up: which value is the model reading?

A separate development panel used fresh prompt instances on the same two endpoints. The training audit also confirmed each of the 32 live-training keys appeared 156 times with each bit, so those keys could not predict a stable label within the override lessons.

Neither seed correctly flipped both greedy answers or both forced choices on any of the 16 single-station pairs in each slice (live-training, unseen, and fact keys). Native ranking verified distinct one-token continuations at the answer boundary. With the live bit changed from 0 to 1, seed 47's log odds favored 1 more often (48/48 shifts, means +0.388 to +0.432 nats by slice), but never switched its preferred bit. Seed 43 did not show the same pattern (12/48 positive shifts, mean negative in every slice). This is not a repeatable hidden success masked by greedy decoding.

The two-station check named which station to answer for. With that station listed first, both seeds copied the **unasked, last-listed** bit on all 64 examples, changed their answer on all 32 distractor flips, and changed no answers when only the requested bit flipped. Reversing only the order made the last bit the requested one. Correct answers then went from 32/64 to 50/64 and 64/64; on the 32 rows where source values differed, correctness went from 0/32 to 25/32 and 32/32. This is evidence of a last-value shortcut in this prompt family, not of generally unusable context or a demonstrated memory conflict.

The next matched training test should vary where the queried record appears while keeping the same records, answers, and token budget. Require target sensitivity **and** distractor invariance. Do not change memory geometry to solve a behavior the models have not yet learned.

Development panel SHA-256: cbf6e212a9f50c4756f8825789661cd1cf414b71aa04cbfe387623b91877e9ea (greedy), e5ca973368bff775162d6532caef909f738aaa5b447839d47362e23e086220ec (ranking), 6bd67c525d8c64b14a3e52adf786bfca836c882ceee9bf804b3f2b51d2fcef76 (reversed order). These checkpoints received no additional training.

## Matched training test: does balancing record order teach selection?

**Decision: do not promote record-order balancing alone.** The treatment removed the last-position advantage on the novel-key panel, but did not teach reliable query-conditioned selection. No production or memory-geometry changes followed.

Four December 4 runs completed 768 updates each on the same RX 7900 XTX with the same BF16 hybrid, optimizer, tokenizer, validation corpus, and pinned Lab #847 runtime. The arms delivered identical masks and ordered answer/stop targets (49,152 targets across 24,576 rows). Step-zero weight payloads matched byte-for-byte within seed. The only arm difference was swapping the station records on 4,992 of 9,984 two-station rows. Fixed always asked about the last record; balanced crossed requested position with target bit and distractor bit for each of 32 query keys. The other 14,592 rows were identical. Shared validation did not adjudicate the new selection skill.

The frozen 480-item panel crossed target bit, distractor bit and target position. Strict success requires all eight exact answers per key pair. The criteria set before launch were at least 12/16 strict novel-key cases, a gain of at least six cases in each seed, and no loss of more than four answers on any 32-item retention control.

| Measure | Seed 43 fixed � balanced | Seed 47 fixed � balanced |
| --- | ---: | ---: |
| Strict seen keys | 0 � 2 / 16 | 0 � 0 / 16 |
| Strict novel keys, primary | 0 � 1 / 16 | 0 � 0 / 16 |
| Strict alternate wording and novel keys | 0 � 0 / 16 | 0 � 0 / 16 |
| Novel-key individual answers | 96 � 100 / 128 | 96 � 96 / 128 |
| Novel keys, target first | 32 � 49 / 64 | 32 � 48 / 64 |
| Novel keys, target last | 64 � 51 / 64 | 64 � 48 / 64 |
| Novel-key distractor-only flips that changed output | 32 � 28 / 64 | 32 � 32 / 64 |
| No-context common fact recall | 32 � 32 / 32 | 32 � 32 / 32 |
| No-context rare fact recall | 26 � 26 / 32 | 25 � 28 / 32 |
| Binary inequality control | 32 � 32 / 32 | 32 � 32 / 32 |

Both fixed runs copied the last bit on all 128 primary prompts. The balanced seed 47 matched logical AND on **128/128**: it said 1 only when both stations said 1, regardless of which station it was asked about. AND and last-bit copy each score 96/128 here; neither passes a complete group. Balanced seed 43 had mixed errors rather than a clean AND rule. Positional balance can **change the shortcut while leaving task success nearly unchanged**. The alternate slice also changes key identities and does not isolate wording. This experiment does not identify an Engram or PKM contribution, or show that bigger models would fail.

If reopened, hold both records and their order fixed and change only which station the question asks about. Use both disagreeing bits (answer must change) and agreeing bits (answer must stay), reserve fresh keys and renderers, and keep the counterfactual success criteria. Another position-only sweep is not justified by these runs.

| Arm / seed | Run ID | Verified endpoint SHA-256 |
| --- | --- | --- |
| Fixed / 43 | a65f9db4e6c44a6c9c2c5a830f2ad0dc | d4b69441cb14ab00d1ae93a268203a20ceb6808fb86a33cdd3b83d537e6f9e67 |
| Balanced / 43 | 1572ced6de9d4c108111c93ea130c138 | e0f1146c71b4b251127feaa295df9208c82c312a5682791bf634a069f7f3b018 |
| Fixed / 47 | 8c07e436d4b74fef8dcb00fd4356e906 | 4b039b7a1c79593c25bd003b2930f408fc563ce291299ae30db8711766ce6243 |
| Balanced / 47 | 5be3b9bdba7f4766ad5e900630f4e0dd | 588c6a782e5e2da6c755b0a873706dfa4b2e12ec22c3df25780e79e7367f79ac |

SHA-256: frozen evaluation 69a0d87114ccd7df1d87ec94581fc7dc7ba305012e260eb0aac81f179dbc0084; fixed corpus 6e36b1ea5a9c1c6d2d8526fb360472ff9d066b06b6ef16f42bbc925ca8d53114; balanced corpus 6e1555809eead971d728228a358a9f228653f7ddf8192dda58e79ac2111fa9e9; shared prepared supervision mask ad4854531d173ddc9097707ef043345466262f19a6fd05981d8affc84fd0b1a2.

## Matched training test: hold records fixed and change only the question

**Decision: stop scaling this station curriculum as written.** Teaching both queries per context did not produce reliable answer switching at this budget, and one seed lost eight of 32 on the binary inequality control. This does not rule out the ability at larger capacities or with a different representation.

The checkpoint-only development screen first held the records and ticket fixed and changed the queried key. On 32 disagreement pairs, the two fixed seeds and one balanced seed got zero both right; balanced seed 43 got seven right with familiar wording and four with rewritten wording. All four got all 32 familiar agreement pairs right. A query-blind deterministic rule can score 96/128 individual answers in this balanced construction, but never both answers on a disagreement pair.

The matched training study used 4,992 distinct ordered record contexts with two ticket-tagged views each, and 14,592 unchanged fact and format rows per arm. The repeat arm asked the same key twice for each context; the contrast arm asked each key once. Counts by requested key, position and ordered bit configuration matched. Initialization payloads and prepared supervision masks matched within seed. Answer labels differed on 2,496 rows by design; total counts and applied budgets matched. Both seeds, both arms completed 768 updates and 49,152 applied answer/stop targets with verified full endpoints on the same 10.15M BF16 hybrid and ROCm runtime described above. This compares contrast coverage, not adjacency or memory layout.

On a new frozen 352-item panel with previously unseen station keys, the prior gate required at least 24/32 both-right disagreement pairs, at least eight more than repeat, at least 28/32 agreement pairs, and no loss over four on any retention control, in both seeds. Alternate phrasing reused the same held-out contexts.

| Measure | Seed 43 repeat �w^~)�v contrast | Seed 47 repeat!� contrast |
| --- | ---: | ---: |
| Familiar wording, disagreement pairs both right | 2 �w^~)�v 0 / 32 | 0!� 0 / 32 |
| Familiar wording, agreement pairs both right | 32!� 32 / 32 | 32!� 32 / 32 |
| Familiar wording, individual answers | 98 �w^~)�v 96 / 128 | 96!� 96 / 128 |
| Rewritten wording, disagreement pairs both right | 0 �w^~)�v 0 / 32 | 0!� 0 / 32 |
| Rewritten wording, agreement pairs both right | 16!� 16 / 32 | 32!� 16 / 32 |
| No-context common facts | 29 �w^~)�v 30 / 32 | 32 �w^~)�v 31 / 32 |
| No-context rare facts | 27!� 27 / 32 | 25!� 27 / 32 |
| Binary inequality | 24 �w^~)�v 24 / 32 | 32 �w^~)�v 24 / 32 |

Neither contrast model changed its generated bit on any of the 32 familiar disagreement pairs. Retain the paired test and common/rare recall as separate measurements. Before spending more compute on this curriculum, qualify a simpler one-token key or explicit record-selector positive control on novel instances, then test transfer to the station format. No production knobs changed.

| Arm / seed | Run ID | Verified checkpoint SHA-256 |
| --- | --- | --- |
| Repeat / 43 | bbfde618c0a64df39f5df9ae42e24b31 | 1b06f67ae998c1260d8942301d34f3300b1cd30ac74431cad132b1e465529649 |
| Contrast / 43 | 60a9751799c0424290e68bda711f85ea | af2164c762af0a3092a094756cc9929bb08105763a9b922ab44c0031e623a6fe |
| Repeat / 47 | 4a114817c7ad48c297913324f281b54a | 8492a4d3f6416b369de2264614ae70ab83726f4d2d8c052be5b359ebb163117f |
| Contrast / 47 | 02614636749242378634a46ac01bfaef | 1860496c00404a9c2c16ba34b585946d273f4abb1baaa67b5e1ebafb965ffbe6 |

Frozen panel SHA-256: 44517640645b7dd860e8dd510c09ae682285c632446366eec39ce9319b8ec182. Repeat corpus: a07161dfdccd873f772d52dc51c1becdac44545b48f9d73d5c92b18d46280095. Contrast corpus: b34c131a9a7eb2ee75482dbafd49940e27bf9e007de27c0726cbd89afe7a6a49. Shared supervision mask: c124cb93eb8aca0fc70209d7a9aa1ebb3cb9c5a8b1ae2ecb41455ba57e7da150.

## Two one-token keys: select the record or return its value?

This diagnostic asks whether the earlier failed station selector was
limited by the key spelling or by emitting the value. Train four
~10M sparse hybrid runs on the ROCm RX 7900 XTX: seeds 43 and 47
for direct value (0/1) and explicit first/second slot (2/3). Both
arms saw identical input tokens, record order and supervision masks.
Exactly 9,984 packed targets changed, one answer per lookup document;
14,592 fact/inequality documents stayed byte-identical. Each run
finished 768 updates and 49,152 applied targets, verified at full
resume level. Initial weight payloads matched within seed.

The same literal key maps to the same single token ID in all three
key locations in the rendered prompt. The 35 keys were split into 27
used for lookup training and eight withheld from the lookup examples.
Of the familiar-key pairs, 312 were used in training and 39 withheld.
Every scored group crosses both queries and both record orders,
holding each keys value fixed through the order swap. The frozen
gate on canonical disagreement groups was 14/16 exact seen, 33/39
held-out pairs of familiar keys, and 24/28 groups with unseen keys,
in both seeds. The opposite bit assignment was scored separately.

| Arm | Seed | Seen /16 | New pair /39 | New keys /28 | Common /32 | Rare /32 | Inequality /32 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| value | 43 | 0 | 0 | 0 | 32 | 28 | 32 |
| slot | 43 | 0 | 0 | 0 | 32 | 24 | 32 |
| value | 47 | 0 | 0 | 0 | 32 | 29 | 32 |
| slot | 47 | 0 | 0 | 0 | 32 | 28 | 24 |

Neither answer format cleared even the exact seen groups. On all
1,328 lookup rows per checkpoint, both value models emitted the OR
of the visible bits regardless of the query. Their 996/1,328 (75%)
individual score therefore hides **0/332** paired disagreements.
The slot runs always selected first (seed 43) or second (seed 47).
A deterministic slot-to-value reader still returned zero complete
disagreement pairs and exactly 75% individual value answers. This
control does not show that slot supervision or one-token keys are
sufficient, nor does it establish a capacity or sparse-memory limit.
The earlier [CPython write-slot replay](../iterator-state/README.md#query-retarget-control)
reproduced 170/256 and 0/256, so the instrument can distinguish a
query-sensitive checkpoint from a constant on a separate task.


A post-hoc native forced-choice scoring pass reused the four verified
endpoints and 664 disagreement prompts per arm. No checkpoint ranked
both answers correctly on any of 332 paired contexts; mean
correct-direction log-odds shifts were under 0.002 nats in absolute
value in every seed/arm/slice at the scorer's precision. We did not
find a reliable query signal at the output that decoding was hiding.
This does not rule out an internal representation.

### Two-key artifact identity

| Arm | Seed | Endpoint manifest SHA-256 | Greedy evaluation SHA-256 |
| --- | ---: | --- | --- |
| value | 43 | `c13f59fb27e7765102f58c8baa34df42cd7186379ed9376a1d6add06864f50ee` | `8776a893da7e7a1b2357bf18b8e73f299c6264c6387e6ef583dc7ccefd87713c` |
| slot | 43 | `9416fc6a7d442852ce33c0f5a4569e6dc5ac51f5749172415093e70de66437c8` | `92fa3539598aaeba83c1e24d7d4a9d940a88633439cb131e733ac204da9a984a` |
| value | 47 | `fb1ab13047f8f8057b029f0e966b3cedaaa2dbfe42ebe0b8c9eb21cbdea6d5e8` | `f981f99cc5bd893861fbf39d8986ce9723fb635322b6899a5767b4ecc0520ec1` |
| slot | 47 | `3a816cc299f89aa5b50a22b1e9b0d918cc8f7684bb47ff7f56a78444d18af017` | `7d03553f16e524ea8246256aee5ef1fdef4374a354e468b143b6087f24d894d9` |

Frozen design SHA-256: `16052016d42b36d1a1a4f223b8e6c6497d4f8dda6a41dae421129106b8c36a63`.
Native packing audit SHA-256: `93fc4916fa5af07895799eaf1618b374636426f2360368ca79b2dbaf0087e296`.
Forced-choice summary SHA-256: `3486714ee1e8047752e8d7198f795dff37cdaf1f877ddccd40cbb47e514c3265`.


## Can the two-key selector learn in isolation?

Keep the same sparse model, seed-specific initial weights, 768
updates and 49,152 applied targets. Replace the 14,592 background
rows with additional selector examples: 24,576 selector documents
instead of 9,984, preserving the 312 trained key pairs and frozen
panel. The retest changes both selector dose and the presence of
background tasks; it is a learnability control, not an estimate of
mixture interference alone.

| Seed | Seen /16 | New pair /39 | New keys /28 | Paired disagreements /332 |
| ---: | ---: | ---: | ---: | ---: |
| 43 | 0 | 0 | 0 | 0 |
| 47 | 0 | 0 | 0 | 0 |

Both endpoints always emitted the first slot (1,328/1,328).
They also got none of the fact or inequality controls right, but
those tasks are absent from training and their answer labels are
outside this run's output alphabet. This is not a retention test.
More exposure within this budget did not qualify this selector.
Before changing model capacity, isolate the one-record key-match
task to distinguish learning identity matching from using it to
select a record.

| Seed | Endpoint manifest SHA-256 | Greedy evaluation SHA-256 |
| ---: | --- | --- |
| 43 | `479c970134ff1fcce114112b87ae91c207bed6710437f9e4e86f4df2424ee5b1` | `7e2e4a3db0da9cde9d48e2775f9a58593490833f1ed5be0662dd355a7c4ca579` |
| 47 | `6a555ccd78c6b91c047635ece3bf62249ef126589d43113f9ec0b8cf0d17ab5f` | `15e9bfde3fd7287a74e987f1d9bdbeb5a97d61f51910f2b3637025db17862d0e` |

Frozen design SHA-256: `8176c3b7b1dcf219ac465304002d75fe1e0638917ed5fd6706acf86ba2d41cc6`.


## One-record key matching

Remove the competing record and both values. Predict whether the
supplied query key equals the record key. Both roles use the same
raw token ID for a given key. Each run saw 24,576 balanced match and
mismatch documents at the same 768 updates and 49,152 applied
targets. The architecture and initial checkpoint payloads matched
the isolated two-record runs by seed. No background tasks were used.

A pair passes only if both the match and its otherwise identical
non-match variant are right. The frozen gates were 86/96 seen,
86/96 new tickets for familiar identities, and 50/56 held-out
identities, in both seeds. Novel tickets change the ticket, not the
key relation. The familiar key pairs are not a novel composition.

| Seed | Seen /96 | Novel tickets /96 | Held-out identities /56 |
| ---: | ---: | ---: | ---: |
| 43 | 70 | 64 | 0 |
| 47 | 96 | 96 | 0 |

On the held-out identities seed 43 always said no match and seed 47
always said match (112/112 each for their respective defaults). The
easier task is learnable on familiar identities, especially in one
seed; neither showed key-independent matching on this panel. This
is not a test of model capacity or memory geometry.

| Seed | Endpoint manifest SHA-256 | Frozen evaluation SHA-256 |
| ---: | --- | --- |
| 43 | `e0d84c5b8694a31a2fdb743c29faf92fbcc19607c71fd0aeb1100b27da0705ce` | `81102466874aa7e338a07a64ab4274a1d3a4f53649c50159f0a2132726e0d9f1` |
| 47 | `00f66af9e018ee74f832e25c4bff25b25316762645443f97eb7ed13fbd5f5e6d` | `d404c92357a3fa98b07098976b226c76a6a01e441bc5007f4915033f51b398be` |

Frozen design SHA-256: `8b231faf36548f5d6db105016d5ee9b15c6a94150dc0ade6343f9486d541e815`.


### Post-hoc identity-role check

Cross two keys through both record and query roles on new tickets.
A quartet passes only if both self-matches and both directed
mismatches are right. This CPU follow-up uses the same frozen
checkpoints, not a new training run.

| Seed | Both familiar /28 | One unseen /28 | Both unseen /28 |
| ---: | ---: | ---: | ---: |
| 43 | 16 | 0 | 0 |
| 47 | 28 | 6 | 0 |

For mixed identities, seed 43 missed every unseen self-match
(0/28); seed 47 got 28/28 unseen self-matches but just 10/28 and
14/28 on the two cross-direction mismatches. This is not only a
record-vs-query placement problem: each seed shows a different
fallback for unfamiliar identities. For exact identifier binding in
a bounded tool workflow, a deterministic matcher is the appropriate
reference. Before spending GPU on another selector variant, test
whether supplying the binding helps on a separate downstream state
decision, with wrong-binding and irrelevant-record controls.

CPU diagnostic summary SHA-256: `7880d3c0cb8ed379a1b1b6e101f8e31ce54d2d4429041e1382d7fb1e11328ef3`.

## Exact binding before a fixed state decision

No training was needed. Reuse the two direct-value checkpoints
from the two-key study (same verified endpoints). Both pass 32/32
fresh standalone tickets for the trained fixed inequality policy,
but the reversed equality wording scores 1/32 and 0/32. Do not use
these checkpoints to claim learned policy switching.

A code lookup binds the raw target bit, not the outcome. Cross four
pairs of key identities withheld from the two-key lessons, both
record orders, target and distractor bits, and the independent
reference bit in a 64-context CPU development grid. The true action
is the XOR of the actual bound bit and the reference bit. Compare
the existing standalone format with just the two operands
(projection), and the same suffix after the full two-record context.
In full context the first operand is missing, correct, or replaced
by the distractor bit. Deduplicate equivalent prompts and score
only 32 opposite-record cases for binding sensitivity.

| Seed | Projection /64 | Full, unbound /64 | Full, correct /64 | Full, wrong /64 | Correct on disagreements /32 | Wrong follows substituted state /32 | Correct despite both distractor values /32 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 43 | 64 | 40 | 48 | 32 | 24 | 24 | 24 |
| 47 | 64 | 32 | 48 | 32 | 24 | 24 | 24 |

Full unbound scored 16/32 on disagreements in both seeds. Correct
binding improved that to 24/32, but missed the predeclared 28/32
bar, as did the wrong-binding and irrelevant-value controls. With
the correct operand in full context, seed 43 failed all 16 cases
where both comparison operands were 1; seed 47 failed all 16
where both were 0. Neither of those failures occurs in the compact
projection. Removing context changes several things at once
(length, wording and exposure to irrelevant bits), so this does
not identify a specific mechanism.

Keep the compact operand projection as a scoped integration
positive control, not as evidence of general tool use. The entire
fixed policy is computable with exact code; that implementation
is the system baseline, not a result the model improves upon.
Use a new state decision that needs interpretation before
promoting a learned decision component.

Panel SHA-256: `3725f67d90ebf857bde933fd2412ee3715cd5f3da753208c312e022a2d33155c`.
Score summary SHA-256: `3e511cba204f34e2da28510c6adc1d9be03d5dfc52686b5c8eaa76d42248c6ff`.
