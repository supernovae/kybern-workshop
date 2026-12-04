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
