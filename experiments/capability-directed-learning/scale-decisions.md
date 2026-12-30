# DarkMatter: decisions before scaling

This is the decision layer for the [capability matrix](README.md#what-we-need-to-learn-before-the-full-run) and [results ledger](results/README.md). **Keep** means carry forward the stated baseline or measurement practice, not that a capability is solved. **Test** means a bounded result could change the larger recipe. **Hold** means leave that intervention out of the next candidate recipe; preserve its evidence. This page does not change any production declaration.

| Decision | Status and evidence | What would change the call |
| --- | --- | --- |
| Checkpoint, delivery and scoring controls | **Keep.** Verify actual sampled examples, applied target counts, checkpoint identity, and recoverability. The [24.576M run](python-semantics/diagnostic-24576m-status.md#matched-pilot-finished-the-frozen-answer-format-hit-a-floor) resumed successfully, but both arms then scored 0/384 under the frozen answer format. A lower loss did not establish behavior. | Qualify the response format and a simple positive control before training against a hard panel. Use both answer-changing and answer-preserving edits. |
| Small-data lesson coverage | **Test.** [Full identifier variation](iterator-state/README.md#identifier-diversity-across-model-sizes) improved strict unseen-name pairs at ~10M from 88 to 144 and 76 to 169 out of 192. This is specific to that lookup task and architecture. | Use the retained checkpoints to qualify a fresh lookup panel: base, target edit, adjacent distractor edit, far distractor edit. The [fresh retained-checkpoint test](iterator-state/lookup-controls.md) cleared baseline competence at 95/96 and 96/96 with no adjacency deficit. Novel target strings scored 79/96 and 95/96. Keep lookup as a positive control; skip the proximity fix and require a fresh composition with headroom before another data treatment. |
| Standalone integer comparator; generic proximity and enrichment | **Hold as recipes.** [Standalone comparator](operator-standalone/README.md) failed qualification; [near-gap coverage](https://github.com/supernovae/kybern-workshop/pull/178) reduced false changes with worse equality recall and no reliable improvement in balanced discrimination. [Co-batching](iterator-state/README.md#answer-changing-pair-proximity) did not yield a repeatable win. | Reopen only with a distinct hypothesis, an answerable benchmark, and no loss on the opposite side of the distinction. Do not scale the current comparator or add blanket coverage based on loss alone. |
| Adaptive mixture reweighting | **Hold.** The [10M base-mix pilot](base-mix-10m/RESULTS.md) did not establish meaningful held-out transfer. | Match equal-budget replay versus genuinely fresh rule coverage where an independent panel is sensitive to both. |
| Typed decisions and tool/state behavior | **Test narrowly.** The [typed-decision controls](results/README.md) support a bounded selector, not free-form or closed-loop reliability. | Require exact allowed actions, follow-through and abstention/error rate on unseen workflow families. Report closed-loop outcomes separately from selecting a valid label. |
| Sparse runtime and looped baseline | **Keep as benchmark anchor.** [Matched 300M B70 records](https://github.com/supernovae/intel-arc-training-lab/blob/main/docs/quad-b70-gate1.md) show the options that ran and their operating costs. They are not a whole-model or memory-attribution verdict. | Confirm fit, checkpoint/resume and sustained rate on the intended sparse build. Dense at the proposed sparse capacity is not a required comparison. |
| Engram density | **Test exposure, not occupancy.** The [ROCm Engram smoke](results/README.md#engram-and-typed-action-controls) had a floor on the capability panel. Current sizing is not sufficient for a promotion decision: reset/skip address parity and receipt identity need verification. Folding aliases is different from hash-row collisions. | First qualify frequency-bucketed recall and override. Hold table geometry, hash rules and optimizer fixed; vary recurrence or diverse contexts for source-attested associations at matched exposure budget. Score same-checkpoint memory on/off and report the contribution as inference reliance, not a training-effect estimate. |
| PKM density | **Test learned updates separately.** Log row selections versus updates, top-1% slot concentration, unused rows within the observed window, abstention, and update/gradient strength. These can explain a result; more occupied slots alone is not a win. | Keep routing geometry and read budget fixed first. Track held-out recall by exposure, algorithmic and contradictory-context controls, and measured throughput. Use separate factual and algorithmic memory deltas, not SSI alone. Isolate PKM only with a supported, verified intervention; do not call zero-all-memory a PKM-only test. |

## Latest ROCm runtime check

A 16-update BF16 smoke on the RX 7900 XTX verified a full checkpoint after 3,072 supervised targets with small device Engram and fast-weight PKM enabled. The unpatched run stopped before training: deterministic ROCm rejected weighted counting in the masked Engram diagnostics. The [Model Lab fix and hardware verification](https://github.com/supernovae/model-lab/pull/847) replace that count only in the affected mode. This qualifies the patched runtime path, not checkpoint reproducibility, sparse density, or a larger model.

## Latest ROCm behavior check

The [synthetic recall qualification](results/rocm-synthetic-recall.md) reached 3132/32 common and 2427/32 rare recall on fresh tickets, but went 0/64 on strict live-value overrides in each seed. All greedy answers stayed identical with Engram bypassed. Keep this as a recall positive control; hold sparse density changes until the model demonstrates that it can select a supplied value instead of defaulting to a constant.


The [two-key follow-up](results/rocm-synthetic-recall.md#two-one-token-keys-select-the-record-or-return-its-value)
removed multi-token key ambiguity and split selecting a record from
emitting its value. Neither arm passed an exact seen group in either
seed: the direct models returned OR and the slot models picked a
constant position. Hold this mixed lesson and sparse-geometry changes.
Qualify the selection objective in isolation before attributing the
failure to scale or spending a larger training budget.

[Isolating the selector](results/rocm-synthetic-recall.md#can-the-two-key-selector-learn-in-isolation)
at the same total budget still gave 0/16 exact seen groups in each
seed. Keep the scale hold. Qualify one-record key matching before
running another two-record mixture or tuning sparse density.

[One-record matching](results/rocm-synthetic-recall.md#one-record-key-matching)
reached 64/96 and 96/96 for familiar identities on fresh tickets, but
0/56 in each seed on held-out identities. Keep it as a narrow
familiar-key control; require fresh-identity transfer before trying
to compose it into record selection. Do not scale this as a
candidate training recipe.

[Exact binding plus a fixed decision](results/rocm-synthetic-recall.md#exact-binding-before-a-fixed-state-decision)
passed 64/64 per seed when only the selected bit and reference reached
the model. Keeping the raw records in the prompt cut both to 48/64;
the opposite-record and irrelevant-value gates did not clear.
Keep compact projection as a narrow control. Hold learned binding
and prompt-only handoff for the larger recipe.

## Operating order

1. **ROCm behavior lane:** cheaply qualify an existing model on a new panel before spending GPU time. Freeze the train/development/final splits and practical decision bars before any new training. Only advance a result when the same benefit appears in both seeds and the paired negative/retention control does not materially regress.
2. **Sparse lane:** measure useful access before increasing geometry. Start with Engram and PKM as separate questions. First make raw keys, folded keys, actual rows and report identity agree where applicable. Then test one exposure or optimizer change at a time on a small sparse surrogate, with rare/common facts, algorithmic controls and a contradictory context slice. Hold layout, active operations and applied targets fixed. Use observed window length on tiny runs instead of interpreting an unfilled rolling window as dead capacity.
3. **Larger-run handoff:** advance a result to a short architecture-matched pilot only after it establishes a behavioral benefit at fixed applied targets, preserves the controls, and has a reasonable measured cost per GPU-hour. Remeasure on the target hardware before incorporating it into a long run. If only loss, routing concentration, or throughput moved, keep the measurement and the baseline; do not present it as capability evidence.
