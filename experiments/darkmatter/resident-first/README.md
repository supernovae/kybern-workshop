# DarkMatter resident-first qualification

This is a new candidate, not a replacement for the [MaxMem design](../model.yaml), the [growth tiers](../tiers/README.md), the [A0–A4 ladder](../ablations/README.md), or the [capability program](../capability-directed/README.md). Runtime experiments remain in the [Arc B70 matrix](https://github.com/supernovae/intel-arc-training-lab/blob/main/docs/darkmatter-b70-tuning-matrix.md) and its [working follow-up](https://github.com/supernovae/intel-arc-training-lab/pull/4).

| Model section | Engram placement | Parameters from native inspect | Estimated peak/rank at 4K, not measured |
| --- | --- | ---: | ---: |
| [model-vram.yaml](model-vram.yaml) | ~2.000B device BF16, no training NVMe bank | 4,659,156,290 total | 26.09 GiB |
| [model.yaml](model.yaml) | ~8.000B BF16, one host cache sized to fit the declared rows; NVMe backing remains | 10,659,123,266 total | 21.30 GiB |

Both have a 2,048-wide, 12-block Shared-KV looped trunk (three passes, a separate 64-token local branch), a shared ~1.61B UltraMemV2 rank-8 fast-weight pool, and an estimated 779,970,626 active parameters per token. Both use the same vocabulary, role embeddings, case-sensitive [2,3,4]-gram addressing strategy, and base LM objective. The two Engram table geometries are different address spaces. They are not portable checkpoints and their comparison changes capacity and placement together. The 8B host variant's estimated cache payload is ~15.14 GiB; ~17.0 GiB is the slot-accounting estimate at width 128, and 18 GiB is the configured admission budget. Width 128 retains the row interface used by the larger designs; matching row width does not make their address spaces compatible. The compact-directory speedup from the small A2 bench is not assumed at this row count. These numbers came from Model Lab's schema validation, compose, inspect and staged-inspect paths on the A2 reference checkout (base `3d03ed954f798de6bafb84dfaa61b436e2f85856` plus the existing A2 experiment diff); no allocator, trained weights, serving speed, or corpus quality was inferred from them.

The CPU corpus-sizing smoke scanned up to 524,288 tokens from an existing prepared engineering pilot, not the final corpus. At the configured device geometry, per-head clobber rates were 9.9% for order 3 and 8.4% for order 4; across all eight heads those rounded to 0.0% on this sample. Order-4 singletons were 88.2% of distinct n-grams and 68.8% of occurrences. This exercises native addressing; neither a small-sample collision pass nor a hot row proves that the reader learns. No tokenizer, mixture, or table moduli were changed based on this sample.

## Start with the all-VRAM candidate

Use the [pilot](pilot.yaml) and [A2 optimizer section](optimizer.yaml) with an explicit local paths overlay carrying the tokenizer, dataset and separate run, cache and ledger roots; no paths from the ongoing benchmark should be reused for output.

```sh
R=experiments/darkmatter/resident-first
klab config compose "$R/pilot.yaml" model="$R/model-vram.yaml" \
  attention=experiments/darkmatter/attention-flex.yaml optimizer="$R/optimizer.yaml" \
  "$WORK/paths.yaml" --output "$WORK/resident-vram.yaml"
klab config validate "$WORK/resident-vram.yaml" --kind run
klab inspect "$WORK/resident-vram.yaml" --explain
klab stage "$WORK/resident-vram.yaml" --through warmup --runtime b70-dm \
  --output "$WORK/resident-vram-stage"
```

Run the host candidate in a separate store and override its bank path into that store. For a causal placement test, keep the ~2B table geometry and all training settings identical, changing only device versus fully resident host placement. Separately compare against a feasible same-width, 12-block dense-trunk reference at matched targets, and state differences in active FLOPs, batching and effective wall time. Do not compare these larger candidates against the 4K A2 headline as if they were the same workload.

### First four-B70 fit observation

The all-VRAM model ran two smoke updates, saved and reloaded, and ran all five warmup updates at 4K and 131,072 applied targets/update with no host/NVMe Engram backend. Warmup updates 3–5 averaged **13.28k targets/s** (9.85–9.89 s/update); the trainer reported **24.82 GiB peak reserved** and about **23.96 GiB peak allocated**. The first cold smoke update took 346.10 s, including initial compilation. These are short engineering observations, not end-to-end throughput or a production fit margin. Separate sealed warmup publication, same-checkpoint resumed continuation, and measured serving remain gates. This uses a much larger active shape than the 49.3k A2 baseline; the two rates are not a controlled backend comparison.

## Commodity-compute architecture sweep (planned)

The hardware budget is the existing Threadripper and four B70s. Design for a run that can actually finish, with VRAM headroom and checkpoint/validation time included. Chinchilla’s roughly 20 training tokens per parameter is a dense fixed-compute planning reference, not a minimum or a formula for loops plus sparse memory. Do not multiply stored Engram/PKM weights by 20 or count each reuse of a loop as new parameters. Track applied and unique targets, core and stored parameters, estimated active FLOPs/target, measured device/wall time, and sparse-row exposure separately.

| Test | What stays fixed | What it answers |
| --- | --- | --- |
| A2 host vs device Engram | 4K context, A2 shape, addressing, data order, batch, configured sparse optimizer and checkpoint cadence; verify actual update behavior | Whether moving Engram improves full-step and tail latency without a learning-path regression. Already queued; do not duplicate. |
| A2 two vs three passes | Four physical blocks, width 1,024, same memory sites/geometries, attention visibility, tokenizer and data | Whether the third pass buys measurable unseen-code or evidence-override performance, and how much it costs. Different FLOPs/target by design. |
| Wider/shallower vs narrower/deeper | Candidate shapes near the A2 estimated FLOP budget at 4K; compatible heads, memory geometry/sites and exact attention behavior; same data and target budget | Whether shape improves B70 step speed, learning per target, or both. Use allocation-free native inspect to select valid candidates rather than assuming a width is faster. Record parameter and FLOP differences; do not call an approximate match exact. |

Use same seed, tokenizer, fixed family-based holdouts and identical stream prefixes within comparisons. Confirm a comparable stable training recipe for each shape; disclose any necessary LR-only calibration before the main comparison. Screen timing on bounded runs; start learning curves with roughly 33M and 100M targets, then 200M/300M only if curves are separating or crossing in a decision-relevant way. These are screening budgets, not Chinchilla-complete training. Report matched applied targets to measure learning efficiency, and matched wall time (including periodic validation/saves) to decide which build actually belongs on the box. Score broad held-out loss, factual recall with memory ablations, executable unseen code, and changed/missing evidence. Confirm a winner on another seed and do not infer production superiority from a few updates. For the finalists, use measured durable throughput and learning-curve slopes, not best-step speed, to project a feasible token budget. Tune memory capacity after the core passes this screen.

References: [Chinchilla](https://arxiv.org/abs/2203.15556) supplies the fixed-training-compute framing; [Kaplan et al.](https://arxiv.org/abs/2001.08361) found weak average loss sensitivity to width/depth across many dense shapes, not identical throughput or capability on Xe2; [Beyond Chinchilla-Optimal](https://proceedings.mlr.press/v235/sardana24a.html) shows why a smaller model trained longer can make sense when serving cost matters; [Engram](https://arxiv.org/abs/2601.07372) motivates testing sparse capacity allocation, not transferring its allocation ratio to DarkMatter.

## Decisions backed by evidence, and what is still open

| Component | Start here | Evidence needed to promote |
| --- | --- | --- |
| Shared-KV GQA/recurrent trunk | Exact full-history outer and middle global attention plus the local branch. Keep full-context exact Flex as the 4K optimization candidate. | Validate compiled forward/backward and resume on this shape. Compare native and optimized paths without changing attention visibility. No 32K claim; qualify position schedule and trained retrieval separately. |
| PKM / UltraMem | Shared fast-weight pool, abstain gate, post-#846 unit-RMS implementation. | Report per-pool address use vs successful updates, optimizer and collective costs, headroom on the busiest rank, and interference on novel procedures. Test equal-budget routing/geometry alternatives only with an oracle or positive control. |
| Engram | Preserve case and boundary distinctions; keep learned row update checks. | Distinguish all-VRAM from DDR5 fit and from NVMe spill. Verify nonzero row updates, present/absent table effects, reset-to-initialization and reciprocal payload swap controls; run a conflicting-context override. Zero initialized-row forward NVMe reads required for a run called host-resident. |
| Readouts and routing | GRMC diagnostics enabled; pointer, JEPA, MTP and GRMC training changes are not bundled into this base comparison. | Each contender earns its slot by held-out utility per applied target and elapsed hour, plus a verified serving and export path. Candidate failures stay in the existing trackers. |
| Serving and growth | Full-prefix eager logits serve as the reference, not the performance target. | Exact incremental Shared-KV caching with per-pass local state and Engram boundary state: verify prefill, decode, reset, reorder and wrap, then measure TTFT, decode speed, and bytes/sequence. Verify memory transfer on a disposable checkpoint, including optimizer state if continuing training. Keep old logical IDs fixed; adding capacity is a versioned bank or explicit migration, never a silent modulus change. Existing memory-attach provides a weights-only transfer of the donor geometry, not optimizer-exact growth or a remap. |

## Learn while training

1. **Fit and reliability:** capture real per-rank peak/reserved/free VRAM, host RSS/cgroup headroom, collective wait/rank skew, prefetch and read/write counters, checkpoint foreground vs durable publication, and warmed plus end-to-end applied targets/s. Authenticate and reopen the checkpoint, continue for a short matched suffix against uninterrupted training, and exercise serving from that exact checkpoint. Log the stock-runtime result separately from experimental kernels.
2. **Prepare a small representative corpus release:** bind source licenses and exact tokenizer, normalize and dedup across splits, separate source/repository/problem families, report unique eligible and applied loss-bearing tokens by stratum, and verify train-only dose and near-duplicate checks. Run `klab data engram-sizing PREPARED_ROOT --config RUN.yaml` on verified materialized as well as held-out addressing audits; record collisions, active and rare-row coverage by order/head, and rights exclusions. A source list or short sizing sample is not a production corpus.
3. **Estimate returns from matched checkpoints:** use development at approximately 33M, 98M, 197M and 300M applied targets when present (250-step cadence; exact counts from receipts). At each checkpoint, report loss by stratum, exact code tests and evidence/abstain/override coverage, and matched interventions: full, Engram off, PKM off, both off, same-checkpoint initialized rows or an appropriate sham. Measure actual successful updates and recall benefit by repeat-count, collision and load bucket; keep later whole-family holdout untouched for confirmation. Report capability per applied target and elapsed hour, with exposed stalls rather than a best-step headline.
4. **Decide the next branch:** grow **core** when novel reasoning fails with memory off and a matched core increase improves it without eroding recall; grow **PKM** when controlled routing shows a learned value benefit and scan/selection stats implicate a capacity or load limit; grow **Engram** when learned rows help and benefit saturates where verified collisions or insufficient useful slots occur. If neither memory system beats its matched sham or it breaks live overrides, keep it parked or remove it. Compare one intervention at a time under equal applied-token budgets; confirm winners across paired seeds before opening the final split. Never scale from lower loss, slot occupancy, or throughput alone.
