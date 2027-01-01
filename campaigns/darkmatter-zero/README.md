# DarkMatter — Zero-Identity Symbolic Compiler & Waymark Gate

**Overview** · [Architecture](ARCHITECTURE.md) · [Evidence](EVIDENCE.md) · [Experiments](EXPERIMENTS.md) · [Open Questions](OPEN_QUESTIONS.md)

This campaign holds the immutable YAML declarations, commands, and pilot records for **DarkMatter**—a persona-free unified `32,768`-vocab modular natural-language symbolic compiler composed strictly over serialized interfaces: a `49.69M`-active upstream **Forager** (`fg20`, closed-loop 2-hop `PROBE -> INSPECT`), a `130.60M`-active dual-depth Engram **Transducer** (`dm28`, warm-started from `dm28`'s `14.86B` code/agentic/K-12-anchor base, zero PKM), a conditional `391.30M`-active **Code Patch Synthesizer** (`cs33-400m-execmix`, `10.00B` code-first base + execution-verified real-Python SFT, dormant at `0` FLOPs outside `PROPOSE_PATCH`, hot-swappable with `130.6M` `cs28`) behind a deterministic Rust compiler boundary (`crates/klab-ir`) and pluggable `klab.backends` / `klab fabric` multi-backend `StepFabricRunner` + zero-FLOP SSA macro crystallization (`klab.ir.crystallize`), and a separate `49.69M`-active calibrated diff-visible **Waymark** discriminative gate (`wm32-v2`).

- **[Architecture](ARCHITECTURE.md):** 3-Graph separation (`pack.yaml`), 3-lobe composition + upstream Epistemic Foraging + conditional asymmetric Lobe 4, flat-SSA + ByteLevel `Ġ` ABI, Rust + diff-visible Waymark two-layer airlock, gated mutations, step-function workflow normalization (`NormalizedStepFeedback`), zero-FLOP crystallization, Guided 10-step Glass-Box Demo, and Cross-Size Cold-Resume.
- **[Evidence](EVIDENCE.md):** Current measured capabilities, Active / Sparse / Active-FLOPs accounting across all 4 lobes, qualified `v1`–`v4 final` + zero-shot multi-pack + messy-human stress (`0.6667`) + `0/8/32/128`-shot adaptation curve + diff-visible Waymark (`24/24` `#1009`-normalized hard veto `@0.05`, `0/36` `frr@05`, `0` selection regret) + Cross-Size Cold-Resume + 3-lobe 200-distractor foraging + Code Airlock 4-tier repair (`12/12` Tier 3a, `15/30` frozen Tier 3b, `15/18` Tier 4 on `cs33-400m-execmix`, `100%` oracle fidelity) + one-shot `code_final_v1` receipt (`8/90` visible / `0/90` hidden), and honest limitations.
- **[Experiments](EXPERIMENTS.md):** Full Rung 0–33 iteration ladder with negative and held results kept intact.
- **[Open Questions](OPEN_QUESTIONS.md):** Track C Phase 9 (Rung 34+: targeted hunk/long-horizon editing, scaled execution-verified real-repo bug fixes, docstring-visible `wm34`, and freshly sealed `code_final_v2`), compiled static-shape sub-500 ms decode, cross-family lobe interchangeability, and edge Engram extraction.

**Latest Record:**
- [2027-01-01 Rung 33 — Anti-Overfit & Execution-Verified Lobe 4 SFT (`cs33-400m-execmix`), Waymark `min_p_accept` Audit, `#1002/#1003/#1004/#1012` Hardening & One-Shot `code_final_v1` Qualification](results/2027-01-01-rung33-anti-overfit-sft-and-waymark-policy.md) *(`model-lab#1015` @ `6999736d`, CI green `5/5`, locked `fg20`/`dm28`/`wm32-v2`, `0` new pretraining: Gate 0 established `cs28 ∪ cs32 = 38/60` and kept `waymark_min_p_accept=None` after proving `>= 0.02` costs `38.9%–50.0%` valid-gold FRR; `klab corpus compile-exec-bugfix` mined `329` unique execution-verified real Python functions [`580` failing AST-mutant pytest pairs, `0%` AST overlap] from `2.56M` `stack-edu` docs; curing the step-100 cliff pushed 3-seed `cs33-400m-execmix` + locked `wm32-v2` to **`12/12` Tier 3a**, all-time high **`15/30` (`0.5000`, `3/3` on `ho_01/05/06/07/10`) frozen Tier 3b**, and **`15/18` (`0.8333`) Tier 4** [`42/60 = 0.7000`, `+4` over `cs28 ∪ cs32`, `100%` oracle fidelity, `0/90` regret, `0` diff truncations]; clearing all 4 gates triggered the one-shot **`code_final_v1` (`94e7a56c...`, `n = 90`, now consumed)** qualification at **`8/90` visible / `0/90` hidden** [`7/90` `PATCH_FENCE_INVALID` at `max_new_tokens=256`, `6/8` hidden-fail patches scored `p_accept <= 0.0063` by `wm32-v2`])*
- [2027-01-01 Rung 32 — Asymmetric Lobe 4 Scaling (`5.00B -> 10.00B`, `cs32-400m`), Guard-Weakening & `#1009`-Normalized Waymark (`wm32-v2`), Sampling Sweep & Pre-Registered `code_final_v1` Hold](results/2027-01-01-rung32-cs400m-10b-and-wm32.md)
- [2026-12-31 Rung 31 — Diff-Visible Waymark (`wm31`), 300-Eval Selection-Regret Audit, Sealed `code_final_v1` & Live 10-Step Glass-Box Demo](results/2026-12-31-rung31-diff-waymark-regret-and-sealed-final.md)
- [2026-12-31 Rung 30 — Asymmetric `391.3M`-Active Conditional Lobe 4 (`cs30-400m`), Code-First `32k` WSD Pretraining, Clean Synthetic vs. Real-Bugfix Blend & Cross-Size 4-Lobe Cold-Resume](results/2026-12-31-rung30-asymmetric-lobe4-400m.md)
- [2026-12-30 Rung 29 (Track C, Phase 4 — Zero Retraining of Lobes 1–3) — Assertion-Delta Feedback, 78-Archetype Mechanical AST-Mutation Bug Factory & `seq_len: 1024` Conditional Lobe 4 (`cs29r2`)](results/2026-12-30-rung29-assertion-delta-and-algo-factory.md)
- [2026-12-30 Rung 28 — Overnight WSD Scaling (`9.59B -> 14.86B` `32k` Tokens, `0` Extra Inference FLOPs): K-12 Anchor Recovery, Code & Agentic-Transition Pretraining & Controlled Unchanged-SFT Causal Check (`dm28` & `cs28`)](results/2026-12-30-rung28-wsd-15b-code-agentic.md)
- [2026-12-29 Rung 27 (Track C, Phase 3 — Zero Retraining of Lobes 1–3) — Decoupled `PatchPayloadStore` ABI, Transitive Test Discovery, Hidden-Oracle Verification & Conditional Lobe 4 Code Patch Synthesizer (`cs27`)](results/2026-12-29-rung27-patch-payload-and-lobe4.md)
- [2026-12-29 Rung 26 (Track C, Phase 2 — Zero New Pretraining) — Step-Function Workflow Normalization, Additive `v4j` Code-Airlock Base Loop & Option A vs. Option B Audit](results/2026-12-29-rung26-code-airlock-sft-and-workflow-norm.md)
- [2026-12-29 Rung 25 (Track C, Phase 1 — Zero Retraining) — Generic `CodeAirlockBackend`, Pluggable `ToolchainAdapter`, `code-airlock.pack.yaml` & Gate −1 Zero-Shot 3-Lobe Audit](results/2026-12-29-rung25-code-airlock-and-gate-neg1.md)
- [2026-12-29 Rung 24 (Track B) — Waypath Hardening (`#954`/`#955`/`#961`) & Fresh-Bytes K-12+ / Colloquial / CSE WSD Continuation (`4.80B -> 9.79B` `32k` Tokens)](results/2026-12-29-rung24-k12plus-fresh-wsd-10b.md)
- [2026-12-28 Rung 23 (Track A) — Waymark Bit-4 Hardening (`wm23`), Native Zero-Shot `waypath` (`dm23`) & Graph-Aware `link` Schema Headers](results/2026-12-28-rung23-waymark-bit4-waypath-and-links.md)
- [2026-12-28 Rung 22 — Waypath: Generic Read-Only Messy-Web Forensics, SimHash Slop Collapse, Air-Gapped Injection Quarantine & Attestation Card](results/2026-12-28-rung22-waypath-web-attestation.md)
- [2026-12-28 Rung 21 — `Gate -1` Discipline, Architecture-Aware Tokenizer Forecast, `STATIC_REJECT` Reconciliation, FK Schema Links, Hardened `S6b` & Zero-Training `4k/32k` Cross-Lobe Attribution](results/2026-12-28-rung21-gate-minus-one-and-crosslobe-attribution.md)
- [2026-12-28 Rung 20 — All-3-Lobes `32,768`-Vocab K-12 Unification (`fg20` + `dm20` + `wm20`) & 2-Hop Waypoint Execution (`v4h`)](results/2026-12-28-rung20-unified-32k-3lobe-and-2hop-exec.md)
- [2026-12-28 Rung 19 — Unified `32,768`-Vocab Regularized SFT (`dm19`), `v4g` 3-Column Role Contrast & Bounded 2-Hop Foraging (`fg14`)](results/2026-12-28-rung19-32k-unification-and-2hop.md)
- [2026-12-27 Rung 18 — Mechanical Tokenizer Bake-Off (`4,096` vs `V* = 32,768`) & Controlled K-12 WSD Scaling](results/2026-12-27-rung18-vocab-bakeoff-and-k12-scaling.md)
- [2026-12-27 Rung 17 — Controlled K-12 Zero-Identity WSD Pretraining Scaling (`1.0B -> 2.56B -> 4.99B` Tokens)](results/2026-12-27-rung17-k12-zero-id-wsd-scaling.md)
- [2026-12-26 Rung 16 — Closed-Loop Conflict Foraging & Generic 200-Endpoint OpenAPI 3.x Adapter (Zero Retraining)](results/2026-12-26-rung16-openapi-and-closed-loop-foraging.md)
- [2026-12-26 Rung 15 — Incremental `PointerKVCache`, `SubspaceBus` Cached Parity & Shared-Prefill Batched `K`-Candidate Decode (Zero Retraining)](results/2026-12-26-rung15-pointer-kv-cache-speedup.md)
- [2026-12-26 Rung 14 — Additive Crossed Relational Curriculum (`v4f`), Idiom-Aware Waymark (`wm14`), Messy-Human Stress Test & `0 / 8 / 32 / 128`-Shot Marginal Adaptation Curve](results/2026-12-26-rung14-relational-curriculum-and-adaptation-curve.md)
- [2026-12-26 Rung 13 — Closing the 3-Lobe Zero-Overlap Idiom Loop (`fg13 35M` + `dm13 108.6M` + Locked `wm11e 35M`)](results/2026-12-26-rung13-3lobe-idiom-grounding.md)
- [2026-12-26 Rung 12 — One-Shot `v4 final` Qualification (`dm10 + wm11e`), Bounded Upstream Epistemic Foraging & 3-Lobe Composition (`fg12` 35M)](results/2026-12-26-rung12-epistemic-foraging-and-3lobe-composition.md)
- [2026-12-25 Rung 11e — `[TAG]` Bare-Residual & Follow-Up Drop Waymark (`wm11e`) & Conditional `v4 final` Gate](results/2026-12-25-rung11e-v4-final-qualification.md)
- [2026-12-25 Rung 11d — Probe Calibration Parity (`T*`), Calibrated 3-Seed Audit & Conditional `v4 final` Gate (Zero Training)](results/2026-12-25-rung11d-calibration-parity-and-v4-final.md)
- [2026-12-25 Rung 11c — Imperative Polarity Waymark (`wm11c`), `48/48` XOR + `95/96` Dual Binding & Conditional `v4 final` Gate](results/2026-12-25-rung11c-v4-final-qualification.md)
- [2026-12-25 Rung 11b — Symmetric Dual-Modifier Waymark (`wm11b`), 6/6 Qualification Battery & Doc Refactor](results/2026-12-25-rung11b-wm-symmetry-and-qualification.md)
- [2026-12-24 Rung 11 — `v4d` Schema Diversity, Dual-Pack Cold-Resume Brain Transplant, Hardened 19-Item Day 1 Assay & Conditional `v4 final` Gate](results/2026-12-24-rung11-v4-final-qualification.md)
- [2026-12-24 Rung 10 — Annotated Schema Metadata Boundary, Cold-Resume Brain Transplant, Conditional `v4 final` Gate & Day 1 Epistemic Assay](results/2026-12-24-rung10-schema-metadata-v4-final-and-day1-assay.md)
- [2026-12-24 Rung 9b — Complete SSA ByteLevel Alignment, Procedural High-Cardinality `v4b` Corpus & Balanced `v3` Retention](results/2026-12-24-rung9b-v4-alignment-and-cardinality.md)
- [2026-12-24 Rung 9 — Universal `v4` Primary Core (`dm9` 108.6M) + `v4` Waymark (`wm9` 35.0M), Zero-Shot Dual-Pack Proof & Live Neural Glass-Box Verification](results/2026-12-24-rung9-v4-universal-core-and-zeroshot-packs.md)
- [2026-12-24 Rung 8 — Generic Declarative Knowledge Packs (`pack.yaml` + `fts`), Zero-Shot Dual-Vertical 3-Graph Partition Audit & 4-Pane Glass-Box Web Demo](results/2026-12-24-rung8-declarative-packs-and-glassbox.md)
- [2026-12-23 Rung 7b — Dual-Modifier Per-Span Binding (`wm7b`), Calibration-Aware SFT & Full 3×3 Cross-Lobe Audit](results/2026-12-23-rung7b-wm7b-binding-and-pareto.md)
- [2026-12-23 Rung 7a.6 — Exact Numeric Identity Audit, Production `WaymarkCalibration` Wiring & 128-Case Dual-Modifier Binding Check (Zero Training)](results/2026-12-23-rung7a6-precision-calibration-and-binding.md)
- [2026-12-23 Rung 7a.5 — Parameterized Plugin Target Binding, 64-Case 4-Way Crossed Polarity Proof, `wm7` Calibration Pareto & Deterministic SSA Ambiguity Engine (Zero Training)](results/2026-12-23-rung7a5-crossed-polarity-calibration-and-ambiguity.md)
- [2026-12-23 Rung 7a — De-Biased `35M` Waymark (`wm7`): Closing the P1 Polarity, Position & Framing Proof](results/2026-12-23-rung7a-wm7-debias-and-p1-proof.md)
- [2026-12-23 Rung 6c — Fabric Security Hardening, Combined `Veto -> Joint` Policy, 3×3 Cross-Lobe Matrix & Polarity Baseline (Zero Training)](results/2026-12-23-rung6c-fabric-security-and-crosslobe.md)
- [2026-12-23 Rung 6b — Shortcut-Free `35M` Waymark Audit (`wm6b`), `klab.backends` Plugins, `klab fabric` CLI & Zero-FLOP Crystallization](results/2026-12-23-rung6b-wm35m-and-fabric.md)
- [2026-12-23 Pre-6b Hardening, 5-Condition Frozen-Candidate Waymark Audit & Qualification Controls](results/2026-12-23-pre6b-hardening-and-waymark-audit.md)
- [2026-12-23 Rung 6a — Dual-Depth Engram Backbone Swap (`108.6M` Active, Zero PKM), `1.0B`-Token Scaling Proof & Engram Packing Law](results/2026-12-23-rung6a-backbone-scaling-and-engram-packing.md) *(3 paired seeds `41, 42, 43` on 4× B70, exact unchanged Rung 5b `v3` corpus & tokenizer, `2,160` total outputs, **`0/2,160` leaks/lexicon violations**: dropping inert `28.8M` PKM -> `d=768, 16L` + asymmetric `[2, 10]` Engram (`131K` 2-gram / `524K` 3-gram, `memory_dim=32`) ran **+42.7% faster (`211.3k tok/s`)**, cut 1B lexical loss to `1.81997`, cut `v3` val loss **`-48.0%`** (`0.01285 -> 0.00668`), jumped `v3 heldout` to **`1.000` parse / `0.882` exec** (`+9.0 pts` `K=1`), jumped `v3 final` **`+12.5 pts` exec** (`0.649 -> 0.774`, `s41 = 0.875`, `1.000` egress), and jumped live air-gapped multi-turn episodes **`+25–29 pts`** (`0.787` `heldout` / `0.602` `final` at `K=4` `wm5b`, `clarify_bind 1.000` `heldout` / `0.889` `final`, 3-turn `propose_revise_commit_chain` **`+50.0 pts`** `0.278 -> 0.778` `heldout` & **`+38.9 pts`** `0.139 -> 0.528` `final`); includes per-site Engram ablation & micro/macro packing law)*
- [2026-12-23 Rung 5b — 3-Seed Multi-Backend Qualification, Live Multi-Turn Interactive Episodes & One-Shot `v3 final` Unsealing](results/2026-12-23-rung5b-multiturn-qualification.md)
- [2026-12-22 Rung 5 — Multi-Backend Step-Function Fabric, Gated `PROPOSE_WRITE`, and Backbone Expansion Diagnostic](results/2026-12-22-rung5-step-fabric-pilot.md)
- [2026-12-22 Rung 4 — 3-Seed Qualification & One-Shot `final` Unsealing](results/2026-12-22-rung4-final-qualification.md) *(3 paired seeds `41, 42, 43` on 4× B70, `576` total v2 items: `v2 heldout` `K=4` veto **`0.983 ± 0.012` parse**, **`0.767 ± 0.034` exec**, **`0.991 ± 0.009` abstain F1**, **`0.979 ± 0.018` egress**, **`0.930 ± 0.010` composite** -> one-shot **`v2 final` `K=4` veto `0.938 ± 0.018` parse**, **`0.753 ± 0.024` exec (`-1.4 pts`)**, **`0.991 ± 0.009` abstain F1**, **`0.993 ± 0.012` egress**, **`0.919 ± 0.015` composite (`-1.1 pts`)**, `multi_hop 0.958`, `halt_residual 0.958`, `unseen_schema 0.542`, **`0/576` leaks/lexicon violations**; 3-seed `wm4` `0.9988 ± 0.0005` prov / `0.9110 ± 0.0094` joint)*
- [2026-12-22 Rung 3d Intel Arc Pro B70 ByteLevel Alignment Pilot](results/2026-12-22-rung3d-xpu-pilot.md)
- [2026-12-22 Rung 3c Intel Arc Pro B70 Remediation Pilot](results/2026-12-22-rung3c-xpu-pilot.md)
- [2026-12-22 Rung 3b Intel Arc Pro B70 Capability Pilot](results/2026-12-22-rung3b-xpu-pilot.md)
- [2026-12-22 Rung 3a Intel Arc Pro B70 Scaling Pilot](results/2026-12-22-rung3a-xpu-pilot.md)
- [2026-12-22 Rung 2d Intel Arc Pro B70 Pilot](results/2026-12-22-rung2d-xpu-pilot.md)
- [2026-12-22 Rung 2c Intel Arc Pro B70 Pilot](results/2026-12-22-rung2c-xpu-pilot.md)
- [2026-12-21 Rung 2b Intel Arc Pro B70 Pilot](results/2026-12-21-rung2b-xpu-pilot.md)
- [2026-12-21 Rung 2a Intel Arc Pro B70 Pilot](results/2026-12-21-rung2a-xpu-pilot.md)
- [2026-12-21 Rung 1b Intel Arc Pro B70 Pilot](results/2026-12-21-rung1b-xpu-pilot.md)
- [2026-12-21 Rung 1 Intel Arc Pro B70 Pilot](results/2026-12-21-rung1-xpu-pilot.md)
- [2026-12-21 Rung 0 Intel Arc Pro B70 Seed Pilot & 5-Rung Ladder](results/2026-12-21-seed-xpu-pilot.md)

## Current Status (Rung 33 — Anti-Overfit & Execution-Verified `cs33-400m-execmix`, Waymark Policy Audit & One-Shot `code_final_v1` Qualification)

### Current 4-Lobe Unified `32,768`-Vocab Sizing (`klab inspect`)

| Lobe | Role | Checkpoint | Active Params | Sparse Lookup Params | Total Params | Approx. Active FLOPs/tok (`fwd`) | Active When |
| --- | --- | --- | ---: | ---: | ---: | ---: | --- |
| **Lobe 1** | Upstream Forager | `fg20` *(locked R20)* | `49.69M` | `20.98M` | `70.67M` | `99.38M` | Open-world `200+`-table foraging |
| **Lobe 2** | Primary Core Transducer | `dm28` *(locked R28, `14.86B` base)* | `130.60M` | `167.81M` | `298.41M` | `261.20M` | All queries (`[INGRESS]` / `[EGRESS]`) |
| **Lobe 3** | Discriminative Waymark Gate | `wm32-v2` *(locked R32, `#1012`-norm diff `T*`)* | `49.69M` | `20.98M` | `70.67M` | `99.38M` | Candidate gating (`K=4`, unified diff visible on patches) |
| **Lobe 4** | Conditional Code Patch Synth | **`cs33-400m-execmix`** *(R33, `10.00B` base + exec-verified SFT)* | **`391.30M`** | `167.81M` | **`559.11M`** | **`0` dormant** / `782.61M` | Strictly on `code.PROPOSE_PATCH` (`130.6M cs28` hot-swappable) |

Default 3-lobe active footprint: **`229.98M` active (`459.97M` fwd FLOPs/tok)**. Conditional 4-lobe footprint on `PROPOSE_PATCH`: **`621.29M` active (`1,242.57M` fwd FLOPs/tok)** (`360.58M` with compact `130.6M` Lobe 4).

- **Measured Highlights (Rungs 28–33, `3` Paired Seeds, `0` Leaks):**
  - **Rung 33 Anti-Overfit + Execution-Verified Lobe 4 SFT (`cs33-400m-execmix`), Waymark Policy Audit & One-Shot `code_final_v1` Qualification (`model-lab#1015` @ `6999736d`, `0` new pretraining, locked Lobes 1–3):** Gate 0 established `cs28 ∪ cs32 = 38/60` and kept `waymark_min_p_accept=None` (`>= 0.02` costs `38.9%–50.0%` valid-gold FRR). `klab corpus compile-exec-bugfix` mined `329` unique execution-verified real Python functions (`580` failing AST-mutant pytest pairs, `0%` AST overlap) from `2.56M` `stack-edu` docs. Curing Rung 32's step-100 cliff (`peak 1e-5`, `35%` clean R32 code replay, `150` steps), 3-seed `cs33-400m-execmix + wm32-v2` held `12/12` Tiers 1–2 (`cs33` dormant), hit **`12/12` (`1.0000`) Tier 3a**, all-time high **`15/30` (`0.5000`, `3/3` on `ho_01/05/06/07/10`) frozen Tier 3b**, and **`15/18` (`0.8333`) Tier 4** (`42/60 = 0.7000`, `+4` over `cs28 ∪ cs32`, `100%` oracle fidelity, `0/90` regret, `0` diff truncations). Clearing all 4 pre-registered criteria unlocked one-shot **`code_final_v1` (`94e7a56c...`, `n = 90`, now permanently consumed)**, which recorded **`8/90` (`0.0889`) visible / `0/90` (`0.0000`) hidden-oracle pass** (`7/90` `PATCH_FENCE_INVALID` at `max_new_tokens=256`, `6/8` hidden-fail patches scored `p_accept <= 0.0063` by `wm32-v2`), isolating length/complexity and docstring-visible Waymark as the direct Rung 34 levers. See [Rung 33 Report](results/2027-01-01-rung33-anti-overfit-sft-and-waymark-policy.md).
  - **Rung 32 Asymmetric Lobe 4 Scaling (`5.00B -> 10.00B`), `#1009`-Normalized `wm32-v2` & Strict `code_final_v1` Hold (`model-lab#1006` @ `1f8d4ade`, `0` retraining of Lobes 1–2):** Gate 0 sampling sweep proved `2.50×` unique ASTs (`2.03 -> 5.07`) added `0` hidden solves (`9/30` flat) and `+2` `ho_08` shortcuts. Continuing `cs30-400m`'s un-decayed trunk to `9.60B` + `10.00B` cooled beat both `cs30-400m (5B)` and `dm28 (14.86B)` on **all 6 validation splits** (`r28_code_agentic 0.6518`, `r30_code_first 0.6673`, `r32_code_cont 0.6392`, `r17_k12 0.7110 bpb`). On the exact unchanged Arm 1 `code_synth` SFT cache (`eval every 100 steps`), **`cs32-400m_best (step 100) + wm32-v2:best`** held **`12/12` Tiers 1–2 (`cs32` dormant)**, lifted frozen Tier 3b to **`11/30` (`0.3667`, unlocking stateful `ho_10_peak_count 2/3`)**, and lifted `400M` Tier 4 to **`14/18` (`0.7778`)** at **`100%` oracle fidelity and `0/60` selection regret** (`9/12` Tier 3a), isolating the 78-archetype synthetic SFT overfitting peak at `step 100`. Fixing `#1009` quote churn showed `wm32-v2:best` beats `wm31` on normalized `cd_val` (`0.8050` vs `0.7722`), hits **`24/24` (`100%`) `hv@05` (`0/36` `frr@05`)**, holds `48/48` XOR / `96/96` Dual / `33/33` core Bit-4, and live-vetoes **`2/2` hidden-fail `ho_03` shortcuts** that `wm31` passed. `code_final_v1` (`94e7a56c...`) remained strictly **SEALED (`0` peeks)**. See [Rung 32 Report](results/2027-01-01-rung32-cs400m-10b-and-wm32.md).
  - **Rung 31 Diff-Visible Waymark (`wm31`), 300-Eval Regret Audit & Sealed `code_final_v1` (`model-lab#1001` @ `b4872fee`, `0` retraining of Lobes 1/2/4):** Exposed bounded unified diffs (`format_waymark_patch_prompt`, `diff_visible: true` sidecar) to Lobe 3 (`wm31`, trained on `corpus-v4k` with `70K` AST-disjoint code-diff pairs, `0%` overlap). Achieved **`36/36` (`1.0000`) pairwise**, **`36/36` invalid veto `@0.50`**, **`21/24` (`0.8750`) hard veto `@0.05`** (`12/12` shortcuts, `9/12` dropped guards), and **`0/36` gold FRR** on the 24-case Unseen Code-Diff Veto Panel, plus **`3/3` real `ca_patch_03` missing-guard vetoes**. Eliminated **`5/5` (`100%`) `opaque wm26` false-veto regrets across `300` locked Lobe 4 evals (`0/300` regret, lifting `cs30-400m-synth best` and `cs28 best` Tier 3a to `12/12 = 1.0000`)**, isolated Tier 3b's `10/30` ceiling to Lobe 4 generation (`hidden_pass@1 == hidden_pass@4`), preserved `42/42` Bit-4 / `48/48` XOR / `96/96` Dual / `41/42` `waypath-web` / `91/96` (`0.9479`) Dual-Pack / `47/48` `ops-deploy` clean, sealed 30-task `code_final_v1` (`94e7a56c...`, `0` peeks), and passed `10/10` live loopback HTTP Guided Demo steps. See [Rung 31 Report](results/2026-12-31-rung31-diff-waymark-regret-and-sealed-final.md).
  - **Rung 30 Asymmetric `391.30M`-Active Conditional Lobe 4 (`model-lab#1000` @ `d469f1d9`, `0` retraining of Lobes 1–3):** Scaled only Lobe 4 (`3.00×` active params, `5.00B` code-first `32k` WSD base) while keeping default 3-lobe traffic at `229.98M` (`0` Lobe-4 FLOPs, `0 ms` overhead). Beat `dm28` `14.86B` on `r30_code_first_val` (`0.6859` vs `0.7671` bpb), `r17_k12_val` (`0.7377` vs `0.7769`), and `r24_fresh_k12plus_val` (`0.7975` vs `0.8233`) at one-third the tokens; Arm 1 (`cs30-400m-synth_best`) hit `12/12` Tiers 1–2, `11/12` (`0.9167`) Tier 3a (`2,193 ms` = `+17.8%` vs `cs28`), new high **`10/30` (`0.3333`, `100%` oracle fidelity, unlocking `ho_05_backoff_delay_ms` and `3/3` `ho_06_eviction_count`, `9/30` under `fb=True`)** on frozen Tier 3b, and `13/18` (`0.7222`) Tier 4; Arm 2 (`realmix`) lowered val loss (`0.0732`) and held `9/30` across `best` and `latest` while trailing Arm 1 slightly on `best`; hidden oracles blocked `5/5` over-trained `latest` shortcuts on `ho_08`; and `4/4` bidirectional Cross-Size Cold-Resume Brain Transplants (`130.6M <-> 391.3M`) passed. See [Rung 30 Report](results/2026-12-31-rung30-asymmetric-lobe4-400m.md).
  - **Rung 29 Track C Phase 4 (`model-lab#995` @ `97f8a022`, `0` retraining of Lobes 1–3, frozen `HELD_OUT_CODE_ORACLE_SUITE`):** Added concrete `--tb=short` pytest assertion-delta extraction, core isolated Ruff defaults (`E4,E7,E9,F`) in configless repos (`10/10` frozen gold fixes pass; locked `cs28` control confirmed `0.0 pp` free lift at `6/30`), bounded 2-round Markov repair, and a 78-archetype (`1,887` AST mutants, `0%` AST overlap, `0` truncations at `seq_len: 1024`) bug factory: unlocked two previously unsolved unseen stateful algorithms (`ho_06_eviction_count 2/3`, `ho_10_peak_count 1/3`), lifting frozen Tier 3b to **`8/30` (`0.2667`, `100%` oracle fidelity)** on `cs29r2_best`, proved Live 4-Lobe Cold-Resume (`s43 -> s42`, `0` chat replay, `0` stale worktrees), and cleanly falsified Round-0 baseline feedback injection (`8/30` `fb=False` vs `4/30` `fb=True` -> `include_baseline_feedback=False` default), while honestly recording synthetic-archetype dilution on Tier 4 (`15/18 -> 11/18`). See [Rung 29 Report](results/2026-12-30-rung29-assertion-delta-and-algo-factory.md).
  - **Rung 28 Overnight `14.86B` WSD Causal Check (`model-lab` @ `258fe250`, zero engine edits, locked `fg20`/`wm26`):** Continuing the un-decayed `9.59B` trunk across `5.27B` tokens with `15%` Rung 17 K-12 Anchor Replay set new all-time best `bpb` on `r17_k12_val` (`0.77685`), `r6a_val` (`0.84408`), and `r28_code_agentic_val` (`0.69788`, `-14.6%`); lifted zero-shot `ops-deploy` messy paraphrases `+20.84 pp` to **`0.6667`** (`clean 1.0000`), `waypath-web` to **`1.0000`** (`42/42`, `0` SWE, `0` leaks), `v4 heldout` to **`0.9974`** (`383/384`), `OpenAPI-200` to **`0.8810`** (`0` SWE on `best`), `code-airlock` unseen-20 to **`0.8167`**, Lobe 4 `cs28` Tier 3a `PROPOSE_PATCH` to **`11/12` (`0.9167`)**, and Tier 4 live multi-line repair `+16.67 pp` to **`15/18` (`0.8333`, `[5, 5, 5]`)** with `32/32` (`100%`) hidden-oracle fidelity, while honestly showing Tier 3b AST-disjoint bugs flat at `6/30` (`0.2000`) and `v3` episodes dipping to `0.6944`. See [Rung 28 Report](results/2026-12-30-rung28-wsd-15b-code-agentic.md).
  - **Rung 27 Track C Phase 3 (`model-lab#968` @ `5d24b1d8`, `0` retraining of Lobes 1–3, `0%` canonical-AST overlap):** Shipped content-addressed `PatchPayloadStore` (`patch:<sha16>`, rejected-candidate GC), content-cached transitive cycle-safe reverse-import test discovery (`src/pkg/config.py -> tests/test_pricing.py`), fail-closed ephemeral-only hidden-oracle verification (`verify_patch_with_hidden_oracles`), and conditional Lobe 4 `cs27`: eliminated embedded-quote `SyntaxReject` (`12/15 -> 0/60`), lifted `code-airlock.pack.yaml` novel-prompt `PROPOSE_PATCH` to **`10/12` (`0.8333`, `s42 = 4/4`)**, lifted live 1-step multi-line repair to **`12/18` (`0.6667`)** `COMMITTED + PASS`, proved live 4-lobe **Cold-Resume Brain Transplant (`s41 -> s42`, `0` chat replay)**, held **`28/28` (`100%`) hidden-oracle fidelity (`0` reward hacks)**, and established an honest **`6/30` (`0.2000`)** floor on 10 strictly canonical-AST-disjoint unseen algorithms (`HELD_OUT_CODE_ORACLE_SUITE`). See [Rung 27 Report](results/2026-12-29-rung27-patch-payload-and-lobe4.md).
  - **Rung 26 Track C Phase 2 (`model-lab#967` @ `677d62b8`, `0` new pretraining):** Shipped `NormalizedStepFeedback` / `NormalizedStepRecord` (`src/klab/ir/workflow.py`) + inference-venv `pytest` fallback + safe plan halts; additive `+8%` `v4j` SFT (`dm26 + wm26`, locked `fg20`) jumped Rung 25's 16-task `code-airlock.pack.yaml` suite from `8/48` to **`48/48` (`1.0000`)** on both `latest` and `best` (`0/120` leaks/SWE/live-repo mutations, `0` stale worktrees), cleared **`12/12` (`1.0000`) live 1-step `NormalizedStepFeedback` `PROPOSE_REPLACE` repair** -> `COMMITTED` -> `PASS:`, set a new all-time-high **`v3 heldout` (`0.8889`)** alongside `v4 heldout 0.9844`, `v3` episodes `0.8426`, `waypath-web 0.9524`, `OpenAPI-200 0.8571`, and `ops-deploy clean 0.9167`, while honestly isolating multi-line `PROPOSE_PATCH` (`3/12 = 0.2500` 1-shot, `0/6` repair from embedded `"` quoting inside SSA string args + coupled multi-file tests) as the clean trigger for Track C Phase 3. See [Rung 26 Report](results/2026-12-29-rung26-code-airlock-sft-and-workflow-norm.md).
  - **Rung 24 Track B (`fg20 + dm24 + wm23`, `0` new SFT templates):** Continued `dm18`'s un-decayed `4.80B` trunk across `4.994B` strictly fresh zero-ID tokens (`9.59B` trunk preserved + `9.79B` cooled), cutting fresh `<eos>` `bpb` from `0.8915 -> 0.8054`, lifting zero-shot **200-endpoint OpenAPI 3.0 to `0.9286` (`39/42`, `0` SWE on `dm24_best`, `0.8571` `latest`)**, **Gate 0 to `0.9583` (`best 0.9861` `0` SWE) literal / `0.7361` idiomatic (`headroom_crossed 1.000 / 0.611`)**, `ops-deploy` clean to **`0.9167`** (`0.5000` messy `best` / `0.4792` `0` SWE `latest`; `32`-shot `1.0000` clean / `0.6250` messy), **`v3 heldout` to `0.8403`**, **`v4 heldout` to `0.9792`**, and reconciled `S1..S6b` (`links=True`) to **`0.9412` with `0/102` SWE (`S6 9/9`, `S6b 14/15`)**, while holding **`40/42` (`0.9524`) zero-shot `waypath-web`** and `0.9375 / 0.9479` Dual-Pack. See [Rung 24 Report](results/2026-12-29-rung24-k12plus-fresh-wsd-10b.md) and [Evidence](EVIDENCE.md).
  - **Rung 15–19 Receipts:** `dm19` achieved `1.0000` `headroom_crossed` literal (`0.9861` Gate 0) and `0.9167` zero-shot `ops-deploy` clean; `V* = 32,768` broke `0.79317 bpb` and hit `0.6250` zero-shot messy (`5b_best`); `4k 4.99B` (`dm17`) hit `0.9744` 3-lobe `F` and `0.7857` 200-endpoint OpenAPI (`656×–2,547×` 0-FLOP macro HTTP replay); `PointerKVCache` + `B=4` decode cut `K=4` serving `5.3–6.5×`. See [Rung 19](results/2026-12-28-rung19-32k-unification-and-2hop.md) and [Rung 18](results/2026-12-27-rung18-vocab-bakeoff-and-k12-scaling.md).

## Architecture & Zero-Identity Contract

1. **`[INGRESS]` (`darkmatter-seed-15m-ssa.yaml` / `darkmatter-seed-15m-sexpr.yaml`):**
   Lowers a live schema header (`<|schema|>`) and noisy user prompt (`<|ingress|>`)
   into strictly typed serialized IR (`<|ir|>`) with target-only loss masking
   (`loss_mode: target_only`) and zero ChatML or persona/assistant markers.
2. **Compiler & Waymark-Seed Gate (`waymark-seed-4m.yaml`):**
   `klab.ir` enforces hard zero-fallback syntax parsing (`SyntaxReject`) and
   static literal provenance (`verify_static_provenance`), paired with a ~4M
   discriminative gate predicting the 8 exact joint states of
   `[provenance_ok, sufficiency_ok, scope_ok]` in one forward pass after
   `<|gate|>` using `waymark_gate_v1` (`decision_kl + Brier`, zero ChatML).
3. **Deterministic SQLite Micro-World (`SqliteMicroWorld`):**
   Deterministically executes valid `LOOKUP`, `CALC`, `HALT_CLARIFY`,
   `HALT_RESIDUAL`, `OUT_OF_SCOPE`, and `EMIT` programs against counterfactually
   seeded SQLite worlds, returning an immutable content-hashed `VerifiedTrace`.
4. **`[EGRESS]` (Context-Wiped):**
   `format_egress_input(trace: VerifiedTrace) -> str` feeds only the
   `VerifiedTrace` (`<|trace|> ... <|egress|>`) into the transducer to render
   terse, pronoun-free declarative English checked by the hard Zero-Identity
   Lexicon Filter.

### Waymark-Seed Gate: Zero-Identity Joint vs ChatML vs Independent BCE

- **ChatML `decision_kl` (`experiments/waymark/`):** Fits general human-facing
  decision APIs, but `<|im_start|>assistant` embeds assistant persona framing.
- **Independent 3-logit BCE head:** Scores `[provenance_ok, sufficiency_ok, scope_ok]`
  independently, ignoring correlations (e.g. out-of-scope hallucinations that
  also fabricate literals) and adding a separate non-LM classification head.
- **Zero-Identity `waymark_gate_v1` 8-State Joint `decision_kl + Brier`
  (this campaign):** Uses zero ChatML tokens (`<|gate|>` -> single-token label
  `A..H`), captures full joint probability `P(accept) = P(1, 1, 1)` plus exact
  calibrated marginals `[P(provenance_ok), P(sufficiency_ok), P(scope_ok)]`,
  and reports per-bit BCE, per-bit F1, and corruption rejection accuracy via
  `klab eval --waymark-gate`.

## Declarations

| File | Purpose |
| --- | --- |
| `tokenizer.yaml` | Compact `2048`-vocab ByteLevel BPE (`<= 4096`, Xe2 256-aligned) with zero-identity structural tokens (`waymark_gate_v1`) |
| `darkmatter-seed-15m-ssa.yaml` | ~15M hybrid (`SubspaceBus` + shared fast-weight PKM + RAM-resident Engram + GRMC `RankMe`/`SSI`), flat SSA IR arm |
| `darkmatter-seed-15m-sexpr.yaml` | Exact matched-FLOP twin of the SSA arm trained on nested SExpr IR |
| `waymark-seed-4m.yaml` | ~4M isolated Waymark-Seed discriminative gate over `(prompt, schema, candidate_ir)` triples |
| `try-sexpr-vs-ssa.yaml` | `kind: run_config` candidate pointing to `darkmatter-seed-15m-sexpr.yaml` for `klab try` |
| `xpu-b70.overlay.yaml` | Intel Arc Pro B70 BF16 + FlexAttention execution overlay (Rung 0, 1,000 steps) |
| `tokenizer-rung1.yaml` | Rung 1 `2048`-vocab zero-identity tokenizer fitted on the 32K-skeleton high-cardinality corpus |
| `darkmatter-rung1-15m-ssa.yaml` | Rung 1 15M SSA variant adding `CPLMPointerHead` (`proj_dim=128, max_window=512, max_copy_prob=0.85`) over the 32K corpus |
| `darkmatter-rung1-15m-sexpr.yaml` | Exact matched-FLOP SExpr twin of `darkmatter-rung1-15m-ssa.yaml` |
| `waymark-rung1-4m.yaml` | Rung 1 4M Waymark gate targeting the 32K-skeleton (~57.6K train triples) corpus |
| `try-rung1-sexpr-vs-ssa.yaml` | `kind: run_config` candidate pointing to `darkmatter-rung1-15m-sexpr.yaml` for Rung 1 `klab try` |
| `xpu-b70-rung1.overlay.yaml` | Intel Arc Pro B70 BF16 + FlexAttention execution overlay for Rung 1 (2,000 steps ≈ 1.11 epochs) |
| `tokenizer-rung1b.yaml` | Rung 1b `2048`-vocab pure `ByteLevel` tokenizer fitted on hash-bucketed `0000..9999` keys + procedural missing symbols |
| `darkmatter-rung1b-15m-ssa.yaml` | Rung 1b 15M SSA variant (selected primary wire format) with `CPLMPointerHead` over the 32K Rung 1b corpus |
| `darkmatter-rung1b-15m-sexpr.yaml` | Exact matched-FLOP SExpr twin of `darkmatter-rung1b-15m-ssa.yaml` |
| `waymark-rung1b-4m.yaml` | Rung 1b 4M Waymark gate (`99.50%` positive accept / `98.47%` hybrid rejection on 6,400 held-out triples) |
| `try-rung1b-sexpr-vs-ssa.yaml` | `kind: run_config` candidate pointing to `darkmatter-rung1b-15m-sexpr.yaml` for Rung 1b `klab try` |
| `xpu-b70-rung1b.overlay.yaml` | Intel Arc Pro B70 BF16 + FlexAttention overlay with 400-step WSD 1-sqrt cooldown (`100 + 1500 + 400`, `6e-4 -> 6e-5`) |
| `tokenizer-rung2a.yaml` | Rung 2a `4096`-vocab pure `ByteLevel` tokenizer fitted on persona-filtered Wikipedia + FineMath + Python (`0` lexicon violations) |
| `darkmatter-rung2a-15m-lexical-base.yaml` | Dedicated zero-identity 15.7M lexical pretraining base (`32.8M` clean tokens, exact shape/tokenizer parity for `parent_checkpoint`) |
| `darkmatter-rung2a-15m-ssa-scratch.yaml` | Rung 2a 15.7M SSA baseline arm (+15% byte-OOV copy, from scratch) |
| `darkmatter-rung2a-15m-ssa-warmstart.yaml` | Rung 2a 15.7M SSA warm-start arm (`training.parent_checkpoint` = zero-identity lexical base) |
| `waymark-rung2a-4m.yaml` | Rung 2a 4.5M Waymark gate (4,096-vocab twin for best-of-`K` candidate IR reranking) |
| `try-rung2a-warmstart-vs-scratch.yaml` | Single-variable comparable `klab try` comparing lexical warm-start vs scratch |
| `xpu-b70-rung2a-lexical.overlay.yaml` | Intel Arc Pro B70 BF16 + FlexAttention overlay for 32.8M-token zero-identity lexical pretraining (`153K tok/s`) |
| `darkmatter-rung2b-15m-lexical-base.yaml` | Rung 2b 15.7M zero-identity lexical base (`98.3M` persona-filtered FineWiki/FineMath/FineWeb-Edu/Python tokens, `174.7K tok/s`) |
| `waymark-rung2b-4m-lexical-base.yaml` | Rung 2b 4.5M zero-identity lexical base (`98.3M` tokens, `499.1K tok/s`) giving Waymark-4bit English synonym priors |
| `waymark-rung2b-4m.yaml` | Rung 2b 4-bit (`16`-state `A..P`, adding `op_entailment_ok`) Waymark gate warm-started from `waymark-rung2b-4m-lexical-base` |
| `darkmatter-rung2b-15m-ssa-warmstart.yaml` | Rung 2b gentle warm-start (`cosine 1.5e-4 -> 1.5e-5`, `sparse 1.5×`, `missing=[ sym ]`, 15% byte-OOV, 10% zero-ID replay) |
| `darkmatter-rung2b-15m-ssa-scratch.yaml` | Rung 2b matched-corpus scratch control isolating ByteLevel alignment + replay from gentle lexical warm-start |
| `xpu-b70-rung2b-lexical.overlay.yaml` | Intel Arc Pro B70 BF16 + FlexAttention overlay for 98.3M-token lexical bases (`6,000` steps with 1,000-step WSD cooldown) |
| `xpu-b70-rung2b-warmstart.overlay.yaml` | Intel Arc Pro B70 BF16 + FlexAttention overlay for 3,000-step gentle warm-start (`cosine 1.5e-4 -> 1.5e-5`, `memory_table_lr_multiplier=1.5`) |
| `darkmatter-rung2c-15m-ssa-warmstart.yaml` | Rung 2c 15.7M SSA warm-start over expanded 24-template / 18-OOS disjoint train phrasing (`1.000` parse/abstain/egress, `0.719` exec, `0.930` composite) |
| `waymark-rung2c-4m.yaml` | Rung 2c 4-bit Waymark gate over expanded 24-template train phrasing (`1.000` sufficiency, `0.800` `op_entailment_ok` on 6,400 triples) |
| `darkmatter-rung2d-15m-ssa-warmstart.yaml` | Rung 2d 15.7M SSA warm-start over compare-sign-aligned train corpus (`best_val=0.02168`, `SSI=+0.1182`, `0.734` exec / `0.969` parse / `1.000` egress under `K=4` veto-only) |
| `darkmatter-rung3a-40m-lexical-base.yaml` | Rung 3a `43.23M`-active (`72.02M` total, `d=512, 12L`) zero-identity lexical base pretrained on `301.47M` persona-free tokens across 4× B70 `zero2` |
| `darkmatter-rung3a-40m-ssa-warmstart.yaml` | Rung 3a `43.23M`-active SSA specialization (`best_val=0.01012`, `K=1` greedy `1.000` parse/abstain/egress, `0.906` exec, `0.977` composite on `n=64`) |
| `waymark-rung3a-15m-lexical-base.yaml` | Rung 3a `15.54M`-active (`19.65M` total, `d=384, 8L`) Waymark lexical base pretrained on `301.47M` zero-ID tokens across 4× B70 `zero2` |
| `waymark-rung3a-15m.yaml` | Rung 3a `15.54M`-active 4-bit Waymark gate (`1.000` suff/scope, `0.9975` prov, `0.872` `op_entailment_ok`, `0.870` 16-state joint acc) |
| `xpu-b70-rung3a-lexical-4gpu.overlay.yaml` | 4× Intel Arc Pro B70 `zero2` + `bf16_sr` + FlexAttention overlay (`4,600` steps = `301.47M` tokens with 800-step WSD cooldown) |
| `xpu-b70-rung3a-warmstart.overlay.yaml` | Single-B70 `bf16_sr` + FlexAttention specialization overlay (`3,000` steps, `cosine 1.2e-4 -> 1.2e-5`, `memory_table_lr_multiplier=1.5`) |
| `darkmatter-rung3b-40m-ssa-warmstart.yaml` | Rung 3b `43.23M`-active v2 SSA specialization (10 train domains, 2–4 hop `CALC`, `HALT_RESIDUAL`, warm-started from `dm3a-lexical-base-40m-xpu`) |
| `waymark-rung3b-15m.yaml` | Rung 3b `15.54M`-active v2 4-bit Waymark gate (`0.9281` 16-state joint acc, `0.9322` `op_entailment_ok` across 9,600 held-out v2 triples) |
| `darkmatter-rung3c-40m-ssa-warmstart.yaml` | Rung 3c `43.23M`-active v2 SSA remediation (procedural `HALT_RESIDUAL` spans, 20% OOV 3-letter key prefixes, minimal `MUL` lookup fields) |
| `waymark-rung3c-15m.yaml` | Rung 3c `15.54M`-active v2 4-bit Waymark gate (`0.9985` provenance, `0.9964` sufficiency across 9,600 held-out v2 triples) |
| `darkmatter-rung3d-40m-ssa-warmstart.yaml` | Rung 3d `43.23M`-active v2 SSA ByteLevel alignment (`val_loss=0.01978`, `0.979` parse, `1.000` abstain F1, `0.958` egress, `0.792` exec, `0.932` composite) |
| `waymark-rung3d-15m.yaml` | Rung 3d `15.54M`-active v2 4-bit Waymark gate (`0.9992` provenance, `F1 0.9995` across 9,600 held-out v2 triples) |
| `darkmatter-rung5-40m-ssa-warmstart.yaml` | Rung 5 `43.23M`-active v3 multi-backend Step-Function Fabric SSA (`sqlite` + `units` + `sympy` + `repo` + `state` + dry-run `PROPOSE_WRITE`: `1.000` dev, `1.000` egress / `16/16` `sympy+sqlite` / `14/16` `state` on `v3 heldout`) |
| `waymark-rung5-15m.yaml` | Rung 5 `15.54M`-active v3 4-bit Waymark gate (`1.0000` prov/suff/scope, `0.9771` `op_entailment_ok` / 16-state joint acc on 9,600 held-out v3 triples) |
| `darkmatter-rung5b-40m-ssa-warmstart.yaml` | Rung 5b `43.23M`-active 8-regime rebalanced v3 SSA + ByteLevel `PROPOSE_WRITE` + interactive multi-turn follow-ups (`3-seed val_loss=0.01285`, `v3 heldout` `0.939` comp / `0.806` exec -> one-shot `v3 final` `0.846` comp / `0.660` exec, `0/1,080` leaks) |
| `waymark-rung5b-15m.yaml` | Rung 5b `15.54M`-active 3-seed 4-bit Waymark gate (`1.0000 ± 0.0000` prov, `0.9840 ± 0.0060` 16-state joint acc across `28,800` held-out v3 triples) |
| `darkmatter-rung6a-110m-lexical-base.yaml` | Rung 6a `108.58M`-active (`276.39M` total, `d=768, 16L`, `max_seq_len: 2048`, `pointer_head.max_window: 2048`, zero PKM, asymmetric dual-depth `[2, 10]` Engram `131K`/`524K` × `32`) zero-identity lexical base (`1,002.70M` tokens, `val_loss=1.81997`, `211.3k tok/s` on 4× B70) |
| `darkmatter-rung6a-110m-ssa-warmstart.yaml` | Rung 6a `108.58M`-active dual-Engram specialization on the unchanged Rung 5b `v3` corpus (`3-seed val_loss=0.00668` `-48.0%`, `v3 heldout` `1.000` parse / `0.882` exec, `v3 final` `0.774` exec `+12.5 pts`, multi-turn episodes `0.787` `heldout` / `0.602` `final` at `K=4`, `0/2,160` leaks) |
| `xpu-b70-rung6a-lexical-4gpu.overlay.yaml` | 4× Intel Arc Pro B70 `zero2` + `bf16_sr` + FlexAttention overlay for `1,002.70M`-token `seq_len: 1024` pretraining (`7,650` steps, 1,200-step WSD cooldown, `211.3k tok/s`) |
| `xpu-b70-rung6a-warmstart.overlay.yaml` | Single-B70 `bf16_sr` + FlexAttention overlay for 4,500-step gentle warm-start (`cosine 1.0e-4 -> 1.0e-5`, `memory_table_lr_multiplier=1.5`) |
| `waymark-rung6b-35m-lexical-base.yaml` | Rung 6b `35.01M`-active (`55.99M` total, `d=512, 12L`, single early asymmetric Engram at block `2`, zero PKM) Waymark zero-identity lexical base (`1,002.70M` tokens, `val_loss=1.9927`, `523.2k tok/s` on 4× B70) |
| `waymark-rung6b-35m.yaml` | Rung 6b `35.01M`-active 3-seed shortcut-free 4-bit Waymark gate (`0.8896 ± 0.0972` joint / `+34.3 pts` over `prompt_blind_ir_only`; beats `K=4 first_valid` on all 4 frozen splits with `+14` net rescues and `24/30 = 80.0%` `GATE_EXHAUSTED` precision) |
| `xpu-b70-rung6b-wm35m-lexical-4gpu.overlay.yaml` | 4× Intel Arc Pro B70 `zero2` + `bf16_sr` + FlexAttention overlay for `35M` Waymark `1.003B`-token pretraining (`7,650` steps, `523.2k tok/s`) |
| `xpu-b70-rung6b-wm35m-sft.overlay.yaml` | Single-B70 `bf16_sr` + FlexAttention overlay for 4,500-step 4-bit Waymark SFT (`cosine 6.0e-5 -> 6.0e-6`, `seq_len=512`) |
| `waymark-rung7a-35m.yaml` | Rung 7a `35.01M`-active 3-seed de-biased 4-bit Waymark gate (`polarity` paired `0.938`, `position_front/middle/end` `0.917/1.000/1.000`, `136`-item P1 `0.904`, `v3 heldout` 4-bit joint `0.910`, `dm41 × wm7s41` `326/326` = `100%` oracle) |
| `xpu-b70-rung7a-wm35m-sft.overlay.yaml` | Single-B70 `bf16_sr` + FlexAttention overlay for 5,000-step gentler regularized Waymark SFT (`cosine 2.5e-5 -> 2.5e-6`, `warmup 250`, `wd 0.10`, `memory_table_lr_multiplier 0.5`, `memory_table_weight_decay 0.01`) |
| `waymark-rung7b-35m.yaml` | Rung 7b `35.01M`-active 3-seed dual-modifier calibration-aware Waymark gate (`decision_label_smoothing: 0.03`, `best@1250–2000`, `T*=1.19–1.25`, `128`-binding `22/32` & `19/32` `best` / **`32/32` on `s41` & `s42` `latest`**, `s42` `16/16` 4-way XOR) |
| `xpu-b70-rung7b-wm35m-sft.overlay.yaml` | Single-B70 `bf16_sr` + FlexAttention overlay for 5,500-step calibration-aware Waymark SFT (`cosine 2.5e-5 -> 2.5e-6`, `warmup 350`, `decision_brier_weight 0.25`, `decision_label_smoothing 0.03`) |
| `packs/lab-repo.pack.yaml` | Rung 8 pure-declarative 3-Graph Knowledge Pack: verified Rung 0–7b SQLite ledger (`rung_ledger`), writable `campaign_notes` sandbox, and strictly contained `repo_root` on `kybern-workshop` |
| `packs/biotech-bench.pack.yaml` | Rung 8 pure-declarative 3-Graph Knowledge Pack: ChEMBL-compatible assay table (`nM`/`Da`), writable `private_assays` sandbox, and generic FTS5 `pmc_abstracts` index returning verbatim `PMID` receipts |
| `darkmatter-rung9-110m-v4-ssa-warmstart.yaml` | Rung 9 `108.58M`-active dual-Engram universal `v4` SSA transducer (`seq_len: 768`, `0` truncations, warm-started from locked `dm6a-lexical-base-110m-xpu` on 12-regime multi-table/FTS/sci-unit `v4` corpus) |
| `xpu-b70-rung9-dm110m-v4-warmstart.overlay.yaml` | Single-B70 `bf16_sr` + FlexAttention overlay for Rung 9 `dm9` (`seq_len: 768`, `6,000` steps = `1.00` epoch, `cosine 1.0e-4 -> 1.0e-5`, `memory_table_lr_multiplier=1.5`) |
| `waymark-rung9-35m-v4.yaml` | Rung 9 `35.01M`-active universal `v4` 4-bit Waymark gate (`seq_len: 768`, `0` truncations, `decision_label_smoothing: 0.03`, **`48/48` 4-way XOR**, **`84/96` dual-modifier binding**, **`0.968` P1 acc**) |
| `xpu-b70-rung9-wm35m-v4-sft.overlay.yaml` | Single-B70 `bf16_sr` + FlexAttention overlay for Rung 9 `wm9` (`seq_len: 768`, `6,500` steps = `1.01` epochs, `cosine 2.5e-5 -> 2.5e-6`, `warmup 350`, `wd 0.10`) |
| `darkmatter-rung9b-110m-v4b-ssa-warmstart.yaml` | Rung 9b `108.58M`-active dual-Engram `v4b` SSA transducer (complete `Ġ`-aligned SSA, `681` procedural train tables, `35.0%` de-aliased `v3` retention, `seq_len: 768`, `0` truncations) |
| `xpu-b70-rung9b-dm110m-v4b-warmstart.overlay.yaml` | Single-B70 `bf16_sr` + FlexAttention overlay for Rung 9b `dm9b` (`seq_len: 768`, `10,000` steps = `1.67` epochs, `cosine 1.0e-4 -> 1.0e-5`, `warmup 200`, `memory_table_lr_multiplier=1.5`) |
| `waymark-rung9b-35m-v4b.yaml` | Rung 9b `35.01M`-active `v4b` 4-bit Waymark gate (`seq_len: 768`, `0` truncations, `decision_label_smoothing: 0.03`, **`48/48` 4-way XOR**, `0.951` P1 acc, `0.858` val joint) |
| `xpu-b70-rung9b-wm35m-v4b-sft.overlay.yaml` | Single-B70 `bf16` + `fp32` master weights + FlexAttention overlay for Rung 9b `wm9b` (`seq_len: 768`, `6,500` steps = `1.04` epochs, `cosine 2.5e-5 -> 2.5e-6`, `warmup 350`, `wd 0.10`) |
| `darkmatter-rung10-110m-v4c-ssa-warmstart.yaml` | Rung 10 `108.58M`-active dual-Engram `v4c` SSA transducer (annotated `Ġ`-aligned `TableSpec.header_line()` `[ro|rw]`/`[unit]`, nested-path `repo.GREP_COUNT`, `seq_len: 768`, `0` truncations; `0.8333` zero-shot dual-pack, `0.8333` `v3` episodes, `0.9245` `v4 heldout`) |
| `xpu-b70-rung10-dm110m-v4c-warmstart.overlay.yaml` | Single-B70 `bf16_sr` + FlexAttention overlay for Rung 10 `dm10` (`seq_len: 768`, `10,000` steps = `1.67` epochs, `cosine 1.0e-4 -> 1.0e-5`, `warmup 200`, `memory_table_lr_multiplier=1.5`) |
| `waymark-rung10-35m-v4c.yaml` | Rung 10 `35.01M`-active `v4c` 4-bit Waymark gate (floored `17.1%` dual-modifier binding, `seq_len: 768`, `0` truncations, `decision_label_smoothing: 0.03`, **`0.973` P1 acc / `0.037` FAR**, `0.8610` val joint) |
| `xpu-b70-rung10-wm35m-v4c-sft.overlay.yaml` | Single-B70 `bf16` + `fp32` master weights + FlexAttention overlay for Rung 10 `wm10` (`seq_len: 768`, `7,500` steps = `1.01` epochs, `cosine 2.5e-5 -> 2.5e-6`, `warmup 350`, `wd 0.10`) |
| `darkmatter-rung11-110m-v4d-ssa-warmstart.yaml` | Rung 11 `108.58M`-active dual-Engram `v4d` SSA transducer (0–2 leading `TEXT` + alphanumeric column diversity, `state.GET + fts` co-occurrence, `seq_len: 768`, `0` truncations; **`0.9688` `v4 heldout`**, **`0.8750 FV` zero-shot dual-pack**, **`biotech-bench 0.8958`**, dual-pack Cold-Resume) |
| `xpu-b70-rung11-dm110m-v4d-warmstart.overlay.yaml` | Single-B70 `bf16_sr` + FlexAttention overlay for Rung 11 `dm11` (`seq_len: 768`, `10,000` steps = `1.67` epochs, `cosine 1.0e-4 -> 1.0e-5`, `warmup 200`, `memory_table_lr_multiplier=1.5`) |
| `waymark-rung11-35m-v4d.yaml` | Rung 11 `35.01M`-active stabilized `v4d` 4-bit Waymark gate (`20%` compact legacy header mix eliminating header shift, `seq_len: 768`, `0` truncations, `grad_clip_norm: 0.5`, `decision_label_smoothing: 0.03`, `48/48` `latest@7000` XOR) |
| `xpu-b70-rung11-wm35m-v4d-sft.overlay.yaml` | Single-B70 `bf16` + `fp32` master weights + FlexAttention overlay for Rung 11 `wm11` (`seq_len: 768`, `mbs: 32 × ga: 2 = 64`, `7,000` steps = `1.88` epochs, `cosine 1.8e-5 -> 1.8e-6`, `warmup 500`, `grad_clip_norm 0.5`, `wd 0.10`) |
| `waymark-rung11b-35m-v4d.yaml` | Rung 11b `35.01M`-active symmetric dual-modifier `v4d` 4-bit Waymark gate (`95/96` leg / `96/96` ann 128-Dual, `0.8670` val joint, `1` dual-pack exh, `0.8056` `v3` episodes, paired with locked `dm11`) |
| `xpu-b70-rung11b-wm35m-v4d-sft.overlay.yaml` | Single-B70 `bf16` + `fp32` master weights + FlexAttention overlay for Rung 11b `wm11b` (`seq_len: 768`, `mbs: 32 × ga: 2 = 64`, `7,000` steps, `cosine 1.8e-5 -> 1.8e-6`, `warmup 500`, `grad_clip_norm 0.5`) |
| `waymark-rung11c-35m-v4d.yaml` | Rung 11c `35.01M`-active imperative-polarity + symmetric dual-modifier `v4d` 4-bit Waymark gate (**`48/48` 64-XOR & `95/96` 128-Dual** on leg & ann, **`0.9688` `v4 heldout`** `100%` oracle, **`0.8750` dual-pack 4-bit joint**, paired with locked `dm11`) |
| `xpu-b70-rung11c-wm35m-v4d-sft.overlay.yaml` | Single-B70 `bf16` + `fp32` master weights + FlexAttention overlay for Rung 11c `wm11c` (`seq_len: 768`, `mbs: 32 × ga: 2 = 64`, `7,000` steps, `cosine 1.8e-5 -> 1.8e-6`, `warmup 500`, `grad_clip_norm 0.5`) |
| `waymark-rung11e-35m-v4d.yaml` | Rung 11e `35.01M`-active `[TAG]` bare-residual + follow-up drop `v4d` 4-bit Waymark gate (**`48/48` 64-XOR & `[29, 32, 32]`/`[28, 32, 32]` 128-Dual**, `v3` ep exh `7 -> 1` / `0.7778`, `v3 heldout 0.7639`, dual-pack **`0.8542 vj05 / 0.8750 joint`**, **`0.9688` `v4 heldout`**, paired with locked `dm11`; qualified one-shot `v4 final` at **`0.9557`** paired with `dm10`) |
| `xpu-b70-rung11e-wm35m-v4d-sft.overlay.yaml` | Single-B70 `bf16` + `fp32` master weights + FlexAttention overlay for Rung 11e `wm11e` (`seq_len: 768`, `mbs: 32 × ga: 2 = 64`, `7,000` steps, `cosine 1.8e-5 -> 1.8e-6`, `warmup 500`, `grad_clip_norm 0.5`) |
| `forager-rung12-35m.yaml` | Rung 12 `35.01M`-active (`55.99M` total) upstream Epistemic Forager Lobe (`fg12`, `d=512, 12L`, block-2 Engram, zero PKM; `1.0000` val syntax, `0.9617` exact, `0` lex violations; `S5` groundable recall `0.0000 -> 0.6667`, `20/78` upstream early exits) |
| `xpu-b70-rung12-fg35m-sft.overlay.yaml` | Single-B70 `bf16` + `fp32` master weights + FlexAttention overlay for Rung 12 `fg12` (`seq_len: 512`, `0` truncations, `mbs: 32 × ga: 2 = 64`, `2,000` steps, `cosine 6.0e-5 -> 6.0e-6`, `warmup 200`, `grad_clip_norm 0.5`) |
| `forager-rung13-35m.yaml` | Rung 13 `35.01M`-active hostile-neutral upstream Forager Lobe (`fg13`, `1.0000` val syntax, `0.9633` exact, `0` lex violations; restored **`1.0000` `S4` hostile CF** & lifted `S5` groundable recall to **`0.8333`**) |
| `xpu-b70-rung13-fg35m-sft.overlay.yaml` | Single-B70 `bf16` + `fp32` master weights + FlexAttention overlay for Rung 13 `fg13` (`seq_len: 512`, `0` truncations, `2,000` steps, `cosine 4.5e-5 -> 4.5e-6`, `warmup 200`, `grad_clip_norm 0.5`, zero non-finite halts) |
| `darkmatter-rung13-110m-v4e-ssa-warmstart.yaml` | Rung 13 `108.58M`-active dual-Engram `v4e` SSA Transducer (`13.1%` train-only `v4_idiom_unit_grounding` + `35.0%` `v3` retention + `10%` lexical replay; **`0.9922` `v4 heldout`**, **`0.8241` `v3` episodes**, **`0.8846` 3-lobe `F` exec**, `0` leaks) |
| `xpu-b70-rung13-dm110m-v4e-warmstart.overlay.yaml` | Single-B70 `bf16_sr` + FlexAttention overlay for Rung 13 `dm13` (`seq_len: 768`, `10,000` steps, `cosine 1.0e-4 -> 1.0e-5`, `warmup 200`, `memory_table_lr_multiplier=1.5`) |
| `packs/ops-deploy.pack.yaml` | Rung 14 3rd pure-declarative vertical pack (`cluster_budgets` `[W, ms, GB]`, writable `rollout_policies` `[W, pct]`, FTS5 `ops_runbooks`; `0` domain Python in Lab, `0%` train overlap) |
| `darkmatter-rung14-110m-v4f-ssa-warmstart.yaml` | Rung 14 `108.58M`-active dual-Engram additive crossed relational `v4f` SSA Transducer (`55.2K` skeletons = full Rung 11 base + `+15%` additive crossed `</==/>` headroom + rate-vs-capacity + idiom curriculum; **`0/390` assay SWE**, **`0.8519` `v3` episodes**, **`0.9792` `v4 heldout`**) |
| `xpu-b70-rung14-dm110m-v4f-warmstart.overlay.yaml` | Single-B70 `bf16_sr` + FlexAttention overlay for Rung 14 `dm14` (`seq_len: 768`, `11,500` additive steps, `cosine 1.0e-4 -> 1.0e-5`, `warmup 230`, `memory_table_lr_multiplier=1.5`) |
| `waymark-rung14-35m-v4f.yaml` | Rung 14 `35.01M`-active idiom-aware & relational `v4f` 4-bit Waymark gate (**`48/48` 64-XOR**, **`0.9681` 136-P1**, `[32, 29, 23]` 128-Dual, unlocked `3/3` `s5_idiom_juice_power`, `0/390` assay SWE) |
| `xpu-b70-rung14-wm35m-v4f-sft.overlay.yaml` | Single-B70 `bf16` + `fp32` master weights + FlexAttention overlay for Rung 14 `wm14` (`seq_len: 768`, `mbs: 32 × ga: 2 = 64`, `7,500` steps, `cosine 1.8e-5 -> 1.8e-6`, `warmup 500`, `grad_clip_norm 0.5`) |
| `specs/platform-openapi.yaml` | Rung 16 synthetic 200-endpoint OpenAPI 3.0 specification (`120` resources: `80` `[rw]` `GET`+`PATCH`, `40` `[ro]` `GET`-only, `3` FK edges, `0%` overlap with `v4f` and prior packs) |
| `packs/openapi-platform.pack.yaml` | Rung 16 pure-declarative OpenAPI 3-Graph Knowledge Pack mounting `specs/platform-openapi.yaml` (`base_url: mock://local`, `env_tag: staging`, `0` domain Python in Lab) |
| `darkmatter-rung17-110m-k12-lexical-base.yaml` | Rung 17 `108.58M`-active (`276.39M` total) dual-Engram K-12 zero-identity lexical base (`6.08B` prepared tokens, `0` lexicon violations; `4.80B` open-ended WSD trunk + `2.56B`/`4.99B` branched cooldowns; Rung 6a val `1.873 -> 1.778`, K-12 val `2.110 -> 1.512`) |
| `xpu-b70-rung17-k12-wsd-4gpu.overlay.yaml` | 4× Intel Arc Pro B70 `zero2` + `bf16_sr` + FlexAttention open-ended WSD trunk overlay (`36,600` steps = `4.80B` tokens, `210.2k tok/s`) |
| `xpu-b70-rung17-k12-cooldown-4gpu.overlay.yaml` | 4× Intel Arc Pro B70 `zero2` + `bf16_sr` + FlexAttention `1 - sqrt(t/T)` branched cooldown overlay (`1,500` steps = `196.6M` decay tokens) |
| `darkmatter-rung17-110m-v4f-ssa-warmstart.yaml` | Rung 17 `108.58M`-active unchanged `v4f` SFT specialization warm-started from `dm17` `2.56B`/`4.99B` K-12 bases (`4.99B` 3-seed: `v4f` val `0.00369`, 3-lobe `F 0.9744`, 200-endpoint OpenAPI `0.7857`, `ops-deploy` clean `0.7917` / `8`-shot `1.0000` / `128`-shot messy `0.8750`, dual-pack `0.8333 vj05 / 0.8438 joint`, `biotech-bench 0.9375`, `0` leaks) |
| `xpu-b70-rung17-dm110m-v4f-warmstart.overlay.yaml` | Single-B70 `bf16_sr` + FlexAttention specialization overlay matching Rung 14 `v4f` (`11,500` steps, `cosine 1.0e-4 -> 1.0e-5`, `memory_table_lr_multiplier=1.5`) |
| `tokenizer-rung18-32k.yaml` | Rung 18 Gate 0 mechanical winner `V* = 32,768` pure `ByteLevel` BPE (`waymark_gate_v1`, Xe2 256-aligned, `sha256: 695b06fc55...`, `1.371×` tighter K-12 compression, `-25.0%` identifier fragmentation) |
| `darkmatter-rung18-110m-v32k-k12-lexical-base.yaml` | Rung 18 `130.60M`-active (`298.41M` total, `d=768, 16L`, `[2, 10]` Engram, `vocab_size: 32768`) K-12 zero-identity lexical base (`4.80B` un-decayed WSD trunk + `3.74B` matched-bytes `0.804 bpb` & `4.99B` `0.793 bpb` cooldowns) |
| `xpu-b70-rung18-v32k-k12-wsd-4gpu.overlay.yaml` | 4× Intel Arc Pro B70 `zero2` + `bf16_sr` + FlexAttention + `output_head_chunk_tokens: 4096` open-ended WSD trunk overlay (`36,600` steps = `4.80B` tokens, `175.8k tok/s` = `241k` `4k`-equiv) |
| `xpu-b70-rung18-v32k-k12-cooldown-4gpu.overlay.yaml` | 4× Intel Arc Pro B70 `zero2` + `bf16_sr` + FlexAttention + chunked output head `1 - sqrt(t/T)` cooldown overlay (`1,500` steps = `196.6M` decay tokens) |
| `darkmatter-rung18-110m-v32k-v4f-ssa-warmstart.yaml` | Rung 18 `130.60M`-active unchanged `v4f` SFT specialization on `32k` K-12 bases (cross-tokenizer `4k fg13 + 32k dm18 + 4k wm14`: `5b_best` `0.6250` messy / `0.8542` clean `0` SWE / `0.5972` Gate 0 idiomatic; `mb_best` `0.9271 / 0.9375` dual-pack; `5b_latest` `0.8704` `v3` episodes / `0.8507` `v3 heldout` / `0/78` `F` SWE; `0` leaks) |
| `xpu-b70-rung18-dm110m-v32k-v4f-warmstart.overlay.yaml` | Single-B70 `bf16` + `fp32` master weights + FlexAttention + `output_head_chunk_tokens: 4096` specialization overlay matching Rung 14/17 `v4f` (`11,500` steps) |
| `forager-rung19-35m.yaml` | Rung 19 `35.01M`-active bounded 2-hop upstream Forager Lobe (`fg14`, `4k` BPE, `1.0000` val syntax / `0.9617` exact / `0` lex violations; **`1.0000` (`9/9`) `S6` 2-hop recall** vs `0.6667` 1-hop) |
| `xpu-b70-rung19-fg35m-sft.overlay.yaml` | Single-B70 `bf16` + `fp32` master weights + FlexAttention overlay for Rung 19 `fg14` (`seq_len: 512`, `0` truncations, `2,000` steps, `cosine 4.5e-5 -> 4.5e-6`) |
| `darkmatter-rung19-110m-v32k-v4g-ssa-warmstart.yaml` | Rung 19 `130.60M`-active unified `32k` `v4g` SSA transducer (procedural 3-column same-unit role contrast + `15%` K-12 replay; `dm19_latest` `0.9375 / 0.9479` Dual-Pack, `0.9861` Gate 0 lit / `1.0000` `headroom_crossed`, `0.5000` messy / `0.8125` 8-shot; `dm19_best` `0.9167` `ops-deploy` clean, `0.8519` `v3` episodes, `0/390` `S1..S5` SWE) |
| `xpu-b70-rung19-dm110m-v32k-v4g-warmstart.overlay.yaml` | Single-B70 `bf16` + `fp32` master weights + FlexAttention + chunked output head regularized `32k` SFT overlay (`4,500` steps, `cosine 5.0e-5 -> 5.0e-6`, `warmup 250`, `grad_clip_norm 0.5`, `wd 0.08`, `memory_table_lr_multiplier 1.0`, `3/3` positive `grmc_ssi`) |
| `darkmatter-rung20-35m-v32k-k12-lexical-base.yaml` | Rung 20 shared `49.69M`-active (`70.67M` total, `d=512, 12L`, `[2]` Engram, `vocab_size: 32768`) K-12 zero-identity lexical base (`4.430B` tokens = 1 full epoch, `0.889 bpb` K-12 / `0.861 bpb` Rung 6a, `-26.7%` vs `4k 1.0B`) for Lobe 1 & Lobe 3 |
| `xpu-b70-rung20-35m-v32k-k12-base-4gpu.overlay.yaml` | 4× Intel Arc Pro B70 `zero2` + `bf16_sr` + FlexAttention + `output_head_chunk_tokens: 4096` overlay (`33,800` steps = `4.430B` tokens, `3,000`-step WSD cooldown, `364.8k tok/s`) |
| `forager-rung20-35m-v32k.yaml` | Rung 20 `49.69M`-active `32k` upstream Forager Lobe (`fg20`, unchanged Rung 19 corpus; `1.0000` val syntax / `0.9783` exact / `0` lex violations; **`18/18` (`1.0000`) `S5` groundable recall** solving `"bloodstream richness"` zero-shot, **`9/9` (`1.0000`) `S6` 2-hop recall**) |
| `xpu-b70-rung20-fg35m-v32k-sft.overlay.yaml` | Single-B70 `bf16` + `fp32` master weights + FlexAttention + chunked output head overlay for Rung 20 `fg20` (`seq_len: 512`, `0` truncations, `2,000` steps, `cosine 4.5e-5 -> 4.5e-6`) |
| `waymark-rung20-35m-v32k.yaml` | Rung 20 `49.69M`-active `32k` `v4h` 4-bit Waymark gate (`wm20`, `0.9530` val joint, **`48/48` 64-XOR**, **FIRST PERFECT `96/96` (`1.0000`) 128-Dual** across all 3 seeds on both headers, **`0.9877` 136-P1 / `0.0046` FAR**, `T* = 0.936–0.960`, `<= 2.4e-7` live XPU parity) |
| `xpu-b70-rung20-wm35m-v32k-sft.overlay.yaml` | Single-B70 `bf16` + `fp32` master weights + FlexAttention + chunked output head overlay for Rung 20 `wm20` (`seq_len: 768`, `0` truncations, `7,500` steps, `cosine 1.8e-5 -> 1.8e-6`, `warmup 500`, `grad_clip_norm 0.5`) |
| `darkmatter-rung20-110m-v32k-v4h-ssa-warmstart.yaml` | Rung 20 `130.60M`-active unified `32k` `v4h` SSA transducer (additive `+4%` 2-hop waypoint navigation + `15%` K-12 replay; `dm20_latest`: all-time **Dual-Pack `0.9479 / 0.9583`**, **`v3` episodes `0.8796`**, **`v3 heldout 0.8577`**, **`0/390` `S1..S5` SWE**, **`S6` exec `0/9 -> 6/9` (`s43 3/3`)**, `8`-shot `ops-deploy` **`0.9375` clean / `0.8125` messy**) |
| `xpu-b70-rung20-dm110m-v32k-v4h-warmstart.overlay.yaml` | Single-B70 `bf16` + `fp32` master weights + FlexAttention + chunked output head regularized `32k` SFT overlay for Rung 20 `dm20` (`4,500` steps, `cosine 5.0e-5 -> 5.0e-6`, `warmup 250`, `grad_clip_norm 0.5`, `wd 0.08`, `3/3` positive `grmc_ssi`) |
| `packs/waypath-web.pack.yaml` | Rung 22 pure-declarative 5th vertical pack (`spec_thresholds` `[ro]` + `21` messy-web snapshots with 5-mirror AI-slop cluster, hidden HTML prompt injections, blocked spam domains, stale-vs-fresh conflicts; `0` domain Python in Lab, `0%` train overlap) |
| `darkmatter-rung23-110m-v32k-v4i-ssa-warmstart.yaml` | Rung 23 `130.60M`-active unified `32k` `v4i` SSA transducer (additive `4%` synthetic `v4_waypath_forensics` + `50/50` train FK `link` headers + `15%` K-12 replay; **`40/42 = 0.9524` zero-shot `waypath-web`**, **`97/102 = 0.9510` reconciled `S1..S6b`**, **`0.9479 / 0.9583` Dual-Pack**, **`0.7857` OpenAPI-200**, **`0.9740` `v4 heldout`** `best 0.9870`, `0.8750` `ops-deploy` clean, `0.8056` `v3` ep) |
| `xpu-b70-rung23-dm110m-v32k-v4i-warmstart.overlay.yaml` | Single-B70 `bf16` + `fp32` master weights + FlexAttention + chunked output head regularized `32k` SFT overlay for Rung 23 `dm23` (`4,800` steps, `cosine 5.0e-5 -> 5.0e-6`, `warmup 250`, `grad_clip_norm 0.5`, `wd 0.08`) |
| `waymark-rung23-35m-v32k-v4i.yaml` | Rung 23 `49.69M`-active `32k` `v4i` 4-bit Waymark gate (`wm23`, matched-structure `O=(1,1,1,0)` Bit-4 logic corruptions + `waypath` + `50/50` `link` headers; **`42/42 = 1.0000` unseen corrupted executable rejection**, `0.0000` gold FRR, **`48/48` XOR**, **`96/96` 128-Dual**, **`0.9779` P1 / `0/408` FAR**, `T* = 0.953–1.045`, `<= 2.4e-7` live XPU parity) |
| `xpu-b70-rung23-wm35m-v32k-v4i-sft.overlay.yaml` | Single-B70 `bf16` + `fp32` master weights + FlexAttention + chunked output head overlay for Rung 23 `wm23` (`seq_len: 768`, `0` truncations, `7,500` steps, `cosine 1.8e-5 -> 1.8e-6`, `warmup 500`, `grad_clip_norm 0.5`) |
| `darkmatter-rung24-110m-v32k-k12plus-continuation.yaml` | Rung 24 `130.60M`-active (`298.41M` total, `vocab_size: 32768`) fresh-bytes K-12+/colloquial/Systems-CSE WSD continuation (`5.627B` strictly fresh train tokens, `0` lexicon violations, `4.80B -> 9.59B` trunk -> `9.79B` cooled, `0.8054 bpb` fresh) |
| `xpu-b70-rung24-v32k-k12plus-wsd-4gpu.overlay.yaml` | 4× Intel Arc Pro B70 `zero2` + `bf16_sr` + FlexAttention + chunked output head open-ended WSD continuation overlay (`36,600` fresh steps = `4.80B` fresh -> `9.59B` trunk, `171.5k tok/s`) |
| `xpu-b70-rung24-v32k-k12plus-cooldown-4gpu.overlay.yaml` | 4× Intel Arc Pro B70 `zero2` + `bf16_sr` + FlexAttention + chunked output head `1 - sqrt(t/T)` branched cooldown overlay (`1,500` steps = `196.6M` decay -> `9.79B`, `175.5k tok/s`) |
| `darkmatter-rung24-110m-v32k-v4i-ssa-warmstart.yaml` | Rung 24 `130.60M`-active unified `32k` SSA transducer warm-started from `9.79B` cooled base on exact unchanged `v4i` SFT (`15%` fresh replay, `0` new templates; **`0.9286` OpenAPI-200 `0` SWE**, **Gate 0 `0.9583 / 0.7361`**, **`0.9167` `ops-deploy` clean**, **`0.8403` `v3 heldout`**, **`0.9792` `v4 heldout`**, **`0/102` `S1..S6b` SWE**, **`40/42` `waypath-web`**) |
| `xpu-b70-rung24-dm110m-v32k-v4i-warmstart.overlay.yaml` | Single-B70 `bf16` + `fp32` master weights + FlexAttention + chunked output head regularized `32k` SFT overlay for Rung 24 `dm24` (`4,800` steps, `cosine 5.0e-5 -> 5.0e-6`, `warmup 250`, `grad_clip_norm 0.5`, `wd 0.08`) |
| `packs/code-airlock.pack.yaml` | Rung 25 pure-declarative 6th vertical pack (inline YAML `seed_files:` materialized into an ephemeral `git` repo with `pricing`/`metrics`/`config`, `secret_globs`, `read_only_globs`; `0` `.py`/`.sh` in workshop, `0` domain Python in Lab) |
| `darkmatter-rung26-110m-v32k-v4j-ssa-warmstart.yaml` | Rung 26 `130.60M`-active unified `32k` `v4j` SSA transducer (additive `+8%` synthetic Code-Airlock & 1-step Markov repair; **`48/48 = 1.0000` Rung 25 `code-airlock`**, **`12/12 = 1.0000` live 1-step `PROPOSE_REPLACE` repair**, all-time **`0.8889` `v3 heldout`**, `0.9844` `v4 heldout`, `0` leaks/SWE/live-muts) |
| `xpu-b70-rung26-dm110m-v32k-v4j-warmstart.overlay.yaml` | Single-B70 `bf16` + `fp32` master weights + FlexAttention + chunked output head regularized `32k` SFT overlay for Rung 26 `dm26` (`5,200` steps, `cosine 5.0e-5 -> 5.0e-6`, `warmup 250`, `grad_clip_norm 0.5`, `wd 0.08`) |
| `waymark-rung26-35m-v32k-v4j.yaml` | Rung 26 `49.69M`-active `32k` `v4j` 4-bit Waymark gate (`wm26`, all-time-high **`42/42` corrupted**, `0/33` FRR, **`48/48` XOR**, **`96/96` Dual**, **`0.9877` P1 / `0/408` FAR**) |
| `xpu-b70-rung26-wm35m-v32k-v4j-sft.overlay.yaml` | Single-B70 `bf16` + `fp32` master weights + FlexAttention + chunked output head overlay for Rung 26 `wm26` (`seq_len: 768`, `7,800` steps, `cosine 1.8e-5 -> 1.8e-6`, `warmup 500`, `grad_clip_norm 0.5`) |
| `codesynth-rung27-110m-v32k-lobe4.yaml` | Rung 27 `130.60M`-active conditional Lobe 4 Code Patch Synthesizer (`cs27`, warm-started from `dm24` `9.79B` base on `23` archetype-disjoint `0%`-AST-overlap synthesis archetypes, dormant = `0` FLOPs outside `PROPOSE_PATCH`; **`10/12 = 0.8333` `code-airlock` novel-prompt `PROPOSE_PATCH`**, **`12/18 = 0.6667` live multi-line repair**, **`28/28 = 100%` hidden-oracle fidelity**, **`6/30 = 0.2000`** unseen-algorithm floor, live 4-lobe Cold-Resume Brain Transplant) |
| `xpu-b70-rung27-cs110m-v32k-lobe4.overlay.yaml` | Single-B70 `bf16` + `fp32` master weights + FlexAttention + chunked output head overlay for Rung 27 `cs27` (`3,600` steps, `cosine 5.0e-5 -> 5.0e-6`, `warmup 250`, `grad_clip_norm 0.5`, `wd 0.08`) |
| `darkmatter-rung28-110m-v32k-code-agentic-continuation.yaml` | Rung 28 `130.60M`-active (`298.41M` total, `32k` BPE) overnight WSD continuation (`9.59B -> 14.60B` trunk -> `14.86B` cooled, `15%` R17 K-12 anchor + fresh code/SWE/FineMath/K-12+; all-time `r17_k12_val 0.77685 bpb`, `r28_code_agentic_val 0.69788 bpb`) |
| `xpu-b70-rung28-v32k-code-agentic-wsd-4gpu.overlay.yaml` | 4× Intel Arc Pro B70 `zero2` + `bf16_sr` + FlexAttention open-ended WSD continuation overlay (`9.59B -> 14.60B` trunk) |
| `xpu-b70-rung28-v32k-code-agentic-cooldown-4gpu.overlay.yaml` | 4× Intel Arc Pro B70 `zero2` + `bf16_sr` + FlexAttention `1 - sqrt(t/T)` branched cooldown overlay (`14.60B -> 14.86B` cooled) |
| `darkmatter-rung28-110m-v32k-v4j-ssa-warmstart.yaml` | Rung 28 `130.60M`-active `dm28` warm-started from `14.86B` cooled base on unchanged R26 `v4j` SFT (`0.6667` `ops-deploy` messy / `1.0000` clean, `1.0000` `waypath-web`, `0.9974` `v4 heldout`, `0.8810` `OpenAPI-200`, `0.8167` `code-airlock` unseen-20) |
| `xpu-b70-rung28-dm110m-v32k-v4j-warmstart.overlay.yaml` | Single-B70 `bf16` + `fp32` master weights + FlexAttention overlay matching Rung 26 `v4j` (`5,200` steps) |
| `codesynth-rung28-110m-v32k-lobe4.yaml` | Rung 28 `130.60M`-active conditional Lobe 4 (`cs28`, warm-started from `14.86B` cooled base on unchanged R27 `code_synth` SFT; **`11/12` Tier 3a `PROPOSE_PATCH`**, **`15/18 = 0.8333` Tier 4 live repair**, `32/32` hidden-oracle fidelity, `6/30` frozen Tier 3b control) |
| `xpu-b70-rung28-cs110m-v32k-lobe4.overlay.yaml` | Single-B70 `bf16` + `fp32` master weights + FlexAttention overlay matching Rung 27 `cs27` (`3,600` steps) |
| `codesynth-rung29-110m-v32k-lobe4.yaml` | Rung 29 `130.60M`-active conditional Lobe 4 (`cs29r2`, `seq_len: 1024`, `0` truncations, 78-archetype / `1,887`-AST-mutant bug factory, `0%` canonical-AST overlap; unlocked `ho_06_eviction_count` `2/3` & `ho_10_peak_count` `1/3`, **`8/30 = 0.2667` frozen Tier 3b**, `100%` oracle fidelity, live 4-lobe Cold-Resume `s43 -> s42`) |
| `xpu-b70-rung29-cs110m-v32k-lobe4.overlay.yaml` | Single-B70 `bf16` + `fp32` master weights + FlexAttention overlay for Rung 29 `cs29r2` (`seq_len: 1024`, `3,600` steps, `cosine 5.0e-5 -> 5.0e-6`, `warmup 250`, `grad_clip_norm 0.5`, `wd 0.08`) |
| `codesynth-rung30-400m-v32k-code-pretrain.yaml` | Rung 30 asymmetric `391.30M`-active (`559.11M` total, `d=1152, 24L, 18Q/6KV`, `[2, 14]` Engram, `32k` BPE) code-first zero-ID pretraining base (`4.80B` un-decayed trunk + `0.20B` cooldown = `5.00B` tokens; `0.6859` code bpb, `0.7377` K-12 bpb) |
| `xpu-b70-rung30-cs400m-v32k-wsd-4gpu.overlay.yaml` | 4× Intel Arc Pro B70 `zero2` + `bf16_sr` + FlexAttention + `output_head_chunk_tokens: 4096` (`mbs=16, ga=8, ckpt=false`, `84.1k tok/s`) open-ended WSD trunk overlay (`36,621` steps = `4.80B` tokens) |
| `xpu-b70-rung30-cs400m-v32k-cooldown-4gpu.overlay.yaml` | 4× Intel Arc Pro B70 `zero2` + `bf16_sr` + FlexAttention `1 - sqrt(t/T)` branched cooldown overlay (`1,526` steps = `0.20B` decay tokens -> `5.00B` cum.) |
| `codesynth-rung30-400m-v32k-arm1-synth.yaml` | Rung 30 Arm 1 `391.30M`-active conditional Lobe 4 SFT (`cs30-400m-synth`, clean `code_synth` `core_family_weight=2.0`, `0%` AST overlap; **`11/12` Tier 3a**, new high **`10/30 = 0.3333` frozen Tier 3b** `100%` oracle fidelity, `13/18` Tier 4, bidirectional `130.6M <-> 391.3M` Cold-Resume) |
| `codesynth-rung30-400m-v32k-arm2-realmix.yaml` | Rung 30 Arm 2 `391.30M`-active conditional Lobe 4 SFT (`cs30-400m-realmix`, `50/50` blend with `3,434` verified `commitpackft` Python bug-fix pairs, `0%` AST overlap; `0.0732` val loss, `9/30` Tier 3b across both `best` & `latest`, `12/18` Tier 4) |
| `xpu-b70-rung30-cs400m-v32k-sft.overlay.yaml` | Single-B70 `bf16` + `fp32` master weights + `ffn_only` checkpointing + FlexAttention overlay for Rung 30 Arms 1 & 2 (`seq_len: 1024`, `3,600` steps, `cosine 3.0e-5 -> 3.0e-6`, `warmup 250`, `grad_clip_norm 0.5`, `wd 0.08`) |
| `waymark-rung31-35m-v32k-v4k.yaml` | Rung 31 `49.69M`-active `32k` diff-visible `v4k` 4-bit Waymark gate (`wm31`, `+70K` AST-disjoint code-diff pairs, `diff_visible: true` sidecar; **`36/36` pairwise**, **`21/24` hard veto `@0.05`**, **`0/36` gold FRR**, **`3/3` real `ca_patch_03` missing-guard vetoes**, **`0/300` Lobe 4 selection regret**, **`42/42` Bit-4**, **`48/48` XOR**, **`96/96` Dual**, **`91/96` Dual-Pack**, **`41/42` `waypath-web`**) |
| `xpu-b70-rung31-wm35m-v32k-v4k-sft.overlay.yaml` | Single-B70 `bf16` + `fp32` master weights + FlexAttention + chunked output head overlay for Rung 31 `wm31` (`seq_len: 768`, `0` truncations, `8,500` steps, `cosine 1.8e-5 -> 1.8e-6`, `warmup 500`, `grad_clip_norm 0.5`) |
| `codesynth-rung32-400m-v32k-continuation.yaml` | Rung 32 `391.30M`-active `cs32-400m` code-first WSD continuation (`4.80B -> 9.60B` trunk -> `10.00B` cooled; beats both `cs30-400m 5B` and `dm28 14.86B` on all 6 val splits) |
| `xpu-b70-rung32-cs400m-v32k-wsd-4gpu.overlay.yaml` | 4× B70 `zero2` + `bf16_sr` + FlexAttention open-ended WSD trunk continuation overlay (`4.80B -> 9.60B`) |
| `xpu-b70-rung32-cs400m-v32k-cooldown-4gpu.overlay.yaml` | 4× B70 `zero2` + `bf16_sr` + FlexAttention `1 - sqrt(t/T)` branched cooldown overlay (`9.60B -> 10.00B`) |
| `codesynth-rung32-400m-v32k-synth.yaml` | Rung 32 controlled Arm 1 `391.30M` Lobe 4 SFT on unchanged 78-archetype `code_synth` (`11/30` frozen Tier 3b, `14/18` Tier 4, `0/60` regret, isolated step-100 cliff) |
| `xpu-b70-rung32-cs400m-v32k-sft.overlay.yaml` | Single-B70 `bf16` + `fp32` master weights + FlexAttention overlay for Rung 32 `cs32-400m` (`evaluation.every_steps: 100`) |
| `waymark-rung32-35m-v32k-v4l.yaml` | Rung 32 `49.69M`-active `#1009`-normalized diff-visible Waymark gate (`wm32-v2`, `24/24` hard veto `@0.05`, `0/36` `frr@05`, `48/48` XOR, `96/96` Dual, `33/33` core Bit-4, `2/2` live `ho_03` vetoes) |
| `xpu-b70-rung32-wm35m-v32k-v4l-sft.overlay.yaml` | Single-B70 `bf16` + `fp32` master weights + FlexAttention overlay for Rung 32 `wm32-v2` |
| `codesynth-rung33-400m-v32k-execmix.yaml` | Rung 33 `391.30M`-active anti-overfit + execution-verified real-Python Lobe 4 SFT (`cs33-400m-execmix`, `329` unique execution-verified real stdlib functions + low-rep `code_synth` + `35%` clean R32 replay; **`12/12` Tier 3a**, **`15/30` frozen Tier 3b**, **`15/18` Tier 4**, `100%` oracle fidelity, `0/90` regret, `0` diff truncations; one-shot `code_final_v1` `8/90` visible / `0/90` hidden) |
| `xpu-b70-rung33-cs400m-v32k-execmix.overlay.yaml` | Single-B70 `bf16` + `fp32` master weights + FlexAttention anti-overfit overlay for Rung 33 `cs33-400m-execmix` (`150` steps, `cosine 1.0e-5 -> 1.0e-6`, `warmup 40`, `wd 0.10`, `every_steps: 25`) |

## Commands

Run from `kybern-workshop/campaigns/darkmatter-zero/` (outputs go under `../../work/darkmatter-zero/`, outside Git):

```sh
# 1. Compile 4,000-skeleton paired SSA / SExpr + Waymark-Seed corpus
klab corpus compile-logic \
  --output ../../work/darkmatter-zero/corpus \
  --skeletons 4000 --seed 42

# 2. Fit the shared <= 4096 zero-identity tokenizer
klab tokenizer train tokenizer.yaml

# 3. Inspect active/sparse parameter & FLOP parity
klab inspect darkmatter-seed-15m-ssa.yaml --explain
klab inspect darkmatter-seed-15m-sexpr.yaml --explain
klab inspect waymark-seed-4m.yaml --explain

# 4. CPU FP32 readiness smoke (prepare, 50-step train, counterfactual concordance eval)
klab data prepare darkmatter-seed-15m-ssa.yaml
klab train darkmatter-seed-15m-ssa.yaml --run-id dm0-seed-15m-ssa-cpu
klab eval dm0-seed-15m-ssa-cpu --runs-dir ../../work/darkmatter-zero/runs \
  --checkpoint latest.json --concordance-ir --ir-format ssa

klab data prepare darkmatter-seed-15m-sexpr.yaml
klab train darkmatter-seed-15m-sexpr.yaml --run-id dm0-seed-15m-sexpr-cpu
klab eval dm0-seed-15m-sexpr-cpu --runs-dir ../../work/darkmatter-zero/runs \
  --checkpoint latest.json --concordance-ir --ir-format sexpr

klab data prepare waymark-seed-4m.yaml
klab train waymark-seed-4m.yaml --run-id dm0-waymark-seed-4m-cpu
klab eval dm0-waymark-seed-4m-cpu --runs-dir ../../work/darkmatter-zero/runs \
  --checkpoint latest.json \
  --waymark-gate ../../work/darkmatter-zero/corpus/waymark_gate.validation.jsonl

# 5. XPU matched-FLOP klab try comparison (compose B70 XPU configs, then run try)
klab config compose darkmatter-seed-15m-ssa.yaml xpu-b70.overlay.yaml \
  --output ../../work/darkmatter-zero/dm0-ssa-xpu.yaml
klab config compose darkmatter-seed-15m-sexpr.yaml xpu-b70.overlay.yaml \
  --output ../../work/darkmatter-zero/dm0-sexpr-xpu.yaml

# 6. Interactive Step-Function Fabric CLI, plugins & zero-FLOP macros (model-lab#921)
klab fabric backends
klab fabric plan --ir 'r0 = LOOKUP(table=thermal_nodes, key_col=node_id, key_val="N1000", fields=[ limit_c ])
r1 = CALC(ADD, r0.limit_c, 5)
PROPOSE_WRITE(table=thermal_nodes, key_col=node_id, key_val="N1000", field=limit_c, value=r1)' \
  --db ../../work/darkmatter-zero/demo.sqlite --schema-domain thermal_telemetry \
  --session ../../work/darkmatter-zero/session.json
klab fabric apply --session ../../work/darkmatter-zero/session.json --plan-hash <PLAN_HASH>
klab fabric macro list --store ../../work/darkmatter-zero/macros.json

# 7. Declarative 3-Graph Knowledge Packs (all 6 packs), Selftest & Glass-Box Web Demo
klab fabric pack validate packs/*.pack.yaml
klab fabric selftest \
  --pack packs/lab-repo.pack.yaml \
  --pack packs/biotech-bench.pack.yaml \
  --pack packs/ops-deploy.pack.yaml \
  --pack packs/openapi-platform.pack.yaml \
  --pack packs/waypath-web.pack.yaml \
  --pack packs/code-airlock.pack.yaml
klab fabric serve \
  --pack packs/lab-repo.pack.yaml \
  --pack packs/biotech-bench.pack.yaml \
  --pack packs/waypath-web.pack.yaml \
  --pack packs/code-airlock.pack.yaml \
  --demo-replay
```
