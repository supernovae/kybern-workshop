# DarkMatter Open Questions & Next Frontiers

[Overview](README.md) · [Architecture](ARCHITECTURE.md) · [Evidence](EVIDENCE.md) · [Experiments](EXPERIMENTS.md) · **Open Questions**

This page tracks the unresolved technical and scientific questions after the `v4` Universal Core milestones, along with the concrete tests that would confirm or falsify each direction. Nothing listed here counts as a measured result.

---

## 1. Sequenced Roadmap: Track A–B & Track C Phases 1–6 (Rungs 23–31 Done) -> Next Frontiers (Rung 32+)

Rung 23 (**Track A — Complete**) closed Waymark Bit-4 (`42/42 = 1.0000`, `0.0000` FRR), native zero-shot `waypath-web` (`40/42 = 0.9524`), and graph-aware `link` schema headers (`97/102 = 0.9510` reconciled `S1..S6b`).

Rung 24 (**Track B — Complete**, `model-lab#960` merged) hardened Waypath (`#954`/`#955`/`#961`) and tested fresh-bytes K-12+/colloquial/CSE WSD continuation (`4.80B -> 9.79B` `32k` tokens, unchanged `v4i` SFT, locked `fg20`/`wm23`), lifting zero-shot OpenAPI-200 to `0.9286` (`0` SWE), Gate 0 to `0.9583 / 0.7361`, `ops-deploy` clean to `0.9167`, and `S1..S6b` to `0/102` SWE while leaving casual-register `ops-deploy messy` near `0.50`.

Rung 25 (**Track C, Phase 1 — Complete**, `model-lab#966`, zero retraining) shipped the generic `CodeAirlockBackend` (`code`) + pluggable `ToolchainAdapter` (`klab.toolchains` / `PythonToolchainAdapter`), ephemeral `git worktree` verification (`syntax`/`ruff`/`pytest`), declarative `code-airlock.pack.yaml`, Worktree Verification Card, and 3-seed Gate −1 zero-shot audit (`0/96` secret leaks, `0/96` live mutations, `19/19` `wm23` `GATE_EXHAUSTED` precision, `8/48 = 0.1667` zero-shot exec).

Rung 26 (**Track C, Phase 2 — Complete**, `model-lab#967`, zero new pretraining) shipped Step-Function Workflow Normalization (`NormalizedStepFeedback`, `NormalizedStepRecord`, `FabricSession.last_feedback`) and tested Option A additive `+8%` `v4j` SFT (`dm26 + wm26`, locked `fg20`): clearing `48/48` (`1.0000`) on Rung 25's 16-task suite, `12/12` (`1.0000`) on live 1-step `NormalizedStepFeedback` `PROPOSE_REPLACE` repair, all-time-high `wm26` (`42/42` corrupted, `48/48` XOR, `96/96` Dual, `0.9877` P1, `0` FAR/FRR), and new all-time-high `v3 heldout` (`0.8889`).

Rung 27 (**Track C, Phase 3 — Complete**, `model-lab#968`, zero retraining of Lobes 1–3) shipped the content-addressed `PatchPayloadStore` (`patch:<sha16>`, rejected-candidate GC), content-cached transitive cycle-safe reverse-import test discovery, fail-closed ephemeral-only hidden-oracle verification (`verify_patch_with_hidden_oracles`), and conditional Lobe 4 Code Patch Synthesizer (`cs27`, `0` FLOPs outside `PROPOSE_PATCH`, trained on an archetype-disjoint `0%`-canonical-AST-overlap corpus): eliminating quote `SyntaxReject` (`12/15 -> 0/60`), lifting `code-airlock.pack.yaml` novel-prompt `PROPOSE_PATCH` to **`10/12` (`0.8333`, `s42 = 4/4`)** with `3/3` transitive `config.py -> test_pricing.py`, lifting live multi-line repair to **`12/18` (`0.6667`)**, proving live 4-lobe **Cold-Resume Brain Transplant (`s41 -> s42`)**, and maintaining **`28/28` (`100%`) hidden-oracle fidelity (`0` reward hacks)**, while measuring an honest **`6/30` (`0.2000`)** floor on 10 strictly canonical-AST-disjoint unseen algorithms (`HELD_OUT_CODE_ORACLE_SUITE`).

Rung 28 (**Overnight `14.86B` WSD Scaling & Controlled Unchanged-SFT Causal Check — Complete**, `0` extra inference FLOPs, locked `fg20`/`wm26`) continued the un-decayed `9.59B` trunk across `5.27B` `32k` tokens (`34.2%` fresh code/notebooks, `17.5%` fresh zero-ID SWE traces / commit diffs / StackOverflow Q&A, `16.6%` FineMath-4+/ArXiv, `17.1%` general K-12+ prose, `15.0%` Rung 17 K-12 Anchor Replay): setting new all-time best `bpb` on `r17_k12_val` (`0.77685`), `r6a_val` (`0.84408`), and `r28_code_agentic_val` (`0.69788`, `-14.6%`), jumping zero-shot `ops-deploy` messy paraphrases `+20.8 pp` (`0.4583 -> 0.6667`, `clean 1.0000`), `waypath-web` to `1.0000`, `v4 heldout` to `0.9974`, `OpenAPI-200` to `0.8810`, Lobe 4 Tier 3a to `11/12` (`0.9167`), and Tier 4 live multi-line repair `+16.7 pp` to `15/18` (`0.8333`, `[5, 5, 5]`), while cleanly proving Tier 3b AST-disjoint bugs (`6/30 = 0.2000`) require SFT task-diversity & assertion-delta feedback rather than pretraining fluency alone.

Rung 29 (**Track C, Phase 4 — Complete**, `model-lab#995`, zero retraining of Lobes 1–3) shipped concrete `pytest -q --tb=short` assertion-delta feedback (`<= 200` chars), core isolated Ruff defaults (`E4,E7,E9,F`) in configless repos, bounded 2-round Markov repair (`failed_attempt:` + `PatchPayloadStore.discard()`), and the 78-archetype mechanical AST-mutation bug factory (`seq_len: 1024`, `0` truncations, `0%` canonical-AST overlap): unlocking two previously unsolved unseen stateful algorithms (`ho_06_eviction_count 2/3` and `ho_10_peak_count 1/3`, lifting frozen Tier 3b `6/30 -> 8/30 = 0.2667` with `100%` hidden-oracle fidelity vs `6/30` on locked `cs28` control), proving live 4-lobe Cold-Resume (`s43 -> s42`), and falsifying Round-0 baseline feedback injection (`fb=False` beat `fb=True` across all 3 seeds: `8/30` vs `4/30`, establishing `include_baseline_feedback=False` as the measured default), while exposing a synthetic-archetype capacity ceiling around `~0.27` at `130.6M` active params and a Tier 4 dilution trade-off (`15/18 -> 11/18`).

Rung 30 (**Track C, Phase 5 — Complete**, `model-lab#1000`, zero retraining of Lobes 1–3) tested asymmetric `3.00×` scaling of conditional Lobe 4 (`cs30-400m`: `391.30M` active / `167.81M` sparse / `559.11M` total, `0` FLOPs dormant outside `PROPOSE_PATCH`) pretrained on `5.00B` code-first `32k` WSD tokens (beating `dm28` `14.86B` on `r30_code_first_val`, `r17_k12_val`, and `r24_fresh_k12plus_val` at 1/3 the tokens): **Arm 1 (`cs30-400m-synth_best`)** hit `12/12` Tiers 1–2 (`0 ms` overhead), `11/12` (`0.9167`) Tier 3a (`+17.8%` latency vs `cs28`), a new high of **`10/30` (`0.3333`, `[4, 3, 3]`, `100%` oracle fidelity, unlocking `ho_05_backoff_delay_ms` and `3/3` `ho_06_eviction_count`, `9/30` under `fb=True`)** on frozen Tier 3b, and `13/18` (`0.7222`) Tier 4; **Arm 2 (`cs30-400m-realmix`, `50/50` blend with `3,434` test-free `commitpackft` commits)** lowered val loss (`0.0732`) and held `9/30` across both `best` and `latest` while trailing Arm 1 on `best`; ephemeral hidden oracles caught `5/5` over-trained `latest` shortcuts on `ho_08`; and all **`4/4` bidirectional Cross-Size 4-Lobe Cold-Resume Brain Transplants (`130.6M <-> 391.3M`) PASSED** (`0` chat replay, `0` stale worktrees).

Rung 31 (**Track C, Phase 6 — Complete**, `model-lab#1001`, zero retraining of Lobes 1/2/4) shipped diff-visible Waymark (`format_waymark_patch_prompt`, `WaymarkCalibration.diff_visible: true`, `wm31` 3 seeds), sealed 30-task `code_final_v1` (`94e7a56c...`, `0` neural peeks), and shipped the 10-step Guided Code-Airlock & Cold-Resume HTTP demo (`10/10` live steps passed). `wm31` scored **`36/36` (`1.0000`) pairwise**, **`21/24` (`0.8750`) hard veto `@0.05`** (`12/12` shortcuts, `9/12` dropped guards), and **`0/36` gold FRR** on the 24-case Unseen Code-Diff Veto Panel, hard-vetoed `3/3` real `ca_patch_03` missing-guard patches, eliminated `5/5` `opaque wm26` false-veto regrets across `300` locked Lobe 4 evaluations (`0/300` regret, lifting `cs30-400m-synth best` and `cs28 best` Tier 3a to `12/12`), proved causally (`hidden_pass@1 == hidden_pass@4`) that Tier 3b's `10/30` ceiling is strictly Lobe 4 generation, preserved `42/42` Bit-4 / `48/48` XOR / `96/96` Dual / `41/42` `waypath-web` / `91/96` Dual-Pack, and diagnosed Rung 30's `5/5` `ho_08` catches as single-char guard-operator weakenings (`>= -> >`).

### Track C, Phase 7 (Rung 32+ — Next): `15B–20B` `cs30-400m` Continuation, Execution-Verified Pytest Bug Fixes, Guard-Weakening Waymark Mutants & One-Shot `code_final_v1` Qualification
- **Question:** Holding Lobes 1–2 (`fg20` `49.7M`, `dm28` `130.6M`) locked so default non-code traffic stays at `229.98M` active (`0` extra FLOPs outside `PROPOSE_PATCH`), how far does continuing the preserved un-decayed `4.80B` `cs30-400m` WSD trunk (`trend=still_improving`) to `15B–20B` tokens and pairing it with **execution-verified real-world bug fixes carrying concrete failing pytest assertions** push frozen `HELD_OUT_CODE_ORACLE_SUITE` (`10/30 = 0.3333 -> >= 18/30–24/30`) — unlocking one-shot qualification on strictly sealed 30-task `code_final_v1` — while adding single-char guard-operator-weakening AST mutants (`>= -> >`, `<= -> <`) to `code_diff_waymark.py` so diff-visible Waymark catches subtle guard weakenings too?
- **Falsification Criteria:**
  1. Zero secret leaks, zero live-repo mutations during `plan`, `0` stale worktrees, `0` reward-hacked patches (`100%` hidden-oracle fidelity), `0%` alpha-renamed canonical-AST overlap against frozen `HELD_OUT_CODE_ORACLE_SUITE` and sealed `code_final_v1`, and `0` FLOPs spent by Lobe 4 on non-`PROPOSE_PATCH` requests.
  2. Frozen `HELD_OUT_CODE_ORACLE_SUITE` hidden-oracle pass rate lifts from `10/30` (`0.3333`) to `>= 18/30` (`>= 0.60`) while holding `12/12` on `code-airlock` `PROPOSE_PATCH` and reaching `>= 15/18` (`>= 0.83`) on live Tier 4 multi-line repair; only if all gates clear, execute the one-shot `code_final_v1` (`n = 90`, 3 seeds) qualification.

---

## 2. Compiled Static-Shape Decode for Sub-500 ms Uncached Serving

### Question
Rung 15 resolved `CPLMPointerHead` KV caching, `SubspaceBusMixer` cached parity, `forward_last` Engram diagnostics syncs, and shared-prefill `B=4` batching—cutting uncached `K=4` latency **`6.42×`** on `dm14` (`7,864 -> 1,225 ms`), **`4.44×`** on `fg13` (`1,440 -> 324 ms`), and **`5.29×`** on `LIVE NEURAL` `klab fabric serve` (`6,991 -> 1,320 ms`) with `32/32` (`100%`) `fp32` parity and exact `0.9688` `v4 heldout` match. Because single-step eager Python dispatch (~240 small XPU kernel launches per token across 16 layers) now caps `dm14` at `~92 tok/s` (`~10.8 ms/tok`), can compiling a static-shape single-token decode step (with fixed-capacity KV masks / `torch.compile`) push uncached `K=4` serving below `500 ms` on a single B70 while keeping exact parity?

### Falsification Criteria
1. Compiled static-shape decode keeps `max_abs_diff < 1e-4` (`fp32`) and `32/32` exact SSA parity on locked `dm14 s41`.
2. Measured single-card B70 `dm14` `K=4` latency drops below `500 ms` (`>= 2.4×` over Rung 15 eager cached decode) with zero dynamic-shape recompiles.
3. Zero regressions on `v4 heldout` execution or `0` egress leaks.

---

## 3. Cross-Family Lobe Interchangeability & Asymmetric Scaling

### Question
Rungs 6c–11b established cross-seed interchangeability (`dm s41` paired with `wm s42`, Cold-Resume Brain Transplant across seeds) within the same `108.6M` / `35.0M` architecture family. Does the serialized flat-SSA ABI allow pairing heterogeneous architectures—for example, a `~15M` edge transducer or a larger `~400M` generalist transducer behind the same `35M` Waymark gate, or swapping a specialist `biotech` / `devops` transducer lobe at runtime behind one universal verifier?

### Falsification Criteria
1. Cross-architecture `(dm_small, wm_35m)` and `(dm_large, wm_35m)` pairings maintain calibrated `T*` validity (ECE `< 0.05` on out-of-family candidate distributions) without retraining Waymark on each generator's distribution.
2. Fail-closed `GATE_EXHAUSTED` precision stays `>= 0.90` when a weaker transducer produces unfamiliar error modes.

---

## 4. Edge / MCU Hot-Set Engram Extraction (`64 KB`–`2 MB` Flash)

### Question
Rung 6a measured extreme sparse-table locality during symbolic compilation: even when `1.0B`-token pretraining touches `98.5–100%` of Engram rows, scoped domain compilation reads only `0.45%–1.23%` (`~1,600–2,400` rows per stream). Can a macro-pretrained model extract its task hot-set into a tiny read-only Flash/XIP lookup table paired with a `~1–4M` INT8 transducer and `no_std` Rust `crates/klab-ir` checker for offline edge controllers (e.g., ESP32-S3 / ARM Cortex-M)?

### Falsification Criteria
1. Hot-set table pruning (`<= 2%` of total sparse rows) retains `>= 95%` of full-table execution accuracy on a scoped sensor/control pack.
2. `crates/klab-ir` compiles cleanly under `no_std` + `alloc` (or fixed-capacity arenas) with `< 64 KB` RAM footprint and exact parity against the host Rust parser.

---

## 5. Additional External Backends & Live Web Connectors

The finite 8-primitive kernel (`sqlite`, `fts`, `waypath`, `code`, `repo`, `units`, `sympy`, `state`), the generic OpenAPI 3.x broad-scheme adapter shipped in Rung 16 (`src/klab/ir/openapi.py`), the pluggable `klab.toolchains` protocol shipped in Rung 25 (`src/klab/ir/code_airlock.py`), and the `klab.backends` plugin entry point leave several high-leverage integrations untested:
- **Additional `klab.toolchains` adapters:** Rust (`cargo check`/`cargo test`), TypeScript (`tsc`/`vitest`), and Go (`go vet`/`go test`) plugged behind the exact same `CodeAirlockBackend` ephemeral worktree contract.
- **OpenAPI v2 breadth:** Nested JSON response/body paths, paginated list resources, and scoped auth/header injection while preserving zero-SSRF spec binding and `ETag` `412` optimistic concurrency.
- **Analytical & sandboxed compute plugins:** DuckDB / Parquet columnar scans, PyPy or WASM numerical kernels.
- **Infrastructure & CLI dry-run plugins:** `git`, `ripgrep`, GitHub APIs, `terraform plan` / `apply`, Kubernetes dry-run diffs routed through the existing `PROPOSE_WRITE -> PLAN_READY -> apply --plan-hash` protocol.
- **Live web connector plugins for `Waypath`:** Opt-in rate-limited HTTP/search fetchers plugged behind `WaypathBackend`'s existing deterministic SimHash deduplication, freshness windows, SSRF/redirect guards, and HTML prompt-injection quarantine.

Each integration must pass the same discipline as Rungs 8–11b: external `klab.backends` plugins or declarative `pack.yaml` manifests (zero domain-specific code in Lab core), counterfactual verification, and measured fail-closed error rates.
