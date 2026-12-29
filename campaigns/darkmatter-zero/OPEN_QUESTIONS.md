# DarkMatter Open Questions & Next Frontiers

[Overview](README.md) · [Architecture](ARCHITECTURE.md) · [Evidence](EVIDENCE.md) · [Experiments](EXPERIMENTS.md) · **Open Questions**

This page tracks the unresolved technical and scientific questions after the `v4` Universal Core milestones, along with the concrete tests that would confirm or falsify each direction. Nothing listed here counts as a measured result.

---

## 1. Sequenced Roadmap: Track A (Done) -> Track B (Done) -> Track C Phase 1 (Done) -> Phase 2 (Rung 26 — Next)

Rung 23 (**Track A — Complete**) closed Waymark Bit-4 (`42/42 = 1.0000`, `0.0000` FRR), native zero-shot `waypath-web` (`40/42 = 0.9524`), and graph-aware `link` schema headers (`97/102 = 0.9510` reconciled `S1..S6b`).

Rung 24 (**Track B — Complete**, `model-lab#960` merged) hardened Waypath (`#954`/`#955`/`#961`) and tested fresh-bytes K-12+/colloquial/CSE WSD continuation (`4.80B -> 9.79B` `32k` tokens, unchanged `v4i` SFT, locked `fg20`/`wm23`), lifting zero-shot OpenAPI-200 to `0.9286` (`0` SWE), Gate 0 to `0.9583 / 0.7361`, `ops-deploy` clean to `0.9167`, and `S1..S6b` to `0/102` SWE while leaving casual-register `ops-deploy messy` near `0.50`.

Rung 25 (**Track C, Phase 1 — Complete**, `model-lab#966`, zero retraining) shipped the generic `CodeAirlockBackend` (`code`) + pluggable `ToolchainAdapter` (`klab.toolchains` / `PythonToolchainAdapter`), ephemeral `git worktree` verification (`syntax`/`ruff`/`pytest`), declarative `code-airlock.pack.yaml`, Worktree Verification Card, and 3-seed Gate −1 zero-shot audit (`0/96` secret leaks, `0/96` live mutations, `19/19` `wm23` `GATE_EXHAUSTED` precision, `8/48 = 0.1667` zero-shot exec with `100%` of misses isolated to unseen `code` op signatures).

### Track C, Phase 2 (Rung 26 — Next): Additive `v4j` Code-Airlock SFT vs. Dedicated Lobe 4 Escalation
- **Question:** Does adding a synthetic, `0%`-pack-overlap `v4j` Code-Airlock SFT slice to the locked `32k` 3-lobe stack (`fg20` + `dm24` `9.79B` + `wm23`, zero new pretraining) lift held-out code discovery (`FIND_SYMBOL`/`GET_SYMBOL`/`LIST_TESTS`/`RUN_CHECKS`), explicit `PROPOSE_REPLACE`, and 1-function `PROPOSE_PATCH` into `>= 0.85` with `< 5%` silent wrong-patch rate while preserving zero regression on all existing packs? Or does multi-line open-ended `PROPOSE_PATCH` synthesis (where the fixed body is absent from `<|ingress|>`) require escalating to a dedicated **Lobe 4 Python Code Synthesizer** behind the same `CodeAirlockBackend` + `wm` + `crates/klab-ir` ABI?
- **Falsification Criteria:**
  1. Zero secret leaks (`SECRET_PATH_DENIED`), zero live-repo mutations during `plan`, and `< 5%` silent wrong execution across held-out unseen multi-file Python repos (`0%` lexical overlap with `v4j` train).
  2. Escalate to a dedicated Lobe 4 specialist if Option A clears discovery + `PROPOSE_REPLACE` (`>= 0.85`) yet stalls below `0.65` on open-ended multi-line `PROPOSE_PATCH` synthesis.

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
