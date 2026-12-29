# DarkMatter Open Questions & Next Frontiers

[Overview](README.md) · [Architecture](ARCHITECTURE.md) · [Evidence](EVIDENCE.md) · [Experiments](EXPERIMENTS.md) · **Open Questions**

This page tracks the unresolved technical and scientific questions after the `v4` Universal Core milestones, along with the concrete tests that would confirm or falsify each direction. Nothing listed here counts as a measured result.

---

## 1. Sequenced Roadmap: Track A (Done) -> Track B (Done) -> Track C (Rung 25 — Next)

Rung 23 (**Track A — Complete**) closed Waymark Bit-4 (`42/42 = 1.0000`, `0.0000` FRR), native zero-shot `waypath-web` (`40/42 = 0.9524`), and graph-aware `link` schema headers (`97/102 = 0.9510` reconciled `S1..S6b`).

Rung 24 (**Track B — Complete**, `model-lab#960` merged) hardened Waypath (`#954`/`#955`/`#961`) and tested fresh-bytes K-12+/colloquial/CSE WSD continuation (`4.80B -> 9.79B` `32k` tokens, unchanged `v4i` SFT, locked `fg20`/`wm23`):
- **Confirmed:** Zero-shot **200-endpoint OpenAPI 3.0** jumped `0.7857 ->` **`0.9286` (`39/42`, `0` SWE on `dm24_best`, clearing `>= 0.88`)**, **Gate 0 paired transfer** jumped to **`0.9583` (`best 0.9861` `0` SWE) literal / `0.7361` idiomatic (`headroom_crossed 1.000 / 0.611`)**, `ops-deploy` clean reached **`0.9167`**, `v3 heldout` reached **`0.8403`**, `v4 heldout` reached **`0.9792`**, and reconciled `S1..S6b` (`links=True`) hit **`0/102` SWE** (`0.9412`, `S6 9/9`, `S6b 14/15`) while holding `40/42` (`0.9524`) `waypath-web`.
- **Partially falsified / remaining open question:** Fresh `r24_fresh_k12plus_val` settled at `0.8054 bpb` (down `-0.0861 bpb` vs `dm18`, above the `< 0.76 bpb` stretch bar at `130.6M` active), and zero-shot `ops-deploy messy` moved only modestly (`0.4583 -> 0.4792` `0` SWE `latest` / `0.5000` `best`, short of `>= 0.70`), leaving casual-register paraphrase robustness as a distinct SFT/register-diversity question.

### Track C (Rung 25 — Next): `PROPOSE_PATCH` Code-Authoring Worktree Airlock
- **Question:** Can DarkMatter extend its existing dry-run mutation contract (`PROPOSE_WRITE -> PLAN_READY -> apply --plan-hash` with `WORLD_MISMATCH` and `STALE_PLAN`) to multi-file code authoring via a generic **`PROPOSE_PATCH` worktree airlock**—staging unified diffs in an isolated ephemeral git worktree, running deterministic syntax/type/test verifiers before exposing a content-hashed `PlanDiff` for human approval, and guaranteeing zero writes to the live repo on refusal, mismatch, or test failure?
- **Falsification Criteria:**
  1. Zero unapproved or failing-test mutations ever touch the primary working tree (`0` writes on `APPROVAL_REQUIRED`, `WORLD_MISMATCH` branch/HEAD drift, `STALE_PLAN` file hash drift, or verifier test failure).
  2. Multi-file patch plans execute end-to-end across held-out synthetic repositories with `0` prompt/persona leaks, exact `git diff` hash verification, and `< 5%` silent wrong-patch rate under `wm` Bit-4 + deterministic test gating.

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

The finite 7-primitive kernel (`sqlite`, `fts`, `waypath`, `repo`, `units`, `sympy`, `state`), the generic OpenAPI 3.x broad-scheme adapter shipped in Rung 16 (`src/klab/ir/openapi.py`), and the `klab.backends` plugin entry point leave several high-leverage integrations untested:
- **OpenAPI v2 breadth:** Nested JSON response/body paths, paginated list resources, and scoped auth/header injection while preserving zero-SSRF spec binding and `ETag` `412` optimistic concurrency.
- **Analytical & sandboxed compute plugins:** DuckDB / Parquet columnar scans, PyPy or WASM numerical kernels.
- **Infrastructure & CLI dry-run plugins:** `git`, `ripgrep`, GitHub APIs, `terraform plan` / `apply`, Kubernetes dry-run diffs routed through the existing `PROPOSE_WRITE -> PLAN_READY -> apply --plan-hash` protocol.
- **Live web connector plugins for `Waypath`:** Opt-in rate-limited HTTP/search fetchers plugged behind `WaypathBackend`'s existing deterministic SimHash deduplication, freshness windows, SSRF/redirect guards, and HTML prompt-injection quarantine.

Each integration must pass the same discipline as Rungs 8–11b: external `klab.backends` plugins or declarative `pack.yaml` manifests (zero domain-specific code in Lab core), counterfactual verification, and measured fail-closed error rates.
