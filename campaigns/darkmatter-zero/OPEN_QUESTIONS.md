# DarkMatter Open Questions & Next Frontiers

[Overview](README.md) · [Architecture](ARCHITECTURE.md) · [Evidence](EVIDENCE.md) · [Experiments](EXPERIMENTS.md) · **Open Questions**

This page tracks the unresolved technical and scientific questions after the `v4` Universal Core milestones, along with the concrete tests that would confirm or falsify each direction. Nothing listed here counts as a measured result.

---

## 1. Neural-Steered Epistemic Foraging Over 200+ Distractors (Rung 12)

### Question
In Rungs 0–11b, the active `<|schema|>` header fits in `<= 768` tokens (2–4 tables + 4–6 backend capability lines). When a workspace exposes `200+` tables, large OpenAPI specs, or multi-repo file trees, a single prompt can no longer list every schema upfront. Can the `108.6M` transducer learn to emit first-class read-only foraging ops (`PROBE` to shortlist candidate schemas/tools, `INSPECT` to expand column types, foreign keys, and `[ro|rw]` flags) before lowering the final execution DAG—while keeping `0.000` silent wrong executions under hostile counterfactuals?

### Current Day 1 Baseline
The hardened 19-item 200-distractor & hostile-counterfactual assay (`src/klab/probes/epistemic_assay.py`) already separates deterministic lexical/unit `PROBE` (Condition D) from `PROBE + 1-hop FK INSPECT` (Condition E) on 1-hop foreign-key joins (`S3`) and establishes `0.000` silent wrong execution and `1.000` hostile counterfactual override (`opaque_ids`, `inverted_metadata`, `revoked_backend`) before any foraging training.

### Falsification Criteria
1. **Must beat deterministic lexical `PROBE` (Condition D) on multi-hop discovery (`S3`)** without relying on hardcoded domain heuristics or leaking target names into training.
2. **Must preserve `0.000` silent wrong execution** on random distractor worlds (Condition C) and `1.000` hostile counterfactual override (`S4`), including revoked backends and inverted `[ro]`/`[rw]` tables.
3. **Must generalize to unseen OpenAPI / broad-schema manifests** with `0%` overlap against training manifests, bounded step budget (e.g., `<= 2` foraging hops before either executing or halting cleanly).

---

## 2. Incremental KV-Cache Parity for `CPLMPointerHead` & Sub-Second Serving

### Question
Current live XPU `K=4` generation with `108.58M` `dm` + `35.01M` `wm` takes `~4.6–9.8 s` per uncached query on a single Intel Arc Pro B70 (`~1.0–1.4 ms` once crystallized into a 0-FLOP macro). How much of that latency comes from recomputing prompt prefill across `K=4` candidates and non-fused pointer-attention gather ops, and can shared-prefix KV caching + batched `K=4` decoding cut uncached latency below `500 ms` with `0.000000` exact parity against the reference path?

### Falsification Criteria
1. Exact token-for-token greedy parity and `max_abs_diff < 1e-5` logit parity against uncached `forward()` across `v4` multi-table prompts up to `seq_len = 2048`.
2. Measured wall-clock p50 latency drop of `>= 5×` on single-card B70 for `K=4` candidate sampling + Waymark batch scoring.
3. Zero regressions on `v4` execution or `0` egress leaks.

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

## 5. Additional External Backends & Web Attestation (`Waypath`)

The finite 6-primitive kernel (`sqlite`, `fts`, `repo`, `units`, `sympy`, `state`) and `klab.backends` plugin entry point leave several high-leverage integrations untested:
- **Analytical & sandboxed compute plugins:** DuckDB / Parquet columnar scans, PyPy or WASM numerical kernels.
- **Infrastructure & CLI dry-run plugins:** `git`, `ripgrep`, GitHub APIs, `terraform plan` / `apply`, Kubernetes dry-run diffs routed through the existing `PROPOSE_WRITE -> PLAN_READY -> apply --plan-hash` protocol.
- **Ad-hoc web evidence attestation (`Waypath`):** Applying deterministic forensics (SimHash syndication deduplication, freshness windows, verbatim span checks) paired with a zero-identity discriminative verifier to emit structured attestation contracts (`independent_clusters`, `CONFLICT`, `HALT_INSUFFICIENT_EVIDENCE`) over live web retrieval rather than compressing web pages into weights.

Each integration must pass the same discipline as Rungs 8–11b: external `klab.backends` plugins or declarative `pack.yaml` manifests (zero domain-specific code in Lab core), counterfactual verification, and measured fail-closed error rates.
