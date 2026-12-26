# DarkMatter Open Questions & Next Frontiers

[Overview](README.md) · [Architecture](ARCHITECTURE.md) · [Evidence](EVIDENCE.md) · [Experiments](EXPERIMENTS.md) · **Open Questions**

This page tracks the unresolved technical and scientific questions after the `v4` Universal Core milestones, along with the concrete tests that would confirm or falsify each direction. Nothing listed here counts as a measured result.

---

## 1. Idiom-Aware Lobe 2 Lowering & Multi-Hop Neural Foraging (Rung 13)

### Question
Rung 12 proved that a dedicated `35.01M` upstream Forager Lobe (`fg12`) paired with `ForagingRunner` (`PROBE -> INSPECT` + 1-hop FK dimensional unification) jumps groundable zero-overlap idiom recall (`S5_idiom_zero_overlap`) over `200+` distractors from `0.0000` (`0/18`, Conditions D/E) to `0.6667` (`12/18`, Condition F) while halting `20/78` queries upstream (`0` Lobe 2/3 FLOPs, `-19.0%` total neural latency). Two concrete gaps remain:
1. Locked Lobe 2 (`dm11`, zero idiom SFT) solved only `2/18` groundable `S5` items even under `B_oracle` (`100%` target recall) and caused the sole `1/78` (`0.0128`) silent wrong execution (`s41` `s5_idiom_breaker_headroom`).
2. `fg12` inferred `dims=[ kDa ]` from hostile deceptive column names (`read_cache.mass_tag` bound to `[nM]`) on `2/21` `S4` items (halting safely via `HALT_BUDGET_EXHAUSTED`, `0` wrong writes) and conflated `mg/mL` / `kDa` with `nM` on `2/6` `S5` bio items.

### Falsification Criteria
1. **Explicit-column `dims=[]` rule + bio-dimension separation in `fg`:** Must lift Condition F `S4` hostile CF override back to `1.0000` (`21/21`) and `S5` groundable recall to `>= 0.90` while keeping `0%` prompt/target overlap and `0` silent wrong executions.
2. **Idiom-aware Lobe 2 lowering (disjoint from `S5`):** Must lift Condition F `S5` groundable execution from `0.429` toward `>= 0.80` with `0.0000` silent wrong executions and zero regression on `v4` (`>= 0.95`) or zero-shot dual-packs (`>= 0.85`).
3. **Iterative 2-step `PROBE -> INSPECT -> PROBE` refinement:** Test whether a second bounded neural probe step resolves multi-hop foreign-key chains beyond 1 hop on unseen OpenAPI / broad-schema manifests.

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
