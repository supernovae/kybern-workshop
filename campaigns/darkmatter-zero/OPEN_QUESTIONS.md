# DarkMatter Open Questions & Next Frontiers

[Overview](README.md) · [Architecture](ARCHITECTURE.md) · [Evidence](EVIDENCE.md) · [Experiments](EXPERIMENTS.md) · **Open Questions**

This page tracks the unresolved technical and scientific questions after the `v4` Universal Core milestones, along with the concrete tests that would confirm or falsify each direction. Nothing listed here counts as a measured result.

---

## 1. Three-Column Same-Unit Role Binding, 2-Hop Foraging (`fg14`) & Messy-Human Generalization (Next Training Rung)

### Question
Rung 14 closed the Rung 13 assay gaps (`0/390` SWE, `0.8519` `v3` episodes, `32`-shot Pack 3 adaptation), Rung 15 cut cached `K=4` latency `5.3–6.5×`, and Rung 16 proved closed-loop `DIM_CONFLICT` foraging (`fg12` `S4` `19/21 -> 21/21` with `0` retraining) plus a generic 200-endpoint OpenAPI 3.0 live HTTP adapter (`1.0000` groundable recall, `0/42` prompt-injection leaks, `574–1,706×` macro HTTP replay, `0.6429` zero-shot exec). Four concrete training questions remain:
1. On Gate 0 `headroom_crossed` (tables containing *three* same-unit columns such as `live_draw_w`, `trip_ceil_w`, `standby_w` under unseen column stems), `dm14` rose from `0.000 -> 0.278` literal / `0.111` idiomatic but still accounts for most remaining Gate 0 SWE (`0.222`).
2. `fg13` (locked through Rung 16) still misses `1/6` groundable `S5` items (`s5_idiom_serum_concentration`) and has not yet been trained on 2-hop `PROBE -> INSPECT -> PROBE` chains.
3. On unfiltered messy human paraphrases over `ops-deploy.pack.yaml`, zero-shot accuracy is `0.4792` (`75%` fail-closed, `0.0417` SWE) and rises to `0.6875` (`0.0000` SWE) at 128 shots. Can structured role-slot pre-normalization or conversational-noise augmentation lift zero-shot messy-human accuracy above `0.75` without hurting strict `0` persona leaks?
4. On the 200-endpoint OpenAPI pack (`openapi-platform.pack.yaml`), `dm14` missed `15/42` zero-shot items on `a minus b` single-table subtraction, decimal `PROPOSE_WRITE` values (`19.5`), 2-table idiom phrasing, and 2-column `Report X and Y` lookups despite `100%` Forager recall. Adding decimal write literals and two-column lookup / subtraction variety to `v4` should lift zero-shot OpenAPI execution above `0.90`.

### Falsification Criteria
1. **3-column same-unit role binding:** Lift Gate 0 `headroom_crossed` from `0.278 / 0.111` to `>= 0.80 / >= 0.70` with `< 0.05` SWE while holding `0/390` SWE on the 5-condition assay.
2. **2-hop foraging (`fg14`) + biofluid concentration phrasing:** Lift groundable `S5` recall to `6/6` (`1.0000`) and clear `>= 0.85` on 2-hop FK manifests while keeping `1.0000` `S4` hostile override.
3. **Messy-human paraphrase robustness:** Lift strictly zero-shot messy-human `ops-deploy` accuracy above `0.75` with `<= 0.02` SWE and `0` persona/prompt leaks.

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

## 5. Additional External Backends & Web Attestation (`Waypath`)

The finite 6-primitive kernel (`sqlite`, `fts`, `repo`, `units`, `sympy`, `state`), the generic OpenAPI 3.x broad-scheme adapter shipped in Rung 16 (`src/klab/ir/openapi.py`), and the `klab.backends` plugin entry point leave several high-leverage integrations untested:
- **OpenAPI v2 breadth:** Nested JSON response/body paths, paginated list resources, and scoped auth/header injection while preserving zero-SSRF spec binding and `ETag` `412` optimistic concurrency.
- **Analytical & sandboxed compute plugins:** DuckDB / Parquet columnar scans, PyPy or WASM numerical kernels.
- **Infrastructure & CLI dry-run plugins:** `git`, `ripgrep`, GitHub APIs, `terraform plan` / `apply`, Kubernetes dry-run diffs routed through the existing `PROPOSE_WRITE -> PLAN_READY -> apply --plan-hash` protocol.
- **Ad-hoc web evidence attestation (`Waypath`):** Applying deterministic forensics (SimHash syndication deduplication, freshness windows, verbatim span checks) paired with a zero-identity discriminative verifier to emit structured attestation contracts (`independent_clusters`, `CONFLICT`, `HALT_INSUFFICIENT_EVIDENCE`) over live web retrieval rather than compressing web pages into weights.

Each integration must pass the same discipline as Rungs 8–11b: external `klab.backends` plugins or declarative `pack.yaml` manifests (zero domain-specific code in Lab core), counterfactual verification, and measured fail-closed error rates.
