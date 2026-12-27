# DarkMatter Open Questions & Next Frontiers

[Overview](README.md) · [Architecture](ARCHITECTURE.md) · [Evidence](EVIDENCE.md) · [Experiments](EXPERIMENTS.md) · **Open Questions**

This page tracks the unresolved technical and scientific questions after the `v4` Universal Core milestones, along with the concrete tests that would confirm or falsify each direction. Nothing listed here counts as a measured result.

---

## 1. Controlled `4,096` vs `16,384` BPE Tokenizer Bake-Off, 3-Column Role Binding & 2-Hop Foraging (Rung 18)

### Question
Rung 17 scaled the persona-filtered K-12 lexical base `5×` (`1.0B -> 4.99B` tokens) while holding `4,096` BPE, the `108.58M`-active dual-Engram architecture, unchanged `v4f` SFT, locked `fg13`, and locked `wm14` fixed. That isolated two clear next frontiers before extending the preserved un-decayed `4.80B` WSD trunk to `10B`:
1. **`4,096` vs `16,384` BPE vocabulary bottleneck on zero-shot messy human language:** While `4.99B` pretraining lifted zero-shot 200-endpoint OpenAPI `+14.3 pts` (`0.643 -> 0.786`), zero-shot `ops-deploy` clean `+12.5 pts` (`0.667 -> 0.792`), 3-lobe `F` `+7.7 pts` (`0.897 -> 0.974`), and 128-shot messy accuracy `+18.75 pts` (`0.688 -> 0.875`), **zero-shot** unfiltered messy paraphrases moved only `+2.1 pts` (`0.438 -> 0.458`). Does increasing ByteLevel BPE vocabulary `4×` (`4,096 -> 16,384`, preserving exact `Ġ` alignment for `CPLMPointerHead`) unlock zero-shot messy-human accuracy and reduce subword fragmentation on unseen API/domain identifiers at matched compute?
2. **Three-column same-unit role binding (`headroom_crossed`):** Pure pretraining scale left Gate 0 `headroom_crossed` at `0.000 / 0.000` (`0.78 / 0.89` SWE), proving that distinguishing three same-unit columns (`live_draw_w`, `trip_ceil_w`, `standby_w`) under unseen column stems requires explicit 3-column same-unit SFT contrast (`v4g`), alongside `a minus b` single-table subtraction (`get_calc` `2/6` on OpenAPI) and 2-table idiom phrasing (`onehop_fk_idiom` `0/3`).
3. **2-hop foraging (`fg14`):** Locked `fg13` still halts `1/6` groundable `S5` items on `s43` (`s5_idiom_serum_concentration`) and has not yet been trained on 2-hop `PROBE -> INSPECT -> PROBE` chains.

### Falsification Criteria
1. **Tokenizer bake-off (`4,096` vs `16,384` BPE on matched K-12 corpus/compute):** `16,384` BPE improves strictly zero-shot messy-human `ops-deploy` accuracy by `>= +10 pts` (toward `>= 0.60+`) and reduces token-per-identifier fragmentation without regressing `CPLMPointerHead` unseen-key copy or `0` persona leaks.
2. **3-column same-unit role binding (`v4g`):** Lift Gate 0 `headroom_crossed` from `0.000 / 0.000` to `>= 0.80 / >= 0.70` with `< 0.05` SWE and lift zero-shot 200-endpoint OpenAPI execution from `0.7857` to `>= 0.90` while keeping `0` leaks.
3. **2-hop foraging (`fg14`):** Hold `1.0000` (`21/21`) `S4` hostile override, `>= 0.97` 3-lobe `F` exec, and clear `>= 0.85` on 2-hop FK manifests.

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
