# DarkMatter Open Questions & Next Frontiers

[Overview](README.md) · [Architecture](ARCHITECTURE.md) · [Evidence](EVIDENCE.md) · [Experiments](EXPERIMENTS.md) · **Open Questions**

This page tracks the unresolved technical and scientific questions after the `v4` Universal Core milestones, along with the concrete tests that would confirm or falsify each direction. Nothing listed here counts as a measured result.

---

## 1. `10B` `32k` Trunk Continuation, Colloquial Messy Diversity & `S6` 2-Hop Tightening (Rung 21)

### Question
Rung 20 unified all three lobes onto `32,768` BPE (`49.69M fg20 + 130.60M dm20 + 49.69M wm20`), solving `"bloodstream richness"` zero-shot (`18/18` `S5` groundable recall), setting a first-ever `96/96` (`1.0000`) Waymark 128-Dual binding sweep alongside `48/48` XOR and `0.9877` P1 (`0.0046` FAR), setting all-time highs on Dual-Pack (`0.9479 / 0.9583`) and `v3` episodes (`0.8796`), holding `0/390` `S1..S5` SWE, and lifting `S6` 2-hop execution from `0/9 -> 6/9` (`s43 = 3/3`). Two sharp open questions remain for Rung 21:
1. **`10B`-token continuation of the preserved `4.80B` `32k` WSD trunk + colloquial phrasing diversity:** Extending `dm18-k12-v32k-110m-wsd-trunk` (`step_00036600_gen_000014`, still improving at `0.793 bpb`) to `10B` tokens tests whether zero-shot unfiltered messy-human `ops-deploy` crosses `>= 0.70+` (from `0.4792–0.6250`) and zero-shot OpenAPI-200 crosses `>= 0.85+` (from `0.6905`, `s41 best = 0.8571`), while preserving `>= 0.95` Dual-Pack and `>= 0.97` `v4 heldout` in one checkpoint.
2. **Eliminating `S6` seed variance (`6/9 -> 8–9/9`, `0/9` SWE) & lifting `headroom_crossed` idiomatic (`0.22–0.39 -> >= 0.75+`):** Increasing `v4_twohop_waypoint_nav` slightly (`4% -> 8%`) and enriching idiomatic 3-column same-unit headroom paraphrases tests whether all 3 seeds reach `0/9` `S6` SWE alongside `>= 0.96` `v4 heldout` on `latest.json`.

### Falsification Criteria
1. **`10B` `32k` continuation:** K-12 validation drops cleanly below `0.77 bpb`, zero-shot messy `ops-deploy` clears `>= 0.70`, and zero-shot OpenAPI-200 clears `>= 0.85` with `0` leaks.
2. **`S6` & `headroom_crossed` tightening:** `S6_twohop_foraging` downstream execution reaches `>= 8/9` (`0/9` SWE) across all 3 seeds, `headroom_crossed` idiomatic clears `>= 0.75` while holding `>= 0.94` literal, and `dm21_latest` holds `>= 0.96` `v4 heldout` + `>= 0.94` Dual-Pack + `0/390` `S1..S5` SWE.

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
