# DarkMatter Open Questions & Next Frontiers

[Overview](README.md) · [Architecture](ARCHITECTURE.md) · [Evidence](EVIDENCE.md) · [Experiments](EXPERIMENTS.md) · **Open Questions**

This page tracks the unresolved technical and scientific questions after the `v4` Universal Core milestones, along with the concrete tests that would confirm or falsify each direction. Nothing listed here counts as a measured result.

---

## 1. Idiom-Aware Waymark (`wm14`), Additive `v4` Volume & Multi-Hop Foraging (Rung 14)

### Question
Rung 13 proved that hostile-neutral `fg13` (`35.01M`) + train-only idiom-grounded `dm13` (`108.58M`) paired with locked `wm11e` (`35.01M`) restores **`1.0000` (`21/21`) hostile CF override**, lifts `S5` groundable recall to **`0.8333` (`15/18` vs `0/18` on `D`/`E`)**, lifts Condition F execution to **`0.8846`** (`49/60` answerable solved, beating `B_oracle 0.8718`), and sets an all-time high on `v4 heldout` (`0.9922`, `s42 = 1.0000`) and `v3` episodes (`0.8241`, `0` exh). Three concrete gaps remain:
1. Locked `wm11e` (zero idiom SFT) vetoed `3/3` `s5_idiom_juice_power` (`GATE_EXHAUSTED`) even after `fg13` (`rec=1.00`) and `dm13` (exact `[A]*[V]->[W]`) both solved it.
2. `dm13` flipped `CALC(SUB)` operand order on `s5_idiom_breaker_headroom` (`2/78` SWE on `s41`/`s43`, identical in `B_oracle` and `F`), and carving `30–40%` out of explicit `v4` regimes inside the fixed 10,000-step budget reduced zero-shot dual-pack from `0.8542 -> 0.7083`.
3. `fg13` missed `1/6` groundable `S5` items (`s5_idiom_serum_concentration` biofluid concentration wording).

### Falsification Criteria
1. **Idiom-aware `wm14` (preserving `48/48` XOR & `128`-Dual):** Must accept `3/3` `s5_idiom_juice_power` (`S5` exec `0.619 -> >= 0.85`, `F` overall exec `>= 0.92`) with `0.0000` silent wrong executions.
2. **Additive `v4` + idiom training budget & headroom operand-order contrast (`dm14`):** Must recover zero-shot dual-pack `>= 0.87` while holding `v4 heldout >= 0.98`, `v3` episodes `>= 0.82`, and eliminating the `2/78` `breaker_headroom` SWE (`0/78 = 0.0000`).
3. **Biofluid phrasing in `fg14` + 2-step `PROBE -> INSPECT -> PROBE`:** Must lift groundable `S5` recall to `6/6` (`1.0000`) and test 2-hop FK chains beyond 1 hop on unseen broad-schema manifests.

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
