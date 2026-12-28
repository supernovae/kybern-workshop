# DarkMatter Open Questions & Next Frontiers

[Overview](README.md) · [Architecture](ARCHITECTURE.md) · [Evidence](EVIDENCE.md) · [Experiments](EXPERIMENTS.md) · **Open Questions**

This page tracks the unresolved technical and scientific questions after the `v4` Universal Core milestones, along with the concrete tests that would confirm or falsify each direction. Nothing listed here counts as a measured result.

---

## 1. Regularized `32k` SFT Unification, 3-Column Role Binding (`v4g`), 2-Hop Foraging (`fg14`) & `10B` Continuation (Rung 19)

### Question
Rung 18 settled the tokenizer question decisively: `V* = 32,768` won the mechanical 4-vocab bake-off unanimously (`1.371×` tighter, `-0.027 bpb` at matched bytes, `0.79317 bpb` at `4.99B`), lifted zero-shot unfiltered messy paraphrases `+16.7 pts` (`0.458 -> 0.6250`) at `5b_best`, set a new all-time zero-shot Dual-Pack peak (`0.9271 / 0.9375`) at `mb_best`, and set a new all-time `v3` 3-turn episode peak (`0.8704`) at `5b_latest`—all while composing cleanly with locked `4k fg13` and locked `4k wm14`. Three concrete questions remain for Rung 19:
1. **Unifying `best@1k` and `latest@11.5k` in one `32k` checkpoint:** Can a shorter, gentler `32k` SFT schedule (`~3,500–4,500` steps, `peak: 5.0e-5`, `grad_clip_norm: 0.5`, plus `10–15%` K-12 zero-ID lexical replay or damped embedding LR) stop the `25.17M` tied embedding table from overfitting `v4f` syntax—preserving BOTH `>= 0.62+` zero-shot messy / `>= 0.92+` dual-pack AND `>= 0.88+` `v3` episodes / `>= 0.96+` 3-lobe `F` in one single checkpoint?
2. **Three-column same-unit role binding (`v4g`):** Both `5×` pretraining scale and `8×` vocabulary scale left Gate 0 `headroom_crossed` at `0.000–0.333` literal / `0.000–0.111` idiomatic. Adding explicit 3-column same-unit SFT contrast (`v4g`), `a minus b` single-table subtraction (`get_calc`), and 2-table idiom phrasing (`onehop_fk_idiom`) tests whether structural SFT contrast closes the final Gate 0 and OpenAPI gaps.
3. **2-hop foraging (`fg14`) & `10B` `32k` WSD trunk extension:** Locked `fg13` still halts `1/6` groundable `S5` items on `s43` and has not trained on 2-hop `PROBE -> INSPECT -> PROBE` chains. Once `v4g` + regularized `32k` SFT is validated, the preserved un-decayed `4.80B` `32k` WSD trunk (`step_00036600_gen_000014`) can extend cleanly to `10B` tokens. (Also fix `klab`'s `trainer.py:1016` `RecoveryResult` JSON serialization error on `--resume`.)

### Falsification Criteria
1. **Unified regularized `32k` SFT:** One checkpoint simultaneously clears `>= 0.60` zero-shot messy `ops-deploy`, `>= 0.90` zero-shot dual-pack, `>= 0.85` `v3` 3-turn episodes, and `>= 0.95` 3-lobe `F` (`0` leaks).
2. **3-column same-unit role binding (`v4g`):** Lift Gate 0 `headroom_crossed` from `0.333 / 0.000` (`5b_latest`) to `>= 0.80 / >= 0.70` with `< 0.05` SWE and lift zero-shot 200-endpoint OpenAPI execution from `0.7619` (`32k`) / `0.7857` (`4k`) to `>= 0.90` while keeping `0` leaks.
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
