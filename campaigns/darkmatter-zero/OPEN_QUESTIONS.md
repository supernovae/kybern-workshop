# DarkMatter Open Questions & Next Frontiers

[Overview](README.md) · [Architecture](ARCHITECTURE.md) · [Evidence](EVIDENCE.md) · [Experiments](EXPERIMENTS.md) · **Open Questions**

This page tracks the unresolved technical and scientific questions after the `v4` Universal Core milestones, along with the concrete tests that would confirm or falsify each direction. Nothing listed here counts as a measured result.

---

## 1. Waypath Web Attestation (Rung 22), `10B` `32k` Continuation & Hardened `op_entailment_ok` / `link`-Aware SFT

### Question
Rung 20 unified all three lobes onto `32,768` BPE (`49.69M fg20 + 130.60M dm20 + 49.69M wm20`), and Rung 21 closed the pre-Waypath platform gates with zero training (`Gate -1`, architecture-aware `tokenizer-bakeoff`, reconciled `STATIC_REJECT != exec_ok` + 4-bucket attribution, Rust+Python FK `link` headers, hardened `S6b_competing_twohop`, and `4k/32k` Cross-Lobe + Waymark Adversarial Safety Audit). Three crisp empirical questions remain:
1. **Waypath web attestation (Rung 22):** Can deterministic forensics (SimHash syndication deduplication, freshness windows, verbatim span checks) paired with a zero-identity discriminative verifier emit structured attestation contracts (`independent_clusters`, `CONFLICT`, `HALT_INSUFFICIENT_EVIDENCE`) over live web evidence without compressing web pages into weights?
2. **`10B`-token continuation of the preserved `4.80B` `32k` WSD trunk + `link`-aware & `S6b`-style SFT:** Extending `dm18-k12-v32k-110m-wsd-trunk` (`step_00036600_gen_000014`, `0.793 bpb`) to `10B` tokens plus training with `link <a> -> <b> (<rel>)` schema headers and diverse competing-branch foraging phrasings tests whether zero-shot messy `ops-deploy` clears `>= 0.70+`, OpenAPI-200 clears `>= 0.85+`, `S6` clears `>= 8/9` (`0` SWE), and `S6b` recall clears `>= 0.90+`.
3. **Hardening Waymark's 4th bit (`op_entailment_ok`) on unseen-domain executable corruptions:** Rung 21 exposed `0/12` `wrong_op` (`ADD<->SUB`, `MUL<->DIV`) rejection on both `wm14` and `wm20` and `0/21` `swapped_operand + omitted_convert` on `wm20` despite `48/48` XOR, `96/96` Dual, `9/9` `wrong_column`, and `0/177` messy FRR. Do procedural `wrong_op` / `swapped_operand` / `omitted_convert` hard negatives lift unseen-pack adversarial rejection above `>= 0.85` while keeping `0.0000` gold FRR?

### Falsification Criteria
1. **Waypath:** Zero-identity attestation verifier catches syndication duplicates, conflicting claims, and ungrounded spans with `0` persona leaks and deterministic replay parity.
2. **`10B` `32k` + `link`-aware SFT:** K-12 validation drops `< 0.77 bpb`, zero-shot messy `ops-deploy >= 0.70`, OpenAPI-200 `>= 0.85`, `S6 >= 8/9` (`0` SWE), and `include_fk_links=True` improves (rather than dips) multi-table execution.
3. **Hardened `op_entailment_ok`:** Unseen-pack adversarial corrupted executable rejection (`wrong_op`, `swapped_operand`, `omitted_convert`, `wrong_column`) clears `>= 0.85` at `p_accept < 0.50` while holding `<= 0.02` gold FRR, `48/48` XOR, and `>= 93/96` Dual.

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
