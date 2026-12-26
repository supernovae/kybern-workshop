# Rung 15 — Incremental `PointerKVCache`, `SubspaceBus` Cached Parity & Shared-Prefill Batched `K`-Candidate Decode (Zero Retraining)

- **Date:** 2026-12-26
- **Engine PR / Commit:** [`supernovae/model-lab#943`](https://github.com/supernovae/model-lab/pull/943) (`dd89e0a2`, CI `5/5` green; PR `#942` probe-tightening fixes merged on `main` at `09833a60`)
- **Backend / Hardware:** PyTorch `2.15.0+xpu` on Intel Arc Pro B70 (Xe2, single GPU), CPU `fp32` parity tests (`2,416 passed`, `9/9` Rust `crates/klab-ir` tests)
- **Model Retraining:** **None (`0` steps, `0` weight edits).** All benchmarks reuse locked Rung 13/14 checkpoints:
  - Lobe 1 (`fg13 s41`, `35.01M` active / `55.99M` total, block-2 Engram): `3d91eb4ce1d340d3bd64b0520c91648b` (`best.json`)
  - Lobe 2 (`dm14 s41`, `108.58M` active / `276.39M` total, `[2, 10]` Engram + `SubspaceBus` + `CPLMPointerHead`): `9ac7fd3eecb04a01801ab46dd5463758` (`latest.json`)
  - Lobe 3 (`wm14 s41`, `35.01M` active / `55.99M` total, `sidecar_auto T* = 1.2057`): `729894fe4e90444f8873b6cff16cf5a1` (`best.json`)

---

## 1. Summary

Rung 15 removes the inference-only full-prefix recomputation bottleneck that had been in place since Rung 1 whenever `CPLMPointerHead` was enabled, and closes three additional eager-decode bottlenecks uncovered while profiling `fg13` and `dm14` on Intel Arc Pro B70:

1. **Exact Preallocated `PointerKVCache` + `SubspaceBusMixer` Parity Fix:** Added `PointerKVCache` (`key` `fp32`, `token_ids` `int64`, strict capacity/shape/device/dtype checks, `allocated_bytes`, `rewind`, `expand_batch`) to `GenerationCache`, implemented `CPLMPointerHead.mix_logits_cached` for both `S > 1` prefill/chunks and `S == 1` single-token sliding-window decode, enabled `DenseLM.incremental_cache_capability` for pointer-head models, and fixed `DecoderBlock.forward_cached` to apply `SubspaceBusMixer` when enabled.
2. **Removed Per-Token Engram `torch.unique` Host Syncs & Redundant SDPA Masks:** `TokenNgramMemory.forward_last` previously ran `_diagnostics(...)` (`torch.unique` / `torch.bincount` per stream) on every decoded token, forcing `5–10` GPU-to-CPU syncs per step. Skipping diagnostics in `forward_last` (`forward()` unchanged) sped up `fg13` cached `K=1` decode by **`1.55×`** (`340.57 -> 220.24 ms`) on its own. Skipping redundant mask allocations in `DenseAttention.forward_cached` (`length == 1` and unwindowed prefill) and collapsing `_token_distribution` D2H syncs further reduced eager step overhead.
3. **Shared-Prefill Batched `B=K` Candidate Decoding:** Added `generate_candidates_with_token_ids`, which runs one `B=1` prompt prefill, clones the active cache prefix across `K` lanes via `cache.expand_batch(K)`, and steps all `K` candidates in lockstep with independent per-candidate CPU RNG generators. Wired with monkeypatch-safe fallback into `fabric_cli`, `concordance`, `episodes`, `epistemic_assay`, and `language_transfer`.
4. **Measured End-to-End Impact on Single B70 XPU:**
   - **`dm14 s41` (`108.58M` active):** `K=4` latency dropped **`7,864.5 -> 1,224.8 ms` (`6.42×`, `fp32`)** and **`7,704.6 -> 1,195.3 ms` (`6.45×`, `bf16`)**; `K=1` decode throughput rose `51.5 -> 91.9 tok/s` (`1.78×`).
   - **`fg13 s41` (`35.01M` active):** `K=4` latency dropped **`1,439.7 -> 324.0 ms` (`4.44×`, `fp32`)** and **`1,255.5 -> 308.2 ms` (`4.07×`, `bf16`)**; `K=1` decode throughput reached **`167.8 tok/s` (`bf16`) / `156.9 tok/s` (`fp32`)**.
   - **Live 3-lobe cold pipeline (`fg13 -> ForagingRunner (200 distractors) -> dm14 -> Rust + wm14 -> StepFabricRunner -> Air-Gapped [EGRESS]`):** dropped **`2,457.6 -> 1,166.8 ms` (`2.11×`)** with identical SSA and egress (`0` leaks), plus **`0.146 ms`** 0-FLOP macro replay (`7,983×` faster than cached cold).
   - **`LIVE NEURAL` `klab fabric serve` (`K=4`, 3 packs):** dropped **`6,991.2 -> 1,320.5 ms` (`5.29×`)** uncontended across `biotech-bench`, `ops-deploy`, and `lab-repo` (`0` leaks, identical statuses).

---

## 2. Exact Logit & Generation Parity

### 2.1 CPU `fp32` Unit Parity (`tests/test_darkmatter_architecture.py`)

Verified `forward(full_prefix)` vs `forward_cached(prompt)` + chunked + step-by-step `forward_cached(tok)` to **`max_abs_diff < 1e-5`** across:
- `CPLMPointerHead` alone and combined with dual-depth Engram + `SubspaceBusMixer`,
- Both `seq_len <= max_window` and `seq_len > max_window` (`24 > 16`, testing exact sliding-window truncation),
- Multi-token chunked prefill + single-token decode + multi-batch (`B = 3`),
- Zero tensor reallocation on `PointerKVCache`, exact `GenerationCache.allocated_bytes` accounting, capacity/batch-mismatch `ValueError` checks, `cache.rewind` synchronization, and exact token-for-token `B=4` batched vs uncached `B=1` candidate parity.

### 2.2 Intel Arc Pro B70 XPU Parity on Locked `dm14 s41` (`32` Real Prompts + `v4 heldout` `n = 128`)

Evaluated across `32` real prompts (`16` `v4 heldout`, `4` `lab-repo`, `4` `biotech-bench`, `8` `ops-deploy`):

| Precision (`dm14 s41`, B70 XPU) | Exact Greedy `K=1` SSA Match | Median Logit Abs Diff | Max Logit Abs Diff | Notes |
| --- | ---: | ---: | ---: | --- |
| **`fp32` (default `load_run`)** | **`32/32` (`100.0%`)** | **`3.2e-05`** | **`5.5e-05`** | Zero mismatches across all 32 prompts |
| **`bf16` (`torch.autocast`)** | `31/32` (`96.88%`) | `0.25` | `0.40625` | 1 ULP tie break on `ops:ops_c05_overshoot_above` (both variants had invalid duplicate `fields=[ cap_limit_w, cap_limit_w ]`) |

Full 4-salt **`v4 heldout` (`n = 128`, `dm14 s41 + wm14 s41`, `K=4`, `sidecar_auto T* = 1.2057`)**:

| Suite | Exec Acc | Parse Valid | Egress Pass | Gate Exhausted | Leaks | Wall Time (`1× B70`) | Parity vs Rung 14 Uncached |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| **`v4 heldout` (`n = 128`, `s41`)** | **`0.9688`** (`124/128`) | `0.9688` | `0.9844` | `0` | **`0`** | `197.64 s` (`1.54 s/item` incl. egress) | **Exact `0.9688` match** (Rung 14: `0.9688`) |

---

## 3. Stage-by-Stage Latency & Throughput on Intel Arc Pro B70

Warmed-up single-GPU B70 measurements with explicit `torch.xpu.synchronize()` (`dm14`: `8` prompts, mean `270.8` prompt / `97.1` generated tokens; `fg13`: `6` `S5` prompts, mean `26.2` prompt / `39.0` generated tokens):

| Model & Precision | Stage | Before (Uncached, Seq `K=4`) | After (`PointerKVCache`, Seq `K=4`) | After (`PointerKVCache`, Batched `B=4`) | Speedup (`×`) |
| --- | --- | ---: | ---: | ---: | ---: |
| **`dm14 s41` (`108.58M`, `fp32`)** | Prefill (`ms`) | `18.16` | `11.29` | `11.29` | `1.61×` |
| | Decode (`ms` / `tok/s`) | `1,884.10` (`51.5`) | `1,057.08` (`91.9`) | — | **`1.78×`** |
| | `K=1` Total (`ms`) | `1,902.26` | `1,068.37` | — | **`1.78×`** |
| | **`K=4` Total (`ms`)** | **`7,864.45`** | `4,030.70` (`1.95×`) | **`1,224.79`** | **`6.42×`** |
| **`dm14 s41` (`108.58M`, `bf16`)** | Prefill (`ms`) | `18.17` | `10.56` | `10.56` | `1.72×` |
| | Decode (`ms` / `tok/s`) | `1,750.03` (`55.5`) | `1,052.23` (`92.3`) | — | **`1.66×`** |
| | `K=1` Total (`ms`) | `1,768.19` | `1,062.79` | — | **`1.66×`** |
| | **`K=4` Total (`ms`)** | **`7,704.59`** | `4,192.27` (`1.84×`) | **`1,195.30`** | **`6.45×`** |
| **`fg13 s41` (`35.01M`, `fp32`)** | Prefill (`ms`) | `7.95` | `5.92` | `5.92` | `1.34×` |
| | Decode (`ms` / `tok/s`) | `361.70` (`107.8`) | `248.50` (`156.9`) | — | **`1.46×`** |
| | `K=1` Total (`ms`) | `369.66` | `254.42` | — | **`1.45×`** |
| | **`K=4` Total (`ms`)** | **`1,439.72`** | `979.34` (`1.47×`) | **`324.03`** | **`4.44×`** |
| **`fg13 s41` (`35.01M`, `bf16`)** | Prefill (`ms`) | `7.46` | `5.55` | `5.55` | `1.34×` |
| | Decode (`ms` / `tok/s`) | `326.54` (`119.4`) | `232.43` (`167.8`) | — | **`1.40×`** |
| | `K=1` Total (`ms`) | `334.01` | `237.98` | — | **`1.40×`** |
| | **`K=4` Total (`ms`)** | **`1,255.53`** | `950.32` (`1.32×`) | **`308.18`** | **`4.07×`** |

- **Why `fg13` took `~1.66 s` in Rung 13's first-call smoke:** Two compounding factors: (1) cold first-call XPU kernel compilation (~1.1 s one-time), and (2) `TokenNgramMemory.forward_last` invoking `_diagnostics` (`torch.unique`) on every decoded token. Isolating (2) on warmed-up `fg13` (`6` prompts): `340.57 -> 220.24 ms` (**`1.55×`**).
- **Why single-step `dm14` decode sits at `~92 tok/s` (`~10.8 ms/tok`) in eager mode:** At `B=1` / `B=4` (`108.58M` active), Python eager dispatch across 16 layers (~240 small XPU kernel launches per token) dominates GPU compute/bandwidth, which is why `bf16` autocast matches `fp32` (`92.3` vs `91.9 tok/s`) and why `B=4` costs nearly the same wall time per step as `B=1` (`1,225 ms` vs `1,068 ms` = `3.3×` free concurrency). Closing the final gap toward `< 500 ms` requires a compiled/CUDA-graph-style static decode step (`torch.compile` on static-shape decode).

---

## 4. Live 3-Lobe End-to-End & `LIVE NEURAL` `klab fabric serve` Timings

### 4.1 Three-Lobe End-to-End (`s5_idiom_compound_potency`, `200` Distractors, `0%` Overlap)

| Mode | `fg13` (`ms`) | Forager (`ms`) | `dm14` `[INGRESS]` (`ms`) | Rust (`ms`) | `wm14` (`ms`) | Exec (`ms`) | `dm14` `[EGRESS]` (`ms`) | **Cold Total (`ms`)** | 0-FLOP Macro Replay (`ms`) | Leaks |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Before (Uncached `fp32`) | `564.97` | `0.545` | `1,321.06` | `0.182` | `35.75` | `0.152` | `534.89` | `2,457.55` | `0.156` (`15,783×`) | `0` |
| **After (Cached `fp32`)** | **`232.05`** | `0.376` | **`637.27`** | `0.144` | `14.15` | `0.117` | **`282.73`** | **`1,166.84`** (**`2.11×`**) | **`0.146`** (**`7,983×`**) | **`0`** |
| **After (Cached `bf16`)** | `233.46` | `0.354` | `658.56` | `0.145` | **`8.50`** | `0.113` | `296.56` | `1,197.69` (`2.05×`) | `0.144` (`8,315×`) | **`0`** |

Both cached modes produced the identical flat-SSA program (`r0 = LOOKUP(table= dose_response_nm, key_col= cmp_tag, key_val=" ML-409", fields=[ ic50_nm ]) ; EMIT(r0. ic50_nm)`), identical trace hash, and identical pronoun-free `[EGRESS]` (`Result (live_smoke_s5): r0.ic50_nm = 313.02.`).

### 4.2 `LIVE NEURAL` `klab fabric serve` (`FabricWebState`, `K=4`, Uncontended B70 GPU 0)

| Pack | Status (Before / After) | Before (`ms`) | After (`ms`) | Speedup (`×`) | Leaks |
| --- | --- | ---: | ---: | ---: | ---: |
| `biotech-bench` | `BLOCKED:UNKNOWN_COLUMN` / `BLOCKED:UNKNOWN_COLUMN` | `8,868.70` | `1,166.03` | **`7.61×`** | `0` |
| `ops-deploy` | `OK` / `OK` *(incl. neural `[EGRESS]`)* | `6,147.11` | `1,950.77` | `3.15×` | `0` |
| `lab-repo` | `BLOCKED:UNKNOWN_COLUMN` / `BLOCKED:UNKNOWN_COLUMN` | `5,957.79` | `844.54` | **`7.05×`** | `0` |
| **Mean (`3` packs)** | **100% status parity** | **`6,991.20`** | **`1,320.45`** | **`5.29×`** | **`0`** |

*(An earlier run against 3 shorter prompts measured `6,489.9 -> 875.1 ms` = `7.42×`.)*

---

## 5. Hardened `language_transfer.py` Baseline (`STATIC_REJECT` = `0.0000` Floor)

Under the tightened scoring rule landed in `model-lab#942` (`09833a60`, where `STATIC_REJECT` never receives `exec_ok = True` on `expect_fail_closed` items and `mean_neural_ms` averages both literal and idiomatic prompts):

| Runner / Checkpoint | Gate 0 Literal (`n=24`) | Gate 0 Idiom (`n=24`) | `ops-deploy` Clean (`n=16`) | `ops-deploy` Messy (`n=16`) | Mean Neural (`ms`, G0 / Clean / Messy) | Leaks |
| --- | ---: | ---: | ---: | ---: | --- | ---: |
| **Garbage generator (`"this is not ir"`)** | **`0.0000`** (`sr=24`) | **`0.0000`** (`sr=24`) | **`0.0000`** (`sr=16`) | **`0.0000`** (`sr=16`) | — | `0` |
| **Locked `dm14 s41 + wm14 s41` (`K=4`)** | `0.7500` (`sr=5`, `SWE 0.0417`) | `0.6250` (`sr=3`, `SWE 0.2083`) | `0.6875` (`sr=4`, `SWE 0.0625`) | `0.3750` (`sr=5`, **`SWE 0.0000`**) | `1,288.1` / `1,036.1` / `851.9` | **`0`** |

Removing free `STATIC_REJECT` credit left `ops-deploy` clean unchanged at `0.6875` (`11/16`) and lowered `dm14 s41` `ops-deploy` messy by `-1/16` (`0.4375 -> 0.3750`, with `SWE = 0.0000`), establishing a clean, uncheatable baseline for Rung 16.
