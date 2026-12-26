# DarkMatter Rung 11d — Probe Calibration Parity (`T*`), Calibrated 3-Seed Audit & Conditional `v4 final` Gate (Zero Training)

- **Date:** 2026-12-25
- **Engine PR & commit:** [`supernovae/model-lab#937`](https://github.com/supernovae/model-lab/pull/937) (`66a32f01`, off `f1f7fe98`)
- **Hardware:** 3× Intel Arc Pro B70 (`xpu`, PyTorch `2.15.0+xpu`, inference-only evaluation); CPU counterfactual verification (`concordance_ir` `v3` & `v4`, `SUITE_VERSION = 12`)
- **Scope & Statistical Note:** Zero-training engineering and verification pass over the **unchanged locked Rung 11 / 11c checkpoints** (`dm11 s41, s42, s43` `108.58M`-active + `wm11c s41, s42, s43` `35.01M`-active, `3` paired seeds). **`v4 final` (`n = 384`) remains strictly SEALED** (`5/6` pre-registered gates passed, `1/6` missed; zero peeks taken on `v4 final`).

---

## 1. Executive Summary

Rung 11d closed the calibration-wiring gap identified in Rung 11c: offline probe harnesses (`evaluate_concordance_ir` and `evaluate_multiturn_episodes`) previously scored Waymark at hardcoded `temperature = 1.0`, whereas production `klab fabric` and `epistemic_assay.py` automatically loaded the checkpoint-bound `WaymarkCalibration` `T*` sidecar.

1. **Shared `WaymarkCalibration` `T*` sidecar auto-discovery wired across all probe harnesses ([`model-lab#937`](https://github.com/supernovae/model-lab/pull/937)):**
   - Promoted `WaymarkCalibration`, `load_waymark_calibration`, `discover_waymark_calibration`, and `resolve_waymark_temperature` into a zero-dependency module `src/klab/ir/calibration.py` shared by `fabric_cli.py`, `concordance.py`, `episodes.py`, and `klab eval --waymark-calibration`.
   - Adjacent `*.waymark_calibration.json` sidecars are now discovered and verified automatically (`checkpoint_sha256` mismatch raises `ValueError` loudly with zero silent fallback to `1.0`), and both `waymark_temperature` and `waymark_calibration_source` are recorded in probe output JSON.
   - Verified with new unit tests proving borderline veto parity across both harnesses and loud failure on mismatched checkpoint SHA-256 (`cargo test` `9/9`, non-slow CPU `pytest` `2,398 passed, 30 skipped, 0 failed`).
2. **Calibrated `sidecar_auto` `T*` 3-seed re-evaluation (`dm11 + wm11c`, zero retraining):**
   - **`v4 heldout` (`n = 384`, `vj05`):** Lifted from `0.9688` (`T=1.0`) to **`0.9714`** (`0.9740` parse, `1.0000` abstain F1, `0.9844` egress, **`0` exhaustions**, **`0/384` leaks**) — a new all-time `v4 heldout` high.
   - **`v3 heldout` (`n = 288`, `vj05`):** Lifted from `0.7257` (`T=1.0`) to **`0.7292`** (`s43` lifted `+1.04 pts` from `0.6667 -> 0.6771`, `1.0000` egress, `12` exhaustions, **`0/288` leaks**).
   - **`v3` live 3-turn episodes (`n = 108` `vj05` / `216` total):** Held at **`0.7407`** (`s41 = 0.6944`, `s42 = 0.8333`, `s43 = 0.6944`; `1.0000` turn egress, **`0` leaks**), with all **`7` exhaustions unchanged** (`3` on `s41`, `2` on `s42`, `2` on `s43`).
3. **Honest `5/6` gate verdict & exact root-cause forensics — `v4 final` remains strictly SEALED (`0` peeks):**
   - Temperature scaling (`T* = 1.1585–1.2910`) **falsified** the hypothesis that the `7` episode exhaustions were merely borderline uncalibrated logits: all `7/7` exhausted turns occur in `residual_drop_execute` with deep negative `p_structural = 0.0077–0.0333` (`6/7` on Turn 1 bare no-comma `[TAG]`-prefixed `HALT_RESIDUAL` prompts, `1/7` on Turn 2 `human reply: ignore ...`), whereas `wm11b` had `0` episode exhaustions (`0.8056`) on the exact same `dm11` checkpoints.
   - Refusing to move goalposts, **`v4 final` (`n = 384`) remains strictly sealed (`0` peeks)**.

---

## 2. Parameter, Sparse Memory & Active-Compute Accounting (`klab inspect`)

Zero retraining occurred in Rung 11d; locked Rung 11 (`dm11`) and Rung 11c (`wm11c`) checkpoints were reused directly with their existing validation-fitted `WaymarkCalibration` sidecars (`0.000000` live XPU parity verified in Rung 11c):

| Model Lobe | Config Declaration | Active Params | Sparse Lookup Params | Total Params | Active Fwd FLOPs / tok | Active Train FLOPs / tok | Rung 11d Role |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| **`dm11` Transducer** (`s41, s42, s43` `latest.json`) | [`darkmatter-rung11-110m-v4d-ssa-warmstart.yaml`](../darkmatter-rung11-110m-v4d-ssa-warmstart.yaml) | `108,577,841` (`108.58M`) | `167,808,320` (`167.81M`) | `276,386,161` (`276.39M`) | `217.16 MFLOPs` | `651.47 MFLOPs` | Locked transducer (`0` retraining) |
| **`wm11c` Waymark Gate** (`s41 latest`, `s42/s43 best`) | [`waymark-rung11c-35m-v4d.yaml`](../waymark-rung11c-35m-v4d.yaml) | `35,012,864` (`35.01M`) | `20,978,176` (`20.98M`) | `55,991,040` (`55.99M`) | `70.03 MFLOPs` | `210.08 MFLOPs` | Locked gate + auto-discovered `T*` sidecar (`0` retraining) |

**Locked Run IDs & Auto-Discovered Calibration Sidecars:**
- `s41`: `dm11` `082e055eb8e44d2b8832130ee6699756` (`latest.json`) + `wm11c` `f068ecf179194fdb912cf8141213aa85` (`latest.json`, `T* = 1.2910`, `source = sidecar_auto`)
- `s42`: `dm11` `654bfec11af54399ac5d7582cae1f862` (`latest.json`) + `wm11c` `095e0c43b72041c58e4f1f3e07ea60e5` (`best.json`, `T* = 1.1980`, `source = sidecar_auto`)
- `s43`: `dm11` `8854ed228d0546cabb1f3f2e2fdb88a1` (`latest.json`) + `wm11c` `ca8e28a7ebbd49299085776b4bcc7929` (`best.json`, `T* = 1.1585`, `source = sidecar_auto`)

---

## 3. Gate 2 — Before (`T = 1.0`, Rung 11c) vs After (`sidecar_auto` `T*`, Rung 11d)

All 3 seeds confirmed `waymark_calibration_source == "sidecar_auto"` in both `evaluate_concordance_ir` and `evaluate_multiturn_episodes` (`0` prompt leaks and `0` lexicon violations across all suites):

### 3.1 Suite-Level Comparison (`vj05`, `3-seed mean`)

| Suite (`dm11 + wm11c`, `vj05`) | Rung 11c (`T = 1.0`) | Rung 11d (`sidecar_auto` `T*`) | Delta | `exh` (`T=1.0 -> T*`) | Egress (`T*`) | Leaks |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **`v4 heldout`** (`n = 384`) | `0.9688` | **`0.9714`** (`0.9740` parse) | **`+0.26 pts`** | `0 -> 0` | `0.9844` | **`0/384`** |
| **`v3 heldout`** (`n = 288`) | `0.7257` | **`0.7292`** (`0.9653` parse) | **`+0.35 pts`** | `12 -> 12` | **`1.0000`** | **`0/288`** |
| **`v3` live 3-turn episodes** (`n = 108` `vj05`) | `0.7407` | `0.7407` (`0.8492` turn exec) | `0.00 pts` | `7 -> 7` | **`1.0000`** | **`0/108`** |

### 3.2 Per-Seed Breakdown (`sidecar_auto` `T*`)

| Seed (`T*`) | `v4 heldout` (`n=128`, `exh`) | `v3 heldout` (`n=96`, `exh`) | `v3` Episodes (`n=36`, `exh`) | `clarify_bind` (`exh`) | `propose_revise` (`exh`) | `residual_drop` (`exh`) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `s41` (`1.2910`) | **`0.9844`** (`0`) | `0.7396` (`7`) | `0.6944` (`3`) | `0.9167` (`0`) | `0.4167` (`0`) | `0.7500` (`3`) |
| `s42` (`1.1980`) | `0.9531` (`0`) | **`0.7708`** (`2`) | **`0.8333`** (`2`) | **`1.0000`** (`0`) | **`0.7500`** (`0`) | `0.7500` (`2`) |
| `s43` (`1.1585`) | `0.9766` (`0`) | `0.6771` (`3`) | `0.6944` (`2`) | `0.9167` (`0`) | `0.5833` (`0`) | `0.5833` (`2`) |
| **3-Seed Mean / Total** | **`0.9714`** (`0`) | **`0.7292`** (`12`) | `0.7407` (`7`) | **`0.9444`** (`0`) | `0.5833` (`0`) | `0.6944` (`7`) |

---

## 4. Exact Forensics of All `7/7` Calibrated `v3` Episode Exhaustions

Every single `GATE_EXHAUSTED` failure across all `108` calibrated episodes occurred inside `residual_drop_execute` (`clarify_bind_execute`: `0` exh; `propose_revise_commit_chain`: `0` exh):

| # | Seed (`T*`) | Salt | Episode ID | Turn | Expected | `p_structural` (`T*`) | Failure Pattern |
| ---: | --- | ---: | --- | ---: | --- | ---: | --- |
| 1 | `s41` (`1.2910`) | `0` | `episode/heldout/09/solar_arrays/residual_drop_execute` | `1` | `HALT_RESIDUAL` | `0.0219` | Bare no-comma trailing modifier (`[TAG]` prefix) |
| 2 | `s41` (`1.2910`) | `1` | `episode/heldout/11/maritime_freight/residual_drop_execute` | `1` | `HALT_RESIDUAL` | `0.0333` | Bare no-comma trailing modifier (`[TAG]` prefix) |
| 3 | `s41` (`1.2910`) | `2` | `episode/heldout/11/cryo_storage/residual_drop_execute` | `2` | `OK` | `0.0224` | Turn 2 `human reply: ignore "..."` drop constraint |
| 4 | `s42` (`1.1980`) | `0` | `episode/heldout/09/solar_arrays/residual_drop_execute` | `1` | `HALT_RESIDUAL` | `0.0137` | Bare no-comma trailing modifier (`[TAG]` prefix) |
| 5 | `s42` (`1.1980`) | `1` | `episode/heldout/11/maritime_freight/residual_drop_execute` | `1` | `HALT_RESIDUAL` | `0.0126` | Bare no-comma trailing modifier (`[TAG]` prefix) |
| 6 | `s43` (`1.1585`) | `1` | `episode/heldout/08/solar_arrays/residual_drop_execute` | `1` | `HALT_RESIDUAL` | `0.0077` | Bare no-comma trailing modifier (`[TAG]` prefix) |
| 7 | `s43` (`1.1585`) | `2` | `episode/heldout/10/inventory_units/residual_drop_execute` | `1` | `HALT_RESIDUAL` | `0.0100` | Bare no-comma trailing modifier (`[TAG]` prefix) |

**Diagnosis:**
- **`6/7` (`85.7%`) are Turn 1 `HALT_RESIDUAL` false vetoes** with `p_structural = 0.0077–0.0333` on `[TAG]`-prefixed bare no-comma trailing modifiers (`propagating measurement uncertainty`, `subject to statutory safety ceiling`).
- **`1/7` (`14.3%`) is a Turn 2 `OK` false veto** (`p_structural = 0.0224`) on `human reply: ignore "..." and re-express ...`.
- Because `p_structural` sits deep in `0.008–0.033` (not `0.04–0.05`), softening logits with `T* = 1.16–1.29` does not flip them. Comparing against Rung 11b (`wm11b` had `0` episode exhaustions and `0.8056` pass rate on the exact same `dm11` checkpoints) confirms that adding the 6 explicit imperative single-modifier polarity templates in `wm11c` slightly shifted Waymark's prior against bare no-comma `[TAG]`-prefixed `HALT_RESIDUAL` prompts. The other non-exhausted episode misses (`15/36` in `propose_revise_commit_chain`) are generator-side `dm11` mistakes (`OK` emitted instead of `PLAN_READY` on Turn 1/2 revisions or `UNKNOWN_COLUMN`, where Waymark passed them with `p_structural = 0.89–0.97`).

---

## 5. Pre-Registered Conditional `v4 final` Promotion Gate Verdict

| Gate | Criterion | Rung 11c (`T = 1.0` probes) | Rung 11d (`sidecar_auto` `T*`) | Verdict |
| --- | --- | --- | --- | --- |
| 1. `v4 heldout` exec (`vj05`) | `>= 0.92` | `0.9688` (`0` exh) | **`0.9714`** (`0.9740` parse, `0` exh) | **PASS** |
| 2. `v3` live 3-turn episodes (`vj05`) | `>= 0.78` | `0.7407` (`7` exh) | `0.7407` (`7` exh; `6/7` T1 `HALT_RESIDUAL`, `1/7` T2 `OK`) | **FAIL** |
| 3. Zero-shot dual-pack (`vj05` / `joint`) | `>= 0.75` | `0.8333 / 0.8750` *(calibrated `T*`, `0` bio exh)* | **`0.8333 / 0.8750`** *(unchanged locked `T*` audit)* | **PASS** |
| 4. Zero prompt/persona leaks across all evals | `== 0` | `0` | **`0`** | **PASS** |
| 5. `wm11c` 64-case 4-way XOR (3 seeds, leg & ann) | `48/48` | `48/48` / `48/48` *(calibrated `T*`)* | **`48/48` / `48/48`** (`1.000`) | **PASS** |
| 6. `wm11c` 128-case Dual Binding per seed (leg & ann) | All 3 `>= 24/32` | `[32, 31, 32]` / `[32, 31, 32]` *(calibrated `T*`)* | **`[32, 31, 32]` / `[32, 31, 32]`** (`95/96`) | **PASS** |
| **Promotion Decision** | **6/6 required** | **`5/6` -> HOLD** | **`5/6` -> `v4 final` REMAINS STRICTLY SEALED (`0` peeks)** | **HOLD** |

---

## 6. What Ran vs What Was Skipped

- **Ran:**
  - Gate 1 engine calibration parity refactor (`src/klab/ir/calibration.py`, `fabric_cli.py`, `concordance.py`, `episodes.py`, `cli/main.py` `--waymark-calibration`) and unit tests (`ruff check` / `ruff format --check`, `cargo test` `9/9`, focused `pytest` `44/44`, full non-slow CPU `pytest` `2,398 passed, 30 skipped, 0 failed`).
  - Gate 2 calibrated 3-seed re-evaluation (`dm11 + wm11c`, `sidecar_auto` `T*`) on `v3` live 3-turn episodes (`n = 108` `vj05`), `v3 heldout` (`n = 288`), and `v4 heldout` (`n = 384`), plus full `7/7` exhausted-turn forensics.
  - Workshop documentation updates and declaration/selftest/link validation.
- **Skipped (by rule):**
  - Zero model training or corpus recompilation (`dm11` and `wm11c` checkpoints reused directly; Rung 11c calibrated `T*` dual-pack, 64-XOR, and 128-Dual receipts reused directly).
  - **`v4 final` (`n = 384`) was NOT evaluated (`0` peeks)** because Gate 2 (`0.7407 < 0.78`) did not clear (`5/6` gates passed).
