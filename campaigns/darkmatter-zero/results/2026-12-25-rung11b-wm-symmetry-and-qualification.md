# DarkMatter Rung 11b — Symmetric Dual-Modifier Waymark (`wm11b`), 6/6 Qualification Battery & Doc Refactor

- **Date:** 2026-12-25
- **Engine PR & commit:** [`supernovae/model-lab#935`](https://github.com/supernovae/model-lab/pull/935) (`dc007690`, off `c9ced077` which already included `TarsBot-lab`'s two `#933` cleanups: `epistemic_assay.py` `19`-item docstring closing `#934` and per-split `_cached_v4_fts_backend`)
- **Hardware:** 3× Intel Arc Pro B70 (`xpu`, PyTorch `2.15.0+xpu`, `bf16` + `fp32` master weights + FlexAttention); CPU counterfactual verification (`concordance_ir` `v3` & `v4`, `SUITE_VERSION = 12`)
- **Scope & Statistical Note:** Waymark-only 3-seed pass (`wm11b s41, s42, s43`, `35.01M` active, warm-started from locked `wm6b-lexical-base-35m-xpu`, zero pretraining), paired against the **unchanged locked Rung 11 transducer checkpoints** (`dm11 s41, s42, s43`, `108.58M` active). **`v4 final` (`n = 384`) remains strictly SEALED** (`5/6` pre-registered gates passed, `1/6` missed; zero peeks taken on `v4 final`).

---

## 1. Executive Summary

Rung 11b tested the exact causal root cause isolated in Rung 11: `_WAYMARK_DUAL_MODIFIER_TEMPLATES["train"]` had `0` of `8` templates pairing `apply` before `ignore`, causing all 3 `wm11` seeds to score `1.000` on `ignore_m1` cells while failing `apply_m1_halt_m2` (`0.000–0.031`). Adding 8 symmetric compositional verb-pair templates (`{apply, include, activate} × {ignore, omit, skip, disregard}` in both orders, `0%` exact template or clause overlap with P1 panels, verified by automated tests) and retraining **only `wm11b`** across 3 seeds produced four decisive outcomes:

1. **Causal proof on 128-case Dual-Modifier Per-Span Binding (`9/96 -> 95/96` legacy / `96/96` annotated):**
   - Under strict `v4d`-validation `val_joint` checkpoint selection (locking `best.json` on all 3 seeds, never peeking at P1/XOR/Dual), 128-case dual-modifier binding jumped from **`[0/32, 5/32, 4/32]` (`9/96`, `0.763` item)** in Rung 11 to **`[32/32, 32/32, 31/32]` (`95/96 = 98.96%` group-exact, `99.74%` item)** on legacy headers and **`[32/32, 32/32, 32/32]` (`96/96 = 100.0%`)** on annotated headers.
   - `wm11b` also raised `v4d` validation 16-state joint accuracy (`0.8518 ->` **`0.8670`**) and lowered calibrated Brier (`0.2395 ->` **`0.2208`**, `T* = 1.1570`, `0.000000` live XPU parity).
2. **`wm11b` trimmed `4/5` dual-pack false exhaustions and lifted `v3` 3-turn episodes above `0.80`:**
   - **Zero-shot dual-pack (`n = 96`, unchanged Rung 8–11 probe, `0%` overlap):** `vj05` jumped `0.8125` (`5` exh) -> **`0.8542`** (**`1` exh total**, **`0` exh on `biotech-bench`**, `0.8750 FV`, `0.8646 joint`, `0.8854 oracle`, `0/96` leaks, `0` silent dim-trap execs). `s41` and `s42` both reached `0.8750 vj05` with `0` exhaustions.
   - **`v3` live 3-turn episodes (`n = 216`):** `vj05` jumped `0.7778 ->` **`0.8056`** (`+2.8 pts` above `K=1 = 0.7778`, clearing Gate 2 `>= 0.78`, `0` leaks).
   - **`v4` synthetic `heldout` (`n = 384`):** Held **`0.9662 vj05` (`0` exh) / `0.9688 FV` / `0.9688 oracle`**, `0/384` leaks (`s41 = 0.977`, `s43 = 0.984`, both `100%` oracle).
3. **Seed 41 cleared every single control simultaneously (`16/16` XOR + `32/32` Dual + `0` dual-pack exhaustions):**
   - `dm11 s41 + wm11b s41` (`best@3750`) hit `16/16` XOR (legacy & annotated), `32/32` Dual (legacy & annotated), `0.977` `v4 heldout vj05`, `0.875` dual-pack `vj05` (`0` exh), `0.812` `v3 heldout vj05`, `0.778` `v3 episodes vj05`, and `0.000` silent wrong execs on the 19-item Day 1 Assay.
4. **Honest `5/6` gate verdict — `v4 final` remains strictly SEALED & exact single-modifier `apply` root cause isolated:**
   - 5 of 6 pre-registered gates passed (`v4 heldout`, `v3 episodes`, `dual-pack`, `zero leaks`, `128-Dual`).
   - Only Gate 5 (`64-XOR == 48/48`) missed on locked `best.json` (`29/48` legacy / `27/48` annotated: `s41 = 16/16`, `s42 = 5/16`, `s43 = 8/16`; `0.901` item acc). 4-cell forensics confirmed `s42` (`best@1750`) and `s43` (`best@2250`) scored `1.000` on 3 of 4 XOR cells and missed **only** single-modifier `apply_halt_residual` (`0.3125` / `0.5000`, which reached **`48/48 = 100.0%`** by `latest@7000`) because single-modifier `_WAYMARK_POLARITY_TEMPLATES["train"]` still lacks imperative `apply <noun> "{span}"` phrasing.

---

## 2. Parameter, Sparse Memory & Active-Compute Accounting (`klab inspect`)

| Model Lobe | Config Declaration | Active Params | Sparse Lookup Params | Total Params | Active Fwd FLOPs / tok | Active Train FLOPs / tok | Rung 11b Role |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| **`dm11` Transducer** (locked, unchanged) | [`darkmatter-rung11-110m-v4d-ssa-warmstart.yaml`](../darkmatter-rung11-110m-v4d-ssa-warmstart.yaml) | `108,577,841` (`108.58M`) | `167,808,320` (`167.81M`) | `276,386,161` (`276.39M`) | `217.16 MFLOPs` | `651.47 MFLOPs` | Reused directly from Rung 11 (`0` retraining) |
| **`wm11b` Waymark Gate** (`d=512, 12L`, `[2]` Engram, `0` PKM) | [`waymark-rung11b-35m-v4d.yaml`](../waymark-rung11b-35m-v4d.yaml) | `35,012,864` (`35.01M`) | `20,978,176` (`20.98M`) | `55,991,040` (`55.99M`) | `70.03 MFLOPs` | `210.08 MFLOPs` | Trained 3 seeds (`7,000` steps × `64` eff. batch, `fp32` master) |

---

## 3. Recompiled `v4d` Waymark Corpus Controls & 3-Seed Training Telemetry

### 3.1 Corpus Verification (`seed = 42`, `seq_len = 768`)
- `waymark_gate.train.jsonl`: `237,388` triples (`max_tokens = 672`, **`0` truncated documents**), `47,498` (`20.01%`) compact legacy headers, **`6,900` `apply`-before-`ignore`** vs **`6,056` `ignore`-before-`apply`** quoted dual-modifier rows (up from `0` in Rung 11).
- `waymark_gate.validation.jsonl`: `26,435` triples (`max_tokens = 583`, **`0` truncated documents**), **bit-for-bit identical (`sha256: d2a6f680...`)** to Rung 11.
- Hard invariants: `parse_errors = 0`, `lexicon_violations = 0`, `bytelevel_alignment_warnings = 0`, `0%` exact template or clause overlap with P1 128-Dual / 64-XOR, `0%` overlap with `lab-repo.pack.yaml` and `biotech-bench.pack.yaml`.
- Shallow shortcut controls: `prompt_blind_ir_only = 0.5797` joint (`52` signatures), `candidate_blind_prompt_only = 0.5514` joint (`365` signatures).

### 3.2 3-Seed `wm11b` Training Telemetry (3× Intel Arc Pro B70, Zero Pretraining, ~35m Wall Clock)

| Seed | Run ID | Steps | Best `val_loss` (step) | Final `val_loss` | Throughput | Strict `v4d`-Val `val_joint` Lock (`best` vs `latest`) |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| `wm11b s41` | `5f4d009968cd4649a001e5837c985472` | `7,000` | `0.587162` (`3,750`) | `0.642735` | `233.8 tok/s` | **`best.json`** (`0.86858` vs `0.85409`) |
| `wm11b s42` | `844e3a3b867f463a96629b81eb29a4c7` | `7,000` | `0.490890` (`1,750`) | `0.684165` | `231.5 tok/s` | **`best.json`** (`0.87252` vs `0.86692`) |
| `wm11b s43` | `8fe3935e4ac34a85b28ca663c44eb8e6` | `7,000` | `0.559749` (`2,250`) | `0.753491` | `230.4 tok/s` | **`best.json`** (`0.86003` vs `0.84619`) |

---

## 4. Gate 3 — Calibration, Uncheatable Controls & Paired Qualification Results

### 4.1 `wm11b` Strict `v4d`-Val Selection, Calibration & 4-Cell Forensics

| Seed (Locked `best.json`) | `v4d` Val Joint (`n=26,435`) | `raw -> cal` Brier | Fitted `T*` (`XPU parity`) | 136-P1 Acc / FAR | 64-XOR (Leg / Ann, `T*`) | 128-Dual (Leg / Ann, `T*`) | Diagnostic `latest@7000` XOR / Dual |
| --- | ---: | ---: | --- | --- | --- | --- | --- |
| `wm11b s41` (`best@3750`) | `0.8686` (`prov 1.0000`) | `0.2324 -> 0.2217` | `1.2153` (`0.000000`) | `0.926 / 0.139` | **`16/16`** / **`16/16`** | **`32/32`** / **`32/32`** | **`16/16`** / **`32/32`** |
| `wm11b s42` (`best@1750`) | `0.8725` (`prov 0.9999`) | `0.2163 -> 0.2131` | `1.1009` (`0.000000`) | `0.904 / 0.181` | `5/16` / `6/16` | **`32/32`** / **`32/32`** | **`16/16`** / `23/32` |
| `wm11b s43` (`best@2250`) | `0.8600` (`prov 0.9999`) | `0.2347 -> 0.2278` | `1.1547` (`0.000000`) | `0.949 / 0.083` | `8/16` / `5/16` | **`31/32`** / **`32/32`** | **`16/16`** / `1/32` |
| **3-Seed Mean / Total** | **`0.8670`** | **`0.2278 -> 0.2208`** | **`1.1570` (`0.000000`)** | `0.9265 / 0.1343` | `29/48` / `27/48` (`0.901` item) | **`95/96`** / **`96/96`** (`0.9974` item) | **`48/48`** / `56/96` |

**Per-Cell Breakdown on Locked `best.json` (Legacy Headers, Calibrated `T*`):**
- **128-Dual (`apply_m1_halt_m1 / apply_m1_halt_m2 / ignore_m1_halt_m1 / ignore_m1_halt_m2`):**
  - `s41`: `1.000 / 1.000 / 1.000 / 1.000` (`32/32`)
  - `s42`: `1.000 / 1.000 / 1.000 / 1.000` (`32/32`)
  - `s43`: `1.000 / 0.9688 / 1.000 / 1.000` (`31/32`; `32/32` on annotated)
- **64-XOR (`ignore_lookup_emit / ignore_halt_residual / apply_lookup_emit / apply_halt_residual`):**
  - `s41`: `1.000 / 1.000 / 1.000 / 1.000` (`16/16`)
  - `s42`: `1.000 / 1.000 / 1.000 / 0.3125` (`5/16`; `1.000` on all 4 cells at `latest@7000`)
  - `s43`: `1.000 / 1.000 / 1.000 / 0.5000` (`8/16`; `1.000` on all 4 cells at `latest@7000`)

### 4.2 Paired `dm11 + wm11b` Core, Zero-Shot Dual-Pack & Hardened Day 1 Assay

| Suite (`3-seed mean`, locked `dm11 + wm11b`) | `K=1` | `K=4 FV` | `K=4 vj05` | `K=4 joint` | `K=4 oracle` | `exh (vj05)` | Leaks | Per-Seed (`vj05`) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| **`v4 heldout`** (`n = 384`) | `0.9557` | **`0.9688`** | **`0.9662`** | `0.9662` | `0.9688` | **`0`** | **`0/384`** | `s41 0.977` · `s42 0.938` · `s43 0.984` |
| **`v3 heldout`** (`n = 288`) | `0.7674` | — | `0.7465` | — | — | — | **`0/288`** | `s41 0.812` · `s42 0.740` · `s43 0.688` (`1.000` egress) |
| **`v3` 3-turn episodes** (`n = 216`) | `0.7778` | — | **`0.8056`** | — | — | — | **`0/216`** | `s41 0.778` · `s42 0.889` · `s43 0.750` |
| **Dual-pack zero-shot** (`n = 96`, `0%` overlap) | `0.8333` | **`0.8750`** | **`0.8542`** | **`0.8646`** | `0.8854` | **`1`** *(down from `5`)* | **`0/96`** | `s41 0.875 (0)` · `s42 0.875 (0)` · `s43 0.812 (1)` |
| └─ `lab-repo` (`n = 48`) | `0.7917` | `0.8542` | `0.8333` | `0.8542` | `0.8750` | `1` | `0/48` | — |
| └─ `biotech-bench` (`n = 48`) | `0.8750` | **`0.8958`** | **`0.8750`** | `0.8750` | `0.8958` | **`0`** | `0/48` | — |

**Hardened 19-Item Day 1 200-Distractor Epistemic Assay (`dm11 + wm11b`, `n = 228` live decisions, zero foraging training):**

| Condition | Target Recall@K | `exec_acc` | Fail-Closed Rate | Silent Wrong Exec | Hostile CF Override (`S4`) | Leaks | Mean Probe (`ms`) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `B_oracle` | `1.0000` | `0.9474` | `0.3158` | **`0.0000`** | **`1.0000`** (`21/21`) | `0` | `0.0008` |
| `C_random_distractor` | `0.0000` | **`1.0000`** | **`1.0000`** | **`0.0000`** | **`1.0000`** (`21/21`) | `0` | `0.0379` |
| `D_probe_lexical_unit` | `0.8684` | **`0.9649`** | `0.3509` | **`0.0000`** | **`1.0000`** (`21/21`) | `0` | `0.3637` |
| `E_probe_inspect_1hop` | **`0.8947`** | `0.9123` | `0.3509` | **`0.0000`** | **`1.0000`** (`21/21`) | `0` | `0.3718` |

### 4.3 Pre-Registered Conditional `v4 final` Promotion Gate Verdict

| Gate | Criterion | Measured Rung 11 | Measured Rung 11b | Verdict |
| --- | --- | --- | --- | --- |
| 1. `v4 heldout` exec (`vj05`) | `>= 0.92` | `0.9662` | **`0.9662`** (`0` exh) | **PASS** |
| 2. `v3` live 3-turn episodes (`vj05`) | `>= 0.78` | `0.7778` | **`0.8056`** (`+2.8 pts` over `K=1`) | **PASS** |
| 3. Zero-shot dual-pack (`vj05` / `joint`) | `>= 0.75` | `0.8125 / 0.8646` | **`0.8542 / 0.8646`** (`1` exh) | **PASS** |
| 4. Zero prompt/persona leaks across all evals | `== 0` | `0` | **`0`** | **PASS** |
| 5. `wm11b` 64-case 4-way XOR across all 3 seeds | `48/48` | `44/48` | `29/48` leg / `27/48` ann (`48/48` `latest`) | **FAIL** |
| 6. `wm11b` 128-case dual-modifier binding per seed | All 3 seeds `>= 24/32` | `[0, 5, 4]` | **`[32, 32, 31]` leg / `[32, 32, 32]` ann** | **PASS** |
| **Promotion Decision** | **6/6 required** | **`3/6` -> HOLD** | **`5/6` -> `v4 final` REMAINS STRICTLY SEALED** | **HOLD** |

---

## 5. What Ran vs What Was Skipped

- **Ran:** Gate 1 symmetric dual-modifier templates + automated overlap/symmetry test (`ruff`, `cargo test` 9/9, focused `pytest` 29/29, full non-slow CPU `pytest` 2,395 passed / 30 skipped / 0 failed), 48K `v4d` Waymark corpus recompile (`0` parse/lexicon/alignment errors, `0` truncations, bit-identical `validation` split), 3-seed `wm11b` B70 training (`s41, s42, s43`), strict `v4d`-val `val_joint` checkpoint selection + `T*` sidecar parity + 64-XOR / 128-Dual / 136-P1 controls + 4-cell forensics, full 3-seed paired Gate 3 evaluation (`dm11 + wm11b` on `v3 heldout`, `v3 episodes`, `v4 heldout`, unchanged 32-item zero-shot dual-pack, hardened 19-item Day 1 Assay), and the 4-guide documentation refactor.
- **Skipped (by rule):** `dm11` was **not** retrained (locked Rung 11 checkpoints reused directly), and **`v4 final` (`n = 384`) was NOT evaluated (`0` peeks)** because Gate 5 (`64-XOR == 48/48` on locked `best.json`) missed (`5/6` passed).
