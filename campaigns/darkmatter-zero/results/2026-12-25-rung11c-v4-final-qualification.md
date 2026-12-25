# DarkMatter Rung 11c — Imperative Polarity Waymark (`wm11c`), `48/48` XOR + `95/96` Dual Binding & Conditional `v4 final` Gate

- **Date:** 2026-12-25
- **Engine PR & commit:** [`supernovae/model-lab#936`](https://github.com/supernovae/model-lab/pull/936) (`e1640c86`, off `c87dc047`)
- **Hardware:** 3× Intel Arc Pro B70 (`xpu`, PyTorch `2.15.0+xpu`, `bf16` + `fp32` master weights + FlexAttention); CPU counterfactual verification (`concordance_ir` `v3` & `v4`, `SUITE_VERSION = 12`)
- **Scope & Statistical Note:** Waymark-only 3-seed pass (`wm11c s41, s42, s43`, `35.01M` active, warm-started from locked `wm6b-lexical-base-35m-xpu`, zero pretraining), paired against the **unchanged locked Rung 11 transducer checkpoints** (`dm11 s41, s42, s43`, `108.58M` active). **`v4 final` (`n = 384`) remains strictly SEALED** (`5/6` pre-registered gates passed, `1/6` missed; zero peeks taken on `v4 final`).

---

## 1. Executive Summary

Rung 11c closed the exact Gate 5 root cause isolated in Rung 11b: single-modifier `_WAYMARK_POLARITY_TEMPLATES["train"]` had `0` imperative `ignore`/`apply` templates, leaving `s42` and `s43` below `16/16` on `apply_halt_residual` at early `best.json`. Adding 6 balanced imperative `(ignore/omit, apply/activate)` pairs (`0%` exact template or modifier-clause overlap with P1 panels, verified by automated tests) and retraining **only `wm11c`** across 3 seeds delivered:

1. **Both uncheatable Waymark binding gates cleared on BOTH legacy & annotated headers:**
   - **Gate 5 — 64-case 4-Way Crossed Polarity XOR:** Jumped from `29/48` legacy / `27/48` annotated (`wm11b`) to **`48/48` (`1.0000` group-exact, `1.0000` item acc)** on **BOTH** legacy and annotated headers (`16/16` on every seed `s41`, `s42`, `s43`, including `s43` at early `best@1500`!).
   - **Gate 6 — 128-case Dual-Modifier Per-Span Binding:** Held **`[32/32, 31/32, 32/32]` = `95/96` (`98.96%` group-exact, `99.74%` item acc)** on **BOTH** legacy and annotated headers (`0` header-format shift across all 192 items × 3 seeds).
2. **`v4 heldout` hit `100.0%` of `K=4` oracle across every policy (`0` exhaustions, `0` leaks) & dual-pack 4-bit joint reached a new high (`0.8750`):**
   - **`v4` synthetic `heldout` (`n = 384`):** **`0.9688`** across `FV`, `vj05`, `vj20`, `4-bit joint`, and `oracle` (`0` exhaustions, `0/384` leaks; 7 of 8 slices `>= 0.9792`).
   - **Unchanged 32-item × 3-seed zero-shot dual-pack (`n = 96`, `0%` overlap):** **`0.8750` 4-bit joint & `FV`** (`0.8333 vj05`, `0.8854 oracle`, `0/96` leaks, `0` silent dim-trap execs): **`lab-repo` 4-bit joint reached `0.8750` (`100%` oracle)**, **`s41` 4-bit joint hit `29/32 = 0.9062` (`100%` oracle)**, and **`biotech-bench` held `0.8958 FV / 0.8750 vj05` with `0` exhaustions**.
   - **Hardened 19-item Day 1 200-Distractor Assay (`n = 228`):** **`0.0000` silent wrong execs**, **`1.0000` (`21/21`) hostile CF override**, **`1.0000` Condition C fail-closed**, `D -> E` recall `0.8684 -> 0.8947`.
3. **Honest `5/6` gate verdict — `v4 final` remains strictly SEALED (`0` peeks):**
   - Five of six pre-registered gates passed (`v4 heldout`, `dual-pack`, `zero leaks`, `64-XOR = 48/48`, `128-Dual = 95/96`).
   - Gate 2 (`v3` live 3-turn episodes `vj05 >= 0.78`) scored **`0.7407`** (`s41 = 0.694`, `s42 = 0.833`, `s43 = 0.694`, vs `K=1 = 0.7778`) due to **`7` false exhaustions across `108` episodes** (`3` on `s41`, `2` on `s42`, `2` on `s43`; `0` in Rung 11b) under `evaluate_multiturn_episodes`'s uncalibrated `T = 1.0` scoring (whereas `klab fabric` and `epistemic_assay.py` apply the fitted `WaymarkCalibration` `T*` sidecar). Refusing to move goalposts mid-run, **`v4 final` (`n = 384`) remains strictly sealed**.

---

## 2. Parameter, Sparse Memory & Active-Compute Accounting (`klab inspect`)

| Model Lobe | Config Declaration | Active Params | Sparse Lookup Params | Total Params | Active Fwd FLOPs / tok | Active Train FLOPs / tok | Rung 11c Role |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| **`dm11` Transducer** (locked, unchanged) | [`darkmatter-rung11-110m-v4d-ssa-warmstart.yaml`](../darkmatter-rung11-110m-v4d-ssa-warmstart.yaml) | `108,577,841` (`108.58M`) | `167,808,320` (`167.81M`) | `276,386,161` (`276.39M`) | `217.16 MFLOPs` | `651.47 MFLOPs` | Reused directly from Rung 11 (`0` retraining) |
| **`wm11c` Waymark Gate** (`d=512, 12L`, `[2]` Engram, `0` PKM) | [`waymark-rung11c-35m-v4d.yaml`](../waymark-rung11c-35m-v4d.yaml) | `35,012,864` (`35.01M`) | `20,978,176` (`20.98M`) | `55,991,040` (`55.99M`) | `70.03 MFLOPs` | `210.08 MFLOPs` | Trained 3 seeds (`7,000` steps × `64` eff. batch, `fp32` master) |

---

## 3. Recompiled `v4d` Waymark Corpus Controls & 3-Seed Training Telemetry

### 3.1 Corpus Verification (`seed = 42`, `seq_len = 768`)
- `waymark_gate.train.jsonl`: `238,075` triples (`max_tokens = 672`, **`0` truncated documents**), `47,475` (`19.94%`) compact legacy headers, **`1,910` single-modifier imperative `ignore` / `1,936` imperative `apply`**, **`7,493` `apply`-before-`ignore` / `6,661` `ignore`-before-`apply`** dual-modifier rows.
- `waymark_gate.validation.jsonl`: `26,719` triples (`max_tokens = 593`, **`0` truncated documents**); `corpus_ssa.train.jsonl` and `corpus_ssa.validation.jsonl` bit-for-bit identical to Rung 11b.
- Hard invariants: `parse_errors = 0`, `lexicon_violations = 0`, `bytelevel_alignment_warnings = 0`, `0%` overlap with P1 64-XOR / 128-Dual / 136-P1 and `0%` overlap with `lab-repo.pack.yaml` and `biotech-bench.pack.yaml`.
- Shallow shortcut controls: `prompt_blind_ir_only = 0.5800` joint (`52` signatures), `candidate_blind_prompt_only = 0.5497` joint (`367` signatures).

### 3.2 3-Seed `wm11c` Training Telemetry (3× Intel Arc Pro B70, Zero Pretraining, ~35m Wall Clock)

| Seed | Run ID | Steps | Best `val_loss` (step) | Final `val_loss` | Throughput | Strict `v4d`-Val `val_joint` Lock (`best` vs `latest`) |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| `wm11c s41` | `f068ecf179194fdb912cf8141213aa85` | `7,000` | `0.526553` (`1,250`) | `0.753379` | `232.0 tok/s` | **`latest.json`** (`0.84258` vs `0.83386`) |
| `wm11c s42` | `095e0c43b72041c58e4f1f3e07ea60e5` | `7,000` | `0.552002` (`4,250`) | `0.681208` | `233.4 tok/s` | **`best.json`** (`0.86205` vs `0.84558`) |
| `wm11c s43` | `ca8e28a7ebbd49299085776b4bcc7929` | `7,000` | `0.577634` (`1,500`) | `1.000544` | `236.0 tok/s` | **`best.json`** (`0.85029` vs `0.79999`) |

---

## 4. Gate 3 — Calibration, Uncheatable Controls & Paired Qualification Results

### 4.1 `wm11c` Strict `v4d`-Val Selection, Calibration & Binding Controls

| Seed (Locked by `v4d val_joint`) | `v4d` Val Joint (`n=26,719`) | `raw -> cal` Brier | Fitted `T*` (`XPU parity`) | 136-P1 Acc / FAR | 64-XOR (Leg / Ann, `T*`) | 128-Dual (Leg / Ann, `T*`) |
| --- | ---: | ---: | --- | --- | --- | --- |
| `wm11c s41` (`latest@7000`) | `0.8426` (`prov 1.0000`) | `0.2851 -> 0.2677` | `1.2910` (`0.000000`) | `0.956 / 0.083` | **`16/16`** / **`16/16`** | **`32/32`** / **`32/32`** |
| `wm11c s42` (`best@4250`) | `0.8621` (`prov 1.0000`) | `0.2389 -> 0.2277` | `1.1980` (`0.000000`) | `0.941 / 0.097` | **`16/16`** / **`16/16`** | **`31/32`** / **`31/32`** |
| `wm11c s43` (`best@1500`) | `0.8503` (`prov 0.9997`) | `0.2501 -> 0.2410` | `1.1585` (`0.000000`) | `0.853 / 0.278` | **`16/16`** / **`16/16`** | **`32/32`** / **`32/32`** |
| **3-Seed Mean / Total** | **`0.8516`** | **`0.2580 -> 0.2454`** | **`1.2158` (`0.000000`)** | `0.9167 / 0.1528` | **`48/48` / `48/48`** (`1.000` item) | **`95/96` / `95/96`** (`0.9974` item) |

### 4.2 Paired `dm11 + wm11c` Core, Zero-Shot Dual-Pack & Hardened Day 1 Assay

| Suite (`3-seed mean`, locked `dm11 + wm11c`) | `K=1` | `K=4 FV` | `K=4 vj05` | `K=4 joint` | `K=4 oracle` | `exh (vj05)` | Leaks | Per-Seed (`vj05`) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| **`v4 heldout`** (`n = 384`) | `0.9557` | **`0.9688`** | **`0.9688`** | **`0.9688`** | `0.9688` | **`0`** | **`0/384`** | `s41 0.977` · `s42 0.945` · `s43 0.984` |
| **`v3 heldout`** (`n = 288`) | `0.7674` | — | `0.7257` | — | — | `12` | **`0/288`** | `s41 0.740` · `s42 0.771` · `s43 0.667` (`1.000` egress) |
| **`v3` 3-turn episodes** (`n = 216`) | `0.7778` | — | `0.7407` | — | — | `7` | **`0/216`** | `s41 0.694 (3)` · `s42 0.833 (2)` · `s43 0.694 (2)` |
| **Dual-pack zero-shot** (`n = 96`, `0%` overlap) | `0.8333` | **`0.8750`** | `0.8333` | **`0.8750`** | `0.8854` | `4` | **`0/96`** | `s41 0.875 (joint 0.906)` · `s42 0.812` · `s43 0.812` |
| └─ `lab-repo` (`n = 48`) | `0.7917` | `0.8542` | `0.7917` | **`0.8750`** | `0.8750` | `4` | `0/48` | — |
| └─ `biotech-bench` (`n = 48`) | `0.8750` | **`0.8958`** | **`0.8750`** | `0.8750` | `0.8958` | **`0`** | `0/48` | — |

**Hardened 19-Item Day 1 200-Distractor Epistemic Assay (`dm11 + wm11c`, `n = 228` live decisions, zero foraging training):**

| Condition | Target Recall@K | `exec_acc` | Fail-Closed Rate | Silent Wrong Exec | Hostile CF Override (`S4`) | Leaks | Mean Probe (`ms`) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `B_oracle` | `1.0000` | `0.9474` | `0.3158` | **`0.0000`** | **`1.0000`** (`21/21`) | `0` | `0.0007` |
| `C_random_distractor` | `0.0000` | **`1.0000`** | **`1.0000`** | **`0.0000`** | **`1.0000`** (`21/21`) | `0` | `0.0380` |
| `D_probe_lexical_unit` | `0.8684` | **`0.9649`** | `0.3509` | **`0.0000`** | **`1.0000`** (`21/21`) | `0` | `0.3647` |
| `E_probe_inspect_1hop` | **`0.8947`** | `0.9123` | `0.3509` | **`0.0000`** | **`1.0000`** (`21/21`) | `0` | `0.3697` |

### 4.3 Pre-Registered Conditional `v4 final` Promotion Gate Verdict

| Gate | Criterion | Rung 11b | Rung 11c | Verdict |
| --- | --- | --- | --- | --- |
| 1. `v4 heldout` exec (`vj05`) | `>= 0.92` | `0.9662` | **`0.9688`** (`100%` oracle, `0` exh) | **PASS** |
| 2. `v3` live 3-turn episodes (`vj05`) | `>= 0.78` | `0.8056` | `0.7407` (`7` uncalibrated `T=1.0` exh) | **FAIL** |
| 3. Zero-shot dual-pack (`vj05` / `joint`) | `>= 0.75` | `0.8542 / 0.8646` | **`0.8333 / 0.8750`** (`0` bio exh) | **PASS** |
| 4. Zero prompt/persona leaks across all evals | `== 0` | `0` | **`0`** | **PASS** |
| 5. `wm11c` 64-case 4-way XOR (3 seeds, leg & ann) | `48/48` | `29/48` / `27/48` | **`48/48` / `48/48`** (`1.000`) | **PASS** |
| 6. `wm11c` 128-case Dual Binding per seed (leg & ann) | All 3 `>= 24/32` | `[32, 32, 31]` / `[32, 32, 32]` | **`[32, 31, 32]` / `[32, 31, 32]`** | **PASS** |
| **Promotion Decision** | **6/6 required** | **`5/6` -> HOLD** | **`5/6` -> `v4 final` REMAINS STRICTLY SEALED** | **HOLD** |

---

## 5. What Ran vs What Was Skipped

- **Ran:** Gate 1 imperative polarity templates + automated overlap/symmetry test (`ruff`, `cargo test` 9/9, focused `pytest` 30/30, full non-slow CPU `pytest` 2,396 passed / 30 skipped / 0 failed), 48K `v4d` Waymark corpus recompile + cache prep (`0` parse/lexicon/alignment errors, `0` truncations), 3-seed `wm11c` B70 training (`f068ecf1`, `095e0c43`, `ca8e28a7`), strict `v4d`-val `val_joint` selection + `T*` sidecar parity + 64-XOR / 128-Dual / 136-P1 controls, full 3-seed paired Gate 3 battery (`dm11 + wm11c` on `v3 heldout`, `v3 episodes`, `v4 heldout`, unchanged 32-item zero-shot dual-pack, hardened 19-item Day 1 Assay), immutable declarations, doc updates, and both PRs.
- **Skipped (by rule):** `dm11` was **not** retrained (locked Rung 11 checkpoints reused directly), and **`v4 final` (`n = 384`) was NOT evaluated (`0` peeks)** because Gate 2 (`v3` 3-turn episodes `vj05 = 0.7407 < 0.78`) missed (`5/6` passed).
