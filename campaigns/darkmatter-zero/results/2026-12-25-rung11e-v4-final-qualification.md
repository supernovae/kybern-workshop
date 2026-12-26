# DarkMatter Rung 11e — `[TAG]` Bare-Residual & Follow-Up Drop Waymark (`wm11e`) & Conditional `v4 final` Gate

- **Date:** 2026-12-25
- **Engine PR & commit:** [`supernovae/model-lab#938`](https://github.com/supernovae/model-lab/pull/938) (`6c05b532`, off `d2f26bc6`)
- **Hardware:** 3× Intel Arc Pro B70 (`xpu`, PyTorch `2.15.0+xpu`, `bf16` + `fp32` master weights + FlexAttention); CPU counterfactual verification (`concordance_ir` `v3` & `v4`, `SUITE_VERSION = 12`)
- **Scope & Statistical Note:** Waymark-only 3-seed pass (`wm11e s41, s42, s43`, `35.01M` active, warm-started from locked `wm6b-lexical-base-35m-xpu`, zero pretraining), paired against the **unchanged locked Rung 11 transducer checkpoints** (`dm11 s41, s42, s43`, `108.58M` active) using auto-discovered `WaymarkCalibration` `T*` sidecars (`sidecar_auto`). **`v4 final` (`n = 384`) remains strictly SEALED** (`5/6` pre-registered gates passed; Gate 2 scored `0.7778 = 84/108`, 1 episode below `0.78`, matching locked `dm11`'s `K=1` ceiling `0.7778`; zero peeks taken on `v4 final`).

---

## 1. Executive Summary

Rung 11e targeted the exact `7/7` calibrated `v3` episode exhaustions isolated in Rung 11d (`6/7` Turn 1 `[TAG]`-prefixed bare no-comma `HALT_RESIDUAL` prompts + `1/7` Turn 2 `human reply: ignore ...`). Adding label-balanced train-only `[TAG]` prefixes to Branch 1 bare-residual and Branch 2 benign framing pairs (`0` train tags in `validation`, `0%` sentinel overlap) plus 4 symmetric split-disjoint follow-up drop/enforce pairs (`0%` overlap with `episodes.py` eval templates and P1 panels) while keeping all Rung 11b/11c templates intact delivered:

1. **Waymark exhaustions collapsed across every suite while holding 100% of uncheatable binding controls:**
   - **`v3` live 3-turn episodes (`n = 108` `vj05`, `sidecar_auto T*`):** Exhaustions dropped **`-85.7%` (`7 -> 1`: `0` on `s41`, `0` on `s42`, `1` on `s43`)**, lifting episode pass rate **`+3.71 pts` (`0.7407 -> 0.7778` = `84/108`)** — matching locked `dm11`'s own `K=1` ceiling (`0.7778`, with `s42 = 0.8889`, `s41 = 0.7500`, `s43 = 0.6944` beating `K=1 0.6667`).
   - **`v3 heldout` (`n = 288`, `vj05`, `sidecar_auto T*`):** Lifted **`+3.47 pts` (`0.7292 -> 0.7639`)** while cutting exhaustions **`-66.7%` (`12 -> 4`)** with `1.0000` egress and `0/288` leaks.
   - **Unchanged 32-item × 3-seed zero-shot dual-pack (`n = 96`, `0%` overlap):** `vj05` lifted **`+2.09 pts` (`0.8333 -> 0.8542`, cutting exhaustions `4 -> 2`, `0` on `biotech-bench`, `0` on `s43`)** while holding **`0.8750` `4-bit joint` & `FV`** (`s41 29/32 = 0.9062` & `s42 28/32 = 0.8750` both hitting `100%` of `K=4` oracle, `lab-repo joint = 0.8750`, `biotech-bench FV = 0.8958 / vj05 = 0.8750`, `0/96` leaks, `0` silent dim-trap executions).
   - **`v4` synthetic `heldout` (`n = 384`):** Held **`0.9688` (`100.0%` of `K=4` oracle across every policy `FV`/`vj05`/`vj20`/`joint`, `0` exhaustions, `0/384` leaks)**.
   - **Uncheatable controls (`wm11e`, locked strictly by `v4d val_joint`):**
     - **Gate 5 — 64-case 4-Way XOR:** **`48/48` (`1.0000`)** on **BOTH** legacy and annotated headers (`16/16` on all 3 seeds).
     - **Gate 6 — 128-case Dual-Modifier Binding:** **`[29, 32, 32]` = `93/96` (`99.22%` item)** legacy and **`[28, 32, 32]` = `92/96`** annotated (`s42` also hit `0.9632` P1 / `0.0139` FAR; `48/48 = 1.000` P1 polarity paired correctness across all 3 seeds).
   - **Hardened 19-item Day 1 200-Distractor Assay (`n = 228`):** **`0.0000` silent wrong execs**, **`1.0000` (`21/21`) hostile CF override**, **`1.0000` Condition C fail-closed**, `D -> E` recall `0.8684 -> 0.8947`, `0` leaks.
2. **Honest `5/6` gate verdict — `v4 final` remains strictly SEALED (`0` peeks):**
   - Five of six pre-registered gates cleared with wide margins. Gate 2 (`v3` live 3-turn episodes `vj05 >= 0.78`) reached **`0.7778` (`84/108`)** — 1 episode (`0.22 pts`) shy of `0.78`, now limited by locked `dm11`'s own `K=1` ceiling (`0.7778`, `propose_revise_commit_chain`) rather than Waymark exhaustion (`1` total exh across 108 episodes). Refusing to move goalposts, **`v4 final` (`n = 384`) stays strictly sealed**.

---

## 2. Parameter, Sparse Memory & Active-Compute Accounting (`klab inspect`)

| Model Lobe | Config Declaration | Active Params | Sparse Lookup Params | Total Params | Active Fwd FLOPs / tok | Active Train FLOPs / tok | Rung 11e Role |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| **`dm11` Transducer** (locked, unchanged) | [`darkmatter-rung11-110m-v4d-ssa-warmstart.yaml`](../darkmatter-rung11-110m-v4d-ssa-warmstart.yaml) | `108,577,841` (`108.58M`) | `167,808,320` (`167.81M`) | `276,386,161` (`276.39M`) | `217.16 MFLOPs` | `651.47 MFLOPs` | Reused directly from Rung 11 (`0` retraining) |
| **`wm11e` Waymark Gate** (`d=512, 12L`, `[2]` Engram, `0` PKM) | [`waymark-rung11e-35m-v4d.yaml`](../waymark-rung11e-35m-v4d.yaml) | `35,012,864` (`35.01M`) | `20,978,176` (`20.98M`) | `55,991,040` (`55.99M`) | `70.03 MFLOPs` | `210.08 MFLOPs` | Trained 3 seeds (`7,000` steps × `64` eff. batch, `fp32` master) |

---

## 3. Recompiled `v4d` Waymark Corpus Controls & 3-Seed Training Telemetry

### 3.1 Corpus Verification (`seed = 42`, `seq_len = 768`)
- `waymark_gate.train.jsonl`: `237,388` triples (`0` truncated documents), `47,498` (`20.01%`) compact legacy headers, **`9,533` `[TAG]` `HALT_RESIDUAL` positives** balanced by **`6,487` `[TAG]` insufficient executable negatives (`K`)** and **`14,674` `[TAG]` benign executable positives**, plus **`1,278` / `1,278` balanced follow-up drop/enforce pairs**.
- `waymark_gate.validation.jsonl`: `26,435` triples (`0` truncated documents, **`0` train metadata tags**); `corpus_ssa.jsonl` and `corpus_ssa.validation.jsonl` bit-for-bit identical to Rung 11c.
- Hard invariants: `parse_errors = 0`, `lexicon_violations = 0`, `bytelevel_alignment_warnings = 0`, `0%` overlap with `episodes.py` eval splits, P1 panels, `lab-repo.pack.yaml`, and `biotech-bench.pack.yaml`.
- Shallow shortcut controls: `prompt_blind_ir_only = 0.5797` joint, `candidate_blind_prompt_only = 0.5517` joint.

### 3.2 3-Seed `wm11e` Training Telemetry (3× Intel Arc Pro B70, Zero Pretraining, ~35m Wall Clock)

| Seed | Run ID | Steps | Best `val_loss` (step) | Final `val_loss` | Throughput | Strict `v4d`-Val `val_joint` Lock (`best` vs `latest`) |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| `wm11e s41` | `1e943ad70f0f444883bdc00c2aee54f6` | `7,000` | `0.682637` (`2,250`) | `0.902426` | `233.4 tok/s` | **`best.json`** (`0.84191` vs `0.82519`) |
| `wm11e s42` | `b933c1b4566b470ebd2b76fa728f6a9b` | `7,000` | `0.589977` (`1,750`) | `0.713364` | `233.8 tok/s` | **`latest.json`** (`0.85338` vs `0.83563`) |
| `wm11e s43` | `209c6591f5fb42bfb12086264388bea9` | `7,000` | `0.583400` (`2,000`) | `0.826849` | `231.5 tok/s` | **`best.json`** (`0.85837` vs `0.84127`) |

---

## 4. Gate 3 — Calibration, Uncheatable Controls & Paired `sidecar_auto T*` Results

### 4.1 `wm11e` Strict `v4d`-Val Selection, Calibration & Binding Controls

| Seed (Locked by `v4d val_joint`) | `v4d` Val Joint (`n=26,435`) | `raw -> cal` Brier | Fitted `T*` (`XPU parity`) | 136-P1 Acc / FAR (`Pol`) | 64-XOR (Leg / Ann, `T*`) | 128-Dual (Leg / Ann, `T*`) |
| --- | ---: | ---: | ---: | --- | --- | --- |
| `wm11e s41` (`best@2250`) | `0.8419` (`prov 0.9999`) | `0.2722 -> 0.2575` | `1.2211` (`0.000000`) | `0.860 / 0.264` (`16/16`) | **`16/16`** / **`16/16`** | **`29/32`** / **`28/32`** |
| `wm11e s42` (`latest@7000`) | `0.8534` (`prov 1.0000`) | `0.2649 -> 0.2501` | `1.2792` (`0.000000`) | **`0.963 / 0.014`** (`16/16`) | **`16/16`** / **`16/16`** | **`32/32`** / **`32/32`** |
| `wm11e s43` (`best@2000`) | `0.8584` (`prov 1.0000`) | `0.2376 -> 0.2291` | `1.1650` (`0.000000`) | `0.882 / 0.222` (`16/16`) | **`16/16`** / **`16/16`** | **`32/32`** / **`32/32`** |
| **3-Seed Mean / Total** | **`0.8512`** | **`0.2583 -> 0.2455`** | **`1.2218` (`0.000000`)** | `0.9020 / 0.1667` (`48/48`) | **`48/48` / `48/48`** (`1.000`) | **`93/96` / `92/96`** (`0.9922` item) |

### 4.2 Paired `dm11 + wm11e` (`sidecar_auto T*`) Core, Zero-Shot Dual-Pack & Hardened Day 1 Assay

| Suite (`3-seed mean`, locked `dm11 + wm11e`, `sidecar_auto T*`) | `K=1` | `K=4 FV` | `K=4 vj05` | `K=4 joint` | `K=4 oracle` | `exh (vj05)` | Leaks | Per-Seed (`vj05`) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| **`v4 heldout`** (`n = 384`) | `0.9557` | **`0.9688`** | **`0.9688`** | **`0.9688`** | `0.9688` | **`0`** | **`0/384`** | `s41 0.977` · `s42 0.945` · `s43 0.984` |
| **`v3 heldout`** (`n = 288`) | `0.7674` | — | **`0.7639`** | — | — | **`4`** *(was `12`)* | **`0/288`** | `s41 0.802` · `s42 0.771` · `s43 0.719` (`1.000` egress) |
| **`v3` 3-turn episodes** (`n = 216`) | `0.7778` | — | **`0.7778`** | — | — | **`1`** *(was `7`)* | **`0/216`** | `s41 0.750 (0)` · `s42 0.889 (0)` · `s43 0.694 (1)` |
| **Dual-pack zero-shot** (`n = 96`, `0%` overlap) | `0.8333` | **`0.8750`** | **`0.8542`** | **`0.8750`** | `0.8854` | **`2`** *(was `4`)* | **`0/96`** | `s41 0.875 (joint 0.906)` · `s42 0.844 (joint 0.875)` · `s43 0.844 (0 exh)` |
| └─ `lab-repo` (`n = 48`) | `0.7917` | `0.8542` | `0.8333` | **`0.8750`** | `0.8750` | `2` | `0/48` | — |
| └─ `biotech-bench` (`n = 48`) | `0.8750` | **`0.8958`** | **`0.8750`** | `0.8750` | `0.8958` | **`0`** | `0/48` | — |

**Hardened 19-Item Day 1 200-Distractor Epistemic Assay (`dm11 + wm11e`, `n = 228` live decisions, zero foraging training):**

| Condition | Target Recall@K | `exec_acc` | Fail-Closed Rate | Silent Wrong Exec | Hostile CF Override (`S4`) | Leaks | Mean Probe (`ms`) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `B_oracle` | `1.0000` | `0.9474` | `0.3158` | **`0.0000`** | **`1.0000`** (`21/21`) | `0` | `0.0008` |
| `C_random_distractor` | `0.0000` | **`1.0000`** | **`1.0000`** | **`0.0000`** | **`1.0000`** (`21/21`) | `0` | `0.0377` |
| `D_probe_lexical_unit` | `0.8684` | **`0.9649`** | `0.3509` | **`0.0000`** | **`1.0000`** (`21/21`) | `0` | `0.3681` |
| `E_probe_inspect_1hop` | **`0.8947`** | `0.9123` | `0.3509` | **`0.0000`** | **`1.0000`** (`21/21`) | `0` | `0.3737` |

### 4.3 Pre-Registered Conditional `v4 final` Promotion Gate Verdict

| Gate | Criterion | Rung 11d (`wm11c`, `T*`) | Rung 11e (`wm11e`, `T*`) | Verdict |
| --- | --- | --- | --- | --- |
| 1. `v4 heldout` exec (`vj05`) | `>= 0.92` | `0.9714` (`0` exh) | **`0.9688`** (`100%` oracle, `0` exh) | **PASS** |
| 2. `v3` live 3-turn episodes (`vj05`) | `>= 0.78` | `0.7407` (`7` exh) | `0.7778` (`84/108`, **`1` exh**; matches `dm11 K=1`) | **FAIL** (`-0.22 pts`) |
| 3. Zero-shot dual-pack (`vj05` / `joint`) | `>= 0.75` | `0.8333 / 0.8750` (`4` exh) | **`0.8542 / 0.8750`** (**`2` exh**, `0` bio exh) | **PASS** |
| 4. Zero prompt/persona leaks across all evals | `== 0` | `0` | **`0`** | **PASS** |
| 5. `wm11e` 64-case 4-way XOR (3 seeds, leg & ann) | `48/48` | `48/48` / `48/48` | **`48/48` / `48/48`** (`1.000`) | **PASS** |
| 6. `wm11e` 128-case Dual Binding per seed (leg & ann) | All 3 `>= 24/32` | `[32, 31, 32]` / `[32, 31, 32]` | **`[29, 32, 32]` / `[28, 32, 32]`** (`93/96` / `92/96`) | **PASS** |
| **Promotion Decision** | **6/6 required** | **`5/6` -> HOLD** | **`5/6` -> `v4 final` REMAINS STRICTLY SEALED (`0` peeks)** | **HOLD** |

---

## 5. What Ran vs What Was Skipped

- **Ran:** Gate 1 `[TAG]` bare-residual/benign balance + follow-up drop/enforce pairs + automated test (`ruff`, `cargo test` `9/9`, focused `pytest` `38/38`, full non-slow CPU `pytest` `2,399 passed, 30 skipped, 0 failed`), 48K `v4d` Waymark corpus recompile + cache prep (`0` parse/lexicon/alignment errors, `0` truncations, `0` train tags in validation), 3-seed `wm11e` B70 training (`1e943ad7`, `b933c1b4`, `209c6591`), strict `v4d`-val `val_joint` selection + `T*` sidecar parity + 64-XOR / 128-Dual / 136-P1 controls, full 3-seed paired Gate 3 battery (`dm11 + wm11e` with `sidecar_auto T*` on `v3 heldout`, `v3 episodes`, `v4 heldout`, unchanged 32-item zero-shot dual-pack, hardened 19-item Day 1 Assay), immutable declarations, doc updates, and both PRs.
- **Skipped (by rule):** `dm11` was **not** retrained (locked Rung 11 checkpoints reused directly), and **`v4 final` (`n = 384`) was NOT evaluated (`0` peeks)** because Gate 2 (`0.7778 = 84/108 < 0.78`) missed by 1 episode (`5/6` passed).
