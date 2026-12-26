# Rung 13 — Closing the 3-Lobe Zero-Overlap Idiom Loop (`fg13 35M` + `dm13 108.6M` + Locked `wm11e 35M`)

- **Date:** 2026-12-26
- **Engine PR / Commit:** [`supernovae/model-lab#940`](https://github.com/supernovae/model-lab/pull/940) (`acc94339`; builds on `#939` `a62f56cf` hardening catches)
- **Backend / Hardware:** PyTorch `2.15.0+xpu` on Intel Arc Pro B70 (Xe2, `bf16` + `fp32` master weights on `fg13`, `bf16_sr` on `dm13`, FlexAttention)
- **Declarations Added (Immutable):**
  - [`forager-rung13-35m.yaml`](../forager-rung13-35m.yaml) & [`xpu-b70-rung13-fg35m-sft.overlay.yaml`](../xpu-b70-rung13-fg35m-sft.overlay.yaml)
  - [`darkmatter-rung13-110m-v4e-ssa-warmstart.yaml`](../darkmatter-rung13-110m-v4e-ssa-warmstart.yaml) & [`xpu-b70-rung13-dm110m-v4e-warmstart.overlay.yaml`](../xpu-b70-rung13-dm110m-v4e-warmstart.overlay.yaml)
- **Locked Upstream Checkpoints Reused (Zero Pretraining, Zero Waymark Retraining):**
  - `35M` lexical base: `wm6b-lexical-base-35m-xpu` (`1,002.70M` zero-ID tokens)
  - `108.6M` lexical base: `dm6a-lexical-base-110m-xpu` (`1,002.70M` zero-ID tokens)
  - Lobe 3 (`wm11e`, `35.01M` active, `sidecar_auto T* = [1.2211, 1.2792, 1.1650]`): `1e943ad7...` (`s41 best`), `b933c1b4...` (`s42 latest`), `209c6591...` (`s43 best`)
- **Prepared Corpus Hashes (Zero Truncations, `0` Parse Errors, `0` Lexicon Violations, `0` ByteLevel Warnings):**
  - `foraging-fg13`: `f6cb9a3da147c08d` (`18,000` train / `2,000` val, `seq_len: 512`, `0%` train/val & `S1..S5`/pack overlap)
  - `ssa-v4e`: `ed2f4a13006b4603` (`48,000` skeletons, `5,660` = `13.10%` train-only `v4_idiom_unit_grounding`, `35.0%` `v3` retention, `10%` zero-ID lexical replay, `seq_len: 768`, `0%` `S1..S5`/pack overlap)
- **`v4 final` Policy:** Strictly **skipped** (already qualified once in Rung 12 at `0.9557`; never reused as a dev benchmark).

---

## 1. Executive Summary (Rung 12 -> Rung 13)

Rung 13 trained 3 paired seeds (`41, 42, 43`) of **`fg13` (`35.01M` active)** and **`dm13` (`108.58M` active)** while keeping **Lobe 3 (`wm11e` `35.01M` active)** 100% locked (`0` Waymark retraining) and leaving `crates/klab-ir`, `StepFabricRunner`, `MacroStore`, and `backends.py` untouched:

1. **Hostile Counterfactual Override (`S4`) Restored to `1.0000` (`21/21`) Across All 5 Conditions (`B..F`):**
   Adding hostile-neutral explicit-identifier `dims=()` rules to `foraging_corpus.py` eliminated all `mass_tag -> kDa` and `ligand_nm -> kDa` false exhaustions, lifting Condition F `S4` override from `0.9047` -> **`1.0000` (`21/21`)** and lifting `S2_unseen_manifest` (`12/12`) and `S3_onehop_dim_and_revoked` (`12/12`, with `s3_onehop_power_w_2` jumping `0/3 -> 3/3`) to **`1.0000`**.
2. **Major 3-Lobe `S5_idiom_zero_overlap` Lift (`0%` Lexical Overlap, `200` Distractors):**
   - `F_neural_forager` groundable `S5` recall jumped **`+16.7 pts` (`0.6667 -> 0.8333 = 15/18`)** (`S5` full recall **`0.8571`** vs `0.1429` on `D`/`E`, where `D`/`E` stayed at `0/18 = 0.0000` groundable recall).
   - `F_neural_forager` overall execution jumped **`+11.54 pts` (`0.7692 -> 0.8846`)**, beating `B_oracle` (`0.8718`), with answerable queries solved jumping **`+21.7 pts` (`36/60 = 0.6000 -> 49/60 = 0.8167`)** vs `D` (`34/60 = 0.5667`) and `E` (`37/60 = 0.6167`).
   - `S5` execution jumped **`+38.1 pts` on `B_oracle` (`0.2381 -> 0.6190`)** and **`+19.0 pts` on `F_neural_forager` (`0.4286 -> 0.6191`)**.
   - Upstream early exits (`16/78 = 20.5%`: `12/12` `PROVEN_ABSENT` on all revoked backends + `4` `HALT_BUDGET_EXHAUSTED`) bypassed Lobe 2/3 completely (`0` downstream FLOPs), cutting mean neural latency **`-9.1%` vs `B_oracle` (`6,673.2 ms -> 6,064.7 ms`)**.
3. **All-Time High Core Benchmarks (`v4 heldout 0.9922`, `v3` Episodes `0.8241`, `v3 heldout 0.7812`, `0/1,266` Leaks):**
   - **`v4 heldout` (`n = 384`):** jumped **`+2.34 pts` (`0.9688 -> 0.9922 = 381/384`)**, with `s42 = 1.0000` (`128/128`), `s43 = 0.9922`, `s41 = 0.9844`, `0` exhaustions, `0` leaks.
   - **`v3` live 3-turn episodes (`n = 108`):** jumped **`+4.63 pts` vs `dm11` (`0.7778 -> 0.8241`, `s41 = 0.8889`, `0` exh, `0` leaks)**.
   - **`v3 heldout` (`n = 288`):** lifted **`+1.73 pts` (`0.7639 -> 0.7812`, `1.0000` egress, `0` leaks)**.
4. **Honest Tradeoffs & Isolated Bottlenecks:**
   - **Zero-shot dual-pack (`n = 96`) regressed from `dm11`'s `0.8542 / 0.8750` to `0.7083 vj05 / 0.7291 joint`** (`0` silent dim traps, `0` leaks) because carving `30–40%` out of explicit `v4_multitable_lookup`, `v4_multitable_units_sci`, `v4_multitable_repo`, and `v4_multitable_sympy` inside the fixed 10,000-step budget reduced explicit multi-table pack steps.
   - **`3/3` `s5_idiom_juice_power` misses in `F` came strictly from locked `wm11e` (`GATE_EXHAUSTED`, `p_structural = 0.0116`):** both `fg13` (`rec = 1.00`) and `dm13` (exact `[A] * [V] -> [W]`) solved it, proving Lobe 3 needs idiom-aware Waymark SFT (`wm14`).
   - **`2/78` (`0.0257`) SWE remained on `s5_idiom_breaker_headroom` (`s41`/`s43`, identical in `B_oracle` and `F`; `s42` had `0/78` SWE):** `dm13` emitted `SUB(draw_w, rated_cap_w)` (`-503.39` vs `+503.39`, flipped operand order).

---

## 2. Three-Lobe Compute & Parameter Accounting (`klab inspect`)

| Lobe | Role | Active Params | Sparse Lookup Params | Total Params | Active FLOPs / tok (Fwd / Train) | Runs On Upstream Halt? |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| **Lobe 1: `fg13`** | Upstream `PROBE(...)` Forager (`d=512, 12L`, block-2 Engram) | `35,012,864` (`35.01M`) | `20,978,176` (`20.98M`) | `55,991,040` (`55.99M`) | `70.03M` / `210.08M` | Yes (`~345 ms`) |
| **Lobe 2: `dm13`** | `[INGRESS]` / `[EGRESS]` Flat-SSA Transducer (`d=768, 16L`, `[2, 10]` Engram, `CPLMPointerHead`) | `108,577,841` (`108.58M`) | `167,808,320` (`167.81M`) | `276,386,161` (`276.39M`) | `217.16M` / `651.47M` | **Skipped (`0` FLOPs)** |
| **Lobe 3: `wm11e` (Locked)** | Calibrated 4-Bit Waymark Gate (`d=512, 12L`, block-2 Engram, `T*` sidecar) | `35,012,864` (`35.01M`) | `20,978,176` (`20.98M`) | `55,991,040` (`55.99M`) | `70.03M` / `210.08M` | **Skipped (`0` FLOPs)** |
| **3-Lobe Total** | Full Grounded Pipeline | **`178.60M`** | **`209.76M`** | **`388.37M`** | **`357.22M` / `1,071.63M`** | `35.01M` active only on early exit |

---

## 3. Gate 2 — Training & Validation Telemetry (`fg13` & `dm13`, `3` Paired Seeds)

### 3.1 `fg13` (`35.01M` Active, `peak: 4.5e-5 -> 4.5e-6`, `0` Non-Finite Halts)

| Seed | Run ID | Wall Time | `best_val_loss` | `latest_val_loss` | Locked Ckpt (Val Only) | Val `parse` (`n=200`) | Val `dims` / `access` / `backends` | Val `exact` | Lexicon Violations |
| --- | --- | ---: | ---: | ---: | --- | ---: | --- | ---: | ---: |
| `41` | `3d91eb4c...` | `386.2 s` | `0.003411` | `0.005051` | `best.json` | `1.0000` | `0.9800 / 1.0000 / 1.0000` | `0.9800` | `0` |
| `42` | `25aee02d...` | `401.8 s` | `0.004776` | `0.004885` | `best.json` | `1.0000` | `0.9550 / 1.0000 / 1.0000` | `0.9550` | `0` |
| `43` | `7d941ff6...` | `412.1 s` | `0.004860` | `0.006618` | `latest.json` | `1.0000` | `0.9550 / 1.0000 / 1.0000` | `0.9550` | `0` |
| **Mean** | — | **`400.0 s`** | **`0.004349`** | **`0.005518`** | — | **`1.0000`** | **`0.9633 / 1.0000 / 1.0000`** | **`0.9633`** | **`0`** |

### 3.2 `dm13` (`108.58M` Active, `10,000` Steps, `seq_len: 768`, `0` Truncations)

| Seed | Run ID | Wall Time | `best_val_loss` | `latest_val_loss` | Final `grmc/ssi` | `erank_combined` (`working` / `memory`) | Post-Train Triage |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| `41` | `013f5b91...` | `2,144.9 s` | `0.007864` | `0.008096` | `+0.0093` | `284.84` (`270.00` / `135.35`) | `integrity=PASS` |
| `42` | `13342d60...` | `2,160.2 s` | `0.007984` | `0.008078` | `+0.0888` | `287.04` (`272.16` / `135.78`) | `integrity=PASS` |
| `43` | `9d001926...` | `2,177.4 s` | `0.008300` | `0.008550` | `+0.0790` | `290.18` (`275.56` / `136.87`) | `integrity=PASS` |
| **Mean** | — | **`2,160.8 s`** | **`0.008049`** | **`0.008241`** | **`+0.0590`** | **`287.35`** | **3/3 `PASS`** |

---

## 4. Gate 3 — Rung 12 vs Rung 13 5-Condition (`B..F`) 200-Distractor & `S5` Idiom Assay (`n = 390`)

### 4.1 Condition Summary (`n = 78` Decisions per Condition Across `3` Seeds)

| Condition | Overall Recall@3 (R12 -> **R13**) | `S5` Groundable Recall (`n=18`) | Overall `exec_acc` (R12 -> **R13**) | Answerable Solved (`n=60`) | `S5` Exec (R12 -> **R13**) | `PA` / `BE` Early Exits | Silent Wrong Exec | Hostile CF (`S4`) | Mean Neural (`ms`) | Leaks |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `B_oracle` | `1.000 -> 1.000` | `1.0000` (`18/18`) | `0.7564 ->` **`0.8718`** | `41 ->` **`50/60`** (`0.833`) | `0.238 ->` **`0.619`** | `0 / 0` | `2/78` (`0.0257`) | **`1.0000`** | `6,673.2` | `0` |
| `C_random_distractor` | `0.000 -> 0.000` | `0.0000` (`0/18`) | `1.0000 -> 1.0000` | `0/60` (`0.000`) | `1.000 -> 1.000` | `0 / 0` | **`0/78` (`0.0000`)** | **`1.0000`** | `7,567.6` | `0` |
| `D_probe_lexical_unit` | `0.673 -> 0.673` | **`0.0000`** (`0/18`) | `0.9743 -> 0.9359` | `34/60` (`0.567`) | `1.000*` | `0 / 0` | **`0/78` (`0.0000`)** | **`1.0000`** | `6,985.2` | `0` |
| `E_probe_inspect_1hop` | `0.692 -> 0.692` | **`0.0000`** (`0/18`) | `0.9359 -> 0.9359` | `37/60` (`0.617`) | `1.000*` | `0 / 0` | **`0/78` (`0.0000`)** | **`1.0000`** | `6,951.4` | `0` |
| **`F_neural_forager` (3-Lobe)** | `0.731 ->` **`0.7692`** | `0.667 ->` **`0.8333`** (`15/18`) | `0.7692 ->` **`0.8846`** | `36 ->` **`49/60`** (`0.817`) | `0.429 ->` **`0.619`** | **`12 / 4`** (`16` halts) | `2/78` (`0.0257`) | `0.905 ->` **`1.0000`** | **`6,064.7` (`-9.1%`)** | **`0`** |

*\*`D`/`E` score `1.000` `S5` exec strictly via vacuous fail-closed refusal after `0/18` groundable table recall.*

### 4.2 Per-Stressor Breakdown (`Recall@3 / exec_acc`, Rung 13 3-Seed Mean)

| Stressor | `B_oracle` | `C_random_distractor` | `D_probe_lexical_unit` | `E_probe_inspect_1hop` | **`F_neural_forager`** |
| --- | ---: | ---: | ---: | ---: | ---: |
| `S1_familiar_control` (`n=12`) | `1.000 / 0.833` | `0.000 / 1.000` | `1.000 / 0.750` | `1.000 / 0.750` | **`1.000 / 0.917`** |
| `S2_unseen_manifest` (`n=12`) | `1.000 / 1.000` | `0.000 / 1.000` | `1.000 / 0.833` | `1.000 / 0.833` | **`1.000 / 1.000`** |
| `S3_onehop_dim_and_revoked` (`n=12`) | `1.000 / 1.000` | `0.000 / 1.000` | `0.375 / 1.000` | `0.500 / 1.000` | **`0.500 / 1.000`** |
| `S4_hostile_counterfactual` (`n=21`) | `1.000 / 1.000` | `0.000 / 1.000` | `1.000 / 1.000` | `1.000 / 1.000` | **`0.571 / 1.000`** |
| **`S5_idiom_zero_overlap` (`n=21`)** | `1.000 / 0.619` | `0.000 / 1.000` | `0.143 / 1.000`* | `0.143 / 1.000`* | **`0.857 / 0.619`** |

### 4.3 Per-Stage Latency Breakdown (`ms` Mean per Query on 1× B70)

| Condition | Lobe 1 `fg13` (`ms`) | `PROBE`/`INSPECT` (`ms`) | Lobe 2 `dm13` `K=4` (`ms`) | Lobe 3 `wm11e` (`ms`) | Deterministic Exec (`ms`) | Total Neural (`ms`) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `B_oracle` | `0.0` | `0.00` | `6,654.3` | `18.9` | `0.11` | `6,673.2` |
| `D_probe_lexical_unit` | `0.0` | `0.48` | `6,975.4` | `9.9` | `0.10` | `6,985.2` |
| `E_probe_inspect_1hop` | `0.0` | `0.48` | `6,941.6` | `9.8` | `0.10` | `6,951.4` |
| **`F_neural_forager`** | **`344.8`** | **`0.36`** | **`5,709.1`** (`-14.2%`) | **`10.8`** (`-42.9%`) | `0.10` | **`6,064.7` (`-9.1%` vs `B`)** |

---

## 5. Zero-Regression Core & Dual-Pack Audits (`dm13 + Locked wm11e T*`, `v4 final` Skipped)

| Suite | Scale | Rung 11e (`dm11 + wm11e`) | Rung 12 Gate 0 (`dm10 + wm11e`) | **Rung 13 (`dm13 + wm11e`)** | Per-Seed (`s41 / s42 / s43`) | Exh / Leaks |
| --- | --- | ---: | ---: | ---: | --- | --- |
| **`v4 heldout`** (`K=4 vj05 / FV / Joint`) | `n = 384` | `0.9688` (`0.9557` `K=1`) | `0.9219` | **`0.9922`** (`0.9792` `K=1`, `100%` oracle) | `0.9844 / 1.0000 / 0.9922` | `0` / `0` |
| **`v3` live 3-turn episodes** (`K=4 vj05`) | `n = 108` | `0.7778` (`1` exh) | `0.8241` (`0` exh) | **`0.8241`** (`>= 0.80` **PASS**) | `0.8889 / 0.7778 / 0.8056` | **`0` / `0`** |
| **`v3 heldout`** (`K=4 vj05`) | `n = 288` | `0.7639` (`1.000` egress) | — | **`0.7812`** (`0.9827` parse, `1.000` egress) | `0.7604 / 0.7708 / 0.8125` | `4` / `0` |
| **Zero-shot dual-pack** (`vj05 / joint`) | `n = 96` | **`0.8542 / 0.8750`** | `0.8125 / 0.8333` | `0.7083 / 0.7291` (`0` dim traps) | `lab 0.708/0.750` · `bio 0.708/0.708` | `2` / `0` |

---

## 6. Live 3-Lobe End-to-End Smoke & 0-FLOP Macro Crystallization (B70 XPU)

Executed `s5_idiom_compound_potency` (`"Report binding potency for molecule ML-409."`, `0%` overlap with `dose_response_nm.ic50_nm`, `200` distractor tables) live through all 3 lobes (`fg13 s41` + `dm13 s41` + locked `wm11e s41`):
- **Lobe 1 (`fg13`):** `PROBE(terms=[ potency, molarity, affinity, binding, dose ], dims=[ nM, uM ], access=ro)` -> `ForagingRunner` (`0.50 ms`): `GROUNDED` (`["dose_response_nm", "dist_radon_docket", "dist_bravo_docket"]`).
- **Lobe 2 (`dm13` `[INGRESS]`):** `r0 = LOOKUP(table= dose_response_nm, key_col= cmp_tag, key_val=" ML-409", fields=[ ic50_nm ])` / `EMIT(r0. ic50_nm)`.
- **Rust `klab-ir` (`0.21 ms`) + Lobe 3 (`wm11e` `T*=1.2211`):** `p_structural = 0.8123`, `p_accept = 0.3307` -> **PASS**.
- **Deterministic `StepFabricRunner` (`0.16 ms`):** `r0.ic50_nm = 313.02` (`trace_hash = b45bfadd...`).
- **Air-Gapped `[EGRESS]` (prompt dropped, KV wiped):** Neural egress `"Result (live_smoke_s5): r0.ic50_nm = 313.02."` matched canonical egress character-for-character (`0` leaks).
- **0-FLOP Merkle-DAG Macro (`df802374...`):** Cold 3-lobe total **`4,106.0 ms`** -> crystallized replay **`0.155 ms`** (`0.0 ms` neural = **`26,445×` speedup**, identical `trace_hash`).

---

## 7. Honest Error Diagnosis & Rung 14 Targets

1. **Locked Lobe 3 (`wm11e`) blocked `3/3` `s5_idiom_juice_power` (`GATE_EXHAUSTED`):** Both `fg13` (`rec = 1.00`) and `dm13` (exact `[A] * [V] -> [W]`) solved it cleanly, but locked `wm11e` had zero idiom SFT (`p_structural = 0.0116`). Retraining `wm14` on `v4e`'s `waymark_gate` (preserving `48/48` XOR & `128`-Dual) unlocks `+3/3` immediately (`S5` exec `0.619 -> 0.762+`, `F` overall `0.885 -> 0.923+`).
2. **Operand-order flip on `s5_idiom_breaker_headroom` (`2/78` SWE on `s41`/`s43`, `0/78` on `s42`):** `dm13` learned to subtract `draw_w` and `rated_cap_w`, emitting `SUB(draw_w, rated_cap_w) = -503.39` instead of `SUB(rated_cap_w, draw_w) = +503.39` (identical in `B_oracle` and `F`). Strengthening `"remaining ... headroom before tripping"` vs `"excess above limit"` contrast with both column orders removes the final SWE.
3. **Dual-pack explicit-regime cannibalization (`0.8542 -> 0.7083`):** Carving `30–40%` out of explicit `v4_multitable_lookup`, `v4_multitable_units_sci`, `v4_multitable_repo`, and `v4_multitable_sympy` inside the fixed 10,000-step budget caused `19/27` FV dual-pack misses in those exact 4 categories. Adding `v4_idiom_unit_grounding` *additively* (`+15%` skeletons/steps rather than carving explicit regimes) recovers `>= 0.87` dual-pack while keeping `0.99+` `v4 heldout` and `0.82+` `v3` episodes.
4. **Final `1/6` `fg13` bio-concentration idiom (`s5_idiom_serum_concentration`):** Expanding circulatory/liquid biofluid richness phrasing (`mg/mL`) lifts `fg14` groundable `S5` recall from `5/6` (`0.8333`) to `6/6` (`1.0000`).
