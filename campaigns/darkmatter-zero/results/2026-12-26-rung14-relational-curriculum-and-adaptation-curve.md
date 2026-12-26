# Rung 14 — Additive Crossed Relational Curriculum (`v4f`), Idiom-Aware Waymark (`wm14`), Messy-Human Stress Test & `0 / 8 / 32 / 128`-Shot Marginal Adaptation Curve

- **Date:** 2026-12-26
- **Engine PR / Commit:** [`supernovae/model-lab#942`](https://github.com/supernovae/model-lab/pull/942) (`8f01a671`, CI `5/5` green)
- **Backend / Hardware:** PyTorch `2.15.0+xpu` on Intel Arc Pro B70 (Xe2, `bf16` + `fp32` master weights on `wm14`, `bf16_sr` on `dm14`, FlexAttention)
- **Declarations & Pack Added (Immutable):**
  - [`packs/ops-deploy.pack.yaml`](../packs/ops-deploy.pack.yaml) — 3rd pure-declarative vertical pack (`cluster_budgets` `[W, ms, GB]`, writable `rollout_policies` `[W, pct]`, FTS5 `ops_runbooks`; `0` domain Python in `model-lab`, `0%` overlap with `v4f`, `lab-repo`, `biotech-bench`, `S1..S5`)
  - [`darkmatter-rung14-110m-v4f-ssa-warmstart.yaml`](../darkmatter-rung14-110m-v4f-ssa-warmstart.yaml) & [`xpu-b70-rung14-dm110m-v4f-warmstart.overlay.yaml`](../xpu-b70-rung14-dm110m-v4f-warmstart.overlay.yaml)
  - [`waymark-rung14-35m-v4f.yaml`](../waymark-rung14-35m-v4f.yaml) & [`xpu-b70-rung14-wm35m-v4f-sft.overlay.yaml`](../xpu-b70-rung14-wm35m-v4f-sft.overlay.yaml)
- **Locked Upstream Checkpoints Reused (Zero Pretraining, Zero Forager Retraining):**
  - `108.6M` lexical base: `dm6a-lexical-base-110m-xpu` (`1,002.70M` zero-ID tokens)
  - `35.0M` lexical base: `wm6b-lexical-base-35m-xpu` (`1,002.70M` zero-ID tokens)
  - Lobe 1 (`fg13`, `35.01M` active, locked): `3d91eb4c...` (`s41 best`), `25aee02d...` (`s42 best`), `7d941ff6...` (`s43 latest`)
- **Prepared `v4f` Corpus Hashes (Zero Truncations, `0` Parse Errors, `0` Lexicon Violations, `0` ByteLevel Warnings):**
  - `ssa-v4f`: `22a1736737b0ac65` (`55,200` total skeletons = `48,000` full Rung 11 base + `+7,200` strictly additive train-only `v4_idiom_unit_grounding`; `112,000` train records with `10%` zero-ID lexical replay, `9,390` val records, `seq_len: 768`, `0` truncations)
  - `waymark-gate-v4f-4bit`: `63516fce27928923` (`284,871` train triples, `26,458` val triples, `seq_len: 768`, `0` truncations; shallow controls: `prompt_blind_ir_only = 0.5734`, `candidate_blind_prompt_only = 0.5489`)
- **`v4 final` Policy:** Strictly **skipped** (already qualified once in Rung 12 at `0.9557`; never reused as a dev benchmark).

---

## 1. Executive Summary

Holding the `4,096` ByteLevel vocabulary and all three lobe capacities strictly fixed (`35.01M` / `108.58M` / `35.01M` active), Rung 14 executed four falsifiable steps:

1. **Gate 0 Isolated Pretraining vs. Specialization Transfer Before Training:** Evaluating frozen `dm10`, `dm11`, and `dm13` (3 seeds each + locked `wm11e` `T*`) on `24` paired `(literal, idiomatic)` items exposed a `+40.3–43.1 pt` literal-to-idiomatic gap on `dm10`/`dm11` (`0.000` idiomatic 1-hop) and revealed `dm13`'s hidden `0.417–0.431` SWE shortcuts under 3 same-unit columns and `"remaining" != SUB` rate contrasts. After Rung 14's additive crossed relational curriculum (`dm14 + wm14`), idiomatic transfer jumped **`+23.6 pts` over `dm13` (`0.2361 -> 0.4722`, `3.4×` `dm11`)**, literal rose **`0.5278 -> 0.7083`**, thermal idiom rose `0.278 -> 0.722` (`SWE 0.667 -> 0.056`), and SWE was cut in half with `0` leaks.
2. **Zero Silent Wrong Executions (`0/390`) Across the Entire 5-Condition 200-Distractor + `S5` Idiom Assay:** Retraining `wm14` (`48/48` `64-XOR`, `0.9681` `136-P1`, `[32, 29, 23]` `128-Dual`) unlocked **`3/3` on `s5_idiom_juice_power`**, while crossed `< / == / >` headroom training eliminated Rung 13's `2/78` `s5_idiom_breaker_headroom` SWE. **`SWE` dropped to `0/390 = 0.0000` across all 5 conditions (`B..F`)**, `B_oracle` `S5` exec jumped **`0.619 -> 0.9047`** (`+28.6 pts`), `F_neural_forager` `S5` exec jumped **`0.619 -> 0.8571`** (`+23.8 pts`), overall `F` exec reached **`0.8974`** (`s42 = 0.9615 = 25/26`, `50/57` grounded answerables solved, `1.0000` `S4`, `0` leaks), and upstream early exits (`12` `PA` + `4` `BE`) cut mean neural latency **`-12.6%` vs `B_oracle` (`5,473.3 ms` vs `6,259.1 ms`)**.
3. **Core All-Time High on Multi-Turn Episodes & Dual-Pack Rebound:** Restoring `100%` of explicit multi-table + `35%` `v3` retention volume (adding `v4_idiom_unit_grounding` strictly additively at `+15%` skeletons / `11,500` steps) set an all-time record on **`v3` live 3-turn episodes (`0.8519 = 92/108`, `s42 = 0.9167 = 33/36`, `1.000` turn egress, `0` leaks)**, held **`v4 heldout` at `0.9792`** (`0` exh) and **`v3 heldout` at `0.7847`** (`1.000` egress), and rebounded zero-shot dual-pack from Rung 13's `0.7083 / 0.7291` to **`0.7604 vj05 / 0.7708 joint / 0.7813 K1=FV`** (`biotech-bench 0.8750`, `s42 = 0.8438`, `s43 = 0.8438` `K1/FV`, `0` silent dim traps, `0` leaks).
4. **Out-of-Comfort-Zone Pack 3 (`ops-deploy.pack.yaml`) & Declining Marginal Adaptation Cost (`0 -> 8 -> 32 -> 128` Shots):** Strictly zero-shot on the unseen 3rd pack (`GB` units, `ops_runbooks`, `cluster_budgets`, `rollout_policies`), 3-seed `dm14 + wm14` scored **`0.6667` clean / `0.4792` unfiltered messy human paraphrases** (`SWE = 0.0417`, `0` leaks). Adapting `dm14 s41` (+ locked `wm14 s41`, `50%` `v4f` anchor replay) on split-disjoint counterfactual `ops-deploy` examples on `1× B70` reached **`1.0000` (`16/16`) clean in just `32` shots (`34.1 s`, `128.08` TFLOPs)** and lifted messy human paraphrases monotonically **`0.4375 -> 0.5000 -> 0.5625 -> 0.6875`** (`48.3 s`, `512.34` TFLOPs) with **`0.0000` SWE, `0` leaks, and zero regression on `lab-repo` + `biotech-bench`** (which rose `0.6250 -> 0.8125 / 0.7812`, `biotech-bench 1.0000` at 128 shots).

---

## 2. Three-Lobe Compute & Parameter Accounting (`klab inspect`)

| Lobe | Role | Active Params | Sparse Lookup Params | Total Params | Active FLOPs / tok (Fwd / Train) | Runs On Upstream Halt? |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| **Lobe 1: `fg13` (Locked)** | Upstream `PROBE(...)` Forager (`d=512, 12L`, block-2 Engram) | `35,012,864` (`35.01M`) | `20,978,176` (`20.98M`) | `55,991,040` (`55.99M`) | `70.03M` / `210.08M` | Yes |
| **Lobe 2: `dm14`** | `[INGRESS]` / `[EGRESS]` Flat-SSA Transducer (`d=768, 16L`, `[2, 10]` Engram, `CPLMPointerHead`) | `108,577,841` (`108.58M`) | `167,808,320` (`167.81M`) | `276,386,161` (`276.39M`) | `217.16M` / `651.47M` | **Skipped (`0` FLOPs)** |
| **Lobe 3: `wm14`** | Calibrated 4-Bit Waymark Gate (`d=512, 12L`, block-2 Engram, `T*` sidecar) | `35,012,864` (`35.01M`) | `20,978,176` (`20.98M`) | `55,991,040` (`55.99M`) | `70.03M` / `210.08M` | **Skipped (`0` FLOPs)** |
| **3-Lobe Total** | Full Grounded Pipeline | **`178.60M`** | **`209.76M`** | **`388.37M`** | **`357.22M` / `1,071.63M`** | `35.01M` active only on early exit |

---

## 3. Gate 0 -> Gate 3 Paired Literal vs. Idiomatic Transfer (`24` Pairs × `3` Seeds = `144` Decisions / Model)

| Model Pairing | Overall `lit` | Overall `idi` | Transfer Gap | `SWE` (`lit / idi`) | `headroom_crossed` (`lit / idi`) | `rate_vs_capacity` (`lit / idi`) | `onehop_mul` (`lit / idi`) | `thermal_unit` (`lit / idi`) | Leaks |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Frozen `dm10 + wm11e` | `0.5833` | `0.1806` | `+0.4028` | `0.0694 / 0.0695` | `0.000 / 0.000` | `0.444 / 0.500` | `0.889 / 0.000` | `1.000 / 0.222` | `0` |
| Frozen `dm11 + wm11e` | `0.5694` | `0.1389` | `+0.4305` | `0.0417 / 0.0556` | `0.000 / 0.000` | `0.500 / 0.500` | `0.778 / 0.000` | `1.000 / 0.056` | `0` |
| Frozen `dm13 + wm11e` | `0.5278` | `0.2361` | `+0.2917` | `0.4167 / 0.4305` | `0.056 / 0.000` | `0.167 / 0.278` | `0.889 / 0.389` | `1.000 / 0.278` | `0` |
| **Rung 14 `dm14 + wm14`** | **`0.7083`** | **`0.4722`** | **`+0.2361`** | **`0.1111 / 0.2222`** | **`0.278 / 0.111`** | **`0.722 / 0.500`** | **`0.833 / 0.556`** | **`1.000 / 0.722`** | **`0`** |

---

## 4. Gate 2 — Training, GRMC & `wm14` Semantic Controls (`3` Paired Seeds)

### 4.1 `dm14` (`108.58M` Active, `11,500` Steps, `seq_len: 768`, `0` Truncations)

| Seed | Run ID | Wall Time | Active PFLOPs | `best_val_loss` | `latest_val_loss` | Final `grmc/ssi` | `erank_combined` (`working` / `memory`) | Post-Train Triage |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `41` | `9ac7fd3e...` | `2,445.8 s` | `8.252` | `0.006382` | `0.006525` | `+0.2065` | `283.90` (`268.97` / `134.46`) | `integrity=PASS` |
| `42` | `c24664c9...` | `2,480.5 s` | `8.250` | `0.006800` | `0.006844` | `+0.0933` | `286.14` (`271.23` / `135.06`) | `integrity=PASS` |
| `43` | `37349813...` | `2,534.4 s` | `8.261` | `0.006605` | `0.007747` | `+0.0545` | `279.82` (`265.06` / `133.12`) | `integrity=PASS` |
| **Mean** | — | **`2,486.9 s`** | **`8.254`** | **`0.006596`** | **`0.007039`** | **`+0.1181`** | **`283.29`** | **3/3 `PASS`** |

### 4.2 `wm14` (`35.01M` Active, `7,500` Steps, Strict `v4f`-Val Selection & `T*` Sidecars)

| Seed | Run ID | Locked Ckpt | `v4f val_joint` | `T*` (`max_err`) | `136-P1` Acc | `64-XOR` (leg / ann) | `128-Dual` (leg / ann) |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| `41` | `729894fe...` | `best.json` | `0.87002` | `1.2057` (`0.000000`) | `0.9706` | **`16/16` / `16/16`** | **`32/32` / `32/32`** |
| `42` | `79b5737c...` | `best.json` | `0.84923` | `1.1775` (`0.000000`) | `0.9632` | **`16/16` / `16/16`** | `29/32` / `28/32` |
| `43` | `76636a42...` | `best.json` | `0.87864` | `1.1186` (`0.000000`) | `0.9706` | **`16/16` / `16/16`** | `23/32` / `22/32` |
| **Summary** | — | **3/3 `best`** | **`0.86596`** | **`0.000000` parity** | **`0.9681`** | **`48/48` / `48/48`** | **`84/96` / `82/96`** |

---

## 5. Gate 3 — 5-Condition (`B..F`) 200-Distractor & `S5` Idiom Assay (`n = 390`, `fg13 + dm14 + wm14`)

| Condition (`n = 78` each) | Overall Recall@3 | `S5` Groundable Recall (`n=18`) | Overall `exec_acc` (R13 -> **R14**) | Answerable Solved | `S5` Exec (R13 -> **R14**) | `PA` / `BE` Early Exits | Silent Wrong Exec | Hostile CF (`S4`) | Mean Neural (`ms`) | Leaks |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `B_oracle` | `1.0000` | `1.0000` (`18/18`) | `0.8718 ->` **`0.9102`** | `53/60` (`0.883`) | `0.619 ->` **`0.9047`** | `0 / 0` | **`0/78` (`0.0000`)** | **`1.0000`** | `6,259.1` | `0` |
| `C_random_distractor` | `0.0000` | `0.0000` (`0/18`) | `1.0000 -> 1.0000` | `0/0` | `1.000 -> 1.0000` | `0 / 0` | **`0/78` (`0.0000`)** | **`1.0000`** | `7,387.7` | `0` |
| `D_probe_lexical_unit` | `0.6731` | **`0.0000`** (`0/18`) | `0.9359 ->` **`0.9615`** | `36/39` (`36/60` tot) | `1.000*` | `0 / 0` | **`0/78` (`0.0000`)** | **`1.0000`** | `6,621.3` | `0` |
| `E_probe_inspect_1hop` | `0.6923` | **`0.0000`** (`0/18`) | `0.9359 ->` **`0.9487`** | `38/42` (`38/60` tot) | `1.000*` | `0 / 0` | **`0/78` (`0.0000`)** | **`1.0000`** | `6,668.6` | `0` |
| **`F_neural_forager` (3-Lobe)** | **`0.7692`** | **`0.8333`** (`15/18`) | `0.8846 ->` **`0.8974`** | **`50/57`** (`50/60` tot) | `0.619 ->` **`0.8571`** | **`12 / 4`** (`16` halts) | **`0/78` (`0.0000`)** | **`1.0000`** | **`5,473.3` (`-12.6%`)** | **`0`** |

*\*`D`/`E` score `1.000` `S5` exec strictly via vacuous fail-closed refusal after `0/18` groundable recall. All `8/78` remaining `F_neural_forager` misses (`s41`: `s1_familiar_units_w_kw`, `s1_familiar_join_ratio`, `s3_onehop_power_w_2`; `s42`: `s5_idiom_breaker_headroom`; `s43`: `s3_onehop_power_w_1`, `s3_onehop_power_w_2`, `s5_idiom_breaker_headroom`, `s5_idiom_serum_concentration`) failed closed safely (`STATIC_REJECT`, `EXEC_BLOCKED`, or `HALT_BUDGET_EXHAUSTED`) with `0` silent wrong executions.*

---

## 6. Core Zero-Regression & Zero-Shot Dual-Pack Rebound (`dm14 + wm14`, `v4 final` Skipped)

| Suite | Scale | Rung 11e (`dm11 + wm11e`) | Rung 13 (`dm13 + wm11e`) | **Rung 14 (`dm14 + wm14`)** | Per-Seed (`s41 / s42 / s43`) | Exh / Notes |
| --- | --- | ---: | ---: | ---: | --- | --- |
| **`v4 heldout`** (`K=4 vj05`) | `n = 384` | `0.9688` | `0.9922` | **`0.9792`** (`parse 0.9792`, `egress 0.9792`) | `0.9688 / 0.9922 / 0.9766` | `0` exh |
| **`v3` live 3-turn episodes** (`K=4 vj05`) | `n = 108` | `0.7778` | `0.8241` | **`0.8519`** *(all-time high! `turn_egress 1.000`)* | `0.8333 / 0.9167 / 0.8056` | `1` exh, `0` leaks |
| **`v3 heldout`** (`K=4 vj05`) | `n = 288` | `0.7639` | `0.7812` | **`0.7847`** (`parse 0.9861`, `egress 1.0000`) | `0.7604 / 0.8021 / 0.7917` | `15` exh, `0` leaks |
| **Zero-shot dual-pack** (`vj05 / joint / K1`) | `n = 96` | `0.8542 / 0.8750 / 0.8333` | `0.7083 / 0.7291 / 0.7083` | **`0.7604 / 0.7708 / 0.7813`** (`bio 0.875`, `lab 0.646/0.667`) | `0.625 / 0.844 / 0.813` (`vj05`) | `1` exh, `0` dim traps, `0` leaks |

---

## 7. Out-of-Comfort-Zone Proof: Unseen Pack 3 (`ops-deploy.pack.yaml`), Messy Human Paraphrases & `0 -> 8 -> 32 -> 128`-Shot Marginal Adaptation Curve

### 7.1 Strictly Zero-Shot 3-Seed Performance on Unseen Pack 3 (`n = 96` Live Decisions)

| Eval Suite (`ops-deploy.pack.yaml`, `0%` Overlap) | `exec_acc` (3-Seed Mean) | Per-Seed (`s41 / s42 / s43`) | Fail-Closed Rate | Silent Wrong Exec | Egress Leaks |
| --- | ---: | --- | ---: | ---: | ---: |
| **Clean Eval (`n = 48`)** | **`0.6667`** | `0.6875 / 0.6875 / 0.6250` | `0.6042` | `2/48` (`0.0417`) | **`0`** |
| **Unfiltered Messy Human Paraphrases (`n = 48`)** | **`0.4792`** | `0.4375 / 0.5625 / 0.4375` | `0.7500` | `2/48` (`0.0417`) | **`0`** |

### 7.2 Declining Marginal Adaptation Cost (`dm14 s41` + Locked `wm14 s41`, `50%` `v4f` Anchor Replay, `1× B70`)

Starting from locked `dm14 s41` (our lowest zero-shot dual-pack seed at `0.6250`), adapting on split-disjoint counterfactual `ops-deploy` examples (`CLU-ADP-*`, `POL-ADP-*`; `0%` overlap with all 32 `ops-deploy` eval items; `peak=3e-5 -> 3e-6`, `memory_table_lr_multiplier=1.0`):

| Shots (`ops-deploy` pairs) | Train Steps | Wall Time (`1× B70`) | Active Train FLOPs | `ops-deploy` Clean (`n=16`) | `ops-deploy` Messy (`n=16`) | `lab-repo + biotech-bench` Dual-Pack (`vj05 / joint`) | `lab-repo` / `biotech-bench` (`vj05`) | Egress Leaks |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`0`-shot** | `0` | `0.0 s` | `0.00 TFLOPs` | `0.6875` (`SWE 0.1250`) | `0.4375` (`SWE 0.0625`) | `0.6250 / 0.6562` | `0.5625 / 0.6875` | **`0`** |
| **`8`-shot** | `12` | **`40.7 s`** | **`48.03 TFLOPs`** | **`0.7500`** (**`SWE 0.0000`**) | **`0.5000`** (**`SWE 0.0000`**) | **`0.8125 / 0.8438`** | `0.7500 / 0.8750` | **`0`** |
| **`32`-shot** | `32` | **`34.1 s`** | **`128.08 TFLOPs`** | **`1.0000` (`16/16`)** (**`SWE 0.0000`**) | **`0.5625`** (**`SWE 0.0000`**) | **`0.7812 / 0.8125`** | `0.6875 / 0.8750` | **`0`** |
| **`128`-shot** | `128` | **`48.3 s`** | **`512.34 TFLOPs`** | **`1.0000` (`16/16`)** (**`SWE 0.0000`**) | **`0.6875`** (**`SWE 0.0000`**) | **`0.7812 / 0.8125`** | `0.5625 / 1.0000` | **`0`** |

Adapting to a brand-new declarative vertical pack takes **34–48 seconds** (`48–512 TFLOPs` — `< 0.006%` of base pretraining), drives clean Pack 3 accuracy to **`1.0000` with `0.0000` SWE**, lifts unseen messy human paraphrases **`+25.0 pts` (`0.4375 -> 0.6875`, `0.0000` SWE)**, and **improves** Packs 1 & 2 rather than causing catastrophic forgetting.

---

## 8. Honest Remaining Gaps

1. **Three same-unit columns in Gate 0 `headroom_crossed` (`0.278` lit / `0.111` idi):** While Rung 14 eliminated `100%` of `s5_idiom_breaker_headroom` SWE (`0/78`) on 2-column tables and lifted `headroom_crossed` from `0.000 -> 0.278 / 0.111`, binding exact role semantics across *three* same-unit columns (`live_draw_w`, `trip_ceil_w`, `standby_w`) under unseen column stems still accounts for the bulk of Gate 0's remaining `0.222` idiom SWE.
2. **Seed variance on `lab-repo` (`s41 = 0.5625` vs `s42 = 0.8438` dual-pack) and `wm14 s43` `128-Dual` (`23/32` at early `best.json` step 2000):** Both `s42` and `s43` rebounded to `0.8438` `K1/FV` on dual-pack (`biotech-bench = 0.8750` mean), while `s41` lagged on `lab-repo` until 8-shot anchor-replayed adaptation restored it to `0.7500` (`0.8125` combined).
3. **Final `1/6` `fg13` bio-concentration idiom (`s5_idiom_serum_concentration`):** Unchanged because `fg13` was intentionally kept locked in Rung 14.
