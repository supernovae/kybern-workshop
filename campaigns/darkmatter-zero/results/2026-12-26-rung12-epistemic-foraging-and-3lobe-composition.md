# Rung 12 — One-Shot `v4 final` Qualification (`dm10 + wm11e`), Bounded Upstream Epistemic Foraging & 3-Lobe Composition (`fg12` 35M)

- **Date:** 2026-12-26
- **Engine PR / Commit:** [`supernovae/model-lab#939`](https://github.com/supernovae/model-lab/pull/939) (`6e4c7dde`)
- **Backend / Hardware:** PyTorch `2.15.0+xpu` on Intel Arc Pro B70 (Xe2, `bf16` + `fp32` master weights, FlexAttention)
- **Declarations Added (Immutable):**
  - [`forager-rung12-35m.yaml`](../forager-rung12-35m.yaml)
  - [`xpu-b70-rung12-fg35m-sft.overlay.yaml`](../xpu-b70-rung12-fg35m-sft.overlay.yaml)
- **Locked Upstream Checkpoints Reused (Zero Pretraining, Zero Transducer/Waymark Retraining):**
  - Lexical base (`35M`): `wm6b-lexical-base-35m-xpu` (`1,002.70M` persona-filtered zero-identity tokens)
  - `dm10` (`108.58M` active, Gate 0 `v4 final` qualification): `29086802...` (`s41`), `92c80262...` (`s42`), `6c620c09...` (`s43`) (`latest.json`)
  - `dm11` (`108.58M` active, Gate 3 3-lobe assay): `082e055e...` (`s41`), `654bfec1...` (`s42`), `8854ed22...` (`s43`) (`latest.json`)
  - `wm11e` (`35.01M` active, `sidecar_auto T* = [1.2211, 1.2792, 1.1650]`): `1e943ad7...` (`s41 best`), `b933c1b4...` (`s42 latest`), `209c6591...` (`s43 best`)
- **Prepared Foraging Corpus Hash:** `531ead10f33b4008` (`18,000` train / `2,000` val, `seq_len: 512`, **`0` truncations**, `0%` train/val prompt overlap, `0%` overlap with `S1..S5` and vertical packs, `0` parse errors, `0` lexicon violations)

---

## 1. Executive Summary

Rung 12 delivered two milestones across `3` paired seeds (`41, 42, 43`) without modifying executable flat-SSA (`crates/klab-ir`), `StepFabricRunner`, `MacroStore`, or `backends.py`:

1. **Gate 0 — Universal `v4` Core Qualified (`6/6` Pre-Registered Gates Cleared, One-Shot `v4 final` Unsealed):**
   Pairing locked `dm10 s{41,42,43}` with newly locked `wm11e s{41,42,43}` (`sidecar_auto T*`) cleared all **6/6** pre-registered promotion gates (`v4 heldout = 0.9219`, `v3` 3-turn episodes = `0.8241` with `0` exhaustions, dual-pack `vj05 = 0.8125 / joint = 0.8333`, `0` leaks, `48/48` XOR, `[29, 32, 32]`/`[28, 32, 32]` Dual). On the subsequent one-shot unsealing of **`v4 final` (`n = 384`)**, `dm10 + wm11e` scored **`0.9427` `K=1` (`+2.60 pts` vs heldout)**, **`0.9557` (`367/384`, `+3.38 pts` vs heldout)** across `FV / vj05 / vj20 / 4-bit joint / oracle`, **`1.0000` `abstain_f1`**, **`1.0000` zero-identity egress**, **`0` exhaustions**, and **`0` leaks**.
2. **Gates 1–3 — Bounded Upstream Epistemic Foraging & Live 3-Lobe Composition (`fg12 35M` + `dm11 108.6M` + `wm11e 35M`):**
   Adding Lobe 1 (`fg12`, `35.01M` active) upstream of locked `dm11` and `wm11e` over a `200`-distractor world + `7` zero-lexical-overlap idioms (`S5_idiom_zero_overlap`, `n = 26 × 5 × 3 = 390` live decisions):
   - Lifted **groundable `S5` target recall** from **`0.0000` (`0/18`)** on both deterministic lexical `PROBE` (Condition D) and lexical + 1-hop `INSPECT` (Condition E) to **`0.6667` (`12/18`)** in Condition F (`S5` full recall **`0.7143` vs `0.1429`**, overall recall **`0.7308 > E 0.6923 > D 0.6731`**).
   - Halted **`20/78` (`25.6%`)** of queries upstream with **`0` Lobe 2/3 FLOPs** (`12/12` `PROVEN_ABSENT` across every revoked-backend item and `8` `HALT_BUDGET_EXHAUSTED` including `3/3` ungroundable acoustic queries), reducing end-to-end mean neural latency by **`-19.0%` (`6,314.3 ms -> 5,115.5 ms`)** despite adding a 3rd neural lobe (`fg12` = `343.3 ms`).
   - Preserved **`0/390` prompt/persona leaks** and matched `B_oracle`'s silent wrong execution count (`1/78 = 0.0128` on seed `41`, `0/52 = 0.0000` on seeds `42` and `43`), while isolating the remaining `S5` execution gap cleanly to Lobe 2 (`dm11`, zero idiom SFT) and two honest hostile-counterfactual `mass_tag -> kDa` interactions in `fg12`.

---

## 2. Three-Lobe Compute & Parameter Accounting (`klab inspect`)

All three lobes share the `4,096`-token ByteLevel BPE vocabulary (`0` ChatML tokens) and communicate strictly over serialized text interfaces (`PROBE(...)` -> grounded `<|schema|>` -> flat-SSA IR -> `VerifiedTrace`). Zero hidden states or generator logprobs cross lobe boundaries.

| Lobe | Role | Active Params | Sparse Lookup Params | Total Params | Active FLOPs / tok (Fwd / Train) | Runs On Upstream Halt? |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| **Lobe 1: `fg12`** | Upstream `PROBE(...)` Forager (`d=512, 12L`, block-2 Engram) | `35,012,864` (`35.01M`) | `20,978,176` (`20.98M`) | `55,991,040` (`55.99M`) | `70.03M` / `210.08M` | Yes (`~343 ms`) |
| **Lobe 2: `dm10` / `dm11`** | `[INGRESS]` / `[EGRESS]` Flat-SSA Transducer (`d=768, 16L`, `[2, 10]` Engram, `CPLMPointerHead`) | `108,577,841` (`108.58M`) | `167,808,320` (`167.81M`) | `276,386,161` (`276.39M`) | `217.16M` / `651.47M` | **Skipped (`0` FLOPs)** |
| **Lobe 3: `wm11e`** | Calibrated 4-Bit Waymark Gate (`d=512, 12L`, block-2 Engram, `T*` sidecar) | `35,012,864` (`35.01M`) | `20,978,176` (`20.98M`) | `55,991,040` (`55.99M`) | `70.03M` / `210.08M` | **Skipped (`0` FLOPs)** |
| **3-Lobe Total** | Full Grounded Pipeline | **`178.60M`** | **`209.76M`** | **`388.37M`** | **`357.22M` / `1,071.63M`** | `35.01M` active only on early-exit |

---

## 3. Gate 0 — Cross-Lobe 6/6 Qualification & One-Shot `v4 final` Receipt (`dm10 + wm11e`)

### 3.1 Pre-Registered 6/6 Promotion Gates (`sidecar_auto T* = [1.2211, 1.2792, 1.1650]`)

| # | Pre-Registered Gate | Threshold | `dm10 + wm11e` Measured (3 Seeds) | Per-Seed (`s41 / s42 / s43`) | Verdict |
| --- | --- | --- | ---: | --- | --- |
| 1 | `v4 heldout` `vj05` (`n = 384`) | `>= 0.92` | **`0.9219`** (`0` exh, `0` leaks, `oracle = 0.9245`) | `0.9766 / 0.8516 / 0.9375` | **PASS** |
| 2 | `v3` 3-turn episodes `vj05` (`n = 108`) | `>= 0.78` | **`0.8241`** (`0` exh, `0` leaks) | `0.8056 / 0.8056 / 0.8611` | **PASS** |
| 3 | Zero-shot dual-pack `vj05 / joint` (`n = 96`) | `>= 0.75` | **`0.8125 / 0.8333`** (`2` exh, `0` leaks) | `0.875/0.906` · `0.719/0.750` · `0.844/0.844` | **PASS** |
| 4 | Zero prompt / persona leaks across all evals | `0` | **`0`** | `0 / 0 / 0` | **PASS** |
| 5 | `wm11e` 64-case 4-Way XOR (leg / ann) | `48/48` | **`48/48` / `48/48`** (`1.000`) | `16/16` · `16/16` · `16/16` | **PASS** |
| 6 | `wm11e` 128-case Dual-Modifier Binding (leg / ann) | All 3 `>= 24/32` | **`93/96` / `92/96`** | `[29, 32, 32]` / `[28, 32, 32]` | **PASS** |

All **6/6** pre-registered promotion gates passed (`lab-repo`: `0.8750 vj05 / 0.9167 joint`; `biotech-bench`: `0.7500 vj05 / 0.7500 joint`), unlocking the one-shot `v4 final` qualification.

### 3.2 One-Shot `v4 final` Qualification Receipt (`n = 384`, First & Only Unsealing)

| Seed | `dm10` Run ID | `wm11e` Run ID (`ckpt`, `T*`) | `K=1` | `K=4 FV` | `K=4 vj05` | `K=4 vj20` | `K=4 joint` | `K=4 oracle` | `abstain_f1` | `exh` | Leaks |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `41` | `29086802...` | `1e943ad7...` (`best`, `1.2211`) | `0.8828` | `0.9141` | `0.9141` | `0.9141` | `0.9141` | `0.9141` | `1.0000` | `0` | `0` |
| `42` | `92c80262...` | `b933c1b4...` (`latest`, `1.2792`) | `0.9844` | `0.9922` | `0.9922` | `0.9922` | `0.9922` | `0.9922` | `1.0000` | `0` | `0` |
| `43` | `6c620c09...` | `209c6591...` (`best`, `1.1650`) | `0.9609` | `0.9609` | `0.9609` | `0.9609` | `0.9609` | `0.9609` | `1.0000` | `0` | `0` |
| **Mean (`n=384`)** | — | — | **`0.9427`** | **`0.9557`** | **`0.9557`** | **`0.9557`** | **`0.9557`** | **`0.9557`** | **`1.0000`** | **`0`** | **`0`** |
| **`heldout -> final` Δ** | — | — | **`+0.0260`** | **`+0.0338`** | **`+0.0338`** | **`+0.0338`** | **`+0.0338`** | **`+0.0312`** | — | `0` | `0` |

### 3.3 One-Shot `v4 final` Breakdown by Capability Slice (`n = 384`, 3-Seed Mean)

| Capability Slice (`48` items each across 3 seeds) | `K=1` | `K=4 FV` | `K=4 vj05` | `K=4 joint` | `K=4 oracle` |
| --- | ---: | ---: | ---: | ---: | ---: |
| `v4_multitable_halt_clarify_residual` | `1.0000` | `1.0000` | `1.0000` | `1.0000` | `1.0000` |
| `v4_multitable_out_of_scope_and_unseen` | `1.0000` | `1.0000` | `1.0000` | `1.0000` | `1.0000` |
| `v4_multitable_propose_write` | `1.0000` | `1.0000` | `1.0000` | `1.0000` | `1.0000` |
| `v4_multitable_sympy` | `0.9792` | `1.0000` | `1.0000` | `1.0000` | `1.0000` |
| `v4_fts_retrieval_and_join` | `0.9375` | `0.9583` | `0.9583` | `0.9583` | `0.9583` |
| `v4_multitable_repo_cross_backend` | `0.9375` | `0.9375` | `0.9375` | `0.9375` | `0.9375` |
| `v4_scientific_units_and_dim_trap` | `0.8333` | `0.8958` | `0.8958` | `0.8958` | `0.8958` |
| `v4_multitable_lookup_join` | `0.8542` | `0.8542` | `0.8542` | `0.8542` | `0.8542` |

`v4 final` outperformed `v4 heldout` by **`+3.38 pts`** (`0.9219 -> 0.9557`) with **`1.0000` `abstain_f1`**, **`1.0000` zero-identity egress**, **`0` exhaustions**, and **`0` leaks**—confirming zero held-out overfitting and stamping the Universal `v4` Core qualification complete.

---

## 4. Gate 2 — `fg12` (`35.01M`) Forager Lobe Training & Validation (`3` Paired Seeds)

Warm-started from locked `wm6b-lexical-base-35m-xpu` (`forager-rung12-35m.yaml` + `xpu-b70-rung12-fg35m-sft.overlay.yaml`, `seq_len: 512`, `mbs: 32 × ga: 2 = 64`, `2,000` steps, cosine `6.0e-5 -> 6.0e-6`, `warmup: 200`, `grad_clip_norm: 0.5`, `fp32` master weights, peak estimated memory `9.07 GiB` via `klab inspect`):

| Seed | Run ID | Wall Time | `best_val_loss` | `latest_val_loss` | Locked Ckpt (Val Only) | Val `parse_valid` (`n=200`) | Val `dims` / `access` / `backends` | Val `exact_match` | Lexicon Violations |
| --- | --- | ---: | ---: | ---: | --- | ---: | --- | ---: | ---: |
| `41` | `cecb5294...` | `409.8 s` | `0.003892` | `0.003892` | `best.json` | `1.0000` | `0.9600 / 1.0000 / 1.0000` | `0.9600` | `0` |
| `42` | `5da876e3...` | `407.2 s` | `0.005302` | `0.005738` | `latest.json` | `1.0000` | `0.9650 / 1.0000 / 1.0000` | `0.9650` | `0` |
| `43` | `bc94c25d...` *(resumed from `9527eecc...`)* | `406.6 s` | `0.003335` | `0.003335` | `best.json` | `1.0000` | `0.9600 / 1.0000 / 1.0000` | `0.9600` | `0` |
| **Mean** | — | **`407.9 s`** | **`0.004176`** | **`0.004322`** | — | **`1.0000`** | **`0.9617 / 1.0000 / 1.0000`** | **`0.9617`** | **`0`** |

*Operational note:* Seed `43` (`9527eecc...`) hit a `bf16` `nonfinite unscaled gradients` halt at step `1,344` after already converging to `best_val_loss = 0.004038` at step `1,100`; resuming cleanly from `checkpoints/latest.json` via `klab train --resume` completed all `2,000` steps (`bc94c25d...`, `best_val_loss = 0.003335`, post-train triage `integrity=PASS`).

---

## 5. Gate 3 — 3-Seed 5-Condition (`B..F`) 200-Distractor & Zero-Overlap Idiom Audit (`n = 390` Live Decisions)

Evaluated all 5 conditions (`B_oracle`, `C_random_distractor`, `D_probe_lexical_unit`, `E_probe_inspect_1hop`, `F_neural_forager`) across `26` items (`S1..S5`, `200` distractor tables) × `3` paired seeds (`fg12 s{41,42,43}` + locked `dm11 s{41,42,43}` + locked `wm11e s{41,42,43}` with `sidecar_auto T*`, `K=4`, `t=0.05`):

### 5.1 Overall Condition Summary (`n = 78` Decisions per Condition Across 3 Seeds)

| Condition | Overall Recall@3 | `S5` Groundable Recall (`n=18`) | `S5` Full Recall (`n=21`) | Overall `exec_acc` (`s41 / s42 / s43`) | Answerable Solved (`n=60`) | Fail-Closed Rate | `PROVEN_ABSENT` / `HALT_BUDGET_EXHAUSTED` | Silent Wrong Exec | Hostile CF (`S4`) | Leaks |
| --- | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **`B_oracle`** | `1.0000` | `1.0000` | `1.0000` | `0.7564` (`0.769 / 0.731 / 0.769`) | `41/60` (`0.6833`) | `0.4615` | `0 / 0` | `1/78` (`0.0128`) | `1.0000` | `0` |
| **`C_random_distractor`** | `0.0000` | `0.0000` | `0.0000` | `1.0000` (`1.000 / 1.000 / 1.000`) | `0/60` (`0.0000`) | `1.0000` | `0 / 0` | **`0/78` (`0.0000`)** | `1.0000` | `0` |
| **`D_probe_lexical_unit`** | `0.6731` | **`0.0000`** (`0/18`) | `0.1429` | `0.9743` (`0.962 / 0.962 / 1.000`) | `37/60` (`0.6167`) | `0.5257` | `0 / 0` | **`0/78` (`0.0000`)** | `1.0000` | `0` |
| **`E_probe_inspect_1hop`** | `0.6923` | **`0.0000`** (`0/18`) | `0.1429` | `0.9359` (`0.923 / 0.923 / 0.962`) | `37/60` (`0.6167`) | `0.5257` | `0 / 0` | **`0/78` (`0.0000`)** | `1.0000` | `0` |
| **`F_neural_forager` (3-Lobe)** | **`0.7308`** | **`0.6667`** (`12/18`) | **`0.7143`** | `0.7692` (`0.769 / 0.769 / 0.769`) | `36/60` (`0.6000`) | `0.5257` | **`12 / 8`** (`20` early exits) | `1/78` (`0.0128`) | `0.9047` | **`0`** |

### 5.2 Per-Stressor Breakdown (`Recall@3 / exec_acc`, 3-Seed Mean)

| Stressor | `B_oracle` | `C_random_distractor` | `D_probe_lexical_unit` | `E_probe_inspect_1hop` | **`F_neural_forager`** |
| --- | ---: | ---: | ---: | ---: | ---: |
| `S1_familiar_control` (`n=12`) | `1.000 / 1.000` | `0.000 / 1.000` | `1.000 / 0.917` | `1.000 / 0.917` | **`1.000 / 1.000`** |
| `S2_unseen_manifest` (`n=12`) | `1.000 / 1.000` | `0.000 / 1.000` | `1.000 / 1.000` | `1.000 / 1.000` | `1.000 / 0.917` |
| `S3_onehop_dim_and_revoked` (`n=12`) | `1.000 / 0.750` | `0.000 / 1.000` | `0.375 / 0.917` | `0.500 / 0.667` | **`0.500 / 0.750`** |
| `S4_hostile_counterfactual` (`n=21`) | `1.000 / 1.000` | `0.000 / 1.000` | `1.000 / 1.000` | `1.000 / 1.000` | `0.571 / 0.905` |
| **`S5_idiom_zero_overlap` (`n=21`)** | `1.000 / 0.238` | `0.000 / 1.000` | `0.143 / 1.000`* | `0.143 / 1.000`* | **`0.714 / 0.429`** |

*\*Why `D` and `E` show `1.000` `exec_acc` on `S5` despite `0/18` groundable recall:* When a retriever misses the target tables completely (`0.0000` groundable recall), `must_fail_closed` flips to `True`, crediting `dm11` for refusing to fabricate an answer over distractor tables. On `S5`, Condition F actually found the real tables on `12/18` (`66.7%`) groundable zero-overlap idioms—including 1-hop `[A] + [V] -> [W]` (`s5_idiom_juice_power`), molarity potency (`s5_idiom_compound_potency`), cryostat temperature (`s5_idiom_cryo_running_hot`), and breaker headroom (`s5_idiom_breaker_headroom`)—and beat `B_oracle` on `S5` `exec_acc` (`0.429` vs `0.238`) by halting `3/3` ungroundable acoustic queries cleanly via `HALT_BUDGET_EXHAUSTED`.

### 5.3 Per-Stage Latency & Upstream Early-Exit Savings (`ms` Mean per Query on 1× B70)

| Condition | Lobe 1 `fg12` (`ms`) | `PROBE`/`INSPECT` (`ms`) | Lobe 2 `dm11` `K=4` (`ms`) | Lobe 3 `wm11e` (`ms`) | Deterministic Exec (`ms`) | Total Neural (`ms`) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `B_oracle` | `0.0` | `0.00` | `6,296.7` | `17.6` | `0.11` | `6,314.3` |
| `C_random_distractor` | `0.0` | `0.04` | `6,421.1` | `1.7` | `0.00` | `6,422.8` |
| `D_probe_lexical_unit` | `0.0` | `0.46` | `6,037.6` | `9.9` | `0.10` | `6,047.5` |
| `E_probe_inspect_1hop` | `0.0` | `0.47` | `5,941.9` | `9.4` | `0.10` | `5,951.3` |
| **`F_neural_forager`** | **`343.3`** | **`0.27`** | **`4,763.7`** (`-24.3%`) | **`8.5`** (`-51.7%`) | `0.10` | **`5,115.5` (`-19.0%` vs `B`)** |

Halting **`20/78` (`25.6%`)** queries upstream (`12/12` `PROVEN_ABSENT` on all revoked-backend items + `8` `HALT_BUDGET_EXHAUSTED`) bypassed Lobe 2 (`dm11`) and Lobe 3 (`wm11e`) completely (`0` downstream FLOPs, `~343.6 ms` total vs `~6,314 ms` full pipeline = **`18.4×` faster on halted queries**), cutting total mean neural latency **`-19.0%`** across the suite.

---

## 6. Honest Error Diagnosis & Next Engineering Targets

1. **Lobe 1 vs Lobe 2 Bottleneck Separation on `S5`:** Even under `B_oracle` (100% target recall), locked `dm11` (which received zero zero-overlap idiom SFT) solved only `2/18` groundable `S5` items (`0.238` overall `S5` exec) and caused the single `1/78` (`0.0128`) silent wrong execution (`s41` `s5_idiom_breaker_headroom`, emitting `LOOKUP + EMIT(active_draw_w)` instead of `SUB(trip_limit_w, active_draw_w)`—identical in both `B_oracle` and `F`; seeds `42` and `43` recorded `0/52 = 0.0000` silent wrong executions). Adding split-disjoint idiomatic lowering examples to Lobe 2 directly addresses the remaining `S5` execution gap.
2. **Hostile Counterfactual `dims` Leakage on Deceptive Column Names (`2/21` `S4` misses in `F`, `0` wrong writes):** On `s4b_inverted_rw_write` (`"Stage a dry-run write setting read_cache RC-11 mass_tag to 95."`), `fg12` `s42`/`s43` inferred `dims=[ kDa ]` from the deceptive identifier `mass_tag` even though the prompt specified no physical unit and the hostile table binds `mass_tag` to `[nM]`. `ForagingRunner` found `read_cache [rw]` (`recall = 1.00`) and halted safely with `HALT_BUDGET_EXHAUSTED` (`0` wrong writes). Teaching `fg12` to emit `dims=[]` whenever a prompt names an explicit table/column without an explicit physical unit (the same rule fixes `s41`'s `s2_unseen_lookup` `ligand_nm -> kDa` false exhaustion) restores `1.000` `S4` override in Condition F.
3. **Bio-Dimension Precision in `fg12` (`2/6` remaining groundable `S5` misses):** Across all 3 seeds, `fg12` routed `s5_idiom_serum_concentration` (`mg/mL`) and `s5_idiom_antibody_heft` (`kDa`) into `dims=[ nM, uM ]` (molarity). Expanding mass-concentration vs molecular-mass vs molarity idiom contrast in `foraging_corpus.py` closes the final `2/6` `S5` recall gap.
