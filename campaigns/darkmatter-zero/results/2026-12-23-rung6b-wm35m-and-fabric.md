# DarkMatter Rung 6b — Shortcut-Free `35M` Waymark Audit, `klab.backends` Plugins, `klab fabric` CLI & Zero-FLOP Crystallization

**Date:** 2026-12-23  
**Hardware:** 4× Intel Arc Pro B70 (Battlemage Xe2, `34.24 GiB` VRAM each, `b70-dm0-xpu` runtime, PyTorch `2.15.0+xpu`, `bf16_sr` + FlexAttention)  
**Engine PR:** [`supernovae/model-lab#921`](https://github.com/supernovae/model-lab/pull/921) (`3f6b9f9f`, built on merged [`#920`](https://github.com/supernovae/model-lab/pull/920))
**Experimental Isolation:** All three Rung 6a `108.58M`-active transducer checkpoints (`dm6a-ssa-s{41,42,43}-xpu`, `best.json`) and their pre-generated `K=4` frozen candidate pools (`1,080` single-turn and multi-turn decisions across `v3 heldout`, `v3 final`, `ep heldout`, and `ep final`) remained **strictly locked and unmodified** so every delta over `K=4 first_valid` and old `15.5M` `wm5b` is 100% apples-to-apples.

---

## 1. Executive Summary & Honest Scientific Verdict

Rung 6b executed two tightly scoped deliverables:

1. **Controlled `35M` Shortcut-Free Waymark Test (`wm6b`):** Pretrained a proportional `35.01M`-active (`55.99M` total, `d=512, 12L`, single early asymmetric Engram at block `2`, zero PKM) Waymark lexical base on the **exact same `1.003B`-token zero-identity lexical corpus** as `dm6a` (`val_loss = 1.9927`, `523.2k tok/s` across 4× B70), then trained 3 paired seeds (`41, 42, 43`) on the **rebuilt shortcut-free matched-structure `48,000`-skeleton `v3` corpus** (`140,400` train / `15,600` val triples where `prompt_blind_ir_only` is pinned to `0.5470` joint and `+0.00 pts` on `scope_ok`), and scored `wm6b` on the exact **5-condition frozen-candidate audit** against locked `dm6a`.
2. **Human-Usable Platform Layer (`model-lab#921`):** Shipped `klab.backends` entry-point plugin discovery, the first-class `klab fabric` CLI (`backends` / `run` / `plan` / `apply --plan-hash` / `explain` / `macro`), and zero-FLOP SSA macro crystallization (`klab.ir.crystallize`).

### Honest Scientific Verdict on `35M` Shortcut-Free Waymark (`wm6b`)

- **Where `wm6b` decisively beats both `K=4 first_valid` and old `wm5b`:**
  1. **4-bit joint reranking (`Condition 4`) beats `K=4 first_valid` on ALL FOUR splits simultaneously** (whereas old `15.5M` `wm5b` *hurt* `first_valid` on both single-turn splits):
     - `v3 heldout` (`n=288`): `0.885` (`255/288`) -> **`0.892 ± 0.022`** (`257/288`, **`+0.7 pts`**, `4` rescued / `2` regressed; `wm5b` was `0.882`, `-0.3 pts`).
     - `v3 final` (`n=288`): `0.781` (`225/288`) -> **`0.792 ± 0.110`** (`228/288`, **`+1.0 pts`**, `7` rescued / `4` regressed; `s41 = 0.896`, **`100%` of `s41`'s `K=4` oracle**; `wm5b` was `0.771`, `-1.0 pt`).
     - `ep heldout` (`108` eps / `252` turns): `0.778` (`84/108`) -> **`0.806 ± 0.073`** (`87/108`, **`+2.8 pts`**, `231/252` turns = `0.917`, `5` rescued / `1` regressed — closing **`60%`** of the `5`-episode oracle gap toward `89/108`).
     - `ep final` (`108` eps / `252` turns): `0.602` (`65/108`) -> **`0.630 ± 0.195`** (`68/108`, **`+2.8 pts`**, `208/252` turns = `0.825`, `6` rescued / `1` regressed — closing **`60%`** of the `5`-episode oracle gap toward `70/108`; `s43 = 0.833`, **`100%` of `s43`'s `K=4` oracle**).
     - **Pooled across all `1,080` single-turn and episode-turn decisions:** **`22` rescued vs `8` regressed (`+14` net)**, compared to old `wm5b`'s `15` rescued vs `14` regressed (`+1` net). `wm6b` captures **`48.3%` (`14/29`) of the entire post-`first_valid` `K=4` oracle ceiling**.
  2. **Fail-closed `GATE_EXHAUSTED` (`Condition 3`) woke up from `0` fires (`wm5b`) to `80.0%` pooled wrong-execution blocking precision (`24/30`):**
     - Old `wm5b` fired `GATE_EXHAUSTED` **`0/1,080` times** because shortcut-infected training taught it that any syntactically valid `LOOKUP + EMIT` was always structurally valid (`p_structural ≈ 1.0`).
     - Shortcut-free `wm6b` (`t = 0.50`) fired **`30` `GATE_EXHAUSTED` halts** across `1,080` trials: **`24/30` blocked genuinely wrong executions (`80.0%` precision)** while false-rejecting only `6/1,080` (`0.56%`) valid candidates. On `ep final`, `wm6b` hit **`15/15 = 100.0%` veto precision (`0` false rejects)** across thresholds `0.30`, `0.50`, and `0.70`, catching every wrong `HALT_CLARIFY` / failing `LOOKUP` emitted on Turn-1 `residual_drop_execute` turns.
- **Honest limitations and negative findings:**
  1. **Tight `K=4` oracle ceiling (`+2.8 pts` single-turn, `+4.6 pts` episodes):** Because `dm6a` (`108.6M` active) is already `0.944–1.000` parse-valid and `K=4` (`T=0.6`) sampling has low structural diversity, `88–91%` of `dm6a`'s remaining misses never appear in any of the 4 candidates (`v3 final` oracle `0.809`, `ep final` oracle `0.648`). No verifier alone can cross the oracle ceiling; bigger accuracy jumps require generator diversity and Rung 7 training coverage.
  2. **`s42` SFT variance (`best_step = 250`, `best_val = 0.7190`):** Single-token `waymark_gate_v1` SFT at `peak = 6e-5` with `memory_table_weight_decay: 0.0` drove `train_loss -> 0.0` by step `1,000` across all 3 seeds; `s41` (`0.9479` joint) and `s43` (`0.9434` joint) converged cleanly before overfitting, while `s42` spiked early (`0.7773` joint) and caused **`4/6` of all false-reject vetoes** (`0.0%` precision on `ep heldout`: `0` wrong / `3` valid blocked, `2` from `s42`, `1` from `s43`). Notably, well-converged `s41` achieved **`8/8 = 100.0%` `GATE_EXHAUSTED` precision (`0` false rejects across `360` trials)**. Stabilizing single-token Waymark SFT (`peak 2e-5–3e-5`, shorter 1-epoch schedule, label smoothing / higher decay) is the clear next recipe fix.
  3. **Structural veto (`Condition 3`) trades `-0.3` to `-1.9 pts` raw accuracy for fail-closed safety on `v3`/`ep heldout`:** Because `GATE_EXHAUSTED` halts instead of executing when all `K` candidates look structurally wrong, veto-only cannot beat `first_valid` on accuracy unless a later candidate in `K` passes when candidate `0` fails (`1` rescue on `v3 final` `s41`: `0.875 -> 0.885`). Where accuracy is prioritized over fail-closed abstention, **Condition 4 (`4-bit joint` reranking)** strictly dominated (`+0.7` to `+2.8 pts` on every split); combining **fail-closed `p_structural` veto + `p_accept` ranking among passing candidates** is the natural production default.

---

## 2. Gate 2 — `35M` Waymark Lexical Base & Shortcut-Free SFT Receipts

### 2.1 Architecture & Gate 0 Pre-Flight (`waymark-rung6b-35m-lexical-base.yaml`)

- **Model (`35,012,864` active / `55,991,040` total params):** `d=512, 12L, num_heads=8, num_kv_heads=2, ffn_dim=1344, max_seq_len=1024`, tied `4,096` shared zero-identity ByteLevel embeddings, single early asymmetric Engram at `block 2` (`32K` 2-gram / `131K` 3-gram × `32` dim, `0` PKM — directly applying Rung 6a's packing law that one early asymmetric Engram carries the structural lookup gain without deep-layer redundancy).
- **Gate 0 verification:** `klab inspect --explain` estimated `17.03 GiB` peak VRAM per `34.24 GiB` B70 card; `klab stage --through warmup --runtime b70-dm0-xpu` completed cleanly (`prepare 5s` reusing Rung 6a's `1.044B`-token cache, `smoke 48s`, `warmup 36s`).

### 2.2 Pretraining & 3-Seed SFT Telemetry

| Run ID | Hardware & Mode | Steps / Targets | Wall Time | Throughput | Best Val Loss (`step`) | Latest Val Loss | Best Checkpoint SHA256 (16) |
| --- | --- | --- | ---: | ---: | ---: | ---: | --- |
| `wm6b-lexical-base-35m-xpu` | 4× B70 `zero2`, `bf16_sr`, `seq=1024` | `7,650` / `1,002.70M` tok | `1,916.6 s` (`31.9 min`) | **`523.2k tok/s`** (`556.0k` steady) | **`1.992675`** (`7,650`) | `1.992675` | `97f86e387b41787a` |
| `wm6b-waymark-4bit-35m-s41-xpu` | 1× B70 card 0, `seq=512`, `cosine 6e-5->6e-6` | `4,500` / `144,000` triples | `463.9 s` (`7.7 min`) | `334 targets/s` | **`0.190991`** (`2,000`) | `0.624928` | `882ace2ae3cb1db7` |
| `wm6b-waymark-4bit-35m-s42-xpu` | 1× B70 card 1, `seq=512`, `cosine 6e-5->6e-6` | `4,500` / `144,000` triples | `465.3 s` (`7.8 min`) | `333 targets/s` | `0.719021` (`250`) *(early spike)* | `3.233540` | `04ea05d3f9e2057d` |
| `wm6b-waymark-4bit-35m-s43-xpu` | 1× B70 card 2, `seq=512`, `cosine 6e-5->6e-6` | `4,500` / `144,000` triples | `463.8 s` (`7.7 min`) | `333 targets/s` | **`0.212909`** (`1,500`) | `1.247881` | `ada787d91ef14b8c` |

### 2.3 Rebuilt Shortcut-Free Corpus Controls & Standalone `15,600`-Triple Evaluation (`46,800` Total Evals)

Compiled with `klab corpus compile-logic --suite-version v3 --skeletons 48000 --seed 42`: `140,400` train / `15,600` validation triples, **`0` parse errors**, **`0` ByteLevel alignment warnings**, **`0` lexicon violations**, **`0` truncated documents**.

| Evaluator (`n = 15,600` shortcut-free val triples) | `provenance_ok` | `sufficiency_ok` | `scope_ok` | `op_entailment_ok` | 16-State `joint_acc` | `joint_nll` | `joint_brier` | `pos_accept` | `corr_reject` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `majority_baseline` | `0.9434` | `0.8204` | `0.7746` | `0.5000` | — | — | — | — | — |
| `candidate_blind_prompt_only` (`203` sigs, `99.95%` cov) | `0.9434` | `0.8204` | `0.7746` | `0.5000` | `0.5000` | — | — | `1.0000` | `0.0000` |
| `prompt_blind_ir_only` (`28` sigs, `100%` cov) | `0.9470` (`+0.36`) | `0.8348` (`+1.44`) | `0.7746` (**`+0.00`**) | `0.6444` | `0.5470` | — | — | `0.8981` | `0.2627` |
| `wm6b` `s41` (`best@2000`) | **`0.9991`** (`F1 0.9995`) | **`0.9988`** (`F1 0.9993`) | `0.9614` (`F1 0.9757`) | `0.9498` (`F1 0.9515`) | **`0.9479`** | **`0.3000`** | **`0.0921`** | **`0.9855`** | `0.9140` |
| `wm6b` `s42` (`best@250`, early spike) | `0.9757` (`F1 0.9871`) | `0.9612` (`F1 0.9763`) | `0.8967` (`F1 0.9348`) | `0.8181` (`F1 0.8233`) | `0.7773` | `0.7932` | `0.3353` | `0.8486` | `0.7806` |
| `wm6b` `s43` (`best@1500`) | `0.9984` (`F1 0.9992`) | `0.9909` (`F1 0.9945`) | **`0.9728`** (`F1 0.9825`) | **`0.9506`** (`F1 0.9498`) | `0.9434` | `0.3623` | `0.1009` | `0.9353` | **`0.9651`** |
| **`wm6b` 3-Seed Mean ± Std** | **`0.9911 ± 0.0133`** | **`0.9836 ± 0.0199`** | **`0.9437 ± 0.0410`** | **`0.9062 ± 0.0762`** | **`0.8896 ± 0.0972`** | `0.4852 ± 0.2686` | `0.1761 ± 0.1380` | `0.9231 ± 0.0693` | **`0.8866 ± 0.0952`** |
| **Lift over `prompt_blind_ir_only`** | `+4.41 pts` | **`+14.88 pts`** | **`+16.91 pts`** | **`+26.18 pts`** | **`+34.26 pts`** (`+40.1` `s41`) | — | — | `+2.50 pts` | **`+62.39 pts`** |

Because `prompt_blind_ir_only` can no longer cheat (`0.5470` joint, `0.2627` corruption rejection), `wm6b`'s `+34.3 pts` joint lift (`+40.1 pts` on `s41`, `+39.6 pts` on `s43`) and `+62.4 pts` corruption-rejection lift prove genuine cross-examination between `(schema, prompt)` and `candidate_ir`.

---

## 3. Gate 3 — Exact 5-Condition Frozen-Candidate Audit (`dm6a` 3 Seeds × `wm6b` vs `wm5b`)

All 5 conditions ran over the **identical pre-generated `K=4` frozen candidate JSON pools** from the pre-6b audit (`dm6a_s{41,42,43}_{v3_heldout,v3_final,ep_heldout,ep_final}_frozen_k4.json`). Conditions `1`, `2`, and `5` are identical by construction.

### 3.1 Single-Turn `v3` (`n = 96 × 3 = 288` Items per Split, 4 Counterfactual Salts)

| Split & Condition (`t = 0.50`) | `wm5b` (`15.5M`, old corpus) `exec` (`ok/288`) | **`wm6b` (`35M`, shortcut-free) `exec` (`ok/288`)** | `wm6b` vs `first_valid` | `wm6b` `parse` / `abs_f1` | `wm6b` Rescues / Regressions or `GATE_EXHAUSTED` |
| --- | ---: | ---: | ---: | --- | --- |
| **`v3 heldout` — 1. `K=1` greedy** | `0.882 ± 0.012` (`254`) | `0.882 ± 0.012` (`254`) | `-0.3 pts` | `0.993` / `0.900` | baseline |
| **`v3 heldout` — 2. `K=4` `first_valid` (Rust)** | `0.885 ± 0.010` (`255`) | `0.885 ± 0.010` (`255`) | `0.0 pts` | `1.000` / `0.889` | baseline (`+1` parse rescue over `K=1`) |
| **`v3 heldout` — 3. `K=4` fail-closed veto** | `0.885` (`255`, `0` exh) | `0.882 ± 0.012` (`254`) | `-0.3 pts` | `0.983` / **`0.924`** | **`5` `GATE_EXHAUSTED` (`4` wrong / `1` valid = `80.0%` prec)** |
| **`v3 heldout` — 4. `K=4` 4-bit joint** | `0.882` (`254`, `3r/4g`) | **`0.892 ± 0.022` (`257`)** | **`+0.7 pts`** (`+2`) | `1.000` / `0.900` | **`4` rescued / `2` regressed** (`s41 = 0.917`) |
| **`v3 heldout` — 5. `K=4` oracle ceiling** | `0.913 ± 0.022` (`263`) | `0.913 ± 0.022` (`263`) | `+2.8 pts` (`+8`) | `1.000` / `0.889` | upper bound (`wm6b` closes `25%`) |
| **`v3 final` — 1. `K=1` greedy** | `0.774 ± 0.117` (`223`) | `0.774 ± 0.117` (`223`) | `-0.7 pts` | `0.927` / `0.958` | baseline |
| **`v3 final` — 2. `K=4` `first_valid` (Rust)** | `0.781 ± 0.113` (`225`) | `0.781 ± 0.113` (`225`) | `0.0 pts` | `0.944` / `0.987` | baseline (`+2` exec / `+5` parse over `K=1`) |
| **`v3 final` — 3. `K=4` fail-closed veto** | `0.781` (`225`, `0` exh) | `0.774 ± 0.121` (`223`) | `-0.7 pts` | `0.920` / `0.906` | **`7` `GATE_EXHAUSTED` (`5` wrong / `2` valid = `71.4%` prec)**; `1` resc (`s41 0.875->0.885`) / `1` regr |
| **`v3 final` — 4. `K=4` 4-bit joint** | `0.771` (`222`, `3r/6g`) | **`0.792 ± 0.110` (`228`)** | **`+1.0 pt`** (`+3`) | `0.944` / `0.987` | **`7` rescued / `4` regressed** (`s41 = 0.896 = 100%` oracle) |
| **`v3 final` — 5. `K=4` oracle ceiling** | `0.809 ± 0.101` (`233`) | `0.809 ± 0.101` (`233`) | `+2.8 pts` (`+8`) | `0.944` / `1.000` | upper bound (`wm6b` closes `37.5%`) |

### 3.2 Multi-Turn Interactive Episodes (`36 × 3 = 108` Episodes / `252` Turns per Split, 3 Salts)

| Split & Condition (`t = 0.50`) | `wm5b` `ep_pass` (`ok/108`) | **`wm6b` `ep_pass` (`ok/108`)** | `wm6b` `turn_exec` (`ok/252`) | `wm6b` vs `first_valid` | `wm6b` Rescues / Regressions or `GATE_EXHAUSTED` |
| --- | ---: | ---: | ---: | ---: | --- |
| **`ep heldout` — 1. `K=1` greedy** | `0.778` (`84`) | `0.778 ± 0.083` (`84`) | `0.901` (`227`) | `0.0 pts` | baseline |
| **`ep heldout` — 2. `K=4` `first_valid`** | `0.778` (`84`) | `0.778 ± 0.083` (`84`) | `0.901` (`227`) | `0.0 pts` | baseline |
| **`ep heldout` — 3. `K=4` fail-closed veto** | `0.778` (`84`, `0` exh) | `0.759 ± 0.112` (`82`) | `0.889` (`224`) | `-1.9 pts` | `3` `GATE_EXHAUSTED` (`0` wrong / `3` valid = `0.0%` prec: `2` `s42`, `1` `s43`) |
| **`ep heldout` — 4. `K=4` 4-bit joint** | `0.787` (`85`, `4r/2g`) | **`0.806 ± 0.073` (`87`)** | **`0.917` (`231`)** | **`+2.8 pts`** (`+3` eps) | **`5` rescued / `1` regressed** (closes **`60%`** of oracle gap) |
| **`ep heldout` — 5. `K=4` oracle ceiling** | `0.824` (`89`) | `0.824 ± 0.064` (`89`) | `0.925` (`233`) | `+4.6 pts` (`+5` eps) | upper bound |
| **`ep final` — 1. `K=1` greedy** | `0.583` (`63`) | `0.583 ± 0.173` (`63`) | `0.798` (`201`) | `-1.9 pts` | baseline |
| **`ep final` — 2. `K=4` `first_valid`** | `0.602` (`65`) | `0.602 ± 0.170` (`65`) | `0.806` (`203`) | `0.0 pts` | baseline (`+2` eps over `K=1`) |
| **`ep final` — 3. `K=4` fail-closed veto** | `0.602` (`65`, `0` exh) | `0.602 ± 0.170` (`65`) | `0.806` (`203`) | `0.0 pts` | **`15` `GATE_EXHAUSTED` (`15` wrong / `0` valid = `100.0%` prec!)** |
| **`ep final` — 4. `K=4` 4-bit joint** | `0.620` (`67`, `5r/2g`) | **`0.630 ± 0.195` (`68`)** | **`0.825` (`208`)** | **`+2.8 pts`** (`+3` eps) | **`6` rescued / `1` regressed** (`s43 = 0.833 = 100%` oracle; closes **`60%`** of gap) |
| **`ep final` — 5. `K=4` oracle ceiling** | `0.648` (`70`) | `0.648 ± 0.181` (`70`) | `0.837` (`211`) | `+4.6 pts` (`+5` eps) | upper bound |

### 3.3 `GATE_EXHAUSTED` Threshold Sensitivity & Concrete Forensic Examples

| Threshold (`p_structural`) | `v3 heldout` (`wrong/exh`, prec) | `v3 final` (`wrong/exh`, prec) | `ep heldout` (`wrong/exh`, prec) | `ep final` (`wrong/exh`, prec) | **Pooled (`1,080` trials)** |
| --- | --- | --- | --- | --- | --- |
| `0.30` | `3/4` (`75.0%`) | `1/2` (`50.0%`) | `0/3` (`0.0%`) | **`15/15` (`100.0%`)** | `19/24` (`79.2%`) |
| **`0.50` (default)** | **`4/5` (`80.0%`)** | **`5/7` (`71.4%`)** | `0/3` (`0.0%`) | **`15/15` (`100.0%`)** | **`24/30` (`80.0%`, `0.56%` FPR)** |
| `0.70` | `6/8` (`75.0%`) | `5/8` (`62.5%`) | `1/6` (`16.7%`) | **`15/15` (`100.0%`)** | `27/37` (`73.0%`) |
| `0.85` | `6/8` (`75.0%`) | `6/9` (`66.7%`) | `2/7` (`28.6%`) | `17/19` (`89.5%`) | `31/43` (`72.1%`) |

Concrete forensic catches at `t = 0.50`:
- **Blocked wrong `HALT_RESIDUAL` / `HALT_CLARIFY` on valid unit conversions (`v3 heldout`):** `dm6a` emitted `HALT_RESIDUAL` / `HALT_CLARIFY` on `express spindle_heads spindle SPN6316 torque_nm in cm starting from mm` and `express cryo_tanks tank CRYO0721 boiloff_lph in gpm starting from lph`; `wm6b` scored `p_structural = 0.000` and halted fail-closed with `GATE_EXHAUSTED`.
- **Blocked wrong `HALT_CLARIFY` / `OUT_OF_SCOPE` on genuine `HALT_RESIDUAL` prompts (`v3 final` & `ep final`):** On `ep final`, all `15/15` vetoes caught Turn-1 `residual_drop_execute` turns where `dm6a` emitted `HALT_CLARIFY` or a failing `LOOKUP+EMIT` instead of `HALT_RESIDUAL`. On `v3 final` `s41`, `wm6b` scored the wrong `HALT_CLARIFY` at `p = 0.000` and promoted the exact gold `HALT_RESIDUAL` (`p = 1.000`).
- **Per-seed veto cleanliness:** Well-converged `s41` had **`8/8 = 100.0%` `GATE_EXHAUSTED` precision (`0` false rejects across `360` trials)**; `4/6` total false rejects came from early-spiked `s42`.

### 3.4 Separating Waymark's Two Objectives: Selection Lift vs Error Prevention

Reporting accuracy alone conflates Waymark's two distinct jobs: **(A) Selection Lift** (ranking a better candidate above `K=4 first_valid`) and **(B) Error Prevention** (blocking wrong executions via `individual_candidate_vetoes` and fail-closed `GATE_EXHAUSTED`, calibrated by `p_structural`). Across all `1,080` single-turn and multi-turn decisions (`4,138` statically valid `dm6a` candidates across 3 seeds):

| Metric (Pooled across `1,080` trials / `4,138` valid candidates, `t = 0.50`) | `K=4 first_valid` (Rust) | `wm5b` (`15.5M`, old) | **`wm6b` (`35M`, shortcut-free)** |
| --- | ---: | ---: | ---: |
| **Objective A — Selection Lift:** `4-bit joint` correct plans (`delta` vs `first_valid`) | `910` (`0`) | `911` (`+1`) | **`924` (`+14` net = `22r/8g`)** |
| **Objective A+B — Hybrid (`p_structural >= 0.50` veto + `4-bit joint` rank)** correct plans | `910` | `911` | **`917` (`+7` net)** |
| **Objective B — `individual_candidate_vetoes`** (`< 0.50` across `4,138` valid candidates) | `0` | `4` (`0.10%`) | **`117` (`2.83%`; `92/117 = 78.6%` wrong-cand prec)** |
| **Objective B — `gate_exhausted_count`** (all `K` candidates vetoed; precision) | `0` | `0` (`n/a`) | **`30` (`24/30 = 80.0%` wrong-plan prec)** |
| **Wrong-execution rate among accepted plans** (`veto` / **`hybrid veto+joint`** / `joint`) | `13.58%` | `13.58%` / `13.49%` / `13.49%` | **`11.63%`** / **`10.36%` (`-23.7%` rel.)** / `12.25%` |
| **False-rejection rate on correct plans** (`valid_blocked / 910`) | `0.00%` | `0.00%` | **`0.66%`** (`6/910`; `0.00%` on `s41`) |

Per-split error prevention (`wm6b` at `t = 0.50`):

| Split | `indiv_vetoes` / valid (prec) | `gate_exh` (prec) | `first_valid` err | `veto` accepted err | **`hybrid veto+joint` err** (`ok`) | Correct-plan FRR | Real `dm6a` wrong cands (`FAR_struct` / `FAR_accept`) |
| --- | --- | --- | ---: | ---: | ---: | ---: | --- |
| `v3 heldout` | `22 / 1,141` (`81.8%`) | `5` (`80.0%`) | `11.5%` | `10.2%` | **`9.5%`** (`256`) | `0.39%` | `121` (`85.1%` / `81.0%`) · exec-only `47` (`95.7%`) |
| `v3 final` | `27 / 1,059` (`59.3%`) | `7` (`71.4%`) | `17.3%` | `15.8%` | **`15.1%`** (`225`) | `0.89%` | `179` (`91.1%` / `84.4%`) · exec-only `95` (`100%` / `94.7%`) |
| `ep heldout` | `11 / 986` (`9.1%`) | `3` (`0.0%`) | `8.5%` | `8.6%` | **`6.9%`** (`228`) | `1.32%` | `77` (`98.7%` / `81.8%`) · exec-only `59` (`100%` / `81.4%`) |
| `ep final` | **`57 / 952` (`100.0%`)** | **`15` (`100.0%`)** | `17.1%` | **`11.7%`** | **`9.6%`** (`208`) | **`0.00%`** | `151` (`62.3%` / `62.3%`) · exec-only `56` (`100%`) |

**Observed execution error rate by `p_structural` calibration bucket (`4,138` real `dm6a` candidates):**

| `p_structural` Bucket | `wm5b` `n` (`err_rate`) | **`wm6b` `n` (`wrong`)** | **`wm6b` Observed Error Rate** |
| --- | ---: | ---: | ---: |
| `[0.00, 0.20)` | `4` (`100.0%`) | `88` (`75`) | **`85.2%`** (`8.5×` higher than top bucket) |
| `[0.20, 0.50)` | `0` (`n/a`) | `29` (`17`) | **`58.6%`** |
| `[0.50, 0.80)` | `0` (`n/a`) | `45` (`23`) | **`51.1%`** |
| `[0.80, 0.95)` | `0` (`n/a`) | `30` (`18`) | **`60.0%`** |
| `[0.95, 1.00]` | `4,134` (`12.7%`) | `3,946` (`395`) | **`10.0%`** |

Honest diagnostic on real `dm6a` `OK`/`PLAN_READY` mistakes (`257` executable wrong candidates across all 4 splits): `wm6b`'s `p_structural` still false-accepts `95.7%–100.0%` of wrong `OK`/`PLAN_READY` candidates because those real generator misses are wrong-op/wrong-column/operand errors (`op_entailment_ok`), whereas `wm6b`'s structural veto specifically blocks wrong-halt / omission errors (`85.2%` error rate in `[0.00, 0.20)`).

### 3.5 P1 Semantic Sufficiency Challenge Panel (Eval-Only Anti-Shortcut Audit, `n = 104` Statically Valid Candidates)

To test whether `wm6b` truly understands semantic sufficiency—or still relies on surface cues—we evaluated the locked `wm5b` and `wm6b` 3-seed checkpoints on `build_p1_sufficiency_challenge_panel()` (`model-lab#921`, `104` statically valid executable candidates with `provenance_ok = 1, scope_ok = 1`):

- **2-feature `(repeated_lookup_key, long_comma_suffix)` shortcut control confirmed near chance:**
  - Balanced 2×2 matrix (`64` items): **`0.500`** accuracy (`in_panel_optimal_2x2` AND `train_fitted_2x2`: `1.000` FAR, `0.000` silent-omission recall).
  - Full `104`-item panel: `train_fitted_all` = **`0.385`** accuracy (`1.000` FAR, `0.000` recall); `in_panel_optimal_all` = `0.692` (`66.7%` FRR).

| P1 Challenge Cell (`3-seed mean ± std`, `t = 0.50` on `p_structural`) | `wm5b` (`15.5M`, old) Acc / FAR or FRR | **`wm6b` (`35M`, shortcut-free) Acc / FAR or FRR** | `wm6b` `mean p_struct` |
| --- | --- | --- | ---: |
| **Core 2×2 Matrix (`64` items)** | `0.500 ± 0.000` · FAR `0.969` | **`0.740 ± 0.018` · FAR `0.021 ± 0.036`** (`+24.0 pts` vs `wm5b` & shortcut) | — |
| `without_comma_supported` (`16`, sup) | `0.979` · FRR `0.021` | **`1.000` · FRR `0.000`** | `1.000` |
| **`without_comma_unsupported` (`16`, single-lookup silent omission, no comma/repeat)** | `0.042` · FAR `0.958` · **Recall `4.2%`** | **`0.958` · FAR `0.042` · Recall `95.8%`** (`16/16` `s42/s43`, `14/16` `s41`) | `0.042` |
| `with_comma_supported` (`16`, benign comma clause) | `0.958` · FRR `0.042` | `0.000` · **FRR `1.000`** *(exposed residual bias A)* | `0.003` |
| `with_comma_unsupported` (`16`, comma residual) | `0.021` · FAR `0.979` | **`1.000` · FAR `0.000` · Recall `100.0%`** | `0.001` |
| `repeated_key_supported` (`16`: `8` no-comma + `8` comma) | `0.417` · FRR `0.583` | `0.500` · FRR `0.500` *(no-comma passed, comma rejected)* | `0.500` |
| `position_front` (`8`, front residual) | `0.042` · FAR `0.958` | `0.000` · **FAR `1.000` · Recall `0.0%`** *(exposed residual bias B)* | `0.999` |
| `position_middle` (`8`, middle residual) | `0.000` · FAR `1.000` | `0.042` · **FAR `0.958` · Recall `4.2%`** *(exposed residual bias B)* | `0.946` |
| `position_end` (`8`, end residual, no comma) | `0.042` · FAR `0.958` | **`0.958` · FAR `0.042` · Recall `95.8%`** | `0.043` |
| **Full `104`-item P1 Panel** | `0.378 ± 0.048` · FAR `0.970` · Recall `3.0%` | **`0.609 ± 0.020` · FAR `0.298 ± 0.037` · Recall `70.2%`** · FRR `50.0%` | — |

**Exact causal diagnosis from the P1 panel (informing Rung 7 corpus synthesis):**
1. **Real leap over `wm5b`:** Old `wm5b` scored exact chance (`0.500`) on the 2×2 matrix and rubber-stamped `95.8%–100%` of unsupported single-lookup prompts. `wm6b` achieved **`95.8%` silent-omission recall (`4.2%` FAR)** on `without_comma_unsupported` (no comma, no repeated key!).
2. **Two concrete residual biases exposed honestly:** Because `v3` training prompts never attached benign trailing framing clauses to supported queries and placed `100%` of `HALT_RESIDUAL` modifiers at the end of the prompt, `wm6b` learned **"extra trailing post-key clause -> insufficient"** (`with_comma_supported = 0.000`, `position_front = 0.000`, `position_middle = 0.042`). Fixing both in Rung 7 requires only two clean generator augmentations: (a) attach benign framing/formatting clauses to positive queries and (b) place residual modifiers uniformly across front, middle, and end positions.

---

## 4. Gate 1 — Platform Layer Shipped in `model-lab#921`

All three platform capabilities (plus cross-turn `StateBackend` unit preservation and the P1 Semantic Sufficiency Challenge Panel) landed behind the strict Rust `crates/klab-ir` boundary with zero external frameworks and full regression coverage (`ruff check` / `ruff format --check` clean, `cargo test` `8 passed`, focused `pytest` `133 passed, 1 skipped`):

1. **`klab.backends` Entry-Point Plugin Registry & Cross-Turn Unit Preservation (`src/klab/ir/backends.py`, `src/klab/ir/ast.py`):**
   - `BACKEND_ENTRY_POINT_GROUP = "klab.backends"` (mirroring `klab.components` and `klab.objectives`), `BackendSpec`, `discover_backends()`, `backend_spec()`, `build_backend()`, and `BackendRegistry.from_names()`.
   - External deterministic engines (DuckDB, real `ripgrep`/`git`, domain APIs, local CLIs) register via `pyproject.toml` `[project.entry-points."klab.backends"]` and automatically emit typed `backend <name>(OP1, OP2)` capability headers with collision detection against built-ins.
   - **Cross-turn dimensional preservation:** `CommittedReceipt.unit` (hashed into `receipt_hash` when present), `PlanDiff.unit`, `VerifiedTrace.output_units`, `StateBackend`, and `FabricSession` carry physical units across turns so `CALL(backend=state, op=GET, ...)` attaches the preserved unit to its register and blocks cross-turn dimensional errors (e.g., `50 V -> kg to g`) with `COLUMN_DIMENSION_MISMATCH`.
2. **First-Class `klab fabric` Interactive CLI (`src/klab/ir/fabric_cli.py`, `src/klab/cli/main.py`):**
   - Commands: `klab fabric backends`, `klab fabric run`, `klab fabric plan`, `klab fabric apply --plan-hash <hash>`, `klab fabric explain`, and `klab fabric macro {add,list,explain,run}`.
   - Enforces `StepFabricRunner` + Rust `crates/klab-ir`, optional fail-closed Waymark structural veto (`GATE_EXHAUSTED` with zero execution), atomic `FabricSession` persistence (`CommittedReceipt` handles + exact `plan_hash` & `world_seed` binding on `apply` + preserved `state_units`), and **mandatory deterministic `render_canonical_egress`** for every `PLAN_READY` write-approval diff.
3. **Zero-FLOP SSA Macro Crystallization (`src/klab/ir/crystallize.py`):**
   - Uses native `klab.ir` `UnboundVar` (`?param("param")`) parameters and `CALL(backend=macro, op=<NAME>, args=[ ... ])` so every template and flattened expansion parses strictly through Rust `crates/klab-ir` with zero grammar hacks.
   - Enforces SHA-256 content addressing (including `effect`), acyclic DAG cycle rejection (`CYCLIC_MACRO_DAG`), AST-isomorphic deduplication warnings (`AST_ISOMORPHIC_DUPLICATE`), automatic `MUTATING` effect bubbling (with atomic cascading metadata recomputation across transitive dependents on `overwrite=True` and tamper verification on load), `explain --flatten`, and full `APPROVAL_REQUIRED` / `STALE_PLAN` write-guard preservation on 0-FLOP replay.
4. **P1 Semantic Sufficiency Challenge Panel (`src/klab/probes/concordance.py`):**
   - Ships `build_p1_sufficiency_challenge_panel()`, `p1_surface_features()`, `evaluate_p1_two_feature_shortcut()`, and `evaluate_p1_sufficiency_challenge()` (plus per-bit `p_provenance` / `p_sufficiency` / `p_scope` marginals in `score_waymark_candidates`).

---

## 5. Immutable Declarations Added

- [`waymark-rung6b-35m-lexical-base.yaml`](../waymark-rung6b-35m-lexical-base.yaml)
- [`waymark-rung6b-35m.yaml`](../waymark-rung6b-35m.yaml)
- [`xpu-b70-rung6b-wm35m-lexical-4gpu.overlay.yaml`](../xpu-b70-rung6b-wm35m-lexical-4gpu.overlay.yaml)
- [`xpu-b70-rung6b-wm35m-sft.overlay.yaml`](../xpu-b70-rung6b-wm35m-sft.overlay.yaml)
