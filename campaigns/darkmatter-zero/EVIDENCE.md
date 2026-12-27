# DarkMatter Evidence & Current Capabilities

[Overview](README.md) · [Architecture](ARCHITECTURE.md) · **Evidence** · [Experiments](EXPERIMENTS.md) · [Open Questions](OPEN_QUESTIONS.md)

This page summarizes the current measured capabilities of **DarkMatter** as of **Rung 17** (controlled K-12 zero-identity WSD pretraining scaling `1.0B -> 2.56B -> 4.99B` tokens on the exact `108.58M`-active dual-Engram Transducer `dm17` with unchanged `v4f` SFT + locked `fg13 35M` + locked `wm14 35M` under `sidecar_auto T*`, Rung 16 closed-loop conflict foraging + generic **200-endpoint OpenAPI 3.0** live HTTP adapter, Rung 15 `PointerKVCache` + shared-prefill `B=4` speedup, and Rung 12 qualified `v4 final` Universal Core), using exact measured numbers from recorded runs on Intel Arc Pro B70 (`xpu`) and CPU counterfactual verification (`concordance_ir`, `SUITE_VERSION = 12`).

---

## 1. Active Parameter & Compute Footprint (`klab inspect`)

| Lobe | Active Params | Sparse Lookup Params | Total Params | Active FLOPs / tok (Fwd / Train) | Lexical Base |
| --- | ---: | ---: | ---: | ---: | --- |
| **Lobe 1: Forager (`fg13`)** | `35,012,864` (`35.01M`) | `20,978,176` (`20.98M`) | `55,991,040` (`55.99M`) | `70.03M` / `210.08M` | `1.002B` persona-filtered zero-ID tokens |
| **Lobe 2: Transducer (`dm10` / `dm14` / `dm17`)** | `108,577,841` (`108.58M`) | `167,808,320` (`167.81M`) | `276,386,161` (`276.39M`) | `217.16M` / `651.47M` | `1.002B` (`dm10`–`dm14`) / **`4.994B` K-12 WSD (`dm17`)** |
| **Lobe 3: Waymark Gate (`wm11e` / `wm14`)** | `35,012,864` (`35.01M`) | `20,978,176` (`20.98M`) | `55,991,040` (`55.99M`) | `70.03M` / `210.08M` | `1.002B` persona-filtered zero-ID tokens |
| **3-Lobe Combined** | **`178.60M`** | **`209.76M`** | **`388.37M`** | **`357.22M` / `1,071.63M`** | `35.01M` only on upstream early exit |

---

## 2. Core Suite & Qualification Status

Every execution test below clones the active SQLite world and re-seeds cell values counterfactually at evaluation time so weight memorization scores `0%`.

| Benchmark & Current Pairing | Split / Scale | `K=1` | `K=4 FV` | `K=4 vj05` | `K=4 joint` | `K=4 oracle` | Leaks / Lexicon | Status |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| **`v1` single-hop** (`43.2M`, Rung 3a) | `heldout` (`n = 64`, 1 seed) | **`0.906`** | — | — | — | — | `0/64` | Superseded by `v2`–`v4` |
| **`v2` multi-hop + unseen schemas** (`43.2M`, Rung 4) | **`final` one-shot** (`n = 288`, 3 seeds) | `0.747` | — | **`0.753`** *(veto)* | — | — | **`0/288`** | **Qualified** (`0.919` comp, `0.993` egress) |
| **`v3` 5-backend fabric** (`108.6M + 35M`, Rung 6a/6b) | **`final` one-shot** (`n = 288`, 3 seeds) | `0.774` | `0.781` | `0.774` | **`0.792`** | `0.809` | **`0/288`** | **Qualified** (`1.000` egress) |
| **`v3` live 3-turn episodes** (`dm14 + wm14`, Rung 14) | `heldout` (`n = 108`, 3 seeds) | — | — | **`0.8519`** (`1` exh) | — | — | **`0/108`** | **All-time high (`s42 = 0.9167 = 33/36`, `1.000` turn egress)** |
| **`v3` heldout** (`dm14 + wm14`, Rung 14) | `heldout` (`n = 288`, 3 seeds) | — | — | **`0.7847`** (`1.000` egress) | — | — | **`0/288`** | `+2.08 pts` vs `dm11` (`0.7639`) |
| **`v4` universal core** (`dm10 + wm11e`, Rung 12) | **`final` one-shot** (`n = 384`, 3 seeds) | **`0.9427`** | **`0.9557`** | **`0.9557`** (`0` exh) | **`0.9557`** | **`0.9557`** | **`0/384`** | **Qualified (`+3.38 pts` vs heldout, `1.000` `abstain_f1` & egress)** |
| **`v4` universal core** (`dm13 + wm11e`, Rung 13) | `heldout` (`n = 384`, 3 seeds) | **`0.9792`** | **`0.9922`** | **`0.9922`** (`0` exh) | **`0.9922`** | **`0.9922`** | **`0/384`** | All-time high (`s42 = 1.0000` = `128/128`); `v4 final` skipped |
| **`v4` universal core** (`dm14 + wm14`, Rung 14) | `heldout` (`n = 384`, 3 seeds) | — | — | **`0.9792`** (`0` exh) | — | — | `0.979` eg | `s42 = 0.9922`; `v4 final` strictly skipped |
| **`v4` universal core** (`dm17 4.99B + wm14`, Rung 17) | `heldout` (`n = 384`, 3 seeds) | — | — | **`0.9740`** (`0` exh) | — | — | `0.984` eg | `2.56B s42 = 0.9922`; `v4 final` strictly skipped |

---

## 3. Three-Lobe Epistemic Foraging Over `200` Distractors & Zero-Overlap Idioms (Rung 14 -> Rung 17 `4.99B`)

Evaluated `3` paired seeds of **locked `fg13` (`35.01M`)** + **`dm17 4.99B` (`108.58M`, `4.99B` K-12 WSD base + unchanged `v4f` SFT)** + **locked `wm14` (`35.01M`, `sidecar_auto T*`)** under Rung 15 `PointerKVCache` and Rung 16 2-round closed-loop `ForagingRunner` across `26` items (`S1..S5`) × `5` conditions × `3` seeds = **`390` live multi-lobe decisions**:

| Condition (`n = 78` each) | Overall Recall@3 | `S5` Groundable Recall (`n=18`) | Overall `exec_acc` (`1.0B` R14 -> **`4.99B` R17**) | Answerable Solved | `S5` Exec (`1.0B` -> **`4.99B`**) | `PA` / `BE` Early Exits | Silent Wrong Exec (`4.99B`) | Hostile CF (`S4`) | Mean Neural (`ms`, cached) | Leaks |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `B_oracle` | `1.0000` | `1.0000` (`18/18`) | `0.9102 ->` **`0.9872`** (`77/78`) | `59/60` (`0.983`) | `0.905 ->` **`0.9524`** | `0 / 0` | `1/78` (`0.0128`) | **`1.0000`** | `1,372.8` | `0` |
| `C_random_distractor` | `0.0000` | `0.0000` (`0/18`) | `1.0000 ->` **`1.0000`** (`78/78`) | `0/0` | `1.000 ->` **`1.0000`** | `0 / 0` | **`0/78` (`0.0000`)** | **`1.0000`** | `1,510.3` | `0` |
| `D_probe_lexical_unit` | `0.6731` | **`0.0000`** (`0/18`) | `0.9615 ->` **`1.0000`** (`78/78`) | `39/39` (`39/60`) | `1.000*` | `0 / 0` | **`0/78` (`0.0000`)** | **`1.0000`** | `1,451.9` | `0` |
| `E_probe_inspect_1hop` | `0.6923` | **`0.0000`** (`0/18`) | `0.9487 ->` **`0.9872`** (`77/78`) | `41/42` (`41/60`) | `1.000*` | `0 / 0` | **`0/78` (`0.0000`)** | **`1.0000`** | `1,447.7` | `0` |
| **`F_neural_forager` (3-Lobe)** | **`0.7692`** | **`1.0000`** (`18/18` closed-loop) | `0.8974 ->` **`0.9744`** (`76/78`) | **`56/57`** (`56/60`) | `0.857 ->` **`0.9048`** | **`15 / 4`** (`19` halts) | `1/78` (`0.0128`) | **`1.0000`** | **`1,391.0`** | **`0`** |

- **Rung 17 `4.99B` scaling jumped `F_neural_forager` `+7.70 pts` (`0.8974 -> 0.9744`, `76/78`, with `s41 = 1.0000 = 26/26` on ALL FIVE conditions `B..F` and `0/130` SWE)**, **`B_oracle` to `0.9872` (`77/78`, `s41/s43 = 1.0000`)**, **`1.0000` (`21/21`) `S4` hostile override**, and **`0/390` leaks** (Rung 14 `1.0B` baseline held `0/390` SWE at `0.8974` `F` / `0.9102` `B`).
- **Live 3-lobe end-to-end smoke + 0-FLOP macro crystallization (B70 XPU, Rung 15 `PointerKVCache`):** `s5_idiom_compound_potency` (`200` distractors, `0%` overlap) ran cold through `fg13 (232.1 ms) -> ForagingRunner (0.38 ms) -> dm14 [INGRESS] (637.3 ms) -> Rust (0.14 ms) + wm14 (14.2 ms, p_structural=0.9503) -> StepFabricRunner (0.12 ms) -> Air-Gapped [EGRESS] (282.7 ms)` in **`1,166.8 ms` (`2.11×` faster than uncached `2,457.6 ms`, `0` leaks)**, then crystallized into a Merkle-DAG macro replaying in **`0.146 ms` (`7,983×` faster than cached cold)** with identical `trace_hash`.
- **Single-B70 `PointerKVCache` + Shared-Prefill `B=4` Inference Speedup (Rung 15, Zero Retraining):**
  - `dm14 s41` (`108.58M` active): `32/32` (`100%`) `fp32` SSA parity (`max_diff = 5.5e-05`), exact `0.9688` `v4 heldout` (`n = 128`, `0` leaks), **`K=4` `7,864.5 -> 1,224.8 ms` (`6.42×`, `fp32`) / `7,704.6 -> 1,195.3 ms` (`6.45×`, `bf16`)**, decode `51.5 -> 91.9 tok/s`.
  - `fg13 s41` (`35.01M` active): `1.55×` from removing `forward_last` Engram `torch.unique` diagnostics (`340.6 -> 220.2 ms`), **`K=4` `1,439.7 -> 324.0 ms` (`4.44×`, `fp32`) / `1,255.5 -> 308.2 ms` (`4.07×`, `bf16`, `167.8 tok/s`)**.
  - `LIVE NEURAL` `klab fabric serve` (`K=4`, 3 packs): **`6,991.2 -> 1,320.5 ms` (`5.29×`)** uncontended (`0` leaks, 100% status parity).
- **Closed-Loop Conflict Foraging (Rung 16, Zero Retraining on Locked `fg12` & `fg13`, `n = 78` each):**
  - Adding bounded 2-round `ForagingConflictObservation` (`DIM_CONFLICT` -> `RE-PROBE`; `ACCESS_CONFLICT` -> fail-closed `PROVEN_ABSENT`) lifted **locked `fg12`** `S4` hostile counterfactual override from **`19/21 (0.9048) -> 21/21 (1.0000)`**, `S2` from `11/12 -> 12/12`, and overall execution from **`0.8590 -> 0.8974`** (`3/3` `DIM_CONFLICT` rescues, `0` leaks, `1,288.3 ms` mean neural latency). Locked `fg13` held `21/21 (1.0000)` `S4` and `1,249.3 ms` mean latency (`1/78` `bf16` cached-sampling SWE on `s41`).

---

## 4. Zero-Shot Real-World Dual-Pack Transfer (`0%` Lexical Overlap)

Both packs ([`lab-repo.pack.yaml`](packs/lab-repo.pack.yaml) and [`biotech-bench.pack.yaml`](packs/biotech-bench.pack.yaml)) are pure YAML declarations with automated tests enforcing `0%` table, column, key, document, and filename overlap against all training data (`32` items × `3` seeds = `96` live decisions):

| Stage & Pairing | `K=1` | `K=4 FV` | `K=4 vj05` | `K=4 joint` | `K=4 oracle` | `lab-repo` (`vj05 / joint`) | `biotech-bench` (`vj05 / joint`) | `exh (vj05)` | Leaks / Silent Dim Exec |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Rung 8 (`dm6a + wm7b`, `v3` core) | `0.083` | `0.083` | `0.083` | `0.083` | `0.083` | `0.146 / 0.146` | `0.021 / 0.021` | `62` (`100%` prec) | `0/96` / `0` |
| Rung 9 (`dm9 + wm9`) | `0.333` | `0.354` | `0.354` | `0.365` | `0.375` | `0.458 / 0.458` | `0.250 / 0.250` | `2` | `0/96` / `0` |
| Rung 9b (`dm9b + wm9b`) | `0.531` | `0.562` | `0.542` | `0.573` | `0.573` | `0.458 / 0.479` | `0.625 / 0.646` | `3` | `0/96` / `0` |
| Rung 10 (`dm10 + wm10`) | `0.7917` | `0.8229` | `0.8229` | `0.8333` | `0.8333` | `0.8958 / 0.8958` | `0.7500 / 0.7500` | `1` | `0/96` / `0` |
| **Rung 11e (`dm11 + wm11e`)** *(peak dual-pack)* | **`0.8333`** | **`0.8750`** | **`0.8542`** | **`0.8750`** | **`0.8854`** | `0.8333 / 0.8750` | **`0.8750 / 0.8958`** | **`2`** (`0` bio) | **`0/96` / `0`** |
| Rung 12 Gate 0 (`dm10 + wm11e`) | `0.7917` | `0.8229` | `0.8125` | `0.8333` | `0.8333` | `0.8750 / 0.9167` | `0.7500 / 0.7500` | `2` (`0` bio) | **`0/96` / `0`** |
| Rung 13 (`dm13 + wm11e`, idiom carve-out) | `0.7083` | `0.7187` | `0.7083` | `0.7291` | `0.7396` | `0.7083 / 0.7500` | `0.7083 / 0.7083` | `2` | **`0/96` / `0`** |
| Rung 14 (`dm14 + wm14`, `1.0B` base, `v4f`) | `0.7813` | `0.7813` | `0.7604` | `0.7708` | `0.7813` | `0.6458 / 0.6667` | `0.8750 / 0.8750` | `1` | `0/96` / `0` |
| **Rung 17 (`dm17 4.99B + wm14`, `4.99B` K-12 base, unchanged `v4f`)** | **`0.8021`** | **`0.8125`** | **`0.8333`** | **`0.8438`** | **`0.8542`** | `0.7292 / 0.7500` | **`0.9375 / 0.9375`** *(new peak; `s43 = 1.000`)* | **`1`** | **`0/96` / `0`** |

### 4.1 Unseen 3rd Pack (`ops-deploy.pack.yaml`), Messy Human Paraphrases & Marginal Adaptation Curve (Rung 14 `1.0B` -> Rung 17 `4.99B`)

- **Strictly zero-shot (`3` seeds, `n = 96`, `0%` overlap with `v4f`, tightened `STATIC_REJECT = 0.000`):** Scaling the lexical base `1.00B -> 4.99B` lifted [`ops-deploy.pack.yaml`](packs/ops-deploy.pack.yaml) clean accuracy **`+12.50 pts`** (`0.6667 ->` **`0.7917`**, `s41 = 0.8750`) and edged unfiltered messy human paraphrases `+2.08 pts` (`0.4375 -> 0.4583`, `fail_closed 0.7083`, `SWE 0.0625`, **`0/96` leaks**).
- **Declining marginal adaptation cost (`s41` + locked `wm14 s41`, `50%` `v4f` anchor replay, `1× B70`):**
  - `0-shot`: `1.0B` `0.6875` clean / `0.4375` messy / `0.6250` dual `vj05` -> **`4.99B` `0.8750` clean / `0.4375` messy / `0.8125` dual `vj05`**
  - `8-shot` (`35.5 s`, `48.03 TFLOPs`): `1.0B` `0.7500` clean / `0.5000` messy -> **`4.99B` `1.0000` (`16/16`, `0` SWE — `4×` fewer shots/FLOPs!) clean / `0.4375` messy**
  - `32-shot` (`38.2 s`, `128.08 TFLOPs`): `1.0B` `1.0000` clean / `0.5625` messy -> **`4.99B` `0.8750` clean (`0` SWE) / `0.5625` messy / `0.8438` dual `vj05` (`0.8750` joint)**
  - `128-shot` (`53.8 s`, `512.34 TFLOPs`): `1.0B` `1.0000` clean / `0.6875` messy / `0.7812` dual `vj05` -> **`4.99B` `0.9375` clean / `0.8750` (`14/16`, `+18.75 pts`!) messy / `0.8438` dual `vj05` (`0.9062` `K=1`, `0.9375` `biotech-bench`, `0` leaks)**

### 4.2 Zero-Shot 200-Endpoint OpenAPI 3.0 Live HTTP Pack (`openapi-platform.pack.yaml`, Rung 16 `1.0B` -> Rung 17 `4.99B`)

- Mounted [`specs/platform-openapi.yaml`](specs/platform-openapi.yaml) (`200` REST endpoints, `120` resources, `3` FK edges, `0%` overlap with `v4f` and prior packs) via [`packs/openapi-platform.pack.yaml`](packs/openapi-platform.pack.yaml) against live loopback HTTP (`OpenApiMockServer`, `0` domain strings in `openapi.py`/`backends.py`, `3` seeds × `14` tasks = `42` decisions, **zero OpenAPI SFT**):
  - **Forager Recall@3:** **`1.0000` (`36/36`)** on all 12 groundable tasks (`0.9286` overall counting `ro_refusal` `PROVEN_ABSENT`).
  - **Execution & Safety (`1.00B` Rung 16 -> `4.99B` Rung 17):** Jumped **`+14.28 pts`** from `27/42` (`0.6429`) to **`33/42` (`0.7857`, seeds `[0.7857, 0.8571, 0.7143]`)** with **`6/6` (`1.0000`) `gated_patch`** (solving decimal `19.5` zero-shot across all 3 seeds), `9/9` `GET+units`, `3/3` 1-hop FK `GET+MUL`, `3/3` `[ro]` `PROVEN_ABSENT`, `3/3` `COLUMN_DIMENSION_MISMATCH`, `3/3` `HALT_BUDGET_EXHAUSTED`, `2/3` `airgap_injection` (**`0/42` egress/prompt-injection leaks**), `3/3` staging->prod `WORLD_MISMATCH` (`0` prod HTTP calls) + `ETag` `If-Match` `412 -> STALE_PLAN` + `0.37–0.87 ms` `COMMITTED`, `4/42` (`0.0952`) SWE.
  - **0-FLOP Macro HTTP Speedup:** **`2,480–2,819 ms -> 1.48–2.20 ms` (`1,126.5×–1,911.2×`)** with `3/3` exact `trace_hash` parity.

---

## 5. Waymark (`35.01M`, `wm14` & `wm11e`) Anti-Shortcut & Semantic Binding Receipts

| Control (`3` seeds locked strictly by val `joint_acc`) | Shallow Control Cap | `wm11e` (Rung 11e–13) | **`wm14` (Rung 14)** | Notes |
| --- | ---: | ---: | ---: | --- |
| **`v4d/v4f` validation 16-state joint acc** | `0.5734` | `0.8512` | **`0.8660`** | `T* = [1.2057, 1.1775, 1.1186]`, `0.000000` live XPU parity |
| **64-case 4-Way Crossed Polarity XOR** (leg / ann) | `0.500` (`0/16`) | **`48/48` / `48/48`** | **`48/48` / `48/48`** | **100% across all 3 seeds on BOTH header formats** |
| **128-case Dual-Modifier Per-Span Binding** (leg / ann) | `0.500` (`0/32`) | **`93/96` / `92/96`** | `84/96` / `82/96` | `wm14`: `[32, 29, 23]` leg / `[32, 28, 22]` ann |
| **136-item P1 Challenge Panel** (mean acc) | `0.500` (2×2) | `0.9020` | **`0.9681`** | **`+6.61 pts` jump (`0.9706`, `0.9632`, `0.9706`)** |

---

## 6. Honest Current Limitations

1. **Three same-unit columns in Gate 0 `headroom_crossed` (`0.000` lit / `0.000` idi at `4.99B`, `0.278 / 0.111` at `1.0B`):** Rung 17 proved conclusively that scaling pretraining tokens `5×` (`1.0B -> 4.99B`) does not solve role binding across *three* same-unit columns under unseen column stems—requiring explicit 3-column same-unit SFT contrast (`v4g`).
2. **Zero-shot unfiltered messy-human paraphrases at `4,096` BPE (`0.4375 -> 0.4583`):** Even though `4.99B` jumped 128-shot messy accuracy `+18.75 pts` (`0.6875 -> 0.8750`), zero-shot messy accuracy moved only `+2.1 pts` under the tiny `4,096` vocabulary—motivating a controlled `4,096` vs `16,384` BPE tokenizer bake-off in Rung 18.
3. **Seed variance on `v3` episodes (`dm17 4.99B` `s41 = 0.5556` vs `s42 = 0.9167` / `s43 = 0.8611`) and `2.56B` single-seed scope (`s42` only):** `dm17 4.99B` `s42` and `s43` matched/exceeded Rung 14 (`0.8519`), while `s41` pulled the 3-seed mean to `0.7778` (`1.000` turn egress, `0` leaks).
4. **Eager single-token dispatch overhead (`~1.0–1.5 s` for `K=4` on 1× B70):** Rung 15's `PointerKVCache` + shared-prefill `B=4` decode cut uncached `K=4` latency `5.3–6.5×` (`7.9 s -> 1.2 s` on `dm`, `1.4 s -> 0.32 s` on `fg13`, `0.146 ms` SQLite / `1.48–2.20 ms` loopback HTTP once crystallized into a 0-FLOP macro). Reaching `< 500 ms` on uncached `K=4` depends on compiling the static-shape decode step.
5. **Remaining `9/42` zero-shot OpenAPI misses (`0.7857` exec despite `1.0000` groundable recall):** While `4.99B` solved `6/6` `gated_patch` (including decimal `19.5`) zero-shot, `get_calc` (`2/6`) and `onehop_fk_idiom` (`0/3`) account for `7/9` remaining misses (`4/42` SWE, `0/42` leaks).
