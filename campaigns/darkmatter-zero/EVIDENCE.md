# DarkMatter Evidence & Current Capabilities

[Overview](README.md) · [Architecture](ARCHITECTURE.md) · **Evidence** · [Experiments](EXPERIMENTS.md) · [Open Questions](OPEN_QUESTIONS.md)

This page summarizes the current measured capabilities of **DarkMatter** as of **Rung 12** (qualified `v4 final` Universal Core on `dm10 + wm11e`, plus 3-lobe Epistemic Foraging composition `fg12 35M` + `dm11 108.6M` + `wm11e 35M` under `sidecar_auto T*`), using exact measured numbers from recorded 3-seed runs on Intel Arc Pro B70 (`xpu`) and CPU counterfactual verification (`concordance_ir`, `SUITE_VERSION = 12`).

---

## 1. Active Parameter & Compute Footprint (`klab inspect`)

| Lobe | Active Params | Sparse Lookup Params | Total Params | Active FLOPs / tok (Fwd / Train) | Lexical Base |
| --- | ---: | ---: | ---: | ---: | --- |
| **Lobe 1: Forager (`fg12`)** | `35,012,864` (`35.01M`) | `20,978,176` (`20.98M`) | `55,991,040` (`55.99M`) | `70.03M` / `210.08M` | `1.002B` persona-filtered zero-ID tokens |
| **Lobe 2: Transducer (`dm10` / `dm11`)** | `108,577,841` (`108.58M`) | `167,808,320` (`167.81M`) | `276,386,161` (`276.39M`) | `217.16M` / `651.47M` | `1.002B` persona-filtered zero-ID tokens |
| **Lobe 3: Waymark Gate (`wm11e`)** | `35,012,864` (`35.01M`) | `20,978,176` (`20.98M`) | `55,991,040` (`55.99M`) | `70.03M` / `210.08M` | `1.002B` persona-filtered zero-ID tokens |
| **3-Lobe Combined** | **`178.60M`** | **`209.76M`** | **`388.37M`** | **`357.22M` / `1,071.63M`** | `35.01M` only on upstream early-exit |

---

## 2. Core Suite & Qualification Status

Every execution test below clones the active SQLite world and re-seeds cell values counterfactually at evaluation time so weight memorization scores `0%`.

| Benchmark & Current Pairing | Split / Scale | `K=1` | `K=4 FV` | `K=4 vj05` | `K=4 joint` | `K=4 oracle` | Leaks / Lexicon | Status |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| **`v1` single-hop** (`43.2M`, Rung 3a) | `heldout` (`n = 64`, 1 seed) | **`0.906`** | — | — | — | — | `0/64` | Superseded by `v2`–`v4` |
| **`v2` multi-hop + unseen schemas** (`43.2M`, Rung 4) | **`final` one-shot** (`n = 288`, 3 seeds) | `0.747` | — | **`0.753`** *(veto)* | — | — | **`0/288`** | **Qualified** (`0.919` comp, `0.993` egress) |
| **`v3` 5-backend fabric** (`108.6M + 35M`, Rung 6a/6b) | **`final` one-shot** (`n = 288`, 3 seeds) | `0.774` | `0.781` | `0.774` | **`0.792`** | `0.809` | **`0/288`** | **Qualified** (`1.000` egress) |
| **`v3` live 3-turn episodes** (`dm10 + wm11e`, Rung 12) | `heldout` (`n = 108`, 3 seeds) | — | — | **`0.8241`** (`0` exh) | — | — | **`0/108`** | **Cleared Gate 2 (`>= 0.78`)** |
| **`v4` universal core** (`dm10 + wm11e`, Rung 12) | `heldout` (`n = 384`, 3 seeds) | `0.9167` | `0.9219` | **`0.9219`** (`0` exh) | `0.9219` | `0.9245` | **`0/384`** | **Cleared Gate 1 (`>= 0.92`); `6/6` passed** |
| **`v4` universal core** (`dm10 + wm11e`, Rung 12) | **`final` one-shot** (`n = 384`, 3 seeds) | **`0.9427`** | **`0.9557`** | **`0.9557`** (`0` exh) | **`0.9557`** | **`0.9557`** | **`0/384`** | **Qualified (`+3.38 pts` vs heldout, `1.000` `abstain_f1` & egress)** |
| **`v4` universal core** (`dm11 + wm11e`, Rung 11e) | `heldout` (`n = 384`, 3 seeds) | `0.9557` | **`0.9688`** | **`0.9688`** (`0` exh) | **`0.9688`** | `0.9688` | **`0/384`** | Higher zero-shot dual-pack (`0.8750` joint); used in Gate 3 3-lobe assay |

### One-Shot `v4 final` Qualification by Capability Slice (`dm10 + wm11e`, `n = 384`, `0` Exhaustions)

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

---

## 3. Zero-Shot Real-World Dual-Pack Transfer (`0%` Lexical Overlap)

Both packs ([`lab-repo.pack.yaml`](packs/lab-repo.pack.yaml) and [`biotech-bench.pack.yaml`](packs/biotech-bench.pack.yaml)) are pure YAML declarations with automated tests enforcing `0%` table, column, key, document, and filename overlap against all training data (`32` items × `3` seeds = `96` live decisions):

| Stage & Pairing | `K=1` | `K=4 FV` | `K=4 vj05` | `K=4 joint` | `K=4 oracle` | `lab-repo` (`vj05 / FV`) | `biotech-bench` (`vj05 / FV`) | `exh (vj05)` | Leaks / Silent Dim Exec |
| --- | ---: | ---: | ---: | ---: | ---: | --- | --- | ---: | --- |
| Rung 8 (`dm6a + wm7b`, `v3` core) | `0.083` | `0.083` | `0.083` | `0.083` | `0.083` | `0.146 / 0.146` | `0.021 / 0.021` | `62` (`100%` prec) | `0/96` / `0` |
| Rung 9 (`dm9 + wm9`) | `0.333` | `0.354` | `0.354` | `0.365` | `0.375` | `0.458 / 0.458` | `0.250 / 0.250` | `2` | `0/96` / `0` |
| Rung 9b (`dm9b + wm9b`) | `0.531` | `0.562` | `0.542` | `0.573` | `0.573` | `0.458 / 0.479` | `0.625 / 0.646` | `3` | `0/96` / `0` |
| Rung 10 (`dm10 + wm10`) | `0.7917` | `0.8229` | `0.8229` | `0.8333` | `0.8333` | `0.8958 / 0.8958` | `0.7500 / 0.7500` | `1` | `0/96` / `0` |
| Rung 11e (`dm11 + wm11e`) | **`0.8333`** | **`0.8750`** | **`0.8542`** | **`0.8750`** | **`0.8854`** | `0.8333 / 0.8542` *(joint `0.8750`)* | **`0.8750 / 0.8958`** | **`2`** (`0` on bio) | **`0/96` / `0`** |
| **Rung 12 Gate 0 (`dm10 + wm11e`)** | `0.7917` | `0.8229` | `0.8125` | `0.8333` | `0.8333` | `0.8750 / 0.8958` *(joint `0.9167`)* | `0.7500 / 0.7500` | `2` (`0` on bio) | **`0/96` / `0`** |

- **`10.5×` zero-shot execution gain (`0.083 -> 0.8750 FV` & `4-bit joint`, `0.8542 vj05` on `dm11 + wm11e`)** across two real multi-table packs with zero vertical Python and zero fine-tuning on either domain.

---

## 4. Waymark (`35.01M`) Anti-Shortcut & Semantic Binding Receipts (`wm11e`)

Every Waymark release is tested against permanent shallow shortcut baselines (`prompt_blind_ir_only = 0.5797`, `candidate_blind_prompt_only = 0.5517` on `26,435` `v4d` validation triples) and three out-of-distribution binding panels with `0%` template or clause overlap:

| Control (`wm11e`, 3 seeds locked strictly by `v4d val_joint`) | Shallow Control Cap | `wm11b` (Rung 11b) | `wm11c` (Rung 11c) | **`wm11e` (Rung 11e / 12)** | Notes |
| --- | ---: | ---: | ---: | ---: | --- |
| **`v4d` validation 16-state joint acc** | `0.5797` | `0.8670` | `0.8516` | **`0.8512`** | Calibrated Brier `0.2455`, `T* = 1.2218`, `0.000000` live XPU parity |
| **64-case 4-Way Crossed Polarity XOR** (legacy / annotated) | `0.500` (`0/16`) | `29/48` / `27/48` | `48/48` / `48/48` | **`48/48` / `48/48`** (`1.000`) | **100% across all 3 seeds on BOTH header formats** |
| **128-case Dual-Modifier Per-Span Binding** (legacy / annotated) | `0.500` (`0/32`) | `95/96` / `96/96` | `95/96` / `95/96` | **`93/96` / `92/96`** (`99.22%` item) | `[29, 32, 32]` leg / `[28, 32, 32]` ann |
| **136-item P1 Challenge Panel** (acc / FAR) | `0.500` (2×2) | `0.9265 / 0.1343` | `0.9167 / 0.1528` | `0.9020 / 0.1667` | **`48/48` (`1.000`) polarity paired**; `s42 = 0.963 / 0.014` |

---

## 5. Three-Lobe Epistemic Foraging Over `200` Distractors & Zero-Overlap Idioms (Rung 12)

Evaluated `3` paired seeds of **`fg12` (`35.01M`, `1.0000` val syntax, `0.9617` val exact, `0` lexicon violations)** composed via serialized interfaces with locked `dm11` (`108.58M`) and locked `wm11e` (`35.01M`, `sidecar_auto T*`) across `26` items (`S1..S5`) × `5` conditions × `3` seeds = **`390` live multi-lobe decisions**:

| Condition (`n = 78` each) | Overall Recall@3 | `S5` Groundable Recall (`n=18`) | Overall `exec_acc` | `PA` / `BE` Early Exits | Silent Wrong Exec | Hostile CF (`S4`) | Mean Neural (`ms`) | Leaks |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `B_oracle` | `1.0000` | `1.0000` | `0.7564` | `0 / 0` | `1/78` (`0.0128`) | `1.0000` | `6,314.3` | `0` |
| `C_random_distractor` | `0.0000` | `0.0000` | `1.0000` | `0 / 0` | **`0/78` (`0.0000`)** | `1.0000` | `6,422.8` | `0` |
| `D_probe_lexical_unit` | `0.6731` | **`0.0000`** (`0/18`) | `0.9743` | `0 / 0` | **`0/78` (`0.0000`)** | `1.0000` | `6,047.5` | `0` |
| `E_probe_inspect_1hop` | `0.6923` | **`0.0000`** (`0/18`) | `0.9359` | `0 / 0` | **`0/78` (`0.0000`)** | `1.0000` | `5,951.3` | `0` |
| **`F_neural_forager` (3-Lobe)** | **`0.7308`** | **`0.6667`** (`12/18`) | `0.7692` | **`12 / 8`** (`20` halts) | `1/78` (`0.0128`) | `0.9047` | **`5,115.5` (`-19.0%`)** | **`0`** |

- **Zero-overlap idiom grounding (`0%` prompt/target overlap):** Pure lexical `PROBE` (D) and lexical + 1-hop `INSPECT` (E) scored **`0/18` (`0.0000`)** groundable `S5` recall; `fg12` + `INSPECT` (F) grounded **`12/18` (`0.6667`)** across `200+` tables (including 1-hop `[A] + [V] -> [W]`) and beat `B_oracle` on `S5` `exec_acc` (`0.429` vs `0.238`).
- **Compute-aware upstream early-exit:** Halting `20/78` (`25.6%`) queries in Lobe 1 (`12/12` `PROVEN_ABSENT` on revoked backends + `8` `HALT_BUDGET_EXHAUSTED` including `3/3` ungroundable acoustic queries) bypassed Lobe 2 and Lobe 3 completely (`0` downstream FLOPs, `~343.6 ms` vs `~6,314 ms` = `18.4×` faster on halted queries), cutting total mean neural latency **`-19.0%`** across the suite.

### Live Dual-Pack Cold-Resume Brain Transplant & 0-FLOP Macros (B70 XPU, Rung 11)
- **Zero chat replay across neural lobe swap (`dm11 s41 + wm11 s41` -> full unload & KV wipe -> `dm11 s43 + wm11 s42`):** Both `lab-repo` and `biotech-bench` (with `backend fts` active) executed Turn 1 commits and Turn 2 unit-preserved `state.GET` chains cleanly while enforcing `READ_ONLY_TABLE` and `WORLD_MISMATCH`.
- **0-FLOP macro crystallization speedup:** Live `K=4` XPU query (`9,763.5 ms`, `0.45 ms` Rust check) -> crystallized Merkle-DAG macro replay **`1.369 ms` (`0.0 ms` neural = `7,132×` speedup)**.

---

## 6. Honest Current Limitations

1. **Lobe 2 (`dm11`) lacks zero-overlap idiom SFT (`S5` execution gap):** Even under `B_oracle` (100% target recall), locked `dm11` solved only `2/18` groundable `S5` items (`0.238` overall `S5` exec) and caused the sole `1/78` (`0.0128`) silent wrong execution (`s41` `s5_idiom_breaker_headroom` in both `B_oracle` and `F`; seeds `42`/`43` had `0.0000` SWE). Lobe 1 grounded the tables; Lobe 2 needs split-disjoint idiom-to-column lowering coverage.
2. **Deceptive-identifier `dims` inference in `fg12` (`2/21` `S4` misses, `0` wrong writes):** On hostile `s4b_inverted_rw_write` (`read_cache.mass_tag` bound to `[nM]`), `fg12` `s42`/`s43` inferred `dims=[ kDa ]` from the column name `mass_tag` and halted safely via `HALT_BUDGET_EXHAUSTED` (`0` wrong writes). Teaching `fg12` to emit `dims=[]` when a prompt names an explicit table/column without a physical unit (and distinguishing `mg/mL` / `kDa` from `nM` on the remaining `2/6` `S5` bio items) closes both gaps.
3. **Uncached neural latency (`~4.8–6.4 s` for `K=4` on 1× B70):** Crystallized macros run in `~1.0–1.4 ms`, and upstream early-exit runs in `~343 ms`, while grounded uncached `K=4` generation awaits shared-prefix KV-cache batching for `CPLMPointerHead`.
4. **Remaining zero-shot dual-pack misses (`12/96` at `FV` on `dm11 + wm11e`):** Concentrated in `biotech-bench:lookup_units_bio` (`3/6`) and `dim_mismatch_trap` (`1/3`, `0` silent executions).
