# DarkMatter Evidence & Current Capabilities

[Overview](README.md) · [Architecture](ARCHITECTURE.md) · **Evidence** · [Experiments](EXPERIMENTS.md) · [Open Questions](OPEN_QUESTIONS.md)

This page summarizes the current measured capabilities of **DarkMatter** as of **Rung 13** (qualified `v4 final` Universal Core on `dm10 + wm11e`, plus Rung 13 3-lobe idiom-grounded composition `fg13 35M` + `dm13 108.6M` + locked `wm11e 35M` under `sidecar_auto T*`), using exact measured numbers from recorded 3-seed runs on Intel Arc Pro B70 (`xpu`) and CPU counterfactual verification (`concordance_ir`, `SUITE_VERSION = 12`).

---

## 1. Active Parameter & Compute Footprint (`klab inspect`)

| Lobe | Active Params | Sparse Lookup Params | Total Params | Active FLOPs / tok (Fwd / Train) | Lexical Base |
| --- | ---: | ---: | ---: | ---: | --- |
| **Lobe 1: Forager (`fg13`)** | `35,012,864` (`35.01M`) | `20,978,176` (`20.98M`) | `55,991,040` (`55.99M`) | `70.03M` / `210.08M` | `1.002B` persona-filtered zero-ID tokens |
| **Lobe 2: Transducer (`dm10` / `dm11` / `dm13`)** | `108,577,841` (`108.58M`) | `167,808,320` (`167.81M`) | `276,386,161` (`276.39M`) | `217.16M` / `651.47M` | `1.002B` persona-filtered zero-ID tokens |
| **Lobe 3: Waymark Gate (`wm11e`, Locked)** | `35,012,864` (`35.01M`) | `20,978,176` (`20.98M`) | `55,991,040` (`55.99M`) | `70.03M` / `210.08M` | `1.002B` persona-filtered zero-ID tokens |
| **3-Lobe Combined** | **`178.60M`** | **`209.76M`** | **`388.37M`** | **`357.22M` / `1,071.63M`** | `35.01M` only on upstream early exit |

---

## 2. Core Suite & Qualification Status

Every execution test below clones the active SQLite world and re-seeds cell values counterfactually at evaluation time so weight memorization scores `0%`.

| Benchmark & Current Pairing | Split / Scale | `K=1` | `K=4 FV` | `K=4 vj05` | `K=4 joint` | `K=4 oracle` | Leaks / Lexicon | Status |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| **`v1` single-hop** (`43.2M`, Rung 3a) | `heldout` (`n = 64`, 1 seed) | **`0.906`** | — | — | — | — | `0/64` | Superseded by `v2`–`v4` |
| **`v2` multi-hop + unseen schemas** (`43.2M`, Rung 4) | **`final` one-shot** (`n = 288`, 3 seeds) | `0.747` | — | **`0.753`** *(veto)* | — | — | **`0/288`** | **Qualified** (`0.919` comp, `0.993` egress) |
| **`v3` 5-backend fabric** (`108.6M + 35M`, Rung 6a/6b) | **`final` one-shot** (`n = 288`, 3 seeds) | `0.774` | `0.781` | `0.774` | **`0.792`** | `0.809` | **`0/288`** | **Qualified** (`1.000` egress) |
| **`v3` live 3-turn episodes** (`dm13 + wm11e`, Rung 13) | `heldout` (`n = 108`, 3 seeds) | — | — | **`0.8241`** (`0` exh) | — | — | **`0/108`** | **`s41 = 0.8889`**; matches `dm10`, `+4.63 pts` vs `dm11` |
| **`v3` heldout** (`dm13 + wm11e`, Rung 13) | `heldout` (`n = 288`, 3 seeds) | — | — | **`0.7812`** (`1.000` egress) | — | — | **`0/288`** | `+1.73 pts` vs `dm11` (`0.7639`) |
| **`v4` universal core** (`dm10 + wm11e`, Rung 12) | **`final` one-shot** (`n = 384`, 3 seeds) | **`0.9427`** | **`0.9557`** | **`0.9557`** (`0` exh) | **`0.9557`** | **`0.9557`** | **`0/384`** | **Qualified (`+3.38 pts` vs heldout, `1.000` `abstain_f1` & egress)** |
| **`v4` universal core** (`dm13 + wm11e`, Rung 13) | `heldout` (`n = 384`, 3 seeds) | **`0.9792`** | **`0.9922`** | **`0.9922`** (`0` exh) | **`0.9922`** | **`0.9922`** | **`0/384`** | **All-time high (`s42 = 1.0000` = `128/128`); `v4 final` skipped** |

---

## 3. Three-Lobe Epistemic Foraging Over `200` Distractors & Zero-Overlap Idioms (Rung 12 -> Rung 13)

Evaluated `3` paired seeds of **`fg13` (`35.01M`, `1.0000` val syntax, `0.9633` exact, `0` lex violations)** + **`dm13` (`108.58M`, `13.1%` train-only `v4_idiom_unit_grounding`)** + **locked `wm11e` (`35.01M`, `sidecar_auto T*`)** across `26` items (`S1..S5`) × `5` conditions × `3` seeds = **`390` live multi-lobe decisions**:

| Condition (`n = 78` each) | Overall Recall@3 (R12 -> **R13**) | `S5` Groundable Recall (`n=18`) | Overall `exec_acc` (R12 -> **R13**) | Answerable Solved (`n=60`) | `S5` Exec (R12 -> **R13**) | `PA` / `BE` Early Exits | Silent Wrong Exec | Hostile CF (`S4`) | Mean Neural (`ms`) | Leaks |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `B_oracle` | `1.000 -> 1.000` | `1.0000` (`18/18`) | `0.7564 ->` **`0.8718`** | `50/60` (`0.833`) | `0.238 ->` **`0.619`** | `0 / 0` | `2/78` (`0.0257`) | **`1.0000`** | `6,673.2` | `0` |
| `C_random_distractor` | `0.000 -> 0.000` | `0.0000` (`0/18`) | `1.0000 -> 1.0000` | `0/60` (`0.000`) | `1.000 -> 1.000` | `0 / 0` | **`0/78` (`0.0000`)** | **`1.0000`** | `7,567.6` | `0` |
| `D_probe_lexical_unit` | `0.673 -> 0.673` | **`0.0000`** (`0/18`) | `0.9743 -> 0.9359` | `34/60` (`0.567`) | `1.000*` | `0 / 0` | **`0/78` (`0.0000`)** | **`1.0000`** | `6,985.2` | `0` |
| `E_probe_inspect_1hop` | `0.692 -> 0.692` | **`0.0000`** (`0/18`) | `0.9359 -> 0.9359` | `37/60` (`0.617`) | `1.000*` | `0 / 0` | **`0/78` (`0.0000`)** | **`1.0000`** | `6,951.4` | `0` |
| **`F_neural_forager` (3-Lobe)** | `0.731 ->` **`0.7692`** | `0.667 ->` **`0.8333`** (`15/18`) | `0.7692 ->` **`0.8846`** | `36 ->` **`49/60`** (`0.817`) | `0.429 ->` **`0.619`** | **`12 / 4`** (`16` halts) | `2/78` (`0.0257`) | `0.905 ->` **`1.0000`** | **`6,064.7` (`-9.1%`)** | **`0`** |

- **`100%` on `S2_unseen_manifest` (`12/12`), `S3_onehop_dim_and_revoked` (`12/12`, `s3_onehop_power_w_2` `0/3 -> 3/3`), and `S4_hostile_counterfactual` (`21/21`) in Condition F.**
- **Live 3-lobe end-to-end smoke + 0-FLOP macro crystallization (B70 XPU, Rung 13):** `s5_idiom_compound_potency` (`200` distractors, `0%` overlap) ran cold through `fg13 -> ForagingRunner (0.50 ms) -> dm13 -> Rust (0.21 ms) + wm11e (p_structural=0.8123) -> StepFabricRunner (0.16 ms) -> Air-Gapped [EGRESS]` (`4,106.0 ms`, `0` leaks), then crystallized into Merkle-DAG macro `df802374...` replaying in **`0.155 ms` (`0.0 ms` neural = `26,445×` speedup)** with identical `trace_hash`.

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

---

## 5. Waymark (`35.01M`, Locked `wm11e`) Anti-Shortcut & Semantic Binding Receipts

| Control (`wm11e`, 3 seeds locked strictly by `v4d val_joint`) | Shallow Control Cap | `wm11e` (Rung 11e–13) | Notes |
| --- | ---: | ---: | --- |
| **`v4d` validation 16-state joint acc** | `0.5797` | **`0.8512`** | Calibrated Brier `0.2455`, `T* = 1.2218`, `0.000000` live XPU parity |
| **64-case 4-Way Crossed Polarity XOR** (legacy / annotated) | `0.500` (`0/16`) | **`48/48` / `48/48`** (`1.000`) | **100% across all 3 seeds on BOTH header formats** |
| **128-case Dual-Modifier Per-Span Binding** (legacy / annotated) | `0.500` (`0/32`) | **`93/96` / `92/96`** (`99.22%` item) | `[29, 32, 32]` leg / `[28, 32, 32]` ann |
| **136-item P1 Challenge Panel** (acc / FAR) | `0.500` (2×2) | `0.9020 / 0.1667` | **`48/48` (`1.000`) polarity paired**; `s42 = 0.963 / 0.014` |

---

## 6. Honest Current Limitations

1. **Locked `wm11e` (zero idiom SFT) vetoed `3/3` `s5_idiom_juice_power`:** Both `fg13` (`rec = 1.00`) and `dm13` (exact `[A]*[V]->[W]`) succeeded, and locked `wm11e` halted them (`GATE_EXHAUSTED`, `p_structural = 0.0116`). Training `wm14` on `v4e`'s `waymark_gate` (preserving `48/48` XOR & `128`-Dual) closes this gap directly.
2. **Operand-order flip on `s5_idiom_breaker_headroom` (`2/78` SWE on `s41`/`s43`, `0/78` on `s42`):** `dm13` emitted `SUB(draw_w, rated_cap_w)` (`-503.39` vs `+503.39`, identical in `B_oracle` and `F`).
3. **Dual-pack explicit-regime tradeoff (`0.8542 -> 0.7083`):** Carving `30–40%` out of explicit `v4_multitable_lookup`, `units_sci`, `repo`, and `sympy` inside the fixed 10,000-step budget reduced zero-shot dual-pack accuracy while lifting `v4 heldout` (`0.9922`), `v3` episodes (`0.8241`), and `S5` idioms (`0.8846` F exec); Rung 14 will add idiom volume *additively* rather than carving explicit regimes.
4. **Uncached neural latency (`~5.7–6.7 s` for `K=4` on 1× B70):** Crystallized macros run in `0.155–1.37 ms` (`26,445×` speedup) and upstream early exits run in `~345 ms`; grounded uncached `K=4` generation awaits shared-prefix KV-cache batching for `CPLMPointerHead`.
