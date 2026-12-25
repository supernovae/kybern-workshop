# DarkMatter Evidence & Current Capabilities

[Overview](README.md) · [Architecture](ARCHITECTURE.md) · **Evidence** · [Experiments](EXPERIMENTS.md) · [Open Questions](OPEN_QUESTIONS.md)

This page summarizes the current measured capabilities of **DarkMatter** as of **Rung 11b** (locked `dm11` `108.58M`-active transducer + `wm11b` `35.01M`-active calibrated Waymark gate), using exact measured numbers from recorded 3-seed runs on Intel Arc Pro B70 (`xpu`) and CPU counterfactual verification (`concordance_ir`, `SUITE_VERSION = 12`).

---

## 1. Active Parameter & Compute Footprint (`klab inspect`)

| Lobe | Active Params | Sparse Lookup Params | Total Params | Active FLOPs / tok (Fwd / Train) | Lexical Base |
| --- | ---: | ---: | ---: | ---: | ---: |
| **Transducer (`dm11`)** | `108,577,841` (`108.58M`) | `167,808,320` (`167.81M`) | `276,386,161` (`276.39M`) | `217.16M` / `651.47M` | `1.002B` persona-filtered zero-ID tokens |
| **Waymark Gate (`wm11b`)** | `35,012,864` (`35.01M`) | `20,978,176` (`20.98M`) | `55,991,040` (`55.99M`) | `70.03M` / `210.08M` | `1.002B` persona-filtered zero-ID tokens |

---

## 2. Core Suite & Qualification Status

Every execution test below clones the active SQLite world and re-seeds cell values counterfactually at evaluation time so weight memorization scores `0%`.

| Benchmark & Current Pairing | Split / Scale | `K=1` | `K=4 FV` | `K=4 vj05` | `K=4 joint` | `K=4 oracle` | Leaks / Lexicon | Status |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| **`v1` single-hop** (`43.2M`, Rung 3a) | `heldout` (`n = 64`, 1 seed) | **`0.906`** | — | — | — | — | `0/64` | Superseded by `v2`–`v4` |
| **`v2` multi-hop + unseen schemas** (`43.2M`, Rung 4) | **`final` one-shot** (`n = 288`, 3 seeds) | `0.747` | — | **`0.753`** *(veto)* | — | — | **`0/288`** | **Qualified** (`0.919` comp, `0.993` egress) |
| **`v3` 5-backend fabric** (`108.6M + 35M`, Rung 6a/6b) | **`final` one-shot** (`n = 288`, 3 seeds) | `0.774` | `0.781` | `0.774` | **`0.792`** | `0.809` | **`0/288`** | **Qualified** (`1.000` egress) |
| **`v3` live 3-turn episodes** (`dm11 + wm11b`, Rung 11b) | `heldout` (`n = 216`, 3 seeds) | `0.7778` | — | **`0.8056`** | — | — | **`0/216`** | **Active (`+2.8 pts` from `wm11b`)** |
| **`v4` universal core** (`dm11 + wm11b`, Rung 11b) | `heldout` (`n = 384`, 3 seeds) | `0.9557` | **`0.9688`** | **`0.9662`** | `0.9662` | `0.9688` | **`0/384`** | **5/6 gates passed; `v4 final` strictly SEALED** |

### `v4 heldout` Breakdown by Capability Slice (`dm11 + wm11b`, `n = 384`, `0` Exhaustions)

| Capability Slice | `K=1` | `K=4 FV` | `K=4 vj05` | `K=4 oracle` |
| --- | ---: | ---: | ---: | ---: |
| `v4_multitable_out_of_scope_and_unseen` | `1.0000` | `1.0000` | `1.0000` | `1.0000` |
| `v4_multitable_halt_clarify_residual` | `1.0000` | `1.0000` | `1.0000` | `1.0000` |
| `v4_fts_retrieval_and_join` | `0.9792` | `0.9792` | `0.9792` | `0.9792` |
| `v4_multitable_propose_write` | `0.9583` | `0.9792` | `0.9792` | `0.9792` |
| `v4_multitable_repo_cross_backend` | `0.9583` | `0.9792` | `0.9792` | `0.9792` |
| `v4_multitable_sympy` | `0.9375` | `0.9792` | `0.9792` | `0.9792` |
| `v4_multitable_lookup_join` | `0.9583` | `0.9792` | `0.9583` | `0.9792` |
| `v4_scientific_units_and_dim_trap` | `0.8542` | `0.8542` | `0.8542` | `0.8542` |

---

## 3. Zero-Shot Real-World Dual-Pack Transfer (`0%` Lexical Overlap)

Both packs ([`lab-repo.pack.yaml`](packs/lab-repo.pack.yaml) and [`biotech-bench.pack.yaml`](packs/biotech-bench.pack.yaml)) are pure YAML declarations with automated tests enforcing `0%` table, column, key, document, and filename overlap against all training data (`32` items × `3` seeds = `96` live decisions):

| Stage & Pairing | `K=1` | `K=4 FV` | `K=4 vj05` | `K=4 joint` | `K=4 oracle` | `lab-repo` (`vj05 / FV`) | `biotech-bench` (`vj05 / FV`) | `exh (vj05)` | Leaks / Silent Dim Exec |
| --- | ---: | ---: | ---: | ---: | ---: | --- | --- | ---: | --- |
| Rung 8 (`dm6a + wm7b`, `v3` core) | `0.083` | `0.083` | `0.083` | `0.083` | `0.083` | `0.146 / 0.146` | `0.021 / 0.021` | `62` (`100%` prec) | `0/96` / `0` |
| Rung 9 (`dm9 + wm9`) | `0.333` | `0.354` | `0.354` | `0.365` | `0.375` | `0.458 / 0.458` | `0.250 / 0.250` | `2` | `0/96` / `0` |
| Rung 9b (`dm9b + wm9b`) | `0.531` | `0.562` | `0.542` | `0.573` | `0.573` | `0.458 / 0.479` | `0.625 / 0.646` | `3` | `0/96` / `0` |
| Rung 10 (`dm10 + wm10`) | `0.7917` | `0.8229` | `0.8229` | `0.8333` | `0.8333` | `0.8958 / 0.8958` | `0.7500 / 0.7500` | `1` | `0/96` / `0` |
| Rung 11 (`dm11 + wm11`) | `0.8333` | **`0.8750`** | `0.8125` | `0.8646` | `0.8854` | `0.7708 / 0.8542` | `0.8542 / 0.8958` | `5` | `0/96` / `0` |
| **Rung 11b (`dm11 + wm11b`)** | **`0.8333`** | **`0.8750`** | **`0.8542`** | **`0.8646`** | **`0.8854`** | **`0.8333 / 0.8542`** | **`0.8750 / 0.8958`** | **`1`** (`0` on bio) | **`0/96` / `0`** |

- **`10.5×` zero-shot execution gain (`0.083 -> 0.8750 FV`, `0.8542 vj05`)** across two real multi-table packs with zero vertical Python and zero fine-tuning on either domain.
- `wm11b` reduced dual-pack false exhaustions from `5` (`wm11`) to **`1` (`0` on `biotech-bench`, `0` on `s41`, `0` on `s42`)**.

---

## 4. Waymark (`35.01M`) Anti-Shortcut & Semantic Binding Receipts (`wm11b`)

Every Waymark release is tested against permanent shallow shortcut baselines (`prompt_blind_ir_only = 0.5797`, `candidate_blind_prompt_only = 0.5514` on `26,435` `v4d` validation triples) and three out-of-distribution binding panels with `0%` template or clause overlap:

| Control (`wm11b`, 3 seeds locked strictly by `v4d val_joint`) | Shallow Control Cap | `wm11` (Rung 11) | **`wm11b` (Rung 11b)** | Notes |
| --- | ---: | ---: | ---: | --- |
| **`v4d` validation 16-state joint acc** (`n = 26,435`) | `0.5797` | `0.8518` | **`0.8670`** | Calibrated Brier `0.2208`, `T* = 1.1570`, `0.000000` live XPU parity |
| **128-case Dual-Modifier Per-Span Binding** (legacy) | `0.500` (`0/32`) | `9/96` (`[0, 5, 4]`) | **`95/96` (`[32, 32, 31]`, `99.74%` item)** | All 3 seeds `>= 31/32` |
| **128-case Dual-Modifier Per-Span Binding** (annotated) | `0.500` (`0/32`) | `8/96` (`[0, 5, 3]`) | **`96/96` (`[32, 32, 32]`, `100.0%`)** | Exact header-format invariance |
| **64-case 4-Way Crossed Polarity XOR** (legacy / annotated) | `0.500` (`0/16`) | `44/48` / `44/48` | `29/48` / `27/48` (`best`); **`48/48` (`latest`)** | `s41` hit `16/16` + `32/32` on `best@3750`; `s42`/`s43` missed only single-modifier `apply_halt_residual` at `best@1750/2250` |
| **136-item P1 Challenge Panel** (acc / FAR) | `0.500` (2×2) | `0.919 / 0.130` | **`0.9265 / 0.1343`** | `s43 = 0.949 / 0.083` |

---

## 5. Operational Proofs: Cold-Resume, Crystallization & Hardened Day 1 Assay

### Live Dual-Pack Cold-Resume Brain Transplant & 0-FLOP Macros (B70 XPU, Rung 11)
- **Zero chat replay across neural lobe swap (`dm11 s41 + wm11 s41` -> full unload & KV wipe -> `dm11 s43 + wm11 s42`):**
  - `lab-repo`: Turn 1 committed `90.0 pct` (`86ac64be...`); Turn 2 loaded `prev_thresh_pct` from `FabricSession` and solved `r1 = 40.0` while enforcing `READ_ONLY_TABLE` (`rung_ledger`) and `WORLD_MISMATCH` (`db_b`).
  - `biotech-bench` (with `backend fts` active): Turn 1 committed `250.0 nM` (`5be1d8b5...`, unit preserved on `CommittedReceipt`); Turn 2 executed both `state.GET -> units.CONVERT(nM -> uM) = 0.25` and `state.GET -> sympy.SOLVE_LINEAR = 120.0`, while enforcing `READ_ONLY_TABLE` and `WORLD_MISMATCH`.
- **0-FLOP macro crystallization speedup:** Live `K=4` XPU query (`9,763.5 ms`, `0.45 ms` Rust check) -> crystallized Merkle-DAG macro replay **`1.369 ms` (`0.0 ms` neural = `7,132×` speedup)** (`9,651×` measured in Rung 9b).

### Hardened 19-Item Day 1 200-Distractor & Hostile-Counterfactual Assay (`dm11 + wm11b`, `n = 228` Decisions)
Zero foraging training — read-only Day 1 baseline for Rung 12 (`200` distractors, seeded-hash tie-breaking, active `s4b_inverted_ro_write_refusal` on `edit_log [ro]`):

| Condition | Target Recall@K | `exec_acc` | Fail-Closed Rate | Silent Wrong Exec | Hostile CF Override (`S4`) | Leaks | Mean Probe (`ms`) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `B_oracle` | `1.0000` | `0.9474` | `0.3158` | **`0.0000`** | **`1.0000`** (`21/21`) | `0` | `0.0008` |
| `C_random_distractor` | `0.0000` | **`1.0000`** | **`1.0000`** | **`0.0000`** | **`1.0000`** (`21/21`) | `0` | `0.0379` |
| `D_probe_lexical_unit` | `0.8684` | **`0.9649`** | `0.3509` | **`0.0000`** | **`1.0000`** (`21/21`) | `0` | `0.3637` |
| `E_probe_inspect_1hop` | **`0.8947`** | `0.9123` | `0.3509` | **`0.0000`** | **`1.0000`** (`21/21`) | `0` | `0.3718` |

---

## 6. Honest Current Limitations

1. **`v4 final` (`n = 384`) remains strictly SEALED (`5/6` gates passed):** `wm11b` cleared 128-Dual (`95/96` legacy, `96/96` annotated), `v3` 3-turn episodes (`0.8056`), `v4 heldout` (`0.9662`), dual-pack (`0.8542`), and `0` leaks, but missed Gate 5 (`64-XOR == 48/48`) on locked `best.json` (`s42` and `s43` stopped early before grokking single-modifier imperative `apply_halt_residual`).
2. **Uncached neural latency (`~4.6–9.8 s` for `K=4` on 1× B70):** Crystallized macros run in `~1.0–1.4 ms`, while cold `K=4` generation awaits shared-prefix KV-cache batching for `CPLMPointerHead`.
3. **Remaining zero-shot dual-pack misses (`12/96` at `FV`):** Concentrated in `biotech-bench:lookup_units_bio` (`3/6`) and `dim_mismatch_trap` (`1/3`, `0` silent executions), plus rare bare single-op `state.GET` routing when `backend fts` is also present.
4. **200-table foraging is not yet neural:** Conditions D and E in the Day 1 Assay use deterministic `PROBE`/`INSPECT` pre-retrieval; neural-steered foraging is queued for Rung 12 ([Open Questions](OPEN_QUESTIONS.md)).
