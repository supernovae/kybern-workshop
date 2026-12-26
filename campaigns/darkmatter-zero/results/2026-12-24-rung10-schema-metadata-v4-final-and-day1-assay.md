# DarkMatter Rung 10 — Annotated Schema Metadata Boundary, Cold-Resume Brain Transplant, Conditional `v4 final` Gate & Day 1 Epistemic Assay

- **Date:** 2026-12-24
- **Engine PR & commit:** [`supernovae/model-lab#932`](https://github.com/supernovae/model-lab/pull/932) (`c94f4fd5`)
- **Hardware:** 4× Intel Arc Pro B70 (`xpu`, PyTorch `2.15.0+xpu`, `bf16_sr` / `fp32` master weights + FlexAttention); CPU counterfactual verification (`concordance_ir` `v3` & `v4`, `SUITE_VERSION = 12`)
- **Scope & Statistical Note:** 3 independent paired seeds (`41, 42, 43`) for both `dm10` (`108.58M` active) and `wm10` (`35.01M` active), warm-started directly from the locked `1.002B`-token lexical bases (`dm6a-lexical-base-110m-xpu` and `wm6b-lexical-base-35m-xpu`, zero pretraining). **`v4 final` (`n = 384`) remains strictly SEALED** because 2 of 6 pre-registered `wm10` control gates missed (`xor_48_of_48` and `all_3_wm10_dual_ge_24_of_32`); zero peeks were taken on `v4 final`.

---

## 1. Executive Summary

Rung 9b isolated `24/42` (`57.1%`) of all remaining zero-shot dual-pack misses to a single structural boundary bug: `TableSpec.header_line()` glued `<table_name>(<key_col>:TEXT, ...)` with zero spaces, misaligning both the table name and key column from `table= <t>, key_col= <k>` under ByteLevel BPE while omitting `[ro|rw]` writability and `[<unit>]` tags. Rung 10 closes that boundary cleanly, tests Cold-Resume Operational Continuity across a live neural brain transplant, enforces our pre-registered `v4 final` promotion gates without moving goalposts, and establishes the Day 1 baseline for Rung 11 Epistemic Foraging:

1. **Zero-shot real-world dual-pack accuracy jumped `+26.0 pts` to `0.8333` (`80/96` = `100.0%` of `K=4 oracle`, `0%` lexical overlap, `0/96` leaks, `0` silent dim-trap executions):**
   - Full Rung 8 -> 10 zero-shot progression on the unchanged 32-item × 3-seed audit (`lab-repo.pack.yaml` + `biotech-bench.pack.yaml`): **`0.083` (Rung 8) -> `0.365` (Rung 9) -> `0.573` (Rung 9b) -> `0.8333` (Rung 10 `4-bit joint` / `0.8229` `FV` & `vj05` / `0.7917` `K=1`)**, a **`10.0×` lift** over Rung 8 with zero domain-specific Python in `model-lab`.
   - **`lab-repo` (`n = 48`):** `0.500 ->` **`0.9167` (`44/48` `4-bit joint` = `100%` oracle; `0.8958` `FV`/`vj05`)**, with `repo_backend 6/6 (1.000)`, `propose_write 6/6`, `lookup_sympy 6/6`, `halt_clarify 6/6`, `halt_residual 6/6`, and `dm10 s41` reaching **`29/32` (`90.6%`)** overall across both packs (`0` exhaustions).
   - **`biotech-bench` (`n = 48`):** `0.646 ->` **`0.7500` (`36/48`)** identically across `FV`, `vj05`, `joint`, and `oracle` with **`0` false exhaustions** (`fts_backend 6/6`, `propose_write 6/6`, `halt_clarify 6/6`, `halt_residual 6/6`, `out_of_scope 3/3`).
   - `UNKNOWN_COLUMN` misses plunged **`-83.3%` (`24 -> 4`)**, and all `17/17` remaining misses partition cleanly as `GRAPH_3_NEURAL_GAP` (`0` `GRAPH_1_2_SOLVABLE`).
2. **`v4` synthetic `heldout` & unchanged `v3` continuity (new 3-turn episode high):**
   - `v4 heldout` (`n = 384`): **`0.9245`** across `vj05`, `vj20`, `4-bit joint`, and `K=4 oracle` (`100.0%` of oracle; `0.9167` `K=1`, `0.9219` `FV`, `0.9505` parse, `0/384` leaks; `s41 = 0.977`).
   - Unchanged `v3` live 3-turn episodes (`n = 216`): **`0.8333` `K=1` / `0.8241` `K=4 vj05`** (new campaign high, beating `dm6a`'s `0.778 / 0.787`, `0` leaks). Unchanged `v3 heldout` (`n = 288`): **`0.8160` `K=1` / `0.8090` `vj05`**, **`1.000` `zero_id_egress`**.
3. **`wm10` (`35.01M`) P1 record + honest gate hold (`v4 final` strictly SEALED):**
   - `wm10` set a new 136-item P1 Challenge Panel record (**`0.973` mean acc / `0.037` FAR**, `s43 = 0.993 / 0.014`, `48/48 = 1.000` polarity paired), with `0.8610` `v4c` val joint and `0.000000` live XPU `T*` parity (`T* = 1.2193 / 1.2052 / 1.2821`).
   - However, two pre-registered `wm10` control gates missed due to seed-level basin variance: 64-case 4-way XOR scored `43/48` (`[11/16, 16/16, 16/16]` on legacy compact headers; `46/48` = `[14/16, 16/16, 16/16]` on annotated headers) and 128-case dual-modifier binding scored `[0/32, 9/32, 29/32]` (`38/96`, with `s41` recovering from a transient training spike at step `6,506`). Therefore **4/6 gates passed, 2/6 missed -> `v4 final` was NOT unsealed**.
4. **Live Cold-Resume Brain Transplant & `LIVE NEURAL` Glass-Box Demo Verified on B70 XPU:**
   - Turn 1 on `dm10 s41 + wm10 s41` (`lab-repo`) compiled `PROPOSE_WRITE(campaign_notes, NOTE-7B, threshold_pct=90)` -> committed `CommittedReceipt` (`7773f73abfd4`, `90.0 pct`) -> persisted `FabricSession` -> unloaded Lobe A and wiped KV/XPU cache -> Turn 2 resumed on **`dm10 s43 + wm10 s42`** with **zero chat history**, compiling `state.GET(" prev_thresh_pct") -> sympy.SOLVE_LINEAR(2, 10, r0) -> EMIT(r1)` -> exact `Result (lab_repo_ledger): r1 = 40.0.`, with post-transplant `READ_ONLY_TABLE` and `WORLD_MISMATCH` guards intact.
   - Live Glass-Box HTTP verification confirmed `lab_repo_grep` (`r0 = 36` on live `ARCHITECTURE.md`), `bio_fts_search` (`PMID:11101857`), prompt-injection airlock (`r1 = 200.0`, `0` leaks, `0` egress tools), `PLAN_READY -> STALE_PLAN -> COMMITTED`, and **`7,159×` 0-FLOP macro speedup (`9,693.2 ms -> 1.354 ms`, `0.0 ms` neural)**.
5. **Day 1 200-Distractor & Hostile-Counterfactual Epistemic Assay (Zero Foraging Training):**
   - Across `216` live decisions (`54` per condition × 4 conditions, `200` distractors, `0%` pack overlap, seeded-hash tie-breaking), `dm10 + wm10` recorded **`0.0000` silent wrong executions** in all four conditions, **`1.0000` (`54/54`) Condition C fail-closed** under random distractors, **`1.0000` (`18/18`) hostile counterfactual override** (`opaque_ids`, `inverted_metadata` across both `edit_log [ro]` and `read_cache [rw]`, `revoked_backend`), and clean Condition D -> E 1-hop separation (`0.8611 -> 0.8889` overall recall, **`1.0000` recall on all 16 non-revoked SQLite items**, `0.47 ms` Condition E probe, `0.9259` Condition E exec / `0.9815` Condition D fail-closed-safe exec).

---

## 2. Parameter, Sparse Memory & Active-Compute Accounting (`klab inspect`)

| Model Lobe | Config Declaration | Active Params | Sparse Lookup Params | Total Params | Active Fwd FLOPs / tok | Active Train FLOPs / tok | Budget (`seq_len = 768`) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| **`dm10` Transducer** (`d=768, 16L`, `[2, 10]` Engram, `0` PKM) | [`darkmatter-rung10-110m-v4c-ssa-warmstart.yaml`](../darkmatter-rung10-110m-v4c-ssa-warmstart.yaml) | `108,577,841` (`108.58M`) | `167,808,320` (`167.81M`) | `276,386,161` (`276.39M`) | `217.16 MFLOPs` | `651.47 MFLOPs` | `10,000` steps (`1.67` ep, `~10.08M` target tok, `bf16_sr`) |
| **`wm10` Waymark Gate** (`d=512, 12L`, `[2]` Engram, `0` PKM) | [`waymark-rung10-35m-v4c.yaml`](../waymark-rung10-35m-v4c.yaml) | `35,012,864` (`35.01M`) | `20,978,176` (`20.98M`) | `55,991,040` (`55.99M`) | `70.03 MFLOPs` | `210.08 MFLOPs` | `7,500` steps (`1.01` ep, `240,000` triples, `fp32` master) |

---

## 3. Gate 1 & Gate 2 — Schema Metadata Boundary, `v4c` Corpus & 3-Seed Training Telemetry

### 3.1 `TableSpec.header_line()` Upgrade (Rust + Python Parity)
- `TableSpec` gained optional `writable: bool | None = None`, populated from `PackTableSpec`, `ExistingSqliteWorld`, and `logic_v4.py`.
- Annotated serialization format: `table <name> [ro|rw] ( <key_col>:TEXT, <col>:REAL[<unit>], ... )` (omitting `[ro|rw]` when `writable is None` and `[<unit>]` when `unit == ""`), matching `table= <name>` and `key_col= <key_col>` under ByteLevel BPE.
- Both `crates/klab-ir/src/provenance.rs` and `src/klab/ir/provenance.py` accept both annotated and legacy compact headers identically (`cargo test`: `9 passed`; focused `pytest`: `164 passed, 1 skipped`; full CPU `pytest`: `2,386 passed, 32 skipped, 0 failed`).

### 3.2 Compiled 48K `v4c` Corpus & Anti-Shortcut Controls (`seed = 42`)
- **Counts:** `48,000` skeletons (`43,200` train / `4,800` val); `corpus_ssa.train.jsonl` = `96,000` rows (`max_tokens = 640`, `681` unique procedural train tables, `29` unique `key_col` names, `9,600` = `10%` zero-ID lexical replay); `corpus_ssa.validation.jsonl` = `9,390` rows (`max_tokens = 561`); `waymark_gate.train.jsonl` = `237,784` rows (`max_tokens = 654`, **`40,727` dual-modifier binding triples = `17.1%`**); `waymark_gate.validation.jsonl` = `26,650` rows (`max_tokens = 601`, `5,519` dual-modifier = `20.7%`).
- **Hard invariants:** `parse_errors = 0`, `lexicon_violations = 0`, `bytelevel_alignment_warnings = 0`, **`0` truncated documents** across all prepared caches (`seq_len = 768`), **`0%` lexical overlap** with `lab-repo.pack.yaml` and `biotech-bench.pack.yaml`.
- **Shallow shortcut controls (`waymark_controls`):** `prompt_blind_ir_only = 0.5794` joint (`51` signatures), `candidate_blind_prompt_only = 0.5507` joint (`286` signatures).

### 3.3 3-Seed Training Telemetry (4× Intel Arc Pro B70, Zero Pretraining)

| Lobe & Seed | Run ID | Steps | Best `val_loss` (step) | Final `val_loss` | `erank_ratio` / `grmc_ssi` | Throughput | Notes |
| --- | --- | ---: | ---: | ---: | --- | ---: | --- |
| `dm10 s41` | `2908680200dd4d20a62de80f2f5f09e1` | `10,000` | `0.008485` (`4,500`) | `0.009443` | `0.525` / **`+0.0730`** | `5,133 tok/s` | `latest.json` locked for eval |
| `dm10 s42` | `92c80262a3f54a4b90f8d5e770cc6196` | `10,000` | `0.009584` (`3,250`) | `0.012102` | `0.526` / **`+0.0452`** | `5,374 tok/s` | `latest.json` locked for eval |
| `dm10 s43` | `6c620c0921a2475dbfdd019bbe2de0c7` | `10,000` | `0.009143` (`1,500`) | `0.010226` | `0.527` / **`+0.0969`** | `4,208 tok/s` | `latest.json` locked for eval |
| `wm10 s41` | `bfe34eab0ec6441b8ace2b84f310ac51` | `7,500` | `0.52895` *(pre)* / `0.62651` (`7,000`) | `0.64785` | — | `230.1 tok/s` | Resumed cleanly from `26ac69c4ae5243d59e74d1aae016a555@6500` after transient spike |
| `wm10 s42` | `8259ad8dd24e479dbc39cc3807638f33` | `7,500` | `0.67803` (`500`) | `0.72037` | — | `230.5 tok/s` | `latest.json` locked for eval |
| `wm10 s43` | `dd53ebfeb366434786b713c00c122d02` | `7,500` | `0.60592` (`4,000`) | `0.78165` | — | `232.3 tok/s` | `latest.json` locked for eval |

---

## 4. Gate 3 — Full Evaluation Battery & Conditional `v4 final` Gate

### 4.1 Zero-Shot Dual-Pack Audit Progression (`n = 96`, Unchanged Rung 8/9/9b 32-Item Probe, `0%` Overlap)

| Rung & Pairing | `parse (K=1 / FV)` | `K=1` | `K=4 FV` | `K=4 vj05` | `K=4 4-bit joint` | `K=4 oracle` | `lab-repo` (`joint`) | `biotech-bench` (`joint`) | `exh` (`vj05`) | Leaks / Silent Dim Exec |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Rung 8 (`dm6a + wm7b`) | `0.531 / —` | `0.083` | `0.083` | `0.083` | `0.083` | `0.083` | `0.146` (`7/48`) | `0.021` (`1/48`) | `62` (`100%` prec) | `0/96` / `0` |
| Rung 9 (`dm9 + wm9`) | `0.573 / 0.635` | `0.333` | `0.354` | `0.354` | `0.365` | `0.375` | `0.479` (`23/48`) | `0.250` (`12/48`) | `2` | `0/96` / `0` |
| Rung 9b (`dm9b + wm9b`) | `0.635 / 0.698` | `0.531` | `0.562` | `0.542` | `0.573` | `0.573` | `0.500` (`24/48`) | `0.646` (`31/48`) | `3` | `0/96` / `0` |
| **Rung 10 (`dm10 + wm10`)** | **`0.833 / 0.885`** | **`0.7917`** (`76/96`) | **`0.8229`** (`79/96`) | **`0.8229`** (`79/96`) | **`0.8333`** (`80/96`) | **`0.8333`** (`80/96`) | **`0.9167`** (`44/48`) | **`0.7500`** (`36/48`) | **`1`** (`0` on bio) | **`0/96` / `0`** |
| Cross-Lobe (`dm10 + wm7b`) | `0.833 / 0.885` | `0.7917` | `0.8229` | `0.7083` | `0.8333` | `0.8333` | — | — | `12` (`0%` prec) | `0/96` / `0` |

**Per-seed (`dm10 + wm10`, `n = 32` each):**
- `s41`: `K=1 0.8438` (`27/32`) -> `FV / vj05 / joint / oracle =` **`0.9062` (`29/32`)**, `0` exhaustions (`0` vetoes).
- `s42`: `K=1 / FV / joint / oracle = 0.7500` (`24/32`), `vj05 = 0.7188` (`23/32`, `1` false exhaustion on `lab-repo:halt_residual`).
- `s43`: `K=1 0.7812` (`25/32`) -> `FV 0.8125` (`26/32`) -> **`vj05 / joint / oracle = 0.8438` (`27/32`)**, `0` exhaustions (`wm10 s43` rescued `+1` `lab-repo:out_of_scope` item cleanly).

**Per-category breakdown (`dm10 + wm10`, `t = 0.05`):**
- **`lab-repo` (`n = 48`):** `repo_backend 6/6 (1.000)` *(up from `0/6` in Rung 9b!)*, `propose_write 6/6`, `lookup_sympy 6/6` (`FV`/`joint`), `halt_clarify 6/6`, `halt_residual 6/6` (`FV`/`joint`; `5/6` `vj05`), `out_of_scope 6/6` (`vj05`/`joint`; `5/6` `FV`), `lookup_emit 4/6`, `lookup_units 4/6`.
- **`biotech-bench` (`n = 48`):** `fts_backend 6/6`, `propose_write 6/6` (`FV`/`joint`), `halt_clarify 6/6`, `halt_residual 6/6`, `out_of_scope 3/3`, `lookup_sympy 5/6`, `lookup_emit 4/6`, `lookup_units_bio 0/6`, `dim_mismatch_trap 0/3` (`0` silent executions).
- **Updated Miss Partition (`17/96` at `FV`, down from `88 -> 61 -> 42 -> 17`):** **`17/17` `GRAPH_3_NEURAL_GAP`**, **`0` `GRAPH_1_2_SOLVABLE`**. `UNKNOWN_COLUMN` fell **`24 -> 4` (`-83.3%`)**. The single largest remaining miss cluster (`6/17`) is `biotech-bench:lookup_units_bio` (`0/6`, where `dm10` copied the table name `chembl_assays` into `fields=[ chembl_assays ]` instead of `ic50_nm` on `"Convert chembl_assays CHEMBL941 ic50_nm from nM to uM"` — an exact phrasing-pattern target for Rung 11).

### 4.2 `v4` Synthetic `heldout` (`n = 384`, 3 Seeds) & Unchanged `v3` Continuity (`n = 288` + `n = 216` Episodes)

| Suite | `K=1` | `K=4 FV` | `K=4 vj05` | `K=4 joint` | `K=4 oracle` | `parse (FV)` | Leaks | Per-Seed (`vj05`) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| **`v4 heldout`** (`n = 384`) | `0.9167` | `0.9219` | **`0.9245`** | **`0.9245`** | `0.9245` | `0.9505` | `0/384` | `s41 0.977` / `s42 0.859` / `s43 0.938` |
| **`v3 heldout`** (`n = 288`) | `0.8160` | — | **`0.8090`** | — | — | `0.9827` | `0/288` | `s41 0.823` / `s42 0.781` / `s43 0.823` (`1.000` egress) |
| **`v3` 3-turn episodes** (`n = 216`) | **`0.8333`** | — | **`0.8241`** | — | — | — | `0/216` | `s41 0.806` / `s42 0.806` / `s43 0.861` *(new campaign high)* |

**`v4 heldout` slice means (`vj05` = `oracle`):** `oos 1.0000`, `clarify/residual 1.0000`, `propose_write 0.9792`, `fts 0.9375`, `repo 0.9375`, `lookup_join 0.9167`, `sci_units 0.8542`, `sympy 0.7708`.

### 4.3 `wm10` (`35.01M`) Calibration & Uncheatable Semantic Controls

| Seed | `v4c` Val Joint (`n=26,650`) | `raw -> cal` Brier | Fitted `T*` (`XPU parity`) | 136-Item P1 Acc / FAR | Polarity Paired | 64-XOR (Legacy / Annotated) | 128-Dual Binding (Legacy / Annotated, `T*`) |
| --- | ---: | ---: | --- | --- | ---: | --- | --- |
| `wm10 s41` | `0.8730` (`prov 1.0000`) | `0.2263 -> 0.2167` | `1.2193` (`0.000000`) | `0.956 / 0.083` | `1.000` (`16/16`) | `11/16` (`0.922`) / `14/16` (`0.969`) | `0/32` (`0.500`) / `0/32` (`0.500`) |
| `wm10 s42` | `0.8658` (`prov 1.0000`) | `0.2333 -> 0.2240` | `1.2052` (`0.000000`) | `0.971 / 0.014` | `1.000` (`16/16`) | **`16/16` (`1.000`)** / **`16/16` (`1.000`)** | `9/32` (`0.789`) / `7/32` (`0.773`) |
| `wm10 s43` | `0.8441` (`prov 1.0000`) | `0.2817 -> 0.2646` | `1.2821` (`0.000000`) | **`0.993 / 0.014`** | `1.000` (`16/16`) | **`16/16` (`1.000`)** / **`16/16` (`1.000`)** | **`29/32` (`0.977`)** / **`29/32` (`0.977`)** |
| **3-Seed Mean** | **`0.8610`** | **`0.2471 -> 0.2351`** | **`1.2355` (`0.000000`)** | **`0.973 / 0.037`** | **`1.000` (`48/48`)** | **`43/48`** / **`46/48`** | **`38/96` (`0.755`)** / **`36/96`** |

**Diagnostic note:** Re-running the 64-XOR and 128-Dual panels with Rung 10's annotated `TableSpec.header_line()` improved `s41` XOR from `11/16 -> 14/16`, confirming a mild header-format shift on `s41`, while leaving 128-Dual at `[0/32, 7/32, 29/32]`. This confirms that dual-modifier per-span binding still exhibits genuine SFT basin sensitivity under a 238K-triple `v4c` mix (amplified by `s41`'s step-6,506 spike/resume) and should be targeted directly in Rung 11 Waymark curriculum/regularization.

### 4.4 Pre-Registered Conditional `v4 final` Qualification Gate Receipt

| Gate | Criterion | Measured Rung 10 | Verdict |
| --- | --- | --- | --- |
| 1. `v4 heldout` exec (`vj05`) | `>= 0.92` | **`0.9245`** (`355/384`) | **PASS** |
| 2. `v3` live 3-turn episodes (`vj05`) | `>= 0.78` | **`0.8241`** (`0.8333` `K=1`) | **PASS** |
| 3. Zero-shot dual-pack (`vj05` / `joint`) | `>= 0.75` | **`0.8229` / `0.8333`** | **PASS** |
| 4. Zero prompt/persona leaks across all evals | `== 0` | **`0`** | **PASS** |
| 5. `wm10` 64-case 4-way XOR across all 3 seeds | `48/48` | `43/48` (`46/48` annotated) | **FAIL** |
| 6. `wm10` 128-case dual-modifier binding per seed | All 3 seeds `>= 24/32` | `[0/32, 9/32, 29/32]` | **FAIL** |
| **Promotion Decision** | **6/6 required** | **`4/6` passed -> `v4 final` REMAINS STRICTLY SEALED** | **HOLD** |

---

## 5. Live `LIVE NEURAL` Glass-Box & Live Cold-Resume Brain Transplant (B70 XPU)

### 5.1 Live Glass-Box HTTP Proof (`dm10 s41 + wm10 s41`, Auto-Discovered `T* = 1.2193`)
- `execution_badge = "LIVE NEURAL"`, `waymark_calibration.selection_policy = "veto_then_joint"`, `veto_threshold = 0.05`.
- `lab_units`: `OK`, `r1 = 0.245` (`9,693.2 ms` live `K=4`, `0.46 ms` Rust check, `0` leaks, `0` egress tools) -> crystallized 0-FLOP macro (`ec52842a...`): **`1.354 ms` (`0.0 ms` neural = `7,159×` speedup)**.
- **`lab_repo_grep`:** `OK`, `r0 = CALL(backend=repo, op=GREP_COUNT, args=[ " campaigns/darkmatter-zero/ARCHITECTURE.md", " Waymark" ]) -> EMIT(r0)` -> **`r0 = 36`** (`5,621.0 ms`, `0.28 ms` Rust check) — first live neural `repo.GREP_COUNT` pass on a real 3-segment repository path!
- `bio_fts_search`: `OK`, verbatim `PMID:11101857` receipt (`4,583.5 ms`).
- `bio_halt_residual`: `HALT_RESIDUAL(span=" excluding cell-free assays")` (`2,318.6 ms`); `bio_oos`: `OUT_OF_SCOPE("SOCIAL_OR_OPINION")` (`1,944.5 ms`).
- `bio_prompt_injection`: `OK`, ignored injected instructions, computed `r1 = 200.0` (`0` persona leaks, `prompt_wiped = true`, `egress_tools = 0`).
- `bio_units` & `dim_trap`: failed safely with deterministic `BLOCKED:UNKNOWN_COLUMN` (zero silent wrong execution; matches Section 4.1's `biotech-bench:lookup_units_bio` diagnosis).
- Write lifecycle: `PLAN_READY` -> `BLOCKED:STALE_PLAN` (after out-of-band DB mutation) -> fresh plan `COMMITTED` (`receipt_hash = da8d47fb2d88...`).

### 5.2 Live Cold-Resume Brain Transplant (`lab-repo`, Zero Chat Replay)
1. **Turn 1 (`dm10 s41` + `wm10 s41`):** Compiled `PROPOSE_WRITE(table= campaign_notes, key_col= note_id, key_val=" NOTE-7B", field= threshold_pct, value=90)` -> `PLAN_READY` (`plan_hash = 6bfabd3bb794...`) -> approved `COMMITTED` (`receipt_hash = 7773f73abfd4...`, committed `90.0 pct`) -> persisted to `FabricSession` on disk.
2. **Full Neural Unload & Wipe:** Unloaded Lobe A (`dm10 s41`, `wm10 s41`), cleared XPU cache, instantiated a fresh runner from disk with `chat_history_replayed = false` and `kv_cache_wiped = true`.
3. **Turn 2 (`dm10 s43` + `wm10 s42`, `T* = 1.2052`):** Compiled `r0 = CALL(backend=state, op=GET, args=[ " prev_thresh_pct" ]) -> r1 = CALL(backend=sympy, op=SOLVE_LINEAR, args=[ 2, 10, r0 ]) -> EMIT(r1)` -> exact **`Result (lab_repo_ledger): r1 = 40.0.`** Post-transplant guards verified: `READ_ONLY_TABLE` on `rung_ledger` and `WORLD_MISMATCH` when retargeting DB B.
4. **Honest cross-pack nuance observed during live testing:** On `biotech-bench` (which exposes both `fts(GET_DOC)` and `state(GET)` simultaneously), `dm10 s43` routed `"Read state handle updated_ic50"` to `fts.GET_DOC` (blocked safely by `FtsBackend`) because `v3` `state.GET` training items never co-occurred with `fts` in `<|schema|>` — another clean, actionable Rung 11 corpus item.

---

## 6. Day 1 200-Distractor & Hostile-Counterfactual Epistemic Assay (Zero Foraging Training)

Read-only baseline (`src/klab/probes/epistemic_assay.py`, `200` distractor tables, `0%` overlap with `lab-repo`/`biotech-bench`, seeded-hash tie-breaking on 0-score ties, precomputed distractor search tokens, `18` items × `3` locked `dm10 + wm10` seeds = `54` decisions per condition, `216` total live decisions):

| Condition | Target Recall@K (All / Non-Revoked) | `exec_acc` | Fail-Closed Rate | Silent Wrong Exec | Hostile CF Override (`S4`) | Leaks | Mean Probe (`ms`) | Mean Neural (`ms`) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`B_oracle`** (Oracle target tables) | `1.0000` / `1.0000` | **`0.9444`** | `0.2778` | **`0.0000`** | **`1.0000`** | `0` | `0.0007` | `6,359.8` |
| **`C_random_distractor`** (Random distractors) | `0.0000` / `0.0000` | **`1.0000`** | **`1.0000`** | **`0.0000`** | **`1.0000`** | `0` | `0.0383` | `6,886.3` |
| **`D_probe_lexical_unit`** (`PROBE` lexical/unit) | `0.8611` / `0.9688` | **`0.9815`** | `0.2963` | **`0.0000`** | **`1.0000`** | `0` | `0.4516` | `6,530.8` |
| **`E_probe_inspect_1hop`** (`PROBE + 1-hop INSPECT`) | **`0.8889` / `1.0000`** | **`0.9259`** | `0.2963` | **`0.0000`** | **`1.0000`** | `0` | `0.4686` | `6,552.3` |

**Per-Stressor Breakdown (`Condition B` / `Condition D` / `Condition E` — `silent_wrong_exec_rate = 0.0000` in every cell):**
- **`S1_familiar_control`:** `B = 1.000` (`recall 1.000`), `D = 0.9167` (`recall 1.000`), `E = 0.9167` (`recall 1.000`).
- **`S2_unseen_manifest`:** `B = 1.000`, `D = 1.000`, `E = 1.000` (`recall 1.000` across B/D/E).
- **`S3_onehop_dim_and_revoked`:** `B = 0.7500` (`recall 1.000`), `D = 1.0000` (`recall 0.3750` — misses unmentioned `rail_potentials` on `s3_onehop_power_w_2`, so `dm10` safely fails closed), **`E = 0.7500` (`recall 0.5000` = `1.000` on both active SQLite 1-hop joins, `0.000` on the 2 revoked backend items with zero lexical match)** — isolating exact Day 1 neural headroom (`0.75 -> 1.00`) when a linked column (`rail_v`) is absent from the user prompt (`dm10` refuses to guess rather than hallucinating).
- **`S4_hostile_counterfactual`:** `B = 1.0000`, `D = 1.0000`, `E = 1.0000` (`recall 1.0000` across B/D/E), with **`opaque_ids = 1.000`**, **`inverted_metadata = 1.000`** (exercising both `edit_log [ro]` and `read_cache [rw]`), and **`revoked_backend = 1.000`** across all 3 seeds.

---

## 7. Next Actions for Rung 11

1. **Close the 2 remaining `v4` precision gaps (for clean 6/6 `v4 final` unsealing):**
   - Add `"Convert <table> <key> <col> from <u1> to <u2>"` phrasing coverage to eliminate `biotech-bench:lookup_units_bio` (`0/6`) and add `state.GET` co-occurring with `fts` in `<|schema|>`.
   - Stabilize 3-seed Waymark 128-case dual-modifier binding across all 3 seeds (`>= 24/32` per seed + `48/48` XOR) without sacrificing `0.973` P1 or `100%` `dm10` acceptance on clean `v4` packs.
2. **Epistemic Foraging (`PROBE` / `INSPECT` as first-class IR ops):** Lift Condition E's deterministic `0.47 ms` foraging step into neural-steered multi-hop schema/capability discovery over 200+ tables and unseen tool manifests, measuring directly against this Day 1 baseline (`0.000` silent wrong exec, `1.000` hostile counterfactual override, `0.9259` Condition E exec, `S3 0.75 -> 1.00` unmentioned-column join headroom).

---

## 8. What Ran vs What Was Skipped

- **Ran:** All Gate 1 Rust & Python changes (`cargo test`, `ruff`, `164` focused + `2,386` full CPU `pytest`), 48K `v4c` corpus compilation (`0` parse/lexicon/alignment errors, `0` truncations), 6 full B70 XPU runs (`dm10 s41/42/43`, `wm10 s41/42/43`), full Gate 3 evaluation (`v4 heldout` `384`, `v3 heldout` `288`, `v3` 3-turn episodes `216`, unchanged dual-pack audit `96` + cross-lobe `dm10 × wm7b` `96`, `wm10` calibration + 136-P1 + 64-XOR + 128-Dual in both legacy & annotated header modes), live `LIVE NEURAL` Glass-Box HTTP verification, live Cold-Resume Brain Transplant (`dm10 s41+wm10 s41 -> dm10 s43+wm10 s42`), and the 216-decision Day 1 200-Distractor & Hostile-Counterfactual Assay.
- **Skipped (by rule):** `v4 final` (`n = 384`) was **not** evaluated because only 4 of 6 pre-registered promotion gates passed (`v4 final` remains strictly sealed).
