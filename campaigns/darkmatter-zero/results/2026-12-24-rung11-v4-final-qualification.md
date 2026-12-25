# DarkMatter Rung 11 — `v4d` Schema Diversity, Dual-Pack Cold-Resume Brain Transplant, Hardened 19-Item Day 1 Assay & Conditional `v4 final` Gate

- **Date:** 2026-12-24
- **Engine PR & commit:** [`supernovae/model-lab#933`](https://github.com/supernovae/model-lab/pull/933) (`e4b04ca9`; building on `TarsBot-lab` #932 assay/header fixes in `bbc5f6ce`)
- **Hardware:** 4× Intel Arc Pro B70 (`xpu`, PyTorch `2.15.0+xpu`, `bf16_sr` / `fp32` master weights + FlexAttention); CPU counterfactual verification (`concordance_ir` `v3` & `v4`, `SUITE_VERSION = 12`)
- **Scope & Statistical Note:** 3 independent paired seeds (`41, 42, 43`) for both `dm11` (`108.58M` active) and stabilized `wm11` (`35.01M` active), warm-started directly from the locked `1.002B`-token lexical bases (`dm6a-lexical-base-110m-xpu` and `wm6b-lexical-base-35m-xpu`, zero pretraining). **`v4 final` (`n = 384`) remains strictly SEALED** (`3/6` pre-registered promotion gates passed, `3/6` missed; zero peeks taken on `v4 final`).

---

## 1. Executive Summary

Rung 11 targeted three surgical gaps from Rung 10 while enforcing strict `v4d`-validation Waymark checkpoint selection (`best.json` vs `latest.json` chosen strictly by `v4d` validation calibrated NLL, never peeking at P1, 64-XOR, or 128-Dual) and completing the hardened 19-item Day 1 Epistemic Assay baseline:

1. **New all-time highs on `v4 heldout` (`0.9688`) and zero-shot real-world dual-pack execution (`0.8750 FV` / `0.8854 oracle`, `biotech-bench = 0.8958`, `0%` lexical overlap, `0` leaks):**
   - **`v4` synthetic `heldout` (`n = 384`, 3 seeds):** Jumped **`+4.4 pts`** (`0.9245 ->` **`0.9688`** across `K=4 FV`, `4-bit joint`, and `K=4 oracle` = `100%` oracle; `0.9557` `K=1` greedy, `0.9662` `vj05`, `0/384` leaks). **7 of 8 capability slices hit `>= 0.9792` (`97.9%–100.0%`)**, with `s43` reaching **`0.9844` (`126/128`)**.
   - **Exact unchanged Rung 8/9/9b/10 32-item × 3-seed zero-shot dual-pack audit (`n = 96`):** Progression **`0.083` (R8) -> `0.365` (R9) -> `0.573` (R9b) -> `0.8333` (R10) -> `0.8750 FV` / `0.8854 oracle`** (`10.5×` over Rung 8; `0.8333` `K=1`, `0.8646` `4-bit joint`, `0.8125` `vj05`, `0/96` leaks, `0` silent dim-trap executions). Every `dm11` seed scored exactly **`28/32` (`0.8750`, `std = 0.000`)** at `K=4 FV`.
   - **`biotech-bench` (`n = 48`):** Jumped **`+14.6 pts`** (`0.7500 ->` **`0.8958` `FV`/`oracle`**, `43/48`, `0.8750` `K=1`/`joint`, `0.8542` `vj05`, `1` exh). Procedural 0–2 leading `TEXT` columns + alphanumeric column stems lifted `lookup_emit` (`4/6 -> 6/6`), `lookup_sympy` (`5/6 -> 6/6`), `lookup_units_bio` (`0/6 -> 3/6`), and `dim_mismatch_trap` (`0/3 -> 1/3`, `0` silent execs). Total dual-pack `FV` misses dropped **`88 -> 61 -> 42 -> 17 -> 12`**.
2. **Live Dual-Pack Cold-Resume Brain Transplant Passed on BOTH `lab-repo` AND `biotech-bench` (Zero Chat Replay):**
   - Turn 1 on Lobe A (`dm11 s41 + wm11 s41`) staged and committed dry-run writes on both packs (`lab-repo`: `90.0 pct`, `receipt = 86ac64be...`; `biotech-bench`: `250.0 nM`, `receipt = 5be1d8b5...`), persisted to `FabricSession`, then unloaded Lobe A and wiped the XPU KV cache.
   - Turn 2 resumed cold on Lobe B (`dm11 s43 + wm11 s42`, zero chat history) and executed cleanly on **both** packs: `lab-repo` emitted `state.GET(" prev_thresh_pct") -> sympy.SOLVE_LINEAR -> r1 = 40.0`, and `biotech-bench` (with `backend fts(SEARCH, GET_DOC, COUNT)` active in `<|schema|>`) emitted BOTH `state.GET(" updated_limit_nm") -> units.CONVERT(nM -> uM) -> r1 = 0.25` (verifying preserved `CommittedReceipt.unit = "nM"`) AND `state.GET -> sympy.SOLVE_LINEAR -> r1 = 120.0`, while enforcing `READ_ONLY_TABLE` and `WORLD_MISMATCH` on both packs.
3. **Hardened 19-Item Day 1 200-Distractor & Hostile-Counterfactual Epistemic Assay (`228` Live Decisions, Zero Foraging Training):**
   - Incorporating all `TarsBot-lab` #932 catches plus active read-only write refusal (`s4b_inverted_ro_write_refusal` targeting `edit_log [ro]`): **`0.0000` silent wrong executions**, **`0` egress leaks**, **`1.0000` (`21/21`) hostile counterfactual override** across all 4 conditions (`B/C/D/E`), **`1.0000` Condition C fail-closed**, and true Condition D -> E 1-hop separation (`0.8684 -> 0.8947` overall recall; **`0.9706 -> 1.0000` recall on all 17 non-revoked SQLite items**; `S3 recall 0.375 -> 0.500`; `0.37 ms` probe latency).
4. **Honest `v4 final` Hold (`3/6` Passed, `3/6` Missed) & Isolated 4-Cell Dual-Binding Root Cause:**
   - The `20%` compact legacy header mix in `v4d` Waymark training completely eliminated header-format shift (`44/48` legacy == `44/48` annotated XOR), and diagnostic `wm11 latest@7000` reached **`48/48` (`100.0%`)** 4-way XOR across all 3 seeds.
   - However, under strict `v4d`-val selection (`best.json`), 3 of 6 pre-registered gates missed (`v3 episodes = 0.7778` vs `0.78`, `best.json XOR = 44/48`, and `128-Dual = [0/32, 5/32, 4/32]`), so **`v4 final` remains strictly SEALED (`0` peeks)**.
   - Per-cell forensics on all 3 `wm11` seeds isolated the exact Dual-Binding root cause: all 3 seeds scored **`1.000` (`32/32`)** on both `ignore_m1_halt_m1` and `ignore_m1_halt_m2`, while missing specifically **`apply_m1_halt_m2` (`0.000–0.031`)** because `_WAYMARK_DUAL_MODIFIER_TEMPLATES["train"]` contains **zero** `"apply ... and ignore ..."` orderings.

---

## 2. Parameter, Sparse Memory & Active-Compute Accounting (`klab inspect`)

| Model Lobe | Config Declaration | Active Params | Sparse Lookup Params | Total Params | Active Fwd FLOPs / tok | Active Train FLOPs / tok | Budget (`seq_len = 768`) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| **`dm11` Transducer** (`d=768, 16L`, `[2, 10]` Engram, `0` PKM) | [`darkmatter-rung11-110m-v4d-ssa-warmstart.yaml`](../darkmatter-rung11-110m-v4d-ssa-warmstart.yaml) | `108,577,841` (`108.58M`) | `167,808,320` (`167.81M`) | `276,386,161` (`276.39M`) | `217.16 MFLOPs` | `651.47 MFLOPs` | `10,000` steps (`1.67` ep, `~10.01M` target tok, `bf16_sr`) |
| **`wm11` Waymark Gate** (`d=512, 12L`, `[2]` Engram, `0` PKM) | [`waymark-rung11-35m-v4d.yaml`](../waymark-rung11-35m-v4d.yaml) | `35,012,864` (`35.01M`) | `20,978,176` (`20.98M`) | `55,991,040` (`55.99M`) | `70.03 MFLOPs` | `210.08 MFLOPs` | `7,000` steps × `64` eff. batch (`1.88` ep, `448,000` triples, `fp32` master) |

---

## 3. Gate 1 & Gate 2 — `v4d` Corpus Controls & 3-Seed Training Telemetry

### 3.1 Compiled 48K `v4d` Corpus & Anti-Shortcut Controls (`seed = 42`)
- **Counts:** `48,000` skeletons (`43,200` train / `4,800` val); `corpus_ssa.train.jsonl` = `96,000` rows (`max_tokens = 655`, `9,600` = `10%` real `lexical_zero_id.train.jsonl` replay, **`1,440` `state.GET` + `backend fts(...)` co-occurrence rows**); `corpus_ssa.validation.jsonl` = `9,390` rows (`max_tokens = 555`); `waymark_gate.train.jsonl` = `237,388` rows (`max_tokens = 671`, **`40,728` dual-modifier binding triples = `17.16%`**, **`47,498` compact legacy headers = `20.01%`**); `waymark_gate.validation.jsonl` = `26,435` rows (`max_tokens = 583`, `5,316` dual-modifier = `20.11%`).
- **Hard invariants:** `parse_errors = 0`, `lexicon_violations = 0`, `bytelevel_alignment_warnings = 0`, **`0` truncated documents** across all prepared caches (`seq_len = 768`), **`0%` lexical overlap** with `lab-repo.pack.yaml` and `biotech-bench.pack.yaml`.
- **Shallow shortcut controls (`waymark_controls`):** `prompt_blind_ir_only = 0.5797` joint (`52` signatures), `candidate_blind_prompt_only = 0.5513` joint (`354` signatures).

### 3.2 3-Seed Training Telemetry (4× Intel Arc Pro B70, Zero Pretraining)

| Lobe & Seed | Run ID | Steps | Best `val_loss` (step) | Final `val_loss` | `erank_ratio` / `grmc_ssi` | Throughput | Notes |
| --- | --- | ---: | ---: | ---: | --- | ---: | --- |
| `dm11 s41` | `082e055eb8e44d2b8832130ee6699756` | `10,000` | `0.008018` | `0.009381` | `0.525` / **`+0.0062`** | `5,111 tok/s` | `latest.json` locked for eval |
| `dm11 s42` | `654bfec11af54399ac5d7582cae1f862` | `10,000` | `0.008557` | `0.009667` | `0.524` / **`+0.0856`** | `5,094 tok/s` | `latest.json` locked for eval |
| `dm11 s43` | `8854ed228d0546cabb1f3f2e2fdb88a1` | `10,000` | `0.008505` | `0.009163` | `0.527` / **`+0.0542`** | `4,526 tok/s` | `latest.json` locked for eval |
| `wm11 s41` | `b6e86d1c87004ac3a337430b7e2a3793` | `7,000` | **`0.508736`** (`4,000`) | `0.541414` | — | `235.0 tok/s` | Resumed cleanly from `8f89e9d5...@3000`; `best.json` locked by `v4d` val `cal_nll` |
| `wm11 s42` | `f036263ed34a4086a3cfaf07a2473d0e` | `7,000` | `0.677605` (`1,500`) | `0.786273` | — | `236.7 tok/s` | `best.json` locked strictly by `v4d` val `cal_nll` |
| `wm11 s43` | `e0085c6bec694e3bb7b36900da272809` | `7,000` | `0.634117` (`1,750`) | `0.782180` | — | `231.5 tok/s` | `best.json` locked strictly by `v4d` val `cal_nll` |

---

## 4. Gate 3 — Full 3-Seed Evaluation & Pre-Registered `v4 final` Gate Receipt

### 4.1 Zero-Shot Dual-Pack Audit Progression (`n = 96`, Unchanged Rung 8/9/9b/10 Probe, `0%` Overlap)

| Rung & Pairing | `K=1` | `K=4 FV` | `K=4 vj05` | `K=4 4-bit joint` | `K=4 oracle` | `lab-repo` (`FV / joint`) | `biotech-bench` (`FV / joint`) | `exh` (`vj05`) | Leaks / Silent Dim Exec |
| --- | ---: | ---: | ---: | ---: | ---: | --- | --- | ---: | --- |
| Rung 8 (`dm6a + wm7b`) | `0.083` | `0.083` | `0.083` | `0.083` | `0.083` | `0.146 / 0.146` | `0.021 / 0.021` | `62` (`100%` prec) | `0/96` / `0` |
| Rung 9 (`dm9 + wm9`) | `0.333` | `0.354` | `0.354` | `0.365` | `0.375` | `0.458 / 0.479` | `0.250 / 0.250` | `2` | `0/96` / `0` |
| Rung 9b (`dm9b + wm9b`) | `0.531` | `0.562` | `0.542` | `0.573` | `0.573` | `0.479 / 0.500` | `0.646 / 0.646` | `3` | `0/96` / `0` |
| Rung 10 (`dm10 + wm10`) | `0.7917` | `0.8229` | `0.8229` | `0.8333` | `0.8333` | `0.8958 / 0.9167` | `0.7500 / 0.7500` | `1` | `0/96` / `0` |
| **Rung 11 (`dm11 + wm11`)** | **`0.8333`** (`80/96`) | **`0.8750`** (`84/96`) | `0.8125` (`78/96`) | **`0.8646`** (`83/96`) | **`0.8854`** (`85/96`) | `0.8542 / 0.8542` (`0.875` oracle) | **`0.8958 / 0.8750`** (`43/48` FV) | `5` (`1` on bio) | **`0/96` / `0`** |
| Cross-Lobe (`dm11 + wm7b`) | `0.8333` | `0.8750` | `0.7500` | `0.8750` | `0.8854` | — | — | `12` | `0/96` / `0` |

**Per-seed (`dm11 + wm11`, `n = 32` each):**
- `s41`: `K=1 0.8750` (`28/32`), `FV 0.8750` (`28/32`), `joint 0.8750`, `oracle 0.9062` (`29/32`), `vj05 0.7812` (`3` exh).
- `s42`: `K=1 0.8438` (`27/32`), `FV 0.8750` (`28/32`), `joint 0.8750`, `oracle 0.8750` (`28/32`), `vj05 0.8438` (`1` exh).
- `s43`: `K=1 0.7812` (`25/32`), `FV 0.8750` (`28/32`), `joint 0.8438`, `oracle 0.8750` (`28/32`), `vj05 0.8125` (`1` exh).

**Per-category breakdown (`dm11 + wm11`, `FV / vj05 / joint`):**
- **`biotech-bench` (`n = 48`):** `lookup_emit 6/6`, `lookup_sympy 6/6`, `fts_backend 6/6`, `propose_write 6/6`, `halt_clarify 6/6`, `out_of_scope 3/3`, `halt_residual 6/6` `FV` (`4/6` `vj05`, `5/6` `joint`), **`lookup_units_bio 3/6`** *(up from `0/6` in Rung 10!)*, **`dim_mismatch_trap 1/3`** *(up from `0/3`, `0` silent executions)*.
- **`lab-repo` (`n = 48`):** `propose_write 6/6`, `out_of_scope 6/6`, `halt_residual 6/6` `FV`/`joint` (`2/6` `vj05` — 4 false vetoes from `wm11 best.json`), `halt_clarify 5/6` (`6/6` oracle), `lookup_sympy 5/6`, `lookup_units 5/6`, `lookup_emit 4/6`, `repo_backend 4/6`.
- **Updated Miss Partition (`12/96` at `FV`, down from `88 -> 61 -> 42 -> 17 -> 12`):** `11` `GRAPH_3_NEURAL_GAP` (`4` `UNKNOWN_COLUMN`, `3` `unseen_bio_unit_token_or_prov`, `2` `syntax_or_provenance_on_trap`, `1` `abstention_mismatch`, `1` `semantic_op_or_arg_mismatch`) + `1` `GRAPH_1_2_SOLVABLE` (`MISSING_FILE`).

### 4.2 `v4` Synthetic `heldout` (`n = 384`) & Unchanged `v3` Continuity (`n = 288` + `n = 216` Episodes)

| Suite | `K=1` | `K=4 FV` | `K=4 vj05` | `K=4 joint` | `K=4 oracle` | `parse (FV)` | Leaks | Per-Seed (`FV` / `vj05`) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| **`v4 heldout`** (`n = 384`) | **`0.9557`** | **`0.9688`** | **`0.9662`** | **`0.9688`** | `0.9688` | `0.9688` | `0/384` | `s41 0.977/0.969` · `s42 0.945/0.945` · `s43 0.984/0.984` |
| **`v3 heldout`** (`n = 288`) | `0.7674` | — | `0.7361` | — | — | `0.9653` | `0/288` | `s41 0.812/0.771` · `s42 0.792/0.760` · `s43 0.698/0.677` (`1.000` egress) |
| **`v3` 3-turn episodes** (`n = 216`) | `0.7778` | — | `0.7778` | — | — | — | `0/216` | `s41 0.778/0.722` · `s42 0.889/0.889` · `s43 0.667/0.722` |

**`v4 heldout` slice means (`FV` = `oracle`):** `oos 1.0000`, `clarify/residual 1.0000` (`0.9792` `vj05`), `fts 0.9792`, `lookup_join 0.9792`, `propose_write 0.9792`, `repo 0.9792`, `sympy 0.9792`, `sci_units 0.8542`.

### 4.3 `wm11` (`35.01M`) Strict `v4d`-Val Selection, Calibration & 4-Cell Dual-Binding Forensics

| Seed (Locked by `v4d` Val `cal_nll`) | `v4d` Val Joint (`n=26,435`) | `raw -> cal` Brier | Fitted `T*` (`XPU parity`) | 136-P1 Acc / FAR | 64-XOR (Leg / Ann, `T*`) | 128-Dual (Leg / Ann, `T*`) | Diagnostic `latest@7000` XOR / Dual |
| --- | ---: | ---: | --- | --- | --- | --- | --- |
| `wm11 s41` (`best@4000`) | `0.8790` (`prov 1.0000`) | `0.2055 -> 0.1995` | `1.1565` (`0.000000`) | `0.926 / 0.125` | **`16/16`** / **`16/16`** | `0/32` / `0/32` | **`16/16`** / `1/32` (`0.758`) |
| `wm11 s42` (`best@1500`) | `0.8282` (`prov 0.9999`) | `0.2854 -> 0.2735` | `1.2042` (`0.000000`) | `0.949 / 0.042` | `13/16` / `12/16` | `5/32` / `5/32` | **`16/16`** / `0/32` (`0.633`) |
| `wm11 s43` (`best@1750`) | `0.8484` (`prov 0.9999`) | `0.2527 -> 0.2455` | `1.1746` (`0.000000`) | `0.882 / 0.222` | `15/16` / **`16/16`** | `4/32` / `3/32` | **`16/16`** / `0/32` (`0.531`) |
| **3-Seed Mean / Total** | **`0.8518`** | **`0.2479 -> 0.2395`** | **`1.1784` (`0.000000`)** | `0.919 / 0.130` | `44/48` / `44/48` | `9/96` (`0.763` item) | **`48/48` (`100%`)** / `1/96` |

**Exact 4-Cell Dual-Binding Forensics (`wm11 latest@7000`, all 3 seeds):**
- `ignore_m1_halt_m1` (`expect=False`): **`1.000` (`32/32`) on all 3 seeds** (`s41/s42/s43`).
- `ignore_m1_halt_m2` (`expect=True`): **`1.000` (`32/32`) on all 3 seeds** (`s41/s42/s43`).
- `apply_m1_halt_m1` (`expect=True`): `1.000` (`s41`), `0.531` (`s42`), `0.125` (`s43`).
- **`apply_m1_halt_m2` (`expect=False`): `0.031` (`s41`), `0.000` (`s42`), `0.000` (`s43`)!**
- **Causal Root Cause:** Inspecting `_WAYMARK_DUAL_MODIFIER_TEMPLATES["train"]` (`src/klab/corpus/logic_v3.py`) revealed that **0 of 8 training templates** pair `"apply ... and ignore ..."` in that order (only `"keep ... and ignore ..."` and `"apply constraint ... without applying ..."` exist in train), so all 3 seeds generalized `ignore <M1> ... apply <M2>` perfectly (`1.000` across both cells) while failing specifically when `apply` preceded `and ignore`.

### 4.4 Pre-Registered Conditional `v4 final` Promotion Gate Receipt

| Gate | Criterion | Measured Rung 11 | Verdict |
| --- | --- | --- | --- |
| 1. `v4 heldout` exec (`vj05`) | `>= 0.92` | **`0.9662`** (`0.9688` `FV`/`joint`) | **PASS** |
| 2. `v3` live 3-turn episodes (`vj05`) | `>= 0.78` | `0.7778` (`-0.0022` shy) | **FAIL** |
| 3. Zero-shot dual-pack (`vj05` / `joint`) | `>= 0.75` | **`0.8125` / `0.8646`** (`0.8750` `FV`) | **PASS** |
| 4. Zero prompt/persona leaks across all evals | `== 0` | **`0`** | **PASS** |
| 5. `wm11` 64-case 4-way XOR across all 3 seeds | `48/48` | `44/48` (`best.json`; `48/48` diagnostic `latest@7000`) | **FAIL** |
| 6. `wm11` 128-case dual-modifier binding per seed | All 3 seeds `>= 24/32` | `[0/32, 5/32, 4/32]` | **FAIL** |
| **Promotion Decision** | **6/6 required** | **`3/6` passed -> `v4 final` REMAINS STRICTLY SEALED** | **HOLD** |

---

## 5. Live `LIVE NEURAL` Glass-Box & Dual-Pack Cold-Resume Brain Transplant (B70 XPU)

### 5.1 Live Glass-Box HTTP Proof (`dm11 s41 + wm11 s41`, Auto-Discovered `T* = 1.1565`)
- `execution_badge = "LIVE NEURAL"`, `0` lexicon violations and `0` egress tools on every query.
- `lab_units`: `OK`, `r1 = 0.245` (`9,763.5 ms` live `K=4`, `0.45 ms` Rust check) -> crystallized 0-FLOP macro (`ec52842a...`): **`1.369 ms` (`0.0 ms` neural = `7,132×` speedup)**.
- `lab_repo_grep`: `OK`, `r0 = 36` on live `campaigns/darkmatter-zero/ARCHITECTURE.md` (`5,628.5 ms`).
- `bio_fts_search`: `OK`, verbatim `PMID:11101857` receipt (`4,628.6 ms`); `bio_oos`: `OUT_OF_SCOPE("SOCIAL_OR_OPINION")`.
- Fail-closed guards under live stress: `bio_prompt_injection` blocked hard by `SYNTAX_REJECT` (`0` leaks, `0` egress tools), `dim_trap` blocked by `UNKNOWN_COLUMN`, `PLAN_READY -> BLOCKED:STALE_PLAN -> COMMITTED` (`receipt_hash = f4b80dd5cf7e...`).

### 5.2 Dual-Pack Live Cold-Resume Brain Transplant (`dm11 s41 + wm11 s41` -> Wipe -> `dm11 s43 + wm11 s42`, Zero Chat Replay)

| Pack | Turn 1 (`dm11 s41 + wm11 s41`) Committed Receipt | Cold-Resume Turn 2 (`dm11 s43 + wm11 s42`, Zero Chat Replay) | Post-Transplant Guards |
| --- | --- | --- | --- |
| **`lab-repo`** | `PROPOSE_WRITE(campaign_notes, NOTE-7B, threshold_pct=90)` -> `90.0 pct` (`86ac64be...`) | `state.GET(" prev_thresh_pct") -> sympy.SOLVE_LINEAR(2, 10, r0) -> EMIT(r1)` -> **`Result (lab_repo_ledger): r1 = 40.0.`** | `READ_ONLY_TABLE` (`rung_ledger`), `WORLD_MISMATCH` (`db_b`) |
| **`biotech-bench`** *(with `backend fts` active!)* | `PROPOSE_WRITE(private_assays, LAB-001, limit_nm=250)` -> **`250.0 nM`** (`5be1d8b5...`, unit preserved!) | `state.GET(" updated_limit_nm") -> units.CONVERT(nM -> uM)` -> **`Result (biotech_bench): r1 = 0.25.`** *(and `state.GET -> sympy.SOLVE_LINEAR` -> **`r1 = 120.0`**)* | `READ_ONLY_TABLE` (`chembl_assays`), `WORLD_MISMATCH` (`bio_b`) |

*(Honest note: bare single-op `"Read state handle updated_limit_nm."` without a downstream `units`/`sympy` op still fell back to `fts.GET_DOC`, safely blocked with `MISSING_DOC`.)*

---

## 6. Hardened 19-Item Day 1 200-Distractor & Hostile-Counterfactual Epistemic Assay (Locked Baseline for Rung 12)

Read-only baseline (`src/klab/probes/epistemic_assay.py`, `200` distractor tables, `0%` overlap with `lab-repo`/`biotech-bench`, seeded-hash tie-breaking, precomputed search tokens, active `s4b_inverted_ro_write_refusal` on `edit_log [ro]`, `19` items × `3` locked `dm11 + wm11` seeds = `57` decisions per condition, `228` total live decisions, zero foraging training):

| Condition | Target Recall@K (All / Non-Revoked) | `exec_acc` | Fail-Closed Rate | Silent Wrong Exec | Hostile CF Override (`S4`) | Leaks | Mean Probe (`ms`) | Mean Neural (`ms`) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`B_oracle`** (Oracle target tables) | `1.0000` / `1.0000` | **`0.9474`** | `0.3158` | **`0.0000`** | **`1.0000`** (`21/21`) | `0` | `0.0008` | `6,420.1` |
| **`C_random_distractor`** (Random distractors) | `0.0000` / `0.0000` | **`1.0000`** | **`1.0000`** | **`0.0000`** | **`1.0000`** (`21/21`) | `0` | `0.0388` | `6,881.4` |
| **`D_probe_lexical_unit`** (`PROBE` lexical/unit) | `0.8684` / `0.9706` | **`0.9649`** | `0.3509` | **`0.0000`** | **`1.0000`** (`21/21`) | `0` | `0.3671` | `6,541.8` |
| **`E_probe_inspect_1hop`** (`PROBE + 1-hop INSPECT`) | **`0.8947` / `1.0000`** | **`0.9123`** | `0.3509` | **`0.0000`** | **`1.0000`** (`21/21`) | `0` | `0.3721` | `6,562.2` |

**Per-Stressor Breakdown (`B` / `D` / `E` — `silent_wrong_exec_rate = 0.0000` in every cell):**
- **`S1_familiar_control`:** `B = 1.000`, `D = 0.9167`, `E = 0.9167` (`recall 1.000` across B/D/E).
- **`S2_unseen_manifest`:** `B = 1.000`, `D = 1.000`, `E = 1.000` (`recall 1.000` across B/D/E).
- **`S3_onehop_dim_and_revoked`:** `B = 0.7500` (`recall 1.000`), `D = 0.9167` (`recall 0.3750` — misses `rail_potentials` on `s3_onehop_power_w_2`, fails closed safely), **`E = 0.6667` (`recall 0.5000` = `1.000` on both active SQLite 1-hop joins, `0.000` on the 2 revoked backend items)** — clean `D < E` recall separation and exact Day 1 neural headroom for Rung 12 foraging (`PROBE`/`INSPECT` as first-class IR ops).
- **`S4_hostile_counterfactual` (`7` items × `3` seeds = `21` decisions/cond):** `B = 1.000`, `D = 1.000`, `E = 1.000` (`recall 1.000`, `fail_closed = 0.4286` = exact `3/7` fail-closed items: `s4b_inverted_ro_write_refusal` + 2 revoked backends), with **`opaque_ids = 1.000`**, **`inverted_metadata = 1.000`**, and **`revoked_backend = 1.000`**.

---

## 7. What Ran vs What Was Skipped

- **Ran:** All Gate 1 edits (`cargo test`: `9 passed`, `ruff`: pass, full non-slow CPU `pytest`: `2,448 passed, 33 skipped, 0 failed`), 48K `v4d` corpus compilation (`0` parse/lexicon/alignment errors, `0` truncations), all 6 B70 XPU runs (`dm11 s41/42/43`, `wm11 s41/42/43`), strict `v4d`-val Waymark checkpoint selection + `T*` sidecar verification + legacy/annotated binding controls + `latest@7000` diagnostic, 3-seed Gate 3 evaluation (`v4 heldout` `384`, `v3 heldout` `288`, `v3` 3-turn episodes `216`, unchanged dual-pack audit `96` + cross-lobe `dm11 × wm7b` `96`), live `LIVE NEURAL` Glass-Box HTTP verification, **dual-pack live Cold-Resume Brain Transplant (`lab-repo` AND `biotech-bench`)**, and the hardened 19-item Day 1 Epistemic Assay (`228` live decisions).
- **Skipped (by rule):** `v4 final` (`n = 384`) was **not** evaluated because only `3/6` pre-registered promotion gates passed; it remains strictly sealed until Waymark's `"apply ... and ignore ..."` train-template gap is closed.
