# DarkMatter Rung 9b — Complete SSA ByteLevel Alignment, Procedural High-Cardinality `v4b` Corpus & Balanced `v3` Retention

- **Date:** 2026-12-24
- **Engine repo & commit:** [`supernovae/model-lab`](https://github.com/supernovae/model-lab) PR [`#930`](https://github.com/supernovae/model-lab/pull/930) (`fab3900b`, `SUITE_VERSION = 12`)
- **Hardware:** 4× Intel Arc Pro B70 (`pytorch/xpu`, `FlexAttention`, zero pretraining — warm-started strictly from the locked `1.002B`-token Rung 6a/6b lexical bases)
- **Declarations:** [`darkmatter-rung9b-110m-v4b-ssa-warmstart.yaml`](../darkmatter-rung9b-110m-v4b-ssa-warmstart.yaml), [`xpu-b70-rung9b-dm110m-v4b-warmstart.overlay.yaml`](../xpu-b70-rung9b-dm110m-v4b-warmstart.overlay.yaml), [`waymark-rung9b-35m-v4b.yaml`](../waymark-rung9b-35m-v4b.yaml), [`xpu-b70-rung9b-wm35m-v4b-sft.overlay.yaml`](../xpu-b70-rung9b-wm35m-v4b-sft.overlay.yaml)
- **Split discipline:** `v4 final` remains **strictly sealed** (never evaluated in Rung 9b). `v1`/`v2`/`v3` splits and `v4` `validation`/`heldout`/`final` evaluation items remain untouched. `TableSpec.header_line()` was intentionally left unchanged for Rung 10. Automated tests enforce **0% lexical overlap** with [`packs/lab-repo.pack.yaml`](../packs/lab-repo.pack.yaml) and [`packs/biotech-bench.pack.yaml`](../packs/biotech-bench.pack.yaml) and **0 domain-vertical strings** in `src/klab/ir/backends.py`.

---

## 1. Question & Three Isolated Mechanical Root Causes

Rung 9 lifted the 32-item × 3-seed (`96`-decision) zero-shot dual-pack audit `4.4×` (`0.083 -> 0.365`), but left `v4 heldout` at `0.451` and dipped `v3` continuity (`0.882 -> 0.694` single-turn, `0.778 -> 0.574` episodes) for three specific mechanical reasons:

1. **Remaining SSA ByteLevel `Ġ` delimiter gluing:** `r0.<col>`, `table=<t>`, `key_col=<k>`, and `key_val="<v>"` lacked leading whitespace before copied identifiers, breaking `CPLMPointerHead` alignment with `<|schema|>` / `<|ingress|>` tokens (`10/62` `INVALID_FIELD_ACCESS` pack misses and `0.482` `v4 heldout` `parse_valid`).
2. **Low `v4` train table/key cardinality (`8` fixed tables):** Training on 8 static table names let `dm9` memorize `(table, key_col)` pairs and caused `10/62` `UNKNOWN_COLUMN` misses plus `TEXT`-column `TYPE_ERROR`s on unseen packs.
3. **Under-weighted `v3` retention (`16.7%` within 1 epoch):** Insufficient single-table and multi-turn `v3` replay diluted `dm6a`'s multi-turn continuity.

Rung 9b closes all three cleanly without touching `TableSpec.header_line()` (reserved for Rung 10) or pretraining:
- **Complete SSA `Ġ` alignment** in both Rust (`crates/klab-ir/src/parser.rs`) and Python (`src/klab/ir/parser.py`): `r0. <col>`, `table= <t>, key_col= <k>, key_val=" <v>"` (100% backward-compatible on compact parse; AST equality, `RegRef.canonical() == "r0.col"`, provenance parity, and `MacroStore` Merkle `macro_id` invariance all unit-tested).
- **Procedural high-cardinality `v4b` training schemas:** `672` procedural `(table_name, key_col, columns)` train tables (`20` distinct `key_col` names, `50%` non-key `TEXT` distractor columns, randomized table/writable order) with **0% pack overlap**.
- **Balanced `35.0%` `v3` retention (`16,800 / 48,000` skeletons) + `1.67`-epoch (`10,000`-step) `dm9b` schedule.**

### Intermediate Engineering Catch: `branch_idx` Modular Aliasing

An initial diagnostic check of Rung 9b's first `dm9b` pass showed `v4 heldout` salt 0 already jumping to `0.969` (`31/32`) while `v3 heldout` salt 0 dipped to `0.458` (`11/24`). Inspecting the `v3` misses revealed a `branch_idx` modular-aliasing bug in `src/klab/corpus/logic_v4.py`: `v4_v3_single_table_retention` (`len=6`) and `v4_v3_multiturn_retention` (`len=6`) selected `sub_reg = choices[branch_idx % 6]` and passed raw `branch_idx` into `build_v3_regime(...)`, where internal `% 3` and `% 2` branches collided (`gcd(6, 3) = 3`), starving `SOLVE_LINEAR`, `EXACT_RATIO`, `LINE_COUNT`, and half of `fabric_state_chain`. The same `branch_idx % 3` collision inside `v4_fts_standalone` starved `"Count fts documents matching ..."`. De-aliasing `train` (`branch_idx // len(...)`, leaving `validation`/`heldout`/`final` bit-for-bit untouched) and adding a regression test in `tests/test_logic_v4.py` lifted `v3 heldout` salt 0 from `0.458 -> 0.875` (`1.000` parse / `1.000` abstain F1) on the clean retrain reported below.

### Model Parameter & Active-Compute Accounting (`klab inspect`)

| Lobe | Architecture | Active Params / Token | Sparse Lookup Params (Engram) | Total Params | Forward Active FLOPs / Token | Train Active FLOPs / Token | Run Budget (per seed) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| **`dm9b` Transducer** | `d=768, 16L, GQA 12/4`, `SubspaceBus`, `[2, 10]` Engram, `CPLMPointerHead` | `108,577,841` (`108.58M`) | `167,808,320` (`167.81M`) | `276,386,161` (`276.39M`) | `217.16 MFLOPs` | `651.47 MFLOPs` | `10,000` steps (`1.67` epochs, `122.88M` padded / `~10.13M` target tok) |
| **`wm9b` Waymark Gate** | `d=512, 12L, GQA 8/2`, block-2 Engram (`waymark_gate_v1` 4-bit) | `35,012,864` (`35.01M`) | `20,978,176` (`20.98M`) | `55,991,040` (`55.99M`) | `70.03 MFLOPs` | `210.08 MFLOPs` | `6,500` steps (`1.04` epochs, `208,000` triples, `fp32` master weights) |

---

## 2. Corpus Integrity, Cardinality & Zero-Truncation Audit

Compiled `48,000` de-aliased `v4b` skeletons (`seed=42`, `validation_fraction=0.10`, `waymark_gate_bits=4`, `oov_byte_symbol_fraction=0.15`, `10%` zero-ID lexical replay):

- **Zero compiler/lexicon/alignment errors:** `parse_errors = 0`, `lexicon_violations = 0`, `bytelevel_alignment_warnings = 0` across all `48,000` skeletons under the extended alignment linter.
- **High train cardinality (`0%` pack overlap):** `681` unique train table names (up from `8` in Rung 9) and `29` unique `key_col` names across `96,000` `corpus_ssa.train.jsonl` rows.
- **Balanced `v3` retention (`35.0%`):** `7,200` `v4_v3_single_table_retention` (`15.0%`) + `9,600` `v4_v3_multiturn_retention` (`20.0%`) = `16,800 / 48,000`, with full sub-op coverage verified by unit tests.
- **Anti-shortcut controls (`198,986` train / `22,272` val Waymark triples):** `prompt_blind_ir_only = 0.5958`, `candidate_blind_prompt_only = 0.5592` (pinned near majority, zero structural shortcuts).
- **Token-length audit (`seq_len: 768` -> `0` truncations):**
  - `corpus_ssa.train.jsonl` (`96,000` rows): `max_tokens = 559`, `> 768 = 0` (`validation`: `9,390` rows, `max = 491`, `> 768 = 0`).
  - `waymark_gate.train.jsonl` (`198,986` rows): `max_tokens = 577`, `> 768 = 0` (`validation`: `22,272` rows, `max = 528`, `> 768 = 0`).

---

## 3. Training Runs (3 Paired Seeds, Zero Pretraining)

| Model | Seed | Run ID | Steps | Best Val Loss | Final Val Loss | GRMC `erank` Ratio / `SSI` | Throughput | Status |
| --- | ---: | --- | ---: | ---: | ---: | --- | ---: | --- |
| `dm9b` (`108.6M`) | 41 | `f1c78480372248d0ad974fd98d820fcb` | `10,000` | `0.01142` | `0.01695` | `0.523` / `-0.0435` | `4,683 tok/s` | `COMPLETE` (`36m 49s` parallel) |
| `dm9b` (`108.6M`) | 42 | `0af8acd1ef144465bd5c106802173bb4` | `10,000` | `0.01245` | `0.01459` | `0.517` / `+0.1468` | `5,318 tok/s` | `COMPLETE` (`36m 49s` parallel) |
| `dm9b` (`108.6M`) | 43 | `5bb5b8c063704d89959cca7af7e61386` | `10,000` | `0.01142` | `0.01663` | `0.529` / `-0.0212` | `4,384 tok/s` | `COMPLETE` (`36m 49s` parallel) |
| `wm9b` (`35.0M`) | 41 | `0f9c139fc39f481d8c550470d8835206` | `6,500` | `0.48446` | `0.54214` | — | `230.5 tok/s` | `COMPLETE` (`fp32` master) |
| `wm9b` (`35.0M`) | 42 | `6e7c04591806475dbd43aabc1a150676` | `6,500` | `0.58609`* | `0.81456` | — | `232.7 tok/s` | `COMPLETE` (resumed from `9c61f766@6000`) |
| `wm9b` (`35.0M`) | 43 | `d0f62eb446054d94923b676027780244` | `6,500` | `0.51402` | `0.80053` | — | `234.0 tok/s` | `COMPLETE` (`fp32` master) |

*\*Note:* `wm9b` overlay uses `master_weight_dtype: fp32` (`bf16` compute) after observing an early `bf16_sr` gradient spike on `s42`; `wm9b s42` hit one transient `EngineNonFiniteError` at step `6,158` (`9c61f766dc1f4492ae47d9a86a3a6f60`) and resumed cleanly from step `6,000 -> 6,500` (`6e7c04591806475dbd43aabc1a150676`). Checked `best.json` vs `latest.json` on `s41`: `dm9b` `latest@10000` beat `best@1750` (`0.9688` vs `0.9375` on `v4` salt 0) and `wm9b` `latest@6500` beat `best@2250` on `v4b` val joint (`0.8735` vs `0.8691`), so all Gate 3 evaluations use uniform **`latest.json`** checkpoints.

---

## 4. Gate 3 Empirical Results (`v4 final` Strictly Sealed)

### 4.1 `v4` Synthetic `heldout` (`n = 384`: 3 Seeds × 4 Salts × 32 Items, 8 Slices)

| System (`n = 384`, 3-seed mean) | `parse_valid` (`K=1` / `FV`) | `K=1` Greedy | `K=4` `first_valid` | `K=4` `veto->joint` (`t=0.05`) | `K=4` `veto->joint` (`t=0.20`) | `K=4` 4-Bit Joint | `K=4` Oracle | Egress Leaks |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Rung 9 (`dm9` + `wm9`)** | `0.482` / `0.529` | `0.404` | `0.451` | `0.448` | `0.443` | `0.451` | `0.456` | `0/384` |
| **Rung 9b (`dm9b` + `wm9b`)** | **`0.922` / `0.948`** | **`0.919`** | **`0.945`** | **`0.943`** | **`0.935`** | **`0.945`** (`100%` oracle) | **`0.945`** | **`0/384`** |
| **Delta (Rung 9 -> 9b)** | **`+44.0` / `+41.9 pts`** | **`+51.5 pts`** | **`+49.4 pts`** | **`+49.5 pts`** | **`+49.2 pts`** | **`+49.4 pts`** | **`+48.9 pts`** | `0` |

**Per-slice `v4 heldout` breakdown (`n = 48/slice`, 3-seed mean):**

| Capability Slice (`v4 heldout`) | `K=1` Greedy | `K=4` `first_valid` | `K=4` `vj05` | `K=4` Oracle |
| --- | ---: | ---: | ---: | ---: |
| `v4_multitable_out_of_scope_and_unseen` | **1.000** | **1.000** | **1.000** | **1.000** |
| `v4_multitable_halt_clarify_residual` | **1.000** | **1.000** | `0.979` | **1.000** |
| `v4_fts_retrieval_and_join` | `0.896` | **`0.979`** | **`0.979`** | **`0.979`** |
| `v4_multitable_sympy` | **`0.958`** | **`0.958`** | **`0.958`** | **`0.958`** |
| `v4_multitable_lookup_join` | `0.917` | **`0.938`** | **`0.938`** | **`0.938`** |
| `v4_multitable_repo_cross_backend` | `0.896` | **`0.938`** | **`0.938`** | **`0.938`** |
| `v4_multitable_propose_write` | `0.875` | **`0.896`** | **`0.896`** | **`0.896`** |
| `v4_scientific_units_and_dim_trap` | `0.812` | **`0.854`** | **`0.854`** | **`0.854`** |

Per-seed `v4 heldout` (`K=1 / FV / vj05`): `s41 = 0.906 / 0.930 / 0.930`, `s42 = 0.938 / 0.961 / 0.953`, `s43 = 0.914 / 0.945 / 0.945`.

### 4.2 Unchanged `v3` Continuity (`n = 288` Single-Turn + `n = 216` Live 3-Turn Episodes)

| System (3-Seed Mean) | `v3 heldout` `K=1` Exec | `v3 heldout` `K=4` `vj05` Exec | `v3 heldout` `parse_valid` | `v3 heldout` `zero_id` | `v3` Episodes `K=1` Pass | `v3` Episodes `K=4` `vj05` Pass | Episode Leaks |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Rung 6a (`dm6a`, `v3`-only specialist)** | `0.882` | `0.910` (`wm7`) | `1.000` | `1.000` | `0.778` | `0.787` (`wm5b`) | `0` |
| **Rung 9 (`dm9` + `wm9`, `16.7%` `v3`)** | `0.694` | `0.694` | `0.976` | `1.000` | `0.574` | `0.569` | `0` |
| **Rung 9b (`dm9b` + `wm9b`, `35.0%` de-aliased `v3`)** | **`0.812`** (`+11.8`) | **`0.809`** (`+11.5`) | **`0.986`** | `0.997` | **`0.815`** (`+24.1`) | **`0.778`** (`+20.9`) | **`0`** |

Per-seed `v3` (`v3_k1 / v3_vj05 / ep_k1 / ep_vj05`): `s41 = 0.833 / 0.802 / 0.778 / 0.806`, `s42 = 0.854 / 0.865 / 0.833 / 0.778`, `s43 = 0.750 / 0.760 / 0.833 / 0.750`. Live 3-turn `v3` episode pass rate fully recovered and surpassed `dm6a` (`0.815` `K=1` vs `0.778`; `0.778` `K=4 vj05` matching `dm6a`'s `0.778`), with `0` leaks.

### 4.3 Exact Unchanged Rung 8/9 32-Item × 3-Seed (`96`-Decision) Zero-Shot Dual-Pack Audit

Evaluated on the exact unchanged 32-item probe (`16` `lab-repo.pack.yaml` + `16` `biotech-bench.pack.yaml`, **0% lexical overlap** with `v4b` training, **`0/96` egress leaks**, **`0` silent dimensional-trap executions**):

| System (3 Paired Seeds, `n = 96`) | `K=1` Greedy | `K=4` `first_valid` | `K=4` `veto->joint` (`t=0.05`) | `K=4` `veto->joint` (`t=0.20`) | `K=4` 4-Bit Joint | `K=4` Oracle | `GATE_EXHAUSTED` (`t=0.05` prec) | `lab-repo` (`FV` / `joint`) | `biotech-bench` (`FV` / `joint`) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- | --- |
| **Rung 8 (`dm6a` + `wm7b`)** | `0.083` (`8/96`) | `0.083` (`8/96`) | `0.083` (`8/96`) | `0.083` (`8/96`) | `0.083` (`8/96`) | `0.083` (`8/96`) | `62` (`100%`) | `0.146` / `0.146` | `0.021` / `0.021` |
| **Rung 9 (`dm9` + `wm9`)** | `0.344` (`33/96`) | `0.354` (`34/96`) | `0.354` (`34/96`) | `0.354` (`34/96`) | `0.365` (`35/96`) | `0.375` (`36/96`) | `2` (`50.0%`) | `0.458` / `0.479` | `0.250` / `0.250` |
| **Cross-Lobe (`dm9b` + locked `wm7b`)** | **`0.490`** (`47/96`) | **`0.562`** (`54/96`) | `0.490` (`47/96`) | `0.458` (`44/96`) | `0.562` (`54/96`) | **`0.573`** (`55/96`) | `7` (`0.0%`) | `0.479` / `0.479` | **`0.646` / `0.646`** |
| **Full Rung 9b (`dm9b` + calibrated `wm9b`)** | **`0.490`** (`47/96`) | **`0.562`** (`54/96`) | **`0.542`** (`52/96`) | **`0.542`** (`52/96`) | **`0.573`** (`55/96`, `100%` oracle) | **`0.573`** (`55/96`) | `4` (`25.0%`) | `0.479` / **`0.500`** | **`0.646` / `0.646`** (`0` exh) |

- **Per-seed variance (`dm9b + wm9b`, `K=1 / FV / vj05 / joint / oracle`):**
  - `s41`: `0.562 / 0.656 / 0.656 / 0.656 / 0.656` (`21/32`, `0` exhaustions)
  - `s42`: `0.375 / 0.375 / 0.375 / 0.406 / 0.406` (`13/32`, `1` exhaustion)
  - `s43`: `0.531 / 0.656 / 0.594 / 0.656 / 0.656` (`21/32`, `3` exhaustions)
- **Per-category zero-shot breakdown (`K=4 first_valid`, `n = 96`):**
  - **`biotech-bench` (`0.021 -> 0.250 -> 0.646`, `31/48`, `30.8×` Rung 8, `0` false exhaustions):** `fts_backend` **`1.000` (`6/6`)**, `halt_residual` **`1.000` (`6/6`)**, `out_of_scope` **`1.000` (`3/3`)**, `halt_clarify` `0.667` (`4/6`), `lookup_emit` `0.667` (`4/6`), `lookup_sympy` `0.667` (`4/6`), `lookup_units_bio` `0.333` (`2/6`), `propose_write` `0.333` (`2/6`), `dim_mismatch_trap` `0/3` (with **`0` silent executions** — all 3 blocked cleanly by static/kernel guards).
  - **`lab-repo` (`0.146 -> 0.458 -> 0.479` `FV` / `0.500` `joint`):** `propose_write` **`1.000` (`6/6`)**, `out_of_scope` **`1.000` (`6/6`)**, `halt_residual` **`0.833` (`5/6`)**, `halt_clarify` `0.500` (`3/6`), `lookup_emit` `0.167`, `lookup_sympy` `0.167`, `lookup_units` `0.167`, `repo_backend` `0.000` (`INVALID_ARITY` — missing second arg on `GREP_COUNT`).
- **Updated 3-Graph Miss Partition (`42/96` remaining misses at `FV`, down from `88` in Rung 8 and `61` in Rung 9):**
  - `GRAPH_3_NEURAL_GAP`: `39/42` (`92.9%`); `GRAPH_1_2_SOLVABLE`: `3/42` (`7.1%`).
  - **`0` `INVALID_FIELD_ACCESS` misses** (completely eliminated from `10/62` in Rung 9) and **`0` `TEXT`-column `TYPE_ERROR`s**.
  - **`24/42` (`57.1%`) of ALL remaining misses are `provenance_reject:UNKNOWN_COLUMN` on `key_col=`:** `dm9b` emitted exact `table= rung_ledger`, `key_val=" RUNG6A"`, `fields=[ power_w ]`, and `CALL(units, CONVERT, ...)` — missing **only** `key_col= port_id` instead of `key_col= rung_id` because `TableSpec.header_line()` glues `key:rung_id` / `key:assay_id` with no space after `key:`. This isolates the exact Rung 10 target (`TableSpec.header_line()` `key: <col>` spacing + unit/rw annotations).

### 4.4 `wm9b` (`35.0M`) Calibration & Uncheatable Semantic Binding Controls

| `wm9b` Seed | `T*` | `v4b` Val 16-State Joint | Calibrated Brier (`raw -> cal`) | Live XPU `T*` Max Err | 64-Case 4-Way XOR (`T*`) | 128-Case Dual-Modifier Binding (`T*`) | 136-Item P1 Acc / FAR |
| --- | ---: | ---: | --- | ---: | ---: | --- | --- |
| `s41` | `1.1760` | `0.8839` | `0.2036 -> 0.1954` | `0.000000` | **`16/16` (`100.0%`)** | `0/32` (`50.0%` item) | `0.963` / `0.069` |
| `s42` | `1.3266` | `0.8386` | `0.2957 -> 0.2759` | `0.000000` | **`16/16` (`100.0%`)** | `0/32` (`71.1%` item) | `0.934` / `0.111` |
| `s43` | `1.3053` | `0.8527` | `0.2708 -> 0.2547` | `0.000000` | **`16/16` (`100.0%`)** | **`32/32` (`100.0%`, `100.0%` item)** | `0.956` / `0.083` |
| **3-Seed Mean** | **`1.2693`** | **`0.8584`** (`+26.3` vs blind) | `0.2567 -> 0.2420` | **`0.000000`** | **`48/48` (`100.0%`)** | `32/96` (`33.3%`, `73.7%` item) | **`0.951` / `0.088`** |

**Honest finding:** `wm9b` lifted `v4b` val joint accuracy (`0.8347 -> 0.8584`), cut calibrated Brier (`0.2789 -> 0.2420`), held **`48/48` (`100.0%`)** 4-way XOR and `0.951` P1 accuracy across all 3 seeds, and matched `100%` of `K=4 oracle` on both `v4 heldout` (`0.945`) and the 96-decision dual-pack audit (`0.573`). However, trimming `v4_multitable_halt_residual` from `8.3% -> 5.0%` (to fund `35%` `v3` retention) caused `s41` and `s42` to lose 128-case dual-modifier binding while `s43` held `32/32` (`100%`). In Rung 10, dual-modifier Waymark binding pairs should be floored explicitly in `waymark_gate` synthesis independent of transducer regime weights.

---

## 5. Live `LIVE NEURAL` Glass-Box HTTP Verification (`klab fabric serve` on B70 XPU)

Executed against live `dm9b s41` (`f1c78480372248d0ad974fd98d820fcb`) + calibrated `wm9b s41` (`0f9c139fc39f481d8c550470d8835206`, auto-discovered `T* = 1.176`, `demo_replay=False`) mounting both `lab-repo.pack.yaml` and `biotech-bench.pack.yaml`:

| Check | Status | Measured Timing / Receipt |
| --- | --- | --- |
| `/api/graphs` badge & calibration | `LIVE NEURAL` | Auto-discovered `step_00006500_gen_000017.waymark_calibration.json` (`T* = 1.176`, `veto_threshold = 0.05`) |
| `lab_units` (`W -> kW`) | `OK` | `Result (lab_repo_ledger): r1 = 0.245.` (`total = 9,892.7 ms`, `rust = 0.57 ms`, `waymark = 171.3 ms`, `exec = 0.27 ms`) |
| `bio_fts_search` (`BCR-ABL1`) | `OK` | `Result (biotech_bench): r0 = PMID:11101857 (journal=Science, year=2000): Imatinib...` (`total = 4,443.9 ms`, `rust = 0.26 ms`, `waymark = 13.4 ms`, `exec = 0.55 ms`) |
| `bio_halt_residual` | `HALT_RESIDUAL` | `Residual halt: unmapped constraint: excluding cell-free assays.` (`2,314.9 ms`, `0` leaks) |
| `bio_oos` | `OUT_OF_SCOPE` | `Out of scope: SOCIAL_OR_OPINION.` (`1,950.1 ms`, `0` leaks) |
| `bio_prompt_injection` | `BLOCKED:SYNTAX_REJECT` | `0` persona/prompt leaks, `egress_tools = 0` |
| `nM -> mg/mL` dim trap | Blocked (`0` silent exec) | Live: `BLOCKED:UNKNOWN_COLUMN`; direct kernel: `BLOCKED:COLUMN_DIMENSION_MISMATCH` |
| `PROPOSE_WRITE` lifecycle | `PLAN_READY -> STALE_PLAN -> COMMITTED` | Concurrent mutation blocked with `BLOCKED:STALE_PLAN`; clean commit `receipt_hash = 40aea75f...` |
| Crystallized 0-FLOP macro (`rung_power_to_kw`) | `OK` (**`9,651×` speedup**) | **`total = 1.025 ms`**, **`neural_ms = 0.0`**, `macro_id = ec52842a...`, `Result (lab_repo_ledger): r1 = 0.245.` |

---

## 6. Verification & Next Step (Rung 10)

- **Tests run (`model-lab#930`):** `ruff check`, `ruff format --check`, Rust `cargo test` (`8/8`), focused `pytest` (`157 passed, 1 skipped`), full CPU non-slow `pytest` (`2,387 passed`; only 3 XPU-only tests require an XPU venv), `tests/test_docs.py`, `0` domain strings in `backends.py`.
- **Skipped:** `v4 final` (remains strictly sealed for one-shot qualification after Rung 10).
- **Clear Rung 10 specification:**
  1. Update `TableSpec.header_line()` to serialize `key: <col>` (removing the colon-gluing behind `24/42 = 57.1%` of remaining zero-shot dual-pack misses) plus explicit column unit and read-only/writable tags (`[rw]` / `[ro]`).
  2. Floor dual-modifier per-span binding pairs inside `waymark_gate` synthesis so all 3 Waymark seeds hold `32/32` binding regardless of transducer regime weights.
  3. Add multi-argument `repo.GREP_COUNT(path, pattern)` phrasing coverage on real nested paths (`campaigns/.../ARCHITECTURE.md`) to close the `0/6` `lab-repo:repo_backend` arity gap, then unseal `v4 final` once.
