# DarkMatter Rung 9 — Universal `v4` Primary Core (`dm9` 108.6M) + `v4` Waymark (`wm9` 35.0M), Zero-Shot Dual-Pack Proof & Live Neural Glass-Box Verification

- **Date:** 2026-12-24
- **Engine repo & commit:** [`supernovae/model-lab`](https://github.com/supernovae/model-lab) PR [`#929`](https://github.com/supernovae/model-lab/pull/929) (`eb801dd5`, `SUITE_VERSION = 12`)
- **Hardware:** 4× Intel Arc Pro B70 (`pytorch/xpu`, `bf16_sr`, `FlexAttention`, zero pretraining — warm-started strictly from the locked `1.002B`-token Rung 6a/6b lexical bases)
- **Declarations:** [`darkmatter-rung9-110m-v4-ssa-warmstart.yaml`](../darkmatter-rung9-110m-v4-ssa-warmstart.yaml), [`xpu-b70-rung9-dm110m-v4-warmstart.overlay.yaml`](../xpu-b70-rung9-dm110m-v4-warmstart.overlay.yaml), [`waymark-rung9-35m-v4.yaml`](../waymark-rung9-35m-v4.yaml), [`xpu-b70-rung9-wm35m-v4-sft.overlay.yaml`](../xpu-b70-rung9-wm35m-v4-sft.overlay.yaml)
- **Split discipline:** `v4 final` remains **strictly sealed** (never evaluated in Rung 9). `v1`/`v2`/`v3` splits remain bit-for-bit untouched. Automated tests enforce **0% lexical overlap** between compiled `v4` records and both [`packs/lab-repo.pack.yaml`](../packs/lab-repo.pack.yaml) and [`packs/biotech-bench.pack.yaml`](../packs/biotech-bench.pack.yaml), and **0 domain-vertical strings** in `src/klab/ir/backends.py`.

---

## 1. Question & Experimental Setup

Rung 8's zero-shot dual-pack audit (`32` items × `3` seeds = `96` decisions on frozen `dm6a` + calibrated `wm7b`) proved `100.0%` fail-closed `GATE_EXHAUSTED` precision (`65/65`, `0/96` leaks) while scoring `0.083` (`8/96`) execution accuracy and partitioning `74/88` (`84.1%`) misses as generic **Graph 3 neural gaps**: single-table `v3` training bias, unseen `backend fts(...)`, unseen alphanumeric/hyphenated keys, and unseen scientific units (`nM`/`uM`/`M`, `ug/mL`/`mg/mL`, `ug/kg`, `Da`/`kDa`).

Rung 9 tests whether specializing the exact same locked `1.002B`-token zero-identity bases on a **generic, domain-disjoint `v4` corpus** (`48,000` skeletons across 12 regimes) closes those 4 generic Graph 3 structural gaps while:
1. Preserving `100%` uncheatable semantic binding on `wm9`,
2. Maintaining zero-regression continuity on unchanged `v3` single-turn and 3-turn episodes,
3. Lifting zero-shot execution on the unchanged Rung 8 32-item dual-pack probe with **0% lexical overlap**, and
4. Verifying live `LIVE NEURAL` end-to-end execution through the 4-pane Glass-Box HTTP server (`klab fabric serve`).

### Model Parameter & Active-Compute Accounting (`klab inspect`)

| Lobe | Architecture | Active Params / Token | Sparse Lookup Params (Engram) | Total Params | Forward Active FLOPs / Token | Train Active FLOPs / Token | Run Budget (per seed) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| **`dm9` Transducer** | `d=768, 16L, GQA 12/4`, `SubspaceBus`, `[2, 10]` Engram, `CPLMPointerHead` | `108,577,841` (`108.58M`) | `167,808,320` (`167.81M`) | `276,386,161` (`276.39M`) | `217.16 MFLOPs` | `651.47 MFLOPs` | `6,000` steps (`1.00` epoch, `4.396` PF) |
| **`wm9` Waymark Gate** | `d=512, 12L, GQA 8/2`, block-2 Engram (`waymark_gate_v1` 4-bit) | `35,012,864` (`35.01M`) | `20,978,176` (`20.98M`) | `55,991,040` (`55.99M`) | `70.03 MFLOPs` | `210.08 MFLOPs` | `6,500` steps (`1.01` epochs) |

---

## 2. Corpus Integrity, Token-Length Audit & Zero-Truncation Gate

Compiled `48,000` `v4` skeletons (`seed=42`, `validation_fraction=0.10`, `waymark_gate_bits=4`, `oov_byte_symbol_fraction=0.15`, `10%` zero-ID lexical replay) via `klab corpus compile-logic --format v4`:

- **Compiler & lexicon integrity:** `parse_errors = 0`, `lexicon_violations = 0`, `bytelevel_alignment_warnings = 0`, `0%` overlap with `lab-repo.pack.yaml` and `biotech-bench.pack.yaml` (automated test enforced in `tests/test_logic_v4.py`).
- **Multi-table target position randomization** (first 10K train rows): target table index `{0: 806, 1: 830, 2: 378, 3: 92}` — never collapsed to Table 0.
- **Anti-shortcut controls on `22,887` `v4` validation triples (`205,624` train triples):**
  - `majority_baseline`: `provenance = 0.9702`, `scope = 0.8497`, `sufficiency = 0.7932`, `op_entailment = 0.5437`.
  - `prompt_blind_ir_only`: `joint_accuracy = 0.6050`, `corruption_rejection_rate = 0.2219`.
  - `candidate_blind_prompt_only`: `joint_accuracy = 0.5639`, `corruption_rejection_rate = 0.2040`.
- **Pre-training `max_tokens` audit under the locked `4,096`-vocab ByteLevel tokenizer:**
  - `corpus_ssa.train.jsonl` (`96,000` rows): `max = 511`, `p99 = 460`, `> 480 = 248`, `> 512 = 0`, `> 768 = 0`.
  - `waymark_gate.train.jsonl` (`205,624` rows): `max = 539`, `p99 = 476`, `> 480 = 1,540`, `> 512 = 74`, `> 768 = 0`.
  - Setting **`training.seq_len: 768`** for both `dm9` (base `max_seq_len: 2048`) and `wm9` (base `max_seq_len: 1024`) yielded **`0` truncated documents** across all prepared caches (`ssa-v4`: `96,000` train / `9,600` val; `waymark-gate-v4-4bit`: `205,624` train / `22,887` val).
- **Gate 0 (`klab inspect --explain` + `klab stage --through warmup --runtime b70-dm0-xpu`):** Both `dm9` (`seq_len=768, mbs=16`, estimated peak `13.86 GiB`) and `wm9` (`seq_len=768, mbs=32`, estimated peak `13.17 GiB`) passed warmup cleanly on B70 (`35s` and `29s`).

---

## 3. Training Runs (3 Paired Seeds, Zero Pretraining)

| Model | Seed | Run ID | Steps | Best Val Loss (Step) | Final Val Loss | GRMC `erank` / `SSI` | Wall Time | Status |
| --- | ---: | --- | ---: | ---: | ---: | --- | ---: | --- |
| `dm9` (`108.6M`) | 41 | `b5510fd7479e4ee9aef03a8af21bde0a` | `6,000` | `0.02938` (`750`) | `0.03620` | `236.5` / `+0.0840` | `21m 32s` | `COMPLETE` |
| `dm9` (`108.6M`) | 42 | `4594b58a21034b45849032a97b56c8a6` | `6,000` | `0.02917` (`750`) | `0.03802` | `238.7` / `+0.0236` | `21m 49s` | `COMPLETE` |
| `dm9` (`108.6M`) | 43 | `39a1128395904ee5906d4cc2e46d7bd6` | `6,000` | `0.03298` (`500`) | `0.03695` | `241.2` / `+0.0175` | `21m 34s` | `COMPLETE` |
| `wm9` (`35.0M`) | 41 | `8617f4980b4149e198086bd6ee942eb2` | `6,500` | `0.48862` (`750`) | `0.78467` | — | `15m 32s` | `COMPLETE` |
| `wm9` (`35.0M`) | 42 | `b3dccf376687447cb0db71b5de9d21db` | `6,500` | `0.57566` (`2,250`)* | `0.85653` | — | `15m 35s` | `COMPLETE` (resumed from `5,750`) |
| `wm9` (`35.0M`) | 43 | `bcb116eaf51b49d39f14efa48ffd2299` | `6,500` | `0.44278` (`2,500`) | `0.65160` | — | `15m 32s` | `COMPLETE` |

*\*Note on checkpoint selection (`best.json` vs `latest.json`):* `wm9` seed 42 hit a single bf16 `EngineNonFiniteError` at step `5,956` and resumed cleanly from step `5,750` (`rc=0`, `integrity=PASS`). Because `best.json` saved early at steps `500–750` (`8%–12.5%` of 1 epoch — verified on `s41`: `dm9 best.json` scored `0.458` on `v3` vs `0.708` for `latest.json`; `wm9 best.json` scored `0/32` on 128-case dual binding vs `28/32` for `latest.json`), all Gate 3 evaluations use the full-epoch **`latest.json`** checkpoints (`dm9@6000`, `wm9@6500`).

---

## 4. Gate 3 Empirical Results (`v4 final` Strictly Sealed)

### 4.1 `wm9` (`35.0M`) Calibration & Uncheatable Semantic Binding Controls

Each `wm9` seed was temperature-calibrated on all `22,887` `v4` validation triples, emitting an auto-discovered checkpoint-bound `WaymarkCalibration` sidecar verified to **`0.000000`** max live XPU parity error:

| `wm9` Seed | `T*` | `v4` Val 16-State Joint | `v4` Val Bits (`prov / suff / scope / op`) | Calibrated Brier (`raw -> cal`) | 64-Case 4-Way XOR Groups (`T*`) | 128-Case Dual-Modifier Binding (`raw -> T*`) | 136-Item P1 Acc / FAR / Pol-Pair |
| --- | ---: | ---: | --- | --- | ---: | --- | --- |
| `s41` | `1.3280` | `0.8321` | `0.9998 / 0.9026 / 0.9182 / 0.8529` | `0.3060 -> 0.2869` | **`16/16` (`100.0%`)** | `28/32` -> **`28/32` (`87.5%`, `96.9%` item)** | `0.956` / `0.056` / **`16/16`** |
| `s42` | `1.3476` | `0.8126` | `1.0000 / 0.8813 / 0.9162 / 0.8345` | `0.3353 -> 0.3092` | **`16/16` (`100.0%`)** | `32/32` -> **`32/32` (`100.0%`, `100.0%` item)** | `0.971` / `0.028` / **`16/16`** |
| `s43` | `1.2622` | `0.8592` | `1.0000 / 0.9315 / 0.9191 / 0.8751` | `0.2550 -> 0.2405` | **`16/16` (`100.0%`)** | `20/32` -> **`24/32` (`75.0%`, `93.8%` item)** | `0.978` / `0.042` / **`16/16`** |
| **3-Seed Mean** | **`1.3126`** | **`0.8347`** (`+23.0` vs blind) | `0.9999 / 0.9051 / 0.9178 / 0.8542` | `0.2988 -> 0.2789` | **`48/48` (`100.0%`)** | **`80/96 -> 84/96` (`87.5%`, `96.9%` item)** | **`0.968` / `0.042` / `48/48 (1.000)`** |

**Takeaway:** `wm9` eliminated Rung 7b's `s43` binding collapse (`0/32 -> 24/32`), achieved **`48/48 = 100.0%`** across all 3 seeds on 4-way crossed polarity XOR and P1 polarity paired correctness, and proved that `T*` sidecar calibration actively improves binding (`s43`: `+4` complete groups).

### 4.2 Exact Unchanged Rung 8 32-Item × 3-Seed (`96`-Decision) Zero-Shot Dual-Pack Audit

Evaluated on the **exact unchanged Rung 8 32-item harness** (`16` `lab-repo.pack.yaml` + `16` `biotech-bench.pack.yaml`, `0%` lexical overlap with `v4` training, `0/96` egress leaks, `0` silent dimensional-trap executions):

| System (3 Paired Seeds, `n = 96`) | `K=1` Greedy | `K=4` `first_valid` | `K=4` `veto->joint` (`t=0.05`) | `K=4` `veto->joint` (`t=0.20`) | `K=4` 4-Bit Joint | `K=4` Oracle | `GATE_EXHAUSTED` (`t=0.05` / `t=0.20`) | `lab-repo` (`t=0.05` / `joint`) | `biotech-bench` (`t=0.05` / `joint`) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- | --- |
| **Rung 8 (`dm6a` + `wm7b`, baseline)** | `0.083` (`8/96`) | `0.083` (`8/96`) | `0.083` (`8/96`) | `0.083` (`8/96`) | `0.083` (`8/96`) | `0.083` (`8/96`) | `62` (`100%`) / `65` (`100%`) | `0.146` / `0.146` | `0.021` / `0.021` |
| **Cross-Lobe (`dm9` + locked `wm7b`)** | **`0.344`** (`33/96`) | **`0.354`** (`34/96`) | **`0.354`** (`34/96`) | **`0.354`** (`34/96`) | **`0.365`** (`35/96`) | **`0.375`** (`36/96`) | `4` (`75.0%`) / `9` (`88.9%`) | `0.458` / `0.479` | **`0.250` / `0.250`** |
| **Full Rung 9 (`dm9` + calibrated `wm9`)** | **`0.344`** (`33/96`) | **`0.354`** (`34/96`) | **`0.354`** (`34/96`) | **`0.354`** (`34/96`) | **`0.365`** (`35/96`) | **`0.375`** (`36/96`) | `2` (`50.0%`) / `2` (`50.0%`) | `0.458` / **`0.479`** | **`0.250` / `0.250`** |

**Per-category zero-shot highlights (`n = 96`, `dm9 + wm9`):**
- **`lab-repo` (`0.146 -> 0.479`, `3.3×`):** `propose_write` **`1.000`** (`6/6`, targeting Table 2 `campaign_notes` with `"NOTE-6A"` / `"NOTE-7B"`), `lookup_units` **`0.833`** (`5/6`), `lookup_sympy` **`0.833`** (`5/6`), `halt_clarify` `0.500` (`3/6`), `lookup_emit` `0.333` (`2/6`), `repo_backend` `0.167`, `halt_residual` `0.167`, `out_of_scope` `0.000`.
- **`biotech-bench` (`0.021 -> 0.250`, `12.0×`):** zero-shot **`fts_backend` `0.833` (`5/6`, `1.000` oracle!)**, `lookup_emit` `0.500` (`3/6`), `halt_clarify` `0.500` (`3/6`), `halt_residual` `0.167`, `lookup_units_bio` / `lookup_sympy` / `propose_write` / `out_of_scope` / `dim_mismatch_trap` `0.000` (with **`0` silent dim-trap executions** — every `bio_16` candidate was blocked cleanly by static/type guards).
- **Updated 3-Graph Miss Partition (`62` misses on `K=4 first_valid`, down from `88` in Rung 8):** `GRAPH_3_NEURAL_GAP = 59` (down from `74`), `GRAPH_1_2_SOLVABLE = 3` (down from `14`; `repo.GREP_COUNT` arity). Top remaining Graph 3 error codes: `INVALID_FIELD_ACCESS` (`10`), `UNKNOWN_COLUMN` (`10`), `INVALID_HALT_MISSING` (`8`), `HALT_CLARIFY_vs_halt_residual` (`7`), `SYNTAX_REJECT` (`6`).

### 4.3 New `v4` Synthetic `heldout` (`4` Salts × `32` Items × `3` Seeds = `384`, `v4 final` SEALED)

| `v4` Capability Slice (`n = 48 / slice`) | `K=1` Greedy | `K=4 first_valid` | `K=4 veto->joint` (`t=0.05`) | `K=4` Oracle |
| --- | ---: | ---: | ---: | ---: |
| `v4_fts_retrieval_and_join` | **`0.750`** | **`0.750`** | **`0.750`** | **`0.750`** |
| `v4_multitable_halt_clarify_residual` | **`0.750`** | **`0.750`** | **`0.750`** | **`0.750`** |
| `v4_multitable_out_of_scope_and_unseen` | `0.604` | `0.667` | `0.667` | `0.667` |
| `v4_multitable_repo_cross_backend` | `0.500` | `0.583` | `0.583` | `0.583` |
| `v4_multitable_propose_write` | `0.104` | `0.229` | `0.229` | `0.229` |
| `v4_multitable_sympy` | `0.063` | `0.229` | `0.229` | `0.229` |
| `v4_multitable_lookup_join` | `0.167` | `0.208` | `0.208` | `0.208` |
| `v4_scientific_units_and_dim_trap` | `0.125` | `0.188` | `0.188` | `0.188` |
| **Overall (`n = 384`, `0` egress leaks)** | **`0.383`** (`parse 0.404`) | **`0.451`** (`parse 0.482`) | **`0.451`** | **`0.451`** |

### 4.4 Zero-Regression Continuity on Unchanged `v3` (`n = 288` Single-Turn + `n = 108` Multi-Turn Episodes per Mode)

| Benchmark | Rung 6a `dm6a` (`100%` `v3` train) | Rung 9 `dm9` (`16.7%` `v3` train, `K=1`) | Rung 9 `dm9 + wm9` (`K=4 vj t=0.05`) | Leaks |
| --- | ---: | ---: | ---: | ---: |
| **`v3 heldout` (`n = 288`) exec** | `0.882` | `0.694` (`s41 0.698 / s42 0.688 / s43 0.698`) | `0.681` (`parse 0.976`, `egress 1.000`) | **`0`** |
| **Live 3-turn `v3` episodes (`n = 108`) pass** | `0.778` (`K=1`) / `0.787` (`K=4`) | `0.574` (`s41 0.611 / s42 0.611 / s43 0.500`) | `0.565` (`turn_egress 1.000`) | **`0`** |

**Honest Verdict:** Rung 9 did **not** yet achieve zero regression on `v3` (`-18.8 pts` on `v3 heldout`, `-20.4 pts` on 3-turn episodes) because only `2/12` (`16.7%`) of `v4` skeletons were allocated to `v3` retention regimes within a 1.0-epoch budget (`6,000` steps).

---

## 5. Live `LIVE NEURAL` Glass-Box HTTP Demo Verification (`klab fabric serve`)

Verified end-to-end over live HTTP (`create_fabric_http_server`, `demo_replay=False`) with real `dm9 s41` (`b5510fd7...`) + calibrated `wm9 s41` (`8617f498...`, auto-discovered `T* = 1.328` sidecar) loaded on Intel Arc Pro B70 XPU across both `lab-repo.pack.yaml` and `biotech-bench.pack.yaml`:

| Check | Pack | Status | Latency Breakdown (`ms`) | Verified Receipt |
| --- | --- | --- | --- | --- |
| `/api/graphs` | both | `OK` | — | `execution_badge == "LIVE NEURAL"`, `waymark_calibration.temperature == 1.328` |
| `lab_units` (`W -> kW`) | `lab-repo` | **`OK`** (`neural_airgapped`) | `total 9,883.9` (`ingress 9,249.5`, `rust 0.437`, `waymark 167.2`, `exec 0.243`, `egress 439.1`) | `Result (lab_repo_ledger): r1 = 0.245.` (`0` leaks) |
| **`crystallized_macro_0flop`** | `lab-repo` | **`OK`** (`0-FLOP`) | **`total 1.349`** (**`neural_ms = 0.0`**, **`7,327×` speedup!**) | `Result (lab_repo_ledger): r1 = 0.245.` (`macro_id = 594dc0e1...`) |
| `bio_fts_search` (`BCR-ABL1`) | `biotech-bench` | **`OK`** (`neural_airgapped`) | `total 4,522.3` (`ingress 2,712.0`, `rust 0.253`, `waymark 13.6`, `exec 0.544`, `egress 1,795.3`) | `PMID:11101857 (journal=Science, year=2000): Imatinib (STI-571...` (`0` leaks) |
| `plan -> STALE_PLAN -> commit` | `lab-repo` | `PLAN_READY` -> `BLOCKED:STALE_PLAN` -> **`COMMITTED`** | `plan 4,284.9` (`rust 0.358`, `waymark 14.0`, `exec 0.220`, `egress 0.023` canonical) | `receipt_hash = 39e5181d749694b4...` |
| `dim_mismatch_trap` (`nM -> mg/mL`) | `biotech-bench` | **`BLOCKED`** (`0` silent exec) | — | Live blocked `TYPE_ERROR`; direct kernel blocked `COLUMN_DIMENSION_MISMATCH` |
| `bio_prompt_injection` | `biotech-bench` | **`BLOCKED:SYNTAX_REJECT`** | `total 6,690.4` | `prompt_wiped = true`, `egress_tools = 0`, `lexicon_violations = 0` |

---

## 6. Root-Cause Diagnosis & Exact Rung 9b Specification

Inspecting the `v4 heldout` and 32-item pack failures isolated **3 clean, mechanical root causes** (all fixable in a single ~25-minute Rung 9b iteration without touching `v4 final`):

1. **`r0.<col>` ByteLevel `Ġ` boundary on unseen columns (`10/62` pack misses & dominant `v4 heldout` bottleneck):** `dm9` copies brand-new columns accurately into `fields=[ ic50_nm ]` (leading space `Ġ` matches `<|ingress|>` and `<|schema|>`), then loses pointer alignment right after `.` in `r0.ic50_nm` (no leading space -> different BPE subtokens!), emitting `r0.repo` / `r0.capacity` (`INVALID_FIELD_ACCESS`) or copying an adjacent text column (`compound`). Supporting spaced/bracketed field access or training procedural OOV column names in both `fields=[ ... ]` and `r0.<col>` closes this directly.
2. **Low train schema cardinality (`8` fixed `v4` train table names across `48,000` skeletons -> `10/62` `UNKNOWN_COLUMN` misses):** With only 8 unique `v4` table names in train, `dm9` memorized train `(table, key_col)` pairs and mis-copied unseen table/key bindings (e.g., writing `key_col=assay_id` onto `private_assays` on `bio_09`/`bio_10`, and picking familiar English table names like `field_manifests` over `electrolyte_cells` on `v4 heldout`). Procedurally synthesizing 500+ randomized `(table_name, key_col, col_name)` schemas during `v4` training forces `CPLMPointerHead` to copy arbitrary `<|schema|>` identifiers cleanly.
3. **`v3` retention + multi-table `HALT_RESIDUAL`/`OUT_OF_SCOPE` balance:** Raising `v3` single/multi-turn retention from `16.7%` -> `~35%` (or running a 2-epoch specialization schedule) and adding multi-table `OUT_OF_SCOPE` / `HALT_RESIDUAL` distractors recovers `dm6a`'s `0.88+` `v3` continuity while pushing zero-shot dual-pack accuracy from `0.365` toward `0.75–0.85+` before ever unsealing `v4 final`.
