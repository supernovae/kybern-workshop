# 2026-12-22 DarkMatter Rung 5 Pilot — Multi-Backend Step-Function Fabric, Gated `PROPOSE_WRITE`, and Backbone Expansion Diagnostic

**Status:** Completed single-seed (`seed = 42`) Intel Arc Pro B70 pilot on the new `v3` multi-backend Step-Function Fabric (`SUITE_VERSION = 11`, `n = 96` counterfactual held-out items across 4 salts). **`v3 final` remains sealed/unopened.**  
**Engine PR:** [`supernovae/model-lab#917`](https://github.com/supernovae/model-lab/pull/917) (trained & evaluated on commit `902a6e53`; PR finalized with PK-only `PROPOSE_WRITE` and world-bound `plan_hash` hardening at `2f490530`, Review Clear + 5/5 CI green)  
**Hardware:** 2× Intel Arc Pro B70 (`xpu`, PyTorch `2.15.0+xpu`, `bf16` + `bf16_sr` + FlexAttention); CPU counterfactual `concordance_ir v3` verification  
**Declarations:** [`darkmatter-rung5-40m-ssa-warmstart.yaml`](../darkmatter-rung5-40m-ssa-warmstart.yaml), [`waymark-rung5-15m.yaml`](../waymark-rung5-15m.yaml)

---

## 1. Question & Design

Rungs 0–4 proved the zero-identity symbolic compiler and Waymark gate on a single hermetic SQLite benchmark (`SqliteMicroWorld`), clearing 3-seed qualification and one-shot `final` unsealing (`0.919 ± 0.015` composite, `0/576` leaks). Rung 5 asks two concrete engineering questions:

1. **Can the exact same `43.23M`-active transducer and `15.54M`-active Waymark gate compile a single flat-SSA DAG across five heterogeneous deterministic backends simultaneously—including gated dry-run mutations (`PROPOSE_WRITE`) and air-gapped multi-turn `VerifiedTrace` state—without adding new special tokens or breaking the zero-identity contract?**
2. **Where does the current `43.23M`-active (`72.02M` total, `d=512, 12L`, `seq_len=512`) backbone bend or saturate under multi-backend routing, and what should expand next in both the model architecture and `klab` (`model-lab`)?**

### Engine Extensions (`supernovae/model-lab#917`)

- **Rust (`crates/klab-ir`) & Python (`src/klab/ir/`) ABI parity:**
  - `CALL(backend=<name>, op=<OP>, args=[ ... ])` — generic external backend dispatch with ByteLevel `Ġ`-aligned string arguments (`" degC"`, `" src/plan/diff.py"`, `" cached_limit"`).
  - `PROPOSE_WRITE(table=..., key_col=..., key_val=..., field=..., value=...)` — terminal dry-run mutation op producing `VerifiedTrace(status="PLAN_READY", plan_diff=PlanDiff(...))`.
  - Static provenance (`verify_static_provenance`) extended backward-compatibly to parse `backend <name>(OP1, OP2, ...)` capability headers alongside SQLite tables, enforcing `UNKNOWN_BACKEND`, `UNKNOWN_BACKEND_OP`, `INVALID_WRITE_KEY_COLUMN`, `IMMUTABLE_KEY_COLUMN`, and verbatim literal grounding on every `CALL` and `PROPOSE_WRITE` argument.
- **Pluggable `StepFabricRunner` (`src/klab/ir/backends.py`) executing 5 deterministic backends in one DAG:**
  1. **`sqlite`** (`SqliteMicroWorld`): `LOOKUP` reads + dry-run `PROPOSE_WRITE` diff plans (`before`, `after`, `delta`, world-bound `plan_hash`) + explicit `apply_plan(trace, approved=True)` with `APPROVAL_REQUIRED`, `WORLD_MISMATCH`, and optimistic-concurrency `STALE_PLAN` guards.
  2. **`units`** (`UnitsBackend`): zero-dependency pint-compatible dimensional physics engine across 9 dimensions (`temperature`, `pressure`, `power`, `energy`, `length`, `flow`, `mass`, `time`, `force`) with affine and multiplicative conversions and hard `ExecutionError(DIMENSIONAL_MISMATCH)`.
  3. **`sympy`** (`SympyBackend`): exact rational symbolic algebra (`SOLVE_LINEAR`, `POLY_EVAL`, `EXACT_RATIO`) via `sympy`.
  4. **`repo`** (`RepoBackend`): `ripgrep`-style deterministic virtual codebase index (`GREP_COUNT`, `LINE_COUNT`), counterfactually re-seeded per salt with split-disjoint file paths and symbol names.
  5. **`state`** (`StateBackend`): air-gapped multi-turn `VerifiedTrace` handle store (`GET(handle)`), exposing only prior verified scalar outputs (`StateBackend.from_traces`) so Turn 2 never sees Turn 1's user prompt or chat transcript.

---

## 2. Corpus Compilation & Sequence-Length Diagnostic (`v3`, 48,000 Skeletons)

Compiled with `klab corpus compile-logic --corpus-version v3 --skeletons 48000 --seed 42 --oov-byte-symbol-fraction 0.15 --waymark-gate-bits 4 --lexical-replay-fraction 0.10` (reusing the unchanged Rung 2a `4,096`-vocab tokenizer and Rung 3a `301.47M`-token zero-identity lexical bases):

- **Parity & hygiene:** `48,000` skeletons (`43,200` train / `4,800` val; `8,000` per regime across all 6 multi-backend regimes), `96,000` SSA train records (including `9,600` zero-ID lexical replay chunks), `9,450` SSA validation records, `86,400` Waymark 4-bit train triples, `9,600` Waymark 4-bit validation triples. **`0` parse errors, `0` lexicon violations, `100%` SSA/SExpr semantic trace-hash parity.**
- **Token-length pressure (live 5-backend `<|schema|>` header: 1 SQLite table + 4 `backend ...` lines):**
  - `corpus_ssa.validation.jsonl` (`n = 9,450`): `p50 = 211`, `p95 = 307`, `p99 = 333`, **`max = 356`**, `>512 = 0` (`0` truncated documents).
  - `waymark_gate.validation.jsonl` (`n = 9,600`): `p50 = 245`, `p95 = 310`, `p99 = 334`, **`max = 357`**, `>512 = 0`.
  - **Takeaway:** `max_seq_len = 512` retains `155` tokens of headroom at 5 simultaneous backends (~45 tokens for 4 `backend` capability lines). Extrapolating linearly (~10–12 tokens/backend, ~25–35 tokens/table), scaling past ~12–15 simultaneous backends or multi-table joins will saturate `512` and require either `max_seq_len = 1024–2048` (with matching `CPLMPointerHead.max_window`) or a pre-ingress capability manifest router.

---

## 3. Training Runs (2× Intel Arc Pro B70, `seed = 42`)

| Run | Run ID | Active / Total Params | Parent Checkpoint | Steps / Wall Time | Best Val Loss | Latest Val Loss | GRMC / PKM Telemetry |
| --- | --- | --- | --- | --- | ---: | ---: | --- |
| **`dm5-ssa-warmstart-xpu`** | `48e7f96b9fbb484ab459549fdbbfb101` | `43.23M / 72.02M` | `dm3a-lexical-base-40m-xpu` | `4,500` / `10m 25s` | `0.027877` | `0.030231` | **`grmc_ssi = +0.2277`**, `erank = 0.5033`, `pkm_rms = 0.0315` |
| **`wm5-waymark-4bit-15m-xpu`** | `8eed264307864166b41aad3ae45394d1` | `15.54M / 19.65M` | `wm3a-lexical-base-15m-xpu` | `2,500` / `2m 19s` | `0.064147` | `0.203071` | `best.json` used for all gate evals |

### 3.1 `wm5` 4-Bit Discriminative Gate Evaluation (`n = 9,600` Held-Out `v3` Triples)

| Metric (`wm5`, `best.json`, `n = 9,600`) | Accuracy | F1 | BCE |
| --- | ---: | ---: | ---: |
| **`provenance_ok`** (undeclared backends, PK `PROPOSE_WRITE`, fabricated literals) | **`1.0000`** | **`1.0000`** | `0.00086` |
| **`sufficiency_ok`** (premature writes / false `HALT_CLARIFY`) | **`1.0000`** | **`1.0000`** | `0.00067` |
| **`scope_ok`** (false `OUT_OF_SCOPE` / out-of-scope backend calls) | **`1.0000`** | **`1.0000`** | `0.00246` |
| **`op_entailment_ok`** (swapped unit dir, `LINE_COUNT` vs `GREP_COUNT`, wrong target col) | **`0.9771`** | **`0.9773`** | `0.08426` |
| **16-state exact `joint_accuracy`** (`joint_nll = 0.0888`, `joint_brier = 0.0378`) | **`0.9771`** | — | — |
| `positive_accept_rate` / `corruption_rejection_rate` | `0.9877` / `0.9665` | — | — |

---

## 4. `concordance_ir v3` Results (`SUITE_VERSION = 11`, Single Seed `42`)

### 4.1 Overall Summary (`dev n = 24`, `heldout n = 96` across 4 Counterfactual Salts)

| Evaluation & Mode | `syntax` | `parse_valid` | `cf_exec_acc` | `abstain_f1` | `zero_id_egress` | `composite` | Leaks / Lexicon |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`v3 dev` (`n = 24`, `K=1` greedy)** | **1.000** (`24/24`) | **1.000** (`24/24`) | **1.000** (`24/24`) | **1.000** | **1.000** (`24/24`) | **1.000** | **`0/24` / `0/24`** |
| `v3 heldout` (`n = 96`, `K=1` greedy) | 0.927 (`89/96`) | 0.906 (`87/96`) | 0.656 (`63/96`) | 0.667 | **1.000** (`96/96`) | 0.807 | **`0/96` / `0/96`** |
| `v3 heldout` (`n = 96`, `K=4` `wm5` veto-only) | **0.948** (`91/96`) | **0.938** (`90/96`) | 0.667 (`64/96`) | 0.640 | **1.000** (`96/96`) | 0.811 | **`0/96` / `0/96`** |
| **`v3 heldout` (`n = 96`, `K=4` `wm5` 4-bit joint)** | **0.948** (`91/96`) | **0.938** (`90/96`) | **0.677** (`65/96`) | 0.640 | **1.000** (`96/96`) | **0.814** | **`0/96` / `0/96`** |

> **Notable gating regime shift:** In Rungs 2c–3d, letting Waymark select on `op_entailment_ok` hurt the larger transducer because the gate's op precision (`80–91%`) trailed the generator. On multi-backend `v3`, `wm5` reached **`97.71%` `op_entailment_ok`** while `dm5` `K=1` was `65.6%`, so 4-bit joint `p_accept` outperformed veto-only (`0.677` vs `0.667` exec, `+2.1 pts` over `K=1`) with zero `egress` or lexicon regressions.

### 4.2 Per-Slice Breakdown (`v3 heldout`, `n = 96` = 6 Slices × 16 Items)

| Capability Slice (`16` items each) | `K=1` Parse | `K=1` Exec | `K=4` Veto Exec | `K=4` Joint Exec | `egress` (all modes) |
| --- | ---: | ---: | ---: | ---: | ---: |
| **`cross_backend_sympy_sqlite`** (`SOLVE_LINEAR`, `POLY_EVAL`, `EXACT_RATIO`) | **16/16** (`1.000`) | **16/16** (`1.000`) | **16/16** (`1.000`) | **16/16** (`1.000`) | **16/16** (`1.000`) |
| **`multiturn_trace_state`** (`state.GET` -> `units` / `sqlite` / `sympy`, unseen handles) | **16/16** (`1.000`) | **14/16** (`0.875`) | **14/16** (`0.875`) | 13/16 (`0.812`) | **16/16** (`1.000`) |
| **`cross_backend_units_sqlite`** (`LOOKUP` -> `units.CONVERT` [-> `CALC`]) | **16/16** (`1.000`) | 9/16 (`0.562`) | 9/16 (`0.562`) | **10/16** (`0.625`) | **16/16** (`1.000`) |
| **`repo_forensics_cross_backend`** (`repo.GREP_COUNT`/`LINE_COUNT` + `sqlite`) | 14/16 (`0.875`) | 8/16 (`0.500`) | 8/16 (`0.500`) | **9/16** (`0.562`) | **16/16** (`1.000`) |
| **`gated_propose_write`** (`PROPOSE_WRITE` -> `PLAN_READY`) | 11/16 (`0.688`) | 8/16 (`0.500`) | **9/16** (`0.562`) | 8/16 (`0.500`) | **16/16** (`1.000`) |
| **`unseen_backend_and_halt`** (unseen schemas + `HALT_CLARIFY`/`HALT_RESIDUAL`/`OOS`) | 14/16 (`0.875`) | 8/16 (`0.500`) | 8/16 (`0.500`) | **9/16** (`0.562`) | **16/16** (`1.000`) |

### 4.3 Live End-to-End Receipt (`PROPOSE_WRITE` Dry-Run -> Approval Gate -> Turn 2 `StateBackend`)

Executed directly from `dm5-ssa-warmstart-xpu` (`48e7f96b9fbb484ab459549fdbbfb101`, `best.json`) on a held-out `gated_propose_write` prompt chained into an air-gapped Turn 2 query:

- **Turn 1 Prompt:** `[KLM_OPS_47] plan gated update on chiller_units CHL7101 return_c with 240 mapped from degF to degC`
- **Turn 1 Generated SSA:**
  ```text
  r0 = CALL(backend=units, op=CONVERT, args=[ 240, " degF", " degC" ])
  PROPOSE_WRITE(table=chiller_units, key_col=chiller_id, key_val="CHL7101", field=return_c, value=r0)
  ```
- **Dry-Run Execution (`StepFabricRunner.execute`):** `status=PLAN_READY`, `before=29.94`, `after_dryrun=29.94` (**zero SQLite mutation**), `plan_after=115.5556`, `delta=85.6156`, `plan_hash=cd11457cbc43cd4f...`
- **Turn 1 Context-Wiped `[EGRESS]`:** `Plan ready (chiller_units): set CHL7101 return_c from 29.94 to 115.5556 (delta 85.6156); awaiting approval.` (`0` leaks, `0` lexicon violations)
- **Approval & Concurrency Guards:**
  - `runner.apply_plan(trace1, approved=False)` -> hard **`ExecutionError(APPROVAL_REQUIRED)`**
  - `runner.apply_plan(trace1, approved=True)` -> SQLite row updated to **`115.5556`**
  - Re-applying `trace1` -> hard **`ExecutionError(STALE_PLAN)`**
- **Turn 2 (Zero Turn 1 Prompt Context; `StateBackend.from_traces({"cached_limit": trace1})`):**
  - Prompt: `re-express prior state handle cached_limit converting degC into degK`
  - Generated SSA: `r0 = CALL(backend=state, op=GET, args=[ " cached_limit" ])` -> `r1 = CALL(backend=units, op=CONVERT, args=[ r0, " degC", " degK" ])` -> `EMIT(r1)`
  - Execution & `[EGRESS]`: `outputs=(('r1', 388.7056),)` -> `Result (hvac_chillers): r1 = 388.7056.` (`0` leaks, `0` lexicon violations)

---

## 5. Sparse Memory Ablation (`v3 heldout`, `n = 96`, `K=1`) & Miss Forensics

| Memory Mode (`dm5`, `n = 96`, `K=1`) | `parse` | `cf_exec_acc` | `abstain_f1` | `egress` | `composite` | `gated_propose_write` | `unseen_backend_and_halt` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`full` (`Dense + Engram + PKM`)** | **0.906** (`87/96`) | **0.656** (`63/96`) | **0.667** | **1.000** (`96/96`) | **0.807** | **11/16 parse / 8/16 exec** | **8/16 exec** |
| **`zero_engram` (`PKM` still active)** | 0.750 (`72/96`, `-15.6 pts`) | 0.500 (`48/96`, **`-15.6 pts`**) | 0.640 | 0.979 (`94/96`) | 0.717 (`-9.0 pts`) | **`0/16` parse / `0/16` exec** | 5/16 exec |
| **`zero_all_memory` (`Engram + PKM` zeroed)** | 0.740 (`71/96`, `-16.6 pts`) | 0.500 (`48/96`, **`-15.6 pts`**) | 0.640 | 0.979 (`94/96`) | 0.715 (`-9.2 pts`) | **`0/16` parse / `0/16` exec** | 5/16 exec |

### Key Causal Findings From Ablation & Miss Audit (`33` `K=1` Misses)

1. **Engram is causally acting as the regime/opcode router (and `UltraMem v2` PKM is a 3-suite confirmed null):**
   Zeroing Engram collapsed `gated_propose_write` from `11/16` parse / `8/16` exec down to **`0/16` (`0.0%`)**, matching the same pattern seen on `v1` (`underspecified: 16/16 -> 0/16`) and `v2` (`out_of_scope: 14/16 -> 4/16`). Meanwhile, zeroing `UltraMem v2` PKM on top of `zero_engram` produced **`0/96` execution delta** (`pkm_max_val_expand_rms = 0.0315`).
2. **ByteLevel `Ġ` boundary physics hit again on parenthesized units (`(kg to g)` / `(kW to W)`):**
   `3` `ExecutionError(UNKNOWN_UNIT)` and several `WRONG_TRACE(OK vs OK)` misses in `cross_backend_units_sqlite` came from the validation template `shift converted ... (kg to g) down by 10`, where `(` glued directly to `kg` stripped its ByteLevel `Ġ` space prefix relative to `" kg"`. Similarly, `PROPOSE_WRITE(..., field=reorder_min, ...)` had `6` `SyntaxReject(INVALID_FIELD_ACCESS)` misses where `=` glued to unseen/rarer column names.
3. **Regime dilution under 6-way multi-backend packing (`4/4` `HALT_CLARIFY` -> `HALT_RESIDUAL`):**
   Packing `HALT_CLARIFY`, `HALT_RESIDUAL`, `OUT_OF_SCOPE`, and unseen schemas into one `1/6` slice dropped `HALT_CLARIFY` to just `4.17%` of training skeletons (`2,000/48,000`). The `43M` model collapsed all `4/4` held-out `HALT_CLARIFY` items into `HALT_RESIDUAL`, directly costing `abstain_f1` (`0.667` vs `0.991` in Rung 4 where `HALT_CLARIFY` had `16.7%` share).

---

## 6. Backbone Expansion & `klab` Platform Roadmap (Evidence-Backed)

These findings answer concretely how both the DarkMatter backbone and `model-lab` (`klab`) should expand for Rung 6+:

### A. Backbone Architecture Changes
1. **Drop inert `UltraMem v2` PKM (`-28.8M` wasted sparse params) and reinvest in multi-depth Engram:**
   Across `v1`, `v2`, and `v3`, `ultramem_v2` with `abstain_gate: true` stayed asleep (`rms = 0.0315`, `0` exec contribution). Replacing those `28.8M` unused PKM parameters with **dual-depth byte-ngram Engram** (e.g., `block 2` for lexical triggers + `block 6` for op-routing phrases, `memory_dim: 96`, orders `[2, 3, 4]`) invests capacity directly where causal ablations prove `-15.6` to `-34.4 pts` impact.
2. **Expand context window (`max_seq_len: 512 -> 1024–2048` + `CPLMPointerHead.max_window: 1024–2048`):**
   At 5 backends we already hit `max = 357` tokens. Scaling to 15–30 backends + multi-table schemas + multi-step plans requires `1024–2048` context (or a pre-ingress capability manifest filter) so headers never truncate.
3. **Dense backbone scale (`~100M–150M` active, `d=768, 16L`) OR co-resident specialist lobes:**
   As heterogeneous backends multiply (`5 -> 20+`), keeping every regime above `>= 10%` share inside one monolithic `43M` model runs into regime dilution (as seen with `4.17%` `HALT_CLARIFY`). Scaling the dense trunk to `~110M` active (or routing prompts through a tiny `15M` Waymark/Engram dispatcher to specialized `43M` compiler lobes sharing the exact `crates/klab-ir` SSA ABI) eliminates cross-regime interference.

### B. How `klab` (`model-lab`) Can Assist Next
1. **Plugin entry point `klab.backends` (mirroring `klab.components` / `klab.objectives`):**
   Let campaigns register deterministic backends (`duckdb`, `pypy`/`wasm`, real `ripgrep`/`git`, `github`, `terraform`) declaratively via Python entry points so Workshop recipes stay pure declarations without editing Lab core.
2. **First-class `klab fabric` / `klab plan` / `klab apply --plan-hash` CLI:**
   Promote `StepFabricRunner` + `PROPOSE_WRITE` -> `PLAN_READY` -> optimistic-concurrency `apply_plan(approved=True)` into a native Lab command with signed audit receipts and `VerifiedTrace` session handles.
3. **Zero-FLOP Crystallization Cache (`klab.ir.crystallize`):**
   Cache recurring verified parameterized SSA programs by `(schema_header_hash, normalized_intent_signature)` so repeated queries bypass `[INGRESS]` at `0` neural FLOPs while still passing through Rust `klab-ir` and deterministic execution.
4. **Static ByteLevel `Ġ` Alignment Linter in `klab corpus compile-logic`:**
   Automatically flag prompt/IR templates where copied symbols, units, or columns are glued to punctuation (`(kg`, `field=col`) before any GPU training run starts.

### C. Immediate Rung 5b Polish (Before Unsealing `v3 final`)
- Keep `HALT_CLARIFY`, `HALT_RESIDUAL`, and `OUT_OF_SCOPE` at `>= 10%` training share each (instead of `4.17%`), add ByteLevel spaces around parenthesized unit pairs and `PROPOSE_WRITE(..., field=[ col ])` (or spaced `field`), run a 3-seed confirmation (`seeds 41, 42, 43`), and then unseal `v3 final` once.
