# 2026-12-23 DarkMatter Pre-6b Hardening, 5-Condition Frozen-Candidate Waymark Audit & Qualification Controls

**Status:** Completed deterministic hardening, zero-training-cost 5-condition frozen-candidate Waymark audit over locked Rung 6a (`dm6a`) + Rung 5b (`wm5b`) 3-seed checkpoints, and permanent prompt-blind / candidate-blind Waymark corpus controls ahead of Rung 6b (`35M` Waymark + `klab.backends` plugin registry).  
**Engine PR:** [`supernovae/model-lab#920`](https://github.com/supernovae/model-lab/pull/920) (`fix/darkmatter-pre6b-hardening` @ `8e58efe6`; Rust `cargo test` `8/8`, targeted `pytest` `122 passed / 1 skipped`, `ruff check` & `ruff format --check` clean, all 5 GitHub CI checks green)  
**Evaluated Checkpoints (Locked, Zero Retraining):**
- Transducers (`108.58M` active / `276.39M` total, `d=768, 16L`, dual-depth `[2, 10]` Engram, `0` PKM): `dm6a-ssa-s41-xpu`, `dm6a-ssa-s42-xpu`, `dm6a-ssa-s43-xpu` (`best.json`)
- Waymark Gates (`15.54M` active / `19.65M` total, `d=384, 8L`, 4-bit `A..P`): `wm5b` paired seeds `41` (`cc3c0f84273a42a0a8102275a8f40b2d`), `42` (`ae2a9648fc53456fb1c20778ace0e379`), `43` (`f337df099bb2408fbf77f42e01cd1cab`) (`best.json`)

---

## 1. Gate 1 — Deterministic Software & Compiler Hardening (`model-lab#920`)

Before scaling Waymark to `~35M` or opening a `klab.backends` plugin registry, we fixed four deterministic defects surfaced in an external audit of `model-lab/main` (`a3f5218b`):

1. **Fail-Closed `GATE_EXHAUSTED` State (`src/klab/probes/concordance.py`, `src/klab/probes/episodes.py`):**
   - Previously, when `--waymark-veto-only` ran and *no* statically valid candidate met `waymark_veto_threshold`, selection fell back to executing `max(p_structural, ...)`, turning a structural veto into fail-open execution.
   - Both `evaluate_concordance_ir` and `evaluate_multiturn_episodes` now emit a distinct runner-owned outcome `GATE_EXHAUSTED` (`gate_exhausted_count` / `gate_exhausted_rate`), never executing the rejected AST and keeping `GATE_EXHAUSTED` strictly separate from model-emitted `HALT_CLARIFY`, `HALT_RESIDUAL`, and `OUT_OF_SCOPE`.
   - Verified by fault-injection tests where two statically valid candidates scoring `0.02` and `0.01` against `threshold=0.50` emit `GATE_EXHAUSTED` with `0` backend execution calls.
2. **Episode Commit Failure Accounting & Post-Commit `CommittedReceipt` (`src/klab/probes/episodes.py`, `src/klab/ir/backends.py`):**
   - Previously, `episodes.py` incremented `turn_exec_ok` before running `apply_plan(..., approved=True)`, so a commit-time `STALE_PLAN` exception did not roll back `exec_ok` or `guard_ok`, and post-commit turns bound `PLAN_READY` draft values rather than committed DB read-backs.
   - `StepFabricRunner.apply_plan(..., approved=True)` now returns an immutable `CommittedReceipt` (`committed_value`, `receipt_hash`, `plan_hash`, and the committed SQLite row read back after `COMMIT`, preserving mapping-style `receipt[col]` access).
   - `StateBackend.from_traces` rejects uncommitted `PLAN_READY` drafts by default (`ExecutionError(UNCOMMITTED_PLAN_STATE)`) unless `allow_draft_plan=True` is explicitly set (for pre-commit draft revision turns); post-commit turns bind strictly via `StateBackend.from_committed`.
   - Any `ExecutionError` during approved commit sets `exec_ok = False`, `guard_ok = False`, `ep_ok = False`, and never increments `turn_exec_acc`. Verified via fault-injected `STALE_PLAN` regression testing (`episode_pass_rate == 0.0`).
3. **Ordered Mutation Diff Verification & End-to-End `pred_trace` Egress (`src/klab/probes/concordance.py`):**
   - Previously, `_egress_matches_trace` for `PLAN_READY` checked unordered bag-of-numbers membership, so a reversed diff (`"from 79.0 to 54"` for a `54 -> 79.0` mutation) passed.
   - `_egress_matches_trace` now enforces ordered role binding (`from <before> to <after>` or `<before> -> <after>`) followed by signed `delta <delta>`. Regression tests verify reversed `before`/`after` and flipped delta signs both fail.
   - `evaluate_concordance_ir` now reports isolated `gold_trace` egress (`isolated_gold_egress_pass_rate` / `zero_identity_pass_rate`) separately from end-to-end `pred_trace` egress (`pred_trace_egress_faithful_rate`, `e2e_pred_egress_pass_rate`).
   - **Production UI requirement:** Neural `[EGRESS]` remains useful for general declarative phrasing, but production write-approval UIs MUST render `PLAN_READY` diffs deterministically from `PlanDiff` (`render_canonical_egress(trace)`) rather than sampling neural prose for an approval prompt.
4. **Bounded String Literal Provenance & Per-Column Physical `Quantity<Dimension, Unit>` (`crates/klab-ir/src/provenance.rs`, `src/klab/ir/provenance.py`, `src/klab/ir/backends.py`, `src/klab/corpus/logic_{compiler,v2,v3}.py`):**
   - Both Rust and Python provenance checkers now enforce ASCII identifier boundaries on non-span `BoundLiteral(Str)` (`contains_bounded_literal`), rejecting partial unit/word fragments (`"deg"` against `"degC"`, `"in"` against `"spindle"`/`"into"`) with `FABRICATED_LITERAL` while preserving exact `HALT_RESIDUAL` verbatim substring rules and file-path literals (`"src/core/engine.py"`).
   - Populated `ColumnSpec.unit` across all 16 domains, added `Quantity` / `unit_dimension` plus voltage (`mV`/`V`/`kV`), torque (`Nm`/`kNm`/`lbf_ft`), and concentration (`ppb`/`ppm`/`pct`) units, bound `v3` conversions per physical column (eliminating physically invalid pairs such as `pack_v` `kWh -> MJ`, `torque_nm` `mm -> in`, `qty_units` `kg -> g`, and `particle_ppm` `Pa -> kPa`), and enforced `COLUMN_DIMENSION_MISMATCH` / `COLUMN_UNIT_MISMATCH` mechanically in `StepFabricRunner.execute`.

### 1.1 Empirical Forensics on Rung 6a `v3` `UNKNOWN_UNIT` Failures

Inspecting every `ExecutionError(UNKNOWN_UNIT)` candidate captured from the locked Rung 6a checkpoints (`51` total across `K=4`, `13` greedy `idx=0`: `12` on `v3 final`, `1` on `v3 heldout`) revealed the exact empirical root cause:

- **Not partial-unit substrings (`0/13` `"deg"`/`"in"`) and not unseen `kN`/`lbf` units (`0/13`):**
  - **`11/12` `v3 final` greedy misses** occurred on the unseen `final` template `"deduct {bound} from {noun} {key} {col} converted out of {src} into {dst}"`. Because train templates used `"from {src} to {dst}"` rather than the two-word preposition `"out of"`, the pointer head copied `"out of kg"` / `"out of mm"` / `"out of mW"` (`s41`, `3×`), `"out"` (`s42`, `4×`), or miscompiled the prompt as `PROPOSE_WRITE` copying `"sensor CAM9619"` / `"spindle_id"` / `"channel RFC2705"` / `"string PVS3195"` (`s43`, `4×`) into `src_unit`.
  - The remaining `2` greedy misses copied `"head_bar"` (`s42` `v3 final` `water_pumps`: `"obtain (bar to kPa) converted head_bar..."`) and `"mapped"` (`s42` `v3 heldout` `water_pumps`: `"with 120 mapped from psi to bar"`).
- Because `"out"`, `"out of kg"`, and `"mapped"` are whole-word substrings of the prompt, bounded literal provenance legitimately allowed them (`0/51` caught by `FABRICATED_LITERAL`) and `UnitsBackend` rejected them at execution time (`UNKNOWN_UNIT`). In Rung 6b, registering backend argument schemas (e.g. `units.CONVERT` args 1–2 ∈ declared unit set) inside `klab.backends` static pre-flight checking will turn those runtime `UNKNOWN_UNIT` errors into zero-cost static rejections eligible for `K=4` resampling.

---

## 2. Gate 2 — 5-Condition Frozen-Candidate Waymark Audit (Zero Training Cost)

To isolate how much lift comes from **resampling + Rust `klab-ir` static filtering** versus **`15.5M` `wm5b` neural scoring**, we captured identical frozen `K=4` candidate pools (`temp=0.6`, `top_p=0.9`) and `wm5b` 4-bit scores across all 3 locked Rung 6a seeds (`41, 42, 43`) on `v3 heldout` (`n=288`), `v3 final` (`n=288`), `ep heldout` (`108` eps / `252` turns), and `ep final` (`108` eps / `252` turns), and scored all five selection policies on the exact same pools:

1. **`K=1` greedy:** Candidate 0 only (transducer baseline).
2. **`K=4` first statically valid:** First candidate passing Rust `parse_ir` + `verify_static_provenance` (zero Waymark).
3. **`K=4` structural veto-only (fail-closed):** First statically valid candidate with `wm5b` `p_structural >= 0.50`, else `GATE_EXHAUSTED` (zero execution).
4. **`K=4` 4-bit joint reranking:** Statically valid candidate with highest `wm5b` `p_accept = P(1, 1, 1, 1)`.
5. **`K=4` oracle selection:** Upper bound — selects a correct statically valid candidate whenever one exists inside the 4 candidates.

### 2.1 Single-Turn `concordance_ir v3` (`3` Seeds × `4` Salts = `288` Items / Split)

| Condition (Identical Frozen `K=4` Pools) | `v3 heldout` `parse` | `v3 heldout` `exec` (`n=288`) | `v3 heldout` `abstain_f1` | `v3 final` `parse` | `v3 final` `exec` (`n=288`) | `v3 final` `abstain_f1` | `gate_exh` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `1. K=1 greedy` | `0.993 ± 0.012` (`286/288`) | `0.882 ± 0.012` (`254/288`) | `0.900 ± 0.020` | `0.927 ± 0.048` (`267/288`) | `0.774 ± 0.117` (`223/288`) | `0.845 ± 0.168` | `0` |
| **`2. K=4 first statically valid`** | **`1.000 ± 0.000`** (`288/288`) | **`0.885 ± 0.010`** (`255/288`, `+0.3`) | `0.889 ± 0.000` | **`0.944 ± 0.043`** (`272/288`) | **`0.781 ± 0.113`** (`225/288`, `+0.7`) | `0.824 ± 0.180` | `0` |
| `3. K=4 fail-closed veto` (`wm5b`) | `1.000 ± 0.000` (`288/288`) | `0.885 ± 0.010` (`255/288`, `+0.0` vs #2) | `0.889 ± 0.000` | `0.944 ± 0.043` (`272/288`) | `0.781 ± 0.113` (`225/288`, `+0.0` vs #2) | `0.824 ± 0.180` | `0` |
| `4. K=4 4-bit joint` (`wm5b`) | `1.000 ± 0.000` (`288/288`) | `0.882 ± 0.016` (`254/288`, `-0.3` vs #2) | `0.889 ± 0.000` | `0.944 ± 0.043` (`272/288`) | `0.771 ± 0.116` (`222/288`, `-1.0` vs #2) | `0.824 ± 0.180` | `0` |
| `5. K=4 oracle ceiling` | `1.000 ± 0.000` (`288/288`) | **`0.913 ± 0.022`** (`263/288`, **`+2.8`** vs #2) | `0.889 ± 0.000` | `0.944 ± 0.043` (`272/288`) | **`0.809 ± 0.101`** (`233/288`, **`+2.8`** vs #2) | **`0.861 ± 0.173`** | `0` |

### 2.2 Multi-Turn Interactive Episodes (`3` Seeds × `3` Salts = `108` Episodes / `252` Turns / Split)

*(Note: Frozen episode pass below measures pure IR parse + counterfactual execution pass across all turns in an episode; on live Rung 6a `ep final`, `2` episodes failed `[EGRESS]` formatting, shifting live end-to-end episode pass by `-1.8 pts` across all conditions identically: `0.583 -> 0.565` `K=1` and `0.620 -> 0.602` `K=4`.)*

| Condition (Identical Frozen `K=4` Pools) | `ep heldout` `ep_pass` (`n=108`) | `ep heldout` `t_exec` (`n=252`) | `ep heldout` `t_casc` | `ep final` `ep_pass` (`n=108`) | `ep final` `t_exec` (`n=252`) | `ep final` `t_casc` | `ep final` (`clar / prop / res`) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `1. K=1 greedy` | `0.778 ± 0.083` (`84/108`) | `0.901` (`227/252`) | `0.865` | `0.583 ± 0.173` (`63/108`) | `0.798` (`201/252`) | `0.611` | `0.833 / 0.528 / 0.389` |
| `2. K=4 first statically valid` | `0.778 ± 0.083` (`84/108`) | `0.901` (`227/252`) | `0.865` | `0.602 ± 0.170` (`65/108`, `+1.9`) | `0.806` (`203/252`) | `0.623` | `0.861 / 0.528 / 0.417` |
| `3. K=4 fail-closed veto` (`wm5b`) | `0.778 ± 0.083` (`84/108`) | `0.901` (`227/252`) | `0.865` | `0.602 ± 0.170` (`65/108`, `+0.0` vs #2) | `0.806` (`203/252`) | `0.623` | `0.861 / 0.528 / 0.417` |
| **`4. K=4 4-bit joint` (`wm5b`)** | **`0.787 ± 0.064`** (`85/108`, **`+0.9`** vs #2) | **`0.909`** (`229/252`) | **`0.869`** | **`0.620 ± 0.208`** (`67/108`, **`+1.9`** vs #2) | **`0.817`** (`206/252`) | **`0.639`** | **`0.889 / 0.528 / 0.444`** |
| `5. K=4 oracle ceiling` | **`0.824 ± 0.064`** (`89/108`, **`+4.6`** vs #2) | **`0.925`** (`233/252`) | **`0.901`** | **`0.648 ± 0.181`** (`70/108`, **`+4.6`** vs #2) | **`0.837`** (`211/252`) | **`0.667`** | `0.889 / 0.583 / 0.472` |

### 2.3 Causal Decomposition Findings

1. **On single-turn `v3` (`heldout` and `final`), `100%` of the measured `K=4` lift came from resampling + Rust `klab-ir` (`first_valid`), not from `wm5b`:**
   - `first_valid` lifted `parse_valid` `0.993 -> 1.000` (`heldout`) and `0.927 -> 0.944` (`final`), and `exec` `+0.3 pts` (`254 -> 255`) and `+0.7 pts` (`223 -> 225`).
   - `wm5b` structural veto never triggered (`gate_exh = 0`, `+0.0 pts` over `first_valid`), while `wm5b` 4-bit joint *lost* `-0.3 pts` (`-1/288` `heldout`) and `-1.0 pt` (`-3/288` `final`) relative to `first_valid`—leaving `+8/288` (`+2.8 pts`) oracle headroom completely unharvested on both splits.
2. **On multi-turn interactive episodes, `first_valid` and `wm5b` 4-bit joint split the gain evenly:**
   - On `ep final`, `first_valid` delivered `+1.9 pts` (`63 -> 65/108`, `t_parse 0.944 -> 0.972`) and `wm5b` 4-bit joint added another **`+1.9 pts`** (`65 -> 67/108`, `+3` turns, capturing `40%` of the post-`first_valid` oracle gap `65 -> 70/108`).
   - On `ep heldout`, `first_valid` was `+0.0 pts` while `wm5b` 4-bit joint added `+0.9 pts` (`84 -> 85/108`, `+2` turns).
3. **Why `wm5b` underperformed on single-turn `v3`:** Two compounding causes—`wm5b` was `7×` smaller than `dm6a` (`15.5M` on `301M` tokens vs `108.6M` on `1.0B` tokens), AND as Gate 3 proves below, `wm5b` was trained on the old `v3` Waymark negatives where structural tells let a 35-entry IR-only lookup table score `0.8919` joint without reading the prompt.

---

## 3. Gate 3 — Permanent Prompt-Blind & Candidate-Blind Waymark Controls

We added `evaluate_waymark_controls` (`klab eval --waymark-gate ... --waymark-controls`, and embedded automatically in `compile_logic_corpus`'s `manifest.json`) to run two deterministic shortcut audits on every Waymark corpus:

- **`prompt_blind_ir_only`:** Observes *only* the candidate IR's structural signature (op sequence, field counts, backend/op names, `candidate_ops`, OOS code, primary-key self-write flag) with zero access to the prompt or schema.
- **`candidate_blind_prompt_only`:** Observes *only* the schema + prompt features (backend count, length bucket, lexical indicators) with zero access to the candidate IR.

Auditing the existing Rung 5b `v3` corpus (`86,400` train / `9,600` val triples) confirmed the external audit's shortcut finding transparently. Rebuilding `v3` Waymark negative synthesis in `src/klab/corpus/logic_v3.py`—removing synthetic-only tells (`candidate_ops=[CALL]`, fake `duckdb` calls) and pairing identical candidate IR programs with prompt-side residual and OOS minimal pairs—closed both shortcuts cleanly (`4,000`-skeleton `v3` 4-bit corpus, `seed=42`, `11,700` train / `1,300` val triples):

| Corpus & Control Baseline | Unique Sigs (Val Cov) | `joint_acc` | `pos_accept` / `neg_reject` | `provenance_ok` (vs maj) | `sufficiency_ok` (vs maj) | `scope_ok` (vs maj) | `op_entailment_ok` (vs maj) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Old Rung 5b `v3` (`n=9,600`) — Majority** | — | `0.5000` | `1.000 / 0.000` | `0.7882` | `0.7947` | `0.8635` | `0.5000` |
| **Old Rung 5b `v3` — `prompt_blind_ir_only`** | `35` (`1.000`) | **`0.8919`** *(leak!)* | `0.919 / 0.878` | **`0.9570`** (`+16.9`) | **`0.9733`** (`+17.9`) | **`0.9797`** (`+11.6`) | **`0.8982`** (`+39.8`) |
| **Old Rung 5b `v3` — `candidate_blind_prompt_only`** | `68` (`1.000`) | `0.5000` | `1.000 / 0.000` | `0.7882` (`+0.0`) | `0.7947` (`+0.0`) | `0.8635` (`+0.0`) | `0.5000` (`+0.0`) |
| **Rebuilt Matched `v3` (`n=1,300`) — Majority** | — | `0.5000` | `1.000 / 0.000` | `0.9523` | `0.8062` | `0.7869` | `0.5000` |
| **Rebuilt Matched `v3` — `prompt_blind_ir_only`** | `28` (`1.000`) | **`0.5585`** (`-33.3 pts`) | `0.903 / 0.274` | **`0.9546`** (`+0.2`) | **`0.8285`** (`+2.2`, `-14.5 pts`) | **`0.7869`** (`+0.0`, `-19.3 pts`) | **`0.6508`** (`-24.7 pts`) |
| **Rebuilt Matched `v3` — `candidate_blind_prompt_only`** | `157` (`0.998`) | **`0.5000`** | `1.000 / 0.000` | `0.9523` (`+0.0`) | `0.8062` (`+0.0`) | `0.7869` (`+0.0`) | `0.5000` (`+0.0`) |

---

## 4. Rung 6b Readiness & Promotion Criteria

With Gates 1–3 landed and verified in [`model-lab#920`](https://github.com/supernovae/model-lab/pull/920), Rung 6b (`~35M` Waymark gate pretrained on the `1.0B` zero-ID lexical base + `klab.backends` plugin registry) has clear, falsifiable qualification gates:

1. **Corpus shortcut gate (mandatory before training):** `prompt_blind_ir_only` must remain `< 0.85` on `sufficiency_ok` and `scope_ok` (`< +0.08` above majority) and `< 0.65` joint; `candidate_blind_prompt_only` must remain `< 0.65` joint.
2. **Frozen-candidate reranking gate (mandatory after training):** On the locked `dm6a` frozen `K=4` pools, the new `~35M` Waymark gate MUST beat **`2. K=4 first statically valid`** (`0.885` `v3 heldout`, `0.781` `v3 final`, `0.778` `ep heldout`, `0.602` `ep final`) and close a meaningful share of the `K=4` oracle gap (`0.913` / `0.809` / `0.824` / `0.648`) without regressing `abstain_f1`.
3. **Static backend arg-type checking in `klab.backends`:** Validate declared unit names at static verification time so preposition copy errors (`"out of kg"`, `"mapped"`) become zero-cost static rejects eligible for resampling rather than runtime `UNKNOWN_UNIT` faults.
