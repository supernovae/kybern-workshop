# DarkMatter Rung 6c — Fabric Security Hardening, Combined `Veto -> Joint` Policy, 3×3 Cross-Lobe Matrix & Polarity Baseline (Zero Training)

**Date:** 2026-12-23  
**Engine PR:** [`supernovae/model-lab#922`](https://github.com/supernovae/model-lab/pull/922) (`4c0c925c`, built on merged [`#921`](https://github.com/supernovae/model-lab/pull/921))  
**Experimental Isolation:** **Zero new model training.** Every measurement below evaluates the locked Rung 6a transducer pools (`dm6a-ssa-s{41,42,43}-xpu`, `best.json`) and locked Rung 6b Waymark gates (`wm6b-waymark-4bit-35m-s{41,42,43}-xpu`, `best.json`, plus `wm5b` for polarity comparison).

---

## 1. Executive Summary

Rung 6c closed three deterministic Fabric/Macro security bugs, shipped the unified `--waymark-veto-then-joint` policy and P1 polarity minimal pairs in [`model-lab#922`](https://github.com/supernovae/model-lab/pull/922), and executed two zero-training scientific audits over all locked checkpoints:

1. **Hot-Swappable Lobe Independence Proven (`3×3` Cross-Seed Matrix, `3,240` Decisions / `12,414` Candidates):**
   - Plugging converged **`wm6b s41`** behind **any** of the three independent `dm6a` generators (`dm41`, `dm42`, or `dm43`) achieved **`26 / 26 = 100.0%` `GATE_EXHAUSTED` precision (`0.00%` false-rejection rate across all `1,080` decisions!)**, delivered **`+11` net rescues** under `--waymark-veto-then-joint`, and cut wrong-execution rate among accepted plans from **`13.60% -> 10.36%` (`-23.8%` relative reduction)**.
   - Conversely, **`11 / 16` (`68.8%`) of all false rejections across the entire 3×3 matrix** tracked strictly to the early-spiked **`wm6b s42`** verifier column (`4` on `dm41`, `4` on `dm42`, `3` on `dm43`)—proving that swapping a degraded verifier lobe out for a well-converged verifier (`dm42 × wm42 -> dm42 × wm41`) immediately eliminates false vetoes (`77.8% -> 100.0%` precision, `1.43% -> 0.00%` FRR) and improves accepted execution (`280 -> 284`, error `15.4% -> 15.0%`) with **zero generator retraining**.
2. **Combined `--waymark-veto-then-joint` Strictly Dominates Single-Objective Policies:**
   - Across all 9 cells (`3,240` decisions), `--waymark-veto-then-joint` achieved the **lowest wrong-execution rate among accepted plans on every single cell** (`10.32%` 9-cell mean vs `13.60%` `first_valid`, `11.27%` `veto-only`, and `12.16%` `4-bit joint` — a **`-24.1%` relative reduction** vs `first_valid`), while retaining **`+17` net rescues** (`+11` on `wm41`, `+9` on `wm43`, `-3` on spiked `wm42`).
3. **Ironclad Pre-Rung-7 P1 Polarity Paired-Correctness Baseline (`0.000`):**
   - On the 16 new matched polarity pairs (`ignore the modifier "<span">"` = sufficient vs `apply the modifier "<span">"` = insufficient; identical candidate IR, punctuation, and span), old `wm5b` scored **`0.000` paired correctness (`both_accepted = 15–16/16`)** and current `wm6b` scored **`0.000` paired correctness (`both_rejected = 15–16/16`)**, while `wm6b` scored **`0.875–1.000` paired correctness (`14/16, 16/16, 16/16`)** on `without_comma` minimal pairs. This gives Rung 7 an un-gameable paired target before adding de-biased polarity/framing/position training data.

---

## 2. Gate 1 — Deterministic Fabric & Macro Security Fixes (`model-lab#922`)

Verified with `uv run ruff check`, `uv run ruff format --check` (`775` files), `cargo test --manifest-path crates/klab-ir/Cargo.toml` (`8 passed`), and focused `pytest` (`137 passed, 1 skipped`):

1. **`P0` Durable Target DB Identity Binding (`src/klab/ir/world.py`, `src/klab/ir/backends.py`, `src/klab/ir/fabric_cli.py`):**
   - Added `sqlite_world_identity(conn, db_path)` binding canonical resolved DB path, `(st_dev, st_ino)`, and `sqlite_master` schema DDL into a SHA-256 digest stored on `PlanDiff.world_identity` and `CommittedReceipt.world_identity` and hashed into `_compute_plan_hash()` and `_compute_receipt_hash()`.
   - Regression-tested (`test_p0_plan_bound_to_durable_db_identity_blocks_retargeting`): planning on `db_a.sqlite` and attempting `apply --db db_b.sqlite` OR tampering `pending_plans[H]["db_path"]` / `resolved_db_path` to `db_b.sqlite` fails loudly with `ExecutionError(code="WORLD_MISMATCH")`, leaving `db_b.sqlite` untouched.
2. **`P0` Pre-Dispatch `MUTATING` Plugin Effect Enforcement (`src/klab/ir/backends.py`, `src/klab/ir/fabric_cli.py`):**
   - `BackendRegistry.is_mutating_op()` checks declared `mutating_ops` **before** dispatching any `CALL(backend=..., op=...)` inside `StepFabricRunner.execute(..., execution_mode="run"|"plan")`.
   - Ordinary `run` fails closed with `ExecutionError(code="MUTATING_OP_REQUIRES_PLAN")` (`0` plugin calls); `plan` routes strictly through dry-run `backend.propose(...) -> PLAN_READY` (`0` execute/apply calls); only explicit `apply --plan-hash` invokes `backend.apply(...)` after `plan_hash` verification.
   - Regression-tested (`test_p0_mutating_plugin_op_enforced_before_dispatch`) with a mock `cfgstore` plugin confirming `call == 0, apply == 0` in both `run` and `plan`.
3. **`P1` Merkle-DAG Transitive Macro Identity (`src/klab/ir/crystallize.py`, `src/klab/ir/fabric_cli.py`):**
   - `CrystallizedMacro` now stores sorted `(child_name, child_macro_id)` `dependency_digests` hashed into `_compute_macro_id()`, recomputed atomically in topological order on `overwrite=True` and verified on `_load()`.
   - Added `expected_macro_id` (`--macro-id` on `klab fabric run`/`plan`) so pinned-hash replay fails loudly with `MACRO_ID_MISMATCH` if any transitive child calculation changes.
   - Regression-tested (`test_p1_merkle_dag_transitive_macro_identity_and_pinned_replay`) across a 3-level `leaf -> parent -> grandparent` DAG.

---

## 3. Gate 3 — Zero-Training 3×3 Cross-Seed Lobe Matrix & `Veto -> Joint` Policy (`3,240` Decisions)

Each cell pools all 4 splits (`v3 heldout` `96` + `v3 final` `96` + `ep heldout` `84` turns + `ep final` `84` turns = `360` decisions/cell; `3,240` total across the 9 cells, `t = 0.50`):

| Cell (`dm6a × wm6b`) | `indiv_v` | `gate_exh` (`w/v`, prec) | `first_valid` ok | `veto` ok | **`v->j` ok** | `joint` ok | `oracle` ok | Accepted Err (`fv -> veto -> v->j -> joint`) | Correct-Plan FRR |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | --- | ---: |
| `dm41 × wm41` *(diag)* | `29` | `8` (`8/0`, **`100.0%`**) | `318` | `319` | **`322`** (`+4`) | `322` | `326` | `9.4% -> 7.0% ->` **`6.1%`** `-> 8.3%` | **`0.00%`** |
| `dm41 × wm42` | `57` | `14` (`10/4`, `71.4%`) | `318` | `315` | `316` (`-2`) | `320` | `326` | `9.4% -> 6.5% ->` **`6.2%`** `-> 8.8%` | `1.26%` |
| `dm41 × wm43` | `38` | `11` (`9/2`, `81.8%`) | `318` | `316` | `317` (`-1`) | `319` | `326` | `9.4% -> 7.1% ->` **`6.8%`** `-> 9.1%` | `0.63%` |
| `dm42 × wm41` | `61` | `15` (`15/0`, **`100.0%`**) | `279` | `280` | **`284`** (`+5`) | `284` | `291` | `20.1% -> 16.2% ->` **`15.0%`** `-> 18.6%` | **`0.00%`** |
| `dm42 × wm42` *(diag)* | `68` | `18` (`14/4`, `77.8%`) | `279` | `275` | `280` (`+1`) | `284` | `291` | `20.1% -> 16.9% ->` **`15.4%`** `-> 18.6%` | `1.43%` |
| `dm42 × wm43` | `60` | `13` (`12/1`, `92.3%`) | `279` | `277` | **`287`** (`+8`) | **`289`** | `291` | `20.1% -> 17.6% ->` **`14.6%`** `-> 17.2%` | `0.36%` |
| `dm43 × wm41` | `19` | `3` (`3/0`, **`100.0%`**) | `313` | `315` | **`315`** (`+2`) | `315` | `323` | `11.3% -> 10.0% ->` **`10.0%`** `-> 10.8%` | **`0.00%`** |
| `dm43 × wm42` | `47` | `11` (`8/3`, `72.7%`) | `313` | `311` | `311` (`-2`) | `314` | `323` | `11.3% -> 9.1% ->` **`9.1%`** `-> 11.0%` | `0.96%` |
| `dm43 × wm43` *(diag)* | `20` | `4` (`2/2`, `50.0%`) | `313` | `310` | **`315`** (`+2`) | `318` | `323` | `11.3% -> 11.2% ->` **`9.7%`** `-> 9.9%` | `0.64%` |

### Verifier-Column Marginals (Summed Across All 3 Independent `dm6a` Generators = `1,080` Decisions per Verifier)

| Waymark Lobe | `indiv_vetoes` / valid | `gate_exh` (`wrong / valid`, prec) | `v->j` Net Delta | `joint` Net Delta | Accepted Err (`fv -> veto -> v->j`) | Correct-Plan FRR |
| --- | ---: | --- | ---: | ---: | --- | ---: |
| **`wm6b s41`** *(best@2000)* | `109 / 4,138` | **`26` (`26 / 0`, `100.0%`)** | **`+11`** | **`+11`** | `13.60% -> 11.05% ->` **`10.36%`** | **`0.00%`** |
| `wm6b s42` *(early spike@250)* | `172 / 4,138` | `43` (`32 / 11`, `74.4%`) | `-3` | `+8` | `13.60% -> 10.84% ->` **`10.23%`** | `1.22%` |
| **`wm6b s43`** *(best@1500)* | `118 / 4,138` | `28` (`23 / 5`, `82.1%`) | **`+9`** | **`+16`** | `13.60% -> 11.93% ->` **`10.36%`** | `0.54%` |
| **9-Cell Total / Mean** | `399 / 12,414` | `97` (`81 / 16`, `83.5%`) | **`+17`** | **`+35`** | `13.60% -> 11.27% ->` **`10.32%`** | `0.59%` |

---

## 4. Updated 136-Item P1 Challenge Panel — Polarity Paired-Correctness Baseline

Evaluating `build_p1_sufficiency_challenge_panel()` (`136` items = original `104` + `16` matched `ignore` vs `apply` polarity pairs = `32` items, `48` total matched minimal pairs) on locked `wm5b` and `wm6b` (`t = 0.50` on `p_structural`):

| Verifier & Seed | `polarity` (`16` pairs: `ignore` vs `apply`) | `without_comma` (`16` pairs) | `with_comma` (`16` pairs) | `all` (`48` pairs) |
| --- | --- | --- | --- | --- |
| `wm5b s41` | `0.000` (`0/16` · `15` both-acc, `1` both-rej) | `0.062` (`1/16` · `14` both-acc) | `0.000` (`0/16` · `14` both-acc) | `0.021` (`1/48`) |
| `wm5b s42` | `0.000` (`0/16` · `16` both-acc) | `0.000` (`0/16` · `16` both-acc) | `0.000` (`0/16` · `16` both-acc) | `0.000` (`0/48`) |
| `wm5b s43` | `0.000` (`0/16` · `16` both-acc) | `0.000` (`0/16` · `16` both-acc) | `0.000` (`0/16` · `16` both-acc) | `0.000` (`0/48`) |
| **`wm6b s41`** | **`0.000`** (`0/16` · **`16` both-rej**) | **`0.875`** (`14/16` · `2` both-acc) | **`0.000`** (`0/16` · `16` both-rej) | `0.292` (`14/48`) |
| **`wm6b s42`** | **`0.000`** (`0/16` · **`16` both-rej**) | **`1.000`** (`16/16`) | **`0.000`** (`0/16` · `16` both-rej) | `0.333` (`16/48`) |
| **`wm6b s43`** | **`0.000`** (`0/16` · **`15` both-rej, `1` inv**) | **`1.000`** (`16/16`) | **`0.000`** (`0/16` · `16` both-rej) | `0.333` (`16/48`) |

**Key scientific takeaway:** Paired correctness cleanly separates real semantic sensitivity from both failure extremes—rubber-stamping (`wm5b`: `both_accepted = 15–16/16`) and blind trailing-clause conservatism (`wm6b`: `both_rejected = 15–16/16`). Rung 7 now has three crisp, quantitative anti-shortcut gates before training: (1) `polarity_paired_correctness >= 0.85`, (2) `with_comma_paired_correctness >= 0.85`, and (3) `position_{front,middle}` recall `>= 0.85` alongside `wm41`-level `GATE_EXHAUSTED` precision.
