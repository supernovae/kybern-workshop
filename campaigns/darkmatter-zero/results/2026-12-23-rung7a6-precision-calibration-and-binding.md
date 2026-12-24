# DarkMatter Rung 7a.6 — Exact Numeric Identity Audit, Production `WaymarkCalibration` Wiring & 128-Case Dual-Modifier Binding Check

- **Date:** 2026-12-23
- **Hardware:** 1× Intel Arc Pro B70 (`xpu`, PyTorch `2.15.0+xpu`, `~50 s` total across 6 locked Waymark checkpoints)
- **Engine PR:** [`supernovae/model-lab#925`](https://github.com/supernovae/model-lab/pull/925) (`650e7d62`, `74 passed` focused pytest + `8/8` Rust `cargo test` + `ruff` clean)
- **Experimental Isolation:** **Zero model training.** Evaluates locked `wm6b` (`best.json`, `s41/s42/s43`) and locked `wm7` (`latest.json`, `s41/s42/s43`, both `T=1.0` and validation-fitted `T* = 4.103 / 4.460 / 4.127`) on the 128-case dual-modifier syntactic binding panel and verifies production `WaymarkCalibration` sidecar parity on real `wm7` checkpoints.

---

## 1. Executive Summary

1. **Gate 1 — Exact Numeric Identity Decoupled From `.6f` Presentation Formatting:**
   - Audited every call site of `format_number()` / `_format_value()` across `src/klab/ir/` and `crates/klab-ir/`.
   - Added `canonical_scalar_key(value, *, preserve_int_float_type=True)` in `src/klab/ir/ast.py` (normalizes `-0.0 -> +0.0`, preserves full arbitrary-precision `int` and full IEEE-754 `float64` bit identity via `float.hex()`, rejects `bool` / `NaN` / `Inf` loudly).
   - Replaced `.6f` formatting at every computational equality and hashing site (`ambiguity.py`, `_compute_plan_hash`, `_compute_receipt_hash`, `CommittedReceipt.verify_hash`, `_build_trace_hash`, `STALE_PLAN` optimistic concurrency checks in `SqliteMicroWorld` & `ExistingSqliteWorld`, and `MacroStore`'s `ast_exact_digest` inside `macro_id`). Verified `1.0000001` vs `1.0000002` and `1e-7` vs `2e-7` report `COLUMN_DIVERGENCE`, produce distinct trace/plan/receipt/macro hashes, and trigger `STALE_PLAN` on concurrent DB edits.
2. **Gate 2 — Checkpoint-Bound `WaymarkCalibration` Production Wiring (`klab fabric`):**
   - Shipped `WaymarkCalibration` (`checkpoint_identity`/`checkpoint_sha256`, `temperature`, `veto_threshold`, `gate_bits`, `selection_policy`), `--waymark-calibration <PATH>`, and automatic adjacent sidecar discovery (`<ckpt_stem>.waymark_calibration.json` / `waymark_calibration.json`) in `klab fabric run`/`plan`.
   - Fails loudly (`ValueError`) whenever a sidecar's `checkpoint_identity` diverges from `waymark_loaded.identity["checkpoint_sha256"]` (both explicit and auto-discovered).
   - Verified production `WaymarkCalibration` sidecars on all three locked `wm7` checkpoints on B70 XPU: **`max_abs_diff = 6.63e-08 – 8.22e-08`** vs exact `float64` logit temperature scaling.
3. **Gate 3 — Honest Negative/Diagnostic Result on the 128-Case Dual-Modifier Binding Audit (`32` Balanced 4-Case Groups):**
   - Crossing `{apply M1 & ignore M2, ignore M1 & apply M2} × {HALT_RESIDUAL(M1), HALT_RESIDUAL(M2)}` puts BOTH `"apply"` and `"ignore"` in every prompt and `HALT_RESIDUAL` in every candidate (`ignore_plus_lookup_shortcut`, `prompt_only_oracle`, and `candidate_only_oracle` all cap at `0.500` and `0/32` complete groups).
   - **`wm6b` (`T=1.0`):** `0.500 ± 0.000` (`64/128`), **`0/32` complete groups** (constant per-seed prediction: `s41/s42 = 1.00`, `s43 = 0.00`).
   - **`wm7` (`T=1.0`):** **`0.505 ± 0.004`** (`65/128, 65/128, 64/128`), **`0/32` complete groups (`0.000 ± 0.000`)**.
   - **`wm7` (`T=T*` calibrated):** **`0.526 ± 0.019`** (`68/128, 70/128, 64/128`), **`0/32` complete groups (`0.000 ± 0.000`)**, showing only a weak directional binding signal on `s41`/`s42` (`+6` to `+13 pts` higher acceptance on the applied span than the ignored span).
   - **Diagnosis:** Rung 7a training included only single-modifier polarity pairs (`ignore X` OR `apply X`, never both in one prompt). `wm7` therefore solved **global prompt-polarity × candidate-type composition** (`14/16 = 87.5%` on the 64-case Rung 7a.5 XOR panel), **not per-span syntactic attachment binding** across competing modifiers in the same prompt. This isolates the exact capability gap to target with a split-disjoint dual-modifier attachment family + label smoothing (`ε = 0.05`) in the next Waymark training rung.

---

## 2. Gate 1: Complete `format_number` / `_format_value` Decoupling Audit

| Module & Site | Previous Behavior | Rung 7a.6 Exact Identity Behavior |
| --- | --- | --- |
| `ambiguity.py` (`_normalize_trace_value`) | `f"num:{format_number(val)}"` (`.6f` rounded `1.0000001 == 1.0000002`, `1e-7 == 2e-7`) | `canonical_scalar_key(val, preserve_int_float_type=False)` (full IEEE-754 `float.hex()`) |
| `backends.py` (`_compute_plan_hash`, `_compute_receipt_hash`) | `_format_value()` (`.6f`) on `before`, `after`, `committed_value`, `backend_args` | `canonical_scalar_key()` (full `int` / IEEE-754 `float.hex()`) |
| `backends.py` (`CommittedReceipt.verify_hash`) | `_format_value(row_val) != _format_value(committed_value)` | `canonical_scalar_key(..., preserve_int_float_type=False)` |
| `world.py` (`_build_trace_hash`) | `_format_value()` on `outputs`, `plan_diff.{before,after,delta}` | `canonical_scalar_key()` |
| `world.py` & `fabric_cli.py` (`apply_checked_update` `STALE_PLAN`) | `_format_value(current) != _format_value(expected_before)` | `canonical_scalar_key(..., preserve_int_float_type=False)` |
| `crystallize.py` (`_compute_macro_id`) | Hashed `.6f`-formatted `template_ssa` only | Persists and hashes `_compute_exact_ast_digest(ast)` (`ast_exact_digest`) using `canonical_scalar_key()` |
| `egress.py`, `TraceStep` display text, `parser.py` wire syntax | `format_number()` | Unchanged (human-facing / wire presentation only; never governs identity or equality) |

---

## 3. Gate 2: Production `WaymarkCalibration` Sidecar Parity on Locked `wm7` Checkpoints

Verified live on B70 XPU (`8` prompts per seed, comparing `score_waymark_candidates(..., temperature=cal.temperature)` through reloaded `WaymarkCalibration` sidecars against exact `float64` `softmax(logits / T*)`):

| Seed | Bound `checkpoint_sha256` (prefix) | `T*` | `veto_threshold` | `selection_policy` | `max_abs_diff` vs `float64` Audit |
| --- | --- | ---: | ---: | --- | ---: |
| `wm7 s41` | `d2a85d904506` | `4.1027` | `0.05` | `veto_then_joint` | `8.22e-08` |
| `wm7 s42` | `2c42ee8e0690` | `4.4597` | `0.05` | `veto_then_joint` | `7.25e-08` |
| `wm7 s43` | `ac2767549d96` | `4.1269` | `0.05` | `veto_then_joint` | `6.63e-08` |

---

## 4. Gate 3: 128-Case Dual-Modifier Syntactic Binding Audit (`32` Groups)

Every prompt contains both modifiers with swapped polarity (`apply M1 and ignore M2` vs `ignore M1 and apply M2`), paired with `HALT_RESIDUAL(span=" M1")` and `HALT_RESIDUAL(span=" M2")`. Shallow controls (`ignore_plus_lookup_shortcut`, `prompt_only_oracle`, `candidate_only_oracle`) all score **`0.500` (`64/128`)** and **`0/32` complete groups**.

| Model / Calibration | Seed | `p_struct` Item Acc | `p_struct` Group-Exact (`n/32`) | `p_accept` Group-Exact (`n/32`) | `appM1+M1` Acc *(exp 1)* | `appM1+M2` Acc *(exp 0)* | `ignM1+M1` Acc *(exp 0)* | `ignM1+M2` Acc *(exp 1)* |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Shallow Controls (`ignore+LOOKUP`, `prompt_only`, `cand_only`) | — | `0.500` (`64/128`) | `0/32` (`0.000`) | `0/32` (`0.000`) | — | — | — | — |
| `wm6b` (`best.json`, `T=1.0`) | `s41` | `0.500` (`64/128`) | `0/32` (`0.000`) | `0/32` (`0.000`) | `1.00` | `1.00` | `1.00` | `1.00` |
| `wm6b` (`best.json`, `T=1.0`) | `s42` | `0.500` (`64/128`) | `0/32` (`0.000`) | `0/32` (`0.000`) | `1.00` | `1.00` | `1.00` | `1.00` |
| `wm6b` (`best.json`, `T=1.0`) | `s43` | `0.500` (`64/128`) | `0/32` (`0.000`) | `0/32` (`0.000`) | `0.00` | `0.00` | `0.00` | `0.00` |
| **`wm6b` 3-seed mean ± sd** | — | **`0.500 ± 0.000`** | **`0.000 ± 0.000`** | **`0.000 ± 0.000`** | `0.67` | `0.67` | `0.67` | `0.67` |
| `wm7` (`latest.json`, `T=1.0`) | `s41` | `0.508` (`65/128`) | `0/32` (`0.000`) | `0/32` (`0.000`) | `0.72` | `0.66` | `0.56` | `0.53` |
| `wm7` (`latest.json`, `T=1.0`) | `s42` | `0.508` (`65/128`) | `0/32` (`0.000`) | `0/32` (`0.000`) | `1.00` | `1.00` | `0.84` | `0.88` |
| `wm7` (`latest.json`, `T=1.0`) | `s43` | `0.500` (`64/128`) | `0/32` (`0.000`) | `0/32` (`0.000`) | `1.00` | `1.00` | `1.00` | `1.00` |
| **`wm7` (`T=1.0`) 3-seed mean ± sd** | — | **`0.505 ± 0.004`** | **`0.000 ± 0.000`** | **`0.000 ± 0.000`** | `0.91` | `0.89` | `0.80` | `0.80` |
| `wm7` (`latest.json`, `T*=4.103`) | `s41` | `0.531` (`68/128`) | `0/32` (`0.000`) | `0/32` (`0.000`) | `0.59` | `0.53` | `0.38` | `0.44` |
| `wm7` (`latest.json`, `T*=4.460`) | `s42` | `0.547` (`70/128`) | `0/32` (`0.000`) | `0/32` (`0.000`) | `0.75` | `0.62` | `0.75` | `0.81` |
| `wm7` (`latest.json`, `T*=4.127`) | `s43` | `0.500` (`64/128`) | `0/32` (`0.000`) | `0/32` (`0.000`) | `1.00` | `1.00` | `1.00` | `1.00` |
| **`wm7` (`T=T*`) 3-seed mean ± sd** | — | **`0.526 ± 0.019`** | **`0.000 ± 0.000`** | **`0.000 ± 0.000`** | `0.78` | `0.72` | `0.71` | `0.75` |
