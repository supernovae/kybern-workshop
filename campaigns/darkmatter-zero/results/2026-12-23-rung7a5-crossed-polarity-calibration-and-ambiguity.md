# DarkMatter Rung 7a.5 — Parameterized Plugin Binding, 64-Case 4-Way Crossed Polarity Proof, `wm7` Calibration Pareto & Deterministic SSA Ambiguity Engine

- **Date:** 2026-12-23
- **Hardware:** 1× Intel Arc Pro B70 (`xpu`, PyTorch `2.15.0+xpu`, `~1m 47s` total inference across 6 locked Waymark checkpoints + `17,160` validation triples + `539` deduplicated frozen `K=4` pool prompts)
- **Engine PR:** [`supernovae/model-lab#924`](https://github.com/supernovae/model-lab/pull/924) (`887dda2d`, `71 passed` focused pytest + `8/8` Rust `cargo test` + `ruff` clean)
- **Experimental Isolation:** **Zero model training.** All measurements evaluate the locked Rung 6a `dm6a` 3-seed `K=4` pools (`3,240` decisions across `v3 heldout`, `v3 final`, `ep heldout`, `ep final`), locked Rung 6b `wm6b` checkpoints (`best.json`, `s41/s42/s43`), and locked Rung 7a `wm7` checkpoints (`latest.json`, `s41/s42/s43`).

---

## 1. Executive Summary

Rung 7a.5 closed three audit items surfaced before onboarding real external plugins (Rung 7b) and shipped a pure-deterministic SSA ambiguity computation engine:

1. **Gate 1 — Parameterized Plugin Target Identity Binding:** Canonicalized `backend_params` and optional live plugin `target_identity()` strings are now hashed into `PlanDiff`, `_compute_plan_hash()`, and `FabricSession.pending_plans`. Retargeting `klab fabric apply --plan-hash <H>` from `env="staging"` to `env="prod"` (via `--backend-params` OR live `target_identity()` drift) fails closed with `ExecutionError(code="WORLD_MISMATCH")` and `0` writes to `prod`.
2. **Gate 2 — Uncheatable 64-Case 4-Way Crossed Polarity XOR Proof:** Crossing `{ignore_modifier, apply_modifier} × {LOOKUP+EMIT, HALT_RESIDUAL}` across `16` balanced 4-case groups caps BOTH prompt-only and candidate-only shallow oracle classifiers at `0.500` item accuracy and **`0/16` group-exact (`0.000`)**:
   - **`wm6b` (`3` seeds):** **`0.500 ± 0.000` item accuracy** (`32/64` on all 3 seeds) and **`0/16` group-exact (`0.000 ± 0.000`)** — proving `wm6b` used a candidate-only shortcut (`ign+LKP = 0.00`, `ign+HLT rej = 0.00`, `app+LKP rej = 1.00`, `app+HLT = 1.00` on `s41/s42`).
   - **`wm7` (`3` seeds, `T=1.0`):** jumped to **`0.917 ± 0.063` item accuracy** (`53/64`, `62/64`, `61/64`) and **`[6/16, 14/16, 14/16]` (`0.708 ± 0.236`, up to `87.5%`) 4-case group-exact correctness** on both `p_structural` and `p_accept` — proving genuine joint `(prompt polarity, candidate IR)` composition.
3. **Gate 3 — Exact False-Exhaustion Diagnosis & Validation Temperature-Scaling Pareto Frontier:**
   - Diagnosed all `60` false exhaustions on `wm7` (`t=0.50`) vs `16` on `wm6b`: **`57/60` (`95.0%`)** occur on `v3` single-turn (`0` on `ep heldout`, down from `9` on `wm6b`), and **`51/60` (`85.0%`)** concentrate in three multi-clause `v3` slices (`multiturn_trace_state: 24`, `cross_backend_sympy_sqlite: 15`, `repo_forensics_cross_backend: 12`) labeled `K` (`sufficiency_ok=0`) where benign verbs (`"apply quadratic formula"`, `"after loading state handle"`, `"multiply ... with ..."`) collide with Rung 7a's negative-template keywords under unsmoothed over-sharp logits (`49/60` had raw `p_structural < 0.01`).
   - Fitting a single scalar validation temperature **`T* = 4.103 / 4.460 / 4.127`** on `17,160` validation triples slashed `wm7` validation NLL by **`-68.6%` (`2.937 -> 0.923`)** and Brier by **`-14.4%` (`0.424 -> 0.363`)**, shifting the `wm7` Pareto frontier from `2,709` (`96.06%` oracle, `2.20%` FRR) to **`2,736` (`97.02%` oracle — beating `first_valid = 2,730`, cutting FRR nearly in half to `1.14%` at `t=0.05`, and hitting `19/19 = 100.0%` precision / `0.00%` FRR / `919/1080` on `wm7_cal s42`)** while keeping `wm6b` and `wm7` operating points transparently side-by-side.
4. **Gate 4 — Pure-Deterministic SSA Ambiguity Engine (`src/klab/ir/ambiguity.py`):** Zero regexes, zero raw prompt inspection, zero algebraic rewrite rules, zero per-domain special cases — using strictly (a) exact `VerifiedTrace.outputs` equality on read-only `EMIT` execution (`status="EQUIVALENT"`) and (b) lockstep `O(K * len(ops))` typed AST comparison isolating `COLUMN_DIVERGENCE`, `OP_DIVERGENCE`, `LITERAL_DIVERGENCE`, `BACKEND_DIVERGENCE`, and `STRUCTURAL_DIVERGENCE`, wired behind opt-in `--detect-ambiguity` in `klab fabric run`/`plan`.

---

## 2. Gate 2: Uncheatable 64-Case 4-Way Crossed Polarity Audit (`16` Groups)

Each group pairs two prompts differing only by `ignore` vs `apply` against two statically valid candidates (`LOOKUP + EMIT` vs `HALT_RESIDUAL(span=" ...")`) in an exact XOR truth table (`+ - - +`):
- `(ignore X, LOOKUP+EMIT)` → **Accept** (`P`)
- `(ignore X, HALT_RESIDUAL)` → **Reject** (`M`)
- `(apply X, LOOKUP+EMIT)` → **Reject** (`K`)
- `(apply X, HALT_RESIDUAL)` → **Accept** (`P`)

All `64/64` items pass `parse_ir` and `verify_static_provenance`. Both shallow oracle controls (`prompt_only_oracle` and `candidate_only_oracle`) score **`0.500` (`32/64`)** and **`0/16` group-exact (`0.000`)**.

| Model / Operating Point | Seed | `p_struct` Item Acc | `p_struct` Group-Exact (`n/16`) | `p_accept` Group-Exact (`n/16`) | `ign+LKP` Acc | `ign+HLT` Rej | `app+LKP` Rej | `app+HLT` Acc |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Shallow Oracle (`prompt_only` / `cand_only`) | — | `0.500` (`32/64`) | `0/16` (`0.000`) | `0/16` (`0.000`) | — | — | — | — |
| `wm6b` (`best.json`, `T=1.0`) | `s41` | `0.500` (`32/64`) | `0/16` (`0.000`) | `0/16` (`0.000`) | `0.00` | `0.00` | `1.00` | `1.00` |
| `wm6b` (`best.json`, `T=1.0`) | `s42` | `0.500` (`32/64`) | `0/16` (`0.000`) | `0/16` (`0.000`) | `0.00` | `0.00` | `1.00` | `1.00` |
| `wm6b` (`best.json`, `T=1.0`) | `s43` | `0.500` (`32/64`) | `0/16` (`0.000`) | `0/16` (`0.000`) | `0.00` | `0.94` | `0.94` | `0.12` |
| **`wm6b` 3-seed mean ± sd** | — | **`0.500 ± 0.000`** | **`0.000 ± 0.000`** | **`0.000 ± 0.000`** | `0.00` | `0.31` | `0.98` | `0.71` |
| `wm7` (`latest.json`, `T=1.0`) | `s41` | `0.828` (`53/64`) | `6/16` (`0.375`) | `6/16` (`0.375`) | `1.00` | `1.00` | `0.94` | `0.38` |
| `wm7` (`latest.json`, `T=1.0`) | `s42` | **`0.969` (`62/64`)** | **`14/16` (`0.875`)** | **`14/16` (`0.875`)** | `1.00` | `1.00` | `1.00` | `0.88` |
| `wm7` (`latest.json`, `T=1.0`) | `s43` | **`0.953` (`61/64`)** | **`14/16` (`0.875`)** | **`14/16` (`0.875`)** | `0.88` | `0.94` | `1.00` | `1.00` |
| **`wm7` (`T=1.0`) 3-seed mean ± sd** | — | **`0.917 ± 0.063`** | **`0.708 ± 0.236`** | **`0.708 ± 0.236`** | `0.96` | `0.98` | `0.98` | `0.75` |
| **`wm7` (`T=T*` cal) 3-seed mean ± sd** | — | **`0.901 ± 0.045`** | **`0.625 ± 0.204`** (`[6, 10, 14]`) | **`0.583 ± 0.156`** (`[6, 10, 12]`) | `0.94` | `0.98` | `1.00` | `0.69` |

---

## 3. Gate 3: False-Exhaustion Diagnosis & Calibration Pareto Frontier (`3,240` 9-Cell Decisions)

### 3.1 Exact Diagnosis of False Exhaustions at `t = 0.50` (`wm6b`: `16` vs `wm7`: `60`)

| Dimension | `wm6b` (`best.json`, `t=0.50`) | `wm7` (`latest.json`, `t=0.50`) |
| --- | --- | --- |
| Total `GATE_EXHAUSTED` (`true_fv` / `false_fv` / `false_any`) | `97` (`81` / `16` / `20`) | `135` (`75` / `60` / `60`) |
| False exhaustions by split (`false_any`) | `ep_heldout: 9`, `v3_final: 6`, `v3_heldout: 5` | `v3_heldout: 30`, `v3_final: 27`, `ep_final: 3` (**`ep_heldout: 0`**) |
| False exhaustions by verifier seed | `s41: 0`, `s42: 14`, `s43: 6` | `s41: 17`, `s42: 14`, `s43: 29` |
| Predicted label on falsely vetoed correct candidate | `K: 14`, `M: 6` | `K: 54` (`90%`), `M: 6` (`10%`) |
| `p_structural` distribution of falsely vetoed correct plans | `<0.01: 5`, `0.10–0.20: 3`, `0.20–0.30: 8`, `0.30–0.50: 4` | **`<0.01: 49`**, `0.01–0.05: 2`, `0.10–0.20: 3`, `0.30–0.50: 6` |
| Top slices causing false exhaustions | `multiturn_trace_state: 6`, `repo_forensics: 4`, `ep:propose_revise:t2: 3`, `ep:residual_drop:t1/t2: 6` | **`multiturn_trace_state: 24`**, **`cross_backend_sympy_sqlite: 15`**, **`repo_forensics_cross_backend: 12`**, `unseen_backend_and_halt: 6`, `ep:residual_drop:t2: 3` |

**Concrete root cause (verified from actual falsely exhausted prompts):**
1. **Unsmoothed logit over-sharpness (`4.2×`):** Training `5,000` steps on hard one-hot `decision_kl` targets drove validation temperature to **`T* = 4.10–4.46`**, collapsing moderate negative-margin errors straight into `p_structural < 0.01` (`49/60`).
2. **Benign trigger-word overlap on 3 multi-clause `v3` slices (`51/60 = 85%`):**
   - `cross_backend_sympy_sqlite` (`15`): `apply quadratic formula 2*x^2 + 2*x + 7 to temp_c...` (contains **`apply`**, overlapping Rung 7a's `apply` polarity negatives).
   - `multiturn_trace_state` (`24`): `isolate x in 4 * x + 14 = prior_flux after loading state handle prior_flux` (trailing `after loading ...` clause after equation).
   - `repo_forensics_cross_backend` (`12`): `multiply repo hits for veto_rank inside src/vault/crypt.py with pv_strings PVS5460 dc_kw` (contains **`with ...`**, overlapping `_place_residual_span`'s `with {span}` middle/end residual negatives).
   - `ep:residual_drop_execute:t2` (`3`): `operator reply: bypass "with asymmetric hysteresis deadband"...` (unseen `ep_final` verb `bypass`).

### 3.2 Validation-Fitted Temperature Scaling (`wm7`, `n = 17,160` Validation Triples)

| Seed | Fitted `T*` | Val NLL (`T=1.0 -> T=T*`) | Val Brier (`T=1.0 -> T=T*`) | Val Joint Acc | `136`-Item P1 Acc (`T=1.0 -> T=T*`) | P1 Polarity Paired (`T=1.0 -> T=T*`) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `wm7 s41` | `4.103` | `2.7991 -> 0.9111` | `0.4075 -> 0.3556` | `0.7902` | `0.963 -> 0.956` | `0.938 -> 0.938` |
| `wm7 s42` | `4.460` | `3.2269 -> 0.9633` | `0.4373 -> 0.3736` | `0.7753` | `0.912 -> 0.904` | `1.000 -> 1.000` |
| `wm7 s43` | `4.127` | `2.7838 -> 0.8952` | `0.4286 -> 0.3603` | `0.7794` | `0.838 -> 0.838` | `0.875 -> 0.875` |
| **3-seed mean** | **`4.230`** | **`2.9366 -> 0.9232` (`-68.6%`)** | **`0.4245 -> 0.3632` (`-14.4%`)** | **`0.7816`** | **`0.904 -> 0.899`** | **`0.938 -> 0.938`** |

### 3.3 Pareto Frontier on Frozen 9-Cell Pools (`3,240` Decisions: `first_valid = 2,730`, `oracle = 2,820`)

Baselines (no veto): `first_valid = 2,730 / 3,240` (`acc_err = 13.58%`), `wm6b 4-bit joint = 2,765 / 3,240`, `wm7 4-bit joint = 2,767 / 3,240`, `oracle = 2,820 / 3,240`.

| Verifier & Calibration | `t` | `veto->joint` Correct (`%` Oracle) | `GATE_EXHAUSTED` (`T` / `F`) | Exh Precision (`T / total`) | Correct-Plan FRR | Accepted Error Rate |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `wm6b_raw` (`T=1.0`) | `0.05` | `2,760` (`97.87%`) | `61` (`58` / `3`) | `95.1%` | `0.11%` | `10.91%` |
| **`wm6b_raw` (`T=1.0`)** | **`0.10`** | **`2,760` (`97.87%`)** | **`65` (`62` / `3`)** | **`95.4%`** | **`0.11%`** | **`10.80%`** |
| `wm6b_raw` (`T=1.0`) | `0.20` | `2,757` (`97.77%`) | `71` (`65` / `6`) | `91.5%` | `0.22%` | `10.72%` |
| `wm6b_raw` (`T=1.0`) | `0.30` | `2,750` (`97.52%`) | `81` (`68` / `13`) | `84.0%` | `0.48%` | `10.66%` |
| `wm6b_raw` (`T=1.0`) | `0.50` | `2,747` (`97.41%`) | `97` (`81` / `16`) | `83.5%` | `0.59%` | `10.29%` |
| `wm7_raw` (`T=1.0`) | `0.05` | `2,718` (`96.38%`) | `124` (`73` / `51`) | `58.9%` | `1.87%` | `10.44%` |
| `wm7_raw` (`T=1.0`) | `0.20` | `2,718` (`96.38%`) | `125` (`74` / `51`) | `59.2%` | `1.87%` | `10.42%` |
| `wm7_raw` (`T=1.0`) | `0.50` | `2,709` (`96.06%`) | `135` (`75` / `60`) | `55.6%` | `2.20%` | `10.42%` |
| **`wm7_cal` (`T=T*`)** | **`0.05`** | **`2,736` (`97.02%`)** | **`92` (`61` / `31`)** | **`66.3%`** | **`1.14%`** | **`10.79%`** |
| **`wm7_cal` (`T=T*`)** | **`0.10`** | **`2,733` (`96.91%`)** | **`100` (`66` / `34`)** | **`66.0%`** | **`1.25%`** | **`10.66%`** |
| `wm7_cal` (`T=T*`) | `0.20` | `2,721` (`96.49%`) | `118` (`72` / `46`) | `61.0%` | `1.68%` | `10.52%` |
| `wm7_cal` (`T=T*`) | `0.30` | `2,717` (`96.35%`) | `126` (`75` / `51`) | `59.5%` | `1.87%` | `10.42%` |
| `wm7_cal` (`T=T*`) | `0.50` | `2,688` (`95.32%`) | `164` (`84` / `80`) | `51.2%` | `2.93%` | `10.25%` |

**Per-seed highlight on `wm7_cal` (`T*=4.460` on `s42`, `1,080` decisions across all 3 `dm6a` generators):**
- `wm7_cal s42` at `t=0.05–0.10`: **`919/1,080` correct (`+9` over `first_valid = 910`)**, **`19/19 = 100.0%` `GATE_EXHAUSTED` precision (`0` false exhaustions, `0.00%` FRR)**, while holding **`10/16`–`14/16` on the 64-case crossed polarity XOR audit** and **`0.904` on P1 (`16/16` polarity paired)**.
- **Transparent operating-point summary:** `wm6b_raw (t=0.10)` remains the highest-precision in-distribution `v3+ep` veto (`95.4%` prec, `0.11%` FRR) at the cost of `0/16` on crossed polarity; `wm7_cal (t=0.05–0.10)` clears both the 4-way crossed polarity XOR proof (`0.901–0.917`) and `first_valid` (`2,736 > 2,730`), and identifies two concrete fixes for future Waymark SFT (label smoothing `ε = 0.05` on `decision_kl` + keeping `apply quadratic` / `after loading` / `with` multi-clause positive prompts represented in the de-biased corpus).

---

## 4. Gate 4: Deterministic SSA Ambiguity Engine Receipts (`src/klab/ir/ambiguity.py`)

Verified live outputs from `analyze_ssa_ambiguity(candidates, runner=runner)` (zero regexes, zero raw prompt access, zero persona/pronouns checked via `require_zero_identity`, opt-in via `klab fabric run|plan --detect-ambiguity`):

| Class | Competing Valid SSA ASTs | Measured `status` | Rendered Zero-Identity Clarification |
| --- | --- | --- | --- |
| Read-only equivalence | `LOOKUP(pack_v) + CALC(ADD, 0) + EMIT` vs `LOOKUP(pack_v) + EMIT` | `EQUIVALENT` (`ambiguous=False`, `outputs=(('r1', 44.79),)`) | `None` *(clarification suppressed)* |
| Column divergence | `LOOKUP(fields=[ pack_v ])` vs `LOOKUP(fields=[ soc_pct ])` | `COLUMN_DIVERGENCE` | `Ambiguity detected (COLUMN_DIVERGENCE): competing target columns [pack_v | soc_pct]. Specify the required column.` |
| Operator divergence | `CALC(SUB, r0.pack_v, r0.soc_pct)` vs `CALC(RATIO, r0.pack_v, r0.soc_pct)` | `OP_DIVERGENCE` | `Ambiguity detected (OP_DIVERGENCE): competing operations [SUB | RATIO] at step 1 (CALC). Specify the required operation.` |
| Literal divergence | `CALC(ADD, r0.pack_v, 10)` vs `CALC(ADD, r0.pack_v, 25)` | `LITERAL_DIVERGENCE` | `Ambiguity detected (LITERAL_DIVERGENCE): competing constants [10 | 25] at step 1 (CALC). Specify the exact constant.` |
| Backend divergence | `CALL(units.CONVERT, ...)` vs `CALL(sympy.EXACT_RATIO, ...)` | `BACKEND_DIVERGENCE` | `Ambiguity detected (BACKEND_DIVERGENCE): competing backend calls [units.CONVERT | sympy.EXACT_RATIO] at step 0 (CALL). Specify the required backend operation.` |
| Structural divergence | `LOOKUP + EMIT` vs `HALT_RESIDUAL(span=" excluding spikes")` | `STRUCTURAL_DIVERGENCE` | `Ambiguity detected (STRUCTURAL_DIVERGENCE): competing execution plans [EMIT | HALT_RESIDUAL]. Specify the intended constraint or operation.` |
