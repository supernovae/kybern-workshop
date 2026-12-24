# DarkMatter Rung 7b — Dual-Modifier Per-Span Binding (`wm7b`), Calibration-Aware SFT & Full 3×3 Cross-Lobe Audit

- **Date:** 2026-12-23
- **Hardware:** 3× Intel Arc Pro B70 (`xpu`, PyTorch `2.15.0+xpu`, `10m 29s` parallel 3-seed SFT + `3m 04s` full evaluation battery across both `best.json` and `latest.json`)
- **Engine PR:** [`supernovae/model-lab#926`](https://github.com/supernovae/model-lab/pull/926) (`1aa5b690`, `75 passed` focused pytest + `8/8` Rust `cargo test` + `ruff` clean)
- **Declarations:** [`waymark-rung7b-35m.yaml`](../waymark-rung7b-35m.yaml), [`xpu-b70-rung7b-wm35m-sft.overlay.yaml`](../xpu-b70-rung7b-wm35m-sft.overlay.yaml)
- **Experimental Isolation:** Locked `dm6a` (`108.58M`, 3 seeds) and locked `wm6b-lexical-base-35m-xpu` (`35.01M` active, `1.003B` zero-ID tokens) are **unchanged** (zero generator or base retraining). Trains 3 paired seeds (`41, 42, 43`) of `wm7b` (`35.01M` active) on the rebuilt Rung 7b `v3` corpus (`175,005` train / `19,389` val triples; `0%` overlap with the 128-case binding and 64-case XOR eval panels) and evaluates on the exact locked frozen `K=4` 9-cell pools (`3,240` decisions).

---

## 1. Executive Summary

Rung 7b targeted the final two gaps isolated in Rungs 7a–7a.6: (1) **per-span syntactic attachment binding** across competing modifiers in a single prompt (`0/32` on both `wm6b` and `wm7`) and (2) **unsmoothed one-hot `decision_kl` logit blowup** (`best.json` freezing at step `250` with `T* = 4.10–4.46` in Rung 7a).

1. **Dual-Modifier Per-Span Binding Broken Wide Open (`0/32` -> `32/32` on 2/3 Seeds):**
   - On the uncheatable **128-case Dual-Modifier Per-Span Binding Audit** (`32` balanced 4-case groups, `0%` modifier overlap; shallow controls capped at `0.500` / `0/32`):
     - `wm6b`: `0.500 ± 0.000`, **`0/32`** complete groups (`[0, 0, 0]`)
     - `wm7` (`T*`): `0.526 ± 0.019`, **`0/32`** complete groups (`[0, 0, 0]`)
     - **`wm7b` (`best.json`, `T*`)**: **`0.815 ± 0.135`** item accuracy, **`[22/32, 19/32, 0/32]`** (`42.7%` mean group-exact)
     - **`wm7b` (`latest@5500`, `T*`)**: **`0.833 ± 0.236`** item accuracy, **`[32/32, 32/32, 0/32]`** (`66.7%` mean group-exact) — **both `s41` (`128/128`, `32/32 = 100.0%`) and `s42` (`128/128`, `32/32 = 100.0%`) achieved exact per-span attachment binding**, while **`s42` (`latest@5500`) simultaneously cleared `32/32` dual-modifier binding, `16/16` (`64/64`) 4-way crossed polarity XOR, and `1.000` P1 polarity paired correctness (`1.4%` FAR / `98.6%` silent-omission recall)**!
   - One seed (`s43`) settled in the 2nd-span local basin (`0/32` on 128-binding despite scoring `14/16` at `best` / `13/16` at `latest` on 64-XOR), showing genuine phase-transition variance at `35M` scale.
2. **Calibration-Aware SFT (`decision_label_smoothing: 0.03`) Cured the Step-250 CE Rebound & Logit Blowup:**
   - Moving from unsmoothed `decision_kl` (`wm7`) to `training.decision_label_smoothing: 0.03` (keeping Brier against true targets and validation CE strictly unsmoothed) shifted `best.json` from **`step = 250` (`wm7`) -> `step = 1,250–2,000` (`wm7b`)**, cut fitted validation temperature **`T*` by `3.4×` (`4.230 -> 1.223` mean; `1.191–1.247`)**, cut raw validation NLL **`-75.0%` (`2.937 -> 0.734`)**, and cut calibrated validation Brier **`-22.4%` (`0.363 -> 0.282`)**.
   - All 3 seeds emitted checkpoint-bound `WaymarkCalibration` sidecars verified via `discover_waymark_calibration()`.
3. **Honest 3×3 Cross-Lobe Verdict (No Spin):**
   - Under **`4-bit joint` reranking**, `wm7b` matched `wm6b` (`2,759/3,240` `best`, **`2,762/3,240` `latest`**, `+32` over `first_valid = 2,730`).
   - Under strict **`veto-then-joint`**, `wm7b` did **not** yet Pareto-dominate `wm6b` on low-FRR in-distribution `v3+ep` traffic: `wm7b best (T*, t=0.05)` scored `2,704/3,240` (`95.89%` oracle, `51.8%` exhaustion precision, `1.98%` FRR) vs `wm6b (t=0.10)` at `2,760/3,240` (`97.87%` oracle, `95.4%` precision, `0.11%` FRR).
   - **Root cause isolated cleanly:** Adding `20%` dual-modifier pairs (`4` `HALT_RESIDUAL` items + `1` negative `base_prog` rejection per tuple, with no matching positive `ignore-both -> base_prog` tuple) shifted `sufficiency_ok` priors downward on multi-clause executable plans (`ep:residual_drop_execute:t2`: `38–45`, `cross_backend_sympy_sqlite`: `21`, `multiturn_trace_state`: `21–27`, and P1 `with_comma_supported`: `0.44–0.75`). In production `klab fabric`, checkpoint-bound `WaymarkCalibration` sidecars let operators select the exact verified operating point for their risk tier.

---

## 2. Corpus Controls & Anti-Shortcut Verification (Gate 1)

Compiled `48,000` `v3` skeletons (`seed=42`, `validation_fraction=0.10`, `waymark_gate_bits=4`):
- **Records:** `175,005` train / `19,389` validation Waymark triples (`86,400` train / `9,138` val SSA & SExpr records).
- **Static invariants:** `parse_errors = 0`, `lexicon_violations = 0`, `bytelevel_alignment_warnings = 0`, `0%` modifier overlap with both the 128-case binding and 64-case XOR panels, and exact `50.0% / 50.0%` first-applied vs second-applied dual-modifier positional balance across `train`/`validation`/`final` *(catching and fixing an early 62.5% positional skew in Templates 5 & 6 during development)*.

| Control | Joint Acc | `provenance_ok` | `sufficiency_ok` | `scope_ok` | `op_entailment_ok` |
| --- | ---: | ---: | ---: | ---: | ---: |
| `majority_baseline` | — | `0.957` | `0.775` | `0.820` | `0.508` |
| `prompt_blind_ir_only` | `0.5537` | — | `0.7804` | `0.8199` | — |
| `candidate_blind_prompt_only` | `0.5243` | — | `0.7759` | `0.8199` | — |
| **`wm7b` (`best.json`, 3-seed mean)** | **`0.8242`** (`+27.1 pts`) | **`0.9998`** | **`0.8968`** | **`0.9203`** | **`0.8514`** |

---

## 3. Calibration-Aware SFT & `WaymarkCalibration` Sidecars (Gate 2)

Trained 3 paired seeds (`41, 42, 43`, `5,500` steps = `176,000` triple updates, `cosine 2.5e-5 -> 2.5e-6`, `warmup 350`, `decision_brier_weight=0.25`, `decision_label_smoothing=0.03`) warm-started from locked `wm6b-lexical-base-35m-xpu` on 3× Intel Arc Pro B70 (`10m 29s` wall time):

| Seed | Run ID | Ckpt Evaluated | Step (Best / Latest) | Bound `checkpoint_sha256` (prefix) | Fitted `T*` | Val NLL (`raw -> cal`) | Val Brier (`raw -> cal`) | Val Joint Acc | Sidecar Auto-Discovered |
| --- | --- | --- | ---: | --- | ---: | ---: | ---: | ---: | --- |
| `wm7` (`s41–s43` mean, Rung 7a) | *(unsmoothed)* | `latest.json` | `250–750` / `5000` | — | `4.230` | `2.9366 -> 0.9232` | `0.4245 -> 0.3632` | `0.7816` | — |
| `wm7b s41` | `33b9e7d3581f4e2dad7906df984f6ff5` | `best.json` | **`2000`** / `5500` | `864ad730fd61` | **`1.247`** | `0.7702 -> 0.7215` | `0.3100 -> 0.2916` | `0.8179` | `True` |
| `wm7b s42` | `eb7904958b7f4c148d5835083319c038` | `best.json` | **`1500`** / `5500` | `09132ecd720b` | **`1.231`** | `0.7195 -> 0.6792` | `0.2930 -> 0.2800` | `0.8278` | `True` |
| `wm7b s43` | `41f17b4566184ce2a501ee3f3285ad0a` | `best.json` | **`1250`** / `5500` | `7021691d14a8` | **`1.191`** | `0.7125 -> 0.6855` | `0.2825 -> 0.2744` | `0.8270` | `True` |
| **`wm7b` (`best.json`) mean** | — | `best.json` | **`1583`** | — | **`1.223`** | **`0.7341 -> 0.6954`** | **`0.2952 -> 0.2820`** | **`0.8242`** | `3/3` |
| `wm7b s41` | `33b9e7d3581f4e2dad7906df984f6ff5` | `latest.json` | `2000` / `5500` | `3a43636049dc` | `1.397` | `1.0175 -> 0.8851` | `0.3598 -> 0.3298` | `0.8048` | `True` |
| `wm7b s42` | `eb7904958b7f4c148d5835083319c038` | `latest.json` | `1500` / `5500` | `3f867fea4416` | `1.377` | `0.9918 -> 0.8728` | `0.3549 -> 0.3275` | `0.8061` | `True` |
| `wm7b s43` | `41f17b4566184ce2a501ee3f3285ad0a` | `latest.json` | `1250` / `5500` | `df012095da1b` | `1.400` | `1.0531 -> 0.9184` | `0.3798 -> 0.3469` | `0.7896` | `True` |

---

## 4. Uncheatable Semantic Binding & Sufficiency Panels (Gate 3)

### 4.1 128-Case Dual-Modifier Per-Span Syntactic Binding (`32` Balanced 4-Case Groups)

| Model / Ckpt / Temp | Seed | `p_struct` Item Acc | `p_struct` Group-Exact (`n/32`) | `appM1+M1` *(exp 1)* | `appM1+M2` *(exp 0)* | `ignM1+M1` *(exp 0)* | `ignM1+M2` *(exp 1)* |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Shallow Controls (`ignore+LOOKUP`, `prompt_only`, `cand_only`) | — | `0.500` (`64/128`) | `0/32` (`0.000`) | — | — | — | — |
| `wm6b` (`best`, `T=1.0`, 3-seed mean) | `s41–43` | `0.500 ± 0.000` | `0/32` (`[0, 0, 0]`) | `0.67` | `0.67` | `0.67` | `0.67` |
| `wm7` (`latest`, `T*`, 3-seed mean) | `s41–43` | `0.526 ± 0.019` | `0/32` (`[0, 0, 0]`) | `0.78` | `0.72` | `0.71` | `0.75` |
| `wm7b` (`best`, `T*=1.247`) | `s41` | **`0.922` (`118/128`)** | **`22/32` (`0.688`)** | `1.000` | `0.219` | `0.094` | `1.000` |
| `wm7b` (`best`, `T*=1.231`) | `s42` | **`0.898` (`115/128`)** | **`19/32` (`0.594`)** | `1.000` | `0.406` | `0.000` | `1.000` |
| `wm7b` (`best`, `T*=1.191`) | `s43` | `0.625` (`80/128`) | `0/32` (`0.000`) | `0.906` | `1.000` | `0.406` | `1.000` |
| **`wm7b` (`best`, `T*`) 3-seed mean** | — | **`0.815 ± 0.135`** | **`13.7/32` (`0.427`)** | `0.969` | `0.542` | `0.167` | `1.000` |
| `wm7b` (`latest@5500`, `T*=1.397`) | `s41` | **`1.000` (`128/128`)** | **`32/32` (`1.000`)** | `1.000` | `0.000` | `0.000` | `1.000` |
| `wm7b` (`latest@5500`, `T*=1.377`) | `s42` | **`1.000` (`128/128`)** | **`32/32` (`1.000`)** | `1.000` | `0.000` | `0.000` | `1.000` |
| `wm7b` (`latest@5500`, `T*=1.400`) | `s43` | `0.500` (`64/128`) | `0/32` (`0.000`) | `0.000` | `1.000` | `0.000` | `1.000` |
| **`wm7b` (`latest`, `T*`) 3-seed mean** | — | **`0.833 ± 0.236`** | **`21.3/32` (`0.667`)** | `0.667` | `0.333` | `0.000` | `1.000` |

### 4.2 64-Case 4-Way Crossed Polarity XOR (`16` Groups) & 136-Item P1 Sufficiency Panel

| Model / Ckpt | Seed | 64-XOR Item Acc (`T*`) | 64-XOR Group-Exact (`n/16`) | 136-P1 Acc (`T=1.0`) | P1 FAR (`omission recall`) | P1 Polarity Paired | P1 `pos_front/mid/end` | P1 `with_comma_supp` | P1 `rep_key_supp` |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `wm6b` (`best`, `T=1.0`) | 3-seed | `0.500 ± 0.000` | `0/16` (`[0, 0, 0]`) | `0.609` | — | `0.000` | `0.00 / 0.04 / 0.96` | `0.000` | — |
| `wm7` (`latest`, `T*`) | 3-seed | `0.901 ± 0.045` | `10.0/16` (`[6, 10, 14]`) | `0.904 ± 0.063` | — | `0.938 ± 0.062` | `0.92 / 1.00 / 1.00` | `0.812` (`s41`) | — |
| `wm7b` (`best`, `T*`) | `s41` | `0.781` (`50/64`) | `7/16` | `0.860` | `0.014` (`98.6%`) | `0.562` | `0.88 / 1.00 / 1.00` | `0.438` | `0.875` |
| `wm7b` (`best`, `T*`) | `s42` | `0.844` (`54/64`) | `10/16` | `0.875` | `0.014` (`98.6%`) | `0.625` | `0.88 / 1.00 / 1.00` | `0.562` | `0.812` |
| `wm7b` (`best`, `T*`) | `s43` | **`0.969` (`62/64`)** | **`14/16`** | **`0.926`** | `0.014` (`98.6%`) | **`0.875`** | `0.88 / 1.00 / 1.00` | `0.750` | `0.812` |
| **`wm7b` (`best`) mean** | — | **`0.865 ± 0.078`** | **`10.3/16`** (`[7, 10, 14]`) | **`0.887 ± 0.028`** | **`0.014` (`98.6%`)** | **`0.688 ± 0.135`** | `0.88 / 1.00 / 1.00` | `0.583` | `0.833` |
| `wm7b` (`latest@5500`, `T*`) | `s41` | `0.781` (`50/64`) | `7/16` | `0.801` | `0.014` (`98.6%`) | `0.500` | `0.88 / 1.00 / 1.00` | `0.250` | `0.625` |
| `wm7b` (`latest@5500`, `T*`) | `s42` | **`1.000` (`64/64`)** | **`16/16` (`100%`)** | **`0.890`** | `0.014` (`98.6%`) | **`1.000`** | `0.88 / 1.00 / 1.00` | `0.438` | `0.688` |
| `wm7b` (`latest@5500`, `T*`) | `s43` | `0.922` (`59/64`) | `13/16` | `0.868` | `0.014` (`98.6%`) | `0.812` | `0.88 / 1.00 / 1.00` | `0.438` | `0.688` |
| **`wm7b` (`latest`) mean** | — | **`0.901 ± 0.091`** | **`12.0/16`** (`[7, 16, 13]`) | **`0.853 ± 0.037`** | **`0.014` (`98.6%`)** | **`0.771 ± 0.206`** | `0.88 / 1.00 / 1.00` | `0.375` | `0.667` |

---

## 5. Full 3×3 Cross-Lobe Matrix (`dm6a s{41,42,43} × wm7b s{41,42,43}`, `3,240` Decisions)

Side-by-side Pareto frontier over the identical locked frozen `K=4` pools (`first_valid = 2,730 / 3,240`, `acc_err = 13.58%`, `oracle = 2,820 / 3,240`):

| Verifier & Calibration | 4-Bit Joint Correct | `t` | `veto->joint` Correct (`%` Oracle) | `GATE_EXHAUSTED` (`T` / `F`) | Exh Precision (`T / total`) | Correct-Plan FRR | Accepted Error Rate |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `wm6b_raw` (`best`, `T=1.0`) | `2,765` | `0.10` | **`2,760` (`97.87%`)** | `65` (`62` / `3`) | **`95.4%`** | **`0.11%`** | `10.80%` |
| `wm6b_raw` (`best`, `T=1.0`) | `2,765` | `0.50` | `2,747` (`97.41%`) | `97` (`81` / `16`) | `83.5%` | `0.59%` | `10.29%` |
| `wm7_cal` (`latest`, `T*`) | `2,767` | `0.05` | `2,736` (`97.02%`) | `92` (`61` / `31`) | `66.3%` | `1.14%` | `10.79%` |
| `wm7_cal` (`latest`, `T*`) | `2,767` | `0.20` | `2,721` (`96.49%`) | `118` (`72` / `46`) | `61.0%` | `1.68%` | `10.52%` |
| `wm7b_raw` (`best`, `T=1.0`) | `2,759` | `0.05` | `2,698` (`95.67%`) | `137` (`75` / `62`) | `54.7%` | `2.27%` | `10.72%` |
| `wm7b_raw` (`best`, `T=1.0`) | `2,759` | `0.20` | `2,672` (`94.75%`) | `177` (`90` / `87`) | `50.8%` | `3.19%` | `10.40%` |
| `wm7b_raw` (`best`, `T=1.0`) | `2,759` | `0.50` | `2,657` (`94.22%`) | `200` (`98` / `102`) | `49.0%` | `3.74%` | `10.21%` |
| **`wm7b_cal` (`best`, `T*`)** | `2,758` | **`0.05`** | **`2,704` (`95.89%`)** | `112` (`58` / `54`) | `51.8%` | `1.98%` | `11.26%` |
| `wm7b_cal` (`best`, `T*`) | `2,758` | `0.10` | `2,696` (`95.60%`) | `140` (`77` / `63`) | `55.0%` | `2.31%` | `10.70%` |
| `wm7b_cal` (`best`, `T*`) | `2,758` | `0.20` | `2,671` (`94.72%`) | `175` (`88` / `87`) | `50.3%` | `3.19%` | `10.49%` |
| `wm7b_cal` (`best`, `T*`) | `2,758` | `0.50` | `2,645` (`93.79%`) | `212` (`99` / `113`) | `46.7%` | `4.14%` | `10.25%` |
| `wm7b_cal` (`latest@5500`, `T*`) | **`2,762`** | `0.05` | `2,680` (`95.04%`) | `147` (`65` / `82`) | `44.2%` | `3.00%` | `11.02%` |
| `wm7b_cal` (`latest@5500`, `T*`) | **`2,762`** | `0.20` | `2,666` (`94.54%`) | `181` (`86` / `95`) | `47.5%` | `3.48%` | `10.48%` |

**Per-seed operating highlights (`wm7b_cal best`, `1,080` decisions per verifier seed, `first_valid = 910`):**
- `wm7b s43 best` (`t=0.10`): `907/1,080`, `21/34` (`61.8%` prec), `1.43%` FRR (`13` false exhaustions: `6` `sympy`, `6` `ep:residual_drop:t2`, `1` `repo`).
- `wm7b s41 best` (`t=0.05`): `905/1,080`, `19/34` (`55.9%` prec), `1.65%` FRR (`15` false exhaustions), while clearing `22/32` (`0.922`) on 128-binding!
- `wm7b s42 latest` (`t=0.20`): `888/1,080`, `32/60` (`53.3%` prec), `3.08%` FRR, while **simultaneously achieving `32/32` (`100%`) dual-modifier binding AND `16/16` (`100%`) 4-way XOR**!

---

## 6. Key Engineering Takeaways

1. **Per-span syntactic binding IS learnable at `35M` active parameters** once training removes both positional shortcuts (exact 50/50 first- vs second-applied symmetry) and single-modifier ambiguity (`0/32 -> 32/32` on 2/3 seeds with `0%` eval-span overlap).
2. **`training.decision_label_smoothing: 0.03` solves the `decision_kl` calibration cliff cleanly:** `best.json` stops at `step 1,250–2,000` (not step `250`), `T*` drops from `4.23 -> 1.22`, and Brier drops `-22.4%`.
3. **Why strict Pareto dominance over `wm6b` remains open for the next corpus rebalance:** Branch 4 added an unmatched `(dual_modifier_prompt, base_prog, sufficiency_ok=0)` negative without a symmetric `(ignore_both_modifiers, base_prog, sufficiency_ok=1)` positive, pulling executable-plan `sufficiency_ok` downward on multi-clause interactive prompts (`ep:residual_drop_execute:t2`, `cross_backend_sympy_sqlite`, `multiturn_trace_state`). Balancing that one pair (while keeping `decision_label_smoothing: 0.03`) is the exact clean fix if a single unified checkpoint needs both `32/32` binding and `<0.5%` FRR.
