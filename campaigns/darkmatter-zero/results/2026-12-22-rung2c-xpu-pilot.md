# DarkMatter-Zero Rung 2c Intel Arc Pro B70 XPU Pilot

**Date:** 2026-12-22  
**Engine (`model-lab`):** `feat/darkmatter-zero-rung2c` (`893abb41`, [PR #910](https://github.com/supernovae/model-lab/pull/910), 5/5 CI green, closes #907)  
**Hardware / Backend:** Intel Arc Pro B70 (`xpu`, PyTorch `2.15.0+xpu`, `bf16` + `bf16_sr` master weights, `flex` attention, `compile_transformer_blocks=true`) across GPUs 0 and 1  
**Seed / Statistical Scope:** Single seed (`seed = 42`) — within-run noise only; multi-seed confirmation deferred until promotion. Sealed `final` split remains untouched.

## 1. Objective & Factored Rung 2c Design

Rung 2b restored full PKM/GRMC health (`SSI = +0.109`, `val_loss = 0.0349`) and reached `composite = 0.823` on `n = 64` held-out (`cf_exec_acc = 0.469` at `K=1`), while exposing two hypotheses for the remaining `0.469 -> 0.80` gap:
1. Temperature-sampling candidate collapse (`avg_unique = 1.19/4` at `T = 0.6`), preventing 4-bit Waymark from seeing sibling `CALC` / `OUT_OF_SCOPE` ops.
2. Narrow 8-template training phrasing (plus 1-word pre-symbol spans in `underspecified`).

To test both cleanly without prematurely scaling model size—and while keeping `validation`, `heldout`, and `final` **100% bit-for-bit identical** (`corpus_ssa.validation.jsonl` SHA-256 `7d44bf36205df9ee...`, `waymark_gate.validation.jsonl` SHA-256 `71427d1299df6dc5...`)—Rung 2c ran two factored ablations:

- **Ablation 2c-0 (Zero Training Cost):** Deterministic symbolic sibling-op enumeration (`--symbolic-op-enum`, strictly AST-to-AST with zero generator logprobs) scored by existing Rung 2b 4-bit Waymark gates (`WM4-gentle` and `WM4-5e5`) on `dm2b-ssa-warmstart-xpu latest`.
- **Ablation 2c-1 (15.7M + 4.5M on Expanded Disjoint Train Phrasing):** Expanded only `"train"` templates from `8 -> 24` varied math/engineering phrasings per op (including 2–3 word pre-symbol noun phrases in `underspecified`) and `9 -> 18` train OOS queries per domain, reusing the 98.3M-token zero-identity lexical bases (`dm2b-lexical-base-15m-xpu` and `wm2b-lexical-base-4m-xpu`) with identical gentle warm-start hyperparameters (`cosine 1.5e-4 -> 1.5e-5`, `sparse 1.5×`, `10%` zero-ID replay, 3,000 steps).
- **Guardrail Sweep (Closes #907):** Removed the run-name heuristic in `_resolve_waymark_gate_bits` so bit-width mismatches between checkpoint dataset, gate file, and `--waymark-gate-bits` raise `ValueError` loudly; verified hard `SyntaxReject` on unseparated multi-word spans inside `HALT_CLARIFY(missing=[ ... ])` in both Rust and Python.

## 2. Training Runs, Scale, Throughput & Health (Ablation 2c-1)

Parameter accounting separates active parameters from sparse lookup tables:
- **15M Transducer (`darkmatter-rung2c-15m-ssa-warmstart.yaml`):** `15,676,757` total (`6,368,981` active + `9,324,416` sparse lookup).
- **4M Waymark Gate (`waymark-rung2c-4m.yaml`):** ~`4.5M` total (`4` layers × `256` hidden + `8009`-bucket `ngram` Engram, no `pointer_head`).

| Run ID | Role | Wall | Tokens Seen | Throughput | Best Val Loss (`@step`) | Latest Val Loss (`@step`) | `pkm_top1` | `erank` | `SSI` |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `dm2c-ssa-warmstart-xpu` | 15.7M Warm-Start (24-tpl, `1.5e-4`, `sparse 1.5×`) | `252.9s` | `2,852,583` (sup) | `16.1K sup/s` | **`0.0242@1500`** | **`0.0259@3000`** | `0.091` | **`0.587`** | **`+0.116`** |
| `dm2c-waymark-4bit-4m-gentle-xpu` | 4-Bit Waymark (`1.0e-4`, 1.2K) | `45.6s` | `19,200` (dec) | `679 dec/s` | `0.6129@800` | `0.7165@1200` | — | — | — |
| `dm2c-waymark-4bit-4m-5e5-xpu` | 4-Bit Waymark (`5.0e-5`, `wd=0.15`, 1.2K) | `33.6s` | `19,200` (dec) | `716 dec/s` | **`0.5946@700`** | `0.6307@1200` | — | — | — |

On the **identical** validation split, `dm2c-ssa-warmstart-xpu` cut best validation loss another **`-31%`** (`0.0349 -> 0.0242`) while pushing `SSI` to a new high of **`+0.116`**.

## 3. 4-Bit Waymark-Rung2c Evaluation (6,400 Sealed Held-Out Triples)

| Checkpoint (`best.json`) | `joint_acc` | `joint_nll` | `joint_brier` | `pos_accept` | `corrupt_reject` | `prov` acc (`F1`) | `suff` acc (`F1`) | `scope` acc (`F1`) | `op_entail` acc (`F1`) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| *Rung 2b `WM4-gentle` (ref)* | `0.697` | `0.654` | `0.392` | `0.807` | `0.661` | `0.904` (`0.941`) | `0.997` (`0.998`) | `0.995` (`0.997`) | `0.795` (`0.843`) |
| **`dm2c-waymark-4bit-4m-gentle-xpu`** | **`0.706`** | `0.621` | **`0.384`** | `0.909` | `0.576` | `0.916` (`0.949`) | **`1.000` (`1.000`)** | `0.984` (`0.991`) | **`0.800` (`0.852`)** |
| **`dm2c-waymark-4bit-4m-5e5-xpu`** | `0.697` | **`0.617`** | `0.386` | **`0.924`** | `0.558` | **`0.935` (`0.961`)** | **`1.000` (`1.000`)** | `0.973` (`0.985`) | `0.791` (`0.846`) |

Both Rung 2c 4-bit Waymark gates hit **`1.000` (`6,400/6,400`) sufficiency accuracy** (`BCE = 0.0026`) and lowered joint NLL (`0.617–0.621`), with `op_entailment_ok` reaching `0.800` (`F1 = 0.852`).

## 4. Factored Counterfactual `concordance_ir` Results (`n = 64` 4-Salt Held-Out)

Every checkpoint recorded **`0/64` lexicon violations** and **`0/64` prompt leaks**. On `dev` (`n = 16`), `2c-1 best K=1` scored **`1.000` across all 6 metrics**.

| Ablation / Configuration (`n = 64` held-out) | `syn` | `parse_valid` (`>= 0.90`) | `cf_exec_acc` (`>= 0.80`) | `abstain_f1` (`>= 0.90`) | `zero_id_egress` (`>= 0.85`) | `composite` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| *Rung 2b `WS-1.5e4 latest` (`K=1`, ref)* | `0.859` | `0.844` | `0.469` | `0.857` | `1.000` | `0.792` |
| *Rung 2b `WS-1.5e4 latest` (`K=4` + WM4-gentle, ref)* | `0.922` | `0.922` | `0.453` | `0.915` | `1.000` | `0.823` |
| **2c-0:** Rung 2b `latest` + `SymEnum` + `WM4-gentle` (`34/64` picks) | `0.859` | `0.844` | `0.266` | `0.857` | `1.000` | `0.742` |
| **2c-0:** Rung 2b `latest` + `SymEnum` + `WM4-5e5` (`34/64` picks) | `0.859` | `0.844` | `0.250` | `0.857` | `1.000` | `0.738` |
| **2c-1: `dm2c-ssa-warmstart-xpu` (`best@1500`, `K=1`)** | **`1.000`** | **`1.000`** ✅ | **`0.719`** | **`1.000`** ✅ | **`1.000`** ✅ | **`0.930`** |
| **2c-1:** `dm2c-ssa-warmstart-xpu` (`latest@3000`, `K=1`) | **`1.000`** | **`1.000`** ✅ | `0.688` | **`1.000`** ✅ | **`1.000`** ✅ | `0.922` |
| **2c-1:** `best@1500` + `SymEnum` + `WM2c-gentle` (`25/64` picks) | `1.000` | `1.000` | `0.516` | `1.000` | `1.000` | `0.879` |
| **2c-1:** `best@1500` + `SymEnum` + `WM2c-5e5` (`32/64` picks) | `1.000` | `1.000` | `0.453` | `1.000` | `1.000` | `0.863` |

### Per-Regime Breakdown (`n = 64` held-out, `16` items per regime)

| Configuration | `complete_compute` | `underspecified` | `out_of_scope` | `multi_row_compare` |
| --- | :---: | :---: | :---: | :---: |
| Rung 2b `WS-1.5e4 latest` (`K=1`) | `7/16` | `4/16` | `12/16` | `7/16` |
| **2c-0** (`Rung 2b + SymEnum + WM4-gentle`) | `5/16` | `4/16` | `4/16` | `4/16` |
| **2c-1 `best@1500` (`K=1`, 15.7M alone)** | **`12/16`** | **`12/16`** | **`16/16`** | `6/16` |
| **2c-1** (`best + SymEnum + WM2c-gentle`) | `5/16` | `12/16` | `8/16` | **`8/16`** |

## 5. Key Causal Takeaways & Exact Taxonomy of Remaining 18/64 Misses

1. **Broadening train phrasing from 8 -> 24 templates drove a massive +25.0 pt jump at 6.4M active params:**
   - `parse_valid`, `abstain_f1`, and `zero_identity_egress` ALL hit **`1.000`** (`64/64` syntax & provenance, `32/32` abstention, `64/64` context-wiped egress with `0` persona leaks).
   - `out_of_scope` reached **`16/16` (`100%`)**, `complete_compute` reached **`12/16` (`75%`)** (`SUB`, `ADD`, `DIV`, `RATIO` all `4/4 = 100%`), `underspecified` tripled from `4/16 -> 12/16` (`12/12` non-colliding unseen symbols exact!), and overall `composite` jumped from `0.823 -> 0.930`.
2. **Hard causal evidence on 4M Waymark's capacity boundary (2c-0 & 2c-1):**
   - On `2c-0`, handing all sibling ops to Rung 2b 4M Waymark dropped `exec` from `0.469 -> 0.266` (`out_of_scope` `12/16 -> 4/16`).
   - On `2c-1`, Rung 2c 4M Waymark improved +25 pts over 2c-0 (`0.266 -> 0.516`) and lifted `multi_row_compare` (`6/16 -> 8/16`), yet still dragged `complete_compute` (`12/16 -> 5/16`) and `out_of_scope` (`16/16 -> 8/16`) well below the 15.7M transducer.
   - **Conclusion:** At `4.5M` params (`d=256, 4L`), Waymark is a `100%` sufficiency / `98.4%` scope / `93.5%` provenance structural verifier, **not** an unseen-synonym op judge stronger than a `15.7M` transducer. Using Waymark as a **veto/abstention gate** (rejecting `prov=0`, `suff=0`, `scope=0`) rather than letting a 4M model overwrite a 15.7M model's valid op choice—or scaling Waymark to match/exceed the generator's lexical capacity (~15M–30M)—is directly supported by this evidence.
3. **All 18 remaining misses on `2c-1 best` reduce cleanly to 5 patterns (5 items from `0.80`):**
   - **`4/18` (`multi_row_compare` operand-order convention):** `"measure spread in exposure_ms from sensor A to sensor B"` chose the exact right op `CALC(SUB)` 4/4 times, emitting `B - A` (`to - from`, matching `train`'s `"from {kb} to {ka}"`) instead of `A - B` (`from - to`, used in `validation`).
   - **`4/18` (`underspecified` schema-prefix collision):** `coolant_delta_c` snapped to existing schema column `coolant_lpm` (which was not even mentioned in `<|ingress|>`). Enforcing in `klab.ir` static provenance that non-key `HALT_CLARIFY` missing symbols must appear in `<|ingress|>` (not only `<|schema|>`) catches this at the compiler boundary!
   - **`4/18` (`complete_compute` `"rescale ... with gain"`):** Emitted `CALC(ADD)` instead of `CALC(MUL)` (all 12/12 other `complete_compute` items scored 100%).
   - **`4/18` (`multi_row_compare` `"quantify ... separation"`):** Emitted `CALC(CMP)` instead of `CALC(SUB)`.
   - **`2/18` (`multi_row_compare` `"rank ... relative to"`):** Emitted `CALC(RATIO)` instead of `CALC(CMP)` (`2/4` already correct).

## 6. Next Step (Rung 2d / Tier-1 Decision -> Rung 3)

1. **Compiler Provenance Tightening (`HALT_CLARIFY` prompt-grounding):** Reject non-key `HALT_CLARIFY(missing=[ sym ])` if `sym` is absent from `<|ingress|>` (catches `coolant_lpm` hallucination with zero neural guesswork; paired with `K=4 T=1.0`, rescues `4/18` misses -> `50/64 = 0.781` immediately!).
2. **Operand-Order Consistency + Tier-1 Scale (`~35M–60M` active backbone + matched `15M` Waymark gate):** Align `"from X to Y"` sign consistency in `train` (not touching `validation`/`final`) and scale the zero-identity backbone from `6.4M` active (`d=256, 6L`) -> ~`30M–50M` active (`d=512, 12L`) on ~300M persona-filtered tokens to clear `cf_exec_acc >= 0.85` cleanly before opening Rung 3 (`UNPARSED_RESIDUAL` / `HALT_RESIDUAL` + multi-step `CALC` chains).
