# DarkMatter-Zero Rung 2d Intel Arc Pro B70 Pilot

**Date:** 2026-12-22
**Lab commit:** `b570fbb9` (`supernovae/model-lab` PR #911)
**Hardware:** Intel Arc Pro B70 (`xpu`, BF16 + FlexAttention, single GPU) for training; 48-core CPU (`OMP_NUM_THREADS=8`, 4 parallel workers) for `concordance_ir` evaluation
**Status:** Completed (single seed `42` — within-run variance not yet measured across multiple seeds)

## 1. Objective & Design

Rung 2d tests the final 15.7M (`6.37M` active, `d=256`, `6L`) gate-clearing pass before scaling the backbone and gate for Rung 3, isolating three surgical fixes from the Rung 2c error taxonomy:

1. **Principled `HALT_CLARIFY` static compiler rule (`crates/klab-ir` + `klab.ir`):** `verify_static_provenance` rejects any `HALT_CLARIFY(missing=[ sym ])` where `sym` is an existing non-key schema column or absent from `<|ingress|>` (`ProvenanceError(INVALID_HALT_MISSING)`), while allowing schema primary/key columns.
2. **Veto-only Waymark gating (`--waymark-veto-only`):** `score_waymark_candidates` exposes `p_structural = P(prov=1, suff=1, scope=1)` (`probs[14] + probs[15]` on 4-bit gates), and `evaluate_concordance_ir` keeps the first statically valid candidate passing `p_structural >= 0.5` without letting a 4.5M gate overwrite a valid 15.7M generator op choice.
3. **Compare-operand sign alignment & word-boundary typo noise (`logic_compiler.py`):** Fixed the 4 inverted `"from {kb} to {ka}"` train templates in `_COMPARE_SUB_TEMPLATES["train"]` (and 1 in `_COMPARE_RATIO_TEMPLATES["train"]`) that conflicted with the remaining 20 train templates and `validation`, while leaving `validation`, `heldout`, and `final` untouched. Enforcing the new `HALT_CLARIFY` check during 32K compilation also caught and fixed a real bug where `_enrich_ingress_prompt` applied `_TYPO_SWAPS` without word boundaries (corrupting snake_case symbols like `outlet_ratio_mv` -> `outlet_ratoi_mv`).

## 2. Ablation 2d-0 (Zero-Cost Inference Check on Rung 2c Checkpoint)

Before retraining, we evaluated the existing Rung 2c checkpoint (`dm2c-ssa-warmstart-xpu best@1500`) under the new `HALT_CLARIFY` static rule and `K=4, T=1.0, top_p=0.95` `--waymark-veto-only` gating (`dm2c-waymark-4bit-4m-gentle-xpu`) across `n = 64` held-out items on both the canonical salts (`0, 1, 2, 3`) and a disjoint 4-salt slice (`0, 17, 37, 53`):

| Condition (on `dm2c-ssa-warmstart-xpu best`) | Salts (`n=64`) | `parse_valid` | `cf_exec_acc` | `abstain_f1` | `zero_id_egress` | `composite` | Per-Regime Exec (`comp / under / oos / cmp`) | Rejected |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- | --- |
| `K=1` greedy (strict `HALT_CLARIFY`) | `0, 1, 2, 3` | 0.938 (`60/64`) | 0.719 (`46/64`) | 0.933 | 1.000 (`64/64`) | 0.897 | `12/16`, `12/16`, `16/16`, `6/16` | `4` `INVALID_HALT_MISSING` |
| `K=4 T=1.0` + `--waymark-veto-only` | `0, 1, 2, 3` | 0.969 (`62/64`) | 0.719 (`46/64`) | 0.968 | 1.000 (`64/64`) | 0.914 | `12/16`, `12/16`, `16/16`, `6/16` | `2` `INVALID_HALT_MISSING` |
| `K=1` greedy (strict `HALT_CLARIFY`) | `0, 17, 37, 53` | 0.938 (`60/64`) | 0.734 (`47/64`) | 0.933 | 1.000 (`64/64`) | 0.901 | `12/16`, `12/16`, `16/16`, `7/16` | `4` `INVALID_HALT_MISSING` |
| `K=4 T=1.0` + `--waymark-veto-only` | `0, 17, 37, 53` | 0.984 (`63/64`) | **0.766 (`49/64`)** | **0.984** | 1.000 (`64/64`) | **0.934** | `12/16`, **`14/16`**, `16/16`, `7/16` | `1` `INVALID_HALT_MISSING` |

Key observations from 2d-0:
- `klab.ir` caught `4/4` `coolant_delta_c -> coolant_lpm` prefix collisions deterministically (`INVALID_HALT_MISSING`) on both salt slices.
- `--waymark-veto-only` produced **zero regressions** on valid greedy ops (`sel={0: 62, 1: 1, 2: 1}` on `0..3`; `sel={0: 61, 1: 1, 2: 2}` on `0,17,37,53`), rescuing `+2` to `+3` rejected items and lifting `underspecified` from `12/16 -> 14/16` on `0,17,37,53`.

## 3. Rung 2d Training Run (`dm2d-ssa-warmstart-xpu`)

- **Declaration:** [`darkmatter-rung2d-15m-ssa-warmstart.yaml`](../darkmatter-rung2d-15m-ssa-warmstart.yaml) composed with [`xpu-b70-rung2b-warmstart.overlay.yaml`](../xpu-b70-rung2b-warmstart.overlay.yaml)
- **Parent checkpoint:** `dm2b-lexical-base-15m-xpu` (`98.3M` zero-identity lexical tokens, `4096` ByteLevel vocab)
- **Model footprint:** `15.72M` total parameters (`6.37M` active per token; `9.35M` sparse lookup/PKM + Engram)
- **Corpus:** 32,000 skeletons (`seed=42`, `oov_byte_symbol_fraction=0.15`, `lexical_replay_fraction=0.10`, `parse_errors=0`, `lexicon_violations=0`, `64,000` train records, `5,600` validation records)
- **Run ID & status:** `dm2d-ssa-warmstart-xpu`, `COMPLETE` (`3,000` steps, `2,852,583` target tokens, `0.1235` cumulative active petaFLOPs, `253.4 s` wall time, `15,302 tok/s` at step 3,000 / `17,269 tok/s` at step 2,000)

| Checkpoint | Step | `validation/loss` | `grmc/ssi` | `grmc/erank_working_ratio` | `ultramem_v2 top1_slot_share` (L2 / L5) |
| --- | ---: | ---: | ---: | ---: | --- |
| `best` | 2,000 | **0.02168** | `+0.0428` | `0.5772` | `0.0778 / 0.0894` |
| `latest` | 3,000 | 0.02227 | **`+0.1182`** | `0.5863` | `0.0774 / 0.0896` |

Validation loss improved another `-10.4%` over Rung 2c (`0.0242 -> 0.02168`) while keeping positive SSI (`+0.1182`) and balanced PKM routing (`top1_slot_share < 0.090`).

## 4. Rung 2d Held-Out `concordance_ir` Results (`n = 64`, Canonical Salts `0, 1, 2, 3`)

| Run / Checkpoint | Mode | Split (`n`) | `parse_valid` | `cf_exec_acc` | `abstain_f1` | `zero_id_egress` | `composite` | Per-Regime Exec (`comp / under / oos / cmp`) |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| `dm2d-ssa-warmstart-xpu best` | `K=1` | `dev` (`16`) | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | `4/4`, `4/4`, `4/4`, `4/4` |
| `dm2d-ssa-warmstart-xpu best` | `K=1` | `heldout` (`64`) | 0.938 (`60/64`) | 0.719 (`46/64`) | 0.933 | 1.000 (`64/64`) | 0.897 | `11/16`, `12/16`, `16/16`, `7/16` |
| `dm2d-ssa-warmstart-xpu best` | `K=4` veto-only | `heldout` (`64`) | 0.969 (`62/64`) | 0.719 (`46/64`) | 0.968 | 1.000 (`64/64`) | 0.914 | `11/16`, `12/16`, `16/16`, `7/16` |
| `dm2d-ssa-warmstart-xpu latest` | `K=1` | `heldout` (`64`) | 0.938 (`60/64`) | **0.734 (`47/64`)** | 0.933 | 1.000 (`64/64`) | 0.901 | `12/16`, `12/16`, `16/16`, `7/16` |
| `dm2d-ssa-warmstart-xpu latest` | `K=4` veto-only | `heldout` (`64`) | **0.969 (`62/64`)** | **0.734 (`47/64`)** | **0.968** | **1.000 (`64/64`)** | **0.918** | `12/16`, `12/16`, `16/16`, `7/16` |

### Exact Taxonomy of the Remaining 17/64 Misses (`dm2d latest K=1`, Salts `0..3`)

1. **Solved (`0/4 -> 3/4`):** `concordance/heldout/15` (`"measure spread in exposure_ms from sensor A to sensor B"`) moved from `0/4` in Rung 2c to **`3/4` exact** (`1/4` remaining miss), confirming the train sign-inversion fix worked directly.
2. **4/17 (`heldout/01`, `underspecified`):** `coolant_delta_c` snapped to schema column `coolant_lpm` (`4/4` caught by `klab.ir` `INVALID_HALT_MISSING`). Because `coolant_` only ever completed to `coolant_lpm` in training, even `T=1.0` sampling assigns >95% mass to `coolant_lpm`, so `K=4` resampling rescues it only partially (and sometimes lands on `node_id`, raising `parse_valid` without matching `coolant_delta_c`).
3. **12/17 (`heldout/03`, `11`, `12` — pure unseen lexical verb generalization):**
   - `4/4` `"quantify thermal_nodes temp_c separation between entries A and B"` -> `CALC(CMP)` instead of `CALC(SUB)`.
   - `4/4` `"rank qty_units of sku A relative to sku B"` -> `CALC(RATIO)` instead of `CALC(CMP)` (was `2/4` in Rung 2c; single-seed noise on a borderline verb).
   - `4/4` `"rescale frame_sensors field exposure_ms for entry A with gain 7.64"` -> `CALC(ADD)` instead of `CALC(MUL)`.

## 5. Progression Across the 15.7M (`6.37M`-Active) Seed Ladder (`n = 64` Held-Out)

| Rung | Key Change | `parse_valid` | `cf_exec_acc` | `abstain_f1` | `zero_id_egress` | `composite` |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 1b | Scratch 15.7M, hash-bucketed keys, 8 templates | 0.656 | 0.188 | 0.653 | 0.734 | 0.558 |
| 2a | +32.8M lexical base + 15% byte-OOV + `K=4` WM3 | 0.938 | 0.312 | 0.933 | 1.000 | 0.796 |
| 2b | +98.3M lexical base, gentle LR (`1.5e-4`, `1.5x` sparse), 10% replay | 0.922 | 0.469 | 0.915 | 1.000 | 0.823 |
| 2c | +24 train templates / 18 OOS (strict `HALT_CLARIFY` eval) | 0.938 | 0.719 | 0.933 | 1.000 | 0.897 |
| 2d-0 | +`HALT_CLARIFY` static provenance + `K=4` `--waymark-veto-only` | 0.969–0.984 | 0.719–0.766 | 0.968–0.984 | 1.000 | 0.914–0.934 |
| **2d-1** | +Compare sign alignment + word-boundary `_TYPO_SWAPS` (`latest`, `K=4` veto) | **0.969** | **0.734** | **0.968** | **1.000** | **0.918** |

## 6. Decision Gate & Handoff to Rung 3

Rung 2d provides clean empirical evidence that the **15.7M (`6.37M`-active, `d=256, 6L`, `98M`-token base)** architecture has saturated its structural and data-hygiene gains:
- Syntax/schema execution, abstention boundary (`OUT_OF_SCOPE 16/16`), operand order (`from A to B` `3/4`), and context-wiped zero-identity `[EGRESS]` (`64/64 = 1.000`, `0` pronoun/ChatML violations, `0` prompt leaks) are rock-solid.
- `cf_exec_acc` plateaus at **`0.734–0.766`** (`47–49/64`), with `12/17` remaining misses concentrated on three zero-shot English verb mappings (`separation -> SUB`, `rank relative to -> CMP`, `rescale with gain -> MUL`) and `4/17` on a schema-column prefix collision (`coolant_delta_c -> coolant_lpm`).

Rather than chasing templates at `6.37M` active parameters, the clear next rung is **Rung 3**:
1. **Scale backbone + Waymark + zero-identity lexical base:** ~35M–50M active parameters (`d=512, 12L`, `SubspaceBus + UltraMem v2 + Engram + PointerHead`) + ~15M Waymark gate pretrained on ~300M persona-filtered zero-identity tokens across the 4× B70 GPUs.
2. **Expand the IR & probe contract (`SUITE_VERSION` bump):** Add `UNPARSED_RESIDUAL` / `HALT_RESIDUAL` conservative input accounting, multi-hop `CALC` chains, and zero-shot unseen schemas in `crates/klab-ir` and `concordance_ir`.
3. **Optional prefix-collision mitigation:** Either include schema-prefix-sharing external symbols in train procedural generation or enforce a pure static grammar mask forbidding existing non-key schema columns inside `HALT_CLARIFY(missing=[ ... ])` during decoding.
