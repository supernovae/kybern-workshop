# DarkMatter-Zero Rung 3a Intel Arc Pro B70 Scaling Pilot

**Date:** 2026-12-22
**Lab commit:** `173aeaa4` (`supernovae/model-lab` PR #913)
**Hardware:** 4× Intel Arc Pro B70 (`xpu`, `zero2`, `bf16_sr`, FlexAttention) for 301.47M-token lexical base pretraining; single Intel Arc Pro B70 (`xpu`, `bf16_sr`, FlexAttention) for specialization; 48-core CPU (`OMP_NUM_THREADS=8`, 4 parallel workers) for `concordance_ir` and Waymark gate evaluations
**Status:** Completed (single seed `42` — within-run variance not yet measured across multiple seeds)

## 1. Objective & Design

Rung 3a isolates **pure capacity + data scaling** on the unchanged Rung 2d `n = 64` disjoint held-out suite before adding new IR operations in Rung 3b:

1. **Scaled transducer (`d=512, 12L`, `43.23M` active / `72.02M` total):** `SubspaceBus` (`memory_fraction=0.25`), `CPLMPointerHead` (`proj_dim=256`), 3 shared fast-weight `ultramem_v2` blocks (`[3, 7, 11]`), and device-resident Engram (`40,009 × 64 × 8` tables, `memory_block_index=2`), pretrained on `301.47M` persona-filtered zero-identity tokens across 4× B70 `zero2`.
2. **Scaled Waymark-4bit gate (`d=384, 8L`, `15.54M` active / `19.65M` total):** Device-resident Engram (`16,001 × 32 × 8`), pretrained on the same `301.47M` zero-identity tokens across 4× B70 `zero2`.
3. **Source fix for prefix-collision `HALT_CLARIFY` misses (`logic_compiler.py`):** ~20% of train `sample_train_missing_symbol` draws intentionally share the first underscore-delimited segment of an active non-key schema column (e.g. `coolant_*`, `temp_*`, `load_*`), remaining disjoint from all schema columns and reserved `validation`/`final` symbols so `validation`, `heldout`, and `final` stay unchanged (`corpus_ssa.validation.jsonl` SHA-256 identical to Rung 2d).
4. **Surgical forward-only memory ablation (`--memory-ablation {full,zero_engram,zero_all_memory}`):** Verifies how much sparse memory contributes to counterfactual execution accuracy.

## 2. Gate 0 Staging & 4× B70 Training Telemetry

- **Zero-identity lexical corpus:** Filtered `900.00 MB` (`688,752` train chunks, `14,056` validation chunks, `314.84M` prepared tokens across balanced 225 MB slices of `code_python`, `math_finemath`, `web_fineweb_edu`, and `wiki_finewiki_en`) with **`0` lexicon violations** and zero ChatML markers.
- **Gate 0 `klab stage --through warmup` (`dm3a-lexical-base-40m-xpu` on 4× B70 `zero2`):** Passed on first attempt (`0.35–0.45 s/step` at `65,536 tok/step`, `7.48 GB` peak reserved VRAM per 34.24 GB B70 card, `6.09 GB` peak host RSS, checkpoint reload `verified_full_state_and_finite_forward`).

| Run ID | Role | Active / Total Params | Steps | Tokens Seen | Wall Time | Throughput | Active PF | Best Val Loss (`step`) | Final `grmc/ssi` / `pkm_dead` |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `dm3a-lexical-base-40m-xpu` | 4× B70 `zero2` lexical base | `43.23M / 72.02M` | 4,600 | `301.47M` | `2,055.7 s` (`34m 16s`) | `148,079 tok/s` | `84.08` | `2.1844` (`4,600`) | `+0.1508@4000` / `0.000` |
| `wm3a-lexical-base-15m-xpu` | 4× B70 `zero2` Waymark base | `15.54M / 19.65M` | 4,600 | `301.47M` | `451.7 s` (`7m 32s`) | `727,516 tok/s` | — | `2.3280` (`4,600`) | — |
| `dm3a-ssa-warmstart-xpu` | 1× B70 SSA specialization | `43.23M / 72.02M` | 3,000 | `2.85M` target (`24.58M` pad) | `430.8 s` (`7m 11s`) | `8,713 tok/s` | `0.80` | **`0.01012`** (`2,250`) | **`+0.1463`** / `0.274` |
| `wm3a-waymark-4bit-15m-xpu` | 1× B70 4-bit Waymark gate | `15.54M / 19.65M` | 4,000 | `64,000` gate targets | `257.8 s` (`4m 18s`) | `294 tok/s` | — | **`0.2653`** (`500`) | — |

Highlights:
- `dm3a-ssa-warmstart-xpu` cut validation loss by **`-53.3%`** vs Rung 2d (`0.02168 -> 0.01012`), raised `grmc/ssi` to **`+0.1463`** (`+0.1591` at step 2,000), and reduced `pkm_dead_slot_fraction` from `0.722` (15M) to `0.274` (`pkm_max_top1_slot_share = 0.0738`).
- `wm3a-waymark-4bit-15m-xpu` cut 4-bit gate validation loss by **`-57%`** vs Rung 2c 4M Waymark (`~0.62 -> 0.2653`).

## 3. Unchanged `n = 64` Held-Out Scaling Proof (Canonical Salts `0, 1, 2, 3`)

| Run / Condition | Split (`n`) | `parse_valid` | `cf_exec_acc` | `abstain_f1` | `zero_id_egress` | `composite` | Per-Regime Exec (`comp / under / oos / cmp`) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| Rung 2d `dm2d latest` (`6.37M` active, `K=1`) | `heldout` (`64`) | 0.938 (`60/64`) | 0.734 (`47/64`) | 0.933 | 1.000 (`64/64`) | 0.901 | `12/16`, `12/16`, `16/16`, `7/16` |
| Rung 2d `dm2d latest` (`6.37M` active, `K=4` veto) | `heldout` (`64`) | 0.969 (`62/64`) | 0.734 (`47/64`) | 0.968 | 1.000 (`64/64`) | 0.918 | `12/16`, `12/16`, `16/16`, `7/16` |
| **Rung 3a `dm3a best@2250` (`43.23M` active, `K=1`)** | `dev` (`16`) | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | `4/4`, `4/4`, `4/4`, `4/4` |
| **Rung 3a `dm3a best@2250` (`43.23M` active, `K=1`)** | `heldout` (`64`) | **1.000 (`64/64`)** | **0.906 (`58/64`)** | **1.000** | **1.000 (`64/64`)** | **0.977** | `12/16`, **`16/16`**, **`16/16`**, **`14/16`** |
| **Rung 3a `dm3a latest@3000` (`43.23M` active, `K=1`)** | `heldout` (`64`) | **1.000 (`64/64`)** | **0.906 (`58/64`)** | **1.000** | **1.000 (`64/64`)** | **0.977** | `12/16`, **`16/16`**, **`16/16`**, **`14/16`** |
| **Rung 3a `dm3a best` + `wm3a 15M` (`K=4` veto-only)** | `heldout` (`64`) | **1.000 (`64/64`)** | **0.906 (`58/64`)** | **1.000** | **1.000 (`64/64`)** | **0.977** | `12/16`, **`16/16`**, **`16/16`**, **`14/16`** |
| Rung 3a `dm3a best` + `wm3a 15M` (`--symbolic-op-enum`) | `heldout` (`64`) | 1.000 (`64/64`) | 0.375 (`24/64`) | 1.000 | 1.000 (`64/64`) | 0.844 | `4/16`, `16/16`, `4/16`, `0/16` |

Key scaling outcomes:
- **Pure scaling jump at `K=1` greedy:** `cf_exec_acc` jumped **`+17.2 pts`** (`0.734 -> 0.906`), `parse_valid` hit **`1.000`** (`64/64`), `abstain_f1` hit **`1.000`** (`32/32`), `zero_id_egress` held **`1.000`** (`64/64`, `0` pronoun/ChatML leaks after `301.47M` lexical tokens), and `composite` reached **`0.977`**.
- **Prefix collision solved at the source:** `underspecified` jumped from `12/16 -> 16/16` (`coolant_delta_c -> coolant_lpm` dropped `4/4 -> 0/4` misses).
- **Unseen verb generalization jumped sharply:** `"rank ... relative to"` jumped `0/4 -> 4/4`, `"measure spread ... from A to B"` reached `4/4`, and `"quantify ... separation"` improved `0/4 -> 2/4`. Only `6/64` misses remain (`2/4` on `"separation"`, `4/4` on `"rescale ... with gain"`).

## 4. 15.54M Waymark-4bit Standalone Gate Evaluation (`n = 6,400` Held-Out Triples)

| Metric | Rung 2c 4M Waymark (`4.5M`) | **Rung 3a 15M Waymark (`15.54M` active)** | Delta |
| --- | ---: | ---: | ---: |
| `sufficiency_ok` accuracy | `1.0000` | **`1.0000`** (`BCE 0.00068`) | `0.000` |
| `scope_ok` accuracy | `0.9840` | **`1.0000`** (`BCE 0.00033`) | **`+0.016`** |
| `provenance_ok` accuracy | `0.9160` | **`0.9975`** (`BCE 0.0090`) | **`+0.082`** |
| `op_entailment_ok` accuracy / F1 | `0.8000` | **`0.8719` / `0.9003`** | **`+0.072`** |
| `joint_accuracy` (16-state exact) | `0.7060` | **`0.8698`** | **`+0.164`** |
| `joint_nll` | `0.6210` | **`0.3008`** | **`-0.320`** |
| `positive_accept_rate` | `0.9490` | **`0.9997`** (`3,199/3,200`) | **`+0.051`** |

Diagnostic note on `--symbolic-op-enum`: `wm3a` hit its lowest validation loss early at step 500 (`0.2653` before overfitting by step 4,000 at `1.6534`), where structural bits `(prov, suff, scope)` are essentially perfect (`0.9975–1.0000`) while sibling-op probabilities on unseen `multi_row_compare` verbs sit within `~0.01` of each other (`0.585` vs `0.590`). Under `--waymark-veto-only`, `wm3a` serves as a zero-regression structural verifier (`p_structural >= 0.994` on valid greedy IRs, preserving `0.906` / `0.977`).

## 5. Surgical Forward-Only Memory Ablation (`dm3a-ssa-warmstart-xpu best`, `n = 64` Held-Out, `K=1`)

| Ablation Mode | `parse_valid` | `cf_exec_acc` | `abstain_f1` | `zero_id_egress` | `composite` | Per-Regime Exec (`comp / under / oos / cmp`) |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| `full` (`Dense + Engram + UltraMem v2`) | **1.000 (`64/64`)** | **0.906 (`58/64`)** | **1.000** | 1.000 (`64/64`) | **0.977** | `12/16`, `16/16`, `16/16`, `14/16` |
| `zero_engram` (`Engram` zeroed; `PKM` active) | `0.750` (`48/64`) | `0.562` (`36/64`, **`-34.4 pts`**) | `0.667` | 1.000 (`64/64`) | `0.745` | `8/16`, **`0/16`** (`16 SyntaxReject`), `15/16`, `13/16` |
| `zero_all_memory` (`Engram + PKM` zeroed) | `0.750` (`48/64`) | `0.562` (`36/64`, **`-34.4 pts`**) | `0.667` | 1.000 (`64/64`) | `0.745` | `8/16`, **`0/16`** (`16 SyntaxReject`), `15/16`, `13/16` |

The ablation proves two sharp architectural facts:
1. **Engram N-gram sparse memory is heavily load-bearing:** zeroing Engram alone drops `cf_exec_acc` by **`-34.4 pts`** (`0.906 -> 0.562`) and collapses `underspecified` (`HALT_CLARIFY`) syntax from `16/16 -> 0/16`.
2. **`UltraMem v2` PKM residual is near-zero on single-hop lowering** (`zero_engram == zero_all_memory`, consistent with `pkm_max_val_expand_rms = 0.0315` under `abstain_gate: true`), leaving sparse fast-weight capacity available for multi-hop reasoning and unseen schemas in Rung 3b.

## 6. Full Scaling Curve Across the Ladder (`n = 64` Held-Out)

| Rung | Active Params | Lexical Base | `parse_valid` | `cf_exec_acc` | `abstain_f1` | `zero_id_egress` | `composite` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1b | `6.37M` | `0` (scratch) | 0.656 | 0.188 | 0.653 | 0.734 | 0.558 |
| 2a | `6.37M` | `32.8M` | 0.938 | 0.312 | 0.933 | 1.000 | 0.796 |
| 2b | `6.37M` | `98.3M` | 0.922 | 0.469 | 0.915 | 1.000 | 0.823 |
| 2c / 2d | `6.37M` | `98.3M` | 0.969 | 0.734 | 0.968 | 1.000 | 0.918 |
| **3a (`K=1`)** | **`43.23M`** | **`301.47M`** | **1.000** | **0.906** | **1.000** | **1.000** | **0.977** |

## 7. Next Step: Rung 3b (New IR Capabilities on the Proven 43.23M Core)

With Rung 3a clearing **`0.906` `cf_exec_acc`** and **`1.000` parse / abstain / egress** at `K=1` greedy, we can now bump `SUITE_VERSION` and build **Rung 3b** directly on top of the `dm3a-lexical-base-40m-xpu` and `wm3a-lexical-base-15m-xpu` checkpoints:
1. **`UNPARSED_RESIDUAL` / `HALT_RESIDUAL`** conservative input accounting in `crates/klab-ir` + `klab.ir`.
2. **Multi-hop `CALC` chains** (2–4 composed operations across registers).
3. **Zero-shot unseen SQLite schemas** (held-out tables and columns never seen in training).
