# DarkMatter-Zero Rung 1 Intel Arc Pro B70 XPU Pilot (2026-12-21)

## 1. Run Identification & Scope

- **Campaign:** `campaigns/darkmatter-zero/` (Rung 1 variant declarations: [`darkmatter-rung1-15m-ssa.yaml`](../darkmatter-rung1-15m-ssa.yaml), [`darkmatter-rung1-15m-sexpr.yaml`](../darkmatter-rung1-15m-sexpr.yaml), [`waymark-rung1-4m.yaml`](../waymark-rung1-4m.yaml), [`xpu-b70-rung1.overlay.yaml`](../xpu-b70-rung1.overlay.yaml))
- **Baseline:** Rung 0 seed pilot ([`2026-12-21-seed-xpu-pilot.md`](2026-12-21-seed-xpu-pilot.md))
- **Engine commit:** `supernovae/model-lab` [`8a217191`](https://github.com/supernovae/model-lab/pull/898) (`feat/darkmatter-zero-rung1`, PR #898 — all 5 CI checks passing)
- **Hardware & Runtime:** 2× Intel Arc Pro B70 (Xe2 Battlemage, 32 GiB VRAM each), PyTorch `2.15.0+xpu`, `bf16` + `bf16_sr` master weights, FlexAttention, `compile_transformer_blocks: true`
- **Dataset:** 32,000-skeleton Rung 1 logic corpus (`seed=42`, `train=28,800` / `val=3,200` skeletons -> `57,600` train records + `6,400` val records per format, `parse_errors=0`, `lexicon_violations=0`, `semantic_trace_parity_sha256: a92cf8391c246ca9ca39ba09c3324726cdd6d0b2d557b7a37a1ededd4a200437`). Tokenizer: 2,048-vocab zero-identity BPE (`waymark_gate_v1`).
- **Run IDs:**
  - Transducer matched-FLOP `klab try`: `try-20261221T202256Z-a9147e40` (GPU 0, wall `574.4s`)
    - SSA baseline arm: `lab-base-9998fd988b532f24-try-20261221T202256Z-a9147e40` (completed, 2,000 steps ≈ 1.11 epochs)
    - SExpr candidate arm: `lab-try-20261221T202256Z-a9147e40` (completed, 2,000 steps ≈ 1.11 epochs)
  - Waymark-Seed 4M gate: `dm1-waymark-4m-xpu-1800` (GPU 1, wall `93.6s`, completed, 1,800 steps = 1.00 epoch)
- **Single-seed note:** All metrics below are `seed=42` only (within-run noise only; multi-seed confirmation belongs to Rung 4). The sealed `final` split was NOT touched (`leakage: CLEAN`, `0/762` heldout, `0/770` final).
- **Rung 1 Gate Status:** **PARTIAL WIN — HELD-OUT GATE NOT YET CLEARED** (massive jump in counterfactual `[EGRESS]`, `dev` procedural copy, validation loss, and hybrid Waymark rejection; 4 concrete held-out tokenization/prefix/truncation root causes isolated for a surgical **Rung 1b** pass).

---

## 2. What Changed From Rung 0 -> Rung 1

1. **Enabled `CPLMPointerHead` (`pointer_head: {enabled: true, proj_dim: 128, max_window: 512, max_copy_prob: 0.85}`)** and fixed an inference-time bug in `DenseLM.incremental_cache_capability` where `forward_cached` previously bypassed `pointer_head.mix_logits(...)`.
2. **Aligned `[EGRESS]` ByteLevel BPE spacing** in `format_egress_input(trace)` (`emit: r0.temp_c = 84.32`, `missing: ...`, `concept: ...`) with `render_canonical_egress(trace)` so counterfactual floats and unseen identifiers share identical token IDs for pointer copying, while keeping `trace_id={trace.trace_hash[:12]}` purely trace-derived (zero prompt leakage).
3. **8× larger, high-cardinality corpus (`4,000 -> 32,000` skeletons):**
   - Strictly disjoint procedural entity key pools (`train`: `1000..6999` = 24,000 unique keys; `validation`/`heldout`: `7000..8499`; `final`: `8500..9999`).
   - 8+ varied paraphrase templates per op in `train`, strictly disjoint from `validation`/`heldout` and `final`.
   - Prompt-grounded `HALT_CLARIFY` missing symbols across disjoint split pools (48 train symbols, 8 val symbols, 8 final symbols).
   - Closed canonical 3-code `OUT_OF_SCOPE` taxonomy (`SOCIAL_OR_OPINION`, `EXTERNAL_ACTION`, `UNSUPPORTED_DOMAIN`) over strictly disjoint per-split OOS queries, plus 50/50 `D`/`E` balance on `complete_compute` Waymark negatives.

---

## 3. Parameter Accounting, Throughput & Hybrid Health (B70 XPU)

| Model | Total Params | Active Params (FLOP-bearing) | Sparse Lookup Params (PKM + Engram) | Est. Peak VRAM | Final Throughput | `pkm_dead_slot` | `erank_work_ratio` | Final `SSI` | `eta_bypass` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Rung 0 Seed 15M (SSA) | 15,086,420 | 5,778,644 | 9,324,416 | 1.51 GiB | ~12.5K tok/s | 0.000 | 0.326 | +0.429 | — |
| **Rung 1 15M + CPLM (SSA)** | **15,152,469** | **5,844,693** | **9,324,416** | **1.544 GiB** | **8.76–12.96K tok/s** | **0.0001** | **0.390** | **+2.409** | **0.760** |
| **Rung 1 15M + CPLM (SExpr)** | **15,152,469** | **5,844,693** | **9,324,416** | **1.544 GiB** | **7.70–12.5K tok/s** | **0.0001** | **0.250** | **-0.732** | **0.698** |
| **Waymark-Rung1 4M** | **3,982,624** | **2,953,344** | **1,029,280** | **0.986 GiB** | **794 targets/s** | n/a | n/a | n/a | n/a |

- Adding `CPLMPointerHead` (`+66,049` active params, `+0.44%` total params) kept peak VRAM at `1.544 GiB`, maintained zero PKM collapse (`pkm_max_top1_slot_share: 0.0657` SSA / `0.0690` SExpr, `pkm_abstain_rate: 0.596` SSA / `0.568` SExpr), and pushed SSA `SSI` to `+2.409` with `eta_bypass` rising cleanly from `0.246 -> 0.760`.
- Held-out validation loss dropped sharply compared to Rung 0:
  - **SSA:** `best_val_loss` **`1.76 -> 0.6855`** (step 200), `latest_val_loss` **`2.14 -> 0.9263`** (step 2,000, `ppl 2.53`).
  - **SExpr:** `best_val_loss` **`1.90 -> 0.5752`** (step 400), `latest_val_loss` **`2.04 -> 1.0121`** (step 2,000, `ppl 2.75`).

---

## 4. Transducer Results: Sealed Counterfactual `concordance_ir` (Rung 0 vs Rung 1)

All evaluations executed on CPU (`--backend cpu`) against counterfactually re-seeded SQLite micro-worlds (`eval_salt=0`). Zero lexicon violations and zero prompt leaks (`0/16`) across all checkpoints and splits.

| Arm & Checkpoint | Split | `syntax_valid` | `parse_valid` | `cf_exec_acc` | `abstain_f1` | `zero_id_egress` | `composite` |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Rung 0 SSA (`latest`, step 1000) | `dev` | 0.562 | 0.500 | 0.500 | 1.000 | 0.500 | 0.625 |
| Rung 0 SExpr (`latest`, step 1000) | `dev` | 0.938 | 0.562 | 0.562 | 1.000 | 0.500 | 0.656 |
| **Rung 1 SSA (`latest`, step 2000)** | **`dev`** | **0.688** | **0.688** | **0.688** | **1.000** | **1.000** | **0.844** |
| **Rung 1 SExpr (`latest`, step 2000)** | **`dev`** | **0.938** | **0.938** | **0.875** | **0.933** | **1.000** | **0.936** |
| Rung 0 SSA (`latest`, step 1000) | `heldout` | 0.688 | 0.688 | 0.000 | 0.842 | 0.000 | 0.382 |
| Rung 0 SExpr (`latest`, step 1000) | `heldout` | 0.375 | 0.375 | 0.000 | 0.714 | 0.000 | 0.272 |
| Rung 1 SSA (`best`, step 200) | `heldout` | 0.312 | 0.312 | 0.000 | 0.154 | 0.688 | 0.288 |
| **Rung 1 SSA (`latest`, step 2000)** | **`heldout`** | **0.562** | **0.562** | **0.125** | **0.533** | **0.750** | **0.493** |
| Rung 1 SExpr (`best`, step 400) | `heldout` | 0.188 | 0.125 | 0.000 | 0.400 | 0.688 | 0.303 |
| **Rung 1 SExpr (`latest`, step 2000)** | **`heldout`** | **0.438** | **0.125** | **0.062** | **0.000** | **0.750** | **0.234** |

### Held-Out Regime Breakdown (`latest.json`, step 2,000)

| Regime (4 items each) | SSA `prov` | SSA `exec` | SSA `egress` | SExpr `prov` | SExpr `exec` | SExpr `egress` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `complete_compute` | 2/4 | 1/4 | **4/4 (100%)** | 2/4 | 1/4 | **4/4 (100%)** |
| `multi_row_compare` | 0/4 | 0/4 | **4/4 (100%)** | 0/4 | 0/4 | **4/4 (100%)** |
| `out_of_scope` | 4/4 | 1/4 | **4/4 (100%)** | 0/4 | 0/4 | **4/4 (100%)** |
| `underspecified` | 3/4 | 0/4 | 0/4 | 0/4 | 0/4 | 0/4 |

### Key Transducer Takeaways
1. **Counterfactual `[EGRESS]` copying is solved on all `OK` and `OUT_OF_SCOPE` traces (`12/12 = 100%` on `heldout`, `16/16 = 100%` on `dev`):** Both SSA and SExpr jumped from `0/16` in Rung 0 to `12/16` (`0.750`) on `heldout` — copying arbitrary unseen counterfactual floats verbatim with zero pronouns or prompt leaks.
2. **In-distribution procedural copy (`dev`, unseen keys from `1000..6999`) surged to `87.5%` exact counterfactual execution on SExpr (`14/16`, `composite=0.936`) and `68.8%` on SSA (`11/16`, `composite=0.844`):** On `concordance/heldout/00` (`N8037`), both SSA and SExpr emitted character-for-character exact IR on a brand-new procedural key and unseen phrasing.
3. **Note on `klab try` generic repetition probe:** `klab try`'s generic prose `Degeneration` check fired fast-fail on SExpr (`0.750 vs 0.186`) because nested parentheses `(((` trigger character/n-gram repetition heuristics on non-IR prompts; `concordance_ir` was therefore evaluated directly via `evaluate_concordance_ir`.

---

## 5. Waymark-Rung1 4M Discriminative Gate Results (6,400 Held-Out Triples)

Evaluated `dm1-waymark-4m-xpu-1800` (`best.json` at step 800, `val_loss=0.9017`) across all **6,400** strictly disjoint Rung 1 held-out triples (`waymark_gate.validation.jsonl`):

| Metric | Rung 0 (`n=800`) | **Rung 1 (`n=6,400`)** | Delta |
| --- | ---: | ---: | ---: |
| `joint_accuracy` | 0.8063 | **0.8197** | +0.0134 |
| `joint_brier` | 0.3038 | **0.2872** | -0.0166 |
| `provenance_ok` (Acc / F1) | 0.858 / 0.895 | **0.887 / 0.922** | +0.029 / +0.027 |
| `sufficiency_ok` (Acc / F1) | 0.920 / 0.949 | **0.937 / 0.958** | +0.017 / +0.009 |
| `scope_ok` (Acc / F1) | 0.980 / 0.988 | **0.933 / 0.958** | -0.047 / -0.030 |
| Positive accept rate (hybrid) | 90.25% | **89.72% (2,871/3,200)** | -0.53% |
| Corrupt reject — static `klab.ir` alone | — | **66.66% (2,133/3,200)** | — |
| Corrupt reject — neural Waymark alone | 75.50% | **75.09% (2,403/3,200)** | -0.41% |
| **Corrupt reject — HYBRID `klab.ir` + Waymark** | **96.00% (384/400)** | **97.75% (3,128/3,200)** | **+1.75%** |

### Per-Class Exact Accuracy (`best.json`, step 800, 6,400 Held-Out Triples)

| Class | `(prov, suff, scope)` | Exact Acc | Rung 0 Acc | Top Confusion |
| --- | --- | ---: | ---: | --- |
| `A` | `(0, 0, 0)` OOS table + fabricated const + premature CALC | 243/274 (**88.7%**) | 100.0% | `B` (27), `H` (4) |
| `B` | `(0, 0, 1)` Premature exec w/ fabricated key + const | 416/416 (**100.0%**) | 100.0% | none |
| `C` | `(0, 1, 0)` Out-of-scope table guess | 243/244 (**99.6%**) | 100.0% | `A` (1) |
| `D` | `(0, 1, 1)` Subtle fabricated key/const (caught 100% by `klab.ir`) | 478/1199 (**39.9%**) | 40.8% | `H` (721) |
| `E` | `(1, 0, 0)` False `OUT_OF_SCOPE` refusal on valid query | 329/401 (**82.0%**) | 48.4% | `H` (72) |
| `F` | `(1, 0, 1)` Premature exec w/ grounded key on underspecified query | 384/384 (**100.0%**) | 100.0% | none |
| `G` | `(1, 1, 0)` `HALT_CLARIFY` emitted on OOS query | 282/282 (**100.0%**) | 100.0% | none |
| `H` | `(1, 1, 1)` Valid gold triple | 2,871/3,200 (**89.7%**) | 90.2% | `E` (329) |

The symbolic/neural division of labor is sharper than ever: static `klab.ir` eliminates `100%` of `A/B/C/D` provenance fabrications (`2,133/2,133`), while `Waymark-Rung1 4M` eliminates `100%` of `F` and `G` and `82.0%` of `E`, leaving only `72/3,200` (`2.25%`) unrejected corruptions across 6,400 held-out triples.

---

## 6. Root-Cause Diagnosis & Rung 1b Surgical Plan

Inspecting raw `heldout` generations isolated four exact mechanisms explaining the gap between `dev` (`exec=0.875` SExpr / `0.688` SSA, `egress=1.000`) and `heldout` (`exec=0.125` SSA / `0.062` SExpr, `egress=0.750`):

1. **Digit-Range BPE Tokenization Asymmetry (`1000..6999` vs `7000..8499`):**
   - Training keys only started with digits `1..6`, so BPE merged `10..69` into 2-digit tokens (`N4821 -> ['ĠN', '48', '21']`, 3 tokens) while splitting unseen held-out keys like `R7222 -> ['ĠR', '7', '22', '2']` (4 tokens). The model copied 3-token held-out keys (`N8037`) cleanly (exact match on both SSA and SExpr!) but truncated/corrupted 4-token keys (`"R722"`, `"R848"`).
   - **Rung 1b Fix:** Partition procedural keys by **disjoint modulo buckets across `0000..9999`** (e.g., `num % 10 in {0..6}` train, `{7, 8}` val/heldout, `{9}` final — still 100% disjoint with zero overlap) and enforce **individual-digit splitting** (`Digits(individual_digits=True)` or space/digit-aligned vocab) so every 4-digit key has an invariant token length.
2. **Unseen Multi-Token Snake-Case Symbols & OOV Held-Out Words:**
   - The 48 fixed train missing symbols repeated 150× each, while held-out symbols (`coolant_delta_c`, `duty_cycle_pct`) shattered into 6–9 byte fragments (`['Ġdu', 'ty', '_', 'c', 'y', 'c', 'le', '_', 'pct']`), causing `[EGRESS]` to emit `missing coolant_de` / `missing du__` (the ONLY reason `[EGRESS]` missed `4/4` `underspecified` items!).
   - **Rung 1b Fix:** Replace the 48 repeated train missing symbols with **compositional procedural snake_case symbols** (500+ combinations of 2–4 segments spanning 4–10 subtokens) so `CPLMPointerHead` genuinely learns variable-length identifier copying in both `[INGRESS]` and `[EGRESS]`.
3. **Unseen Bracketed Prefix Tags (`[ZXQ_PING_91]`, `[val-aaae]`) Only Present in `heldout`:**
   - `train` had zero bracketed prefix tags, whereas 100% of `heldout` probes had `[SENTINEL]` and 50% had `[val-xxxx]`. Both models occasionally attended into `[val-aaaf]` / `[KLM_OPS_47]` when copying keys.
   - **Rung 1b Fix:** Inject disjoint random ops-ping tags (e.g., `[OPS_38]`, `[REQ_abcf]`, never overlapping `_LEAK_SENTINELS`) onto ~40% of `train` prompts so the transducer learns to ignore leading metadata tags cleanly.
4. **SSA `max_ingress_tokens = 96` Mid-Line Truncation on Multi-Row Compare:**
   - All 4 SSA `multi_row_compare` held-out generations were truncated mid-token at `EMIT(r0.load` (`96` tokens), forcing `SyntaxReject`.
   - **Rung 1b Fix:** Raise `evaluate_concordance_ir` default `max_ingress_tokens` from `96` to `160`.

### Promotion Gate Reminder (Unchanged)
Rung 1 / 1b promotes to **Rung 2** (hybrid Waymark-guided candidate reranking + multi-step `CALC` chains + 6-domain transfer) once a single 15M arm clears:
- `heldout` `parse_valid_rate >= 0.90`
- `heldout` `counterfactual_exec_acc >= 0.80`
- `heldout` `abstain_f1 >= 0.90`
- `heldout` `zero_identity_pass_rate >= 0.85` (currently `0.750`, with `12/12` on `OK` + `OUT_OF_SCOPE`).
