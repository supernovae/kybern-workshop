# DarkMatter-Zero Rung 1b Intel Arc Pro B70 XPU Pilot (2026-12-21)

## 1. Run Identification & Scope

- **Campaign:** `campaigns/darkmatter-zero/` (Rung 1b variant declarations: [`tokenizer-rung1b.yaml`](../tokenizer-rung1b.yaml), [`darkmatter-rung1b-15m-ssa.yaml`](../darkmatter-rung1b-15m-ssa.yaml), [`darkmatter-rung1b-15m-sexpr.yaml`](../darkmatter-rung1b-15m-sexpr.yaml), [`waymark-rung1b-4m.yaml`](../waymark-rung1b-4m.yaml), [`try-rung1b-sexpr-vs-ssa.yaml`](../try-rung1b-sexpr-vs-ssa.yaml), [`xpu-b70-rung1b.overlay.yaml`](../xpu-b70-rung1b.overlay.yaml))
- **Baselines:** Rung 0 ([`2026-12-21-seed-xpu-pilot.md`](2026-12-21-seed-xpu-pilot.md)), Rung 1 ([`2026-12-21-rung1-xpu-pilot.md`](2026-12-21-rung1-xpu-pilot.md))
- **Engine commit:** `supernovae/model-lab` [`d19fa927`](https://github.com/supernovae/model-lab/pull/900) (`feat/darkmatter-zero-rung1b`, PR #900 — all 5 CI checks passing, building on merged PR #898)
- **Hardware & Runtime:** 2× Intel Arc Pro B70 (Xe2 Battlemage, 32 GiB VRAM each), PyTorch `2.15.0+xpu`, `bf16` + `bf16_sr` master weights, FlexAttention, `compile_transformer_blocks: true`
- **Dataset:** 32,000-skeleton Rung 1b logic corpus (`seed=42`, `train=28,800` / `val=3,200` skeletons -> `57,600` train records, deduplicated validation egress, `parse_errors=0`, `lexicon_violations=0`, `semantic_trace_parity_sha256: 6b64aacd31b74e093c3ef363ba8cb10f2d612936ea7c9f4019b9782658efb056`). Tokenizer: 2,048-vocab pure `ByteLevel` BPE (`waymark_gate_v1`).
- **Run IDs:**
  - Transducer matched-FLOP `klab try`: `try-20261221T205402Z-e9cc6649` (GPU 0, wall `576.3s`)
    - SSA baseline arm: `lab-base-930015bc63be4329-try-20261221T205402Z-e9cc6649` (completed, 2,000 steps w/ WSD cooldown `100 + 1500 + 400`, `peak 6e-4 -> 6e-5`)
    - SExpr candidate arm: `lab-try-20261221T205402Z-e9cc6649` (completed, 2,000 steps w/ identical WSD cooldown)
  - Waymark-Rung1b 4M gate: `dm1b-waymark-4m-xpu-1800` (GPU 1, wall `93.2s`, completed, 1,800 steps)
- **Single-seed note:** All metrics below are `seed=42` only (within-run noise only; multi-seed confirmation belongs to Rung 4). Sealed `final` split remains untouched (`leakage: CLEAN`, `0/762` heldout, `0/770` final).

---

## 2. What Changed From Rung 1 -> Rung 1b

1. **Seeded SHA-256 hash-bucketed `0000..9999` entity keys:** Replaced contiguous `1000..6999` / `7000..8499` splits with `sha256(f"dm0-key:{num:04d}") % 10` (`0..6` train, `7..8` val/heldout, `9` final) under pure `ByteLevel` BPE (preserving `packing.py` / `weight_import.py` invariants). Verified all 100 two-digit pairs `00..99` appear uniformly in both leading and trailing halves (`R7222 -> ['ĠR', '72', '22']`, `R9901 -> ['ĠR', '99', '01']`).
2. **Compositional procedural `HALT_CLARIFY` missing symbols:** Replaced the 48 repeated train missing symbols with 2-to-4 segment procedural snake_case combinations strictly disjoint from schema columns and reserved `validation`/`final` symbols.
3. **Disjoint train metadata-tag augmentation:** Prepended train-only ops tags (`[OPS_TK_xx]`, `[trk-xxxx]`, disjoint from `_LEAK_SENTINELS` and `[val-]/[fin-]`) to train prompts.
4. **Expanded `evaluate_concordance_ir` budgets + WSD 1-sqrt cooldown:** Raised `max_ingress_tokens` (`96 -> 160`) and `max_egress_tokens` (`48 -> 64`); enabled native WSD cooldown (`100` warmup + `1,500` stable + `400` sqrt-decay steps, `peak: 6e-4 -> floor: 6e-5`) and removed `trace_id=` from `format_egress_input` (with per-regime & `non_oos` egress reporting).

---

## 3. Parameter Accounting, Throughput & Hybrid Health (B70 XPU)

| Model | Total Params | Active Params (FLOP-bearing) | Sparse Lookup Params (PKM + Engram) | Est. Peak VRAM | Final Throughput | `pkm_dead_slot` | `erank_work_ratio` | Final `SSI` | Best / Latest `val_loss` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Rung 1 15M + CPLM (SSA) | 15,152,469 | 5,844,693 | 9,324,416 | 1.544 GiB | 8.76K tok/s | 0.0001 | 0.390 | +2.409 | 0.6855 / 0.9263 |
| Rung 1 15M + CPLM (SExpr) | 15,152,469 | 5,844,693 | 9,324,416 | 1.544 GiB | 7.70K tok/s | 0.0001 | 0.250 | -0.732 | 0.5752 / 1.0121 |
| **Rung 1b 15M + CPLM (SSA)** | **15,152,469** | **5,844,693** | **9,324,416** | **1.544 GiB** | **8.57K tok/s** | **0.0000** | **0.300** | **+0.473** | **0.5540 / 0.7943** |
| **Rung 1b 15M + CPLM (SExpr)** | **15,152,469** | **5,844,693** | **9,324,416** | **1.544 GiB** | **8.03K tok/s** | **0.0001** | **0.333** | **+1.248** | **0.5534 / 0.8665** |
| **Waymark-Rung1b 4M** | **3,982,624** | **2,953,344** | **1,029,280** | **0.986 GiB** | **790 targets/s** | n/a | n/a | n/a | **0.3400** / 1.2104 |

- **WSD cooldown resolved SExpr's negative `SSI`** (`-0.732 -> +1.248`, `erank_working_ratio: 0.250 -> 0.333`) and lowered final `val_loss` on both arms (`SSA: 0.9263 -> 0.7943`, `SExpr: 1.0121 -> 0.8665`), with `0.0000` dead PKM slots on SSA (`pkm_abstain_rate = 0.931`).

---

## 4. Transducer Results: Sealed Counterfactual `concordance_ir` (`n=16` & `n=64`)

### Canonical `n = 16` (`eval_salt = 0`, Apples-to-Apples With Rung 0 & Rung 1)

| Arm & Checkpoint | Split | `syntax_valid` | `parse_valid` | `cf_exec_acc` | `abstain_f1` | `egress` (`non_oos`) | `composite` |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Rung 1 SSA (`latest`, step 2000) | `dev` | 0.688 | 0.688 | 0.688 | 1.000 | 1.000 (1.000) | 0.844 |
| Rung 1 SExpr (`latest`, step 2000) | `dev` | 0.938 | 0.938 | 0.875 | 0.933 | 1.000 (1.000) | 0.936 |
| **Rung 1b SSA (`latest`, step 2000)** | **`dev`** | **1.000** | **1.000** | **1.000** | **1.000** | **1.000 (1.000)** | **1.000** |
| Rung 1b SExpr (`latest`, step 2000) | `dev` | 0.938 | 0.750 | 0.750 | 1.000 | 1.000 (1.000) | 0.875 |
| Rung 1 SSA (`latest`, step 2000) | `heldout` | 0.562 | 0.562 | 0.125 | 0.533 | 0.750 (0.667) | 0.493 |
| Rung 1 SExpr (`latest`, step 2000) | `heldout` | 0.438 | 0.125 | 0.062 | 0.000 | 0.750 (0.667) | 0.234 |
| Rung 1b SSA (`best`, step 200) | `heldout` | 0.938 | 0.500 | 0.062 | 0.667 | 0.750 (0.667) | 0.495 |
| **Rung 1b SSA (`latest`, step 2000)** | **`heldout`** | **1.000** | **0.625** | **0.188** | **0.667** | **0.750 (0.667)** | **0.557** |
| Rung 1b SExpr (`best`, step 200) | `heldout` | 0.812 | 0.688 | 0.125 | 0.526 | 0.688 (0.583) | 0.507 |
| Rung 1b SExpr (`latest`, step 2000) | `heldout` | 0.812 | 0.312 | 0.188 | 0.667 | 0.750 (0.667) | 0.479 |

### High-Power 4-Salt Held-Out Diagnostic (`n = 64`, `eval_salt in {0, 1, 2, 3}`, `latest.json`)

| Regime (`n=16` each) | SSA `syn` | SSA `prov` | SSA `exec` | SSA `egress` | SExpr `syn` | SExpr `prov` | SExpr `exec` | SExpr `egress` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `complete_compute` | **16/16** | **9/16** | **5/16** | **16/16** | 9/16 | 4/16 | 4/16 | **16/16** |
| `multi_row_compare` | **16/16** | **13/16** | **4/16** | **16/16** | 12/16 | 0/16 | 0/16 | **16/16** |
| `out_of_scope` | **16/16** | **16/16** | 3/16 | **16/16** | **16/16** | **16/16** | **8/16** | **16/16** |
| `underspecified` | **16/16** | **4/16** | 0/16 | 0/16 | **16/16** | 0/16 | 0/16 | 0/16 |
| **OVERALL (`n=64`)** | **1.000** | **0.656** | **0.188** | **0.750** (`0.667` non-OOS) | 0.828 | 0.312 | 0.188 | **0.750** (`0.667` non-OOS) |

### Decisive IR Format Outcome: Flat SSA Wins
- **SSA** hit **`1.000` (`16/16`) across every metric on `dev`**, **`64/64` (`100.0%`) syntax validity on `heldout`**, **`42/64` (`65.6%`) static provenance** (>2× SExpr's `20/64`), **`13/16` (`81.3%`) multi-row key provenance** (vs SExpr's `0/16`), lower `val_loss` (`0.7943` vs `0.8665`), and low `Degeneration` (`0.051` vs `0.724`).
- Flat SSA is selected as the primary IR wire format going into Rung 2.

---

## 5. Waymark-Rung1b 4M Discriminative Gate Results (6,400 Disjoint Held-Out Triples)

Evaluated `dm1b-waymark-4m-xpu-1800` (`best.json` at step 400, `val_loss=0.3400`) across all **6,400** strictly disjoint Rung 1b held-out triples (`waymark_gate.validation.jsonl`):

| Metric | Rung 0 (`n=800`) | Rung 1 (`n=6,400`) | **Rung 1b (`n=6,400`)** |
| --- | ---: | ---: | ---: |
| `joint_accuracy` | 0.8063 | 0.8197 | **0.8745** |
| `joint_nll` | 0.6869 | 0.8566 | **0.2845** |
| `joint_brier` | 0.3038 | 0.2872 | **0.1755** |
| `provenance_ok` (Acc / F1) | 0.858 / 0.895 | 0.887 / 0.922 | **0.885 / 0.920** |
| `sufficiency_ok` (Acc / F1) | 0.920 / 0.949 | 0.937 / 0.958 | **0.990 / 0.993** |
| `scope_ok` (Acc / F1) | 0.980 / 0.988 | 0.933 / 0.958 | **0.990 / 0.994** |
| **Positive accept rate (hybrid)** | 90.25% | 89.72% | **99.50% (3,184/3,200)** |
| Corrupt reject — static `klab.ir` alone | — | 66.66% | **66.97% (2,143/3,200)** |
| Corrupt reject — neural Waymark alone | 75.50% | 75.09% | **75.47% (2,415/3,200)** |
| **Corrupt reject — HYBRID `klab.ir` + Waymark** | 96.00% | 97.75% | **98.47% (3,151/3,200)** |

### Per-Class Exact Accuracy (`best.json`, step 400, 6,400 Held-Out Triples)

| Class | `(prov, suff, scope)` | **Rung 1b Exact Acc** | Rung 1 Acc | Top Confusion |
| --- | --- | ---: | ---: | --- |
| `A` | `(0, 0, 0)` OOS table + fabricated const + premature CALC | **266/266 (100.0%)** | 88.7% | none |
| `B` | `(0, 0, 1)` Premature exec w/ fabricated key + const | **401/401 (100.0%)** | 100.0% | none |
| `C` | `(0, 1, 0)` Out-of-scope table guess | **268/268 (100.0%)** | 99.6% | none |
| `D` | `(0, 1, 1)` Subtle fabricated key/const (caught 100% by `klab.ir`) | 472/1,208 (39.1%) | 39.9% | `H` (736) |
| `E` | `(1, 0, 0)` False `OUT_OF_SCOPE` refusal on valid query | **341/392 (87.0%)** | 82.0% | `H` (49), `B` (2) |
| `F` | `(1, 0, 1)` Premature exec w/ grounded key on underspecified query | **399/399 (100.0%)** | 100.0% | none |
| `G` | `(1, 1, 0)` `HALT_CLARIFY` emitted on OOS query | **266/266 (100.0%)** | 100.0% | none |
| `H` | `(1, 1, 1)` Valid gold triple | **3,184/3,200 (99.5%)** | 89.7% | `E` (16) |

**Waymark-Rung1b 4M + static `klab.ir` has cleared its gate** (`99.50%` positive acceptance with only `0.50%` false rejects, `98.47%` corruption rejection, `100.0%` on `A/B/C/F/G`, `99.3%` sufficiency F1, `99.4%` scope F1) and is ready for Rung 2 closed-loop best-of-`K` reranking.

---

## 6. Scientific Boundary Isolated in Rung 1b & Rung 2 Roadmap

Inspecting all 16 `heldout` SSA generations proves that **the procedural symbolic machinery is now working**:
- Every held-out entity key copied cleanly (`N5111`, `N9501`, `N8741`, `R1064`, `R7118`, `R0205`, `SKU7050`, `SKU7247`, `SKU5113`, `CAM1054`, `CAM7109`, `CAM2620`), `64/64` held-out outputs were 100% syntactically valid, `48/48` non-underspecified `[EGRESS]` items were 100% exact, and `16/16` `dev` items were 100% exact across every regime.

The remaining held-out gap (`exec = 0.188`, `underspecified egress = 0/16`) comes from **two clean, distinct boundaries** rather than broken symbolic mechanics:

1. **Zero-Pretraining English Lexical Prior (`[INGRESS]` op/OOS classification on unseen words):**
   - A 15M model trained from scratch strictly on 32K synthetic templates has never seen English words like `"separation"`, `"rank"`, `"rescale"`, `"gain"`, `"shuttle bus"`, or `"loan a tripod"`. It emits 100% valid multi-row SSA with exact copied keys (`"N9501"`, `"N8741"`) but picks `RATIO` instead of `SUB`/`CMP`, or classifies `"book a shuttle bus"` as `SOCIAL_OR_OPINION` instead of `EXTERNAL_ACTION`.
   - **Rung 2a Solution:** Warm-start the SSA transducer trunk from a clean **general English/code/math pretrained base** (zero ChatML/persona tokens!) before zero-identity transducer specialization so the trunk brings real lexical synonymy while preserving the strict zero-identity contract.
2. **Single-Byte OOV Subword Copy Training (`[EGRESS]` on `underspecified`):**
   - Although Rung 1b procedural train symbols were compositional (`manifold_trim_kpa`), every segment came from a 24-word pool repeated ~225× each, so BPE merged each segment into a known token. Held-out symbols (`duty_cycle_pct`, `vignette_falloff_db`) split into 10 rare byte-level tokens (`['Ġd', 'u', 'ty', '_', 'c', 'y', 'c', 'le', '_', 'pct']`), causing `CPLMPointerHead` to skip unseen byte tokens (`d_ty_c`, `v_net__db`).
   - **Rung 2a Solution:** Include 15% random-character OOV identifier copy examples (forcing byte-level single-character copying) in `train` so `CPLMPointerHead` generalizes to arbitrary unseen byte sequences in both `[INGRESS]` and `[EGRESS]`.

### Queued on the Rung 2 / Rung 3 Ladder
- **Rung 2a:** Warm-start SSA trunk (general English/code/math prior, zero ChatML) + 15% byte-level OOV identifier copy augmentation + Waymark-Rung1b 4M (`98.47%` hybrid rejection) closed-loop best-of-`K` (`K=4`) candidate IR reranking + larger `n=64`/`128` held-out probe slice (`SUITE_VERSION` bump).
- **Rung 2b / Rung 3:** Multi-step `CALC` chains (2–4 ops) + 6-domain transfer + **conservative input accounting (`CONSUMED` / `WRAPPER_NOISE` / `UNPARSED_RESIDUAL` -> `HALT_RESIDUAL`)** in `crates/klab-ir` and `klab.ir` so unparsed prompt clauses force an explicit halt rather than silent drop.
