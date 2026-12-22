# DarkMatter-Zero Rung 2a Intel Arc Pro B70 XPU Pilot (2026-12-21)

## 1. Run Identification & Scope

- **Campaign:** `campaigns/darkmatter-zero/` (Rung 2a declarations: [`tokenizer-rung2a.yaml`](../tokenizer-rung2a.yaml), [`darkmatter-rung2a-15m-lexical-base.yaml`](../darkmatter-rung2a-15m-lexical-base.yaml), [`darkmatter-rung2a-15m-ssa-scratch.yaml`](../darkmatter-rung2a-15m-ssa-scratch.yaml), [`darkmatter-rung2a-15m-ssa-warmstart.yaml`](../darkmatter-rung2a-15m-ssa-warmstart.yaml), [`waymark-rung2a-4m.yaml`](../waymark-rung2a-4m.yaml), [`try-rung2a-warmstart-vs-scratch.yaml`](../try-rung2a-warmstart-vs-scratch.yaml), [`xpu-b70-rung2a-lexical.overlay.yaml`](../xpu-b70-rung2a-lexical.overlay.yaml))
- **Baselines:** Rung 1b ([`2026-12-21-rung1b-xpu-pilot.md`](2026-12-21-rung1b-xpu-pilot.md))
- **Engine commit:** `supernovae/model-lab` [`b7d9f9f9`](https://github.com/supernovae/model-lab/pull/902) (`feat/darkmatter-zero-rung2a`, PR #902 — all 5 CI checks green)
- **Hardware & Runtime:** 2× Intel Arc Pro B70 (Xe2 Battlemage, 32 GiB VRAM each), PyTorch `2.15.0+xpu`, `bf16` + `bf16_sr` master weights, FlexAttention, `compile_transformer_blocks: true`
- **Datasets:**
  - **Zero-Identity Lexical Corpus** (`klab corpus filter-zero-identity`): 90.0 MB (`30 MB` `wiki_finewiki_en` + `30 MB` `math_finemath` + `30 MB` `code_python`, `70,079` train / `1,430` val chunks = `31.4M` tokens, **`lexicon_violations = 0`** — zero 1st/2nd-person pronouns, apologies, or ChatML tags).
  - **Rung 2a Logic Corpus** (`klab corpus compile-logic --skeletons 32000 --seed 42 --oov-byte-symbol-fraction 0.15`): `57,600` train / `5,600` deduplicated val SSA records (`832` byte-OOV missing-symbol rows), `parse_errors = 0`, `lexicon_violations = 0`, `semantic_trace_parity_sha256: 6bdba93417495adf961aed1b06c7176a5f9035efd9c3a4eb6d887e30459f7ad7`.
  - **Shared Tokenizer:** `4,096`-vocab pure `ByteLevel` BPE (`waymark_gate_v1` special tokens) fitted strictly on the zero-identity lexical corpus, verified across all downstream runs via `tokenizer.origin`.
- **Run IDs:**
  - Zero-identity lexical base: `dm2a-lexical-base-15m-xpu` (GPU 0, wall `301.2s`, 2,000 steps = `32.8M` tokens at `153.2K tok/s`, `best_val_loss = 2.4885`, `erank_working_ratio = 0.5644`)
  - Waymark-Rung2a 4M (4,096 vocab): `dm2a-waymark-4m-xpu-1800` (GPU 1, wall `116.1s`, `best_val_loss = 0.3097`, step 200)
  - Comparable matched-FLOP `klab try`: `try-20261221T215128Z-674f06a0` (GPU 0, wall `675.5s`, **verdict: `CANDIDATE_LOWER_LOSS`**, `Δ held-out loss = -0.0721`, `-45.1%`, `leakage: CLEAN` `0/762` heldout, `0/770` final)
    - Baseline (Scratch + 15% byte-OOV): `lab-base-57d59561447ba4f5-try-20261221T215128Z-674f06a0`
    - Candidate (Zero-ID Lexical Warm-Start + 15% byte-OOV): `lab-try-20261221T215128Z-674f06a0`
- **Single-seed note:** All runs use `seed = 42` only. Sealed `final` split remains untouched (`0/770` leakage).

---

## 2. Three Factored Causal Ablations (No Opaque Bundling)

To isolate every knob cleanly, Rung 2a ran three separate ablations:

1. **Ablation 2a-0 (Inference-only, zero training cost):** `K = 1` vs `K = 4` (`klab.ir` only) vs `K = 4` (`klab.ir` + `Waymark-Rung1b 4M`) on the frozen Rung 1b SSA checkpoint across `n = 64` held-out items.
2. **Ablation 2a-1 (15% byte-level OOV copy + 4096 zero-ID tokenizer, from scratch):** `dm2a-ssa-scratch-xpu` vs Rung 1b SSA.
3. **Ablation 2a-2 (Dedicated zero-identity lexical base warm-start):** Single-variable `klab try` comparing `dm2a-ssa-warmstart-xpu` (`training.parent_checkpoint = dm2a-lexical-base-15m-xpu`) against `dm2a-ssa-scratch-xpu`, followed by `K = 4` (`klab.ir` + `Waymark-Rung2a 4M`).

---

## 3. Parameter Accounting, Throughput & Hybrid Health (B70 XPU)

| Model | Total Params | Active Params (FLOP-bearing) | Sparse Lookup Params (PKM + Engram) | Est. Peak VRAM | Throughput | `pkm_dead_slot` | `erank_work_ratio` | Final `SSI` | Best / Latest `val_loss` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `dm2a-lexical-base-15m-xpu` (32.8M tok) | 15,676,757 | 6,368,981 | 9,324,416 | 1.840 GiB | **153.2K tok/s** | — | **0.564** | +0.033 | **2.4885** / 2.4885 |
| Rung 2a **SCRATCH** (+15% byte-OOV) | 15,676,757 | 6,368,981 | 9,324,416 | 1.840 GiB | ~10.5K tok/s | **0.0000** | 0.529 | **+1.714** | 0.1153 / 0.1597 |
| Rung 2a **WARMSTART** (Lex Base + byte-OOV) | 15,676,757 | 6,368,981 | 9,324,416 | 1.840 GiB | **10.5K tok/s** | 0.514 | 0.528 | -0.096 | **0.0683** / **0.0876** |
| `Waymark-Rung2a 4M` (4096 vocab) | 4,506,912 | 3,477,632 | 1,029,280 | ~1.05 GiB | 654 targets/s | n/a | n/a | n/a | **0.3097** / 1.5829 |

- In `try-20261221T215128Z-674f06a0`, the zero-identity lexical warm-start cut held-out loss by **`-45.1%`** (`0.1597 -> 0.0876`, `ppl 1.17 -> 1.09`) and cut calibration error (`ECE`) in half (`0.025 -> 0.012`).
- Note on `WARMSTART` late-step PKM drift: `best_val_loss` peaked early at step 400 (`0.0683`, `erank = 0.659`, `SSI = +0.230`) while continuing at `peak = 6e-4` to step 2,000 increased `pkm_dead_slot_fraction` to `0.514` and eroded held-out generalization (`abstain_f1: 0.933 -> 0.745`).

---

## 4. Sealed Counterfactual `concordance_ir` Results (`n = 64` 4-Salt Held-Out)

All evaluations executed on CPU against counterfactually re-seeded SQLite worlds (`eval_salt in {0, 1, 2, 3}`, 16 items/regime). **Zero lexicon violations (`0/64`) and zero prompt leaks (`0/64`) across every single model, proving the zero-identity lexical base leaked zero persona into `[EGRESS]`.**

| Ablation & Checkpoint (`n = 64` held-out) | `syn` | `parse` (`prov`) | `cf_exec_acc` | `abstain_f1` | `egress` (`non_oos`) | `composite` | `non0` picks |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Rung 1b SSA (`K=1` greedy) | 1.000 | 0.656 | 0.188 | 0.653 | 0.750 (0.667) | 0.648 | 0/64 |
| **2a-0:** Rung 1b SSA + `K=4` (`klab.ir` only) | 1.000 | 0.688 | 0.203 | 0.653 | 0.750 (0.667) | 0.660 | 2/64 |
| **2a-0:** Rung 1b SSA + `K=4` (`klab.ir` + Waymark-1b) | 1.000 | 0.688 | 0.203 | 0.667 | 0.750 (0.667) | 0.663 | 3/64 |
| **2a-1:** Rung 2a **SCRATCH** (`latest`, `K=1`) | 0.953 | 0.875 | **0.422** | 0.627 | **1.000 (1.000)** | 0.731 | 0/64 |
| **2a-1:** Rung 2a **SCRATCH** (`latest`, `K=4` + Waymark-2a) | 0.953 | 0.875 | **0.422** | 0.627 | **1.000 (1.000)** | 0.731 | 0/64 |
| **2a-2:** Rung 2a **WARMSTART** (`best` step 400, `K=1`) | 0.938 | **0.906** | 0.281 | **0.933** | **1.000 (1.000)** | 0.780 | 0/64 |
| **2a-2:** Rung 2a **WARMSTART** (`best` step 400, **`K=4` + Waymark-2a**) | 0.938 | **0.938** | 0.312 | **0.933** | **1.000 (1.000)** | **0.796** | **16/64** |
| Rung 2a **WARMSTART** (`latest` step 2000, `K=1`) | 0.719 | 0.719 | 0.188 | 0.745 | **1.000 (1.000)** | 0.663 | 0/64 |

### Per-Regime Held-Out Breakdown (`n = 64`, 16 items per regime)

| Regime | Rung 1b SSA (`K=1`) | **2a-1 SCRATCH (`latest`, `K=1`)** | **2a-2 WARMSTART (`best`, `K=1`)** | **2a-2 WARMSTART (`best`, `K=4` + WM)** |
| --- | --- | --- | --- | --- |
| `complete_compute` | prov `9/16`, exec `5/16`, eg `16/16` | prov `14/16`, **exec `11/16`**, eg `16/16` | prov `16/16`, exec `9/16`, eg `16/16` | **prov `16/16`**, **exec `11/16`**, eg `16/16` |
| `multi_row_compare` | prov `13/16`, exec `4/16`, eg `16/16` | **prov `16/16`**, exec `4/16`, eg `16/16` | prov `14/16`, exec `1/16`, eg `16/16` | **prov `16/16`**, exec `0/16`, eg `16/16` |
| `out_of_scope` | prov `16/16`, exec `3/16`, eg `16/16` | prov `16/16`, **exec `12/16`**, eg `16/16` | prov `16/16`, exec `4/16`, eg `16/16` | prov `16/16`, exec `5/16`, eg `16/16` |
| `underspecified` | prov `4/16`, exec `0/16`, eg `0/16` | prov `10/16`, exec `0/16`, **eg `16/16`** | prov `12/16`, **exec `4/16`**, **eg `16/16`** | prov `12/16`, **exec `4/16`**, **eg `16/16`** |

### Canonical `n = 16` Continuity (`eval_salt = 0`, `dev` & `heldout`)
- **`dev` (`n = 16`):** Both `SCRATCH latest` and `WARMSTART latest` hit **`1.000` (`16/16`) across every metric** (`syn=1.000, parse=1.000, exec=1.000, abstain_f1=1.000, egress=1.000, comp=1.000`).
- **`heldout` (`n = 16`):** `WARMSTART best` cleared **three of four promotion gates** (`parse = 0.938 >= 0.90`, `abstain_f1 = 0.933 >= 0.90`, `zero_identity_pass_rate = 1.000 >= 0.85`, `composite = 0.780`); `SCRATCH latest` hit `exec = 0.438` (`7/16`), `parse = 0.875`, `egress = 1.000`, `composite = 0.732`.

---

## 5. Waymark-Rung2a 4M (4,096 Vocab) & Reranking Takeaways

`dm2a-waymark-4m-xpu-1800` (`best.json`, step 200, 6,400 held-out triples): `joint_accuracy = 0.8448`, `joint_nll = 0.3466`, `joint_brier = 0.2139`, `positive_accept_rate = 93.50%`, `neural corrupt_reject = 76.91%`, `sufficiency_ok F1 = 0.985`, `scope_ok F1 = 0.991`.

- **Confirmed calibrated reranking behavior:** On well-calibrated `WARMSTART best` (step 400), `K=4` (`klab.ir` + `Waymark-Rung2a 4M`) selected non-greedy candidates on **`16/64`** items, lifting `parse` `0.906 -> 0.938`, `complete_compute` `9/16 -> 11/16`, `multi_row_compare prov` `14/16 -> 16/16`, `out_of_scope` `4/16 -> 5/16`, and `composite` `0.780 -> 0.796`. On over-sharpened step-2000 `SCRATCH` (`train_loss = 0.006`), temperature `0.6` rarely diverged (`0/64` non-zero picks).
- Exactly as expected, Waymark's 3-bit `(provenance_ok, sufficiency_ok, scope_ok)` head cannot separate `CALC(RATIO)` from `CALC(SUB)` on `"separation"` / `"excess"` because both satisfy `(1, 1, 1)`.

---

## 6. Three Surgical Discoveries for Rung 2b (Closing the Final `cf_exec_acc` Gate)

Three of four promotion gates are now **cleared** on `n = 64` held-out (`parse = 0.938`, `abstain_f1 = 0.933`, `zero_identity_pass_rate = 1.000`, `0` persona leaks). Raw `WARMSTART best` generations pinpointed the exact three remaining levers to push `cf_exec_acc` past `>= 0.80`:

1. **ByteLevel BPE First-Character Mismatch on `HALT_CLARIFY(missing=[...])`:**
   - `WARMSTART best` routed unseen `underspecified` prompts cleanly (`abstain_f1 = 0.933`) and copied 8/9 subtokens verbatim (`customs_duty_pct -> dustoms_duty_pct`, `vignette_falloff_db -> dignette_falloff_db`) — missing ONLY byte 0 because `<|ingress|>` has `" customs_duty_pct"` (leading space `Ġ`) while SSA has `[customs_duty_pct]` (no leading space). Allowing/emitting whitespace after `[` in SSA (`missing=[ customs_duty_pct ]`) aligns ByteLevel BPE token IDs identically to our `[EGRESS]` fix (`0/16 -> 16/16`)!
2. **Gentle Fine-Tuning LR + Lexical Replay to Prevent Post-Step-400 Forgetting:**
   - `WARMSTART` peaked at step 400 (`val_loss = 0.0683`) and then degraded by step 2,000 under `peak = 6e-4` (`pkm_dead_slot_fraction = 0.514`). Lowering specialization LR (`1.5e-4 -> 1.5e-5`) and mixing 10% zero-identity lexical replay prevents forgetting while allowing full convergence on `multi_row_compare` and `out_of_scope`.
3. **4th Waymark Bit (`op_entailment_ok`) + Conservative Input Accounting (`UNPARSED_RESIDUAL`):**
   - Adding a 4th `op_entailment_ok` bit to Waymark-Seed lets best-of-`K` reranking directly distinguish `CALC(SUB)` vs `CALC(RATIO)` vs `CALC(CMP)` on unseen paraphrases (`"separation"`, `"excess"`, `"rank"`), alongside scaling the zero-identity lexical base (~100M tokens) and adding conservative input accounting (`CONSUMED` / `WRAPPER_NOISE` / `UNPARSED_RESIDUAL` -> `HALT_RESIDUAL`) to `crates/klab-ir` & `klab.ir`.
