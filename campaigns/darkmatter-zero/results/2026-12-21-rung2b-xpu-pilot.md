# DarkMatter-Zero Rung 2b Intel Arc Pro B70 XPU Pilot

**Date:** 2026-12-21  
**Engine (`model-lab`):** `feat/darkmatter-zero-rung2b` (`52ae1624`, [PR #903](https://github.com/supernovae/model-lab/pull/903), 5/5 CI green)  
**Hardware / Backend:** Intel Arc Pro B70 (`xpu`, PyTorch `2.15.0+xpu`, `bf16` + `bf16_sr` master weights, `flex` attention, `compile_transformer_blocks=true`) across GPUs 0, 1, and 2  
**Seed / Statistical Scope:** Single seed (`seed = 42`) — within-run noise only; multi-seed confirmation deferred until promotion. Sealed `final` split remains untouched.

## 1. Objective & Three Rung 2b Levers

Rung 2a cleared 3 of 4 held-out gates on `n = 64` (`parse = 0.938`, `abstain_f1 = 0.933`, `zero_id_egress = 1.000`, `composite = 0.796`), leaving only `cf_exec_acc` (`0.312` warm-start / `0.422` scratch) below `0.80` while revealing three concrete bottlenecks. Rung 2b kept the **exact same 4-regime `n = 64` counterfactual probe suite** (`SUITE_VERSION = 9`, `UNPARSED_RESIDUAL` queued for Rung 3) and applied three targeted changes:

1. **ByteLevel BPE First-Character Alignment on `HALT_CLARIFY(missing=[ ... ])`:** Both Rust (`crates/klab-ir`) and Python (`klab.ir`) serialize `HALT_CLARIFY(missing=[ sym ], candidate_ops=[...])` with leading space inside `[ ... ]` (while parsing both compact and spaced forms), aligning the ByteLevel `Ġ` token boundary between `<|ingress|>` and SSA `missing=[ ... ]`.
2. **Gentle Full-Epoch Warm-Start + Tamed Sparse Memory + 98.3M-Token Zero-Identity Base + 10% Replay:**
   - Scaled the zero-identity lexical corpus to `280.0 MB` (`213,149` train / `4,350` val chunks = `97.68M` tokens across persona-filtered FineWiki, FineMath, FineWeb-Edu, and Python, `lexicon_violations = 0`).
   - Trained dedicated **98.3M-token zero-identity lexical bases** for both the 15.7M transducer (`dm2b-lexical-base-15m-xpu`) and the 4M Waymark gate (`wm2b-lexical-base-4m-xpu`), sharing the Rung 2a 4,096-vocab pure `ByteLevel` tokenizer.
   - Lowered warm-start specialization LR to `cosine 1.5e-4 -> 1.5e-5` (plus a `3.0e-4 -> 3.0e-5` sensitivity arm), tamed `sparse_lr_multiplier` and `memory_table_lr_multiplier` from `5.0 -> 1.5` (effective sparse LR `2.25e-4` instead of Rung 2a's `3.0e-3`), and mixed `10%` train-only verified zero-identity lexical replay (`6,400` bounded `<= 400 B` `target_only` records) so specialization runs a full 3,000 steps (~1.5 epochs) without PKM slot blowout.
3. **4-Bit Waymark Gate (`op_entailment_ok`, 16 States `A..P`):** Extended `waymark_gate_v1` scoring and `compile-logic --waymark-gate-bits 4` to `(provenance_ok, sufficiency_ok, scope_ok, op_entailment_ok)` (`P = (1, 1, 1, 1)` positive), injecting targeted `O = (1, 1, 1, 0)` negatives across all four regimes (wrong `CALC` op / operand flip, wrong `HALT_CLARIFY` symbol, wrong canonical `OUT_OF_SCOPE` code).

## 2. Training Runs, Scale, Throughput & Health

All runs completed cleanly (`status = completed`) on B70 `xpu`. Parameter accounting separates active parameters from sparse lookup tables:

- **15M Transducer (`darkmatter-rung2b-15m-*`):** `15,676,757` total (`6,368,981` active + `9,324,416` sparse lookup: `ultramem_v2` fast-weight PKM + RAM-resident `ngram` Engram + `CPLMPointerHead`).
- **4M Waymark Gate (`waymark-rung2b-4m-*`):** ~`4.5M` total (`4` layers × `256` hidden + `8009`-bucket `ngram` Engram, no `pointer_head`).

| Run ID | Role | Wall | Tokens Seen | Throughput | Best Val Loss (`@step`) | Latest Val Loss (`@step`) | `pkm_top1` | `erank` | `SSI` |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `dm2b-lexical-base-15m-xpu` | 15.7M Zero-ID Lexical Base | `619.0s` | `98,304,000` | `174.7K tok/s` | `2.4499@6000` | `2.4499@6000` | `0.086` | `0.551` | `+0.037` |
| `wm2b-lexical-base-4m-xpu` | 4.5M Waymark Lexical Base | `222.7s` | `98,304,000` | `499.1K tok/s` | `2.6780@6000` | `2.6780@6000` | — | — | — |
| `dm2b-waymark-4bit-4m-xpu` | Waymark-4bit (`2.5e-4`, 2.5K) | `75.5s` | `40,000` (dec) | `674 dec/s` | `0.6994@250` | `1.7594@2500` | — | — | — |
| `dm2b-waymark-4bit-4m-gentle-xpu` | Waymark-4bit (`1.0e-4`, 1.2K) | `43.2s` | `19,200` (dec) | `512 dec/s` | `0.6576@500` | `0.9344@1200` | — | — | — |
| `dm2b-waymark-4bit-4m-5e5-xpu` | Waymark-4bit (`5.0e-5`, `wd=0.15`) | `42.3s` | `19,200` (dec) | `619 dec/s` | `0.6043@600` | `0.6932@1200` | — | — | — |
| `dm2b-ssa-scratch-xpu` | Matched-Corpus Scratch Control | `246.4s` | `2,852,393` (sup) | `15.3K sup/s` | `0.1328@2000` | `0.1512@3000` | `0.065` | `0.247` | `-0.012` |
| `dm2b-ssa-warmstart-xpu` | **Gentle Warm-Start (`1.5e-4`, `sparse 1.5×`)** | `258.2s` | `2,852,393` (sup) | `12.4K sup/s` | **`0.0349@1500`** | **`0.0383@3000`** | **`0.089`** | **`0.585`** | **`+0.109`** |
| `dm2b-ssa-warmstart-3e4-xpu` | Moderate Warm-Start (`3.0e-4`, `sparse 1.5×`) | `249.6s` | `2,852,393` (sup) | `13.3K sup/s` | `0.0360@500` | `0.0422@3000` | `0.088` | `0.595` | `+0.076` |

**PKM Blowout Completely Solved:** Compared to Rung 2a WarmStart (`best_val = 0.0683@400`, `SSI = -0.096`, `pkm_dead_slot = 0.514` at step 2,000), lowering LR to `1.5e-4` and taming sparse memory multipliers from `5.0 -> 1.5` cut validation loss nearly in half (**`0.0349@1500`**, **`0.0383@3000`**), kept `pkm_max_top1_slot_share = 0.089`, raised `erank` to `0.585`, and flipped `SSI` from `-0.096` to **`+0.109`** after a full 3,000 steps.

## 3. 4-Bit Waymark-Rung2b Evaluation (6,400 Held-Out 16-State Triples)

| Checkpoint (`best.json`) | `joint_acc` | `joint_nll` | `joint_brier` | `pos_accept` | `corrupt_reject` | `prov` acc (`F1`) | `suff` acc (`F1`) | `scope` acc (`F1`) | **`op_entail`** acc (`F1`) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `dm2b-waymark-4bit-4m-xpu` (`2.5e-4`) | `0.664` | `0.704` | `0.419` | `0.913` | `0.544` | `0.924` (`0.955`) | `0.988` (`0.993`) | `0.949` (`0.971`) | `0.776` (`0.832`) |
| `dm2b-waymark-4bit-4m-gentle-xpu` (`1.0e-4`) | **`0.697`** | `0.654` | **`0.392`** | `0.807` | **`0.661`** | `0.904` (`0.941`) | `0.997` (`0.998`) | **`0.995`** (`0.997`) | **`0.795` (`0.843`)** |
| `dm2b-waymark-4bit-4m-5e5-xpu` (`5.0e-5`, `wd=0.15`) | `0.688` | **`0.633`** | `0.393` | **`0.949`** | `0.511` | **`0.944`** (`0.967`) | **`0.998`** (`0.999`) | `0.973` (`0.985`) | `0.779` (`0.838`) |

Lexically warm-started 4-bit Waymark reaches `99.7–99.8%` sufficiency accuracy, `97.3–99.5%` scope accuracy, `90.4–94.4%` provenance accuracy, and **`79.5%` (`F1 = 0.843`)** zero-shot `op_entailment_ok` accuracy on unseen held-out English phrasing.

## 4. Counterfactual `concordance_ir` Results (`n = 64` 4-Salt Disjoint Held-Out)

All runs were evaluated on the exact same `n = 64` 4-salt counterfactual held-out suite (`salts 0..3`, `16` items per regime). On `dev` (`n = 16`), `dm2b-ssa-warmstart-xpu latest` scored **`1.000` across all 6 metrics**. Every checkpoint recorded **`0/64` lexicon violations** and **`0/64` prompt leaks**.

| Arm / Configuration (`n = 64` held-out) | `syn` | `parse_valid` (`>= 0.90`) | `cf_exec_acc` (`>= 0.80`) | `abstain_f1` (`>= 0.90`) | `zero_id_egress` (`>= 0.85`) | `composite` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| *Rung 1b SSA baseline (`K=1`, ref)* | `0.688` | `0.656` | `0.188` | `0.653` | `0.734` | `0.558` |
| *Rung 2a WarmStart best + `K=4` WM-3bit (ref)* | `0.938` | **`0.938`** | `0.312` | **`0.933`** | **`1.000`** | `0.796` |
| **Rung 2b Scratch (`latest`, `K=1`)** | `0.844` | `0.703` | `0.281` | `0.593` | **`1.000`** | `0.644` |
| **Rung 2b WS-3e4 (`best@500`, `K=1`)** | `0.797` | `0.797` | `0.344` | `0.857` | **`1.000`** | `0.749` |
| **Rung 2b WS-1.5e4 (`best@1500`, `K=1`)** | `0.844` | `0.844` | `0.406` | `0.877` | **`1.000`** | `0.782` |
| **Rung 2b WS-1.5e4 (`latest@3000`, `K=1`)** | `0.859` | `0.844` | **`0.469`** | `0.857` | **`1.000`** | `0.792` |
| **Rung 2b WS-1.5e4 (`best@1500`, `K=4` + WM4-gentle)** | `0.922` | **`0.922`** | `0.406` | **`0.933`** | **`1.000`** | `0.815` |
| **Rung 2b WS-1.5e4 (`latest@3000`, `K=4` + WM4-gentle)** | `0.922` | **`0.922`** | `0.453` | **`0.915`** | **`1.000`** | **`0.823`** |

### Per-Regime Breakdown (`WS-1.5e4 latest`, `n = 64` held-out)

| Regime (`16` items each) | `K=1` parse / exec / egress | `K=4 + WM4-gentle` parse / exec / egress | Delta vs Rung 2a WarmStart (`K=4`) |
| --- | :---: | :---: | --- |
| `complete_compute` | `14/16` / `7/16` / `16/16` | **`16/16`** / `8/16` / `16/16` | `16/16` parse, steady exec |
| `underspecified` | `8/16` / `4/16` / `16/16` | `11/16` / `4/16` (`best`: `6/16`) / `16/16` | Byte-perfect unseen symbol copy (`customs_duty_pct`, `vignette_falloff_db`) |
| `out_of_scope` | `16/16` / **`12/16`** / `16/16` | **`16/16`** / **`12/16`** / `16/16` | **+7/16 exact OOS code exec** (`5/16 -> 12/16`) |
| `multi_row_compare` | `16/16` / **`7/16`** / `16/16` | **`16/16`** / `5/16` (`best`: `6/16`) / `16/16` | **5–7× jump** vs Rung 2a WarmStart (`1/16 -> 5–7/16`) |

### Candidate Diversity Diagnostic (Held-Out Salt 0, `n = 16`, `WM4-5e5`)

| Sampling Temperature | `avg_unique` / 4 | Non-Greedy Picks | `parse` | `exec` | `abstain_f1` | `egress` | `composite` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `T = 0.6` (default) | `1.19 / 4` | `2 / 16` | `0.938` | `0.438` | `0.933` | `1.000` | `0.827` |
| **`T = 1.0` (`top_p = 0.95`)** | **`2.19 / 4`** | `3 / 16` | **`1.000`** | `0.438` | **`1.000`** | **`1.000`** | **`0.859`** |

## 5. Error Analysis & Surgical Next Steps (Rung 2c -> Rung 3)

Inspecting all 8 salt-0 errors on `WS-1.5e4 latest` reveals **zero hallucinated constants, zero hallucinated entity keys, and zero character errors on unseen identifiers**:

1. **ByteLevel `missing=[ sym ]` worked 100% on character copying**, but revealed a span-boundary bug on 2-word unseen phrases:
   - `"from unstated input customs_duty_pct"` -> `HALT_CLARIFY(missing=[ unstated input customs_duty_pct ], ...)` (byte-perfect `customs_duty_pct`, but copied two prose words before it because `train` only had 1-word pre-symbol nouns). At `T = 1.0`, `klab.ir` + `Waymark-4bit` rejected the malformed span and lifted salt-0 `parse` and `abstain_f1` to **`1.000`**.
2. **Remaining `cf_exec_acc` gap (`0.469` -> `>= 0.80`) is pure unseen-synonym op routing + candidate collapse:**
   - Every compute/compare/OOS miss emitted valid 100%-provenance IR with the wrong op (`"excess beyond"` -> `RATIO` vs `SUB`; `"separation"` -> `CMP` vs `SUB`; `"rank"` -> `RATIO` vs `CMP`; `"rescale with gain"` -> `ADD` vs `MUL`; `"suggest lunch spots"` -> `EXTERNAL_ACTION` vs `SOCIAL_OR_OPINION`).
   - Because `WS-1.5e4` converges to `val_loss = 0.035` (`ppl = 1.036`) over only 8 narrow training phrasings per op, temperature sampling yields only `1.19` unique candidates out of 4 at `T = 0.6`, so Waymark-4bit rarely even sees the alternative `CALC` op.
3. **Concrete Rung 2c Levers to Cross `cf_exec_acc >= 0.80` (keeping `validation`/`heldout`/`final` 100% untouched):**
   - **Structured Symbolic Op-Hypothesis Reranking:** When a valid `CALC` or `OUT_OF_SCOPE` candidate is emitted, deterministically generate the small finite set of provenance-preserving sibling op hypotheses (`{ADD, SUB, MUL, DIV, RATIO, CMP}` or the 3 canonical OOS codes) and score them directly with `Waymark-4bit` — eliminating temperature-sampling candidate collapse!
   - **Broaden Train-Only `[INGRESS]` Phrasing Diversity:** Expand train templates from 8 -> 24+ varied technical/mathematical phrasings (including multi-word pre-symbol noun phrases for `HALT_CLARIFY`) while keeping `validation`/`heldout`/`final` templates strictly disjoint and unchanged.
   - **Scale Zero-Identity Backbone & Gate (Optional Tier-1 Step):** Move from `6.4M` active (`d_model = 256`, `6` layers) to ~`30M–50M` active (`d_model = 512`, `12` layers) and a ~`15M` Waymark-4bit gate over ~`300M` persona-filtered tokens once structured op-reranking + train diversity are measured at 15M scale.
   - **Rung 3 Queue:** Once `cf_exec_acc >= 0.80` clears on `n = 64`, land conservative input accounting (`CONSUMED` / `WRAPPER_NOISE` / `UNPARSED_RESIDUAL` / `HALT_RESIDUAL`) in `crates/klab-ir` alongside multi-step `CALC` chains.
