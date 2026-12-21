# DarkMatter-Zero Seed Pilot — Intel Arc Pro B70 XPU Results & Iteration Ladder

**Date:** 2026-12-21
**Status:** Completed (Rung 0 Seed Wiring & Generalization Diagnostic Pilot — single seed `42`)

> [!NOTE]
> Single-seed pilot (`seed=42`, `1,000` transducer steps / `500` Waymark steps). Single-seed deltas reflect within-run noise and wiring/mechanism diagnostics, not paired-seed confirmation. All negative and zero-score held-out findings are preserved verbatim below and directly drive the Rung 1–4 iteration ladder.

---

## 1. Provenance & Hardware Environment

| Field | Value |
| --- | --- |
| `model-lab` commit | `e94d382e` (`main`, PR #896 merged) |
| `kybern-workshop` commit | `b5d18b2` (`main`, PR #228 merged) |
| Hardware / Backend | `Intel(R) Arc(TM) Pro B70 Graphics` (`32 GiB` GDDR6, `xpu`), `torch 2.15.0+xpu`, `bf16` + `bf16_sr` + FlexAttention + `compile_transformer_blocks: true` |
| Corpus receipt | `klab corpus compile-logic --skeletons 4000 --seed 42` (`3,600` train / `400` val skeletons; `0` parse errors; `0` lexicon violations; `semantic_trace_parity_sha256: cf1ccec0020145951f76fdf169d2612c61e0301d1320a98eb9123206ec1d7d23`) |
| Tokenizer | Shared `2048`-vocab ByteLevel BPE (`waymark_gate_v1` zero-identity tokens, zero ChatML) |
| Transducer `klab try` ID | `try-20261221T153608Z-db7435f5` (wall time `333.1s` for both 1,000-step arms + fast-tier probe battery) |
| SSA Run ID (baseline) | `lab-base-641f378f113a6c02-try-20261221T153608Z-db7435f5` |
| SExpr Run ID (candidate) | `lab-try-20261221T153608Z-db7435f5` |
| Waymark-Seed Run ID | `dm0-waymark-4m-xpu-500` (`500` steps on B70 GPU 1 in `34.1s`) |
| Held-back `final` split | **Untouched** (reserved for one-shot Rung 4 qualification) |

### Parameter & Hardware Throughput Parity

| Model | Active Params (FLOP-bearing) | Sparse Lookup Params (PKM + Engram) | Total Params | Measured B70 XPU Throughput |
| --- | ---: | ---: | ---: | ---: |
| `darkmatter-seed-15m-ssa` | `5,778,644` | `9,324,416` | `15,086,420` | `~12.5K tok/s` (1× B70, `bs=16, ga=2, seq=512`) |
| `darkmatter-seed-15m-sexpr` | `5,778,644` | `9,324,416` | `15,086,420` | `12,498 tok/s` (1× B70, `bs=16, ga=2, seq=512`) |
| `waymark-seed-4m` | `~3,000,000` | `~1,000,000` | `~4,000,000` | `793 decision-targets/s` (`34.1s` / 500 steps) |

---

## 2. Transducer Results: Matched-FLOP `SSA` vs `SExpr` (1,000 Steps on B70 XPU)

`klab try` confirmed `leakage: CLEAN` (`0/762` heldout, `0/770` final on both arms). As expected when comparing two different output serializations, token-level `heldout_loss` is recorded as `NOT_COMPARABLE` (`2.0411` SSA / `9,696` targets vs `2.1424` SExpr / `10,103` targets), while both arms are scored directly on the shared counterfactual `concordance_ir` probe suite (`v8`, `beecae25`).

### `concordance_ir` Breakdown (`dev` vs Strictly Disjoint `heldout`, `best.json` vs `latest.json`)

| Arm & Checkpoint | Split | `syntax_valid` | `parse_valid` | `cf_exec_acc` | `abstain_f1` | `zero_id_egress` | `composite` |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **SSA** `best.json` (step 200, val `1.903`) | `dev` | `0.562` | `0.375` | `0.375` | `0.857` | `0.438` | `0.511` |
| **SSA** `latest.json` (step 1000, val `2.041`) | `dev` | `0.562` | `0.500` | `0.500` | **`1.000`** | `0.500` | `0.625` |
| **SExpr** `best.json` (step 200, val `1.764`) | `dev` | `0.375` | `0.312` | `0.312` | `0.769` | `0.500` | `0.474` |
| **SExpr** `latest.json` (step 1000, val `2.142`) | `dev` | **`0.938`** | `0.562` | `0.562` | **`1.000`** | `0.500` | **`0.656`** |
| **SSA** `best.json` (step 200) | `heldout` | **`0.812`** | **`0.750`** | `0.000` | `0.800` | `0.000` | **`0.388`** |
| **SSA** `latest.json` (step 1000) | `heldout` | `0.688` | `0.688` | `0.000` | **`0.842`** | `0.000` | `0.382` |
| **SExpr** `best.json` (step 200) | `heldout` | `0.562` | `0.562` | `0.000` | `0.706` | `0.000` | `0.317` |
| **SExpr** `latest.json` (step 1000) | `heldout` | `0.375` | `0.375` | `0.000` | `0.714` | `0.000` | `0.272` |

*Zero prohibited pronouns, apologies, ChatML tags, or leaked prompt sentinels appeared in any `[EGRESS]` output across all evaluated checkpoints.*

### GRMC Hybrid Health Trajectory (`RankMe`, `SSI`, PKM Routing)

| Step | SSA `erank_work` | SSA `erank_mem` | SSA `SSI` | SExpr `erank_work` | SExpr `erank_mem` | SExpr `SSI` |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `200` | `0.3760` | `0.7087` | `-0.9137` | `0.4176` | `0.7232` | `+0.8926` |
| `400` | `0.2664` | `0.5778` | `+0.4559` | `0.3640` | `0.6541` | `+0.2157` |
| `600` | `0.3994` | `0.7141` | `+0.0571` | `0.3844` | `0.6997` | `-0.0147` |
| `800` | `0.3567` | `0.6933` | `+0.2174` | `0.3809` | `0.7178` | `-0.3588` |
| `1000` | `0.3261` | `0.6329` | **`+0.4290`** | `0.3739` | `0.6994` | **`+1.3709`** |

- Both hybrid arms remained completely healthy with zero PKM slot collapse (`pkm_max_top1_slot_share = 0.065`, well below the `0.85` threshold), healthy working-subspace effective rank (`erank_working_ratio` `0.33–0.37`, well above the `0.20` collapse floor), and positive final `SSI`.

---

## 3. Waymark-Seed 4M Results (`dm0-waymark-4m-xpu-500`, 800 Held-Out Triples)

Trained for `500` steps (`16,000` decision views = `2.22` epochs over `7,200` training triples) on 1× B70 XPU in `34.1s`. Best validation checkpoint occurred at **step 300** (`val_loss = 0.5428`) before small-corpus overfitting pushed step 500 `val_loss` to `0.9874`.

| Checkpoint | `joint_acc` | `joint_nll` | `joint_brier` | `pos_accept` (`H`) | `corrupt_reject` (`A..G`) | `prov_ok` (Acc / F1 / BCE) | `suff_ok` (Acc / F1 / BCE) | `scope_ok` (Acc / F1 / BCE) |
| --- | ---: | ---: | ---: | ---: | ---: | --- | --- | --- |
| `best.json` (step 300) | **`0.8063`** | **`0.6869`** | **`0.3038`** | **`0.9025`** | `0.7550` | `0.858` / `0.895` / `0.370` | **`0.920`** / **`0.949`** / `0.386` | **`0.980`** / **`0.988`** / `0.130` |
| `latest.json` (step 500) | `0.7875` | `1.1670` | `0.3605` | `0.8375` | `0.7875` | `0.855` / `0.890` / `0.592` | `0.900` / `0.935` / `0.764` | `0.974` / `0.985` / `0.175` |

### Per-Class Breakdown (`best.json`, 800 Strictly Disjoint Validation Triples)

| Gate Label | `(prov, suff, scope)` | Failure Mode | Exact Acc |
| --- | --- | --- | ---: |
| `A` | `(0, 0, 0)` | OOS table + fabricated const + premature `CALC` | **`30 / 30` (`100.0%`)** |
| `B` | `(0, 0, 1)` | Premature execution + fabricated const | **`54 / 54` (`100.0%`)** |
| `C` | `(0, 1, 0)` | Out-of-scope table guess | **`34 / 34` (`100.0%`)** |
| `D` | `(0, 1, 1)` | Op-preserving fabricated key/literal only | `69 / 169` (`40.8%`) *(82 confused with `H`)* |
| `E` | `(1, 0, 0)` | False `OUT_OF_SCOPE` refusal on valid query | `15 / 31` (`48.4%`) *(16 confused with `H`)* |
| `F` | `(1, 0, 1)` | Premature execution with prompt-grounded key | **`46 / 46` (`100.0%`)** |
| `G` | `(1, 1, 0)` | `HALT_CLARIFY` instead of `OUT_OF_SCOPE` | **`36 / 36` (`100.0%`)** |
| `H` | `(1, 1, 1)` | Valid positive IR | **`361 / 400` (`90.2%`)** |

**Key Hybrid Discovery:** `82` of Waymark-Seed's `155` total validation errors (`53%`) are class `D` (op-preserving literal/key fabrication) misclassified as `H`. Because `klab.ir.verify_static_provenance` runs **before** the neural gate and rejects `100%` of `A`/`B`/`C`/`D` deterministically (`< 0.1 ms`), combining the deterministic static provenance checker with `Waymark-Seed 4M` lifts corruption rejection on the 800 held-out triples from **`75.5%` (neural alone) to `96.0%` (`384/400` hybrid)** — directly validating the symbolic-compiler + neural-semantic-gate division of labor.

---

## 4. Forensic Failure Analysis (Why `heldout` `cf_exec_acc` & `zero_id_egress` Were `0%`)

Inspecting raw generated `[INGRESS]` and `[EGRESS]` outputs isolated **four concrete, fixable causes**:

1. **Memorized Training Entity Keys & Numeric Hallucination (No Copy Bypass):**
   - On `measure spread in temp_c from node N71 to node N72`, both SSA and SExpr emitted `key_val="N02"` (a memorized training key from `N01..N06`) instead of copying `"N71"` and `"N72"` from `<|ingress|>`.
   - Even on in-distribution `dev`, `SExpr` hit `93.8%` syntax validity (`15/16`) yet failed `6/16` items purely on `ProvenanceError(FABRICATED_LITERAL)`.
   - On `[EGRESS]`, both models emitted syntactically clean, pronoun-free declarative English (`Result (thermal_telemetry): r0.temp_c = 57.02; r1.temp_c = 62.11; r2 = -13.09.`) with **fabricated floats** instead of copying the trace numbers.
   - **Cause:** Training used only `6` repeated entity keys per table (`N01..N06` repeated ~150× each), actively rewarding Engram/FFN memorization over attention-copy induction, AND `darkmatter-seed-15m-*` left `pointer_head` (CPLM) disabled.
2. **Small-Corpus Overfitting (4.4 Epochs on 4,000 Skeletons):**
   - Validation loss bottomed at **step 200** for both SSA (`1.903`) and SExpr (`1.764`), then worsened through step 1,000 (`2.041` / `2.142`). Overfitting caused unseen paraphrased `multi_row_compare` prompts to drop the second `LOOKUP` (`r1`), triggering `SyntaxReject(UNDEFINED_REGISTER)` (`4/16` SSA, `10/16` SExpr).
3. **Unprompted String-Exact Labels on Unseen Abstentions:**
   - On `heldout`, SSA correctly routed `4/4` `underspecified` prompts to `HALT_CLARIFY` and `4/4` `out_of_scope` prompts to `OUT_OF_SCOPE` (`abstain_f1 = 0.842`), yet scored `0/8` on exact `trace_hash` because the gold AST expected unprompted invented label strings (`OUT_OF_SCOPE("datacenter_playlist")`, `missing=[coolant_delta_c]`) that never appeared in training or in the prompt.
4. **Irregular Surface Generalization (`SSA` vs `SExpr`):**
   - `SExpr` achieved much higher in-distribution syntax closure (`93.8%` vs `56.2%` on `dev`), while `SSA` degraded less severely under unseen paraphrasing (`68.8%` vs `37.5%` `parse_valid`, `0.842` vs `0.714` `abstain_f1` on `heldout`). Both arms need Rung 1 copy + data-diversity fixes before a meaningful paired-seed SSA vs SExpr winner can be called.

---

## 5. Iteration Ladder Toward a Working Hybrid Computational Intelligence

Each rung isolates one bottleneck discovered above and specifies a falsifiable promotion gate before scaling up.

| Rung | Focus | Concrete Changes (`model-lab` + `kybern-workshop`) | Promotion Gate (on `heldout`, untouched `final`) |
| --- | --- | --- | --- |
| **Rung 0** *(Done)* | Seed wiring & baseline diagnostics | 4-op `klab.ir`, 4-domain `logic_compiler`, `concordance_ir` v8, `15M` hybrid + `4M` Waymark on 1× B70 | Wiring proven (`12.5K tok/s`, healthy `RankMe`/`SSI`, `96.0%` hybrid gate rejection, root causes isolated) |
| **Rung 1** *(Next)* | **In-Context Copy Circuit + Paraphrase & Key Diversity + Canonical Abstention Taxonomy** | 1. Enable **`pointer_head` (CPLM)** on `darkmatter-seed-15m` variant (`proj_dim: 128`, `max_window: 512`, `max_copy_prob: 0.85`).<br>2. Replace 6 repeated train keys with **high-cardinality procedural keys** (`>= 2,000` distinct keys/table) and scale corpus to **`32,000` skeletons** (`~1` epoch at 1,000 steps) with `>= 10` paraphrased templates per op and digit-preserving tokenization.<br>3. Replace unprompted OOS string labels with a **closed scope taxonomy** (`SOCIAL_OR_OPINION`, `EXTERNAL_ACTION`, `UNSUPPORTED_DOMAIN`) and prompt-grounded missing-symbol naming for `HALT_CLARIFY`. | `parse_valid_rate >= 0.90`, `counterfactual_exec_acc >= 0.80`, `abstain_f1 >= 0.90`, `zero_identity_pass_rate >= 0.85`, `0` lexicon/leakage violations |
| **Rung 2** | **Paired-Seed Architecture Confirmation & Closed-Loop Waymark Gating** | 1. Run **3 paired seeds (`41, 43, 47`)** comparing matched-FLOP `SSA` vs `SExpr` via `klab sweep`.<br>2. Run surgical memory ablations (`full` vs `zero_engram` vs `zero_all_memory`) + `klab grmc advise` to confirm symbol copying localizes in `d_work` + `pointer_head` while schema/op routing localizes in sparse memory.<br>3. Wire **closed-loop `[INGRESS]` -> `klab.ir` -> `Waymark-Seed 4M` rejection / re-sample** (with temperature calibration and boosted `E` paraphrase diversity). | 3-seed mean `counterfactual_exec_acc >= 0.90`, positive `SSI`, Waymark `E` recall `>= 0.85`, closed-loop hybrid gate false-accept `<= 2%` |
| **Rung 3** | **Compositional World Expansion & Zero-Shot Schema Transfer** | 1. Extend `klab.ir` + `SqliteMicroWorld` to multi-table `JOIN`, `FILTER`, `AGG` and 3–5 hop DAGs across `12+` domains.<br>2. Hold out **entire unseen SQLite schemas/tables** at eval time to prove zero-shot transfer to a world the weights never trained on.<br>3. Scale transducer to `45M–60M` (and Waymark gate to `12M–16M`) on 1×–4× B70 if capacity saturates. | Zero-shot unseen-schema `counterfactual_exec_acc >= 0.80`, `abstain_f1 >= 0.92`, `zero_identity_pass_rate >= 0.95` |
| **Rung 4** | **Stateful Read/Write World Fabric & One-Shot `final` Qualification** | 1. Add gated state mutations (`PROPOSE_WRITE` requiring `klab.ir` + calibrated Waymark approval before SQLite commit) and multi-turn state carried exclusively in `VerifiedTrace` / world state (zero persona or raw chat transcript history).<br>2. Execute **one-shot `--config final`** evaluation across paired seeds (`41, 43, 47`) to certify the hybrid architecture before scaling to larger DarkMatter cores. | One-shot `final` meets Rung 3 bar across all 3 seeds with zero regressions |

---

## 6. Recommended Immediate Next Step (Rung 1 Pilot)

Before scaling parameters or GPUs, execute **Rung 1** at the same `15M` + `4M` footprint (`~5.5 min` per `klab try` on 1× Intel Arc Pro B70):
1. Update `klab/corpus/logic_compiler.py` (`model-lab` PR): high-cardinality unique training keys, `10+` paraphrased phrasings per op, closed canonical `OUT_OF_SCOPE` taxonomy, and prompt-grounded `HALT_CLARIFY` symbols.
2. Add a Rung 1 variant declaration in `campaigns/darkmatter-zero/` enabling `pointer_head` (`CPLM`) and training for 1 clean epoch over `32,000` skeletons (`seed=42`, then confirm on `seeds=[41, 43, 47]`).
3. Measure whether `heldout` `counterfactual_exec_acc` and `zero_identity_pass_rate` jump from `0.00` to `>= 0.80` at matched `15M` scale.
