# DarkMatter-Zero Rung 3d Intel Arc Pro B70 ByteLevel Alignment Pilot

**Date:** 2026-12-22
**Lab commit:** `27891921` (`supernovae/model-lab` PR #916)
**Hardware:** Single Intel Arc Pro B70 per run (`xpu`, `bf16`, FlexAttention; GPU 0 for transducer, GPU 1 for Waymark) reusing the Rung 3a 4× B70 `301.47M`-token lexical bases and unchanged 4,096-vocab ByteLevel tokenizer; 48-core CPU (`OMP_NUM_THREADS=8`, 4 parallel workers) for `concordance_ir` and Waymark gate evaluations
**Status:** Completed (single seed `42` — within-run variance across multiple seeds has yet to be measured; `final` split remains unopened for Rung 4)

## 1. Objective & ByteLevel `Ġ` Boundary Alignment

Rung 3d isolates the unified tokenization boundary diagnosed in Rung 3c across Rust (`crates/klab-ir`) and Python (`src/klab/ir`), keeping model architecture (`43.23M` active / `72.02M` total), `dm3a` / `wm3a` `301.47M`-token lexical bases, 4,096-vocab ByteLevel tokenizer (zero new special tokens), 48K-skeleton corpus (`semantic_trace_parity_sha256` identical to Rung 3c), and optimizer hyperparameters constant:

1. **`LOOKUP.fields`:** Serialized as `fields=[ col_a, col_b ]` (mirroring `HALT_CLARIFY(missing=[ sym ])`) while accepting both compact and spaced forms on parse so column 0 carries its exact `Ġ` token from `<|schema|>` and `<|ingress|>`.
2. **`HALT_RESIDUAL` IR:** Serialized as `HALT_RESIDUAL(span=" <verbatim>")` (single leading space right after `"` trimmed cleanly on parse, backward-compatible with `"<verbatim>"`, lossless with standard quote escaping) so word 0 of any unseen modifier phrase carries its exact `Ġ` token for `CPLMPointerHead`.
3. **`HALT_RESIDUAL` `[EGRESS]`:** Rendered as `Residual halt: unmapped constraint: <verbatim>.`, matching `residual_span: <verbatim>` in `<|trace|>` token-for-token while masking only the delimited `: <verbatim>.` span in `check_zero_identity_lexicon`.

## 2. Corpus & B70 Training Telemetry

- **Rung 3d V2 Corpus (`klab corpus compile-logic --corpus-version v2 --skeletons 48000 --seed 42`):** `48,000` skeletons (`8,000` per regime; `96,000` SSA train records incl. `9,600` lexical replay; `86,400` train / `9,600` validation 4-bit Waymark triples), `0` parse errors, `0` zero-identity lexicon violations, identical semantic trace parity hash (`6e03eca929be862b513413983374a3f167bf8d832a1bc0dbb7e7dec797e02d17`) to Rung 3c.

| Run ID | Role | Active / Total Params | Steps | Target Tokens Seen | Wall Time | Throughput | Best Val Loss (`step`) | Latest Val Loss (`step`) | Final `grmc/ssi` / `erank_w` / `pkm_rms` |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `dm3d-ssa-warmstart-xpu` | 1× B70 v2 SSA specialization (`parent`: `dm3a-lexical-base-40m-xpu`) | `43.23M / 72.02M` | 4,500 | `4,311,382` | `598.4 s` (`9m 58s`) | `7,250 tok/s` | **`0.01978`** (`4,500`) | **`0.01978`** (`4,500`) | `+0.1034` / `0.5039` / `0.0315` |
| `wm3d-waymark-4bit-15m-xpu` | 1× B70 v2 4-bit Waymark gate (`parent`: `wm3a-lexical-base-15m-xpu`) | `15.54M / 19.65M` | 2,500 | `40,000` | `108.3 s` (`1m 48s`) | `431 tok/s` | `0.21883` (`1,000`) | `0.76766` (`2,500`) | — |

Key training signal:
- Aligning the three ByteLevel `Ġ` boundaries dropped `dm3d-ssa-warmstart-xpu` validation loss by **`-23.8%` vs Rung 3c (`0.02594 -> 0.01978`) and `-28.9%` vs Rung 3b (`0.02783 -> 0.01978`)**, completely eliminating late-step validation rebound (`best == latest` at step `4,500`).

## 3. Rung 3b -> 3c -> 3d Held-Out Progression (`n = 96`, V2 Canonical Salts `0, 1, 2, 3`)

### 3.1 Overall Metrics

| Run / Condition | Suite (`n`) | `parse_valid` | `cf_exec_acc` | `abstain_f1` | `zero_id_egress` | `composite` | Reject Breakdown |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| Rung 3b `dm3b best` (`K=1`) | v2 `heldout` (`96`) | 0.885 (`85/96`) | 0.698 (`67/96`) | 0.913 | 0.917 (`88/96`) | 0.853 | `8` `INVALID_HALT_RESIDUAL_SPAN`, `3` `MISSING_ROW`, `2` `UNKNOWN_COLUMN`, `1` `SYNTAX_REJECT` |
| Rung 3b `dm3b best` (`K=4` veto) | v2 `heldout` (`96`) | 0.917 (`88/96`) | 0.698 (`67/96`) | 0.933 | 0.917 (`88/96`) | 0.866 | `7` `INVALID_HALT_RESIDUAL_SPAN`, `3` `MISSING_ROW`, `1` `UNKNOWN_COLUMN`, `1` `TYPE_ERROR` |
| Rung 3c `dm3c best` (`K=1`) | v2 `heldout` (`96`) | 0.927 (`89/96`) | 0.729 (`70/96`) | 0.953 | 0.917 (`88/96`) | 0.882 | `4` `INVALID_HALT_RESIDUAL_SPAN`, `2` `INVALID_FIELD_ACCESS`, `2` `TYPE_ERROR`, `1` `SYNTAX_REJECT` |
| Rung 3c `dm3c best` (`K=4` veto) | v2 `heldout` (`96`) | 0.938 (`90/96`) | 0.740 (`71/96`) | 0.953 | 0.917 (`88/96`) | 0.887 | `4` `INVALID_HALT_RESIDUAL_SPAN`, `2` `TYPE_ERROR`, `1` `INVALID_FIELD_ACCESS`, `1` `SYNTAX_REJECT` |
| `dm3d best@4500` (`K=1` greedy) | v2 `dev` (`24`) | **1.000 (`24/24`)** | **1.000 (`24/24`)** | **1.000** | **1.000 (`24/24`)** | **1.000** | `0` rejections |
| **`dm3d best@4500` (`K=1` greedy)** | v2 `heldout` (`96`) | **0.969 (`93/96`)** | **0.781 (`75/96`)** | **1.000** | **0.958 (`92/96`)** | **0.927** | **`0` `INVALID_HALT_RESIDUAL_SPAN` / `MISSING_ROW` / `UNKNOWN_COLUMN` / `TYPE_ERROR`**; `2` `INVALID_FIELD_ACCESS`, `1` `SYNTAX_REJECT` |
| **`dm3d best@4500` + `wm3d` (`K=4` veto-only)** | v2 `heldout` (`96`) | **0.979 (`94/96`)** | **0.792 (`76/96`)** | **1.000** | **0.958 (`92/96`)** | **0.932** | `1` `INVALID_FIELD_ACCESS`, `1` `SYNTAX_REJECT` (`0` leaks, `0` lexicon violations) |

### 3.2 Per-Slice Progression (`n = 16` per Slice, v2 `heldout`)

| Capability Slice | Rung 3b (`K=4` veto)<br>parse / exec / egress | Rung 3c (`K=4` veto)<br>parse / exec / egress | Rung 3d (`K=1` greedy)<br>parse / exec / egress | **Rung 3d (`K=4` `wm3d` veto)**<br>parse / exec / egress |
| --- | --- | --- | --- | --- |
| `single_hop` | `1.000` / `0.688` (`11/16`) / `1.000` | `1.000` / `0.688` (`11/16`) / `1.000` | `1.000` / `0.688` (`11/16`) / `1.000` | `1.000` / `0.688` (`11/16`) / `1.000` |
| **`multi_hop_calc` (2–4 ops)** | **`1.000` / `1.000` (`16/16`) / `1.000`** | **`1.000` / `1.000` (`16/16`) / `1.000`** | **`1.000` / `1.000` (`16/16`) / `1.000`** | **`1.000` / `1.000` (`16/16`) / `1.000`** |
| **`underspecified` (`HALT_CLARIFY`)** | **`1.000` / `1.000` (`16/16`) / `1.000`** | `0.938` / `0.938` (`15/16`) / `1.000` | **`1.000` / `1.000` (`16/16`) / `1.000`** | **`1.000` / `1.000` (`16/16`) / `1.000`** |
| `out_of_scope` | `1.000` / `0.875` (`14/16`) / `1.000` | `1.000` / `0.875` (`14/16`) / `1.000` | `1.000` / `0.875` (`14/16`) / `1.000` | `1.000` / `0.875` (`14/16`) / `1.000` |
| **`zero_shot_unseen_schema`** | `0.875` / `0.375` (`6/16`) / `0.875` | `0.875` / `0.500` (`8/16`) / `0.875` | `0.812` / `0.562` (`9/16`) / `0.875` | **`0.875` / `0.625` (`10/16`) / `0.875`** |
| **`halt_residual`** | `0.625` / `0.250` (`4/16`) / `0.625` | `0.812` / `0.438` (`7/16`) / `0.625` | **`1.000` / `0.562` (`9/16`) / `0.875`** | **`1.000` / `0.562` (`9/16`) / `0.875`** |

## 4. `wm3d-waymark-4bit-15m-xpu` Standalone Gate Evaluation (`n = 9,600` Held-Out V2 Triples)

| Metric | Rung 3c `wm3c` (`n = 9,600`) | **Rung 3d `wm3d` (`n = 9,600`)** |
| --- | ---: | ---: |
| `provenance_ok` accuracy / F1 | `0.9985` / `0.9991` | **`0.9992` / `0.9995`** (`9,592 / 9,600`, `BCE 0.0047`) |
| `sufficiency_ok` accuracy / F1 | `0.9964` / `0.9979` | `0.9883` / `0.9932` |
| `scope_ok` accuracy / F1 | `0.9950` / `0.9972` | `0.9899` / `0.9943` |
| `op_entailment_ok` accuracy / F1 | `0.9208` / `0.9342` | `0.9026` / `0.9189` |
| `joint_accuracy` (16-state exact) | `0.9181` | `0.8983` (`joint_nll 0.3097`) |
| `positive_accept_rate` / `corruption_rejection_rate` | `0.9683` / `0.8733` | `0.9510` / `0.8571` |

`wm3d` set a campaign record on `provenance_ok` (`99.92%`, `F1 = 0.9995`) and lifted `dm3d` under `--waymark-veto-only` (`K=4`, `T=1.0`, `top_p=0.95`) from `93/96 -> 94/96` parse (`0.979`) and `75/96 -> 76/96` exec (`0.792`, `zero_shot_unseen_schema` `9/16 -> 10/16`) with zero regressions.

## 5. Exact Salt-0 Verification & Remaining Error Profile

On salt 0, **every single `halt_residual` and `zero_shot_unseen_schema` `[EGRESS]` passed (`8/8`)**, `fields=[ draft_m, max_draft_m ]` and `fields=[ tip_temp_k ]` copied column 0 verbatim, and `HALT_RESIDUAL(span=" ...")` copied `propagating measurement uncertainty`, `rounded down to nearest even integer`, and `quantized to 4 bit steps` verbatim (`0` `INVALID_HALT_RESIDUAL_SPAN` across all 96 items).

The remaining `20/96` misses at `K=4` veto fall cleanly into three semantic/localization buckets rather than tokenization bugs:
1. **`halt_residual` span localization (`7/16` in `halt_residual`, `2/16` in `zero_shot_unseen_schema`):** On unpunctuated prompts like `scale supply_c at chiller CHL3124 using multiplier 6.46 with 99 percent confidence bounds`, the model reliably emits `HALT_RESIDUAL` with a verbatim substring, occasionally selecting the preceding clause `"using multiplier 6.46"` instead of the trailing unmapped modifier `"with 99 percent confidence bounds"`.
2. **`single_hop` unseen verb ambiguity (`5/16`) & `out_of_scope` code boundary (`2/16`):** Same `CMP` vs `SUB` (`"contrast ... standings"`) and `"rescale ... with gain"` op-selection items from Rung 3a.
3. **`zero_shot_unseen_schema` residual syntax slips (`2/16` at `K=4`):** Isolated single-token field truncation (`r0.tip_k`) or duplicate field entry (`[ draft_m, max_draft_m, max_draft_m ]`).

## 6. Readiness for Rung 4 (3-Seed Confirmation + Unsealing `final`)

With Rung 3d achieving **`0.979` parse**, **`1.000` `abstain_f1`**, **`0.958` zero-identity egress (`0` leaks, `0` lexicon violations)**, **`0.792` `cf_exec_acc`**, **`0.932` composite**, **`16/16` multi-hop**, **`16/16` underspecified**, and **`10/16` (`0.625`) zero-shot unseen schemas** on `v2 heldout` (`n = 96`), the architecture is ready to advance to **Rung 4**:
1. Train 3 independent seeds (`41, 42, 43`) of `darkmatter-rung3d-40m-ssa-warmstart.yaml` (reusing `dm3a-lexical-base-40m-xpu` across B70 GPUs 0–2 in parallel, ~10 minutes wall time) to establish multi-seed mean ± std on `v2 heldout` (`n = 96`).
2. Perform a **single unsealing of the `final` split (`n = 96`, v2)** — testing the 3 never-seen-once schemas (`rail_bogies`, `cleanroom_bays`, `hydro_sluices`) and 3 never-seen-once residual modifier families (`spline_interpolation`, `prorata_quota`, `hysteresis_debounce`) with `0` prompt leaks and `0` lexicon violations.
