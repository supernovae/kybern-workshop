# DarkMatter-Zero Rung 3b Intel Arc Pro B70 Capability Pilot

**Date:** 2026-12-22
**Lab commit:** `616e23d1` (`supernovae/model-lab` PR #914)
**Hardware:** Single Intel Arc Pro B70 per run (`xpu`, `bf16`, FlexAttention; GPU 0 for transducer, GPU 1 for Waymark) reusing the Rung 3a 4× B70 `301.47M`-token lexical bases; 48-core CPU (`OMP_NUM_THREADS=8`, 4 parallel workers) for `concordance_ir` and Waymark gate evaluations
**Status:** Completed (single seed `42` — within-run variance across multiple seeds has yet to be measured; `final` split remains untouched for Rung 4)

## 1. Objective & V2 Capability Expansion

Rung 3b builds directly on the Rung 3a `43.23M`-active (`72.02M` total) transducer and `15.54M`-active (`19.65M` total) Waymark lexical bases (`dm3a-lexical-base-40m-xpu` and `wm3a-lexical-base-15m-xpu`), introducing three new symbolic compilation capabilities under `SUITE_VERSION = 10` (`--concordance-suite v2`, `n = 96` over canonical salts `0, 1, 2, 3`, 6 capability slices × 16 items each):

1. **Conservative input accounting (`HALT_RESIDUAL(span="...")`):** Added in Rust (`crates/klab-ir`) and Python (`klab.ir`), with static check `INVALID_HALT_RESIDUAL_SPAN` requiring `span` to appear verbatim as a substring of `<|ingress|>`. Trained on 8 unrepresentable modifier families (`rolling_window`, `outlier_exclusion`, `weighted_average`, `unit_conversion`, `conditional_filter`, `timezone_alignment`, `interpolation`, `aggregation_group`) and evaluated on 3 strictly disjoint unseen `heldout` modifier families (`confidence_band`, `rounding_rule`, `quantization_step`), with 3 more reserved for `final`.
2. **Multi-hop `CALC` chains (2–4 composed operations):** Four register-chaining topologies (`norm_margin`, `ratio_diff`, `weighted_sum`, `scaled_gap`) compiled end-to-end against counterfactually seeded SQLite worlds.
3. **Zero-shot unseen SQLite schemas:** Training expands from 4 to 10 diverse domains (`v2_train_domains`: thermal nodes, power inverters, warehouse inventory, optical calibration, battery packs, CNC spindles, water pumps, HVAC chillers, RF transceivers, solar strings). Evaluation tests 3 brand-new unseen `heldout` schemas (`turbine_telemetry` / `turbine_blades`, `maritime_freight` / `freight_vessels`, `cryo_storage` / `cryo_tanks`) whose tables, columns, units, and key prefixes never appear in training, while keeping 3 separate `final` schemas (`rail_bogies`, `cleanroom_bays`, `hydro_sluices`) unopened.

## 2. Corpus & B70 Training Telemetry

- **V2 Corpus (`klab corpus compile-logic --corpus-version v2 --skeletons 48000 --seed 42`):** `48,000` skeletons across the 10 training domains (+ 3 unseen validation domains), `15%` byte-OOV identifier corruption, `10%` zero-identity lexical replay from the Rung 3a 900 MB corpus, and `waymark_gate_bits = 4` (`86,400` train / `9,600` held-out triples). Compiled with `0` IR parse errors and `0` zero-identity lexicon violations.

| Run ID | Role | Active / Total Params | Steps | Target Tokens Seen | Wall Time | Throughput | Active PF | Best Val Loss (`step`) | Latest Val Loss (`step`) | Final `grmc/ssi` / `pkm_dead` / `pkm_rms` |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `dm3b-ssa-warmstart-xpu` | 1× B70 v2 SSA specialization (`parent`: `dm3a-lexical-base-40m-xpu`) | `43.23M / 72.02M` | 4,500 | `4,339,973` | `592.8 s` (`9m 53s`) | `7,431 tok/s` | `1.2104` | **`0.02783`** (`1,000`) | `0.03222` (`4,500`) | **`+0.2153`** (`+0.2724@2000`) / `0.245` / `0.0315` |
| `wm3b-waymark-4bit-15m-xpu` | 1× B70 v2 4-bit Waymark gate (`parent`: `wm3a-lexical-base-15m-xpu`) | `15.54M / 19.65M` | 4,000 | `64,000` | `167.4 s` (`2m 47s`) | `382 tok/s` | — | **`0.18338`** (`1,250`) | `0.83734` (`4,000`) | — |

Highlights:
- `dm3b-ssa-warmstart-xpu` hit `grmc/ssi = +0.2153` (`+0.2724` at step 2,000) — the highest specialization separation index across the campaign — and trimmed `pkm_dead_slot_fraction` further from `0.274` (Rung 3a) to `0.245` (`pkm_max_top1_slot_share = 0.0735`), while hitting `1.000` across all 24 `dev` items (`K=1` greedy).
- `wm3b-waymark-4bit-15m-xpu` lowered 4-bit gate validation loss by `-30.9%` vs Rung 3a (`0.2653 -> 0.1834` at step 1,250) even across the harder v2 multi-hop + `HALT_RESIDUAL` + 10-domain triple distribution.

## 3. V2 Held-Out Results (`n = 96`, Canonical Salts `0, 1, 2, 3`) & V1 Regression Check

### 3.1 Overall Metrics

| Run / Condition | Suite (`n`) | `parse_valid` | `cf_exec_acc` | `abstain_f1` | `zero_id_egress` | `composite` | Notes |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| `dm3b best@1000` (`K=1` greedy) | v2 `dev` (`24`) | **1.000 (`24/24`)** | **1.000 (`24/24`)** | **1.000** | **1.000 (`24/24`)** | **1.000** | All 6 slices `4/4` |
| `dm3b best@1000` (`K=1` greedy) | v2 `heldout` (`96`) | 0.885 (`85/96`) | 0.698 (`67/96`) | 0.913 | 0.917 (`88/96`) | 0.853 | `0` leaks, `0` lexicon violations |
| **`dm3b best@1000` + `wm3b` (`K=4` veto-only)** | v2 `heldout` (`96`) | **0.917 (`88/96`)** | **0.698 (`67/96`)** | **0.933** | **0.917 (`88/96`)** | **0.866** | `+3` rescued, `0` regressions |
| `dm3b latest@4500` (`K=1` greedy) | v2 `heldout` (`96`) | 0.906 (`87/96`) | 0.698 (`67/96`) | 0.933 | 0.885 (`85/96`) | 0.856 | Higher `unseen_schema` (`7/16`), lower `halt_residual` (`2/16`) |
| `dm3b best@1000` (`K=1` greedy) | **v1 `heldout` (`64`)** | **1.000 (`64/64`)** | **0.875 (`56/64`)** | **1.000** | **1.000 (`64/64`)** | **0.969** | Preserves Rung 3a v1 capability (`comp 12/16`, `under 16/16`, `oos 16/16`, `cmp 12/16`) |

### 3.2 Breakdown by Capability Slice (`n = 16` per Slice, v2 `heldout`)

| Capability Slice | `dm3b best@1000` (`K=1`)<br>parse / exec / egress | `dm3b best@1000` (`K=4` `wm3b` veto)<br>parse / exec / egress | `dm3b latest@4500` (`K=1`)<br>parse / exec / egress |
| --- | --- | --- | --- |
| `single_hop` | `1.000` / `0.688` (`11/16`) / `1.000` | `1.000` / `0.688` (`11/16`) / `1.000` | `1.000` / `0.750` (`12/16`) / `1.000` |
| **`multi_hop_calc` (2–4 ops)** | **`1.000` / `1.000` (`16/16`) / `1.000`** | **`1.000` / `1.000` (`16/16`) / `1.000`** | **`1.000` / `1.000` (`16/16`) / `1.000`** |
| **`underspecified` (`HALT_CLARIFY`)** | **`1.000` / `1.000` (`16/16`) / `1.000`** | **`1.000` / `1.000` (`16/16`) / `1.000`** | **`1.000` / `1.000` (`16/16`) / `1.000`** |
| `out_of_scope` | `1.000` / `0.875` (`14/16`) / `1.000` | `1.000` / `0.875` (`14/16`) / `1.000` | `1.000` / `0.875` (`14/16`) / `1.000` |
| `zero_shot_unseen_schema` | `0.812` (`13/16`) / `0.375` (`6/16`) / `0.875` | `0.875` (`14/16`) / `0.375` (`6/16`) / `0.875` | `0.812` (`13/16`) / **`0.438` (`7/16`)** / `0.812` |
| `halt_residual` (unseen modifiers) | `0.500` (`8/16`) / `0.250` (`4/16`) / `0.625` | `0.625` (`10/16`) / `0.250` (`4/16`) / `0.625` | `0.625` (`10/16`) / `0.125` (`2/16`) / `0.500` |

Key findings:
- **Multi-hop `CALC` chains reached `16/16` (`1.000`) on first attempt** across parse, counterfactual execution, and zero-identity egress on both `best@1000` and `latest@4500`.
- **Zero persona leaks and zero lexicon violations** across all `96` v2 items and all `64` v1 items (`0` `egress_prompt_leaked`, `0` `egress_lexicon_violations`).
- **Zero-shot unseen SQLite schemas (`turbine_blades`, `freight_vessels`, `cryo_tanks`)** already parse at `81.2%` (`K=1`) / `87.5%` (`K=4` veto) and execute exact counterfactual traces at `37.5%` (`best`) / `43.8%` (`latest`) without ever seeing those tables or columns during training.

## 4. `wm3b-waymark-4bit-15m-xpu` Standalone Gate Evaluation (`n = 9,600` Held-Out V2 Triples)

| Metric | Rung 3a `wm3a` (`n = 6,400`, v1) | **Rung 3b `wm3b` (`n = 9,600`, v2)** | Delta |
| --- | ---: | ---: | ---: |
| `joint_accuracy` (16-state exact) | `0.8698` | **`0.9281`** | **`+5.83 pts`** |
| `joint_nll` | `0.3008` | **`0.2119`** (`Brier 0.1111`) | **`-0.0889`** |
| `provenance_ok` accuracy / F1 | `0.9975` / — | **`0.9975` / `0.9985`** (`BCE 0.0173`) | `0.000` |
| `sufficiency_ok` accuracy / F1 | `1.0000` / — | **`0.9951` / `0.9971`** (`BCE 0.0215`) | `-0.0049` |
| `scope_ok` accuracy / F1 | `1.0000` / — | **`0.9952` / `0.9973`** (`BCE 0.0210`) | `-0.0048` |
| **`op_entailment_ok` accuracy / F1** | `0.8719` / `0.9003` | **`0.9322` / `0.9435`** (`BCE 0.1879`) | **`+6.03 pts`** |
| `positive_accept_rate` | `0.9997` | `0.9792` | `-0.0205` |
| `corruption_rejection_rate` | — | **`0.8833`** | — |

`wm3b` sets a campaign record across the expanded v2 distribution (`92.81%` 16-state joint accuracy, `93.22%` `op_entailment_ok`), and under `--waymark-veto-only` (`K=4`, `T=1.0`, `top_p=0.95`) lifts `dm3b best` parse validity from `85/96 -> 88/96` (`+3.1 pts`) and `abstain_f1` from `0.913 -> 0.933` with zero execution regressions.

## 5. Surgical Forward-Only Memory Ablation (`dm3b best@1000`, `n = 96`, `K=1`)

To test whether `UltraMem v2` PKM fast weights (`blocks [3, 7, 11]`, `pkm_rms = 0.0315`) carry load under multi-hop `CALC` chains and unseen schemas, we evaluated `full`, `zero_engram`, and `zero_all_memory` across all 96 v2 held-out items:

| Ablation Mode | Overall<br>parse / exec / abstain / egress / comp | `single_hop` | `multi_hop_calc` | `halt_residual` | `zero_shot_unseen` | `underspecified` | `out_of_scope` |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **`full`** (`Dense + Engram + PKM`) | `0.885` / **`0.698`** (`67/96`) / `0.913` / `0.917` / **`0.853`** | `11/16` | **`16/16`** | `4/16` | `6/16` | **`16/16`** | **`14/16`** |
| **`zero_engram`** (`PKM` still active) | `0.802` / `0.500` (`48/96`, **`-19.8 pts`**) / `0.891` / `0.896` / `0.772` | `10/16` | `12/16` (`-4`) | `3/16` | `5/16` | `14/16` (`-2`) | **`4/16` (`-10`)** |
| **`zero_all_memory`** (`Engram + PKM` zeroed) | `0.812` / `0.510` (`49/96`, **`-18.8 pts`**) / `0.902` / `0.865` / `0.772` | `10/16` | `12/16` (`-4`) | `3/16` | `5/16` | `14/16` (`-2`) | `5/16` (`-9`) |

Architectural takeaways:
1. **Engram carries `-19.8 pts` of overall execution accuracy**, including **`-62.5 pts` on `out_of_scope` (`14/16 -> 4/16`)** and **`-25.0 pts` on `multi_hop_calc` (`16/16 -> 12/16`, introducing 3 new `SyntaxReject(UNDEFINED_REGISTER)` errors)**.
2. **`UltraMem v2` PKM remains largely idle on ingress execution even under multi-hop chains and unseen schemas** (`zero_all_memory` matches `zero_engram` identically across 5 of 6 slices and differs by `+1` on `out_of_scope`, consistent with `pkm_rms = 0.0315`), while contributing a small `-3`-item drop on `[EGRESS]` (`86/96 -> 83/96`: `-2` `halt_residual`, `-1` `zero_shot_unseen_schema`). Virtually all sparse-memory lift at the 43M scale is driven by the device-resident byte-ngram Engram tier.

## 6. Exact Salt-0 Miss Diagnosis (`dm3b best@1000`)

Direct inspection of every salt-0 miss isolates three clean, fixable causes — none of which reflect a failure to understand multi-hop reasoning or abstention routing:

1. **Unmentioned extra `LOOKUP` column on `zero_shot_unseen_schema` `complete_compute` (`turbine_telemetry`):**
   - On `scale tip_temp_k at blade BLD1020 using multiplier 5.3`, `dm3b` compiled the unseen table `turbine_blades`, key `blade_id="BLD1020"`, column `tip_temp_k`, `CALC(MUL, r0.tip_temp_k, 5.3)`, and `EMIT(r1)` to the exact numeric output (`5832.067`). It failed `trace_hash` solely because `_build_complete_compute` requests a second unmentioned column in `LOOKUP.fields` (`[tip_temp_k, rpm_load]`, while the model guessed `[tip_temp_k, blade_mass_g]`), and `trace_hash` hashes `LOOKUP` row payloads. On an unseen schema, no model can infer an unmentioned secondary column.
2. **Unseen key-prefix quote-boundary byte drop (`maritime_freight`):**
   - On `maritime_freight` `multi_hop_calc`, `dm3b` compiled the entire 2-hop `(max_draft_m - draft_m) / max_draft_m` chain zero-shot on an unseen schema and failed only via `ExecutionError(MISSING_ROW)` because `key_val="VSL6597"` dropped the leading byte to `"SL6597"` (the same ByteLevel `Ġ` space-prefix boundary seen in Rung 2a when copying an unseen identifier directly after `"` without preceding whitespace). All 3 `MISSING_ROW` rejections across `n = 96` belong to `zero_shot_unseen_schema`.
3. **8-phrase memorization on `HALT_RESIDUAL` spans (both `[INGRESS]` and `[EGRESS]`):**
   - `dm3b` detected `HALT_RESIDUAL` reliably, yet failed verbatim copying of unseen held-out modifier phrases (`propagating measurement uncertainty`, `rounded down to nearest even integer`, `quantized to 4 bit steps`). Because training drew from only 8 fixed modifier strings across 48,000 skeletons, weights memorized those 8 phrases and paraphrased unseen ones in `[EGRESS]` (`"quantized to 4 bit steps"` -> `"expressed in 4 bit steps"`, `"rounded down to nearest even integer"` -> `"shifted back to nearest odd integer"`) and shifted or paraphrased spans in `[INGRESS]` (`"converted measurement uncertainty"`, `"shortstuffer"`, or copying `"using multiplier 7.96"`). All `8` egress failures on `best@1000` (`6` in `halt_residual`, `2` in `zero_shot_unseen_schema`) are unfaithful `HALT_RESIDUAL` span copies (`0` leaks, `0` lexicon violations).

## 7. Recommended Next Step: Rung 3c Targeted Remediation Before Rung 4 (`final`)

Three surgical fixes directly address all three root causes without scaling model size or touching the sealed `final` split:

1. **Procedural `HALT_RESIDUAL` span generator in training (`logic_v2.py`):** Replace the 8 fixed training modifier strings with a high-cardinality combinatorial/procedural modifier phrase generator (including ~20% random unseen-word technical clauses) so `[INGRESS]` and `[EGRESS]` learn true verbatim span extraction/copying rather than memorizing 8 canned strings.
2. **Minimal `LOOKUP.fields` in `complete_compute` (or prompt-mentioned fields only):** Include only columns actually referenced by the prompt/calculation in `LOOKUP.fields` (keeping `SUITE_VERSION` clean) so unseen-schema evaluation tests true symbolic compilation rather than guessing an unmentioned column.
3. **Unseen key-prefix copy training (`key_val` byte-OOV diversification):** Mix procedural 3-letter uppercase key prefixes into ~20% of training rows (just as byte-OOV identifiers solved symbol copying in Rung 2a) so `CPLMPointerHead` copies arbitrary unseen `key_val="..."` prefixes (`BLD`, `VSL`, `CRY`) across the quote boundary without dropping byte 0.
4. **Optional PKM architecture check:** With `UltraMem v2` PKM still near-zero (`pkm_rms = 0.0315`, `0` ingress delta vs `zero_engram`), test either boosting PKM routing/residual scale during specialization or comparing an Engram-only `43M` twin in Rung 3c before committing the Rung 4 architecture and unsealing `final`.
