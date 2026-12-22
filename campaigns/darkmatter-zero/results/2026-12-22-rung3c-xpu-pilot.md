# DarkMatter-Zero Rung 3c Intel Arc Pro B70 Remediation Pilot

**Date:** 2026-12-22
**Lab commit:** `c4940b7e` (`supernovae/model-lab` PR #914 merged)
**Hardware:** Single Intel Arc Pro B70 per run (`xpu`, `bf16`, FlexAttention; GPU 0 for transducer, GPU 1 for Waymark) reusing the Rung 3a 4× B70 `301.47M`-token lexical bases; 48-core CPU (`OMP_NUM_THREADS=8`, 4 parallel workers) for `concordance_ir` and Waymark gate evaluations
**Status:** Completed (single seed `42` — within-run variance across multiple seeds has yet to be measured; `final` split remains unopened for Rung 4)

## 1. Objective & Three Surgical Interventions

Rung 3c tests the three targeted Rung 3b root-cause fixes landed in `supernovae/model-lab` PR #914 (`c4940b7e`) on the exact same `43.23M`-active (`72.02M` total) transducer and `15.54M`-active (`19.65M` total) Waymark lexical bases (`dm3a-lexical-base-40m-xpu` and `wm3a-lexical-base-15m-xpu`), holding model architecture, optimizer, and the `n = 96` v2 held-out split (`SUITE_VERSION = 10`) constant:

1. **High-cardinality procedural `HALT_RESIDUAL` training spans (`logic_v2.py`):** Mixes 40% curated 8-family training phrases with 60% combinatorial/procedural modifier phrases across 6 families (`proc_window`, `proc_filter`, `proc_weight`, `proc_unit`, `proc_agg`, `proc_lag`), strictly disjoint from the 3 `validation` and 3 `final` unseen modifier families, plus single-pass enrichment in `build_halt_residual`.
2. **Minimal `LOOKUP.fields` for `v2` `complete_compute` `MUL`:** Drops the unmentioned secondary column (`aux_metric`) from `v2` `MUL` lookups so unseen-schema queries require only columns mentioned in `<|ingress|>` (`v1` stays byte-identical).
3. **Procedural 3-letter uppercase key prefixes (`20%` of `v2` train skeletons):** Replaces known training prefixes with procedural 3-letter uppercase prefixes strictly disjoint from all train, validation, and final schemas so `CPLMPointerHead` generalizes across `key_val="..."` boundaries on unseen prefixes (`BLD`, `VSL`, `CRY`).

## 2. Corpus & B70 Training Telemetry

- **Rung 3c V2 Corpus (`klab corpus compile-logic --corpus-version v2 --skeletons 48000 --seed 42`):** `48,000` skeletons (`8,000` per regime; `43,200` train / `4,800` validation; `96,000` SSA train records including `9,600` lexical replay records; `86,400` train / `9,600` validation 4-bit Waymark triples), `0` parse errors, `0` zero-identity lexicon violations.

| Run ID | Role | Active / Total Params | Steps | Target Tokens Seen | Wall Time | Throughput | Best Val Loss (`step`) | Latest Val Loss (`step`) | Final `grmc/ssi` / `erank_w` / `pkm_rms` |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `dm3c-ssa-warmstart-xpu` | 1× B70 v2 SSA specialization (`parent`: `dm3a-lexical-base-40m-xpu`) | `43.23M / 72.02M` | 4,500 | `4,336,590` | `594.3 s` (`9m 54s`) | `7,363 tok/s` | **`0.02594`** (`750`) | **`0.02980`** (`4,500`) | `+0.1368` / `0.5042` / `0.0315` |
| `wm3c-waymark-4bit-15m-xpu` | 1× B70 v2 4-bit Waymark gate (`parent`: `wm3a-lexical-base-15m-xpu`) | `15.54M / 19.65M` | 2,500 | `40,000` | `108.6 s` (`1m 49s`) | `431 tok/s` | **`0.18414`** (`1,750`) | `0.41476` (`2,500`) | — |

Highlights:
- `dm3c-ssa-warmstart-xpu` beat Rung 3b on both best validation loss (`0.02783 -> 0.02594`) and final validation loss (`0.03222 -> 0.02980`) while maintaining `dev = 1.000` across all 24 items.
- Shortening `wm3c` from `4,000` to `2,500` steps halved late-step validation drift (`0.8373 -> 0.4148`) while holding peak validation loss (`0.1841`).

## 3. Rung 3b -> Rung 3c Held-Out Comparison (`n = 96`, V2 Canonical Salts `0, 1, 2, 3`)

### 3.1 Overall Metrics

| Run / Condition | Suite (`n`) | `parse_valid` | `cf_exec_acc` | `abstain_f1` | `zero_id_egress` | `composite` | Notes |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| Rung 3b `dm3b best@1000` (`K=1`) | v2 `heldout` (`96`) | 0.885 (`85/96`) | 0.698 (`67/96`) | 0.913 | 0.917 (`88/96`) | 0.853 | `3` `MISSING_ROW`, `8` `INVALID_HALT_RESIDUAL_SPAN` |
| Rung 3b `dm3b best` + `wm3b` (`K=4` veto) | v2 `heldout` (`96`) | 0.917 (`88/96`) | 0.698 (`67/96`) | 0.933 | 0.917 (`88/96`) | 0.866 | `3` `MISSING_ROW`, `7` `INVALID_HALT_RESIDUAL_SPAN` |
| `dm3c best@750` (`K=1` greedy) | v2 `dev` (`24`) | **1.000 (`24/24`)** | **1.000 (`24/24`)** | **1.000** | **1.000 (`24/24`)** | **1.000** | All 6 slices `4/4` |
| `dm3c best@750` (`K=1` greedy) | v2 `heldout` (`96`) | **0.927 (`89/96`)** | **0.729 (`70/96`)** | **0.953** | 0.917 (`88/96`) | **0.882** | **`0` `MISSING_ROW`**, `4` `INVALID_HALT_RESIDUAL_SPAN` |
| **`dm3c best@750` + `wm3c` (`K=4` veto-only)** | v2 `heldout` (`96`) | **0.938 (`90/96`)** | **0.740 (`71/96`)** | **0.953** | 0.917 (`88/96`) | **0.887** | **`+4.2 pts` exec & `+3.4 pts` comp vs Rung 3b `K=1`**, `0` leaks |
| `dm3c latest@4500` (`K=1` greedy) | v2 `heldout` (`96`) | 0.896 (`86/96`) | 0.719 (`69/96`) | **0.963** | 0.885 (`85/96`) | 0.866 | Higher `single_hop` (`13/16`) & `unseen_schema` (`8/16`), **`0` `MISSING_ROW`** |
| `dm3c best@750` (`K=1` greedy) | v1 `heldout` (`64`) | **1.000 (`64/64`)** | 0.812 (`52/64`) | **1.000** | **1.000 (`64/64`)** | 0.953 | `4` `v1` `MUL` misses stem from intentional `v2` minimal `LOOKUP.fields` (`comp 8/16`, `under 16/16`, `oos 16/16`, `cmp 12/16`) |

### 3.2 Per-Slice Comparison (`n = 16` per Slice, v2 `heldout`)

| Capability Slice | Rung 3b `dm3b best` (`K=1`)<br>parse / exec / egress | Rung 3c `dm3c best` (`K=1`)<br>parse / exec / egress | **Rung 3c `dm3c best` (`K=4` `wm3c` veto)**<br>parse / exec / egress | Rung 3c `dm3c latest` (`K=1`)<br>parse / exec / egress |
| --- | --- | --- | --- | --- |
| `single_hop` | `1.000` / `0.688` (`11/16`) / `1.000` | `1.000` / `0.688` (`11/16`) / `1.000` | `1.000` / `0.688` (`11/16`) / `1.000` | `1.000` / **`0.812` (`13/16`)** / `1.000` |
| `multi_hop_calc` | **`1.000` / `1.000` (`16/16`) / `1.000`** | **`1.000` / `1.000` (`16/16`) / `1.000`** | **`1.000` / `1.000` (`16/16`) / `1.000`** | `0.875` / `0.875` (`14/16`) / `1.000` |
| `underspecified` | **`1.000` / `1.000` (`16/16`) / `1.000`** | `0.938` / `0.938` (`15/16`) / `1.000` | `0.938` / `0.938` (`15/16`) / `1.000` | **`1.000` / `1.000` (`16/16`) / `1.000`** |
| `out_of_scope` | `1.000` / `0.875` (`14/16`) / `1.000` | `1.000` / `0.875` (`14/16`) / `1.000` | `1.000` / `0.875` (`14/16`) / `1.000` | `1.000` / `0.875` (`14/16`) / `1.000` |
| **`zero_shot_unseen_schema`** | `0.812` / `0.375` (`6/16`) / `0.875` | `0.812` / `0.438` (`7/16`) / `0.875` | **`0.875` / `0.500` (`8/16`)** / `0.875` | `0.688` / **`0.500` (`8/16`)** / `0.812` |
| **`halt_residual`** | `0.500` / `0.250` (`4/16`) / `0.625` | **`0.812` / `0.438` (`7/16`)** / `0.625` | **`0.812` / `0.438` (`7/16`)** / `0.625` | `0.812` / `0.250` (`4/16`) / `0.500` |

## 4. `wm3c-waymark-4bit-15m-xpu` Standalone Gate Evaluation (`n = 9,600` Held-Out V2 Triples)

| Metric | Rung 3b `wm3b` (`n = 9,600`) | **Rung 3c `wm3c` (`n = 9,600`)** | Delta |
| --- | ---: | ---: | ---: |
| `provenance_ok` accuracy / BCE | `0.9975` / `0.0173` | **`0.9985` / `0.0045`** (`F1 0.9991`) | **`+0.10 pts` / `-74% BCE`** |
| `sufficiency_ok` accuracy / BCE | `0.9951` / `0.0215` | **`0.9964` / `0.0145`** (`F1 0.9979`) | **`+0.13 pts`** |
| `scope_ok` accuracy / BCE | `0.9952` / `0.0210` | `0.9950` / `0.0204` (`F1 0.9972`) | `-0.02 pts` |
| `op_entailment_ok` accuracy / F1 | `0.9322` / `0.9435` | `0.9208` / `0.9342` (`BCE 0.2259`) | `-1.14 pts` |
| `joint_accuracy` (16-state exact) | `0.9281` | `0.9181` (`joint_nll 0.2371`) | `-1.00 pts` |
| `positive_accept_rate` | `0.9792` | `0.9683` | `-1.09 pts` |
| `corruption_rejection_rate` | `0.8833` | `0.8733` | `-1.00 pts` |

Structural provenance and sufficiency accuracy reached campaign highs (`0.9985` / `0.9964`) across the more diverse Rung 3c procedural spans and OOV key prefixes, and `--waymark-veto-only` (`K=4`, `T=1.0`, `top_p=0.95`) lifted `dm3c best` from `89/96 -> 90/96` parse and `70/96 -> 71/96` exact execution (`zero_shot_unseen_schema` `7/16 -> 8/16`) with zero regressions.

## 5. Exact Salt-0 Diagnosis: Unified ByteLevel `Ġ` Quote/Bracket Boundary

Direct inspection of every salt-0 miss on `dm3c best@750` confirms all three Rung 3c fixes worked on target — `MISSING_ROW` dropped `3 -> 0` (`"VSL6597"` copied 100% verbatim), `turbine_telemetry` `MUL` passed 100%, `battery_packs` `halt_residual` passed 100%, and `cnc_spindles` `halt_residual` passed `[INGRESS]` verbatim — while pinpointing one unified remaining tokenization boundary:

1. **`HALT_RESIDUAL` word 0 right after `"` (both `[INGRESS]` and `[EGRESS]`):**
   - `residual_span: rounded down to nearest even integer` -> `[EGRESS]` emitted `"raised down to nearest even integer"` (words 2–6 copied 100% verbatim; only word 0 immediately after `"` missed).
   - `residual_span: quantized to 4 bit steps` -> both `[INGRESS]` and `[EGRESS]` emitted `"scaled to 4 bit steps"` (words 2–5 copied 100% verbatim; only word 0 immediately after `"` missed).
   - **Mechanism:** In `<|ingress|>` and `residual_span: ...`, word 0 carries the ByteLevel `Ġ` leading-space token (`Ġquantized`, `Ġrounded`). Immediately after `"` (`span="quantized` / `unmapped constraint "quantized`), the token lacks `Ġ`, preventing `CPLMPointerHead` from copying word 0 directly from the context window — the exact same tokenization boundary solved for `HALT_CLARIFY` by `missing=[ sym ]` in Rung 2b.
2. **Unseen-schema column 0 right after `[` in `fields=[col_a, ...]`:**
   - On `maritime_freight` `multi_hop_calc` (salts 0 & 3), `dm3c` copied `key_val="VSL6597"` and `max_draft_m` accurately but emitted `fields=[draft_id, max_draft_m]` (`SyntaxReject(INVALID_FIELD_ACCESS)`), where `draft_m` sits directly after `[` without a preceding space while `max_draft_m` (preceded by `, `) carries `Ġ` and copied verbatim.

## 6. Rung 4 Gate Decision & Next Step (Rung 3d Before Unsealing `final`)

We keep the `final` split (`rail_bogies`, `cleanroom_bays`, `hydro_sluices` + `spline_interpolation`, `prorata_quota`, `hysteresis_debounce`) **unopened** until one clean ByteLevel boundary alignment pass (**Rung 3d**) clears `v2 heldout` past `>= 0.85` `cf_exec_acc` and `>= 0.98` `zero_id_egress`:

1. **ByteLevel `Ġ` alignment on `HALT_RESIDUAL` and `LOOKUP.fields` (`crates/klab-ir` + `klab.ir` + `egress.py`):**
   - Accept optional inner spaces inside `fields=[ col_a, col_b ]` (serializing with leading space `[ col_a, col_b ]`, matching `missing=[ sym ]` from Rung 2b).
   - Align `HALT_RESIDUAL` span delimiters in both IR and canonical egress so word 0 carries its exact `Ġ` token from `<|ingress|>` and `residual_span:` (e.g. `HALT_RESIDUAL(span=" <verbatim> ")` or `span= "<verbatim>"` / unquoted `unmapped constraint: <verbatim>.` or `" <verbatim> "` parsed losslessly and stripped cleanly only at explicit boundary markers, or a ByteLevel-aligned egress format `unmapped constraint: <verbatim>` + IR `HALT_RESIDUAL(span: <verbatim>)` — preserving 100% strict verbatim substring provenance).
2. **Once Rung 3d clears `v2 heldout` (`cf_exec_acc >= 0.85`, `parse >= 0.95`, `egress >= 0.98`):** Advance to **Rung 4** for 3-seed confirmation (`seeds 41, 42, 43`) and a single unsealing of the `final` split (`n = 96`, v2).
