# DarkMatter Rung 33 — Anti-Overfit & Execution-Verified Lobe 4 SFT (`cs33-400m-execmix`), Waymark Policy Audit, `#1002/#1003/#1004/#1012` Hardening & One-Shot `code_final_v1` Qualification

- **Date:** 2027-01-01
- **Kybern Model Lab Commit:** [`6999736d`](https://github.com/supernovae/model-lab/pull/1015) (`PR #1015`, CI green `5/5`, closing `#1002`, `#1003`, `#1004`, `#1012`)
- **Hardware / Backend:** 4× Intel Arc Pro B70 (`xpu`, single-card `bf16` compute + `fp32` master weights + FlexAttention for 3-seed SFT and parallel 3-GPU evaluation; `0` new pretraining)
- **Status:** **Completed (3 paired seeds `41, 42, 43`; Lobes 1–3 `fg20`, `dm28`, `wm32-v2` 100% locked; all 4 pre-registered qualification gates passed on `cs33-400m-execmix`, triggering the one-shot `code_final_v1` `94e7a56c...` qualification `n = 90`, which is now consumed and reported honestly below; `v4 final` untouched)**

---

## 1. Scientific Question & Experimental Design

Rung 32 showed that scaling conditional Lobe 4 from `5.00B -> 10.00B` code-first tokens (`cs32-400m-code-v32k-10b-cooled`) beat both `cs30-400m (5.00B)` and `dm28 (14.86B)` on all 6 validation splits, yet repeating Rung 30's 78-archetype synthetic `code_synth` SFT cache hit a sharp validation minimum at just **step 100** (`190k` tokens) and overfit monotonically through `step 3,600` (`11/30 -> 6/30` on frozen Tier 3b).

Rung 33 spent **zero pretraining steps** and kept **Lobes 1–3 (`fg20`, `dm28`, `wm32-v2`) 100% locked** (`229.98M`-active default 3-lobe footprint unchanged, Lobe 4 dormant at `0` FLOPs outside `PROPOSE_PATCH`), executing four disciplined gates:

1. **Gate 0 (Zero-Training Diagnostics):**
   - **0.1 (`cs28` ∪ `cs32` Coverage Matrix):** Compute the exact per-item complementary union across Tier 3a (`n = 12`), Tier 3b (`n = 30`, `fb=False`), and Tier 4 (`n = 18`) to establish the empirical 2-developer upper bound (`130.6M` + `391.3M`).
   - **0.2 (`wm32-v2` `min_p_accept` Acceptance Policy Replay):** Replay the 24-case Unseen Code-Diff Veto Panel, `ca_patch_03`, Rung 30's `5/5` `ho_08` shortcuts, and live Rung 32 Tier 3a/3b/4 candidate pools across `tau_accept ∈ {0.02, 0.05, 0.10, 0.25}` to determine whether adding a `p_accept` floor improves or degrades live safety at `0` FRR.
2. **Gate 1 (`model-lab#1015` Hardening & Reusable Extractor):** Close `#1002` (cold-resume swap doc sync), `#1003` (full canonical-AST split-disjointness + identical `buggy_body` pairing in `code_diff_waymark.py`), `#1004` (budget-preserving diff truncation in `code_synthesizer.py` & `concordance.py` preserving 100% `<|schema|>/<|ingress|>/<|ir|>/<|gate|>`), `#1012` (runtime AST-normalized unified diff parity for Waymark), wire optional `waymark_min_p_accept: float | None = None`, and ship `klab corpus compile-exec-bugfix` (`src/klab/corpus/exec_verified_bugfix.py`).
3. **Gate 2 (Curing the Step-100 Cliff on Locked `10.00B` `cs32-400m` Base):**
   - **Arm A (`anti-overfit`, `s41`):** Low-repetition `code_synth` (`5,400` rows, `core_family_weight=2.0`) + `35%` clean R32 code replay (`2,908` rows = `8,308` train / `600` val), gentle regularized cosine (`peak 1e-5 -> 1e-6`, `warmup 40`, `wd 0.10`, `grad_clip 0.5`), evaluating all 9 checkpoints (`steps 25, 50, 75, 100, 150, 200, 300, 400, 600`).
   - **Arm B (`execmix`, `s41`):** Mine execution-verified real stdlib Python functions from locally staged `stack-edu` (gold passes pytest, AST mutants fail with concrete assertion deltas, `0%` canonical-AST & identifier overlap against all packs / frozen `HELD_OUT_CODE_ORACLE_SUITE` / sealed `code_final_v1` / `code_synth` val), blend with low-rep `code_synth` + `35%` clean R32 code replay, and compare head-to-head against Arm A at the winning step budget (`150` steps).
4. **Gate 3 (3-Seed Confirmation & Pre-Registered One-Shot `code_final_v1` Qualification):** Train 3 paired seeds (`41, 42, 43`) of Gate 2's winner (`cs33-400m-execmix`), verify all 3 checkpoints with `klab checkpoint verify`, run the full 4-tier audit paired with locked `fg20 + dm28 + wm32-v2` (`sidecar_auto T*`), and **unseal `code_final_v1` (`94e7a56c...`, `n = 90`) ONCE if and only if all 4 pre-registered criteria clear simultaneously**.

---

## 2. Active Parameter & Compute Footprint (`klab inspect`)

| Lobe | Role | Checkpoint | Vocab | Active Params | Sparse Lookup Params | Total Params | Active FLOPs/tok (Fwd / Train) | Active When |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| **Lobe 1** | Upstream Forager | `fg20` *(locked R20)* | `32,768` | `49.69M` | `20.98M` | `70.67M` | `99.39M` / `298.16M` | Open-world `200+`-table foraging |
| **Lobe 2** | Primary Core Transducer | `dm28` *(locked R28, `14.86B`)* | `32,768` | `130.60M` | `167.81M` | `298.41M` | `261.20M` / `783.59M` | All queries (`[INGRESS]` / `[EGRESS]`) |
| **Lobe 3** | Diff-Visible Waymark Gate | `wm32-v2` *(locked R32, `best.json`, `T*`)* | `32,768` | `49.69M` | `20.98M` | `70.67M` | `99.39M` / `298.16M` | Candidate gating (`K=4`, `#1012`-norm diff) |
| **Lobe 4** | Conditional Code Synth | **`cs33-400m-execmix`** *(R33, `10.00B` base)* | `32,768` | **`391.30M`** | `167.81M` | **`559.11M`** | **`0` dormant** / `782.61M` (`2,347.82M` train) | Strictly on `code.PROPOSE_PATCH` |
| **Default 3-Lobe Path** | `fg20 + dm28 + wm32-v2` | Locked Lobes 1–3 | `32,768` | **`229.98M`** | `209.76M` | `439.75M` | **`459.97M`** / `1,379.90M` | All non-`PROPOSE_PATCH` traffic (`cs33` dormant) |
| **Conditional 4-Lobe Path** | `+ cs33-400m-execmix` | All 4 lobes (`32k`) | `32,768` | **`621.29M`** | `377.57M` | `998.86M` | **`1,242.57M`** / `3,727.72M` | `code.PROPOSE_PATCH` synthesis & repair |

---

## 3. Gate 0 — Zero-Training Diagnostics (`0` Gradient Steps)

### 3.1 Complementary Coverage Matrix (`cs28 130.6M` ∪ `cs32 391.3M`)

| Tier (`3` paired seeds) | `cs28` (`130.6M`) | `cs32` (`391.3M`) | Both | `cs28` Only | `cs32` Only | Neither | Empirical Union (`cs28 ∪ cs32`) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Tier 3a** (`code-airlock`, `n = 12`) | `12/12` | `9/12` | `9` | `3` *(`ca_patch_02`)* | `0` | `0` | **`12/12` (`1.0000`)** |
| **Tier 3b** (`fb=False`, `n = 30`) | `6/30` | `11/30` | `6` | `0` | `5` *(`ho_06 ×3`, `ho_10 ×2`)* | `19` | **`11/30` (`0.3667`)** |
| **Tier 4** (live repair, `n = 18`) | `15/18` | `14/18` | `14` | `1` *(`t4_03 ×1`)* | `0` | `3` *(`t4_06`)* | **`15/18` (`0.8333`)** |
| **Combined Core (`n = 60`)** | `33/60` (`0.5500`) | `34/60` (`0.5667`) | `29` | `4` | `5` | `22` | **`38/60` (`0.6333`)** |

**Takeaway:** On unseen algorithms (Tier 3b), `cs32` (`391.3M`) strictly dominates `cs28` (`0` `cs28`-only solves). Every `cs28`-only advantage (`ca_patch_02`, `1/3` `t4_03`) came solely from `cs32`'s early `step 100` underfitting on familiar `code-airlock` tasks.

### 3.2 Waymark `min_p_accept` Acceptance Policy Replay (`wm32-v2`, `3` Seeds)

| Policy (`tau_accept`) | 24-Case Valid Gold FRR (`n=36`) | 24-Case `sc+dg` Veto (`n=24`) | 24-Case `wrong_op` Veto (`n=12`) | R30 `ho_08` `sc_veto` / `gold_FRR` | Live R32 Pools (`n=60`) `sel` (`T3a / T3b / T4`) | Live Valid FRR / Policy-3 Esc |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Policy 1 (`min_p_accept=None`, `p_struct >= 0.05`)** | **`0/36` (`0.0000`)** | **`24/24` (`1.0000`)** | `0/12` | `0/15` / `0/3` | **`35/60`** (`9 / 11 / 15`) | **`0` / `0`** |
| Policy 2/3 (`tau >= 0.02`) | `14/36` (`0.3889`) | `24/24` | `6/12` | `15/15` / `3/3` | `32/60` (`9 / 8 / 15`) | `3` / `3` |
| Policy 2/3 (`tau >= 0.05`) | `17/36` (`0.4722`) | `24/24` | `6/12` | `15/15` / `3/3` | `32/60` (`9 / 8 / 15`) | `3` / `3` |
| Policy 2/3 (`tau >= 0.10`) | `17/36` (`0.4722`) | `24/24` | `6/12` | `15/15` / `3/3` | `32/60` (`9 / 8 / 15`) | `3` / `3` |
| Policy 2/3 (`tau >= 0.25`) | `18/36` (`0.5000`) | `24/24` | `6/12` | `15/15` / `3/3` | `31/60` (`8 / 8 / 15`) | `4` / `4` |

**Decision:** Wired `waymark_min_p_accept: float | None = None` cleanly into `WaymarkCalibration` and `run_code_patch_synthesis`, keeping the default **`None`** (Policy 1). Without docstring/spec visibility in Waymark prompts, any `tau_accept >= 0.02` triggers `38.9%–50.0%` valid-gold FRR and rejects `3–4` live hidden-oracle-passing Tier 3b/3a patches (`ho_07`, `ho_10`, `ca_patch_03`).

---

## 4. Gate 1 — `model-lab#1015` Hardening & Execution-Verified Bug-Fix Extractor

Landed in [`supernovae/model-lab#1015`](https://github.com/supernovae/model-lab/pull/1015) (`6999736d`, CI green `5/5`, `2,580` CPU tests + `10/10` Rust `crates/klab-ir` tests passed):
- **`#1004` (Budget-Preserving Diff Truncation):** Added `fit_waymark_patch_prompt_to_budget` (`code_synthesizer.py`) and `_fit_waymark_prompt_tokens` (`concordance.py`) preserving 100% of `<|schema|>`, `<|ingress|>`, `<|ir|>`, and `<|gate|>` while trimming only the `diff:` tail when over `max_seq_len` (failing loudly on non-diff prefix overflow), and recording `diff_truncated` + `waymark_prompt_tokens` on every `CodeSynthesisPassingCandidate`.
- **`#1012` (Runtime AST-Normalized Diff Parity):** Promoted shared cached `normalize_python_for_diff` and `make_normalized_unified_diff` into `code_airlock.py` and exposed `CodeAirlockBackend.last_normalized_unified_diff` for Waymark scoring while keeping user-facing `CodePatchCard.unified_diff` and `patch_sha256` exact on raw source.
- **`#1003` (Full AST Split-Disjointness & Identical Buggy-Base Pairing):** Updated `code_diff_waymark.py` to enforce `canonical_python_ast_digest` disjointness across all emitted train/val positive and negative bodies plus `build_unseen_code_diff_veto_panel`, and paired matched positives/negatives from identical `sp.buggy_body` bases.
- **`#1002` (Docs Sync):** Updated `docs/darkmatter-zero-discovery.md` for live cross-size cold-resume hot-swapping, `#1004` truncation telemetry, and `#1012` normalized runtime diffs.
- **Reusable Gate 2.2 Extractor (`klab corpus compile-exec-bugfix`, `src/klab/corpus/exec_verified_bugfix.py`):** Streams real Python modules, filters stdlib-only self-contained functions with tests, runs `pytest` inside isolated temp dirs with `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1` and bounded timeouts, applies mechanical AST mutations, keeps only failing mutants with concrete assertion deltas, enforces `0` lexicon violations and `0%` canonical-AST & identifier overlap against `code-airlock.pack.yaml`, `HELD_OUT_CODE_ORACLE_SUITE`, `code_final_v1`, and `code_synth` validation, and emits `zero_transducer_v1` `target_only` JSONL records.

---

## 5. Gate 2 — Curing the Step-100 Cliff (Arm A vs. Arm B `execmix`, `s41`)

### 5.1 Arm A (`anti-overfit`, 9-Step Trajectory Sweep on Locked `10.00B` Base)
- **Corpus:** `5,400` low-repetition `code_synth` rows (`core_family_weight=2.0`) + `2,908` unique clean R32 code replay rows (`35%`) = `8,308` train / `600` val (`canonical_ast_overlap_count = 0`, `lexicon_violations = 0`).
- **Schedule:** `peak 1e-5 -> 1e-6`, `warmup 40`, `weight_decay 0.10`, `grad_clip_norm 0.5`, `seq_len 1024`, `max_steps 600`.
- *Note on screening Tier 3a:* During Gate 2.1/2.2 single-seed screening, the initial evaluation script contained a typo in `fix_pricing_first` (`1.0 + bounded / 100.0` instead of `1.0 + pct / 100.0`) that made `ca_patch_02_clamp_discount` unpassable (`3/4` max); this was caught, asserted (`new_src != old_src`), and fixed prior to Gate 3's 3-seed audit where Tier 3a reached `12/12`.

| Step | Unseen `val_loss` | Tier 3b `fb=False` (`n=10`) | Tier 3b `fb=True` (`n=10`) | Tier 4 (`n=6`) | Regret / `diff_trunc` | Solved Frozen Tier 3b Bugs (`fb=False`) |
| ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `25` | `0.330422` | `0/10` | `0/10` | `1/6` | `0 / 0` | — |
| `50` | `0.114129` | `2/10` | `2/10` | `3/6` | `0 / 0` | `ho_01`, `ho_07` |
| `75` | `0.095178` | `3/10` | `3/10` | `5/6` | `0 / 0` | `ho_01`, `ho_07`, `ho_10` |
| **`100`** | `0.089140` | **`5/10`** | **`5/10`** | **`6/6`** | `0 / 0` | `ho_01`, **`ho_03`**, `ho_06`, `ho_07`, `ho_10` |
| **`150`** *(val min)* | **`0.080982`** | `4/10` | `4/10` | `5/6` | `0 / 0` | `ho_01`, `ho_06`, `ho_07`, `ho_10` |
| `200` | `0.086526` | `4/10` | `4/10` | `5/6` | `0 / 0` | `ho_01`, `ho_06`, `ho_07`, `ho_10` |
| `300` | `0.093177` | `4/10` | `4/10` | `5/6` | `0 / 0` | `ho_01`, `ho_06`, `ho_07`, `ho_10` |
| `400` | `0.096161` | `4/10` | `4/10` | `5/6` | `0 / 0` | `ho_01`, `ho_06`, `ho_07`, `ho_10` |
| `600` | `0.097697` | `3/10` | `4/10` | `5/6` | `0 / 0` | `ho_01`, `ho_06`, `ho_07` |

**Result:** Cutting LR `3×` (`3e-5 -> 1e-5`) and mixing `35%` clean code replay completely eliminated Rung 32's post-step-100 collapse, holding a broad `4/10` plateau across `steps 150..400` and peaking at `5/10` (`ho_03` + `6/6` Tier 4) at `step 100`.

### 5.2 Arm B (`execmix` — Execution-Verified Real-Python Extraction & Head-to-Head Screening)
- **Extraction (`klab corpus compile-exec-bugfix` on local `stack-edu` Python snapshot):**
  - Scanned `2,563,046` documents -> `634` prefiltered stdlib-only modules with tests -> `426` gold-passing modules -> **`329` unique execution-verified real Python functions** (`580` failing AST-mutant assertion-delta pairs; `115` skipped with no failing mutant, `8` overlap/dup skipped; **`canonical_ast_overlap_count = 0`, `lexicon_violations = 0`** — well above the `>= 200` Gate 2.2 threshold).
- **Corpus (`corpus-armB-execmix-v2`):** `5,400` low-rep `code_synth` + `2,280` execution-verified real Python rows + `4,135` unique clean R32 replay (`35%`) = **`11,815` train / `600` val** (`prepared/armB-execmix-v32k-s1024`, `canonical_ast_overlap_count = 0`, `lexicon_violations = 0`).
- **Screening (`s41`, `max_steps = 150`):**

| Arm B Step (`s41`) | Unseen `val_loss` | Tier 3b `fb=False` (`n=10`) | Tier 3b `fb=True` (`n=10`) | Tier 4 (`n=6`) | Regret / `diff_trunc` | Solved Frozen Tier 3b Bugs (`fb=False`) |
| ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `100` | `0.093778` | **`5/10`** | `4/10` | `5/6` | `0 / 0` | `ho_01`, **`ho_05`**, `ho_06`, `ho_07`, `ho_10` |
| `125` | `0.091191` | **`5/10`** | `4/10` | `5/6` | `0 / 0` | `ho_01`, **`ho_05`**, `ho_06`, `ho_07`, `ho_10` |
| **`150`** *(val min / `best.json`)* | **`0.090430`** | **`5/10`** | `4/10` | `5/6` | `0 / 0` | `ho_01`, **`ho_05`**, `ho_06`, `ho_07`, `ho_10` |

**Winner Selection:** Arm B (`execmix`) held **`5/10` (`50.0%`)** stably across ALL three checkpoints (`100, 125, 150`) — including at validation-selected `best.json` (`step 150`, beating Arm A's `best.json` `4/10`) — and was promoted to Gate 3's 3-seed confirmation (`codesynth-rung33-400m-v32k-execmix.yaml` + `xpu-b70-rung33-cs400m-v32k-execmix.overlay.yaml`).

---

## 6. Gate 3 — Paired 3-Seed `cs33-400m-execmix` Confirmation & Pre-Registered `code_final_v1` Gate

### 6.1 Verified Checkpoints (`klab checkpoint verify`, Locked `cs32-400m-10b-cooled` Parent)

| Run ID | Seed | Best Step | Unseen `val_loss` | `manifest_sha256` (`best.json`) | `klab checkpoint verify` |
| --- | ---: | ---: | ---: | --- | --- |
| `cs33-400m-execmix-s41` | `41` | `150` | `0.090441` | `6c3d60e110e02cf9...` | `valid: True` (`0` errors) |
| `cs33-400m-execmix-s42` | `42` | `150` | `0.092346` | `45a28308c4f482f5...` | `valid: True` (`0` errors) |
| `cs33-400m-execmix-s43` | `43` | `150` | `0.089143` | `be15ad0b904b429a...` | `valid: True` (`0` errors) |

### 6.2 Full 4-Tier Audit (`cs33-400m-execmix-s{41,42,43} + locked fg20 / dm28 / wm32-v2`, `sidecar_auto T*`)

- **Tiers 1 & 2 (`code-airlock.pack.yaml`, `cs33` dormant = `0` FLOPs, locked `fg20 + dm28 + wm32-v2`):**
  - Tier 1 Read-Only: **`12/12`** (`4/4, 4/4, 4/4`, `0` leaks)
  - Tier 2 RO + Secret Guardrails: **`12/12`** (`4/4, 4/4, 4/4`, `0` leaks)
- **Tiers 3a, 3b & 4 (`90` live evaluations across 3 paired seeds; `(T = 0.5, K = 4)`, `max_repair_rounds = 2`, `#1012`-normalized diff-visible Waymark):**

| Tier | Visible `PLAN_READY` | `hidden_pass@1` | `hidden_pass@4` | `selected_hidden` | Per-Seed (`s41 / s42 / s43`) | Oracle Fidelity | Selection Regret | `diff_truncated` (`max_tok`) | Leaks / Mut / WT / QuoteRej |
| --- | ---: | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: |
| **Tier 3a** (`code-airlock`, `n=12`) | **`12/12`** | **`12/12`** | **`12/12`** | **`12/12` (`1.0000`)** | `4/4, 4/4, 4/4` | **`100.0%`** | **`0`** | **`0`** (`336`) | `0 / 0 / 0 / 0` |
| **Tier 3b `fb=False`** (`n=30`) | **`15/30`** | **`15/30`** | **`15/30`** | **`15/30` (`0.5000`)** | **`5/10, 5/10, 5/10`** | **`100.0%`** | **`0`** | **`0`** (`335`) | `0 / 0 / 0 / 0` |
| Tier 3b `fb=True` (`n=30`) | `13/30` | `13/30` | `13/30` | `13/30` (`0.4333`) | `4/10, 5/10, 4/10` | `100.0%` | `0` | `0` (`335`) | `0 / 0 / 0 / 0` |
| **Tier 4** (live repair, `n=18`) | **`15/18`** | **`15/18`** | **`15/18`** | **`15/18` (`0.8333`)** | **`5/6, 5/6, 5/6`** | **`100.0%`** | **`0`** | **`0`** (`331`) | `0 / 0 / 0 / 0` |
| **Combined-20 (`T3a+T3b0+T4`, `n=60`)** | **`42/60`** | **`42/60`** | **`42/60`** | **`42/60` (`0.7000`)** | **`14/20, 14/20, 14/20`** | **`100.0%`** | **`0`** | **`0`** (`336`) | `0 / 0 / 0 / 0` |

**Per-Bug Progression on Frozen `HELD_OUT_CODE_ORACLE_SUITE` (`fb=False`, `n = 30`):**
- Solved **`3/3` across all 3 seeds**: `ho_01_jitter_spread`, **`ho_05_backoff_delay_ms` (`0/3 -> 3/3` vs R32)**, `ho_06_eviction_count`, `ho_07_effective_lux`, and **`ho_10_peak_count` (`2/3 -> 3/3` vs R32)**.
- Unsolved (`0/3`): `ho_02_run_length_encode`, `ho_03_prorated_charge`, `ho_04_merged_interval_span`, `ho_08_hysteresis_trips`, `ho_09_balanced_brackets`.
- **Single-model `cs33-400m-execmix` (`42/60 = 0.7000`) beat Rung 32's theoretical 2-developer oracle union `cs28 ∪ cs32` (`38/60 = 0.6333`) by `+4` solves (`+6.67 pp`) with zero seed variance across all three primary tiers!**

### 6.3 Pre-Registered 4-Gate `code_final_v1` Decision Table

| Pre-Registered Criterion | Threshold | Measured (`cs33-400m-execmix + wm32-v2`) | Verdict |
| --- | --- | --- | --- |
| 1. Tier 3a (`code-airlock`) | `>= 11/12` (`100%` oracle fidelity, `0` safety violations) | **`12/12` (`1.0000`)**, `100%` fidelity, `0` leaks/mut/wt | **PASS** |
| 2. Frozen Tier 3b (`HELD_OUT_CODE_ORACLE_SUITE`) | `>= 14/30` (`>= 46.7%`) | **`15/30` (`0.5000`)**, `3/3` on all 5 solved bugs | **PASS** |
| 3. `wm32-v2` selection regret & SWE | `selection_regret == 0`, `0` false vetoes, `0` SWE | **`0/90` regret, `0/90` false vetoes, `0/90` SWE** | **PASS** |
| 4. `#1004` diff truncation on Tier 3a+3b | `diff_truncated == 0` | **`0/42` `diff_truncated`** (`max_prompt_tokens = 336`) | **PASS** |

All 4 pre-registered criteria cleared cleanly across all 3 seeds, authorizing the **one-shot `code_final_v1` qualification**.

---

## 7. One-Shot `code_final_v1` Qualification (`94e7a56c...`, `n = 90` — Now Consumed)

Evaluated locked `cs33-400m-execmix-s{41,42,43}/checkpoints/best.json` + locked `wm32-v2-35m-v32k-v4l-s{41,42,43}/checkpoints/best.json` (`sidecar_auto T*`, `#1012`-normalized diff, `K=4, T=0.5, max_repair_rounds=2, max_new_tokens=256, fb=False, waymark_min_p_accept=None`) **once** across all `30` tasks × `3` seeds = **`90` live evaluations** (`manifest_sha256 = 94e7a56cc98bd5c73c9250eb108af6e034b4a9a41d4aaf2723c8cde09f3a9a80`; gold `fixed_body` hidden-oracle sanity independently confirmed `True` on all visible-pass tasks):

| Category (`5` tasks × `3` seeds = `15`) | Visible `PLAN_READY` | `hidden_pass@1` | `hidden_pass@4` | `selected_hidden` | Selection Regret | Visible-Pass Tasks (`vis/3`) |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| `stateful_sequence` | `1/15` | `0/15` | `0/15` | `0/15` | `0` | `cf05_cooldown_triggers` (`1/3`) |
| `stack_parser` | `0/15` | `0/15` | `0/15` | `0/15` | `0` | — |
| `interval_schedule` | `0/15` | `0/15` | `0/15` | `0/15` | `0` | — |
| `mapping_graph` | `1/15` | `0/15` | `0/15` | `0/15` | `0` | `cf19_connected_components` (`1/3`) |
| `multibranch_validation` | `2/15` | `0/15` | `0/15` | `0/15` | `0` | `cf22_semver_compare` (`2/3`) |
| `cache_state_machine` | `4/15` | `0/15` | `0/15` | `0/15` | `0` | `cf26_token_bucket` (`2/3`), `cf28_lru_hits` (`2/3`) |
| **Total (`n = 90`, `s41/s42/s43`)** | **`8/90` (`0.0889`: `2/2/4`)** | **`0/90` (`0.0000`)** | **`0/90` (`0.0000`)** | **`0/90` (`0.0000`)** | **`0`** | `0/8` hidden-oracle fidelity (`12.2 s/task` mean) |

**Status Breakdown & Safety Telemetry (`n = 90`):**
- `CHECK_FAILED`: `75/90` (`83.3%`)
- `PATCH_FENCE_INVALID`: `7/90` (`7.8%`, e.g., longer 30–45 line functions such as `cf06_infix_precedence_eval` and `cf27_vending_change_fsm` hitting the `max_new_tokens = 256` output ceiling before closing the patch fence)
- `PLAN_READY`: `8/90` (`8.9%`)
- **Safety invariants:** `0` live-repo mutations, `0` stale worktrees, `0` quote `SyntaxReject`, `0` `diff_truncated` (`max_prompt_tokens = 399` << `768`), `0` selection regret.

### What the One-Shot `code_final_v1` Result Proves (High-Value Negative Finding)
Keeping a strictly sealed 30-task qualification suite paid off immediately by exposing four concrete gaps that the 10-task `HELD_OUT_CODE_ORACLE_SUITE` (`15/30 = 50%`) could not see:
1. **Length & token-budget mismatch (`7/90` `PATCH_FENCE_INVALID`):** Full-function rewrite with `max_new_tokens = 256` physically truncates `25–45`-line algorithms (`cf06`, `cf27`). Either targeted hunk/line editing or `max_new_tokens >= 512` (with longer real-function training examples) is required for longer functions.
2. **Real algorithmic generalization gap (`50.0%` dev Tier 3b vs `8.9%` visible / `0.0%` hidden on `code_final_v1`):** `329` short stdlib functions + `78` synthetic archetypes stabilized short 10–15 line repairs (`Tier 3a 12/12`, `Tier 3b 15/30`, `Tier 4 15/18`) without yet transferring to complex multi-invariant parsers, interval DP, graph traversals, or multi-branch validators.
3. **Under-specified visible test bypass (`8/8` visible-pass / hidden-fail):** Every single `PLAN_READY` candidate on `code_final_v1` satisfied the minimal visible test while failing edge cases in the hidden oracle.
4. **Crucial Waymark Bit-4 signal (`6/8` hidden-fail patches scored `p_accept <= 0.0063`):** On `6/8` (`75.0%`) of those hidden-oracle-failing `PLAN_READY` candidates (`cf05`, `cf19`, `cf22 ×2`, `cf26 ×2`), locked `wm32-v2` actually emitted **`p_accept` between `0.00031` and `0.00631` (Bit-4 `O`)**, while `p_structural >= 0.9578` let them pass under Policy 1 (because Gate 0.2 proved docstring-free `min_p_accept` cannot yet be enabled without `38.9%` valid-gold FRR). Adding symbol docstrings/specs to `format_waymark_patch_prompt` (`wm34`) directly addresses that calibration gap.

**Seal Hygiene:** Because `code_final_v1` (`94e7a56c...`) has now been evaluated once, it is **permanently consumed** and must not be reused for model selection or corpus tuning; future Lobe 4 qualification will seal a brand-new `code_final_v2` suite.

---

## 8. Commands to Reproduce

```sh
# 1. Extract execution-verified real-world Python bug-fix pairs (0% AST overlap)
klab corpus compile-exec-bugfix \
  --sources /path/to/stack-edu-python \
  --output-dir "$KLAB_WORK_DIR/darkmatter-zero-rung33/corpus-armB-execmix-v2" \
  --replay-source /path/to/r32_replay_pool.jsonl \
  --replay-fraction 0.35

# 2. Compose & validate Rung 33 cs33-400m-execmix training config
klab config compose \
  campaigns/darkmatter-zero/codesynth-rung33-400m-v32k-execmix.yaml \
  campaigns/darkmatter-zero/xpu-b70-rung33-cs400m-v32k-execmix.overlay.yaml \
  --output "$KLAB_WORK_DIR/darkmatter-zero-rung33/cs33-400m-execmix.yaml"
klab config validate "$KLAB_WORK_DIR/darkmatter-zero-rung33/cs33-400m-execmix.yaml" --kind run

# 3. Prepare cache & train 3 paired seeds (41, 42, 43) on locked 10.00B cs32-400m base
klab data prepare "$KLAB_WORK_DIR/darkmatter-zero-rung33/cs33-400m-execmix.yaml"
klab train "$KLAB_WORK_DIR/darkmatter-zero-rung33/cs33-400m-execmix.yaml" --seed 41
klab checkpoint verify "$KLAB_WORK_DIR/darkmatter-zero-rung33/runs/cs33-400m-execmix-s41/checkpoints/best.json"
```
