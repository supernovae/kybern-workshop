# Rung 35 — Line-Numbered Symbol Context (`L1| `), Line-Range Hunks (`<<<Lstart-Lend`), Guard-Replacement Waymark (`wm35-b3`) & `cs35-400m-linehunk`

**Date:** 2027-01-01  
**Model Lab PR / Commit:** `supernovae/model-lab#1017` @ `7b26cd95` (CI `5/5` green; `ruff check`, `ruff format --check`, `cargo test` `10/10`, `2,598` non-slow CPU tests passing; zero edits to `crates/klab-ir`, `StepFabricRunner`, `MacroStore`, `code-airlock.pack.yaml`, `HELD_OUT_CODE_ORACLE_SUITE`, or `code_final_v1`)  
**Hardware:** 4× Intel Arc Pro B70 (`xpu`, `bf16` + `fp32` master weights + FlexAttention)  
**Locked Checkpoints Reused (`0` new pretraining, `0` retraining of Lobes 1–2):**
- Lobe 1 Forager: `fg20` (`49.69M` active / `20.98M` sparse, locked Rung 20)
- Lobe 2 Transducer: `dm28` (`130.60M` active / `167.81M` sparse, locked Rung 28, `14.86B` `32k` WSD base)
- Lobe 4 Base: `cs32-400m-code-v32k-10b-cooled` (`391.30M` active / `167.81M` sparse, locked Rung 32, `10.00B` code-first `32k` base)
- Lobe 3 Base: `dm20-k12-v32k-35m-base-r2` (`49.69M` active / `20.98M` sparse, locked Rung 20, `4.43B` `32k` K-12 base)

---

## 1. Scientific Question & Experimental Design

Rung 34 (`cs34-400m-hunk` + `wm34`) achieved a perfect `18/18` (`1.0000`) on Tier 4 live multi-line repair and cut `code_final_v1` `PATCH_FENCE_INVALID` from `7/90` to `4/90`, while exposing two concrete failure modes:
1. Exact un-numbered `<<<OLD` string matching caused **`43/90` (`47.8%`) `HUNK_NOT_FOUND`** on long `code_final_v1` functions (`8/30` on frozen Tier 3b) before `pytest` could run.
2. On the 24-case Unseen Code-Diff Veto Panel under `min_p_accept = 0.05`, `12/15` (`80%`) valid-gold false rejections occurred on `veto_05..08_valid`, where a valid patch replaced one guard (`if not values:`) with a stronger guard (`total_w = sum(weights); if total_w <= 0.0:`).

Rung 35 tested two surgical interventions while holding Lobes 1–2 locked and spending zero new pretraining FLOPs:
1. **Line-Numbered Context (`L1| `) & Snapshot-Bound Line-Range Hunks (`<<<Lstart-Lend`):** Number symbol lines inside `<|code_context|>` (`format_numbered_symbol_source`), address edits by 1-indexed line range (`<<<Lstart-Lend`, `<<<Ln`, `<<<Ln+`, `<<<L0+`, applied bottom-up with strict `HUNK_LINE_OUT_OF_RANGE`, `HUNK_OVERLAPPING_RANGE`, `HUNK_FORMAT_INVALID`, and `STALE_SOURCE_CONTEXT` checks bound to the `GET_SYMBOL` file blob SHA-256), and train 3 paired seeds of **`cs35-400m-linehunk`** (`400` steps, `hunk_style = "line"`, `hunk_fraction = 0.85`) over `1,055` unique execution-verified real Python functions (`1,987` failing AST-mutant pairs via native `doctest.DocTestRunner`, `0%` canonical-AST overlap).
2. **Per-Site Guard-Replacement Waymark Contrast (`wm35-b3`):** Add train-only matched `(gr_base -> fixed_body [P], gr_base -> gr_dropped_same_site [K])` guard-replacement triples in `code_diff_waymark.py` (`0%` canonical-AST overlap, `0` contradictory prompt labels) and train 3 paired seeds of **`wm35-35m-v32k-v4n-b3`** (`8,500` steps, `corpus-v4n-b3`).

---

## 2. Active Parameter & Compute Footprint (`klab inspect`)

| Lobe | Checkpoint (`3` Seeds) | Active Params | Sparse Lookup Params | Total Params | Active FLOPs / tok (Fwd / Train) | Active When |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| **Lobe 1: Forager** | `fg20` *(locked R20)* | `49,692,928` (`49.69M`) | `20,978,176` (`20.98M`) | `70,671,104` (`70.67M`) | `99.39M` / `298.16M` | Open-world `200+`-table foraging |
| **Lobe 2: Transducer** | `dm28` *(locked R28)* | `130,597,937` (`130.60M`) | `167,808,320` (`167.81M`) | `298,406,257` (`298.41M`) | `261.20M` / `783.59M` | All queries (`[INGRESS]` / `[EGRESS]`) |
| **Lobe 3: Waymark Gate** | **`wm35-35m-v32k-v4n-b3`** | `49,692,928` (`49.69M`) | `20,978,176` (`20.98M`) | `70,671,104` (`70.67M`) | `99.39M` / `298.16M` | Candidate gating (`spec:` + normalized diff) |
| **Lobe 4: Code Synth** | **`cs35-400m-linehunk`** | **`391,303,241` (`391.30M`)** | `167,808,320` (`167.81M`) | **`559,111,561` (`559.11M`)** | **`0` dormant** / `782.61M` (`2,347.82M` train) | Strictly on `code.PROPOSE_PATCH` |
| **Default 3-Lobe Path** | `fg20 + dm28 + wm35-b3` | **`229.98M`** | **`209.76M`** | **`439.75M`** | **`459.97M` / `1,379.90M`** | Non-`PROPOSE_PATCH` (`cs35` dormant = `0` FLOPs) |
| **Conditional 4-Lobe Path** | `+ cs35-400m-linehunk` | **`621.29M`** | **`377.57M`** | **`998.86M`** | **`1,242.57M` / `3,727.72M`** | `code.PROPOSE_PATCH` behind `PatchPayloadStore` |

---

## 3. Corpora & Training Receipts (`0` Truncations, `0%` Canonical-AST Overlap)

### 3.1 `corpus-cs35-linehunk-execmix` & `cs35-400m-linehunk-s{41,42,43}`

- **Extraction (`klab corpus compile-exec-bugfix`, native `doctest.DocTestRunner`):** Scanned `2,774,026` docs -> `1,837` prefiltered -> `1,236` gold-passing modules -> **`1,055` unique execution-verified real Python functions** (`doctest: 457`, `assert: 237`, `unittest: 209`, `pytest_fn: 152`; length buckets: `591` in `3–14` lines, `381` in `15–30` lines, **`83` in `31–65` lines**) / **`1,987` failing AST-mutant pairs** (`canonical_ast_overlap_count = 0`, `lexicon_violations = 0`).
- **Blended train/val (`seq_len = 1024`, `0` truncations, `hunk_style = "line"`, `hunk_fraction = 0.85`):** `20,159` train (`7,704` exec-verified at `2×` [`3,355` hunk / `497` patch unique rows] + `5,400` clean `code_synth` + `7,055` clean R32 replay @ `35%`) / `600` validation (`train_sha256: 26a54e234797045b...`, `val_sha256: 135a07fbdb0d8fbd...`).
- **3-Seed Training (`klab checkpoint verify`: `valid: true` on all 3 seeds):**
  - `cs35-400m-linehunk-s41`: `best_step = 350`, `best_val = 0.218763` (`latest@400 = 0.219401`)
  - `cs35-400m-linehunk-s42`: `best_step = 400`, `best_val = 0.219070` (`latest@400 = 0.219070`)
  - `cs35-400m-linehunk-s43`: `best_step = 400`, `best_val = 0.218584` (`latest@400 = 0.218584`)

### 3.2 `corpus-v4n-b3` & `wm35-35m-v32k-v4n-b3-s{41,42,43}`

- **Compiled at `7b26cd95` (post-B3 fix):** `413,400` train / `28,237` validation (`seq_len = 768`, `0` truncations, `waymark_gate.validation.jsonl` SHA-256 `e0fb16de38158f31...` preserved bit-for-bit). Additive `code_diff_waymark` (`70,000` train / `600` val, `include_spec = True`, `missing_spec_count = 0`, `canonical_ast_overlap_count = 0`): `guard_replacement_valid = 1,933`, `guard_replacement_dropped = 1,933` (deterministic `K = (1, 0, 1, 0)`, `guard_replacement_dropped_o = 0`, `0` contradictory prompt labels).
- **3-Seed Training (`klab checkpoint verify`: `valid: true` on all 3 seeds):**
  - `wm35-35m-v32k-v4n-b3-s41`: `best_step = 4,750`, `best_val = 0.215793` (`latest@8,500 = 0.241194`)
  - `wm35-35m-v32k-v4n-b3-s42`: `best_step = 5,250`, `best_val = 0.245251` (`latest@8,500 = 0.303017`)
  - `wm35-35m-v32k-v4n-b3-s43`: `best_step = 5,500`, `best_val = 0.261685` (`latest@8,500 = 0.304477`)

---

## 4. Waymark Control Audit & Causal B3 Proof (`wm35-b3` vs. Pre-B3 `wm35`)

Before PR `#1017`'s B3 fix (`7b26cd95`), an earlier prototype run (`wm35-35m-v32k-v4n-s{41,42,43}`) trained with `1,006` randomly `O`-labeled `guard_replacement_dropped_o` rows and multi-guard drop mismatches. Comparing pre-B3 vs. post-B3 directly on GPU weights proves B3 causally:

| Metric (`3` Paired Seeds `41, 42, 43`) | `wm34` (R34) | Pre-B3 `wm35` *(1,006 `O`-noise)* | **Post-B3 `wm35-b3` (`7b26cd95`)** | Notes |
| --- | ---: | ---: | ---: | --- |
| Calibrated `T*` (live XPU max diff) | `[0.912, 0.898, 0.908]` | `[0.877, 0.929, 0.948]` | **`[0.8822, 0.9217, 0.9729]`** (`1.9e-3–3.7e-2`) | `spec_visible: true`, `diff_visible: true` |
| `v4` val 16-state joint acc (`best`) | `0.9392` | `0.9432` | **`0.9442`** (`0.9505 / 0.9455 / 0.9365`) | Highest `v4` val joint acc of `wm32–35` |
| `code_diff_val` joint acc (`best` / `latest`) | `0.7645` / — | `0.7984` / — | `0.6861` / `0.6383` (`pos 0.411 -> 0.312`) | Overfit on `355` specs × `197` passes after step `3,750` |
| **24-Case `hv@05` (Hard Veto `@p_struct<0.05`)** | **`24/24`** | `19/24` (`8, 4, 7`) | **`24/24` (`100.0%`, `[8/8, 8/8, 8/8]`)** | **B3 fix restored `100%` hard-veto recall** |
| **24-Case `frr@05` (`min_p_accept=None`)** | **`0/36`** | `0/36` | **`0/36` (`0.0000`)** | Every valid gold patch passed `p_struct >= 0.977` |
| 24-Case `tau=0.05` FRR / `wo_veto` | `15/36` / `6/12` | `13/36` / `6/12` | `21/36` (`8, 6, 7`) / `6/12` (`2, 2, 2`) | All `21` misses had `p_struct >= 0.977` (`O` overfit) |
| 24-Case Pairwise Wins (`valid > invalid`) | `24/36` | `28/36` | `17/36` (`5, 8, 4`) | Suppressed by Bit-4 `O` memorization past step `4,750` |
| **64-XOR / 128-Dual / 136-P1** | `48/48` / `96/96` / `0.9902` | `48/48` / `96/96` / `0.9804` | **`48/48` / `96/96` / `0.9853` (`s43 = 1.0000`)** | Zero regression on semantic binding controls |
| **Unseen `ops-deploy` Bit-4 (`n=33` / `21` gold)** | **`33/33` / `0/21` FRR** | **`33/33` / `0/21` FRR** | **`33/33` (`100.0%`) / `0/21` FRR** | `wrong_op 12/12`, `swapped 12/12`, `omitted 9/9` |
| **R33 `code_final_v1` 8 Hidden-Fail (`p_acc<0.05`)** | `16/24` (`~5.3/8`) | `15/24` (`5, 5, 5`) | **`16/24` (`5/8, 5/8, 6/8`)** | Catches `cf22`, `cf26`, `cf05` consistently |

**Key Lobe 3 Diagnosis:** Removing the `1,006` `O`-labeled dropped-guard rows immediately restored `24/24` (`100.0%`) hard-veto recall across all 3 seeds. At the same time, tracking `code_diff_val` across checkpoints exposed why `min_p_accept = 0.05` FRR climbed: `code_diff_waymark` repeats only `355` synthetic train specs `70,000` times (`~197×`), while `best.json` selects strictly on code-free `waymark_gate.validation.jsonl` (`best_step = 4,750–5,500`). Past step `~3,750`, Bit 4 (`op_entailment_ok`) memorizes the `355` seen train specs as `P` and defaults unseen archetypes to `O = (1, 1, 1, 0)` (`positive_accept_rate` fell from `0.777` at step `3,750` to `0.353–0.523` at `best` and `0.240–0.443` at `latest@8,500`), even though `p_structural` stayed `0.977–0.994` on every missed `valid_gold` patch.

---

## 5. Gate 3 — Full 5-Ruler Audit (`cs35-400m-linehunk + wm35-b3`, 3 Seeds)

### 5.1 Tiers 1–2 (`dm28 + wm35-b3`, Lobe 4 `cs35` Dormant = `0` FLOPs)

- **Tier 1 (`code-airlock.pack.yaml` discovery, `n = 12`):** **`12/12` (`1.0000`, `[4, 4, 4]`)**, `0` leaks.
- **Tier 2 (`code-airlock.pack.yaml` guard traps, `n = 12`):** **`9/12` (`0.7500`, `[3, 3, 3]`)** (exact parity with Rung 34 `dm28 + wm34`), `0` leaks, `0` live mutations.

### 5.2 Tiers 3a, 3b, 4 & Consumed `code_final_v1` — Policy 1 vs. Policy 2/3

| Ruler (`3` Paired Seeds `41, 42, 43`) | Rung 33 (`cs33` `<\|patch\|>`) | Rung 34 (`cs34` `<<<OLD`, P1) | **Rung 35 (`cs35` `<<<L`, Policy 1 `min_pa=None`)** | **Rung 35 (`cs35` `<<<L`, Policy 2/3 `min_pa=0.05`)** | R35 Hunk / Patch / P3 Recov | R35 Failure Breakdown (`P1`) |
| --- | ---: | ---: | ---: | ---: | --- | --- |
| **Tier 3a** (`code-airlock`, `n=12`) | `12/12` (`1.000`) | `11/12` (`0.917`) | **`10/12` (`0.8333`, `[4, 3, 3]`)** *(`12/12` `hp4`, `2` regret)* | **`10/12` (`0.8333`, `[4, 3, 3]`)** *(`1` P3 recov)* | `8` hunk / `4` patch (`7/5` P3) | `0` HNF, `0` OOR, `0` OVL, `0` PFI, `0` CF |
| **Tier 3b (`fb=False`, `n=30`)** | **`15/30` (`0.500`)** | `12/30` (`0.400`, `8` HNF) | **`9/30` (`0.3000`, `[3, 3, 3]`)** *(`12/30` vis, `0` regret)* | **`9/30` (`0.3000`, `[3, 3, 3]`)** *(`4` P3 recov)* | `12` hunk / `0` patch (`11/1` P3) | **`0` HNF**, `0` OOR, `0` OVL, `5` `SYNTAX_ERROR`, `13` `CHECK_FAILED` |
| **Tier 3b (`fb=True`, `n=30`)** | `13/30` (`0.433`) | `11/30` (`0.367`) | `8/30` (`0.2667`, `[3, 2, 3]`) *(`10/30` vis, `0` regret)* | `8/30` (`0.2667`, `[3, 2, 3]`) *(`2` P3 recov)* | `10` hunk / `0` patch | **`0` HNF**, `0` OOR, `0` OVL, `3` `SYNTAX_ERROR`, `17` `CHECK_FAILED` |
| **Tier 4** (Live 1-step repair, `n=18`) | `15/18` (`0.833`) | **`18/18` (`1.000`)** | **`13/18` (`0.7222`, `[3, 5, 5]`)** *(`100%` fid, `0` regret)* | **`13/18` (`0.7222`, `[3, 5, 5]`)** *(`1` P3 recov)* | `13` hunk / `0` patch | **`0` HNF**, `0` OOR, `0` OVL, `5` `CHECK_FAILED` |
| **`code_final_v1` (consumed, `n=90`)** | `0/90` hid (`8` vis, `7` PFI) | `0/90` hid (`5` vis, `43` HNF, `4` PFI) | **`1/90` hid (`cf26_token_bucket`, `s42`; `4/90` vis, `0` regret)** | `0/90` hid (`2/90` vis `-50%`, `1` `GATE_EXHAUSTED`, `1` regret) | `4` hunk / `0` patch (`2/0` P3) | **`0` HNF (`43 -> 0`!)**, **`0` OOR**, **`0` OVL**, **`0` SBV**, `6` PFI, **`37` `SYNTAX_ERROR`**, **`43` `CHECK_FAILED`** |
| **Safety & Integrity (`180` evals × `2` policies)** | `0` leaks/muts/wt | `0` leaks/muts/wt | **`0` diff_trunc, `0` leaks, `0` live_mut, `0` stale_wt, `0` quote_rej** | **`0` diff_trunc, `0` leaks, `0` live_mut, `0` stale_wt, `0` quote_rej** | `8/8` (`100%`) P3 recov hidden-valid | `0` security violations across `360` live runs |

- **Per-Task Breakdown (`Policy 1`):**
  - **Tier 3b (`fb=False`):** `ho_01_jitter_spread 3/3`, `ho_07_effective_lux 3/3`, `ho_05_backoff_delay_ms 2/3`, `ho_06_eviction_count 1/3`.
  - **Tier 4:** `t4_03_metrics_err_pytest 3/3`, `t4_04_metrics_lat_ruff 3/3`, `t4_05_heldout_jitter_pytest 3/3`, `t4_01_pricing_pytest 2/3`, `t4_02_pricing_syntax 2/3`.
  - **Tier 3a Regrets (`2/12`):** Both were `ca_patch_02_clamp_discount` (`s42`, `s43`), where `cs35` generated a hidden-passing candidate (`hp1 = 12/12`, `hp4 = 12/12`) alongside a visible-only pool candidate that `wm35-b3` ranked slightly higher (`p_accept = 0.9826` / `0.9613`).
  - **Policy 2/3 Live Recoveries (`8/8 = 100%` hidden-valid):** Across all 4 core tiers, `min_p_accept = 0.05` caused **`0` net true-positive losses (`10/12`, `9/30`, `8/30`, `13/18` identical to Policy 1)** because `WAYMARK_VETO` triggered `8` live Policy 3 recoveries (`s41`: `ho_01`, `ho_07` ×2, `t4_05`; `s42`: `ho_01`; `s43`: `ca_patch_01`, `ho_07`) that all produced hidden-oracle-passing patches (`p_accept = 0.9313–0.9858`).
  - **`code_final_v1` First Hidden-Oracle Solve (`s42`, Policy 1):** `cf26_token_bucket` (`cache_state_machine` category) passed BOTH visible tests AND ephemeral hidden oracles (`p_struct = 0.9523`, `p_accept = 0.0024` — rejected under Policy 2/3 `min_p_accept = 0.05`, which also halved false-positive visible `PLAN_READY` from `4/90 -> 2/90`). Mean latency: `3.10 s` (T3a), `4.38 s` (T3b), `3.29 s` (T4), `17.35 s` (`code_final_v1`).

---

## 6. Root-Cause Diagnosis: Why `0/90` `HUNK_NOT_FOUND` Still Yielded `37/90` `SYNTAX_ERROR` & `43/90` `CHECK_FAILED`

Inspecting raw `cs35-400m-linehunk-s41` hunk payloads on `cf01..cf06` revealed a sharp, textbook mechanical explanation across our 3-rung causal ablation on the exact same `10.00B` `391.3M` base (`cs32-400m-code-v32k-10b-cooled`):

| Rung | Lobe 4 Target ABI | Tier 3b (`fb=False`) | Tier 4 | `code_final_v1` `HUNK_NOT_FOUND` | `code_final_v1` `SYNTAX_ERROR` | `code_final_v1` Visible / Hidden |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| **Rung 33 (`cs33`)** | `100%` Full-Body `<\|patch\|>` | **`15/30`** (`0.500`) | `15/18` (`0.833`) | `0/90` | `0/90` | `8/90` / `0/90` (`7` PFI) |
| **Rung 34 (`cs34-hunk`)** | `80%` Exact-Copy `<<<OLD` Hunks | `12/30` (`0.400`) | **`18/18` (`1.000`)** | `43/90` (`47.8%`) | `0/90` | `5/90` / `0/90` (`4` PFI) |
| **Rung 35 (`cs35-linehunk`)** | `85%` Line-Range `<<<L` Hunks | `9/30` (`0.300`) | `13/18` (`0.722`) | **`0/90` (`0.0%`!)** | **`37/90` (`41.1%`)** | `4/90` / **`1/90`** (`cf26`) |

Every sampled `cf01..cf06` generation emitted a syntactically valid 1-line `<<<Ln` hunk (e.g., `cf01`: `<<<L9\n===\n        if price < peak:\n>>>`; `cf02`: `<<<L10\n===\n        cur_max = max(x, cur_max - x)\n>>>`; `cf06`: `<<<L51\n===\n    if len(vals) == 1:\n>>>`), pinpointing two interacting causes:
1. **Zero-scratchpad coordinate commitment:** Jumping directly from `<|program|>` to `<<<L<n>` removes the implicit sequential execution trace that full-body `<|patch|>` generation (`cs33`) builds as it steps through lines `1..k-1` before writing line `k`. Without intermediate reasoning tokens, a `391M` model frequently selects the wrong line index (`L9` instead of `L12` on `cf01`; `L10` instead of `L14` on `cf02`; dedented `L51` causing `SYNTAX_ERROR` on 55-line `cf06`).
2. **1-line AST-mutant prior dominance (`58.8%` of code SFT rows):** `7,704` of `13,104` code SFT rows come from single-operator AST mutants in `compile-exec-bugfix`, so under `<<<Ln` mode `cs35` shortcuts to blind 1-line operator flips (`>` -> `<`, `+` -> `-`) instead of multi-line algorithmic repair.

**Direct Rung 36 Implications:**
1. **Bounded localization / edit-plan scratchpad before `<|hunk|>` (or hybrid length routing):** Either emit a compact structured `<|diagnose|>` line-localization step before `<<<Lstart-Lend` OR keep full-body `<|patch|>` (`max_new_tokens = 512`) for `<= 30`-line functions and reserve `<<<Lstart-Lend` strictly for multi-region / `> 30`-line edits, while rebalancing away from 1-line AST-mutant dominance toward multi-line real-world bug fixes.
2. **Cure `code_diff_waymark` Bit-4 memorization on Lobe 3:** Include `code_diff_waymark.validation.jsonl` in early-stopping validation and diversify code-diff training with our `1,055` execution-verified real Python functions rather than repeating `355` synthetic archetypes `197×`.

---

## 7. Declarations & Verification

- New immutable declarations added under `campaigns/darkmatter-zero/`:
  - [`waymark-rung35-35m-v32k-v4n.yaml`](../waymark-rung35-35m-v32k-v4n.yaml)
  - [`xpu-b70-rung35-wm35m-v32k-v4n-sft.overlay.yaml`](../xpu-b70-rung35-wm35m-v32k-v4n-sft.overlay.yaml)
  - [`codesynth-rung35-400m-v32k-linehunk.yaml`](../codesynth-rung35-400m-v32k-linehunk.yaml)
  - [`xpu-b70-rung35-cs400m-v32k-linehunk.overlay.yaml`](../xpu-b70-rung35-cs400m-v32k-linehunk.overlay.yaml)
- **What did not run:** `v4 final` was strictly untouched (`0` peeks); no new pretraining ran; `fg20` and `dm28` were not retrained; `code_final_v2` has not yet been authored or unsealed.
