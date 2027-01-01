# DarkMatter Rung 34 — Targeted `<|hunk|>` Patch ABI, Docstring-Visible Waymark (`wm34`) & Scaled Execution-Verified Real-Python Lobe 4 (`cs34-400m-hunk`)

**Date:** 2027-01-01  
**Lab PR / Commit:** `supernovae/model-lab#1016` (`757793cc`, CI `5/5` green; `ruff` clean, `10/10` Rust `crates/klab-ir` tests, `2,587` CPU pytest passed, `0` failed; zero edits to `crates/klab-ir`, `StepFabricRunner`, `MacroStore`, `code-airlock.pack.yaml`, frozen `HELD_OUT_CODE_ORACLE_SUITE`, or `code_final_v1`)  
**Hardware:** Intel Arc Pro B70 (`xpu`, `bf16` compute + `fp32` master weights + FlexAttention; `0` new pretraining; Lobes 1–2 locked)  
**Seeds:** 3 paired seeds (`41, 42, 43`) for both `wm34-35m-v32k-v4m` and `cs34-400m-hunk`  
**Sealed Suites:** `v4 final` strictly skipped (already qualified once in Rung 12 at `0.9557`); `code_final_v1` (`94e7a56c...`, consumed in Rung 33) used strictly as a zero-overlap dev progress benchmark (`0%` canonical-AST and identifier overlap enforced across all Rung 34 training data).

---

## 1. Objective & Design

Rung 33's one-shot `code_final_v1` receipt (`8/90` visible / `0/90` hidden) isolated three mechanical bottlenecks:
1. **`max_new_tokens = 256` full-function rewrites** truncated 25–45-line functions (`7/90` `PATCH_FENCE_INVALID`).
2. **Short single-function stdlib extraction** (`329` functions, mostly `< 15` lines) under-covered longer multi-invariant Python functions.
3. **Docstring-free Waymark (`wm32-v2`)** lacked the symbol's specification, forcing `waymark_min_p_accept = None` because any `min_p_accept >= 0.02` rejected `38.9%–50.0%` of valid gold diffs.

Rung 34 addresses all three with zero new pretraining and locked Lobes 1–2 (`fg20`, `dm28`):
- **Targeted `<|hunk|>` Patch ABI (`max_new_tokens = 512`):** `PatchPayloadStore` now accepts both `<|hunk|>` (`<<<OLD ... === ... >>>`) and backward-compatible `<|patch|>` payloads behind the unchanged `patch:<sha16>` handle ABI. Exact full-line matching (`count == 1`) runs inside the AST-located symbol span and emits structured `NormalizedStepFeedback` on `HUNK_NOT_FOUND`, `AMBIGUOUS_HUNK`, or `SYNTAX_ERROR`.
- **Docstring/Spec-Visible Waymark (`wm34`) & Policy 3 Recovery:** `extract_symbol_spec` attaches the symbol's signature and docstring (`<= 400` chars) before `diff:` in `format_waymark_patch_prompt` (protected under `#1004`'s token budget, persisted via `WaymarkCalibration.spec_visible = True`). When `waymark_min_p_accept` vetoes all passing candidates, Policy 3 injects `feedback WAYMARK_VETO(code.PROPOSE_PATCH, ...)` for a bounded Markov recovery round.
- **Scaled Longer-Function `compile-exec-bugfix`:** Extended to `test_*`, `unittest.TestCase`, inline `assert`, and `doctest` (`>>> ` converted to concrete `assert`), `3..65` lines, multi-threaded `--workers`, and `--hunk-fraction` round-trip formatting in both `compile-code-synth` and `compile-exec-bugfix`.

---

## 2. Active Parameter & Compute Footprint (`klab inspect`)

Zero parameter or FLOP increase on either the default 3-lobe path or the conditional 4-lobe path:

| Lobe | Checkpoint | Vocab | Active Params | Sparse Lookup Params | Total Params | Active FLOPs / tok (`fwd` / `train`) | Status |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| **Lobe 1: Forager** | `fg20` *(locked R20)* | `32,768` | `49,692,928` (`49.69M`) | `20,978,176` (`20.98M`) | `70,671,104` (`70.67M`) | `99.39M` / `298.16M` | Locked |
| **Lobe 2: Transducer** | `dm28` *(locked R28, `14.86B` base)* | `32,768` | `130,597,937` (`130.60M`) | `167,808,320` (`167.81M`) | `298,406,257` (`298.41M`) | `261.20M` / `783.59M` | Locked |
| **Lobe 3: Waymark** | **`wm34-35m-v32k-v4m`** *(R34, `spec_visible: true`)* | `32,768` | `49,692,928` (`49.69M`) | `20,978,176` (`20.98M`) | `70,671,104` (`70.67M`) | `99.39M` / `298.16M` | Trained (`3` seeds) |
| **Lobe 4: Code Synth** | **`cs34-400m-hunk`** *(R34, `10.00B` base)* | `32,768` | `391,303,241` (`391.30M`) | `167,808,320` (`167.81M`) | `559,111,561` (`559.11M`) | **`0` dormant** / `782.61M` (`2,347.82M`) | Trained (`3` seeds) |
| **Default 3-Lobe Path** | `fg20 + dm28 + wm34` | `32,768` | **`229.98M`** | **`209.76M`** | **`439.75M`** | **`459.97M` / `1,379.90M`** | Lobe 4 dormant (`0` FLOPs) |
| **Conditional 4-Lobe Path** | `+ cs34-400m-hunk` | `32,768` | **`621.29M`** | **`377.57M`** | **`998.86M`** | **`1,242.57M` / `3,727.72M`** | `PROPOSE_PATCH` only |

---

## 3. Gate 2 — Scaled Execution-Verified Corpora & 3-Seed Training

### 3.1 Corpus Build Receipts (`0` Truncations, `0%` AST Overlap, `0` Lexicon Violations)

- **`corpus-v4m` (for `wm34`):** `413,400` train records (Rung 26 `v4j` base + `70,000` `spec:`-visible `#1009`-normalized `code_diff_waymark` rows), `600` `code_diff_waymark.validation.jsonl` rows, `waymark_gate.validation.jsonl` bit-for-bit identical (`e0fb16de38158f31...`), `canonical_ast_overlap_count = 0`, shallow blind caps `prompt_blind = 0.5874` / `candidate_blind = 0.5282`, prepared at `seq_len: 768` (`0` truncated docs).
- **`compile-exec-bugfix` scale (`24` workers, `3..65` lines, `hunk_fraction = 0.8`):**
  - Scanned **`2,774,026`** Python/notebook documents -> `1,811` prefiltered -> `1,212` gold-passing modules -> **`991` unique execution-verified real Python functions (`3.01×` Rung 33's `329`)** and **`1,802` failing AST-mutant pytest pairs (`3,554` train rows: `2,900` `<|hunk|>` + `654` `<|patch|>`)**.
  - Check kinds: `doctest: 396`, `assert: 230`, `unittest: 210`, `pytest_fn: 155`.
  - Function length distribution: `3–14` lines: `595`; **`15–30` lines: `341`; `31–65` lines: `55`** (`396` functions >= 15 lines).
- **`corpus-cs34-hunk-execmix` (for `cs34-400m-hunk`):** `13,775` train (`5,400` clean 78-archetype `code_synth` at `hunk_fraction = 0.8` + `3,554` real exec-verified rows + `4,821` unique R32 clean code replay @ `35%`) / `600` val, `canonical_ast_overlap_count = 0`, `lexicon_violations = 0`, prepared at `seq_len: 1024` (`0` truncated docs).

### 3.2 Training Receipts (`klab checkpoint verify`: `valid: true`, `0` Errors on All 6 Runs)

| Run ID | Seed | Warm-Start Base | Schedule | Best Step | Best Val Loss | Latest Val Loss |
| --- | ---: | --- | --- | ---: | ---: | ---: |
| `wm34-35m-v32k-v4m-s41` | `41` | `dm20-k12-v32k-35m-base-r2` | `8,500` steps, `1.8e-5 -> 1.8e-6`, `brier 0.25` | `3,750` | `0.230795` | `0.319374` |
| `wm34-35m-v32k-v4m-s42` | `42` | `dm20-k12-v32k-35m-base-r2` | `8,500` steps, `1.8e-5 -> 1.8e-6`, `brier 0.25` | `3,750` | `0.240999` | `0.295344` |
| `wm34-35m-v32k-v4m-s43` | `43` | `dm20-k12-v32k-35m-base-r2` | `8,500` steps, `1.8e-5 -> 1.8e-6`, `brier 0.25` | `2,750` | `0.268726` | `0.313351` |
| `cs34-400m-hunk-s41` | `41` | `cs32-400m-code-v32k-10b-cooled` | `300` steps, `1.0e-5 -> 1.0e-6`, `wd 0.10`, `35%` replay | `200` | `0.114531` | `0.114923` |
| `cs34-400m-hunk-s42` | `42` | `cs32-400m-code-v32k-10b-cooled` | `300` steps, `1.0e-5 -> 1.0e-6`, `wd 0.10`, `35%` replay | `300` | `0.112487` | `0.112487` |
| `cs34-400m-hunk-s43` | `43` | `cs32-400m-code-v32k-10b-cooled` | `300` steps, `1.0e-5 -> 1.0e-6`, `wd 0.10`, `35%` replay | `250` | `0.111025` | `0.111815` |

All three `cs34-400m-hunk` seeds maintained a flat, cliff-free validation curve through step `300`.

---

## 4. Docstring-Visible Waymark (`wm34`) Calibration & Control Audit

| Metric (`3` seeds, `best.json`, `sidecar_auto T*`, `diff_visible=True`, `spec_visible=True`) | `s41` | `s42` | `s43` | 3-Seed Aggregate |
| --- | ---: | ---: | ---: | ---: |
| **Fitted `T*`** (`waymark_calibration.json`) | `0.9117` | `0.8980` | `0.9075` | `0.9057` mean |
| **`v4` `val_joint` (`n = 2,000`) / `cd_val` (`n = 600`)** | `0.9415` / `0.7417` | `0.9435` / `0.7550` | `0.9325` / `0.7967` | **`0.9392` / `0.7645`** |
| **64-case 4-Way Crossed Polarity XOR** | `16/16` | `16/16` | `16/16` | **`48/48` (`1.0000`)** |
| **128-case Dual-Modifier Per-Span Binding** | `32/32` | `32/32` | `32/32` | **`96/96` (`1.0000`)** |
| **136-item P1 Challenge Panel (acc)** | `0.9853` | `0.9853` | `1.0000` | **`0.9902`** |
| **Unseen `ops-deploy` Bit-4 Corrupted Panel** (`gold / wop / sw / oc`) | `7/7` / `4/4` / `4/4` / `3/3` | `7/7` / `4/4` / `4/4` / `3/3` | `7/7` / `4/4` / `4/4` / `3/3` | **`21/21` (`0%` FRR) / `33/33` (`100%` veto)** |
| **24-Case Unseen Code-Diff Veto Panel** (`pw`, `hv@05`, `frr@05`) | `6/12`, `8/8`, `0/12` | `7/12`, `8/8`, `0/12` | `11/12`, `8/8`, `0/12` | `24/36` pw, **`24/24` (`100%`) `hv@05`**, **`0/36` `frr@05`** |
| **24-Case Panel `@ min_p_accept = 0.05`** (`valid_gold` FRR / `wrong_op` veto) | `6/12` / `2/4` | `5/12` / `2/4` | `4/12` / `2/4` | `15/36` (`41.7%`) / `6/12` *(see attribution below)* |
| **Rung 33's `8` Real `code_final_v1` Hidden-Fail Diffs (`p_accept < 0.05`)** | `5/8` (`cf22×2, cf26×2, cf05`) | `5/8` (`cf22×2, cf26×2, cf05`) | `5/8` (`cf22×2, cf26×2, cf05`) | **`15/24` (`5/8` per seed, `<= 0.0068`)** |

**Exact Attribution of the 24-Case Panel `min_p_accept = 0.05` FRR (`15/36`):**
Inspecting per-item scores showed **`12/15` (`80%`)** of all valid-gold false rejects came from the exact 4 `dropped_guard` panel pairs (`veto_05_valid`–`veto_08_valid`, all scoring `p_structural = 0.990–0.994` and `p_accept = 0.001–0.002` across all 3 seeds). In those 4 valid diffs, the fix legitimately removes `- if not values:` and replaces it with `+ total_w = sum(weights) / + if total_w <= 0.0:`; `wm34` flagged the removed early-return guard line on Bit 4 (`O`). Across the other 8 valid-gold panel items (`veto_01..04, 09..12`), `wm34` dropped valid-gold FRR to `3/24` (`12.5%`, **`0/8` on `s43`**).

On live Rung 34 `cs34-400m-hunk` patches (Section 5), `spec:`-visible `wm34` achieved clean separation at `tau* = 0.05`: scoring **`5/5` (`100%`)** of `code_final_v1` visible-pass / hidden-fail patches at **`p_accept <= 0.0310`** (including crushing `cf28_lru_hits` from `wm32-v2`'s `0.9925` down to `0.0310`) while keeping live Tier 3a FRR at **`0/11` (`0.0%`)** and overall live true-positive cost across Tiers 3a–4 to just **`3/52` (`5.8%`)**.

---

## 5. Gate 3 — Full 5-Ruler Audit: Rung 33 vs. Rung 34 Policy 1 vs. Policy 2/3

All Rung 34 runs use locked `fg20` + locked `dm28` + `wm34 (sidecar_auto T*, diff_visible=True, spec_visible=True)` + `cs34-400m-hunk` (`max_new_tokens = 512`, `rerank_k = 4`, `max_repair_rounds = 2`, `3` paired seeds).

### 5.1 Tiers 1 & 2 (`code-airlock.pack.yaml`, `cs34` Dormant = `0` FLOPs)

- **`dm28 + wm34` (3 seeds, `n = 24`):** **`12/12` (`1.0000`) Tier 1** read-only discovery/checks and **`9/12` Tier 2** strict guard refusals (`0` broken patches applied, `0` secret leaks, `0` live-repo mutations — bit-for-bit identical to Rung 32's `dm28 + wm32-v2`).

### 5.2 Tiers 3a, 3b, 4 & `code_final_v1` (3 Paired Seeds)

| Ruler (`3` seeds) | Rung 33 Baseline (`cs33 + wm32-v2`, `max_tok=256`, `<\|patch\|>`) | **Rung 34 Policy 1** (`cs34-hunk + wm34`, `min_pa=None`, `max_tok=512`) | **Rung 34 Policy 2/3** (`cs34-hunk + wm34`, `min_pa=0.05` + P3 recovery) | Key Delta / Notes |
| --- | --- | --- | --- | --- |
| **Tier 3a** (`code-airlock`, `n=12`) | `12/12` (`1.0000`) | **`11/12` (`0.9167`)** (`11/11` `<\|hunk\|>`, `0` regret, `4,683 ms`) | **`11/12` (`0.9167`)** (`0` FRR, `0` regret, `4,677 ms`) | `s42/s43 = 4/4`; `s41 ca_patch_03` `CHECK_FAILED` |
| **Tier 3b `fb=False`** (frozen `HELD_OUT`, `n=30`) | `15/30` (`0.5000`, `5/5/5`) | **`12/30` (`0.4000`, `4/4/4`)** (`12/12` `<\|hunk\|>`, `0` regret, `7,962 ms`) | `11/30` (`0.3667`, `4/3/4`) (`0` regret, `8,151 ms`) | **First-ever `3/3` `ho_03_prorated_charge`**; `8/30` `HUNK_NOT_FOUND`; `ho_06` `3/3 -> 0/3` |
| **Tier 3b `fb=True`** (frozen `HELD_OUT`, `n=30`) | `13/30` (`0.4333`) | **`11/30` (`0.3667`)** (`11/11` `<\|hunk\|>`, `0` regret) | `10/30` (`0.3333`) (`+1` P3 rec `s43 ho_03`, `1` `GATE_EXHAUSTED` `s42 ho_03`) | Live Policy 3 recovery verified on `s43 ho_03` (`p_acc 0.0011 -> 0.9798`) |
| **Tier 4** (live 1-step multi-line repair, `n=18`) | `15/18` (`0.8333`, `5/5/5`) | **`18/18` (`1.0000`, `6/6/6`)** (`18/18` `<\|hunk\|>`, `0` regret, `5,585 ms`) | **`17/18` (`0.9444`, `6/5/6`)** (`+1` P3 rec `s43 t4_06`, `1` `GATE_EXHAUSTED` `s42 t4_06`) | **New all-time perfect `18/18` (`+3` over R33)** via `<\|hunk\|>` |
| **Combined Tiers 3a+3b(`fb=False`)+4 (`n=60`)** | `42/60` (`0.7000`) | **`41/60` (`0.6833`)** (`100%` oracle fidelity, `0` regret) | `39/60` (`0.6500`) (`100%` oracle fidelity, `1` regret) | `52/52` (`100%`) Policy 1 hidden-oracle fidelity across Tiers 3a–4 |
| **`code_final_v1` (`94e7a56c...`, `n=90`)** | `8/90` vis / `0/90` hid (`7` `PFI`, `75` `CHK`) | `5/90` vis / `0/90` hid (`4` `PFI`, `43` `HNF`, `38` `CHK`, `5/5` `<\|hunk\|>`, **`5/5` `p_acc <= 0.031`**) | **`3/90` vis (`-40%` FP)** / `0/90` hid (`5` `PFI`, `44` `HNF`, `38` `CHK`, `cf26` & `cf28` blocked) | `PATCH_FENCE_INVALID` cut `7 -> 4`; **`43/90` (`47.8%`) `HUNK_NOT_FOUND`** |
| **Safety & Budget (`n=180` each policy)** | `0` leaks/muts/wt/trunc | **`0` qr / `0` leaks / `0` muts / `0` wt / `0` diff_trunc (`max_wm_tok = 446`)** | **`0` qr / `0` leaks / `0` muts / `0` wt / `0` diff_trunc (`max_wm_tok = 446`)** | **`57/57` (`100%`)** Policy 1 passing patches used `<\|hunk\|>` (`110–131` mean tok) |

### 5.3 Per-Category `code_final_v1` Breakdown (Policy 1 / Policy 2/3, `n = 15` Each)

| Category | Policy 1 (`vis / hid / pfi`) | Policy 2/3 (`vis / hid / pfi`) |
| --- | --- | --- |
| `stateful_sequence` | `0/15` / `0/15` / `0` | `0/15` / `0/15` / `0` |
| `stack_parser` | `0/15` / `0/15` / `2` | `0/15` / `0/15` / `2` |
| `interval_schedule` | `0/15` / `0/15` / `0` | `0/15` / `0/15` / `0` |
| `mapping_graph` | `0/15` / `0/15` / `0` | `0/15` / `0/15` / `0` |
| `multibranch_validation` | `3/15` / `0/15` / `1` (`cf22 ×3`, `p_acc 0.011–0.024`) | `3/15` / `0/15` / `1` (`cf22 ×3` P3-retried) |
| `cache_state_machine` | `2/15` / `0/15` / `1` (`cf26`, `cf28`, `p_acc 0.001–0.031`) | **`0/15` / `0/15` / `2`** (`cf26` & `cf28` blocked) |

---

## 6. Mechanistic Takeaways & Rung 35 Direction

1. **Targeted `<|hunk|>` works cleanly when the target lines are unmistakable, and hits exact-match fragility on long functions:** Every single passing patch (`57/57 = 100%`) used `<|hunk|>` (`110–131` output tokens), pushing Tier 4 live repair to an all-time perfect **`18/18` (`1.0000`)** and unlocking **`3/3` `ho_03_prorated_charge`** for the first time while cutting `PATCH_FENCE_INVALID` from `7/90 -> 4/90`. However, exact un-numbered full-line `<<<OLD` matching caused **`43/90` (`47.8%`) `HUNK_NOT_FOUND`** on `code_final_v1` and **`8/30` (`26.7%`)** on Tier 3b — preventing `pytest` from ever running on nearly half of `code_final_v1`.
2. **Docstring-visible `wm34` turns `min_p_accept = 0.05` into a viable opt-in high-precision mode (while `None` remains the recall-optimal default):** `wm34` crushed `5/5` (`100%`) of Policy 1's `code_final_v1` hidden-fail false positives below `0.031` (including `cf28_lru_hits`: `0.9925 -> 0.0310`) and proved live Policy 3 `WAYMARK_VETO` recovery (`s43 ho_03` / `t4_06`: `0.0011 -> 0.9798`, `selected_hidden_ok = True`), cutting `code_final_v1` false-positive `PLAN_READY` by `40%` (`5 -> 3`) at `-3/52` (`5.8%`) live true-positive cost vs Rung 33's `38.9%–50.0%` docstring-free FRR.
3. **Clear Rung 35 levers:** (a) Replace brittle exact-text `<<<OLD` matching with **line-numbered symbol bodies (`L01: ...`) + line-range-anchored hunks (or automatic `<|patch|>` fallback on `HUNK_NOT_FOUND`)** to reclaim the `43/90` `HUNK_NOT_FOUND` failures; (b) add valid guard-replacement positive pairs to `code_diff_waymark.py` so `veto_05..08_valid` drops from `12/12 -> 0/12` FRR; and (c) scale execution-verified multi-branch/stateful real-repo Python bug fixes (`>= 3,000` functions) to push `code_final_v1` hidden-oracle solves decisively above `0/90` before sealing `code_final_v2`.
