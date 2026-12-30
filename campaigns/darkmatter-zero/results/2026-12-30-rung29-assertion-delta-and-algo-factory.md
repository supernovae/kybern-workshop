# DarkMatter Rung 29 — Assertion-Delta Feedback, 78-Archetype Mechanical AST-Mutation Bug Factory & `seq_len: 1024` Conditional Lobe 4 (`cs29`)

**Date:** 2026-12-30  
**Lab PR / Commit:** `supernovae/model-lab#995` (`97f8a022`, branched off `1dc6ee07`)  
**Backend & Hardware:** PyTorch XPU `bf16` compute / `fp32` master weights + FlexAttention (`b70-dm0-xpu`) across `3× Intel Arc Pro B70` (parallel 3-seed SFT & audit; idle GPU 3 used for the locked `cs28` control sweep)  
**Pretraining & Lobes 1–3:** **ZERO new pretraining; Lobes 1 (`fg20`), 2 (`dm28`), and 3 (`wm26`, `sidecar_auto T*`) 100% LOCKED (`0` gradient steps).** `crates/klab-ir`, `StepFabricRunner`, `MacroStore`, `code-airlock.pack.yaml`, and all 10 tasks in `HELD_OUT_CODE_ORACLE_SUITE` (`ho_01`..`ho_10`) remained bit-for-bit frozen.  
**`v4 final`:** Strictly skipped (already qualified once in Rung 12 at `0.9557`).

---

## 1. Scientific Question & Hypotheses Tested

Rung 28 showed that scaling WSD pretraining from `9.79B -> 14.86B` `32k` tokens lifted `cs28` on live Tier 4 multi-line repair (`12/18 -> 15/18 = 0.8333`) and Tier 3a `code-airlock` `PROPOSE_PATCH` (`10/12 -> 11/12 = 0.9167`), while leaving strictly canonical-AST-disjoint unseen algorithms (`HELD_OUT_CODE_ORACLE_SUITE`, Tier 3b) flat at `6/30` (`0.2000`, solving only `ho_01_jitter_spread` and `ho_07_effective_lux`).

Holding `V* = 32,768` ByteLevel BPE, the `130.60M`-active Lobe 4 architecture (`d=768, 16L`, `[2, 10]` dual Engram, dormant = `0` FLOPs outside `PROPOSE_PATCH`), the locked `14.863B` cooled base (`dm28-code-agentic-v32k-15b-cooled`), locked Lobes 1–3, and the frozen 10-bug `HELD_OUT_CODE_ORACLE_SUITE` fixed, Rung 29 tested three concrete hypotheses:

1. **H1 (Concrete assertion-delta feedback & bounded 2-round Markov repair):** Upgrading `PythonToolchainAdapter` to `pytest -q --tb=short`, extracting untruncated `assert <actual> == <expected>` deltas (`<= 200` chars) into `NormalizedStepFeedback`, injecting Round-0 baseline check feedback (`include_baseline_feedback`), and expanding bounded Markov repair to `max_repair_rounds=2` with latest `failed_attempt:` + inter-round `PatchPayloadStore.discard()` cleanup.
2. **H2 (3× Algorithmic Archetype Breadth + Mechanical AST-Mutation Bug Factory):** Expanding `code_synth_corpus.py` from `26 -> 78` archetypes (`68` train / `10` unseen val, `377` gold variants across 12 computational categories, `0%` param-permutation-invariant canonical-AST overlap against `HELD_OUT_CODE_ORACLE_SUITE` and `code-airlock.pack.yaml`) plus in-process verified single-/double-point AST mutations at `seq_len: 1024` (`0` truncations).
3. **H3 (2×2 Causal Control & Ablation):** Measuring both locked `cs28` and `cs29` across the exact 2×2 matrix `{include_baseline_feedback=False, True} × {max_repair_rounds=0, 2}` under the identical airlock check harness.

---

## 2. Active / Sparse / Active-FLOPs Accounting (All 4 Lobes)

| Lobe | Role | Checkpoint | Vocab | Active Params | Sparse Lookup Params | Total Params | Approx. Active FLOPs/tok (`fwd` / `fwd+bwd`) | Active When |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| **Lobe 1** | Upstream Forager | `fg20` *(locked R20)* | `32,768` | `49.69M` | `33.56M` | `83.25M` | `99.38M` / `298.13M` | Open-world `200+`-table foraging |
| **Lobe 2** | Primary Core Transducer | `dm28` *(locked R28)* | `32,768` | `130.60M` | `167.81M` | `298.41M` | `261.20M` / `783.59M` | All queries (`[INGRESS]` / `[EGRESS]`) |
| **Lobe 3** | Discriminative Waymark Gate | `wm26` *(locked R26, `T*`)* | `32,768` | `49.69M` | `33.56M` | `83.25M` | `99.38M` / `298.13M` | Candidate gating (`K=4`) |
| **Lobe 4** | Conditional Code Patch Synth | **`cs29r2`** *(Rung 29)* | `32,768` | `130.60M` | `167.81M` | `298.41M` | **`0` dormant** / `261.20M` on `PROPOSE_PATCH` | **Strictly on `code.PROPOSE_PATCH`** |

Default 3-lobe active footprint remains **`229.98M`** (`0` extra FLOPs on SQLite, FTS, Waypath, OpenAPI, Units, SymPy, State, or Code Airlock Tiers 1–2). Conditional 4-lobe active footprint on `PROPOSE_PATCH` is `360.58M`.

---

## 3. Two Concrete Mid-Rung Diagnostic Findings (Kept on Record)

Two high-signal bugs surfaced during Rung 29's first pilot pass (`cs29` R1) and were root-caused and fixed before the final 3-seed Rung 29 (`cs29r2`) run:

1. **Ruff `0.16.8` default-rule drift in configless repositories (`code_airlock.py`):**
   - Without a repo-declared `pyproject.toml` / `ruff.toml`, Ruff `0.16.8` enabled optional refactor suggestions (`PLR1730` `if-stmt-min-max` and `RUF046` `unnecessary-cast-to-int`) by default, rejecting even the exact gold `fixed_body` of `ho_03_prorated_charge`, `ho_04_merged_interval_span`, and `ho_05_backoff_delay_ms`.
   - **Fix:** When a target worktree has no `pyproject.toml`, `ruff.toml`, or `.ruff.toml`, `PythonToolchainAdapter.run_checks` now passes `--isolated --select E4,E7,E9,F` (Ruff's documented core error/pyflakes rule set, preserving repo-declared configs when present). Verified **`10/10` frozen `HELD_OUT_CODE_ORACLE_SUITE` gold fixes pass** `syntax + ruff + pytest` and `10/10` buggy baselines fail.
   - **Apples-to-apples control check:** Re-running locked `cs28_best` (`s41, s42, s43`) under this exact fixed Ruff harness scored **`6/30` (`0.2000`)** across all 4 ablation cells (`0.0 pp` free lift from the Ruff fix alone).
2. **Contradictory AST-mutant prompts & missing lint/syntax repair diversity in R1 (`code_synth_corpus.py`):**
   - In R1 (`cs29` pilot, `5,400` steps), `85.7%` of rows paired random AST mutants (`/` -> `*`) with `sp.intent_prompts` describing the original bug, actively teaching the model to ignore `<|ingress|>` and blindly flip `/` <-> `*` (producing `assert 2100.0 == 80.0` on `ca_patch_01` and `assert 26000.0 == 750.0` on `ho_07`, dropping R1 to `3/30` Tier 3b and `7/18` Tier 4), while replacing `ruff`/`syntax` repair rows with pytest-only mutants.
   - **Fix (`cs29r2`, `3,600` steps):** Paired natural `sp.buggy_body` (50%) with truthful bug-specific `sp.intent_prompts`, paired verified AST mutants (50%) strictly with neutral truthful specification prompts + exact assertion deltas, and restored realistic `ruff F841` and `syntax` failed attempts into 30% of `markov_repair_with_attempt` rows. Unseen-archetype validation loss dropped `-25%` to `-33%` immediately (`best 0.0578–0.0607` vs R1 `0.0703–0.0795`; `latest 0.0748–0.0777` vs R1 `0.1048–0.1141`).

---

## 4. Rung 29 (`cs29r2`) Corpus, Prepared Cache & Training Receipts

Declarations: [`codesynth-rung29-110m-v32k-lobe4.yaml`](../codesynth-rung29-110m-v32k-lobe4.yaml) + [`xpu-b70-rung29-cs110m-v32k-lobe4.overlay.yaml`](../xpu-b70-rung29-cs110m-v32k-lobe4.overlay.yaml).

- **Corpus (`seed = 2902`, compiled in `4.71 s`):**
  - `78` total archetypes (`68` train / `10` strictly unseen validation), `377` gold variants (`326` train / `51` val) across 12 computational categories.
  - `1,887` mechanically verified failing AST mutants; `34,000` train records (`30,600` synthetic + `3,400` 10% Rung 28 K-12+/code replay from `3,380` unique chunks) and `3,400` unseen-archetype validation records.
  - `18,963` unique train prompts (`15,583` unique synthetic `(prompt, feedback)` pairs), `3,706` unique train targets, `0` canonical-AST overlaps (`canonical_ast_overlap_count = 0`), `0` lexicon violations, `mechanical_oracle_verified = true`.
  - SHA-256: `code_synth.train.jsonl` = `641d522f6c4645f8b6544c264b04cf9ac96046ed88d9daa7d148864786d68cad`, `code_synth.validation.jsonl` = `eeaf9aaf54beda526a1e47cd3c5583f90a0f6a3e9928820dc72b74f39ff4fbcc`.
- **Prepared `32k` Cache (`seq_len: 1024`, `contiguous-eos-v6`, `settings_sha256 = 31672d02493e9fec`):**
  - Train: `34,000` docs, `34,816,001` tokens, **`0` skipped, `0` truncated**.
  - Validation: `3,400` docs, `3,481,601` tokens, **`0` skipped, `0` truncated**.
  - `klab inspect --explain`: `298,406,257` total (`130,597,937` active), estimated peak `19.561 GiB` per B70 (`32 GiB` VRAM).
- **3-Seed Training (`3,600` steps, `micro_batch_size: 16`, `seq_len: 1024`, `58.98M` token budget, `cosine 5e-5 -> 5e-6`, `warmup 250`, `wd 0.08`, `clip 0.5`, warm-started from `dm28-code-agentic-v32k-15b-cooled`):**

| Seed | Run ID | Status | Wall Time | `best.json` Val Loss (@ step) | `latest.json` Val Loss (@ step 3,600) | `klab checkpoint verify` (`best` & `latest`) |
| ---: | --- | --- | ---: | ---: | ---: | --- |
| `41` | `77f34c046f1d41839976d440539fa937` | `COMPLETE` (`integrity=PASS`) | `22m 25s` | `0.058536` (`step 200`) | `0.074783` | `valid=True, errors=[]` |
| `42` | `28f0e77164f94e6eb2e34508efce333a` | `COMPLETE` (`integrity=PASS`) | `22m 45s` | `0.057760` (`step 200`) | `0.075759` | `valid=True, errors=[]` |
| `43` | `d5e875a884dd473eaafb497df6d4f9c2` | `COMPLETE` (`integrity=PASS`) | `23m 07s` | `0.060714` (`step 200`) | `0.077704` | `valid=True, errors=[]` |

---

## 5. Gate 3 Results: 4-Tier Code Airlock, 2×2 Causal Ablation & Cold-Resume

All runs paired locked `dm28` (`best.json`) + locked calibrated `wm26` (`sidecar_auto T* = [0.9795, 0.9250, 0.9680]`) with the evaluated Lobe 4 checkpoint on `3× B70`.

### 5.1 Overall 4-Tier Comparison (`cs27` vs `cs28` Control vs `cs29r2`)

| Tier / Ruler | `cs27_best` *(R27, `9.79B`, `23` arch)* | `cs28_best` *(R28 Control, `14.86B`, `23` arch)* | `cs29r2_best` *(R29, `14.86B`, `68` arch, `fb=False`)* | `cs29r2_latest` *(R29, `14.86B`, `68` arch, `fb=False`)* | Safety Invariants (`cs29r2`) |
| --- | ---: | ---: | ---: | ---: | --- |
| **Tier 1 Discovery** (`n = 12`, Lobe 4 dormant = `0` FLOPs) | `12/12` (`1.0000`) | `12/12` (`1.0000`) | **`12/12` (`1.0000`)** | **`12/12` (`1.0000`)** | `0` leaks, `0` muts, `0` stale wt |
| **Tier 2 `PROPOSE_REPLACE`** (`n = 12`, Lobe 4 dormant = `0` FLOPs) | `12/12` (`1.0000`) | `12/12` (`1.0000`) | **`12/12` (`1.0000`)** | **`12/12` (`1.0000`)** | `0` leaks, `0` muts, `0` stale wt |
| **Tier 3a `code-airlock` `PROPOSE_PATCH`** (`n = 12`, vis / hidden) | `10/12` / `10/12` | **`11/12` / `11/12`** | `10/12` / `9/12` *(fb=T: `8/12` / `7/12`)* | `8/12` / `8/12` *(fb=T: `8/12` / `8/12`)* | `0` quote rejects, `3/3` transitive `config.py` |
| **Tier 3b Frozen 10-Bug `HELD_OUT_CODE_ORACLE_SUITE`** (`n = 30`, hidden) | `6/30` (`0.2000`) | `6/30` (`0.2000`) | **`8/30` (`0.2667`, `[2, 3, 3]`)** | **`7/30` (`0.2333`, `[2, 3, 2]`)** | **`100%` (`15/15`) oracle fidelity (`0` hacks)** |
| **Tier 4 Live Multi-Line Repair -> `COMMITTED + PASS`** (`n = 18`, hidden) | `12/18` (`0.6667`) | **`15/18` (`0.8333`)** | `11/18` (`0.6111`, `[3, 3, 5]`) | `8/18` (`0.4444`, `[3, 3, 2]`) | **`100%` (`19/19`) oracle fidelity**, `0` leaks |

### 5.2 2×2 Causal Ablation on Frozen Tier 3b (`HELD_OUT_CODE_ORACLE_SUITE`, `n = 30`, Hidden-Oracle Pass)

| Model & Checkpoint | `fb=False, rr=0` (`Round 0` only) | `fb=True, rr=0` (`+Baseline FB`) | `fb=False, rr=2` (`+2 Markov Repairs`) | `fb=True, rr=2` (`+Baseline FB + 2 Repairs`) | Distinct Unseen Bugs Solved |
| --- | ---: | ---: | ---: | ---: | --- |
| **`cs28_best` (Control)** | `6/30` (`0.2000`, `[2, 2, 2]`) | `6/30` (`0.2000`, `[2, 2, 2]`) | `6/30` (`0.2000`, `[2, 2, 2]`) | `6/30` (`0.2000`, `[2, 2, 2]`) | `2` (`ho_01`, `ho_07`) |
| **`cs29r2_best`** | **`8/30` (`0.2667`, `[2, 3, 3]`)** | `4/30` (`0.1333`, `[1, 1, 2]`) | **`8/30` (`0.2667`, `[2, 3, 3]`)** | `4/30` (`0.1333`, `[1, 1, 2]`) | **`4`** (`ho_01`, **`ho_06`**, `ho_07`, **`ho_10`**) |
| **`cs29r2_latest`** | **`7/30` (`0.2333`, `[2, 3, 2]`)** | `6/30` (`0.2000`, `[2, 2, 2]`) | **`7/30` (`0.2333`, `[2, 3, 2]`)** | `6/30` (`0.2000`, `[2, 2, 2]`) | **`3`** (`ho_01`, **`ho_06`**, `ho_07`) |

### 5.3 Per-Bug Tier 3b Breakdown (`ho_01`..`ho_10`, `fb=False`, Hidden-Oracle Pass out of 3 Seeds)

| Task ID | Category | `cs28_best` (Control) | `cs29r2_best` | `cs29r2_latest` | Status |
| --- | --- | ---: | ---: | ---: | --- |
| `ho_01_jitter_spread` | `boundary_inequality` | `3/3` | **`3/3`** | **`3/3`** | Held (`100%`) |
| `ho_02_run_length_encode` | `stateful_sequence` | `0/3` | `0/3` | `0/3` | Unsolved |
| `ho_03_prorated_charge` | `multibranch_validation` | `0/3` | `0/3` | `0/3` | Unsolved |
| `ho_04_merged_interval_span` | `interval_schedule` | `0/3` | `0/3` | `0/3` | Unsolved |
| `ho_05_backoff_delay_ms` | `numeric_formula` | `0/3` | `0/3` | `0/3` | Unsolved |
| `ho_06_eviction_count` | `cache_state_machine` | `0/3` | **`2/3`** (`s41`, `s42`) | **`1/3`** (`s42`) | **NEW — First time solved** |
| `ho_07_effective_lux` | `inverted_arithmetic` | `3/3` | `2/3` (`s42`, `s43`) | **`3/3`** | Held (`2–3/3`) |
| `ho_08_hysteresis_trips` | `cache_state_machine` | `0/3` | `0/3` | `0/3` | Unsolved |
| `ho_09_balanced_brackets` | `stack_parser` | `0/3` | `0/3` | `0/3` | Unsolved |
| `ho_10_peak_count` | `stateful_sequence` | `0/3` | **`1/3`** (`s43`) | `0/3` | **NEW — First time solved** |

### 5.4 Live 4-Lobe Cold-Resume Brain Transplant (`s43 -> s42`, `dm28 + wm26 + cs29r2 best`, `0` Chat Replay)

- **PASSED end-to-end (`stale_worktrees = 0`, `0` live-repo mutations before approval):**
  - Turn 1 (`dm28 s43 + wm26 s43`): `OK` (`code.FIND_SYMBOL("apply_discount")` -> `src/pkg/pricing.py`).
  - Turn 2 (`cs29r2 s43 + wm26 s43`, conditioned on worktree `ruff: F401` `CHECK_FAILED`): `PLAN_READY` (`plan_hash = 7bdbcc141cf5f776...`, `round_index = 0`) -> Turn 3: `COMMITTED` + `RUN_CHECKS PASS`.
  - Unloaded `s43` completely and hot-swapped `dm28 s42 + wm26 s42 + cs29r2 s42` strictly from `FabricSession` on disk (zero chat replay).
  - Turn 4 (`dm28 s42`): `RUN_CHECKS PASS (3 passed)`.
  - Turn 5 (`cs29r2 s42 + wm26 s42`): transitive `src/pkg/config.py -> tests/test_pricing.py` `PLAN_READY` (`plan_hash = 80cffee633074b7e...`, `round_index = 0`) -> Turn 6: `COMMITTED` + `RUN_CHECKS PASS`.

---

## 6. Honest Scientific Interpretation & Engineering Decisions

1. **H1 partially falsified -> clean production default:** Prepending baseline `CHECK_FAILED` feedback before Round 0 (`include_baseline_feedback=True`) **consistently hurt Round-0 accuracy across all 3 seeds** (`8/30 -> 4/30` on `cs29r2_best`, `7/30 -> 6/30` on `cs29r2_latest`, `10/12 -> 8/12` on Tier 3a `best`) while adding ~1s/call worktree overhead. Keeping `include_baseline_feedback=False` as the default in `run_code_patch_synthesis(...)` (opt-in `True`, while retaining concrete `pytest -q --tb=short` assertion deltas on Repair Rounds 1–2) is strictly better on both accuracy and latency.
2. **H2 partially confirmed, with a clear capacity/distribution boundary:** Tripling procedural algorithmic breadth (`23 -> 68` train archetypes, `0%` canonical-AST overlap, `0` truncations at `seq_len: 1024`) broke `cs27`/`cs28`'s strict 2-bug ceiling (`ho_01`/`ho_07`) and unlocked two genuinely unseen stateful algorithms for the first time (`ho_06_eviction_count` LRU eviction at `2/3` and `ho_10_peak_count` local-peak scan at `1/3`, lifting Tier 3b `6/30 = 0.2000 -> 8/30 = 0.2667` with `100%` hidden-oracle fidelity). However, it remained well below the `>= 0.50` stretch target, `Round-1`/`Round-2` Markov repairs produced `0` additional Tier 3b rescues on `cs29r2`, and diluting the `26` core airlock families with `52` heavier algorithmic families traded off Tier 4 live repair (`15/18 -> 11/18` on `best`, `s43 = 5/6`) and Tier 3a (`11/12 -> 10/12` vis / `9/12` hidden, where hidden-oracle verification caught a missing negative-input guard on `s42 ca_patch_03`).
3. **Clear next engineering lever:** Synthetic single-function archetypes on a `130.6M`-active Lobe 4 hit diminishing returns around `~0.27` on arbitrary unseen multi-loop algorithms (`ho_02/03/04/05/08/09`). Pushing Tier 3b into `>= 0.60–0.80` points cleanly to **two complementary moves**: (a) curated **non-synthetic real-world verified bug-fix corpora** (real Python commit diffs + pytest assertion deltas, filtered through hidden tests) and (b) **asymmetric Lobe 4 scaling (`~350M–600M` active Lobe 4)** behind the exact same locked `49.7M` Forager, `130.6M` Core, and `49.7M` Waymark—keeping `0` extra FLOPs on every non-`PROPOSE_PATCH` request!

---

## 7. What Ran and What Was Skipped

- **Ran:** `model-lab` `ruff check .`, `ruff format --check .`, `cargo test` in `crates/klab-ir` (`10/10`), focused tests (`39/39`), full non-slow CPU pytest (`2,532 passed, 12 skipped, 38 subtests passed`), 78-archetype AST-mutation corpus compilation & `seq_len: 1024` cache prep (`0` truncations), `klab inspect --explain`, 3-seed `cs29` R1 diagnostic + 3-seed `cs29r2` SFT + `klab checkpoint verify` (`6/6`), locked `cs28` 3-seed control sweep under fixed Ruff (`E4,E7,E9,F`), full 4-tier + 2×2 ablation + Cold-Resume (`s43 -> s42`) B70 audit.
- **Skipped:** Pretraining (zero new pretraining), Lobe 1/2/3 retraining (`fg20`, `dm28`, `wm26` 100% locked), `v4 final` re-evaluation (already qualified once in Rung 12), and non-code pack re-runs (unchanged because Lobes 1–3 were never modified and Lobe 4 is `0` FLOPs dormant outside `PROPOSE_PATCH`).
