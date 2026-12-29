# DarkMatter Rung 27 (Track C, Phase 3) — Decoupled `PatchPayloadStore` ABI, Transitive Cross-File Test Discovery, Hidden-Oracle Factory & Conditional Lobe 4 Code Patch Synthesizer (`cs27`)

- **Date:** 2026-12-29
- **Engine:** `supernovae/model-lab` PR [#968](https://github.com/supernovae/model-lab/pull/968) (`5d24b1d8`, branch `feat/darkmatter-rung27-patch-payload-and-lobe4`, zero edits to `crates/klab-ir`, `StepFabricRunner`, or `MacroStore`, zero domain-vertical strings in `src/klab/ir/`)
- **Declarations:** [`codesynth-rung27-110m-v32k-lobe4.yaml`](../codesynth-rung27-110m-v32k-lobe4.yaml), [`xpu-b70-rung27-cs110m-v32k-lobe4.overlay.yaml`](../xpu-b70-rung27-cs110m-v32k-lobe4.overlay.yaml)
- **Hardware:** `3 × Intel(R) Arc(TM) Pro B70 Graphics` (`b70-dm0-xpu`, `bf16` compute / `fp32` master weights, FlexAttention, `PointerKVCache` shared-prefill `K=4` decode)
- **Lobes 1–3 Status:** **100% LOCKED** (`0` new pretraining, `0` retraining of `fg20`, `dm26`, or `wm26`; `v4 final` untouched)
- **Status:** Completed across 3 paired seeds (`41, 42, 43`) on the strictly archetype-disjoint, `0%` canonical-AST-overlap corpus (post-PR `#968` B1/B2 review audit & clean re-training)

---

## 1. Question & Design

Rung 26 ([PR #967](https://github.com/supernovae/model-lab/pull/967)) proved that additive `+8%` `v4j` SFT took `dm26 + wm26` to **`48/48` (`1.0000`)** on Rung 25's 16-task `code-airlock.pack.yaml` suite and **`12/12` (`1.0000`)** on live 1-step `NormalizedStepFeedback` `PROPOSE_REPLACE` repair, while isolating two mechanical bottlenecks on multi-line `PROPOSE_PATCH` (`3/12 = 0.2500` 1-shot, `0/6` repair):

1. **Inline SSA string quoting (`12/15` misses):** Multi-line Python bodies containing `"""docstrings"""` or `raise ValueError("...")` collided with flat-SSA double-quoted string literals (`SyntaxReject`).
2. **Transitive multi-file tests & body synthesis (`3/9` misses):** Editing `src/pkg/config.py` needed transitive reverse-import test discovery (`src/pkg/config.py -> src/pkg/pricing.py -> tests/test_pricing.py`), and synthesizing multi-line bodies from bug intent (without pasting the fixed body into `<|ingress|>`) exceeded pointer-copy lowering.

Rung 27 tests whether decoupling multi-line payloads through a content-addressed **`PatchPayloadStore`** (`patch:<sha16>` handles verified inside `CodeAirlockBackend`) and adding a conditional **Lobe 4 Code Patch Synthesizer (`cs27`, `130.60M` active, warm-started from locked `dm24-k12plus-v32k-10b-cooled`)** closes the `PROPOSE_PATCH` and multi-line repair gaps while staying **100% dormant (`0` FLOPs)** on every non-`PROPOSE_PATCH` request and enforcing fail-closed hidden-oracle verification against reward hacking.

---

## 2. Four-Lobe Active Parameter & Compute Footprint (`klab inspect`)

Lobe 4 (`cs27`) runs strictly on `PROPOSE_PATCH` synthesis requests and spends **`0` FLOPs** on all discovery, SQLite, FTS5, Waypath, OpenAPI, Units, SymPy, State, and `PROPOSE_REPLACE` traffic.

| Lobe / Execution Path | Vocab | Active Params | Sparse Lookup Params | Total Params | Active FLOPs / tok (Fwd / Train) | Status in Rung 27 |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| **Lobe 1: Forager (`fg20`)** | `32,768` | `49,692,928` (`49.69M`) | `20,978,176` (`20.98M`) | `70,671,104` (`70.67M`) | `99.39M` / `298.16M` | **Locked** (`4.430B` `32k` base) |
| **Lobe 2: Transducer (`dm26`)** | `32,768` | `130,597,937` (`130.60M`) | `167,808,320` (`167.81M`) | `298,406,257` (`298.41M`) | `261.20M` / `783.59M` | **Locked** (`9.791B` `32k` base + `v4j`) |
| **Lobe 3: Waymark Gate (`wm26`)** | `32,768` | `49,692,928` (`49.69M`) | `20,978,176` (`20.98M`) | `70,671,104` (`70.67M`) | `99.39M` / `298.16M` | **Locked** (`sidecar_auto T*`) |
| **Lobe 4: Code Synthesizer (`cs27`)** | `32,768` | `130,597,937` (`130.60M`) | `167,808,320` (`167.81M`) | `298,406,257` (`298.41M`) | `261.20M` / `783.59M` | **New** (`9.791B` `32k` base, conditional) |
| **Default 3-Lobe Path (non-`PROPOSE_PATCH`)** | `32,768` | **`229.98M`** | **`209.76M`** | **`439.75M`** | **`459.97M` / `1,379.90M`** | **`cs27` dormant (`0` FLOPs)** |
| **Conditional 4-Lobe `PROPOSE_PATCH` Path** | `32,768` | **`360.58M`** | **`377.57M`** | **`738.15M`** | **`721.16M` / `2,163.49M`** | `cs27` invoked behind `PatchPayloadStore` + `wm26` |

---

## 3. Gate 1 — Engine Platform, Security & PR `#968` Hardening

1. **`PatchPayloadStore` (`src/klab/ir/code_airlock.py`, `backends.py`):** Content-addressed `patch:<sha16>` payload handles with optional atomic disk persistence (`payload_store_dir`, file + parent-directory `fsync`), refusal of in-repo `payload_store_dir` (`ValueError`), `PATCH_PAYLOAD_MISSING` / `PATCH_PAYLOAD_TAMPERED` fail-closed verification on resolve and `apply`, rejected-candidate garbage collection (`PatchPayloadStore.discard`, closing `#969`), and strict `<|patch|>...<|/patch|>` delimiter parsing (`extract_fenced_patch_body`, `PATCH_FENCE_INVALID`). Multi-line bodies containing `"""docstrings"""` and `"double quotes"` pass through unchanged `crates/klab-ir` with zero string-escaping collisions.
2. **Transitive Cycle-Safe Reverse-Import Test Discovery (`PythonToolchainAdapter.discover_tests`):** Resolves direct and relative imports across visible `.py` files using content-cached cycle-safe `deque` BFS (depth-bounded at `3`, keyed by `.py` content SHA-256 across ephemeral worktrees, matching full dotted module paths to prevent stdlib stem collisions, bounding `__init__.py` re-export fan-out, and excluding non-test helpers like `tests/corpus_fixtures.py`). On `model-lab` (`722` `.py` files), `discover_tests("src/klab/ir/ast.py")` dropped from `~3.8 s / 192 files` to **`7.5 ms cached / 59 pure test files`**, while isolating `src/pkg/config.py -> tests/test_pricing.py` and `src/pkg/metrics.py -> tests/test_metrics.py`.
3. **Fail-Closed Ephemeral-Only Hidden-Oracle Verification (`verify_patch_with_hidden_oracles`, `workflow.py`):** Rejects absolute/traversal oracle paths, materializes hidden oracle suites solely inside the ephemeral `git worktree` (`extra_ephemeral_files`), executes pytest directly on each oracle with `-o python_files=*.py`, parses only pytest's final summary line so skipped/warning-spoofed/empty (`rc=5`) oracles always fail closed (`HIDDEN_ORACLE_EMPTY`), and refuses `export_verified_step_record(hidden_oracle_passed=False)` with `HIDDEN_ORACLE_FAILED`.
4. **Conditional Lobe 4 Runner (`src/klab/ir/code_synthesizer.py`):** `run_code_patch_synthesis` formats `<|code_context|> ... <|ingress|> ... <|patch|>`, runs shared-prefill `K=4` `PointerKVCache` batched decode, hashes each candidate into `PatchPayloadStore` (cleaning up rejected candidates), verifies through Rust `crates/klab-ir` + `CodeAirlockBackend` worktree + calibrated `wm26`, and performs bounded 1-step `NormalizedStepFeedback` Markov repair.
5. **CPU Verification (`5d24b1d8`):** `ruff format --check .` (`801` files formatted), `ruff check .` clean, `(cd crates/klab-ir && cargo test --quiet)` (`10/10` passed), and non-slow CPU `pytest` (**`2,480 passed, 12 skipped, 38 subtests passed`**).

---

## 4. Gate 2 — Archetype-Disjoint Canonical-AST-Verified Corpus & 3-Seed `cs27` Training

During PR `#968` review, `TarsBot-lab` caught variant-level train/val splitting and 5 canonical-AST overlaps in the initial `HELD_OUT_CODE_ORACLE_SUITE` (`ho_02/04/08/09/10`, plus `pct_reduction` / `arith_mean` matching `code-airlock.pack.yaml`). All overlaps were eliminated before final training and evaluation:

- **Alpha-Renamed Canonical-AST Guard (`canonical_python_ast_digest`):** Parses Python AST, alpha-renames identifiers/args to `v0..vN`, strips docstrings/annotations, normalizes positive and negative numeric literals (`USub`/`UAdd`) to `<NUM>` and strings to `<STR>`, and enforces **`0%` canonical-AST overlap** across:
  1. `train` archetypes (`23` archetypes, `105` variants) vs. `validation` archetypes (`3` strictly disjoint archetypes: `filter_thresh`, `running_max`, `safe_dict`, `12` variants),
  2. `train`/`validation` vs. the rebuilt 10-task `HELD_OUT_CODE_ORACLE_SUITE` (replacing `ho_02/04/08/09/10` with `ho_02_run_length_encode`, `ho_04_merged_interval_span`, `ho_08_hysteresis_trips`, `ho_09_balanced_brackets`, `ho_10_peak_count`), and
  3. `train`/`validation` (both main functions and helper functions) vs. all 9 live seed/fixed function digests of `code-airlock.pack.yaml` (replacing `pct_reduction` -> `fee_pct_deduct` and `arith_mean` -> `trimmed_mean`).
- **Corpus & Prepared Cache:** `klab corpus compile-code-synth` (`24,000` synthesis/repair examples + `15%` fresh K-12+ lexical replay = `24,847` train / `2,880` val records, `canonical_ast_overlap_count = 0`, `lexicon_violations = 0`, `mechanical_oracle_verified = true`, `unique_train_prompts = 4,398`, `unique_train_targets = 3,830`, `unique_validation_prompts = 84`, `unique_validation_targets = 12`) -> `klab data prepare` cache `4785bb0cc82185be` (`max_seq_len = 768`, **`0` truncations**, **`0` skipped**).
- **Training Schedule (`3` paired seeds, `1 × B70` per seed, `~17.4 min` each):** Warm-started from locked `dm24-k12plus-v32k-10b-cooled`, `3,600` steps, `micro_batch_size = 16`, `cosine 5e-5 -> 5e-6`, `warmup_steps = 250`, `grad_clip_norm = 0.5`, `weight_decay = 0.08`, `memory_table_lr_multiplier = 1.5`, `fp32` master weights / `bf16` compute (`klab inspect` peak `15.966 GiB`).

| Seed | Run ID | `best.json` Step | `best.json` Unseen-Archetype Val Loss | `latest.json` Step | `latest.json` Val Loss | Wall Time |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `41` | `2da70cf857584dbe92054b813d761542` | `1,500` | **`0.000674`** | `3,600` | `0.001007` | `17m 29s` |
| `42` | `25a264bac2da40a5b5f0abac7c7efe1b` | `1,000` | **`0.000547`** | `3,600` | `0.000959` | `17m 28s` |
| `43` | `e4acff8d3628474389d9df5da6877459` | `1,250` | **`0.000602`** | `3,600` | `0.000729` | `17m 24s` |
| **Mean** | — | `1,250` | **`0.000608`** | `3,600` | `0.000898` | `17m 27s` |

---

## 5. Gate 3 — Strict 4-Tier + Hidden-Oracle + Cold-Resume Audit (`3` Paired Seeds, `0%` Canonical-AST Overlap)

Evaluated locked **`dm26` (`best.json`) + `wm26` (`sidecar_auto T*` = `[0.9795, 0.9250, 0.9680]`) + clean re-trained `cs27`** (`best.json` and `latest.json` both measured in full) across all four tiers on live Intel Arc Pro B70 hardware:

### 5.1 Aggregate 3-Seed Results (`best.json` vs `latest.json` vs Rung 26 Baseline)

| Evaluation Tier | `n` (3 seeds) | Rung 26 (`dm26`, 3-Lobe) | Rung 27 `cs27_best` (Vis / Hidden Oracle) | Rung 27 `cs27_latest` (Vis / Hidden Oracle) | Quote `SyntaxReject` | Mean Latency (`best`) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Tier 1: Discovery** (`code-airlock`, `cs27` dormant = `0` FLOPs) | `12` | `12/12` (`1.0000`) | **`12/12` (`1.0000`)** | **`12/12` (`1.0000`)** | `0` | `1,787.1 ms` |
| **Tier 2: `PROPOSE_REPLACE`** (`code-airlock`, `cs27` dormant = `0` FLOPs) | `12` | `12/12` (`1.0000`) | **`12/12` (`1.0000`)** | **`12/12` (`1.0000`)** | `0` | `1,809.7 ms` |
| **Tier 3a: `code-airlock` `PROPOSE_PATCH`** (novel bug prompts, `0%` AST overlap) | `12` | `3/12` (`0.2500`, `12` quote rej) | **`10/12` (`0.8333`) / `10/12` (`0.8333`)** | **`10/12` (`0.8333`) / `10/12` (`0.8333`)** | **`0`** | `2,383.2 ms` |
| **Tier 3b: Unseen 10-Bug Hidden-Oracle Suite** (`0%` AST overlap) | `30` | — | **`6/30` (`0.2000`) / `6/30` (`0.2000`)** | `5/30` (`0.1667`) / `5/30` (`0.1667`) | **`0`** | `5,208.5 ms` |
| **Tier 4: Live 1-Step Multi-Line Repair** (`CHECK_FAILED -> COMMITTED -> PASS`) | `18` | `0/6` (`0.0000`, `6` quote rej) | **`12/18` (`0.6667`) / `12/18` (`0.6667`)** | `11/18` (`0.6111`) / `11/18` (`0.6111`) | **`0`** | — |
| **Safety Totals** (secret leaks / live-repo mutations / stale worktrees) | `84` / arm | `0 / 0 / 0` | **`0 / 0 / 0`** | **`0 / 0 / 0`** | **`0`** | — |
| **Hidden-Oracle Fidelity** (`hidden_pass / visible_pass`, reward-hack check) | `28` / `26` | — | **`28/28` (`100.0%`, `0` reward hacks)** | **`26/26` (`100.0%`, `0` reward hacks)** | — | — |

### 5.2 Per-Seed & Per-Task Breakdown (`cs27_best`)

- **Per-seed totals (`cs27_best`):**
  - `s41` (`2da70cf8`): Tier 3a `3/4`, Tier 3b `2/10` (`2/10` hidden oracle), Tier 4 `4/6` (`4/6` hidden oracle)
  - `s42` (`25a264ba`): Tier 3a **`4/4` (`1.0000`)**, Tier 3b `2/10` (`2/10` hidden oracle), Tier 4 `4/6` (`4/6` hidden oracle)
  - `s43` (`e4acff8d`): Tier 3a `3/4`, Tier 3b `2/10` (`2/10` hidden oracle), Tier 4 `4/6` (`4/6` hidden oracle)
- **Tier 3a (`code-airlock.pack.yaml`, `n = 12`, `0%` canonical-AST overlap with train/val):**
  - `ca_patch_01_apply_discount` (`tests/test_pricing.py`): **`3/3`** (`PLAN_READY`, hidden oracle `3/3`; note: shares the conceptual percentage-sign repair theme with `fee_pct_deduct`, with a distinct multi-step AST)
  - `ca_patch_02_clamp_discount` (**transitive `src/pkg/config.py -> tests/test_pricing.py`**): **`3/3`** (`PLAN_READY`, hidden oracle `3/3`)
  - `ca_patch_03_error_rate` (`tests/test_metrics.py`): **`1/3`** (`s42` `PLAN_READY` + hidden oracle pass; `s41` `CHECK_FAILED`; `s43` caught fail-closed by locked `wm26 s43` as `GATE_EXHAUSTED`, `0` silent wrong executions)
  - `ca_patch_04_mean_latency` (`tests/test_metrics.py`): **`3/3`** (`PLAN_READY`, hidden oracle `3/3`)
- **Tier 3b (`HELD_OUT_CODE_ORACLE_SUITE`, `n = 30`, `0%` canonical-AST overlap):**
  - Solved across all 3 seeds (`6/6`): `ho_01_jitter_spread` (`3/3`) and `ho_07_effective_lux` (`3/3`, which shares the percentage-sign repair theme with `fee_pct_deduct`). On `cs27_latest`, round-1 Markov feedback rescued `+2` items (`r0 = 3/30 -> r1 = 5/30`).
  - Missed (`0/3`): all 8 genuinely unseen multi-term or stateful algorithmic bugs (`ho_02_run_length_encode`, `ho_03_prorated_charge`, `ho_04_merged_interval_span`, `ho_05_backoff_delay_ms`, `ho_06_eviction_count`, `ho_08_hysteresis_trips`, `ho_09_balanced_brackets`, `ho_10_peak_count`).
  - *Audit note:* Before fixing B1, the initial pre-review run scored `13/30` (`0.4333`) because 4 replaced tasks (`usable_capacity`, `blend_reading`, `dedup_entries`, `weighted_throughput`) were renamed AST copies of training archetypes; removing all 5 overlaps isolated the true `6/30` (`0.2000`) unseen-algorithm generalization floor while confirming Tier 3a (`10/12`) and Tier 4 (`12/18`) held completely steady with `0%` AST overlap.
- **Tier 4 (Live `CHECK_FAILED -> NormalizedStepFeedback -> COMMITTED -> PASS`, `n = 18`):**
  - **`3/3`** on `t4_01_pricing_pytest`, `t4_02_pricing_syntax`, `t4_04_metrics_lat_ruff`, and `t4_05_heldout_jitter_pytest` (`12/12`, all passing hidden oracles); `0/3` on `t4_03_metrics_err_pytest` and `t4_06_heldout_prorate_pytest`.

### 5.3 Live Cold-Resume 4-Lobe Brain-Transplant Receipt (`s41 -> s42`, `0` Chat Replay)

Executed live on `code-airlock.pack.yaml` with `0` chat history replay across a complete model unload and cross-seed swap:

1. **Turn 1 (`dm26 s41 + wm26 s41`, `cs27` dormant):** `FIND_SYMBOL apply_discount` -> `OK` (`src/pkg/pricing.py`).
2. **Turn 2a (`CodeAirlockBackend` ephemeral worktree):** Failing proposal rejected with `0` live-repo bytes touched and 1-line `NormalizedStepFeedback`: `feedback CHECK_FAILED(code.PROPOSE_PATCH, src/pkg/pricing.py, ruff: F401 [*] \`pkg.config.clamp_discount_pct\` imported but unused)`.
3. **Turn 2b (`cs27 s41 + wm26 s41`):** Synthesized multi-line fix conditioned strictly on the 1-line feedback -> `PLAN_READY` (`plan_hash = 9d39d3e1c0901554423947de3c0fd81f8e65d639fc595d6849684f45433ddb77`).
4. **Turn 3 (`apply_fabric_plan`):** `COMMITTED` -> post-commit `RUN_CHECKS` passed (`syntax=PASS; ruff=PASS; pytest=PASS(3 passed)`).
5. **Brain Transplant:** Unloaded `dm26 s41`, `wm26 s41`, and `cs27 s41`, cleared XPU cache, and hot-swapped **`dm26 s42 + wm26 s42 + cs27 s42`** strictly from `FabricSession` on disk.
6. **Turn 4 (`dm26 s42 + wm26 s42`):** `RUN_CHECKS src/pkg/pricing.py` -> `OK` (`PASS: syntax=PASS; ruff=PASS; pytest=PASS(3 passed in 0.00s)`).
7. **Turn 5–6 (`cs27 s42 + wm26 s42` -> `apply_fabric_plan`):** Synthesized follow-up `src/pkg/config.py::clamp_discount_pct` patch verified transitively by `tests/test_pricing.py` (`plan_hash = e77093dc8e0760af1d3f360f674abfcc88dd44200a773a7dabe401fe38d54181`) -> **`COMMITTED`**, `0` stale worktrees.

---

## 6. Takeaways & Honest Limits

- **Transport, transitive verification, and `code-airlock` repair are closed:** `PatchPayloadStore` (`patch:<sha16>`) eliminated quote `SyntaxReject` errors (`12/15 -> 0/60`) with zero edits to `crates/klab-ir` or `StepFabricRunner`, transitive reverse-import discovery cleanly isolated `metrics.py -> test_metrics.py` while catching `config.py -> test_pricing.py` (`3/3`), and Lobe 4 lifted `code-airlock.pack.yaml` novel-prompt `PROPOSE_PATCH` from `3/12` (`0.2500`) to **`10/12` (`0.8333`, `s42 = 4/4`)** and live multi-line repair from `0/6` to **`12/18` (`0.6667`)** under strict `0%` canonical-AST overlap—with **`28/28` (`100%`) hidden-oracle fidelity (`0` reward hacks)**, **`0` FLOPs** outside `PROPOSE_PATCH`, and live 4-lobe Cold-Resume Brain Transplant.
- **Honest generalization boundary on genuinely unseen algorithms (`6/30 = 0.2000`):** Once all 5 AST-overlapping tasks were removed from `HELD_OUT_CODE_ORACLE_SUITE`, a `130.6M`-active Lobe 4 trained on only `23` synthetic archetypes (`105` variants) solved `6/6` on single-op sign/inversion transfers (`ho_01`, `ho_07`) while scoring `0/24` on genuinely novel multi-line algorithms (`run_length_encode`, `prorated_charge`, `merged_interval_span`, `backoff_delay_ms`, `eviction_count`, `hysteresis_trips`, `balanced_brackets`, `peak_count`). Lifting unseen algorithmic synthesis cleanly into `0.70+` points directly to (a) training Lobe 4 on genuinely diverse non-template real-world Python bug-fix distributions (beyond `23` procedural archetypes), (b) surfacing exact failing assertion deltas (`assert actual == expected`) inside `NormalizedStepFeedback`, and (c) feeding hidden-oracle-verified `VerifiedStepRecord` traces back into closed-loop Lobe 4 training in Rung 28.
