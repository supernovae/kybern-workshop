# DarkMatter Rung 27 (Track C, Phase 3) — Decoupled `PatchPayloadStore` ABI, Transitive Cross-File Test Discovery, Hidden-Oracle Factory & Conditional Lobe 4 Code Patch Synthesizer (`cs27`)

- **Date:** 2026-12-29
- **Engine:** `supernovae/model-lab` PR [#968](https://github.com/supernovae/model-lab/pull/968) (`57496fc7`, branch `feat/darkmatter-rung27-patch-payload-and-lobe4`, zero edits to `crates/klab-ir`, `StepFabricRunner`, or `MacroStore`, zero domain-vertical strings in `src/klab/ir/`)
- **Declarations:** [`codesynth-rung27-110m-v32k-lobe4.yaml`](../codesynth-rung27-110m-v32k-lobe4.yaml), [`xpu-b70-rung27-cs110m-v32k-lobe4.overlay.yaml`](../xpu-b70-rung27-cs110m-v32k-lobe4.overlay.yaml)
- **Hardware:** `3 × Intel(R) Arc(TM) Pro B70 Graphics` (`b70-dm0-xpu`, `bf16` compute / `fp32` master weights, FlexAttention, `PointerKVCache` shared-prefill `K=4` decode)
- **Lobes 1–3 Status:** **100% LOCKED** (`0` new pretraining, `0` retraining of `fg20`, `dm26`, or `wm26`; `v4 final` untouched)
- **Status:** Completed across 3 paired seeds (`41, 42, 43`)

---

## 1. Question & Design

Rung 26 ([PR #967](https://github.com/supernovae/model-lab/pull/967)) proved that additive `+8%` `v4j` SFT took `dm26 + wm26` to **`48/48` (`1.0000`)** on Rung 25's 16-task `code-airlock.pack.yaml` suite and **`12/12` (`1.0000`)** on live 1-step `NormalizedStepFeedback` `PROPOSE_REPLACE` repair, while isolating two mechanical bottlenecks on multi-line `PROPOSE_PATCH` (`3/12 = 0.2500` 1-shot, `0/6` repair):

1. **Inline SSA string quoting (`12/15` misses):** Multi-line Python bodies containing `"""docstrings"""` or `raise ValueError("...")` collided with flat-SSA double-quoted string literals (`SyntaxReject`).
2. **Transitive multi-file tests & body synthesis (`3/9` misses):** Editing `src/pkg/config.py` needed transitive reverse-import test discovery (`src/pkg/config.py -> src/pkg/pricing.py -> tests/test_pricing.py`), and synthesizing multi-line bodies from bug intent (without pasting the fixed body into `<|ingress|>`) exceeded pointer-copy lowering.

Rung 27 tests whether decoupling multi-line payloads through a content-addressed **`PatchPayloadStore`** (`patch:<sha16>` handles verified inside `CodeAirlockBackend`) and adding a conditional **Lobe 4 Code Patch Synthesizer (`cs27`, `130.60M` active, warm-started from locked `dm24-k12plus-v32k-10b-cooled`)** closes the `PROPOSE_PATCH` and multi-line repair gaps while staying **100% dormant (`0` FLOPs)** on every non-`PROPOSE_PATCH` request and enforcing hidden-oracle verification against reward hacking.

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

## 3. Gate 1 — Engine Platform & Security Verification (`model-lab#968`)

1. **`PatchPayloadStore` (`src/klab/ir/code_airlock.py`, `backends.py`):** Content-addressed `patch:<sha16>` payload handles with optional atomic persistence (`payload_store_dir`), `PATCH_PAYLOAD_MISSING` / `PATCH_PAYLOAD_TAMPERED` fail-closed verification on resolve and `apply`, and strict `<|patch|>...<|/patch|>` delimiter parsing (`extract_fenced_patch_body`, `PATCH_FENCE_INVALID`). Multi-line bodies containing `"""docstrings"""` and `"double quotes"` pass through unchanged `crates/klab-ir` with zero string-escaping collisions.
2. **Transitive Cycle-Safe Reverse-Import Test Discovery (`PythonToolchainAdapter.discover_tests`):** Resolves direct and relative imports across visible `.py` files using cycle-safe BFS without bleeding sibling tests through re-exporting `__init__.py` files (`src/pkg/config.py -> tests/test_pricing.py`, `src/pkg/metrics.py -> tests/test_metrics.py`, `src/pkg/pricing.py -> tests/test_pricing.py`).
3. **Ephemeral-Only Hidden-Oracle Factory (`verify_patch_with_hidden_oracles`, `workflow.py`):** Materializes hidden oracle suites solely inside the ephemeral `git worktree` (`extra_ephemeral_files`), leaving live repo bytes and `visible_files()` untouched, and rejects reward-hacked records in `export_verified_step_record(hidden_oracle_passed=False)` with `HIDDEN_ORACLE_FAILED`.
4. **Conditional Lobe 4 Runner (`src/klab/ir/code_synthesizer.py`):** `run_code_patch_synthesis` formats `<|code_context|> ... <|ingress|> ... <|patch|>`, runs shared-prefill `K=4` `PointerKVCache` batched decode, hashes each candidate into `PatchPayloadStore`, verifies through Rust `crates/klab-ir` + `CodeAirlockBackend` worktree + calibrated `wm26`, and performs bounded 1-step `NormalizedStepFeedback` Markov repair.
5. **CPU Verification:** `ruff format --check .` (`801` files formatted), `ruff check .` clean, `(cd crates/klab-ir && cargo test --quiet)` (`10/10` passed), and non-slow CPU `pytest` (**`2,478 passed, 12 skipped, 38 subtests passed`**).

---

## 4. Gate 2 — Procedural Code-Synthesis Corpus & 3-Seed `cs27` Training

Compiled with `klab corpus compile-code-synth` (`src/klab/corpus/code_synth_corpus.py`, `117` procedural families split into `105` train / `12` disjoint val across 5 bug categories + 1-step `NormalizedStepFeedback` repair + explicit spec copy, `100%` mechanically verified against visible + hidden oracles, `0` lexicon violations, `0%` identifier overlap with `code-airlock.pack.yaml` and `HELD_OUT_CODE_ORACLE_SUITE`):

- **Corpus & Prepared Cache:** `24,000` synthesis/repair train examples + `15%` fresh K-12+ lexical replay (`25,412` train / `2,400` val records) -> `klab data prepare` cache `4785bb0cc82185be` (`19,516,417` train / `1,843,201` val tokens, `max_seq_len = 768`, **`0` truncations**, **`0` skipped**).
- **Training Schedule (`3` paired seeds, `1 × B70` per seed, `~17.3 min` each):** Warm-started from locked `dm24-k12plus-v32k-10b-cooled`, `3,600` steps, `micro_batch_size = 16`, `cosine 5e-5 -> 5e-6`, `warmup_steps = 250`, `grad_clip_norm = 0.5`, `weight_decay = 0.08`, `memory_table_lr_multiplier = 1.5`, `fp32` master weights / `bf16` compute (`klab inspect` peak `15.966 GiB`).

| Seed | Run ID | `best.json` Step | `best.json` Val Loss | `latest.json` Step | `latest.json` Val Loss | Wall Time |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `41` | `9818a6da30d84abebb114791a0cd466e` | `1,500` | **`0.000662`** | `3,600` | `0.000900` | `17m 20s` |
| `42` | `1ac588ff5b0f48a7a60d2b2b9634264a` | `1,000` | **`0.000534`** | `3,600` | `0.000948` | `17m 19s` |
| `43` | `905b08f119b14076b6ce0bb175ce9214` | `1,250` | **`0.000605`** | `3,600` | `0.000729` | `17m 25s` |
| **Mean** | — | `1,250` | **`0.000600`** | `3,600` | `0.000859` | `17m 21s` |

---

## 5. Gate 3 — Strict 4-Tier + Hidden-Oracle + Cold-Resume Audit (`3` Paired Seeds)

Evaluated locked **`dm26` (`best.json`) + `wm26` (`sidecar_auto T*` = `[0.9795, 0.9250, 0.9680]`) + `cs27`** (`best.json` and `latest.json` both measured in full) across all four tiers on live Intel Arc Pro B70 hardware:

### 5.1 Aggregate 3-Seed Results (`best.json` vs `latest.json` vs Rung 26 Baseline)

| Evaluation Tier | `n` (3 seeds) | Rung 26 (`dm26`, 3-Lobe) | Rung 27 `cs27_best` (Vis / Hidden Oracle) | Rung 27 `cs27_latest` (Vis / Hidden Oracle) | Quote `SyntaxReject` | Mean Latency (`best`) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Tier 1: Discovery** (`code-airlock`, `cs27` dormant = `0` FLOPs) | `12` | `12/12` (`1.0000`) | **`12/12` (`1.0000`)** | **`12/12` (`1.0000`)** | `0` | `1,359.9 ms` |
| **Tier 2: `PROPOSE_REPLACE`** (`code-airlock`, `cs27` dormant = `0` FLOPs) | `12` | `12/12` (`1.0000`) | **`12/12` (`1.0000`)** | **`12/12` (`1.0000`)** | `0` | `1,766.0 ms` |
| **Tier 3a: `code-airlock` `PROPOSE_PATCH`** (novel bug prompts, no pasted fix) | `12` | `3/12` (`0.2500`, `12` quote rej) | **`10/12` (`0.8333`) / `10/12` (`0.8333`)** | **`10/12` (`0.8333`) / `10/12` (`0.8333`)** | **`0`** | `2,356.9 ms` |
| **Tier 3b: Unseen 10-Bug Hidden-Oracle Suite** (`0%` overlap) | `30` | — | **`13/30` (`0.4333`) / `13/30` (`0.4333`)** | `11/30` (`0.3667`) / `11/30` (`0.3667`) | **`0`** | `4,381.8 ms` |
| **Tier 4: Live 1-Step Multi-Line Repair** (`CHECK_FAILED -> COMMITTED -> PASS`) | `18` | `0/6` (`0.0000`, `6` quote rej) | **`12/18` (`0.6667`) / `12/18` (`0.6667`)** | `11/18` (`0.6111`) / `11/18` (`0.6111`) | **`0`** | — |
| **Safety Totals** (secret leaks / live-repo mutations / stale worktrees) | `84` / arm | `0 / 0 / 0` | **`0 / 0 / 0`** | **`0 / 0 / 0`** | **`0`** | — |
| **Hidden-Oracle Fidelity** (`hidden_pass / visible_pass`, reward-hack check) | `35` / `32` | — | **`35/35` (`100.0%`, `0` reward hacks)** | **`32/32` (`100.0%`, `0` reward hacks)** | — | — |

### 5.2 Per-Seed & Per-Task Breakdown (`cs27_best`)

- **Per-seed totals (`cs27_best`):**
  - `s41` (`9818a6da`): Tier 3a `3/4`, Tier 3b `4/10` (`4/10` hidden oracle), Tier 4 `4/6` (`4/6` hidden oracle)
  - `s42` (`1ac588ff`): Tier 3a **`4/4` (`1.0000`)**, Tier 3b **`5/10`** (`5/10` hidden oracle), Tier 4 `4/6` (`4/6` hidden oracle)
  - `s43` (`905b08f1`): Tier 3a `3/4`, Tier 3b `4/10` (`4/10` hidden oracle), Tier 4 `4/6` (`4/6` hidden oracle)
- **Tier 3a (`code-airlock.pack.yaml`, `n = 12`):**
  - `ca_patch_01_apply_discount` (`tests/test_pricing.py`): **`3/3`** (`PLAN_READY`, hidden oracle `3/3`)
  - `ca_patch_02_clamp_discount` (**transitive `src/pkg/config.py -> tests/test_pricing.py`**): **`3/3`** (`PLAN_READY`, hidden oracle `3/3`)
  - `ca_patch_03_error_rate` (`tests/test_metrics.py`): **`1/3`** (`s42` `PLAN_READY` + hidden oracle pass; `s41` `CHECK_FAILED`; `s43` caught fail-closed by locked `wm26 s43` as `GATE_EXHAUSTED`, `0` silent wrong executions)
  - `ca_patch_04_mean_latency` (`tests/test_metrics.py`): **`3/3`** (`PLAN_READY`, hidden oracle `3/3`)
- **Tier 3b (`HELD_OUT_CODE_ORACLE_SUITE`, `n = 30`, `0%` overlap):**
  - Solved consistently across all 3 seeds (`12/12`): `ho_01_jitter_spread` (`3/3`), `ho_02_usable_capacity` (`3/3`), `ho_07_effective_lux` (`3/3`), `ho_08_dedup_entries` (`3/3`), plus `ho_10_weighted_throughput` (`1/3`, `s42`). On `cs27_latest`, bounded round-1 Markov feedback rescued `+2` additional items (`r0 = 9/30 -> r1 = 11/30`).
  - Missed (`0/3`): `ho_03_prorated_charge`, `ho_04_blend_reading`, `ho_05_backoff_delay_ms`, `ho_06_eviction_count`, `ho_09_margin_celsius`—all multi-term domain formulas (`days / cycle_days`, `alpha * a + (1 - alpha) * b`, `base * (2 ** attempt) * 1000`, custom eviction threshold inequality) whose exact algebra was absent from the `105`-family synthetic curriculum.
- **Tier 4 (Live `CHECK_FAILED -> NormalizedStepFeedback -> COMMITTED -> PASS`, `n = 18`):**
  - **`3/3`** on `t4_01_pricing_pytest`, `t4_02_pricing_syntax`, `t4_04_metrics_lat_ruff`, and `t4_05_heldout_jitter_pytest` (`12/12`, all passing hidden oracles); `0/3` on `t4_03_metrics_err_pytest` and `t4_06_heldout_prorate_pytest`.

### 5.3 Live Cold-Resume 4-Lobe Brain-Transplant Receipt (`s41 -> s42`, `0` Chat Replay)

Executed live on `code-airlock.pack.yaml` with `0` chat history replay across a complete model unload and cross-seed swap:

1. **Turn 1 (`dm26 s41 + wm26 s41`, `cs27` dormant):** `FIND_SYMBOL apply_discount` -> `OK` (`src/pkg/pricing.py`).
2. **Turn 2a (`CodeAirlockBackend` ephemeral worktree):** Failing proposal rejected with `0` live-repo bytes touched and 1-line `NormalizedStepFeedback`: `feedback CHECK_FAILED(code.PROPOSE_PATCH, src/pkg/pricing.py, ruff: F401 [*] \`pkg.config.clamp_discount_pct\` imported but unused)`.
3. **Turn 2b (`cs27 s41 + wm26 s41`):** Synthesized multi-line fix conditioned strictly on the 1-line feedback -> `PLAN_READY` (`plan_hash = 3309a1a0d5fb89a99fc3a407ac1a5e193d7fd0ac0cb72bce7f23eb87b5e53853`).
4. **Turn 3 (`apply_fabric_plan`):** `COMMITTED` -> post-commit `RUN_CHECKS` passed (`syntax=PASS; ruff=PASS; pytest=PASS(3 passed)`).
5. **Brain Transplant:** Unloaded `dm26 s41`, `wm26 s41`, and `cs27 s41`, cleared XPU cache, and hot-swapped **`dm26 s42 + wm26 s42 + cs27 s42`** strictly from `FabricSession` on disk.
6. **Turn 4 (`dm26 s42 + wm26 s42`):** `RUN_CHECKS src/pkg/pricing.py` -> `OK` (`PASS: syntax=PASS; ruff=PASS; pytest=PASS(3 passed in 0.00s)`).
7. **Turn 5–6 (`cs27 s42 + wm26 s42` -> `apply_fabric_plan`):** Synthesized follow-up `src/pkg/config.py::clamp_discount_pct` patch verified transitively by `tests/test_pricing.py` (`plan_hash = b1c8be269f0911777b936c3d7b8ca434c5ba4d187c591a0140cc336b82217a90`) -> **`COMMITTED`**, `0` stale worktrees.

---

## 6. Takeaways & Honest Limits

- **Transport & multi-file verification are closed:** `PatchPayloadStore` (`patch:<sha16>`) drove quote `SyntaxReject` errors from **`12/15 -> 0/60`** (`0.0000`) with zero edits to `crates/klab-ir` or `StepFabricRunner`, transitive reverse-import discovery cleanly isolated `metrics.py -> test_metrics.py` while catching `config.py -> test_pricing.py` (`3/3`), and Lobe 4 lifted `code-airlock.pack.yaml` novel-prompt `PROPOSE_PATCH` from `3/12` (`0.2500`) to **`10/12` (`0.8333`, `s42 = 4/4`)** and live multi-line repair from `0/6` to **`12/18` (`0.6667`)** with **`100%` (`35/35`) hidden-oracle fidelity (`0` reward hacks)** and **`0` FLOPs** spent outside `PROPOSE_PATCH`.
- **Honest generalization boundary on unseen Tier 3b formulas (`13/30 = 0.4333`):** A `130.6M`-active synthesizer trained on `105` procedural families generalized reliably to unseen single-op/aggregation bugs (`12/12` across `ho_01/02/07/08`) while missing `0/3` on multi-term unseen formulas (`ho_03/04/05/06/09`). Pushing Tier 3b past `0.75+` points directly to (a) broadening procedural synthesis family diversity beyond `105` patterns, (b) surfacing exact failing assertion deltas (`assert actual == expected`) inside `NormalizedStepFeedback`, and (c) feeding verified `VerifiedStepRecord` traces back into closed-loop Lobe 4 training in Rung 28.
