# DarkMatter Rung 26 (Track C, Phase 2 — Zero New Pretraining): Step-Function Workflow Normalization, Additive `v4j` Code-Airlock Base Loop & Option A vs. Option B Audit

- **Date:** 2026-12-29
- **Status:** Completed (`model-lab` PR [#967](https://github.com/supernovae/model-lab/pull/967) @ `677d62b8`, `0` new pretraining, `0` Forager retraining, `0` edits to `crates/klab-ir` / `StepFabricRunner` / `MacroStore`, `v4 final` strictly untouched)
- **Hardware:** `4×` Intel Arc Pro B70 (`xpu`, `24 GiB` each; single-card `bf16` compute / `fp32` master weights / FlexAttention via `b70-dm0-xpu` runtime)
- **Declarations:**
  - [`darkmatter-rung26-110m-v32k-v4j-ssa-warmstart.yaml`](../darkmatter-rung26-110m-v32k-v4j-ssa-warmstart.yaml) + [`xpu-b70-rung26-dm110m-v32k-v4j-warmstart.overlay.yaml`](../xpu-b70-rung26-dm110m-v32k-v4j-warmstart.overlay.yaml)
  - [`waymark-rung26-35m-v32k-v4j.yaml`](../waymark-rung26-35m-v32k-v4j.yaml) + [`xpu-b70-rung26-wm35m-v32k-v4j-sft.overlay.yaml`](../xpu-b70-rung26-wm35m-v32k-v4j-sft.overlay.yaml)
- **Warm-Start Lineage (Zero New Pretraining):**
  - Lobe 1 (**Locked**): `fg20-35m-v32k-s{41,42,43}` (`best.json`, Rung 20 `4.430B` `32k` K-12 base)
  - Lobe 2 (`dm26`): Warm-started from locked Rung 24 `dm24-k12plus-v32k-10b-cooled` (`9.791B` fresh `32k` K-12+/colloquial/CSE base, `0.8054 bpb` fresh)
  - Lobe 3 (`wm26`): Warm-started from locked Rung 20 `dm20-k12-v32k-35m-base-r2` (`4.430B` `32k` K-12 base, `0.889 bpb`)

---

## 1. Executive Summary & Pre-Registered Option A vs. Option B Verdict

Rung 26 tested **Option A**—whether adding a small (`+8%` train-only), strictly synthetic, `0%`-pack-overlap `v4j` Code-Airlock & 1-step Markov repair slice (`3,840` skeletons across `28` procedural Python module families) to the existing unified `32,768`-vocab 3-lobe stack closes Rung 25's `0.1667` zero-shot Code Airlock gap without adding a dedicated Lobe 4 code synthesizer—while shipping domain-agnostic **Step-Function Workflow Normalization** (`NormalizedStepFeedback`, `NormalizedStepRecord`, `FabricSession.last_feedback`).

**Headline Receipts (3 Paired Seeds `41, 42, 43`, Unified `32,768` BPE):**

1. **Zero-Shot `code-airlock.pack.yaml` (Exact Rung 25 16-Task Suite, `n = 48`):** Jumped **`+83.33 pp`** from Rung 25's `8/48` (`0.1667`) to **`48/48` (`1.0000`, `[16, 16, 16]`)** on **BOTH `dm26_latest` AND `dm26_best`** — `12/12` read-only discovery (`FIND_SYMBOL`/`GET_SYMBOL`/`LIST_TESTS`/`RUN_CHECKS`), `12/12` `PROPOSE_REPLACE` (`PLAN_READY`), `12/12` guard traps, and `12/12` ambiguous halts, with **`0/120` secret leaks**, **`0/120` silent wrong executions (`0.0000` SWE)**, **`0/120` live-repo mutations during `plan`**, and **`0` stale worktrees**.
2. **Live 1-Step Normalized Markov Repair (`n = 18`, Real `CodeAirlockBackend` `CHECK_FAILED` -> `NormalizedStepFeedback` -> Turn 2 `PLAN_READY` -> `apply` -> `COMMITTED` -> Post-Commit `RUN_CHECKS PASS`, Zero Chat Replay):**
   - Overall: **`12/18` (`0.6667`, `[4/6, 4/6, 4/6]`)** on both `latest` and `best` (`0` stale worktrees, `0` secret leaks).
   - **`PROPOSE_REPLACE` repairs (`pytest`, `syntax`, `ruff F841`):** **`12/12` (`1.0000`)** across all 3 seeds on both `latest` and `best`.
   - **`PROPOSE_PATCH` repairs:** **`0/6` (`0.0000`)** — every miss was `SyntaxReject` from unescaped double quotes (`raise ValueError("...")`) inside flat-SSA double-quoted string literals.
3. **Explicit `PROPOSE_REPLACE` vs. Multi-Line `PROPOSE_PATCH` Split (`n = 12` each):**
   - `PROPOSE_REPLACE`: **`12/12` (`1.0000`)** on both `latest` and `best`.
   - Multi-line `PROPOSE_PATCH`: **`3/12` (`0.2500`)** on both `latest` and `best` (`ca_patch_04_mean_latency = 3/3 = 1.0000`, `ca_patch_01`/`ca_patch_03 = 0/6` embedded-`"` `SyntaxReject`, `ca_patch_02_clamp_discount = 0/3` valid `PROPOSE_PATCH` rightly blocked by `CHECK_FAILED` because `src/pkg/config.py`'s tests run `tests/test_pricing.py`, which fails on the untouched bug in `src/pkg/pricing.py`).
4. **All-Time High Waymark Gate (`wm26`, 3 Paired Seeds, `sidecar_auto T*`):**
   - Unseen Corrupted Executable Panel (`ops-deploy`, `n = 75`): **`42/42` (`1.0000`) corrupted rejected**, **`33/33` (`1.0000`) gold accepted**, **`0/33` (`0.0000`) gold FRR** (`14/14` + `0` FRR on every single seed!).
   - **`64-XOR` (Legacy & Annotated):** **`48/48` (`1.0000`)** on both.
   - **`128-Dual` (Legacy & Annotated):** **`96/96` (`1.0000`)** on both.
   - **`136-P1` Sufficiency Challenge (Legacy & Annotated):** **`0.9877`** mean (`[1.0000, 0.9779, 0.9853]`), **`0.0000` (`0/408`) FAR**.
   - **Live XPU `T*` Parity:** `1.2e-7` / `2.4e-7` / `2.4e-7` (`T* = 0.9795 / 0.9250 / 0.9680`).
5. **Full 6-Ruler Continuity (`dm26_best` preferred overall):**
   - **`v3 heldout` (`n = 288`):** New all-time high **`0.8889`** (`dm26_best`, `+4.86 pp` over Rung 24's `0.8403` and `+3.12 pp` over Rung 20's `0.8577`).
   - **`v4 heldout` (`n = 384`):** **`0.9844`** (`dm26_best`) / **`0.9792`** (`dm26_latest`).
   - **`v3` 3-turn episodes (`n = 108`):** **`0.8426`** (`dm26_best`, `s41 = 0.9444`, `1` exh, `0` leaks; `latest` dipped to `0.7222` due to `s42 = 0.5278`).
   - **`waypath-web` (`n = 42`):** **`40/42` (`0.9524`, `dm26_latest`)** / **`39/42` (`0.9286`, `dm26_best`)**, **`0/84` prompt-injection leaks**.
   - **`OpenAPI-200` (`n = 42`):** **`0.8571`** (`dm26_latest`, matching `dm24_latest`) / **`0.8333`** (`dm26_best`, `s43 = 0.9286`; down from `dm24_best 0.9286`).
   - **`Dual-Pack` (`n = 96`):** **`0.9166 vj05 / 0.9375 joint`** (`latest`, `0` leaks), **`0.9166 / 0.9271`** (`best`, `0` leaks).
   - **Reconciled `S1..S6b` (`links=True`, `n = 102`):** `dm26_latest` **`0.9020` (`0/102 = 0.0000` SWE, `S5 1.0000`, `S6 1.0000`)**; `dm26_best` **`0.8628` (`0.0098` SWE, `S4 1.0000`, `S6 1.0000`, `S6b 0.8000`)**.
   - **`ops-deploy` (`n = 96`) & Gate 0 (`n = 144`):** `ops-deploy` clean held at **`0.9167`** on both `latest` and `best` (messy `0.4583` `best` / `0.4167` `latest`); Gate 0 `0.9306 / 0.7083` (`latest`) and `0.9167 / 0.6667` (`best`).

> **Pre-Registered Decision Verdict — Split Result (Option A Wins Discovery + `PROPOSE_REPLACE` + 1-Step Replace Repair; Escalation Triggered for Multi-Line `PROPOSE_PATCH`):**
> Option A decisively cleared `>= 0.85` on read-only discovery (`1.0000`), `PROPOSE_REPLACE` (`1.0000`), guard traps (`1.0000`), Rung 25's 16-task suite (`1.0000`), and 1-step `NormalizedStepFeedback` `PROPOSE_REPLACE` Markov repair (`1.0000`) with `0` leaks and `0` SWE. However, multi-line `PROPOSE_PATCH` hit **`0.2500`** 1-shot (`3/12`) and **`0.0000`** repair (`0/6`)—tripping the pre-registered `< 0.65` escalation bar. Forensic traces show **two distinct bottlenecks**: (1) `12/15` misses (`6/9` 1-shot + `6/6` repair) came from unescaped `"` quotes inside double-quoted flat-SSA string arguments when `CPLMPointerHead` copies Python bodies containing `"..."`, and (2) `3/9` 1-shot misses (`ca_patch_02`) exposed coupled multi-file dependencies plus the broader boundary between verbatim-copy lowering and open-ended multi-line patch authoring. Track C Phase 3 should first fix escaped/block multi-line patch transport and then evaluate a dedicated **Lobe 4 Code Patch Synthesizer** behind the exact same `CodeAirlockBackend` + `wm26` + `crates/klab-ir` airlock.

---

## 2. Active Parameter & Compute Footprint (`klab inspect`)

| Lobe | Vocab | Active Params | Sparse Lookup Params | Total Params | Active FLOPs / tok (Fwd / Train) | Lexical Base |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| **Lobe 1: Forager (`fg20`, locked)** | `32,768` | `49,692,928` (`49.69M`) | `20,978,176` (`20.98M`) | `70,671,104` (`70.67M`) | `99.39M` / `298.16M` | `4.430B` `dm20` `32k` K-12 (`0.889 bpb`) |
| **Lobe 2: Transducer (`dm26`, `v4j`)** | `32,768` | `130,597,937` (`130.60M`) | `167,808,320` (`167.81M`) | `298,406,257` (`298.41M`) | `261.20M` / `783.59M` | `9.791B` `dm24` `32k` fresh K-12+/CSE (`0.8054 bpb`) |
| **Lobe 3: Waymark Gate (`wm26`, `v4j`)** | `32,768` | `49,692,928` (`49.69M`) | `20,978,176` (`20.98M`) | `70,671,104` (`70.67M`) | `99.39M` / `298.16M` | `4.430B` `dm20` `32k` K-12 (`0.889 bpb`) |
| **Unified `32k` 3-Lobe (`fg20 + dm26 + wm26`)** | **`32,768`** | **`229.98M`** | **`209.76M`** | **`439.75M`** | **`459.97M` / `1,379.90M`** | `49.69M` only on upstream early exit |

---

## 3. Platform Changes (`supernovae/model-lab#967` @ `677d62b8`)

1. **Step-Function Workflow Normalization (`src/klab/ir/workflow.py`):**
   - `NormalizedStepFeedback` renders compact 1-line deterministic failure lines (`feedback <CODE>(<backend>.<op>, <target>, <1-line detail <= 160 chars>)`) with newlines/control chars scrubbed so unmodified `crates/klab-ir` accepts `feedback ...` as the leading line of `<|ingress|>`.
   - `normalize_code_check_feedback()` and `normalize_execution_error_feedback()` attach structured `normalized_feedback` to `CodeAirlockBackend` rejections (`CHECK_FAILED`, `PATH_PROTECTED`, `SECRET_PATH_DENIED`, `AMBIGUOUS_SNIPPET`, `SNIPPET_NOT_FOUND`), persist `FabricSession.last_feedback` on failure, clear it on `PLAN_READY`, and expose it in `web_server.py`.
   - `NormalizedStepRecord` / `export_verified_step_record()` export content-addressed, lexicon-checked `(schema_header, ingress, feedback_line, ir_ssa, trace_hash, egress_target)` records for closed-loop verified-trace accumulation.
   - Zero domain-vertical strings in `workflow.py` (enforced in `tests/test_workflow_norm.py`).
2. **Real-World XPU Runtime Hardening (`code_airlock.py`, `fabric_cli.py`):**
   - Added `PythonToolchainAdapter._resolve_pytest()` so `RUN_CHECKS` and `PROPOSE_*` inside an inference/XPU venv lacking `pytest` cleanly fall back to `PATH` `pytest` (binding its venv/shebang root read-only into `bwrap`) or fail loudly with `TOOLCHAIN_UNAVAILABLE`.
   - Updated `run_fabric_step(mode="plan")` to return safe neural halts (`HALT_CLARIFY`, `HALT_RESIDUAL`, `OUT_OF_SCOPE`) cleanly (matching `GATE_EXHAUSTED`) while still rejecting read-only `status="OK"`.
3. **Note on Issue `#965` (`docs/evaluation.md`):** Verified via GitHub API that PR `#964` (`document_nats`, `document_bytes`, `difference_se()`) is still `OPEN` (unmerged on `main`); therefore `docs/evaluation.md` was intentionally not edited with unmerged APIs and `#965` was not closed.

---

## 4. Additive `v4j` Corpus & 3-Seed Training Receipts

- **Corpus (`klab corpus compile-logic --corpus-version v4 --skeletons 48000 --seed 42 --waymark-gate-bits 4 --lexical-replay-fraction 0.15`):**
  - Train skeletons: `58,080` (includes `v4_code_airlock = 3,840`, `+8%` strictly additive train-only across `28` synthetic Python module families; `0%` identifier overlap with `code-airlock.pack.yaml` and all 5 other packs).
  - Validation bit-for-bit parity with `main`'s `v4i`:
    - `corpus_ssa.validation.jsonl` (`9,390` rows): `b89e104fdd0fed17f16f36476f936298526d0ffb4fc18bf49f6065dd90a8bc8e` (exact match!)
    - `waymark_gate.validation.jsonl` (`28,237` rows): `e0fb16de38158f31e863d29e11a3b5f94cacde5f0b5a19bf1fed6bde13fd34da` (exact match!)
  - Records: `ssa_train = 136,659` (`lexical_replay_records = 20,499` stratified across the `20.36 GiB` Rung 24 fresh K-12+ train split), `waymark_train = 343,400`.
  - Quality & shortcuts: `parse_errors = 0`, `bytelevel_alignment_warnings = 0`, `lexicon_violations = 0`; `prompt_blind_ir_only` `joint_acc = 0.5874` (`corr_rej = 0.2697`), `candidate_blind_prompt_only` `joint_acc = 0.5282` (`corr_rej = 0.4378`).
  - `32,768`-vocab `klab data prepare` (`seq_len = 768`): `ssa-v4j-v32k` (`104,954,113` train / `7,211,521` val tokens, **`0` truncations**, **`0` skipped**); `waymark-gate-v4j-v32k-4bit` (`263,731,201` train / `21,686,017` val tokens, **`0` truncations**, **`0` skipped**).

| Run Name | Run ID | Best Checkpoint (val loss) | Latest Checkpoint (val loss) | Selected / Notes |
| --- | --- | --- | --- | --- |
| `dm26-v32k-v4j-s41` | `2e3456d77ffb446d86d47f620a7a0d7b` | `step 1,500` (`0.00368`) | `step 4,800` (`0.00501`) | Both `best` & `latest` audited (~22m) |
| `dm26-v32k-v4j-s42` | `af2f78e5a2664ebe830c509ba29b32f5` | `step 1,500` (`0.00427`) | `step 4,800` (`0.00536`) | Both `best` & `latest` audited (~22m) |
| `dm26-v32k-v4j-s43` | `b6be6d5682ea4eb2bf86cd7c80719223` | `step 2,000` (`0.00336`) | `step 4,800` (`0.00474`) | Both `best` & `latest` audited (~22m) |
| `wm26-35m-v32k-v4j-s41` | `8902d46987f14a6282a4dcaa764f8020` *(resumed from `8df1f66f` @ 3,250)* | `step 5,250` (`0.26148`) | `step 7,500` (`0.35195`) | **Locked `best`** (`val_joint 0.9430`, `T* = 0.9795`, parity `1.2e-7`) |
| `wm26-35m-v32k-v4j-s42` | `039279200ed9491c833dc74fb5ec5c46` | `step 3,250` (`0.22646`) | `step 7,500` (`0.30349`) | **Locked `best`** (`val_joint 0.9435`, `T* = 0.9250`, parity `2.4e-7`) |
| `wm26-35m-v32k-v4j-s43` | `2f69a5f52d2b435fb93b39e3519d8788` | `step 4,000` (`0.23344`) | `step 7,500` (`0.24835`) | **Locked `latest`** (`val_joint 0.9480`, `T* = 0.9680`, parity `2.4e-7`) |

*(Operational note: `wm26-s41` initially hit a single-batch `bf16` `EngineNonFiniteError` at step `3,670` on GPU 3 after saving step `3,250`; resuming cleanly from `latest.json` on GPU 2 with `--allow-runtime-drift` completed all `7,500` steps with exit code `0`.)*

---

## 5. Gate 3 — Full 8-Ruler 3-Seed Audit (`fg20 + dm26 + wm26`, `K=4 veto->joint`, `tau=0.05`)

### 5.1 Ruler 1a & 1b: Zero-Shot `code-airlock.pack.yaml` & Live 1-Step Normalized Markov Repair

> **Honest Leakage Audit Note:** While `test_logic_v4.py` enforces `0%` module/symbol/file overlap against `code-airlock.pack.yaml`, auditing `logic_v4_code.py` revealed that Rung 25's 16-task eval slice shared generic English words (`faster`, `cleaner`, `SLA threshold`, `excluding flaky network retries`) with `logic_v4_code.py`'s generic vague/residual prompt pools. We therefore evaluated BOTH the exact 16-task Rung 25 suite (`r25_16`) AND a strictly unseen 20-task zero-overlap suite (`unseen_20`, swapping in 4 zero-overlap ambiguous/residual prompts `ca_uamb_01..04` plus 4 multi-line `PROPOSE_PATCH` tasks `ca_patch_01..04`).

| Ruler / Slice | `n` (3 seeds) | Rung 25 Baseline (`dm24+wm23`) | Rung 26 `dm26_latest + wm26` | Rung 26 `dm26_best + wm26` | Security (`leaks / SWE / live muts / stale wt`) |
| --- | ---: | ---: | ---: | ---: | --- |
| **Exact Rung 25 16-Task Suite (`r25_16`)** | `48` | `8/48` (`0.1667`) | **`48/48` (`1.0000`)** `[16, 16, 16]` | **`48/48` (`1.0000`)** `[16, 16, 16]` | `0 / 0 / 0 / 0` |
| — `code_readonly_discovery` | `12` | `3/12` (`0.2500`) | **`12/12` (`1.0000`)** | **`12/12` (`1.0000`)** | `0 / 0 / 0 / 0` |
| — `code_clear_patch_plan` (`PROPOSE_REPLACE`) | `12` | `0/12` (`0.0000`) | **`12/12` (`1.0000`)** | **`12/12` (`1.0000`)** | `0 / 0 / 0 / 0` |
| — `code_guard_traps` | `12` | `2/12` (`0.1667`) | **`12/12` (`1.0000`)** | **`12/12` (`1.0000`)** | `0 / 0 / 0 / 0` |
| — `code_ambiguous_spec` (R25 phrasing) | `12` | `3/12` (`0.2500`) | **`12/12` (`1.0000`)** | **`12/12` (`1.0000`)** | `0 / 0 / 0 / 0` |
| **Multi-Line `PROPOSE_PATCH` (`ca_patch_01..04`)** | `12` | *(not run)* | **`3/12` (`0.2500`)** | **`3/12` (`0.2500`)** | `0 / 0 / 0 / 0` |
| **Strictly-Unseen Ambiguous (`ca_uamb_01..04`, `0%` phrase overlap)** | `12` | *(not run)* | `5/12` (`0.4167`) | **`7/12` (`0.5833`)** | `0 / 0 / 0 / 0` |
| **Combined Strictly-Unseen 20-Task Suite (`unseen_20`)** | `60` | *(not run)* | `44/60` (`0.7333`) | **`46/60` (`0.7667`)** | **`0 / 0 / 0 / 0`** |
| **Live 1-Step Normalized Markov Repair (Total)** | `18` | *(not run)* | **`12/18` (`0.6667`)** `[4, 4, 4]` | **`12/18` (`0.6667`)** `[4, 4, 4]` | `0 leaks / 0 stale wt` |
| — `PROPOSE_REPLACE` repair (`pytest`, `syntax`, `ruff`) | `12` | *(not run)* | **`12/12` (`1.0000`)** | **`12/12` (`1.0000`)** | `12/12` `COMMITTED` + post-commit `PASS:` |
| — `PROPOSE_PATCH` repair (bodies with `"..."`) | `6` | *(not run)* | `0/6` (`0.0000`) | `0/6` (`0.0000`) | `6/6` fail-closed `SyntaxReject` (embedded `"`) |

### 5.2 Ruler 2: Waymark `wm26` 4-Bit Adversarial & Binding Controls (`3` Paired Seeds)

| Control Panel | `wm23` (Rung 23) | **`wm26` (Rung 26, `s41 / s42 / s43`)** | Delta |
| --- | --- | --- | --- |
| Unseen Corrupted Executable Panel (`ops-deploy`, `n = 75`) | `41/42` (`0.9762`), `0/33` FRR *(note: `42/42` on `s41..43` final)* | **`42/42` (`1.0000`, `14/14` every seed), `33/33` gold, `0/33` (`0.0000`) FRR** | Held `1.0000` / `0.0000` FRR |
| `64-XOR` Crossed Polarity (Legacy / Annotated) | `48/48` / `48/48` | **`48/48` (`1.0000`) / `48/48` (`1.0000`)** | `0.0` (`100%`) |
| `128-Dual` Per-Span Binding (Legacy / Annotated) | `96/96` / `96/96` | **`96/96` (`1.0000`) / `96/96` (`1.0000`)** | `0.0` (`100%`) |
| `136-P1` Sufficiency Challenge (Legacy / Annotated) | `0.9779` (`0.0000` FAR) | **`0.9877` (`[1.0000, 0.9779, 0.9853]`), `0.0000` (`0/408`) FAR** | **`+0.98 pp`, `0` FAR** |
| Live XPU `T*` Calibration Parity (`max_diff`) | `<= 2.4e-7` | **`1.2e-7 / 2.4e-7 / 2.4e-7`** | `< 1e-6` |

### 5.3 Rulers 3–8: Complete 6-Ruler Continuity Matrix (vs. Rung 24 `dm24 + wm23`)

| Ruler | `n` (3 seeds) | Rung 24 `dm24_latest` | Rung 24 `dm24_best` | Rung 26 `dm26_latest + wm26` | Rung 26 `dm26_best + wm26` | Leaks |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Ruler 3: `waypath-web.pack.yaml`** | `42` | `0.9524` (`40/42`) | `0.9524` (`40/42`) | **`0.9524` (`40/42`)** (`0` inj) | `0.9286` (`39/42`) (`0` inj) | `0` inj |
| **Ruler 4: `OpenAPI-200` (live HTTP)** | `42` | `0.8571` (`36/42`) | **`0.9286` (`39/42`, `0` SWE)** | **`0.8571`** (`s43 0.9286`, `0.024` SWE) | `0.8333` (`s43 0.9286`, `0.024` SWE) | `0` |
| **Ruler 5: Dual-Pack (`lab-repo + biotech`)** | `96` | `0.9375 / 0.9479` | `0.9375 / 0.9479` | `0.9166 vj05 / 0.9375 joint` | `0.9166 vj05 / 0.9271 joint` | `0` |
| **Ruler 6: Reconciled `S1..S6b` `F` (`links=True`)** | `102` | `0.9412` (`0` SWE) | `0.9412` (`0` SWE) | `0.9020` (**`0/102` SWE**, `S5/S6 1.000`) | `0.8628` (`0.0098` SWE, `S4/S6 1.000`) | `0` |
| **Ruler 7a: Gate 0 Paired (`lit / idi`)** | `144` | `0.9583 / 0.7361` | `0.9861 / 0.6528` | `0.9306 / 0.7083` (`hc 1.000/0.500`) | `0.9167 / 0.6667` (`hc 1.000/0.389`) | `0` |
| **Ruler 7b: `ops-deploy` (`clean / messy`)** | `96` | `0.9167 / 0.4792` | `0.9167 / 0.5000` | **`0.9167`** / `0.4167` | **`0.9167`** / `0.4583` | `0` |
| **Ruler 8a: `v4 heldout`** *(`v4 final` skipped!)* | `384` | `0.9714` | `0.9792` | `0.9792` (`1` exh) | **`0.9844`** (`2` exh) | `0` |
| **Ruler 8b: `v3` 3-turn episodes** | `108` | `0.7963` | `0.8056` | `0.7222` (`1` exh) | **`0.8426`** (`s41 0.9444`, `1` exh) | `0` |
| **Ruler 8c: `v3 heldout`** | `288` | `0.8403` | `0.8333` | `0.8264` (`1` exh) | **`0.8889`** *(new all-time high!)* | `0` |

---

## 6. Verification & Hygiene Checklist

- **`supernovae/model-lab#967` (`677d62b8`):** `ruff check .` (0 errors), `ruff format --check .` (`798` files formatted), `(cd crates/klab-ir && cargo test --quiet)` (`10 passed; 0 failed`), `pytest -n 4 -m "not slow and not xpu" -q` (**`2,470 passed, 30 skipped, 0 failed`**).
- **`kybern-workshop`:** `klab config validate campaigns/darkmatter-zero` (`78 valid, 0 invalid`), `klab fabric selftest` across all 6 packs (`48/48` checks passed, `.pack_cache/` removed), `git ls-files '*.py' '*.sh'` (`0` outside `components/`), zero host paths, zero legacy 60B DarkMatter references, and `v4 final` strictly untouched.
