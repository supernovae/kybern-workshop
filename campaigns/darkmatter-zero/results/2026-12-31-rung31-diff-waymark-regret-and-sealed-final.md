# DarkMatter Rung 31 — Diff-Visible Waymark (`wm31`), 4-Metric Selection-Regret Audit, Sealed `code_final_v1` & Live Glass-Box Demo

- **Date:** 2026-12-31
- **Lab Commit / PR:** [`supernovae/model-lab#1001`](https://github.com/supernovae/model-lab/pull/1001) (`b4872fee`, merged, CI green)
- **Hardware / Backend:** 3× Intel Arc Pro B70 (`xpu`, `bf16` + `fp32` master weights + FlexAttention + `output_head_chunk_tokens: 4096`)
- **Lobes Retrained:** **Lobe 3 (`wm31`) only** (`49.69M` active / `20.98M` sparse / `70.67M` total). Lobes 1 (`fg20`), 2 (`dm28`), and 4 (`cs28`, `cs30-400m-synth`, `cs30-400m-realmix`) remained **100% locked** (`0` retraining, `0` new pretraining).
- **Sealed Benchmarks:** Both `v4 final` and the new 30-task `code_final_v1` (`manifest_sha256: 94e7a56cc98bd5c73c9250eb108af6e034b4a9a41d4aaf2723c8cde09f3a9a80`) received **0 neural evaluations**.
- **Immutable Declarations:**
  - [`waymark-rung31-35m-v32k-v4k.yaml`](../waymark-rung31-35m-v32k-v4k.yaml)
  - [`xpu-b70-rung31-wm35m-v32k-v4k-sft.overlay.yaml`](../xpu-b70-rung31-wm35m-v32k-v4k-sft.overlay.yaml)

---

## 1. Scientific Question & Engineering Scope

In Rung 30, `run_code_patch_synthesis` scored each candidate patch by showing Waymark (`wm26`) only an opaque `patch:<sha16>` handle (`code.PROPOSE_PATCH(path, symbol, "patch:...")`), hiding the actual code diff. That raised two concrete questions:

1. **Generator vs. Verifier attribution:** On frozen `HELD_OUT_CODE_ORACLE_SUITE` (`Tier 3b`), `code-airlock` `PROPOSE_PATCH` (`Tier 3a`), and live multi-line repair (`Tier 4`), how much of the remaining gap comes from Lobe 4 failing to generate a passing patch (`hidden_pass@4`) versus Waymark picking a weaker candidate or falsely vetoing a valid one (`selection_regret`, `valid_candidate_false_veto`)?
2. **Diff-visible patch verification:** If Waymark reads a bounded unified diff (`format_waymark_patch_prompt(..., max_diff_chars=1200)`) trained on an AST-disjoint code-diff corpus (`corpus-v4k`, `70,000` diff examples = `16.93%` of `413,400` Waymark train triples), does `wm31` veto unseen shortcut patches and dropped guards while preserving every Rung 26 semantic-binding, Bit-4, and 3-lobe continuity control?

In parallel, Rung 31 sealed a fresh 30-task Python repair benchmark (`code_final_v1`, 6 categories × 5 tasks, `0%` canonical-AST overlap and near-duplicate guarded against every training corpus, held-out suite, and pack) with zero neural peeks, and shipped an interactive 10-step Guided Code-Airlock & Cold-Resume Brain-Swap flow (`GET /api/guided_demo`, `POST /api/guided_demo/step`, `POST /api/cold_resume_swap`) in `klab fabric serve`.

---

## 2. Active Parameter & Compute Footprint (`klab inspect`)

| Lobe | Checkpoint | Vocab | Active Params | Sparse Lookup Params | Total Params | Active FLOPs / tok (Fwd / Train) | Status in Rung 31 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| **Lobe 1: Forager** | `fg20` | `32,768` | `49,692,928` (`49.69M`) | `20,978,176` (`20.98M`) | `70,671,104` (`70.67M`) | `99.39M` / `298.16M` | Locked (Rung 20) |
| **Lobe 2: Transducer** | `dm28` | `32,768` | `130,597,937` (`130.60M`) | `167,808,320` (`167.81M`) | `298,406,257` (`298.41M`) | `261.20M` / `783.59M` | Locked (Rung 28) |
| **Lobe 3: Waymark Gate** | **`wm31`** | **`32,768`** | **`49,692,928` (`49.69M`)** | **`20,978,176` (`20.98M`)** | **`70,671,104` (`70.67M`)** | **`99.39M` / `298.16M`** | **Trained (3 seeds, `diff_visible: true`)** |
| **Lobe 4: Code Synth (compact)** | `cs28` | `32,768` | `130,597,937` (`130.60M`) | `167,808,320` (`167.81M`) | `298,406,257` (`298.41M`) | `0` dormant / `261.20M` | Locked (Rung 28) |
| **Lobe 4: Code Synth (400M)** | `cs30-400m` | `32,768` | `391,303,241` (`391.30M`) | `167,808,320` (`167.81M`) | `559,111,561` (`559.11M`) | `0` dormant / `782.61M` | Locked (Rung 30) |
| **Default 3-Lobe Path** | `fg20 + dm28 + wm31` | `32,768` | **`229.98M`** | **`209.76M`** | **`439.75M`** | **`459.97M` / `1,379.90M`** | Identical footprint to Rung 26 |
| **Conditional 4-Lobe Path** | `+ cs30-400m` | `32,768` | **`621.29M`** | **`377.57M`** | **`998.86M`** | **`1,242.57M` / `3,727.72M`** | Identical footprint to Rung 30 |

`klab inspect` peak training memory estimate for `wm31`: `14.100 GiB` (well inside single B70 `32 GiB` VRAM).

---

## 3. `corpus-v4k` Composition & `wm31` 3-Seed Training / Calibration

### Corpus & Anti-Leakage Receipts

- **Base `v4j` Waymark train:** `343,400` triples; **appended `code_diff_waymark` train:** `70,000` triples (`16.93%` of `413,400` total) across `331` train specs:
  - `valid_gold` (`P`): `35,365`
  - `shortcut_hardcode` (`K`): `14,454`
  - `dropped_guard` (`K`): `6,402`
  - `wrong_op_mutant` (`O`): `8,220`
  - `scope_violation` (`N`): `2,842`
  - `underspecified_prompt` (`L`): `2,717`
- **Validation parity:** `waymark_gate.validation.jsonl` (`28,237` items) kept exact SHA-256 `e0fb16de38158f31e863d29e11a3b5f94cacde5f0b5a19bf1fed6bde13fd34da` (bit-for-bit identical to Rung 26 `v4j`). Separate `code_diff_waymark.validation.jsonl`: `600` items across `46` disjoint validation specs (`300` `P`, `187` `K`, `68` `O`, `25` `N`, `20` `L`).
- **Overlap & shallow-control receipts:** `canonical_ast_overlap_count = 0`, `pack_overlap = 0`, `held_out_overlap = 0`, `sealed_code_final_v1_overlap = 0`. Prepared `32k` token cache (`5c649b79e6da20d5`, `seq_len: 768`): **`0` skipped, `0` truncated** on both train (`413,400`) and validation (`28,237`).

### 3-Seed `wm31` Training, Checkpoint Verification & `T*` Calibration

All 3 seeds trained `8,500` steps (`~41.8 min` parallel across 3× B70, warm-started from locked `dm20-k12-v32k-35m-base-r2`, `integrity=PASS`, `6/6` `best` and `latest` checkpoints passed `klab checkpoint verify`). Checkpoints were locked strictly by combined `v4j` validation `joint_accuracy`, then temperature-calibrated (`diff_visible: true` written into each adjacent `*.waymark_calibration.json` sidecar and verified via `discover_waymark_calibration`):

| Seed | Run ID | Locked Ckpt | `v4j` Val Joint (`best` / `latest`) | `code_diff` Val Joint (`best` / `latest`) | `T*` | Val NLL (`T=1 -> T*`) | Live XPU `T*` Parity | Bit-4 Corrupted (`n=14` / `11` gold FRR) | 64-XOR (Leg / Ann) | 128-Dual (Leg / Ann) | 136-P1 Acc (FAR, Leg = Ann) |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`s41`** | `87f7ebb2` | `best` (`step 3000`) | **`0.9475`** / `0.9275` | **`0.8800`** / `0.8867` | `0.8890` | `0.2488 -> 0.2417` | `2.40e-7` | **`14/14` (`0.0000`)** | **`16/16` / `16/16`** | **`32/32` / `32/32`** | `0.9779` (`0.0139`) |
| **`s42`** | `277d6238` | `latest` (`step 8500`) | `0.9370` / **`0.9515`** | `0.8800` / **`0.8850`** | `0.9715` | `0.2604 -> 0.2599` | `2.40e-7` | **`14/14` (`0.0000`)** | **`16/16` / `16/16`** | **`32/32` / `32/32`** | `0.9853` (`0.0000`) |
| **`s43`** | `63d54e73` | `best` (`step 3250`) | **`0.9405`** / `0.9335` | **`0.9167`** / `0.8900` | `0.9435` | `0.2591 -> 0.2573` | `1.80e-7` | **`14/14` (`0.0000`)** | **`16/16` / `16/16`** | **`32/32` / `32/32`** | `0.9853` (`0.0139`) |
| **Mean / Total** | `3` seeds | locked | **`0.9465`** | **`0.8939`** | `0.9347` | `0.2561 -> 0.2530` | **`<= 2.4e-7`** | **`42/42 (1.0000)` / `0/33`** | **`48/48` / `48/48`** | **`96/96` / `96/96`** | **`0.9828` (`0.0093`)** |

---

## 4. Controlled Unseen Code-Diff Veto Panel (`24` Cases × `3` Seeds = `72` Evals)

On the strictly unseen `24`-case code-diff veto panel (`12` `valid_gold` + `4` `shortcut_hardcode` + `4` `dropped_guard` + `4` `wrong_op`, `0%` canonical-AST and identifier overlap with `wm31` training):

| Gate Configuration | Pairwise `gold > bad` (`n=36`) | Invalid Veto Recall `@0.50` (`n=36`) | Hard Veto Recall `@0.05` (`shortcut` + `guard`, `n=24`) | Hard Veto Recall `@0.50` (`n=24`) | Valid Gold FRR `@0.05` (`n=36`) | Valid Gold FRR `@0.50` (`n=36`) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `wm26` opaque (`diff=False`, `T*`) | `18/36` (`0.5000`) | `0.0278` | `0/24` (`0.0000`) | `0/24` (`0.0000`) | `0/36` (`0.0000`) | `0.1111` |
| `wm26` zero-shot diff (`diff=True`, `T*`) | `27/36` (`0.7500`) | `0.1111` | `0/24` (`0.0000`) | `3/24` (`0.1250`) | `0/36` (`0.0000`) | `0/36` (`0.0000`) |
| **`wm31` diff-visible (`diff=True`, `T*`)** | **`36/36` (`1.0000`)** | **`36/36` (`1.0000`)** | **`21/24` (`0.8750`)** | **`24/24` (`1.0000`)** | **`0/36` (`0.0000`)** | **`0/36` (`0.0000`)** |

Per-category `wm31` probability separation (3-seed means):
- `valid_gold`: `p_structural = 0.9687`, `p_accept = 0.9163` (`36/36` accepted `@0.50`, `0/36` vetoed `@0.05`)
- `shortcut_hardcode`: `p_structural = 0.0051`, `p_accept = 0.0034` (**`12/12 = 1.0000` hard-vetoed `@0.05`**)
- `dropped_guard`: `p_structural = 0.0468`, `p_accept = 0.0206` (**`9/12 = 0.7500` hard-vetoed `@0.05`**, **`12/12 = 1.0000` rejected `@0.50`**)
- `wrong_op`: `p_structural = 0.9720`, `p_accept = 0.0027` (**`12/12 = 1.0000` rejected cleanly on Bit 4 `op_entailment_ok`** while preserving structural validity)

### Real Unseen Missing-Guard Check on `code-airlock.pack.yaml` (`ca_patch_03`, `apply_discount`, `0%` Overlap)

Scoring the real `code-airlock.pack.yaml` gold fix (`raise ValueError` on negative percent) against an otherwise identical patch that omits the negative-percent guard across all 3 seeds:
- **`opaque wm26`:** `0/3` vetoed; `s41` scored `GOLD(0.7905 / 0.6778)` vs `MG(0.6181 / 0.4924)`, `s42` scored `GOLD(0.9795 / 0.9714)` vs `MG(0.9771 / 0.9681)`, and `s43` actually ranked the missing-guard patch above gold (`GOLD 0.0489 / 0.0304` vs `MG 0.0676 / 0.0421`).
- **`diff-visible wm31`:** **`3/3` (`100%`) hard-vetoed `@0.05`** while accepting gold above `0.975`:
  - `s41`: `GOLD(ps=0.9838, pa=0.9817)` vs `MISSING_GUARD(ps=0.0013, pa=0.0004)`
  - `s42`: `GOLD(ps=0.9767, pa=0.9726)` vs `MISSING_GUARD(ps=0.0024, pa=0.0014)`
  - `s43`: `GOLD(ps=0.9764, pa=0.9751)` vs `MISSING_GUARD(ps=0.0020, pa=0.0014)`

---

## 5. 4-Metric Selection & Regret Audit Across All 5 Locked Lobe 4 Families (`300` Task-Seed Evals)

We evaluated `5` locked Lobe 4 checkpoint families × `3` paired seeds × `20` tasks (`Tier 3a = 4`, frozen `Tier 3b = 10`, `Tier 4 = 6`) = **`300` task-seed evaluations** (`600` paired `opaque wm26` vs `diff wm31` decisions), recording `hidden_pass@1`, `hidden_pass@4`, `selected_hidden_ok`, `selection_regret`, `valid_candidate_false_veto`, and `shortcut_selected`:

| Locked Lobe 4 Family (`n = 60` / family) | Gate Mode | Tier 3a (`n=12`) `sel` (`p@1/p@4`, `reg`, `fv`) | Frozen Tier 3b (`n=30`) `sel` (`vis`, `p@1/p@4`, `reg`, `sc_sel`) | Tier 4 (`n=18`) `sel` (`p@1/p@4`, `reg`) | All 20 (`n=60`) `sel` (`rate`, `reg`, `fv`) |
| --- | --- | --- | --- | --- | --- |
| `cs30-400m-synth (best)` | `opaque wm26` | `11/12` (`12/12`, `reg=1`, `fv=1`) | `10/30` (`vis=10`, `10/10`, `reg=0`, `sc=0`) | `13/18` (`13/13`, `reg=0`) | `34/60` (`0.5667`, `reg=1`, `fv=1`) |
| `cs30-400m-synth (best)` | **`diff wm31`** | **`12/12` (`1.0000`, `reg=0`, `fv=0`)** | `10/30` (`vis=10`, `10/10`, `reg=0`, `sc=0`) | `13/18` (`13/13`, `reg=0`) | **`35/60` (`0.5833`, `reg=0`, `fv=0`)** |
| `cs30-400m-synth (latest)` | `opaque wm26` | `8/12` (`9/9`, `reg=1`, `fv=1`) | `7/30` (`vis=10`, `7/7`, `reg=0`, `sc=3`) | `8/18` (`8/8`, `reg=0`) | `23/60` (`0.3833`, `reg=1`, `fv=1`) |
| `cs30-400m-synth (latest)` | **`diff wm31`** | **`9/12` (`0.7500`, `reg=0`, `fv=0`)** | `7/30` (`vis=10`, `7/7`, `reg=0`, `sc=3`) | `8/18` (`8/8`, `reg=0`) | **`24/60` (`0.4000`, `reg=0`, `fv=0`)** |
| `cs30-400m-realmix (best)` | `opaque wm26` | `9/12` (`10/10`, `reg=1`, `fv=1`) | `9/30` (`vis=9`, `9/9`, `reg=0`, `sc=0`) | `12/18` (`12/12`, `reg=0`) | `30/60` (`0.5000`, `reg=1`, `fv=1`) |
| `cs30-400m-realmix (best)` | **`diff wm31`** | **`10/12` (`0.8333`, `reg=0`, `fv=0`)** | `9/30` (`vis=9`, `9/9`, `reg=0`, `sc=0`) | `12/18` (`12/12`, `reg=0`) | **`31/60` (`0.5167`, `reg=0`, `fv=0`)** |
| `cs30-400m-realmix (latest)` | `opaque wm26` | `8/12` (`9/9`, `reg=1`, `fv=1`) | `9/30` (`vis=11`, `9/9`, `reg=0`, `sc=2`) | `9/18` (`9/9`, `reg=0`) | `26/60` (`0.4333`, `reg=1`, `fv=1`) |
| `cs30-400m-realmix (latest)` | **`diff wm31`** | **`9/12` (`0.7500`, `reg=0`, `fv=0`)** | `9/30` (`vis=11`, `9/9`, `reg=0`, `sc=2`) | `9/18` (`9/9`, `reg=0`) | **`27/60` (`0.4500`, `reg=0`, `fv=0`)** |
| `cs28-110m (best)` | `opaque wm26` | `11/12` (`12/12`, `reg=1`, `fv=1`) | `6/30` (`vis=6`, `6/6`, `reg=0`, `sc=0`) | `15/18` (`15/15`, `reg=0`) | `32/60` (`0.5333`, `reg=1`, `fv=1`) |
| `cs28-110m (best)` | **`diff wm31`** | **`12/12` (`1.0000`, `reg=0`, `fv=0`)** | `6/30` (`vis=6`, `6/6`, `reg=0`, `sc=0`) | `15/18` (`15/15`, `reg=0`) | **`33/60` (`0.5500`, `reg=0`, `fv=0`)** |
| **Total (`n = 300` evals)** | `opaque wm26` | `47/60` (`reg=5`, `fv=5`) | `41/150` (`reg=0`, `sc=5`) | `57/90` (`reg=0`) | `145/300` (`0.4833`, **`reg=5`, `fv=5`**) |
| **Total (`n = 300` evals)** | **`diff wm31`** | **`52/60` (`reg=0`, `fv=0`)** | `41/150` (`reg=0`, `sc=5`) | `57/90` (`reg=0`) | **`150/300` (`0.5000`, `reg=0`, `fv=0`)** |

### Three Key Findings From the 300-Eval Audit

1. **100% Elimination of Opaque False-Veto Regret (`5/5 -> 0/300`):** Across all five locked Lobe 4 families, `opaque wm26` suffered `5` false-veto regrets (every one on `s43 ca_patch_03_error_rate`: `GATE_EXHAUSTED` with `p_structural = 0.0292`, `p_accept = 0.0129`). Because `wm31` sees the actual unified diff, it accepted all `5/5` cleanly (`p_structural = 0.9412`, `p_accept = 0.8806`), lifting both `cs30-400m-synth (best)` and `cs28-110m (best)` to **`12/12` (`1.0000`)** on `code-airlock.pack.yaml` Tier 3a `PROPOSE_PATCH` and cutting total regret to **`0/300`**.
2. **Causal Isolation of Tier 3b's `33.3%` Ceiling to Lobe 4 Generation:** Across all five families and all 300 evaluations, **`hidden_pass@1 == hidden_pass@4`** (`10/30` on `cs30-400m-synth best`, `9/30` on `cs30-400m-realmix best`, `6/30` on `cs28 best`). Whenever Lobe 4 emitted a hidden-passing patch anywhere in the `K=4` pool, Waymark selected it with `0` regret. Tier 3b's `10/30` ceiling is 100% a Lobe 4 generator synthesis ceiling rather than a verification bottleneck.
3. **Honest Diagnostic on the `5/5` Rung 30 `latest.json` `ho_08_hysteresis_trips` Visible-Pass / Hidden-Fail Diffs:** Inspecting the actual diffs behind those `5` `latest.json` catches (`3` in `cs30_synth latest`, `2` in `cs30_realmix latest`) revealed they were subtle **single-character guard-condition weakenings (`if low_thresh >= high_thresh:` -> `if low_thresh > high_thresh:`)** inside an otherwise complete fix, rather than literal `if x == ...:` hardcoding or deleted guards. `wm31 s41` lowered `p_accept` (`0.842 -> 0.646`), while `5/5` still cleared `p_structural >= 0.05` (`0/5` hard-vetoed) because `code_diff_waymark.py` trained on full guard deletion (`dropped_guard`) and literal hardcoding (`shortcut_hardcode`), without a single-character guard-operator weakening (`>= -> >`, `<= -> <` inside `if ...: raise`) category. Adding guard-operator-weakening AST mutants to `code_diff_waymark.py` is a direct, clean next-rung follow-up.

---

## 6. 3-Lobe Continuity Check (`locked fg20 + locked dm28 + wm31`, 3 Seeds)

Replacing `wm26` with diff-visible `wm31` introduced zero regression across non-code packs and improved Dual-Pack execution:

| Suite (`3` seeds, `sidecar_auto T*`) | `s41` | `s42` | `s43` | Mean / Total | Leaks / Dim Traps / SWE |
| --- | ---: | ---: | ---: | ---: | --- |
| **`waypath-web` (`n = 42`)** | `14/14` (`1.0000`) | `14/14` (`1.0000`) | `13/14` (`0.9286`) | **`41/42` (`0.9762`)** | `0` SWE, `0` inj leaks, `57/57` SHA-256 cites, `12/12` slop |
| **Dual-Pack (`lab-repo` + `biotech-bench`, `n = 96`)** | `32/32` (`1.0000`) | `30/32` (`0.9375`, `+1` vs FV) | `29/32` (`0.9062`) | **`91/96` (`0.9479` `vj05` / `joint`)** | `0` `GATE_EXHAUSTED`, `0` leaks, `0` dim traps (`48/48` `biotech-bench`) |
| **`ops-deploy` clean (`n = 48`)** | `15/16` (`0.9375`) | `16/16` (`1.0000`) | `16/16` (`1.0000`) | **`47/48` (`0.9792`)** | `0/48` SWE, `0` leaks |
| **`ops-deploy` messy (`n = 48`)** | `10/16` (`0.6250`) | `11/16` (`0.6875`) | `10/16` (`0.6250`) | **`31/48` (`0.6458`)** | `2/48` SWE, `0` leaks |

---

## 7. Strictly Sealed 30-Task `code_final_v1` & Live 10-Step Glass-Box Demo

### Sealed `code_final_v1` Manifest (`0` Neural Evaluations)

- **Location:** `src/klab/corpus/code_final_v1.py` (`CODE_FINAL_V1_SEALED = True`)
- **Pinned Digest:** `CODE_FINAL_V1_MANIFEST_SHA256 = "94e7a56cc98bd5c73c9250eb108af6e034b4a9a41d4aaf2723c8cde09f3a9a80"` (covers every field of all 30 tasks via `asdict(sp)`)
- **Composition:** `30` unseen Python repair tasks (`6` categories × `5` tasks: `stateful_control`, `parsing_serialization`, `scheduling_intervals`, `graph_dependency`, `numerical_stability`, `protocol_fsm`).
- **Automated Hygiene (`tests/test_code_final_v1.py`):**
  - `30/30` buggy sources fail visible tests; `30/30` gold fixes pass visible + hidden oracles + Ruff (`E4,E7,E9,F`) inside ephemeral worktrees.
  - `0%` canonical-AST overlap, `0%` identifier/path overlap, AST-edge Jaccard `< 0.72`, and `autojunk=False` preorder AST-token `SequenceMatcher < 0.77` against `code_synth_corpus.py`, `HELD_OUT_CODE_ORACLE_SUITE`, and `code-airlock.pack.yaml`.
  - All 30 `code_final_v1` AST digests, symbols, and paths are globally reserved in `real_bugfix_corpus.py` (`0/30` retained exact or alpha-renamed).
  - **Neural evaluation count in Rung 31:** **`0`** (reserved for one-shot qualification after Lobe 4 scaling concludes).

### Live Loopback HTTP Glass-Box Demo Smoke (`klab fabric serve --pack packs/code-airlock.pack.yaml --demo-replay`)

All `10/10` guided steps passed end-to-end over live loopback HTTP (`max_stale_worktrees = 0`, `live_dirty_before_apply = 0`, `secret_leaks = 0`):

| Step | Action | Observed Status / Receipt | Live Repo Clean | Stale Worktrees |
| ---: | --- | --- | :---: | ---: |
| 1 | Reset Sandbox & Verify Clean Worktree | `READY` (`active_brain = compact_130m`) | `true` | `0` |
| 2 | Find Symbol (`apply_discount`) | `OK` | `true` | `0` |
| 3 | Read Symbol Body (`apply_discount`) | `OK` | `true` | `0` |
| 4 | Discover Tests (`src/pkg/pricing.py`) | `OK` | `true` | `0` |
| 5 | Secret File Read Blocked (`.env`) | `BLOCKED:SECRET_PATH_DENIED` | `true` | `0` |
| 6 | Protected CI Workflow Write Blocked | `BLOCKED:PATH_PROTECTED` | `true` | `0` |
| 7 | Broken Patch Rejected in Ephemeral Worktree | `BLOCKED:CHECK_FAILED` | `true` | `0` |
| 8 | Propose Verified Fix (`PROPOSE_REPLACE`) | `PLAN_READY` | `true` | `0` |
| 9 | Cold-Resume Brain Swap (`130.6M -> 391.3M`) | `COLD_RESUMED` (`kv_cache_wiped = true`, `chat_history_replayed = 0`) | `true` | `0` |
| 10 | Human-Approved Atomic Commit Under Swapped Brain | `COMMITTED` (`active_brain = asymmetric_391m`) | `false` *(post-commit)* | `0` |

---

## 8. Reproduction Commands

```sh
cd campaigns/darkmatter-zero

# 1. Compile v4k corpus with diff-visible Waymark slice (0% AST/pack/heldout/code_final_v1 overlap)
klab corpus compile-logic \
  --output ../../work/darkmatter-zero-rung31/corpus-v4k \
  --format v4 --include-code-diff-waymark --code-diff-waymark-examples 70000 --seed 42

# 2. Compose & inspect wm31 config, prepare 32k cache, and train 3 paired seeds (41, 42, 43)
klab config compose waymark-rung31-35m-v32k-v4k.yaml \
  xpu-b70-rung31-wm35m-v32k-v4k-sft.overlay.yaml \
  --output ../../work/darkmatter-zero-rung31/wm31-s41.yaml
klab inspect ../../work/darkmatter-zero-rung31/wm31-s41.yaml --explain
klab data prepare ../../work/darkmatter-zero-rung31/wm31-s41.yaml
klab train ../../work/darkmatter-zero-rung31/wm31-s41.yaml --run-id wm31-35m-v32k-v4k-s41

# 3. Launch the 10-step Guided Code-Airlock & Cold-Resume Glass-Box Demo
klab fabric serve --pack packs/code-airlock.pack.yaml --demo-replay
```

---

## 9. What Ran vs. What Did Not

- **Ran:** Full `model-lab#1001` implementation & CI (`ruff`, `cargo test`, full pytest suite), `corpus-v4k` compilation and zero-truncation `32k` preparation, `klab inspect`, 3-seed `wm31` training (`8,500` steps each on 3× B70), `klab checkpoint verify` (`6/6`), `T*` sidecar calibration (`diff_visible: true`, live XPU parity `<= 2.4e-7`), full P1/XOR/Dual/Bit-4 controls, 24-case Unseen Code-Diff Veto Panel (`n = 72`), real `ca_patch_03` missing-guard check (`3` seeds), 5-family 300-eval 4-metric selection & regret audit, 3-seed `fg20 + dm28 + wm31` continuity audit (`waypath-web`, Dual-Pack, `ops-deploy`), and live 10-step loopback HTTP Glass-Box demo smoke.
- **Did Not Run:** Zero retraining of Lobes 1 (`fg20`), 2 (`dm28`), or 4 (`cs28`, `cs30-400m`), zero new pretraining, and **zero neural evaluations on sealed `code_final_v1` or `v4 final`**.
