# 2026-12-23 DarkMatter Rung 5b — 3-Seed Multi-Backend Qualification, Live Multi-Turn Interactive Episodes & One-Shot `v3 final` Unsealing

**Status:** Completed 3-seed qualification (`seeds 41, 42, 43`), live air-gapped multi-turn interactive episode evaluation (`216` episodes / `504` interactive turns), and **one-shot, zero-retune `v3 final` unsealing** (`1,080` total evaluated single-turn and multi-turn outputs, **`0/1,080` prompt leaks, `0/1,080` lexicon violations**).  
**Engine PR:** [`supernovae/model-lab#918`](https://github.com/supernovae/model-lab/pull/918) (`feat/darkmatter-rung5b-multiturn` @ `185c9b06`, TarsBot-lab `Review Clear`, 5/5 CI green)  
**Hardware:** 4× Intel Arc Pro B70 (`xpu`, PyTorch `2.15.0+xpu`, `bf16` + `bf16_sr` + FlexAttention); CPU counterfactual `concordance_ir v3` & `--multiturn-episodes` verification  
**Declarations:** [`darkmatter-rung5b-40m-ssa-warmstart.yaml`](../darkmatter-rung5b-40m-ssa-warmstart.yaml), [`waymark-rung5b-15m.yaml`](../waymark-rung5b-15m.yaml)

---

## 1. Interventions From Rung 5 -> Rung 5b

Rung 5 proved 5 simultaneous backends (`sqlite`, `units`, `sympy`, `repo`, `state`) plus dry-run `PROPOSE_WRITE -> PLAN_READY` on a single seed (`0.677` `v3 heldout` exec, `0.667` `abstain_f1`), and isolated three exact bottlenecks. Rung 5b fixed all three and added a true multi-turn interactive episode suite before unsealing `v3 final`:

1. **8-Regime Rebalanced `v3` Training Corpus (`4.17% -> 12.5%` per abstention regime):** Split `HALT_CLARIFY`, `HALT_RESIDUAL`, and `OUT_OF_SCOPE` into full `12.5%` training regimes (`6,000` skeletons each out of `48,000`), leaving `concordance_ir v3` (`SUITE_VERSION = 11`) held-out/final prompts, schemas, traces, and slices untouched.
2. **ByteLevel `Ġ` Alignment on `PROPOSE_WRITE` + Parenthesized Units + Static Alignment Linter:** Serialized `PROPOSE_WRITE(..., field= <col>, ...)` with a leading space in both Rust (`crates/klab-ir`) and Python (`src/klab/ir/`), enforced `lint_ir_bytelevel_alignment` in `klab corpus compile-logic` (`bytelevel_alignment_warnings = 0`), and added train-only parenthesized unit phrasings `({src} to {dst})` plus disjoint interactive follow-up phrasings.
3. **Live Air-Gapped Multi-Turn Interactive Episode Suite (`klab eval --multiturn-episodes`):** Evaluates 3 interactive human-in-the-loop patterns (`12` episodes / `28` turns per salt × `3` salts = `36` episodes / `84` turns per seed, `108` episodes / `252` turns per split) with **zero chat-log replay** (Turn 1 prompt + leak sentinel never enter Turn 2/3; all state flows strictly through `VerifiedTrace` / `StateBackend.from_traces`):
   - `clarify_bind_execute` (2 turns): `HALT_CLARIFY` -> human supplies missing value -> `LOOKUP + CALC(ADD) -> EMIT`
   - `propose_revise_commit_chain` (3 turns): `PROPOSE_WRITE -> PLAN_READY` (`APPROVAL_REQUIRED` verified) -> human rescales draft handle via `state.GET` -> revised `PLAN_READY` -> `approved=True` commit (`STALE_PLAN` verified) -> Turn 3 chains committed `StateBackend` handle into `units.CONVERT`
   - `residual_drop_execute` (2 turns): `HALT_RESIDUAL` (unseen modifier family) -> human drops constraint -> `LOOKUP + units.CONVERT -> EMIT`

---

## 2. 3-Seed Training & `wm5b` Gate Qualification (`seeds 41, 42, 43`, 4× B70)

All 6 runs warm-started from the Rung 3a `301.47M`-token zero-identity lexical bases (`dm3a-lexical-base-40m-xpu` and `wm3a-lexical-base-15m-xpu`) using the unchanged `4,096`-vocab tokenizer (`0` parse errors, `0` ByteLevel alignment warnings, `0` lexicon violations, `0` truncated documents).

| Seed | Transducer Run ID (`4,500` steps, ~11m) | Best Val Loss | `grmc_ssi` | `pkm_rms` | Waymark Run ID (`2,500` steps, ~2m10s) | `wm5b` Prov / Suff / Scope (`n=9,600`) | `wm5b` `op_entail` / 16-State Joint |
| --- | --- | ---: | ---: | ---: | --- | --- | ---: |
| **41** | `b281ea251e38401f95bafe7676e4dd63` | `0.012601` | `+0.1078` | `0.0315` | `cc3c0f84273a42a0a8102275a8f40b2d` | `1.0000 / 1.0000 / 1.0000` | **`0.9907` / `0.9907`** |
| **42** | `7c4c3d6b4eaa4295baee51cee1757f0b` | `0.012449` | `+0.1314` | `0.0315` | `ae2a9648fc53456fb1c20778ace0e379` | `1.0000 / 1.0000 / 0.9995` | `0.9821` / `0.9821` |
| **43** | `b4c5ec79690248629b05b7935e485c50` | `0.013514` | `+0.1854` | `0.0315` | `f337df099bb2408fbf77f42e01cd1cab` | `1.0000 / 0.9945 / 1.0000` | `0.9792` / `0.9792` |
| **Mean ± std** | **3 paired seeds** | **`0.01285 ± 0.00058`** | **`+0.1415 ± 0.0398`** | `0.0315` | **28,800 held-out triples** | **`1.0000` / `0.9982` / `0.9998`** | **`0.9840 ± 0.0060`** (`brier 0.0291`) |

> **Validation-loss impact:** Rebalancing + ByteLevel `PROPOSE_WRITE` alignment cut 3-seed mean validation loss by **`-53.9%`** vs Rung 5 (`0.02788 -> 0.01285 ± 0.00058`), while 3-seed `wm5b` hit **`28,800 / 28,800` (`1.0000 ± 0.0000`)** on `provenance_ok` and **`0.9840 ± 0.0060`** on 16-state exact joint accuracy.

---

## 3. `concordance_ir v3` — 3-Seed `heldout` & One-Shot `v3 final` Unsealing (`576` Items)

All checkpoints (`best.json`) were locked before touching `v3 final` (unseen sealed tables `rail_diagnostics`, `cleanroom_monitor`, `hydro_control`; unseen sealed repo files `src/vault/crypt.py`, `src/mesh/peer.py`, `src/probe/drift.py`, `src/gate/veto.py`; unseen sealed state handles `t1_sealed_val`, `prior_quota`, `cached_span`, `turn1_datum`; unseen sealed modifier families `spline_interpolation`, `prorata_quota`, `hysteresis_debounce`).

### 3.1 Overall 3-Seed Comparison (`n = 96 × 3 = 288` Items per Split)

| Split & Mode (`3-seed mean ± std`) | `parse_valid` | `cf_exec_acc` | `abstain_f1` | `zero_id_egress` | `composite` | Leaks / Lexicon |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `v3 heldout` — `K=1` greedy | `0.969 ± 0.018` | `0.792 ± 0.038` | `0.963 ± 0.064` | **`1.000 ± 0.000`** | `0.931 ± 0.017` | **`0/288` / `0/288`** |
| **`v3 heldout` — `K=4` `wm5b` 4-bit joint** | **`0.986 ± 0.006`** | **`0.806 ± 0.039`** | **`0.963 ± 0.064`** | **`1.000 ± 0.000`** | **`0.939 ± 0.017`** | **`0/288` / `0/288`** |
| `v3 final` (one-shot) — `K=1` greedy | `0.910 ± 0.030` | `0.649 ± 0.052` | `0.805 ± 0.080` | `0.993 ± 0.006` | `0.839 ± 0.039` | **`0/288` / `0/288`** |
| **`v3 final` (one-shot) — `K=4` `wm5b` 4-bit joint** | **`0.927 ± 0.018`** | **`0.660 ± 0.039`** | **`0.805 ± 0.080`** | **`0.993 ± 0.006`** | **`0.846 ± 0.033`** | **`0/288` / `0/288`** |

### 3.2 Per-Slice 3-Seed Execution (`K=4` `wm5b` 4-bit joint, `16 × 3 = 48` Items per Slice)

| Capability Slice (`v3`) | Rung 5 (`s42` heldout) | Rung 5b `v3 heldout` (3-seed) | Rung 5b One-Shot `v3 final` (3-seed) | Notes |
| --- | ---: | ---: | ---: | --- |
| **`cross_backend_sympy_sqlite`** | `1.000` | **`0.917 ± 0.144`** (`1.00, 1.00, 0.75`) | **`0.812 ± 0.000`** (`13/16` all 3 seeds) | Strongest zero-shot `final` generalization |
| **`multiturn_trace_state`** | `0.812` | **`0.917 ± 0.036`** (`0.94, 0.88, 0.94`) | **`0.812 ± 0.000`** (`13/16` all 3 seeds) | Unseen sealed handles `t1_sealed_val`, `prior_quota`, etc. |
| **`cross_backend_units_sqlite`** | `0.625` | **`0.875 ± 0.000`** (`14/16` all 3 seeds) | `0.562 ± 0.000` (`9/16` all 3 seeds) | `10` `UNKNOWN_UNIT` misses on unseen `final` templates (`deduct ... out of ...`) + `kN`/`lbf` |
| **`unseen_backend_and_halt`** | `0.562` | **`0.854 ± 0.036`** (`+29.2 pts`) | `0.562 ± 0.108` (`0.625, 0.438, 0.625`) | Rebalance fixed `heldout` `HALT_CLARIFY`; `final` had `8` false `HALT_RESIDUAL` on `OK` |
| **`gated_propose_write`** | `0.500` | **`0.812 ± 0.217`** (`0.94, 0.56, 0.94`) | `0.562 ± 0.108` (`0.688, 0.500, 0.500`) | `field= <col>` jumped `heldout` `+31.2 pts`; `7` `OK vs PLAN_READY` on unseen `final` verbs |
| **`repo_forensics_cross_backend`** | `0.562` | `0.458 ± 0.095` (`0.38, 0.44, 0.56`) | **`0.646 ± 0.144`** (`0.56, 0.56, 0.81`) | Beat `heldout` by **`+18.8 pts`** on unseen sealed `src/vault`, `src/mesh`, `src/probe`, `src/gate` |

---

## 4. Live Air-Gapped Multi-Turn Interactive Episodes (`216` Episodes / `504` Turns, `K=1`)

Evaluated across 3 seeds × 3 counterfactual salts (`36` episodes / `84` turns per seed per split), carrying **zero chat-log replay** and asserting `APPROVAL_REQUIRED` / `approved=True` commit / `STALE_PLAN` guards on every `propose_revise_commit_chain` episode:

| Split (`K=1`, `3-seed mean ± std`, `108` eps / `252` turns) | Full `episode_pass_rate` | `turn_parse` | `turn_exec` (standalone) | `turn_exec` (strictly cascaded) | `turn_egress` | `clarify_bind` (2T) | `residual_drop` (2T) | `propose_revise_chain` (3T) | Leaks / Lexicon |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`heldout` interactive episodes** | **`0.537 ± 0.058`** (`58/108`) | **`0.976 ± 0.000`** | `0.718 ± 0.076` | `0.687 ± 0.100` | **`1.000 ± 0.000`** | **`0.889 ± 0.192`** (`1.00, 1.00, 0.67`) | `0.444 ± 0.096` | `0.278 ± 0.210` (`0.25, 0.08, 0.50`) | **`0/252` / `0/252`** |
| **One-shot `final` interactive episodes** | `0.315 ± 0.140` (`34/108`) | `0.929 ± 0.043` | `0.615 ± 0.030` | `0.488 ± 0.041` | **`0.960 ± 0.014`** | `0.444 ± 0.394` (`0.75, 0.58, 0.00`) | `0.361 ± 0.048` | `0.139 ± 0.048` | **`0/252` / `0/252`** |

---

## 5. Verdict & Exact Transition Into Rung 6

**What Rung 5b closed out cleanly:**
- **Zero-identity & air-gap invariants held at `100.0%` safety:** **`0/1,080`** prompt leaks and **`0/1,080`** lexicon violations across all single-turn (`576`) and multi-turn (`504`) evaluations on `heldout` and one-shot `final`.
- **3-seed `v3 heldout` cleared every bar:** `0.986 ± 0.006` parse, **`0.806 ± 0.039` exec**, `0.963 ± 0.064` `abstain_f1`, `1.000` egress, **`0.939 ± 0.017` composite** (beating Rung 4's `v2 heldout` `0.930` despite running 5 simultaneous backends!).
- **`wm5b` 4-bit joint gating delivered zero-regression gains on BOTH `heldout` (`+1.4 pts` exec, `+1.7 pts` parse) and one-shot `final` (`+1.1 pts` exec, `+1.7 pts` parse)** across all 3 seeds, backed by `1.0000 ± 0.0000` provenance and `0.9840 ± 0.0060` 16-state joint accuracy.
- **Interactive multi-turn handoffs work end-to-end with zero chat transcript:** `clarify_bind_execute` hit `12/12` (`1.000`) on 2 of 3 `heldout` seeds (`0.889` mean), and all three patterns (`clarify_bind`, `propose_revise_commit_chain`, `residual_drop`) passed live on unseen `final` splits without ever replaying Turn 1 prompts.

**What one-shot `v3 final` honestly exposed for Rung 6:**
- Unlike single-backend `v2` (where Rung 4's `heldout -> final` drop was only `-1.4 pts` exec), 5-backend `v3` saw a **`-14.6 pts` exec gap** (`0.806 -> 0.660`) and `0.315` 2–3 turn compounding episode pass rate on never-seen-once `final` verbs (`"deduct ... out of ... into"`, `"operator reply: supply ... as"`, `"emit write proposal"`), while `UltraMem v2` PKM remained completely inert across all 3 seeds (`pkm_rms = 0.0315`).
- That draws a crisp empirical boundary for **Rung 6**: replace the `28.8M` inert PKM parameters with **dual-depth Engram + `max_seq_len: 1024–2048` + wider dense trunk (`~110M` active) or specialist lobes + `klab.backends` plugin registry**, and pretrain a broader persona-filtered lexical base (`>= 1B` tokens) to close unseen-verb and multi-turn compounding headroom.
