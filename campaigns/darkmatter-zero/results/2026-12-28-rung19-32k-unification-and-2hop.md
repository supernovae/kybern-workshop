# DarkMatter Rung 19: Unified `32,768`-Vocab Regularized SFT (`dm19`), `v4g` 3-Column Role Contrast & Bounded 2-Hop Foraging (`fg14`)

**Date:** 2026-12-28  
**Engine Repo:** [`supernovae/model-lab`](https://github.com/supernovae/model-lab) ([#949](https://github.com/supernovae/model-lab/pull/949), commit `00c92a43` off `806e44f7`)  
**Hardware:** `4×` Intel Arc Pro B70 (`xpu`, `bf16` + `fp32` master weights, `FlexAttention`, `output_head_chunk_tokens: 4096`) for parallel 3-seed SFT (`fg14` + `dm19`), `ops-deploy` marginal adaptation, and cached `PointerKVCache` 6-ruler evaluation  
**Status:** Completed (ZERO pretraining — reused locked `dm18-k12-v32k-5.0b-cooled` `4.99B` `32k` base + locked `wm6b-lexical-base-35m-xpu` + locked `4k wm14`; fixed `RecoveryResult` JSON serialization in `trainer.py:1016`; trained 3-seed `fg14` and 3-seed unified `dm19` with `0` non-finite spikes and positive `grmc_ssi` on all 3 seeds; evaluated all 6 rulers on BOTH `best.json` and `latest.json` across all 3 seeds + `0/8/32`-shot `ops-deploy` adaptation; **`v4 final` strictly skipped**)

---

## 1. Scientific Goals & Experimental Setup

Rung 18 proved `V* = 32,768` wins cleanly on compression (`1.371×`), exact same-bytes `bpb` (`0.79317 bpb`), and zero-shot language transfer (`0.6250` messy at `5b_best`, `0.9375` dual-pack at `mb_best`), while surfacing three specific gaps:
1. **Rung 18 `best@1k` vs `latest@11.5k` split:** Running Rung 14's `11,500`-step `4k` schedule on `32,768` BPE (`25.17M` tied embeddings) over-specialized the embeddings past step `1,250` (val loss `0.0067 -> 0.0153`, negative `grmc_ssi`).
2. **Gate 0 `headroom_crossed` 3-column same-unit role binding:** `_V4E_HEADROOM_SPECS` only had 5 fixed column triples, leaving `headroom_crossed` at `0.000/0.000` (`4k`) and `0.333/0.000` (`32k 5b_latest`).
3. **Bounded 2-hop foraging & Lab `--resume` bug:** `ForagingRunner` lacked bounded 2-hop FK lookahead / connected-component unification, `fg13` missed `1/6` `S5` biofluid items (`s5_idiom_serum_concentration`), and `trainer.py:1016` threw `TypeError: Object of type RecoveryResult is not JSON serializable` on colliding `run_id`.

Rung 19 addresses all three with **zero pretraining**, keeping `crates/klab-ir`, `StepFabricRunner`, `MacroStore`, `backends.py`/`openapi.py` zero-domain-string invariants, and locked `4k wm14` (`sidecar_auto T*`) completely unchanged:

| Lobe | Vocab | Active Params | Sparse Lookup Params | Total Params | Active FLOPs / tok (Fwd / Train) | Lexical Base |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| **Lobe 1: Forager (`fg14`, 2-hop)** | `4,096` | `35,012,864` (`35.01M`) | `20,978,176` (`20.98M`) | `55,991,040` (`55.99M`) | `70.03M` / `210.08M` | `1.002B` Rung 6b base (`4k`, locked) |
| **Lobe 2: Transducer (`dm19`, unified `32k`)** | **`32,768`** | **`130,597,937` (`130.60M`)** | `167,808,320` (`167.81M`) | **`298,406,257` (`298.41M`)** | **`261.20M` / `783.59M`** | **`4.994B` `dm18` `32k` K-12 base (`0.793 bpb`, locked)** |
| **Lobe 3: Waymark (`wm14`, locked)** | `4,096` | `35,012,864` (`35.01M`) | `20,978,176` (`20.98M`) | `55,991,040` (`55.99M`) | `70.03M` / `210.08M` | `1.002B` Rung 6b base (`4k`, locked) |
| **Cross-Tokenizer 3-Lobe (`4k + 32k + 4k`)** | Mixed | **`200.62M`** | **`209.76M`** | **`410.39M`** | **`401.25M` / `1,203.75M`** | `35.01M` only on upstream early exit |

---

## 2. Gate 1: Engine, Corpus & 2-Hop Foraging Upgrades (`model-lab`)

1. **`RecoveryResult` JSON serialization fix (`checkpoints.py`, `trainer.py:1016`):** Added `.as_dict()` on `CheckpointRecord`, `VerificationReport`, and `RecoveryResult` and updated `trainer.py` to serialize `report.as_dict()`, verified by `test_trainer_existing_run_collision_serializes_recovery_report_json`.
2. **`v4g` Procedural 3-Column Same-Unit Contrast (`logic_v4.py`):** Upgraded train-only `v4_idiom_unit_grounding` Sub-regime B from 5 fixed column triples to procedural stem composition (`12 × 12 × 12 × 7 = 12,096` distinct `(active, capacity, distractor)` same-unit triples across all `3! = 6` column permutations, balanced `below / equal / above` worlds, explicit literal `Compute X minus Y` order coverage, and 2-hop `A * V * s` energy chains), keeping `v4` val/heldout/final and `v3` splits untouched and enforcing `0%` overlap with Gate 0, `S1..S6`, and all 4 packs. Compiled `55,200` skeletons (`118,588` train SSA rows including **`15%` K-12 zero-ID lexical replay** from Rung 18's uniformly stratified `256 MiB` sample; `0` parse errors, `0` lexicon violations, `0` ByteLevel `Ġ` warnings, `0` truncations at `seq_len: 768`; shallow Waymark controls `0.5734` prompt-blind / `0.5489` candidate-blind).
3. **Bounded 2-Hop Epistemic Foraging (`foraging.py`, `foraging_corpus.py`, `epistemic_assay.py`):**
   - Added `ForagingBudget.max_inspected_tables`, connected-component dimensional unification (`[A] -> [V] -> [s] -> energy`), hop-slot reservation (`seed_limit = max(1, cap_tables - max_inspect_hops)`), and bounded 1-step FK lookahead inside `ForagingRunner.inspect()`, preserving `max_inspect_hops=1` backward compatibility.
   - Added `build_s6_twohop_assay_items()` (`S6_twohop_foraging`: 3 chains `A -> B -> C` where `C` shares `0%` lexical overlap with the prompt and shares its unit (`degK`, `lpm`, `uM`) with `25` distractors in the 200-table pool).
   - Expanded `foraging_corpus.py` (`20,000` rows, `0` parse errors, `0` lexicon violations, `0%` overlap with `S1..S6` and packs) with biofluid mass-concentration (`mg/mL`, `ug/mL`, `g/L`) and 2-hop chain coverage.
   - Full `model-lab` verification: `cargo test` `9/9`, `ruff check` & `ruff format --check` clean (`719` files), `0` domain strings in `backends.py`/`openapi.py`, **`2,428 passed, 0 failed`** CPU pytest.

---

## 3. Gate 2: Training Receipts (`fg14` + Unified `32k dm19`, `0` Non-Finite Spikes)

### 3.1 Lobe 1: `fg14` (`35.01M`, `4k` Vocab, `2,000` Steps, `seq_len: 512`, `0` Truncations)

| Run ID | Seed | Wall Time | `best.json` Val Syntax / Exact (`n=200`) | `latest.json` Val Syntax / Exact | Selected | Lexicon Violations |
| --- | ---: | ---: | ---: | ---: | --- | ---: |
| `fg14-35m-s41` | `41` | `7m 04s` | **`1.0000` / `0.9550`** | `1.0000` / `0.9400` | `best.json` | `0` |
| `fg14-35m-s42` | `42` | `7m 17s` | **`1.0000` / `0.9600`** | `1.0000` / `0.9600` | `best.json` | `0` |
| `fg14-35m-s43` | `43` | `7m 32s` | **`1.0000` / `0.9700`** | `1.0000` / `0.9500` | `best.json` | `0` |
| **`fg14` 3-Seed Mean** | `41–43` | `7m 18s` | **`1.0000` / `0.9617`** | `1.0000` / `0.9500` | `best.json` | **`0/600`** |

### 3.2 Lobe 2: Unified `dm19` (`130.60M`, `32,768` Vocab, `4,500` Steps, `peak 5e-5 -> 5e-6`, `15%` K-12 Replay)

| Run ID | Seed | Status | Wall Time | Best Step / Val Loss | Latest Step / Val Loss | `grmc_erank` | **`grmc_ssi`** | Triage Integrity |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | --- |
| `dm19-v32k-v4g-s41` | `41` | completed (`0` spikes) | `20m 56s` | `1,250` / **`0.004117`** | `4,500` / **`0.006016`** | `0.3282` | **`+0.0116`** | `PASS` |
| `dm19-v32k-v4g-s42` | `42` | completed (`0` spikes) | `20m 49s` | `1,250` / **`0.003869`** | `4,500` / **`0.005518`** | `0.3330` | **`+0.0010`** | `PASS` |
| `dm19-v32k-v4g-s43` | `43` | completed (`0` spikes) | `21m 25s` | `1,500` / **`0.004328`** | `4,500` / **`0.005545`** | `0.3337` | **`+0.0209`** | `PASS` |
| **`dm19` 3-Seed Mean** | `41–43` | **3/3 clean** | **`21m 03s`** | **`0.004105`** (`-43.4%` vs R18) | **`0.005693`** (`-62.1%` vs R18) | **`0.3316`** | **`+0.0112`** *(all positive)* | **`3/3 PASS`** |

Halving peak LR (`1e-4 -> 5e-5`), shortening SFT (`11,500 -> 4,500`), adding `15%` K-12 zero-ID replay, and setting `grad_clip_norm: 0.5` + `weight_decay: 0.08` eliminated all non-finite spikes (`3/3` clean), cut `latest` val loss **`-62.1%`** (`0.0150 -> 0.00569`), and flipped `grmc_ssi` positive on every seed (`+0.0010` to `+0.0209` vs Rung 18's `-0.0245` / `-0.0062`).

---

## 4. Gate 3: Unified Single-Checkpoint Audit Across All 6 Rulers (`4k fg14 + 32k dm19 + 4k wm14`)

### 4.1 Master 6-Ruler Comparison (`best` vs `latest` Unification Check, 3-Seed Means)

| Ruler & Split (`n` per 3-seed arm) | R17 `4k 4.99B` | R18 `32k 5b_best` | R18 `32k 5b_latest` | **`dm19_best`** (`@1.25–1.5k`) | **`dm19_latest`** (`@4.5k`) | Leaks (`dm19`) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Ruler 1: Gate 0 Paired Literal / Idiomatic** (`n=72` pairs) | `0.6389` / `0.4028` | `0.7500` / `0.5972` | `0.7778` / `0.5556` | **`0.9306` (`0` SWE)** / `0.5972` | **`0.9861` (`71/72`!) / `0.6806`** | **`0/288`** |
| **Ruler 1a: Gate 0 `headroom_crossed` Lit / Idi** (`n=18` pairs) | `0.0000` / `0.0000` | `0.2778` / `0.1111` | `0.3333` / `0.0000` | **`0.8889` (`0` SWE)** / `0.2778` | **`1.0000` (`18/18`, `0` SWE!) / `0.3889`** | **`0/72`** |
| **Ruler 2a: Zero-Shot `ops-deploy` Clean** (`n=48`) | `0.7917` | `0.8542` (`0` SWE) | `0.7708` (`3` SWE) | **`0.9167` (`44/48`, `1` SWE — peak!)** | `0.7917` (`1` SWE) | **`0/96`** |
| **Ruler 2b: Zero-Shot `ops-deploy` Messy** (`n=48`) | `0.4583` | **`0.6250`** (`2` SWE) | `0.3958` (`4` SWE) | `0.4375` (`4` SWE) | **`0.5000` (`0.500` every seed!)** | **`0/96`** |
| **Ruler 3: Zero-Shot Dual-Pack (`vj05` / `joint`, `n=96`)** | `0.8333` / `0.8438` | `0.8750` / `0.8854` | `0.8125` / `0.8229` | **`0.9167` / `0.9271`** (`lab 0.917`, `bio 0.917`) | **`0.9375` / `0.9479` (`91/96` — peak!)** | **`0/192`** |
| **Ruler 4a: `v4 heldout`** (`n=384`, `v4 final` skipped) | `0.9740` | `0.9297` (`1` exh) | `0.9583` (`0` exh) | **`0.9688`** (`0` exh) | **`0.9688` (`0.9688` every seed!)** | `0.9844` eg |
| **Ruler 4b: `v3` Live 3-Turn Episodes** (`n=108`) | `0.7778` | `0.7315` (`3` exh) | **`0.8704`** (`1` exh) | **`0.8519` (`s43=0.917`, `1` exh)** | `0.7685` (`s43=0.861`, `2` exh) | **`0/216`** |
| **Ruler 4c: `v3 heldout`** (`n=288`) | `0.7639` | `0.7118` | **`0.8507`** | `0.7986` (`0.993` eg) | **`0.8160` (`1.000` eg)** | **`0/576`** |
| **Ruler 5a: 3-Lobe `S1..S5` `B` / `F`** (`n=78` each) | **`0.9872` / `0.9744`** | `0.9487` / `0.8718` | `0.9102` / `0.9103` | **`0.9487` / `0.8974` (`0/390` SWE!)** | `0.9359` / `0.8974` (`1/78` SWE, `S4 1.000`) | **`0/780`** |
| **Ruler 5b: `S6_twohop_foraging` Recall (`E` 1-hop / `F` 1-hop -> `F` 2-hop)** | — | — | — | `0.6667` / `0.6667` -> **`1.0000` (`9/9`)** | `0.6667` / `0.6667` -> **`1.0000` (`9/9`)** | **`0`** |
| **Ruler 6: Zero-Shot 200-Endpoint OpenAPI 3.0** (`n=42`) | **`0.7857`** | `0.7619` | `0.6905` (`1` SWE) | `0.6905` (`5` SWE) | `0.6905` (`s43=0.786`, `3` SWE) | **`0/84`** |

### 4.2 Unification Verdict & Exact Per-Axis Highlights

1. **`best` vs `latest` chasm substantially closed — `dm19_latest` (`step 4,500`) and `dm19_best` (`step 1,250–1,500`) are both balanced, production-grade single checkpoints:**
   - **`dm19_latest` (`step 4,500`):** New all-time zero-shot Dual-Pack peak (**`0.9375 vj05` on EVERY single seed, `0.9479 joint` = `91/96`, `0.9479 K=1`, `lab-repo 0.9583 / 0.9792` with `s43 = 1.0000 = 16/16`**, `0` silent dim traps), new all-time Gate 0 peak (**`0.9861` literal = `71/72`**, **`0.6806` idiomatic**, `thermal_unit 1.000 / 1.000`, `rate_vs_capacity 0.944 / 0.833`), exact **`0.9688` `v4 heldout` on every seed**, **`0.5000` `ops-deploy` messy on every seed** (`+10.4 pts` vs Rung 18 `5b_latest`'s `0.3958`), and `3/3` OpenAPI `WORLD_MISMATCH` (`0` prod HTTP calls) + `ETag 412 STALE_PLAN` + `COMMITTED` + **`753×–1,910×`** 0-FLOP macro HTTP replay.
   - **`dm19_best` (`step 1,250–1,500`):** New all-time zero-shot `ops-deploy` clean peak (**`0.9167` = `44/48`**, `s42/s43 = 0.9375`, `1/48` SWE), **`0.9167 vj05 / 0.9271 joint` Dual-Pack**, **`0.8519` `v3` live 3-turn episodes** (`s43 = 0.9167`, matching Rung 14's `4k` record on `best.json`!), **`0.9688` `v4 heldout` (`0` exh)**, **`0.9306` Gate 0 literal (`0/72` SWE)**, and **`0/390` (`0.0000`) silent wrong executions across all five conditions `B..F` on `S1..S5`** (`B 0.9487`, `F 0.8974`, `S4 1.0000`)!
2. **`v4g` 3-column procedural contrast broke `headroom_crossed` wide open:**
   - Gate 0 `headroom_crossed` literal jumped from `0.0000` (Rung 17 `4k`) and `0.3333` (Rung 18 `32k`) to **`1.0000` (`18/18`, `0.0000` SWE) across ALL 3 `dm19_latest` seeds** (and `0.8889`, `0` SWE on `dm19_best`), while `headroom_crossed` idiomatic jumped from `0.0000` to **`0.3889`** (`0.5000` on `s41` & `s42`).
3. **`dm19` `0 / 8 / 32`-Shot `ops-deploy` Marginal Adaptation (`s41`, `latest.json`, `1×` B70):**

| Shots | Steps / Active TFLOPs | Wall (`s`) | `ops-deploy` Clean (`SWE`) | **`ops-deploy` Messy (`SWE`)** | Dual-Pack (`vj05` / `joint`) | `lab-repo` / `biotech-bench` | Leaks |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **`0`** | `0` / `0.0` | `0.0` | `0.7500` (`0.0625`) | `0.5000` (`0.1250`) | **`0.9375` / `0.9688`** | `0.9375` / `0.9375` | `0` |
| **`8`** | `12` / `57.77` | `44.3` | **`0.8750` (`0.0000` SWE)** | **`0.8125` (`13/16`, `+31.25 pts`!)** (`0.1250`) | `0.8750` / **`0.9062`** | `0.8750` / `0.8750` | `0` |
| **`32`** | `32` / `154.06` | `42.8` | **`0.8750` (`0.0000` SWE)** | `0.6875` (`0.1875`) | `0.8750` / `0.8750` | `0.8125` / `0.9375` | `0` |

In just **`8` shots (`12` steps, `44.3 s`, `57.77 TFLOPs`)**, `dm19 s41` reached **`0.8125` (`13/16`) on unfiltered messy paraphrases** (beating Rung 14 `1.0B` `128`-shot `0.6875` and Rung 18 `32k` `8`-shot `0.6875` by `+12.5 pts`!) with `0.0000` clean SWE and `0.9062` joint Dual-Pack retention.

### 4.3 Honest Findings on Bounded 2-Hop (`S6`) & `S5` Biofluid Disambiguation

1. **Bounded 2-hop foraging (`S6_twohop_foraging`) proved `100%` (`9/9`) at Lobe 1 + `ForagingRunner`:**
   - Across all 3 seeds (`n = 9`), `D_probe_lexical_unit` scored `0.3703` recall, `E_probe_inspect_1hop` scored `0.6667`, and `F_neural_forager` with `foraging_max_hops=1` scored `0.6667` (all missing the 2-hop table `C` buried among `25` identical-unit distractors), whereas **`F_neural_forager` with `foraging_max_hops=2` recovered `1.0000` (`9/9`) full 3-table chains within `max_inspected_tables = 3`** (`0` distractor fan-out, `1.0000` `S4` hostile CF, `0` leaks).
   - **Downstream execution gap isolated cleanly (`0/9` on BOTH `B_oracle` and `F`):** Even when handed all 3 exact tables (`B_oracle`), `dm19` and locked `wm14` failed all `9/9` `S6` items (`GATE_EXHAUSTED` on `sensor_calib_limit`, looking up waypoint table `A` instead of target table `C` on `coolant_flow` and `assay_potency`) because neither `dm19` nor `wm14` was trained on `"linked from <table_A> <key_A> to entry <key_C>"` waypoint-navigation prompts. Adding waypoint-navigation multi-table examples to `v4` SFT + Waymark is a clean, surgical Rung 20 target.
2. **Last `1/6` `S5` biofluid miss (`s5_idiom_serum_concentration`) isolated to Lobe 1's `4k` `1.0B` base:**
   - `fg14` (`4k` BPE, `1.0B` lexical base) still mapped unseen `"bloodstream richness"` to `dims=[ kDa, Da ]` (`molecular_mass_idiom`), triggering a safe fail-closed `HALT_BUDGET_EXHAUSTED` (`0` SWE, holding `S5` groundable recall at `0.8333 = 15/18` while `B_oracle` hit `1.0000`). Upgrading Lobe 1 (`fg`) and Lobe 3 (`wm`) onto a **`32,768`-vocab K-12 lexical base** gives Lobe 1 everyday English lexical priors (`bloodstream -> fluid/concentration`) without leaking benchmark tokens!
3. **Why `dm19` `ops-deploy` messy settled at `0.5000` vs Rung 18 `5b_best`'s `0.6250`:** Adding `15%` K-12 replay + `v4g` 3-column tables lifted `latest` messy `+10.4 pts` (`0.3958 -> 0.5000`) and `latest` Dual-Pack `+12.5 pts` (`0.8125 -> 0.9375`), while `5b_best`'s slightly looser `1e-4` step-`1,250` checkpoint remained `+12.5 pts` higher on zero-shot messy (`0.6250`)—confirming that noisy/colloquial phrasing diversity in SFT (or a `10B` `32k` K-12 trunk continuation) is the next clean lever for `>= 0.70+` zero-shot messy English.

---

## 5. Recommended Next Step (Rung 20)

1. **Extend the preserved un-decayed `4.80B` `32k` WSD trunk (`dm18-k12-v32k-110m-wsd-trunk`) to `10B` tokens** (and optionally train a `35M` `32k` K-12 base for Lobe 1 `fg15` + Lobe 3 `wm15` so Lobe 1 gains K-12 everyday English priors for unseen idioms like `"bloodstream"`).
2. **Add waypoint-navigation multi-table examples (`linked from <table_A> to <key_C>`)** and `headroom_crossed` idiomatic diversity to `v4h` so `S6` 2-hop execution matches `fg14`'s `1.0000` 2-hop recall and `headroom_crossed` idiomatic rises from `0.3889 -> >= 0.80+`.
3. **Compile static-shape single-token decode (`torch.compile`)** to cut eager `32k` `K=4` latency from `~1.3–1.8 s` toward `< 500 ms` on a single B70.

---

## 6. Declarations Added (Immutable)

- [`forager-rung19-35m.yaml`](../forager-rung19-35m.yaml)
- [`xpu-b70-rung19-fg35m-sft.overlay.yaml`](../xpu-b70-rung19-fg35m-sft.overlay.yaml)
- [`darkmatter-rung19-110m-v32k-v4g-ssa-warmstart.yaml`](../darkmatter-rung19-110m-v32k-v4g-ssa-warmstart.yaml)
- [`xpu-b70-rung19-dm110m-v32k-v4g-warmstart.overlay.yaml`](../xpu-b70-rung19-dm110m-v32k-v4g-warmstart.overlay.yaml)
