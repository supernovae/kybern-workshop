# DarkMatter Rung 20: All-3-Lobes `32,768`-Vocab K-12 Unification (`fg20` + `dm20` + `wm20`) & 2-Hop Waypoint Execution (`v4h`)

**Date:** 2026-12-28  
**Engine Repo:** [`supernovae/model-lab`](https://github.com/supernovae/model-lab) ([#950](https://github.com/supernovae/model-lab/pull/950), commit `d08fb2a8` off `6a03f20a`)  
**Hardware:** `4×` Intel Arc Pro B70 (`xpu`, `zero2` + `bf16_sr` + `FlexAttention` + `output_head_chunk_tokens: 4096`) for the shared `35M`-trunk `32k` K-12 base; `3×` B70 (`bf16` + `fp32` master weights) for parallel 3-seed SFT (`fg20`, `wm20`, `dm20`), `ops-deploy` marginal adaptation, and cached `PointerKVCache` 6-ruler evaluation  
**Status:** Completed (pretrained ONE shared `32,768`-vocab `49.69M`-active K-12 zero-identity base over `4.430B` tokens = 1 full epoch to warm-start both Lobe 1 `fg20` and Lobe 3 `wm20`; reused locked `dm18` `4.99B` `32k` cooled base with zero Lobe 2 pretraining; trained 3 paired seeds `41, 42, 43` of all three unified `32k` lobes `fg20` + `dm20` + `wm20`; evaluated all 6 rulers on BOTH `dm20_best` and `dm20_latest` + `0/8/32`-shot `ops-deploy` adaptation; **`v4 final` strictly skipped**)

---

## 1. Scientific Goals & Unified `32,768`-Vocab 3-Lobe Footprint

Rung 19 closed the `32k` SFT unification gap on Lobe 2 (`dm19`) and proved `1.0000` (`9/9`) bounded 2-hop recall on `S6_twohop_foraging`, while leaving two clean open hypotheses:
1. **Unifying Lobe 1 (Forager) and Lobe 3 (Waymark) on a `32,768`-vocab K-12 base:** Legacy Rung 6b `4k` `1.0B` Lobe 1 (`fg14`) still missed `1/6` `S5` zero-overlap idioms (`s5_idiom_serum_concentration`: `"bloodstream richness"` -> `kDa`, holding `S5` groundable recall at `15/18 = 0.8333`). Pretraining ONE compact `d=512, 12L` (`[2]` Engram) `32,768`-vocab K-12 base (`4.430B` tokens = 1 full epoch over Rung 18's prepared `32k` K-12 cache) tests whether K-12 everyday language priors lift Lobe 1 to `18/18` (`1.0000`) `S5` recall and strengthen Lobe 3 Waymark's semantic binding with zero benchmark overlap.
2. **Generic `v4h` 2-hop waypoint navigation (`+4%` train-only skeletons):** Adding procedural 3-table `(Table A, Table B, Table C)` waypoint-navigation chains (`0%` overlap with `S6`, `S1..S5`, Gate 0, and all 4 packs) plus matched wrong-table Waymark negatives (`K`) tests whether downstream `S6_twohop_foraging` end-to-end execution lifts off Rung 19's `0/9` while keeping zero regressions across `v4 heldout`, `v3` episodes, Dual-Pack, and `0/390` `S1..S5` silent wrong executions.

All three lobes share the exact `32,768` ByteLevel BPE vocabulary (`tokenizer-rung18-32k.yaml`, `waymark_gate_v1`), keeping `crates/klab-ir`, `StepFabricRunner`, `MacroStore`, and zero-domain-string invariants in `backends.py`/`openapi.py`/`foraging.py` untouched:

| Lobe (`klab inspect`) | Vocab | Active Params | Sparse Lookup Params | Total Params | Active FLOPs / tok (Fwd / Train) | Lexical Base |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| **Lobe 1: Forager (`fg20`, `32k`)** | **`32,768`** | **`49,692,928` (`49.69M`)** | `20,978,176` (`20.98M`) | **`70,671,104` (`70.67M`)** | `99.39M` / `298.16M` | **`4.430B` `dm20` `32k` K-12 base (`0.889 bpb`)** |
| **Lobe 2: Transducer (`dm20`, `32k`)** | **`32,768`** | **`130,597,937` (`130.60M`)** | `167,808,320` (`167.81M`) | **`298,406,257` (`298.41M`)** | `261.20M` / `783.59M` | **`4.994B` `dm18` `32k` K-12 base (`0.793 bpb`, locked)** |
| **Lobe 3: Waymark (`wm20`, `32k`)** | **`32,768`** | **`49,692,928` (`49.69M`)** | `20,978,176` (`20.98M`) | **`70,671,104` (`70.67M`)** | `99.39M` / `298.16M` | **`4.430B` `dm20` `32k` K-12 base (`0.889 bpb`)** |
| **Unified `32k` 3-Lobe System** | **`32,768`** | **`229.98M`** | **`209.76M`** | **`439.75M`** | **`459.97M` / `1,379.90M`** | `49.69M` only on upstream early exit |

---

## 2. Gate 1: Additive `v4h` 2-Hop Waypoint Navigation (`model-lab#950`)

1. **`V4_ADDITIVE_WAYPOINT_REGIME = "v4_twohop_waypoint_nav"` (`src/klab/corpus/logic_v4.py`, `logic_compiler.py`):**
   - Added `_build_v4_twohop_waypoint_nav()` generating procedural 3-table chains `(Table A, Table B, Table C)` in randomized schema order (`num_total_tables=3`) across 8 physical dimensions (`degK`, `degC`, `lpm`, `uM`, `nM`, `bar`, `W`, `kg`) covering lookup (`75%`), unit conversion (`15%`), and cross-table join (`10%`) — added at `+4%` (`1,920` train skeletons) with zero carve-out from `REGIMES_V4` or Rung 19 `v4g`, leaving `v4` validation/final and `v3` bit-for-bit untouched.
   - Added matched wrong-table waypoint/bridge Waymark negatives (`Table A` / `Table B` -> insufficient `K`) in `waymark_negative_for_v4_skeleton()` and included `v4_twohop_waypoint_nav` in `waymark_minimal_pairs_for_v4_skeleton()`.
   - Compiled `corpus-v4h`: `57,120` skeletons (`52,320` train, `4,800` val), `123,106` train SSA rows (including `18,466` = `15.0%` K-12 zero-ID lexical replay), `9,390` val SSA, `298,101` train / `26,458` val Waymark triples; `0` parse errors, `0` lexicon violations, `0` ByteLevel `Ġ` warnings, `0` truncations across all 3 prepared `32k` SFT caches (`foraging-fg20-v32k`, `waymark-gate-v4h-v32k-4bit`, `ssa-v4h-v32k`); shallow Waymark controls `0.5734` prompt-blind / `0.5487` candidate-blind.
   - Full `model-lab` verification (`d08fb2a8`): `cargo test` `9/9`, `ruff check` & `ruff format --check` clean (`719` files), `0` domain strings in `backends.py`/`openapi.py`/`foraging.py`, `test_rung20_v4h_twohop_waypoint_nav_and_zero_leakage` verifying `0%` overlap with `S6`/`S1..S5`/Gate 0/packs, and **`2,396 passed, 0 failed`** non-slow CPU pytest.

---

## 3. Gate 2: Shared `32k` `35M`-Trunk Base & All-3-Lobes SFT Receipts

### 3.1 Shared `32,768`-Vocab `49.69M`-Active K-12 Lexical Base (`dm20-k12-v32k-35m-base-r2`)

Passed Gate 0 (`klab inspect --explain`: `17.194 GiB` est peak; `klab stage --through warmup`: `355.7k tok/s`). Completed **`33,800` steps (`4,430,233,600` tokens = 1 full epoch, `3,000`-step WSD cooldown)** at **`364.8k tok/s`** (`12,519.8 s` total run wall across recovery from verified `step_00015000_gen_000007` after a power outage / UPS cutover, exercising PR `#949`'s `RecoveryResult.as_dict()` recovery path cleanly), finishing at **`best_val = latest_val = 2.112151`** (`grad_norm = 0.299`, `integrity = PASS`).

Exact same-bytes bits-per-byte (`bpb`) comparison against legacy `4k` `1.0B` `wm6b-lexical-base-35m-xpu`:

| Validation Split (Identical UTF-8 Bytes) | `wm6b` (`4k`, `1.0B` base) | **`dm20` (`32k`, `4.43B` base)** | Compression Gain | Exact `bpb` Delta |
| --- | ---: | ---: | ---: | ---: |
| **Rung 6a Val** (`397` docs, `508,739` B) | `0.93223 bpb` (`2.931 B/tok`) | **`0.86132 bpb`** (`3.875 B/tok`) | `1.322×` | **`-0.07091 bpb` (`-7.61%` rel.)** |
| **K-12 Val** (`400` docs, `351,606` B) | `1.21319 bpb` (`2.611 B/tok`) | **`0.88911 bpb`** (`3.515 B/tok`) | `1.346×` | **`-0.32408 bpb` (`-26.71%` rel.)** |

### 3.2 Lobe 1: `fg20` (`49.69M`, `32k` Vocab, `2,000` Steps, Unchanged Rung 19 Foraging Corpus)

| Run ID | Seed | Wall Time | Best Step / Val Loss | `best.json` Val Syntax / Exact (`n=200`) | `latest.json` Val Exact | Lexicon Violations |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `fg20-35m-v32k-s41` | `41` | `10m 25s` | `900` / `0.00351` | **`1.0000` / `0.9650`** | `0.9700` | `0` |
| `fg20-35m-v32k-s42` | `42` | `10m 36s` | `1,000` / `0.00171` | **`1.0000` / `0.9800`** | `0.9800` | `0` |
| `fg20-35m-v32k-s43` | `43` | `10m 29s` | `1,000` / `0.00152` | **`1.0000` / `0.9900`** | `0.9800` | `0` |
| **`fg20` (`32k`) 3-Seed Mean** | `41–43` | `10m 30s` | **`0.00225`** | **`1.0000` / `0.9783`** (`+1.66 pts` vs `4k fg14`) | **`0.9767`** | **`0/600`** |

### 3.3 Lobe 3: `wm20` (`49.69M`, `32k` Vocab, `7,500` Steps, Locked Strictly by `v4h` `val_joint`)

| Run ID | Selected Ckpt | `v4h` `val_joint` (`best` / `latest`) | Calibrated `T*` (Live XPU Parity) | 64-XOR (Leg / Ann) | **128-Dual (Leg / Ann)** | 136-P1 Acc / FAR (Leg = Ann) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `wm20-35m-v32k-s41` | `best@1750` | **`0.9415`** / `0.9365` | `0.9600` (`2.4e-7`) | **`16/16` / `16/16`** | **`32/32` / `32/32`** | **`0.9926` / `0.0000`** |
| `wm20-35m-v32k-s42` | `best@5000` | **`0.9605`** / `0.9485` | `0.9360` (`1.8e-7`) | **`16/16` / `16/16`** | **`32/32` / `32/32`** | **`0.9779` / `0.0139`** |
| `wm20-35m-v32k-s43` | `best@4250` | **`0.9570`** / `0.9385` | `0.9450` (`2.4e-7`) | **`16/16` / `16/16`** | **`32/32` / `32/32`** | **`0.9926` / `0.0000`** |
| **`wm20` (`32k`) 3-Seed Total** | `3/3 best` | **`0.9530`** (`+8.7 pts` vs `4k wm14`) | `0.936–0.960` (`<= 2.4e-7`) | **`48/48` (`1.0000`)** | **`96/96` (`1.0000` — FIRST PERFECT!)** | **`0.9877` (`403/408`) / `0.0046` FAR** |

Upgrading Waymark to the `32,768`-vocab `4.43B` K-12 base delivered a step-change across every uncheatable semantic binding control: **`v4` `val_joint` jumped `+8.70 pts` (`0.8660 -> 0.9530`)**, **64-XOR held `48/48` (`1.0000`)**, **128-Dual reached `96/96` (`1.0000`) on BOTH legacy and annotated headers across all 3 seeds for the first time in the campaign** (up from `84/96` on `4k wm14`), and **136-P1 jumped to `0.9877` (`0.0046` FAR, `0.0000` FAR on `s41` and `s43`)**.

### 3.4 Lobe 2: `dm20` (`130.60M`, `32k` Vocab, `4,500` Steps, Locked `dm18` `4.99B` Base + `v4h` SFT)

| Run ID | Seed | Wall Time | Best Step / Val Loss | Latest Step / Val Loss | `grmc_erank` | `grmc_ssi` | Status |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `dm20-v32k-v4h-s41` | `41` | `20m 06s` | `1,500` / `0.004239` | `4,500` / `0.008140` | `0.3281` | **`+0.0155`** | `completed` |
| `dm20-v32k-v4h-s42` | `42` | `20m 24s` | `1,250` / `0.005123` | `4,500` / `0.006063` | `0.3274` | **`+0.0281`** | `completed` |
| `dm20-v32k-v4h-s43` | `43` | `20m 19s` | `1,000` / `0.004767` | `4,500` / `0.007301` | `0.3328` | **`+0.0098`** | `completed` |
| **`dm20` 3-Seed Mean** | `41–43` | **`20m 16s`** | **`0.004710`** | **`0.007168`** | **`0.3294`** | **`+0.0178`** *(all positive)* | **`3/3 clean`** |

---

## 4. Gate 3: Unified `32k` 3-Lobe 6-Ruler Audit (`32k fg20 + 32k dm20 + 32k wm20`)

### 4.1 Master 6-Ruler Progression (Rung 19 Mixed `4k/32k/4k` vs Rung 20 Unified `32k/32k/32k`, 3-Seed Means)

| Ruler & Split (`n` per 3-seed arm) | R19 `dm19_best` (`4k/32k/4k`) | R19 `dm19_latest` (`4k/32k/4k`) | **`dm20_best`** (`32k` unified) | **`dm20_latest`** (`32k` unified) | Leaks (`dm20`) |
| --- | ---: | ---: | ---: | ---: | ---: |
| **Ruler 1: Gate 0 Paired Literal / Idiomatic** (`n=72` pairs) | `0.9306` / `0.5972` | **`0.9861` / `0.6806`** | `0.8889` (`1` SWE) / `0.6667` | **`0.9445` (`1` SWE, `s43=1.000`) / `0.6805`** | **`0/288`** |
| **Ruler 1a: Gate 0 `headroom_crossed` Lit / Idi** (`n=18` pairs) | `0.8889` / `0.2778` | **`1.0000` / `0.3889`** | **`1.0000` (`18/18`)** / `0.3333` | `0.8889` (`s43=1.000`) / `0.2222` | **`0/72`** |
| **Ruler 2a: Zero-Shot `ops-deploy` Clean** (`n=48`) | **`0.9167`** (`1` SWE) | `0.7917` (`1` SWE) | `0.8333` (`1` SWE) | `0.7917` (**`0/48` SWE!**) | **`0/96`** |
| **Ruler 2b: Zero-Shot `ops-deploy` Messy** (`n=48`) | `0.4375` (`4` SWE) | **`0.5000`** | `0.4792` (`3` SWE) | `0.4167` (`4` SWE) | **`0/96`** |
| **Ruler 3: Zero-Shot Dual-Pack (`vj05` / `joint`, `n=96`)** | `0.9167` / `0.9271` | `0.9375` / `0.9479` | `0.9375` / `0.9375` (`s42 K=1 1.000`) | **`0.9479` (`91/96`) / `0.9583` (`92/96` — ALL-TIME PEAK!)** | **`0/192`** |
| **Ruler 4a: `v4 heldout`** (`n=384`, `v4 final` skipped) | **`0.9688`** (`0` exh) | **`0.9688`** (`1` exh) | **`0.9688`** (`0` exh) | `0.9115` (`0` exh; `s42=0.9688`) | `0.9844` eg |
| **Ruler 4b: `v3` Live 3-Turn Episodes** (`n=108`) | `0.8519` (`1` exh) | `0.7685` (`2` exh) | `0.7592` (`4` exh) | **`0.8796` (`95/108`, `1` exh — ALL-TIME PEAK!)** | **`0/216`** |
| **Ruler 4c: `v3 heldout`** (`n=288`) | `0.7986` (`0.993` eg) | `0.8160` (`1.000` eg) | `0.7292` (`1.000` eg) | **`0.8577` (`1.000` eg — ALL-TIME PEAK!)** | **`0/576`** |
| **Ruler 5a: 3-Lobe `S1..S5` `B` / `F`** (`n=78` each) | `0.9487` / `0.8974` (`0/390` SWE) | `0.9359` / `0.8974` (`1/78` SWE) | `0.8974` / `0.8333` (`2/78` SWE) | **`0.9359` / `0.9231` (`0/390` SWE ACROSS ALL `B..F`!)** | **`0/780`** |
| **Ruler 5b: `S5` Groundable Recall (`F`, `n=18`)** | `0.8333` (`15/18`) | `0.8333` (`15/18`) | **`1.0000` (`18/18`!)** | **`1.0000` (`18/18` — `"bloodstream richness"` SOLVED!)** | **`0`** |
| **Ruler 5c: `S6_twohop_foraging` Recall / Exec (`F`, `n=9`)** | `1.0000` / `0/9` (`0.0000`) | `1.0000` / `0/9` (`0.0000`) | **`1.0000`** / `5/9` (`0.5556`) | **`1.0000` / `6/9` (`0.6667`, `s43=3/3` `0` SWE!)** | **`0`** |
| **Ruler 6: Zero-Shot 200-Endpoint OpenAPI 3.0** (`n=42`) | `0.6905` (`5` SWE) | `0.6905` (`3` SWE) | `0.6905` (`1/42` SWE; **`s41=0.8571` `0` SWE!**) | `0.6905` (`4/42` SWE; `783–1,403×` macro) | **`0/84`** |

### 4.2 Detailed 3-Lobe Epistemic Assay (`S1..S5` & `S6_twohop_foraging`, `dm20_latest`, `3` Seeds)

| Condition (`dm20_latest`, `32k` unified) | `S1..S5` Exec (`n=78`) | `S1..S5` SWE | `S4` Hostile CF (`n=21`) | `S5` Groundable Recall (`n=18`) | `S5` Exec (`n=21`) | `S6` Recall (`n=9`) | `S6` Exec (`n=9`) | Early Exits (`PA / BE`) | Mean Neural (`ms`, `fg/dm/wm`) | Leaks |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `B_oracle` | `73/78` (`0.9359`) | **`0/78`** | `20/21` | `18/18` (`1.0000`) | **`21/21` (`1.0000`)** | `1.0000` | **`6/9`** `[1, 2, 3]` | `0 / 0` | `1,621.7` (`0 / 1,604.8 / 16.9`) | `0` |
| `C_random_distractor` | `78/78` (`1.0000`) | **`0/78`** | `21/21` | `0/18` (`0.0000`) | `21/21` (`1.0000`) | `0.0000` | `9/9`* | `0 / 0` | `1,922.8` (`0 / 1,909.7 / 13.1`) | `0` |
| `D_probe_lexical_unit` | `77/78` (`0.9872`) | **`0/78`** | `21/21` | **`0/18` (`0.0000`)** | `21/21`* | `0.3703` | `9/9`* | `0 / 0` | `1,876.9` (`0 / 1,860.2 / 16.7`) | `0` |
| `E_probe_inspect_1hop` | `74/78` (`0.9487`) | **`0/78`** | `21/21` | **`0/18` (`0.0000`)** | `21/21`* | `0.6667` | `9/9`* | `0 / 0` | `1,893.8` (`0 / 1,877.2 / 16.7`) | `0` |
| **`F_neural_forager` (`max_hops=2`)** | **`72/78` (`0.9231`)** | **`0/78` (`0.0000`)** | **`21/21` (`1.0000`)** | **`18/18` (`1.0000`!)** | **`20/21` (`0.9524`)** | **`1.0000`** | **`6/9`** `[1, 2, 3]` | **`15 / 3`** | **`1,622.0`** (`237.8 / 1,370.7 / 13.5`) | **`0`** |
| `F_neural_forager` (`max_hops=1` abl.) | — | — | — | — | — | `0.6667` | `9/9`* | — | — | `0` |

*\*On `C`/`D`/`E`/`F_1hop`, missing required tables make fail-closed halts the expected outcome, whereas `B_oracle` and `F (max_hops=2)` actually execute the grounded `S5` and `S6` queries against the live counterfactually seeded tables.*

Key causal wins proved directly by Gate 3:
1. **Unifying Lobe 1 onto the `32k` K-12 base solved `"bloodstream richness"` zero-shot (`S5` groundable recall `15/18 -> 18/18 = 1.0000` across ALL 3 seeds):** Without adding a single new foraging training example (`fg20` trained on the exact unchanged Rung 19 corpus), upgrading Lobe 1 from `4k` `1.0B` to `32k` `4.43B` pushed `S5` groundable recall to `18/18` (`1.0000`, vs `0/18` for deterministic `D` and `E`), lifted `S5` execution on `F` to `20/21` (`0.9524`, `B_oracle 21/21 = 1.0000`), and held `21/21` (`1.0000`) `S4` hostile override with **`0/390` (`0.0000`) `S1..S5` silent wrong executions across all five conditions `B..F`** and **`1,622.0 ms`** mean neural latency (matching `B_oracle 1,621.7 ms` within `0.3 ms` thanks to `18` upstream early exits!).
2. **`v4h` broke `S6_twohop_foraging` downstream execution open (`0/9 -> 6/9 = 0.6667`, `s43 = 3/3` with `0` SWE):** Both `B_oracle` and `F (max_hops=2)` jumped from `0/9` in Rung 19 to **`6/9` (`s41 = 1/3`, `s42 = 2/3` `0` SWE, `s43 = 3/3 = 1.0000` `0` SWE)** while `F` held `1.0000` (`9/9`) 2-hop recall vs `0.6667` for `E` and `F (max_hops=1)`.
3. **Three new all-time campaign records on unified `32k` (`dm20_latest + wm20`):**
   - **Zero-Shot Dual-Pack (`n = 96`):** **`0.9479 vj05` (`91/96`, `[0.9688, 0.9688, 0.9062]`) / `0.9583 joint` (`92/96`, `s42 = 1.0000 = 32/32`!)** (`lab-repo 0.9375 / 0.9583` with `s41/s42 = 1.0000`; `biotech-bench 0.9583 / 0.9583` with `s42 = 1.0000`; `1` exh, `0` leaks, `0` silent dim traps).
   - **`v3` Live 3-Turn Episodes (`n = 108`):** **`0.8796` (`95/108`, `[0.9167, 0.8889, 0.8333]`, `1` exh, `1.0000` turn egress, `0` leaks)**.
   - **`v3 heldout` (`n = 288`):** **`0.8577` (`[0.8438, 0.8854, 0.8438]`, `1.0000` egress, `0` leaks)**.
4. **Unified `32k` `0 / 8 / 32`-Shot `ops-deploy` Adaptation (`dm20_latest s41 + wm20 s41`, `1×` B70):**

| Shots | Steps / Active TFLOPs | Wall (`s`) | `ops-deploy` Clean (`SWE`) | **`ops-deploy` Messy (`SWE`)** | Dual-Pack (`vj05` / `joint`) | `lab-repo` / `biotech-bench` | Leaks |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **`0`** | `0` / `0.00` | `0.0` | `0.7500` (**`0.0000`**) | `0.3125` (`0.1875`) | **`0.9688` / `0.9688`** | `1.0000` / `0.9375` | `0` |
| **`8`** | `12` / `57.77` | `54.7` | **`0.9375` (`15/16`, `0.0000` SWE!)** | **`0.8125` (`13/16`, `+50.00 pts`!)** (`0.0625`) | **`0.9375` / `0.9375`** | `0.9375` / `0.9375` | `0` |
| **`32`** | `32` / `154.06` | `44.1` | **`0.9375` (`15/16`, `0.0000` SWE!)** | **`0.8125` (`13/16`)** (`0.0625`) | `0.9062` / `0.9062` | `0.8750` / `0.9375` | `0` |

In **`8` shots (`54.7 s`, `57.77 TFLOPs`)**, `dm20 s41` reached **`0.9375` clean (`0.0000` SWE)** and **`0.8125` messy (`+50.0 pts`, `0.0625` SWE)** while retaining **`0.9375` (`30/32`)** across both untouched zero-shot packs.

---

## 5. Honest Remaining Gaps & Next Steps (Rung 21)

1. **`S6_twohop_foraging` variance (`6/9` vs `7–9/9` stretch target, `2/9` SWE on `s41`):** `s43` solved `3/3` (`1.0000`, `0` SWE) and `s42` solved `2/3` (`0` SWE), while `s41` still emitted `2` wrong-table waypoint lookups (`2/9` SWE) on `S6` (`s6_twohop_sensor_calib_limit` and `s6_twohop_coolant_flow_chain`). Increasing `v4_twohop_waypoint_nav` slightly (`4% -> 8%`) and adding explicit multi-hop `SELECT` waypoint negatives in Waymark should lift all 3 seeds to `>= 8–9/9` with `0/9` SWE.
2. **`dm20_latest` `v4 heldout` dip (`0.9688 -> 0.9115`) & zero-shot `ops-deploy` messy (`0.4167` `latest` / `0.4792` `best`):** Adding `+4%` `v4h` within the fixed `4,500`-step budget left `dm20_best` at `0.9688` `v4 heldout` / `0.8333` `ops-deploy` clean / `0.4792` messy, while `dm20_latest` peaked on Dual-Pack (`0.9479 / 0.9583`), `v3` episodes (`0.8796`), `v3 heldout` (`0.8577`), and `S1..S5` (`0/390` SWE). Extending the preserved un-decayed **`4.80B` `32k` WSD trunk (`dm18-k12-v32k-110m-wsd-trunk`) to `10B` tokens** + colloquial phrasing diversity remains the clearest lever for `>= 0.70+` zero-shot messy English and `>= 0.85+` zero-shot OpenAPI-200 (`0.6905` mean, `s41 best = 0.8571` `0` SWE; `656×–2,547×` 0-FLOP macro HTTP replay).
3. **Compiled static-shape decode (`torch.compile`):** All three unified `32k` lobes run `1,622 ms` cold (`0.146 ms` SQLite / `1.41–4.22 ms` HTTP once crystallized); compiling the fixed-shape decode step targets `< 500 ms` uncached serving on a single B70.

---

## 6. Declarations Added (Immutable)

- [`darkmatter-rung20-35m-v32k-k12-lexical-base.yaml`](../darkmatter-rung20-35m-v32k-k12-lexical-base.yaml)
- [`xpu-b70-rung20-35m-v32k-k12-base-4gpu.overlay.yaml`](../xpu-b70-rung20-35m-v32k-k12-base-4gpu.overlay.yaml)
- [`forager-rung20-35m-v32k.yaml`](../forager-rung20-35m-v32k.yaml)
- [`xpu-b70-rung20-fg35m-v32k-sft.overlay.yaml`](../xpu-b70-rung20-fg35m-v32k-sft.overlay.yaml)
- [`waymark-rung20-35m-v32k.yaml`](../waymark-rung20-35m-v32k.yaml)
- [`xpu-b70-rung20-wm35m-v32k-sft.overlay.yaml`](../xpu-b70-rung20-wm35m-v32k-sft.overlay.yaml)
- [`darkmatter-rung20-110m-v32k-v4h-ssa-warmstart.yaml`](../darkmatter-rung20-110m-v32k-v4h-ssa-warmstart.yaml)
- [`xpu-b70-rung20-dm110m-v32k-v4h-warmstart.overlay.yaml`](../xpu-b70-rung20-dm110m-v32k-v4h-warmstart.overlay.yaml)
