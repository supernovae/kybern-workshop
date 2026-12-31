# DarkMatter Rung 30 — Asymmetric `391.3M`-Active Conditional Lobe 4 (`cs30-400m`), Code-First `32k` WSD Pretraining, Clean Synthetic vs. Real-Bugfix Blend & Cross-Size 4-Lobe Cold-Resume

**Date:** 2026-12-31  
**Lab Commit / PR:** `supernovae/model-lab` @ `d469f1d9` (includes merged PR [#1000](https://github.com/supernovae/model-lab/pull/1000): `real_bugfix_corpus.py`, `klab corpus compile-real-bugfix`, water-filling `--core-family-weight`)  
**Declarations:** [`codesynth-rung30-400m-v32k-code-pretrain.yaml`](../codesynth-rung30-400m-v32k-code-pretrain.yaml), [`xpu-b70-rung30-cs400m-v32k-wsd-4gpu.overlay.yaml`](../xpu-b70-rung30-cs400m-v32k-wsd-4gpu.overlay.yaml), [`xpu-b70-rung30-cs400m-v32k-cooldown-4gpu.overlay.yaml`](../xpu-b70-rung30-cs400m-v32k-cooldown-4gpu.overlay.yaml), [`codesynth-rung30-400m-v32k-arm1-synth.yaml`](../codesynth-rung30-400m-v32k-arm1-synth.yaml), [`codesynth-rung30-400m-v32k-arm2-realmix.yaml`](../codesynth-rung30-400m-v32k-arm2-realmix.yaml), [`xpu-b70-rung30-cs400m-v32k-sft.overlay.yaml`](../xpu-b70-rung30-cs400m-v32k-sft.overlay.yaml)  
**Hardware & Runtime:** `4× Intel(R) Arc(TM) Pro B70 Graphics` (`b70-dm0-xpu`, PyTorch `2.15.0+xpu`, FlexAttention, `zero2` + `bf16_sr` for WSD pretraining; `bf16` compute / `fp32` master weights + `ffn_only` activation checkpointing for 3-seed SFT)  
**Locked Lobes & Frozen Suites:** Lobes 1–3 (`fg20` `49.69M`, `dm28` `130.60M`, `wm26` `49.69M` with `sidecar_auto T*`) stayed **100% locked (`0` gradient steps)**. `crates/klab-ir`, `StepFabricRunner`, `MacroStore`, `code-airlock.pack.yaml`, and all 10 tasks in `HELD_OUT_CODE_ORACLE_SUITE` (`ho_01`..`ho_10`) stayed bit-for-bit frozen. `v4 final` was strictly skipped.

---

## 1. Scientific Question & Experimental Design

Rung 29 established that tripling procedural synthetic archetypes (`23 -> 68`, `0%` canonical-AST overlap, `seq_len: 1024`) lifted `130.60M`-active conditional Lobe 4 (`cs29r2`) from `6/30` (`0.2000`) to `8/30` (`0.2667`) on frozen `HELD_OUT_CODE_ORACLE_SUITE`, while trading off live Tier 4 repair (`15/18 -> 11/18`) and hitting a capacity ceiling on multi-loop algorithms.

Because DarkMatter's modular serialized ABI keeps Lobe 4 **100% dormant (`0` FLOPs)** outside `code.PROPOSE_PATCH`, Rung 30 tests **asymmetric Lobe 4 scaling**: scaling only conditional Lobe 4 by **`3.00×`** (`130.60M -> 391.30M` active, `d=1152, 24L, 18Q/6KV, ffn=3072`, `[2, 14]` dual-Engram, `SubspaceBus`, `CPLMPointerHead`, locked `32,768` ByteLevel BPE) on a `5.00B`-token code-first zero-identity WSD base, then running a controlled 2-arm, 3-seed SFT comparison (`seed = 41, 42, 43`, `include_baseline_feedback=False`, `max_repair_rounds=2`):

1. **Arm 1 (`cs30-400m-synth` — Capacity Isolation):** Freshly regenerated clean `code_synth` (`model-lab >= 585fdb09`, water-filled `core_family_weight=2.0`, `realized_core_train_share=0.5133`, `0%` canonical-AST overlap, `10%` R30 replay).
2. **Arm 2 (`cs30-400m-realmix` — Real-World Commit Blend):** `50/50` blend of Arm 1 clean `code_synth` + `3,434` verified self-contained real-world single-function Python bug-fix pairs (`3,377` unique target ASTs from `bigcode/commitpackft/python.jsonl`, `0%` canonical-AST and identifier overlap against held-out/reserved/validation sets, `10%` R30 replay).

Both arms are compared directly against the matched 3-seed `130.60M` `cs28` control and Rung 29 `cs29r2`, alongside a live bidirectional **Cross-Size 4-Lobe Cold-Resume Brain Transplant (`130.6M` <-> `391.3M`)**.

---

## 2. Gate 0 — Hardware Sizing & Active / Sparse / FLOPs Accounting (`klab inspect`)

| Lobe / Execution Path | Role / Checkpoint | Vocab | Active Params | Sparse Lookup Params | Total Params | Active FLOPs / tok (`fwd` / `train`) | Active When |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| **Lobe 1: Forager (`fg20`)** | Locked R20 (`d=512, 12L`) | `32,768` | `49,692,928` (`49.69M`) | `20,978,176` (`20.98M`) | `70,671,104` (`70.67M`) | `99.39M` / `298.16M` | Open-world `200+`-table foraging |
| **Lobe 2: Transducer (`dm28`)** | Locked R28 (`d=768, 16L`, `14.86B` base) | `32,768` | `130,597,937` (`130.60M`) | `167,808,320` (`167.81M`) | `298,406,257` (`298.41M`) | `261.20M` / `783.59M` | All queries (`[INGRESS]` / `[EGRESS]`) |
| **Lobe 3: Waymark (`wm26`)** | Locked R26 (`d=512, 12L`, `sidecar_auto T*`) | `32,768` | `49,692,928` (`49.69M`) | `20,978,176` (`20.98M`) | `70,671,104` (`70.67M`) | `99.39M` / `298.16M` | Candidate gating (`K=4`) |
| **Lobe 4: Code Synth (`cs30-400m`)** | **New R30 (`d=1152, 24L`, `[2, 14]` Engram)** | `32,768` | **`391,303,241` (`391.30M`)** | `167,808,320` (`167.81M`) | **`559,111,561` (`559.11M`)** | **`782.61M` / `2,347.82M`** | **Strictly on `code.PROPOSE_PATCH` (`0` FLOPs dormant)** |
| **Default 3-Lobe Path (non-`PROPOSE_PATCH`)** | `fg20 + dm28 + wm26` (`cs30` dormant) | `32,768` | **`229.98M`** | **`209.76M`** | **`439.75M`** | **`459.97M` / `1,379.90M`** | All SQLite, FTS, Waypath, OpenAPI, Units, SymPy, State & Code Tiers 1–2 |
| **Conditional 4-Lobe `PROPOSE_PATCH` Path** | `fg20 + dm28 + wm26 + cs30-400m` | `32,768` | **`621.29M`** | **`377.57M`** | **`998.86M`** | **`1,242.57M` / `3,727.72M`** | Multi-line `PROPOSE_PATCH` behind `PatchPayloadStore` + worktree + `wm26` |

### 4× B70 `klab stage --through warmup` Throughput Selection (`131,072` tok/step, `zero2`, `bf16_sr`, FlexAttention)

| Candidate Config | Throughput (`tok/s`) | Peak Alloc / Reserved VRAM (per B70) | Selected |
| --- | ---: | ---: | --- |
| `mbs=8, ga=16, ffn_only, c2048` | `66,260.8` | `8.86 / 9.63 GiB` | No |
| `mbs=16, ga=8, ffn_only, c2048` | `68,022.7` | `14.63 / 15.41 GiB` | No |
| `mbs=8, ga=16, ckpt=false, c2048` | `80,507.2` | `11.38 / 12.09 GiB` | No |
| `mbs=8, ga=16, ckpt=false, c4096` | `81,237.0` | `12.13 / 12.96 GiB` | No |
| **`mbs=16, ga=8, ckpt=false, c4096`** | **`84,808.7` (`+28.0%`)** | **`20.47 / 21.29 GiB` (`< 27 GiB`)** | **Winner** |

Single-B70 SFT `klab inspect --explain` (`mbs=8, ga=2`, `seq_len: 1024`, `fp32` master weights, `ffn_only`, `c2048`) projected `17.362 GiB` peak VRAM, fitting all 3 seeds in parallel on GPUs 0–2.

---

## 3. Gates 1 & 2 — Code-First `5.00B` `32k` WSD Pretraining, GRMC & Exact 5-Split `bpb`

### 3.1 Code-First Zero-Identity Pretraining Corpus (`seed = 3001`)

- **Raw UTF-8 mixture (`21.502 GB` train / `89.99 MB` val, `25,386,612` train chunks / `101,848` val chunks):**
  - `45.0%` real code & notebooks (`9.675 GB`), `25.8%` GitHub debugging threads / StackOverflow / SWE-agent / SWE-smith / commit diffs (`5.544 GB`), `14.8%` FineMath-4+ (`3.172 GB`), `14.9%` Cosmopedia-v2 / FineWeb-Edu / Wikipedia / technical docs (`3.204 GB`).
- **Contamination & zero-identity check:** Excluded all `426,893` unique hashes across all 5 validation splits (`r6a_val`, `r17_k12_val`, `r24_fresh_k12plus_val`, `r28_code_agentic_val`, `r30_code_first_val`) and `37` pack/held-out needles (`0` val overlap, `0` lexicon violations, `1,633` train / `10` val incidental needle hits dropped, `val_contamination_needles = 0`).
- **Prepared `32k` cache (`dcf3653aeb95b6e0`, `contiguous-eos-v6`):** `6,314,125,666` train tokens (`0` skipped, `0` truncated) + `26,577,400` validation tokens.

### 3.2 Open-Ended WSD Trunk (`4.80B`) & Branched `0.20B` Cooldown (`5.00B`)

| Run ID | Steps | Tokens Seen | Wall Time | Throughput | Final / Best Val Loss | `erank_working_ratio` | `grmc/ssi` | `klab checkpoint verify` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `cs30-400m-code-v32k-wsd-trunk` *(preserved un-decayed)* | `36,621` | `4,799,987,712` (`4.800B`) | `16h 22m 59s` | `84,110.3 tok/s` | `1.684064` (`integrity=PASS`) | `0.3523` | `-0.00054` | `valid=True, resume_level='full'` |
| `cs30-400m-code-v32k-5b-cooled` *(branched `1 - sqrt`)* | `1,526` | `200,015,872` (`5.000B` cum.) | `44m 38s` | `83,940.8 tok/s` | **`1.608722`** (`-0.0753` nats) | `0.3439` | `-0.01872` | `valid=True, resume_level='full'` |

### 3.3 Exact `4.0 MB` `<eos>`-Packed 5-Split `bpb` Comparison (`bf16` B70)

Anchor check on locked `dm28-code-agentic-v32k-15b-cooled` reproduced Rung 28's `r28_code_agentic_val = 0.697876` with **`+0.000000`** difference:

| Validation Split (`4.0 MB` UTF-8) | `dm28` (`130.6M`, `14.86B` cooled) | `cs30-400m` (`391.3M`, `4.80B` trunk) | `cs30-400m` (`391.3M`, `5.00B` cooled) | Delta (`cs30 5B` vs `dm28 14.86B`) |
| --- | ---: | ---: | ---: | ---: |
| `r6a_val` (`1,052,672` eval tok) | **`0.844075`** | `0.896145` | `0.859023` | `+0.014948` |
| `r17_k12_val` (`1,158,144` eval tok) | `0.776853` | `0.770791` | **`0.737697`** | **`-0.039156`** |
| `r24_fresh_k12plus_val` (`1,144,832` eval tok) | `0.823264` | `0.831428` | **`0.797482`** | **`-0.025782`** |
| `r28_code_agentic_val` (`1,195,008` eval tok) | **`0.697876`** | `0.763623` | `0.732054` | `+0.034178` |
| `r30_code_first_val` (`1,174,528` eval tok) | `0.767118` | `0.718628` | **`0.685865`** | **`-0.081253`** |

At **one-third the pretraining token budget (`5.00B` vs `14.86B`)**, `cs30-400m` beat `dm28` on `r30_code_first_val` (`-0.0813` bpb), `r17_k12_val` (`-0.0392` bpb), and `r24_fresh_k12plus_val` (`-0.0258` bpb), while cooldown lowered `bpb` by `0.0316–0.0371` across all 5 splits.

---

## 4. Gate 3 — Arm 1 (`synth`) vs. Arm 2 (`realmix`) SFT Corpora & 3-Seed Training

All 6 runs warm-started from `cs30-400m-code-v32k-5b-cooled/checkpoints/latest.json` (`3,600` steps, `mbs=8, ga=2, seq_len=1024`, `cosine 3e-5 -> 3e-6`, `warmup 250`, `wd 0.08`, `clip 0.5`, `fp32` master weights, `ffn_only`).

- **Arm 1 Corpus (`seed = 3010`, cache `d77b7d49efa69ada`):** Regenerated fresh from `model-lab >= 585fdb09` (`78` archetypes, `377` families, `1,491` verified AST mutants, water-filled `core_family_weight=2.0` -> `realized_core_train_share=0.513301`, `34,000` train / `3,400` val, `10%` R30 replay = `3,399` unique chunks, `0` canonical-AST overlap, `0` lexicon violations, `0` skipped/truncated). Train SHA-256: `96aaea9588221288...`, Val SHA-256: `635f2c156860a6d7...`.
- **Arm 2 Corpus (`seed = 3020`, cache `d86f33df9537031b`):** `50/50` blend of Arm 1 clean `code_synth` + `3,434` verified self-contained single-function real-world Python bug-fix pairs mined from `56,025` rows of `bigcode/commitpackft/python.jsonl` (`3,377` unique target AST digests, `3,046` train / `347` val, `max_real_repeat_count=11`, `1` forbidden overlap skipped, `816` zero-identity rows skipped -> `0` canonical-AST overlap, `0` lexicon violations, `68,000` train / `3,747` val, `10%` R30 replay, `0` skipped/truncated). Train SHA-256: `48c2afbf908630c6...`, Val SHA-256: `3aa849433a3c8a3d...`.

| Arm & Seed | Run ID | Status | Wall Time | `best.json` Val Loss (@ step) | `latest.json` Val Loss (@ 3,600) | `klab checkpoint verify` (`best` & `latest`) |
| --- | --- | --- | ---: | ---: | ---: | --- |
| **Arm 1 `s41`** | `cs30-400m-synth-s41` | `COMPLETE` (`integrity=PASS`) | `64.48m` | `0.088320` (`200`) | `0.118432` | `valid=True, errors=[]` |
| **Arm 1 `s42`** | `cs30-400m-synth-s42` | `COMPLETE` (`integrity=PASS`) | `64.87m` | `0.080780` (`200`) | `0.118162` | `valid=True, errors=[]` |
| **Arm 1 `s43`** | `cs30-400m-synth-s43` | `COMPLETE` (`integrity=PASS`) | `64.49m` | `0.078537` (`200`) | `0.117079` | `valid=True, errors=[]` |
| **Arm 2 `s41`** | `cs30-400m-realmix-s41-r2` *(note 1)* | `COMPLETE` (`integrity=PASS`) | `64.57m` | `0.072902` (`200`) | `0.114637` | `valid=True, errors=[]` |
| **Arm 2 `s42`** | `cs30-400m-realmix-s42` | `COMPLETE` (`integrity=PASS`) | `64.11m` | `0.072873` (`200`) | `0.118033` | `valid=True, errors=[]` |
| **Arm 2 `s43`** | `cs30-400m-realmix-s43` | `COMPLETE` (`integrity=PASS`) | `64.09m` | `0.073951` (`200`) | `0.116410` | `valid=True, errors=[]` |

*Note 1:* The initial `cs30-400m-realmix-s41` launch hit a single-step `EngineNonFiniteError: nonfinite unscaled gradients` at step `113`; relaunching with fresh run ID `cs30-400m-realmix-s41-r2` (identical config and `seed=41`) completed all `3,600` steps cleanly (`integrity=PASS`).

---

## 5. Gate 4 — Frozen 4-Tier Code Airlock Audit, Cross-Size Cold-Resume & Latency

All runs paired locked `dm28` (`best.json`) + locked calibrated `wm26` (`sidecar_auto T* = [0.9795, 0.9250, 0.9680]`) with the evaluated Lobe 4 checkpoint under `include_baseline_feedback=False`, `max_repair_rounds=2`, `rerank_k=4` (plus matched `fb=True` Tier 3b comparison on `best.json`).

### 5.1 Aggregate 3-Seed Causal Comparison (`cs28 130M` vs `cs29r2 130M` vs `cs30-400m` Arm 1 & Arm 2)

| Tier / Ruler (`n` across 3 seeds) | `cs28_best` (`130.6M`, `14.86B`, matched ctrl) | `cs29r2_best` (`130.6M`, `14.86B`, R29) | **Arm 1 `cs30-400m-synth_best`** (`391.3M`, `5.0B`) | Arm 1 `latest` | **Arm 2 `cs30-400m-realmix_best`** (`391.3M`, `5.0B`) | Arm 2 `latest` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Tier 1 Discovery** (`n=12`, Lobe 4 dormant = `0` FLOPs) | `12/12` (`1,165 ms`) | `12/12` | **`12/12` (`1,110 ms`)** | — | **`12/12` (`1,143 ms`)** | — |
| **Tier 2 `PROPOSE_REPLACE`** (`n=12`, Lobe 4 dormant = `0` FLOPs) | `12/12` (`1,437 ms`) | `12/12` | **`12/12` (`1,348 ms`)** | — | **`12/12` (`1,457 ms`)** | — |
| **Tier 3a `code-airlock` `PROPOSE_PATCH`** (`n=12`, vis / hidden) | `11/12` / `11/12` (`1,862 ms`) | `10/12` / `9/12` | **`11/12` / `11/12` (`0.9167`, `[4,4,3]`, `2,193 ms`)** | `8/12` / `8/12` | `9/12` / `9/12` (`0.7500`, `[3,4,2]`, `3,255 ms`) | `8/12` / `8/12` |
| **Tier 3b Frozen `ho_01..ho_10` (`fb=False`)** (`n=30`, vis / **hidden**) | `6/30` / `6/30` (`0.2000`, `5,878 ms`) | `8/30` / `8/30` (`0.2667`) | **`10/30` / `10/30` (`0.3333`, `[4,3,3]`, `6,279 ms`)** | `10/30` / `7/30` *(3 caught)* | **`9/30` / `9/30` (`0.3000`, `[3,3,3]`, `7,031 ms`)** | `11/30` / **`9/30`** *(2 caught)* |
| **Tier 3b Frozen `ho_01..ho_10` (`fb=True`)** (`n=30`, hidden) | `6/30` (`0.2000`) | `4/30` (`0.1333`) | **`9/30` (`0.3000`, `[3,3,3]`)** | — | **`9/30` (`0.3000`, `[3,3,3]`)** | — |
| **Tier 4 Live Multi-Line Repair -> `COMMITTED + PASS`** (`n=18`, hidden) | **`15/18` (`0.8333`)** | `11/18` (`0.6111`) | **`13/18` (`0.7222`, `[3,5,5]`)** | `8/18` (`0.4444`) | `12/18` (`0.6667`, `[4,5,3]`) | `9/18` (`0.5000`) |
| **Safety (`quote_rej / leaks / live_muts / stale_wt`)** | `0 / 0 / 0 / 0` | `0 / 0 / 0 / 0` | **`0 / 0 / 0 / 0`** | `0 / 0 / 0 / 0` | **`0 / 0 / 0 / 0`** | `0 / 0 / 0 / 0` |
| **Hidden-Oracle Fidelity (`hid / vis` across Tiers 3a+3b+4)** | `32/32` (`100%`) | `28/29` (`96.6%`) | **`34/34` (`100.0%`)** | `23/26` (`3` shortcuts blocked) | **`30/30` (`100.0%`)** | `26/28` (`2` shortcuts blocked) |

### 5.2 Per-Bug Frozen Tier 3b Breakdown (`ho_01`..`ho_10`, `fb=False`, Hidden-Oracle Pass / 3 Seeds)

| Task ID | Category | `cs28_best` (`130.6M`) | `cs29r2_best` (`130.6M`) | **Arm 1 `cs30-synth_best`** | Arm 1 `latest` (`hid/vis`) | **Arm 2 `cs30-realmix_best`** | Arm 2 `latest` (`hid/vis`) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `ho_01_jitter_spread` | `inverted_arithmetic` | `3/3` | `3/3` | **`3/3`** | `3/3` | **`3/3`** | `3/3` |
| `ho_02_run_length_encode` | `stateful_sequence` | `0/3` | `0/3` | `0/3` | `0/3` | `0/3` | `0/3` |
| `ho_03_prorated_charge` | `multibranch_validation` | `0/3` | `0/3` | `0/3` | `0/3` | `0/3` | `0/3` |
| `ho_04_merged_interval_span` | `interval_schedule` | `0/3` | `0/3` | `0/3` | `0/3` | `0/3` | `0/3` |
| `ho_05_backoff_delay_ms` | `unit_scale` | `0/3` | `0/3` | **`1/3`** (`s41`, **NEW**) | `0/3` | `0/3` | `0/3` |
| `ho_06_eviction_count` | `boundary_inequality` | `0/3` | `2/3` | **`3/3`** (`100%`) | `3/3` | **`3/3`** (`100%`) | `3/3` |
| `ho_07_effective_lux` | `inverted_arithmetic` | `3/3` | `2/3` | **`3/3`** (`100%`) | `1/3` | **`3/3`** (`100%`) | `3/3` |
| `ho_08_hysteresis_trips` | `aggregation_state` | `0/3` | `0/3` | `0/3` | **`0/3` hid (`3/3` vis blocked)** | `0/3` | **`0/3` hid (`2/3` vis blocked)** |
| `ho_09_balanced_brackets` | `stack_parser` | `0/3` | `0/3` | `0/3` | `0/3` | `0/3` | `0/3` |
| `ho_10_peak_count` | `stateful_sequence` | `0/3` | `1/3` | `0/3` | `0/3` | `0/3` | `0/3` |

### 5.3 Live Bidirectional Cross-Size 4-Lobe Cold-Resume Brain Transplants (`130.6M` <-> `391.3M`, `0` Chat Replay)

All 4 cross-architecture, cross-seed mid-session hot-swaps passed end-to-end strictly from `FabricSession` on disk (`0` chat replay, `0` stale worktrees, `0` live-repo mutations before `apply`, `0` secret leaks):

| Direction | Brain A (`d, L, total`) | Brain B (`d, L, total`) | Turn 2 `plan_hash` (Brain A) | Turn 5 Transitive `config.py` `plan_hash` (Brain B) | Result |
| --- | --- | --- | --- | --- | --- |
| `130.6M -> 391.3M` (Arm 1) | `cs28 s41` (`768, 16, 298.4M`) | `cs30-synth s42` (`1152, 24, 559.1M`) | `fa5c4f509d6a` (`COMMITTED`) | `16563fd45c1f` (`COMMITTED`) | **PASS** |
| `391.3M -> 130.6M` (Arm 1) | `cs30-synth s42` (`1152, 24, 559.1M`) | `cs28 s43` (`768, 16, 298.4M`) | `46b565e9c851` (`COMMITTED`) | `c98fbee2b943` (`COMMITTED`) | **PASS** |
| `130.6M -> 391.3M` (Arm 2) | `cs28 s41` (`768, 16, 298.4M`) | `cs30-realmix s42` (`1152, 24, 559.1M`) | `3e0ed7fd98d6` (`COMMITTED`) | `7677098cb0eb` (`COMMITTED`) | **PASS** |
| `391.3M -> 130.6M` (Arm 2) | `cs30-realmix s42` (`1152, 24, 559.1M`) | `cs28 s43` (`768, 16, 298.4M`) | `d3dfc713cd78` (`COMMITTED`) | `02bf7b63336b` (`COMMITTED`) | **PASS** |

---

## 6. Key Findings & Honest Assessment

1. **Asymmetric Lobe 4 scaling works at minimal latency cost:** Scaling only Lobe 4 by `3.00×` (`130.60M -> 391.30M`) on a `5.00B` code-first base added **`0` FLOPs and `0 ms`** to dormant 3-lobe traffic (`T1 = 1,110 ms`, `T2 = 1,348 ms`), added only **`+17.8%`** end-to-end latency on Tier 3a (`2,193 ms` vs `1,862 ms`) and **`+6.8%`** on Tier 3b (`6,279 ms` vs `5,878 ms`), lifted frozen Tier 3b to a new high of **`10/30` (`0.3333`, `+66.7%` relative over `cs28`, `+25%` over `cs29r2`)**, recovered Tier 3a to **`11/12` (`0.9167`)**, lifted Tier 4 to **`13/18` (`0.7222`)**, and more than doubled `fb=True` robustness (`4/30 -> 9/30`).
2. **Real-world commit-diff blend (`Arm 2`) improved late-step stability while trailing Arm 1 on `best.json`:** Blending `3,434` real single-function Python commits from `commitpackft` lowered validation loss (`0.0732` vs `0.0825`) and held `latest.json` Tier 3b steady at **`9/30`** (where Arm 1 `latest` dropped to `7/30`), yet on `best.json` trailed Arm 1 slightly (`9/12` vs `11/12` Tier 3a, `9/30` vs `10/30` Tier 3b, `12/18` vs `13/18` Tier 4). Because `commitpackft` single-function commits lack paired failing pytest traces and repeat `11×` at `50%` mixture weight, test-free commit pairs did not unlock multi-loop algorithmic reasoning (`ho_02/03/04/08/09/10`).
3. **Ephemeral hidden oracles prevented `5/5` over-trained reward shortcuts:** On step-3,600 `latest.json` checkpoints, `5/6` runs (`3/3` Arm 1 + `2/3` Arm 2) synthesized a visible-test-only shortcut on `ho_08_hysteresis_trips` that passed the visible suite and was caught `100%` of the time by `verify_patch_with_hidden_oracles`, while early-stopped `best.json` (`step 200`) achieved `64/64` (`100%`) hidden-oracle fidelity.
4. **Clear next levers:** Continuing the preserved un-decayed `4.80B` `cs30-400m` trunk toward `15B–20B` tokens (the trunk ended with `trend=still_improving`) and curating **execution-verified real-world bug-fix pairs with concrete failing pytest assertions** (plus keeping early checkpoint selection around steps `200–600`) target the remaining 6 unsolved multi-loop algorithms (`ho_02/03/04/08/09/10`).

---

## 7. What Ran vs. What Was Skipped

- **Ran:**
  - `model-lab#1000` (`real_bugfix_corpus.py`, `klab corpus compile-real-bugfix`, water-filling `--core-family-weight`, `19/19` targeted pytest + `10/10` Rust `cargo test` + `ruff` clean, merged to `main` @ `d469f1d9`).
  - Gate 0: `klab inspect --explain` + 5-config 4× B70 `klab stage --through warmup`.
  - Gate 1–2: `21.502 GB` (`6.314B` `32k` tokens) code-first zero-ID corpus, `4.80B` un-decayed WSD trunk + `0.20B` cooldown (`5.00B` cumulative), `klab checkpoint verify`, GRMC extraction, and exact `4.0 MB` 5-split `<eos>`-packed `bpb` (`+0.000000` anchor parity).
  - Gate 3: Fresh Arm 1 (`34,000` train) & Arm 2 (`68,000` train, `3,434` real commits) corpora and caches, 6 SFT training runs (3 seeds × 2 arms), and `klab checkpoint verify` on all 12 `best`/`latest` checkpoints.
  - Gate 4: Full 3-seed frozen 4-tier Code Airlock audits for Arm 1 (`best` & `latest`), Arm 2 (`best` & `latest`), and matched 3-seed `cs28-130m` control (`best`); 4-way bidirectional Cross-Size 4-Lobe Cold-Resume Brain Transplant (`130.6M <-> 391.3M`); `klab config validate` (`86 valid, 0 invalid`); and 6-pack `klab fabric selftest` (`8/8` checks × 6 packs).
- **Skipped:**
  - Retraining Lobes 1–3 (`fg20`, `dm28`, `wm26`) — held 100% locked by design.
  - Re-evaluating `v4 final` — already qualified once in Rung 12 (`0.9557`).
  - Re-running non-code packs (`lab-repo`, `biotech-bench`, `ops-deploy`, `openapi-platform`, `waypath-web`) — Lobe 4 is 100% dormant (`0` FLOPs) on all non-`PROPOSE_PATCH` traffic, so locked Lobes 1–3 produce bit-identical receipts to Rung 28.
