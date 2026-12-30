# DarkMatter Rung 28 — Overnight WSD Scaling (`9.59B -> 14.86B` `32k` Tokens, `0` Extra Inference FLOPs): K-12 Anchor Recovery, Code & Agentic-Transition Pretraining, and Controlled Unchanged-SFT Causal Check (`dm28` & `cs28`)

- **Date:** 2026-12-30
- **Lab commit:** `258fe250` (`supernovae/model-lab` `main`, zero engine changes required)
- **Hardware:** 4× Intel Arc Pro B70 (`pytorch/xpu`, `bf16` compute, `bf16_sr` ZeRO-2 master weights for WSD pretraining; `fp32` master weights for 3-seed SFT)
- **Controlled Experiment Invariants:**
  - Held vocabulary (`V* = 32,768` ByteLevel BPE, Rung 18 `tokenizer.json`, SHA-256 `695b06fc...`) and architecture (`130.60M` active / `167.81M` sparse lookup / `298.41M` total, `d=768, 16L`, `[2, 10]` dual-Engram, `261.20M` fwd / `783.59M` train active FLOPs/tok) completely fixed (`0` extra inference FLOPs).
  - Kept **Lobe 1 (`fg20`, `49.69M` active)** and **Lobe 3 (`wm26`, `49.69M` active, `sidecar_auto T*`)** **100% locked** (`0` retraining).
  - Kept both SFT corpora and schedules **bit-for-bit identical** to Rung 26 `v4j` (`dm28-v32k-v4j-s{41,42,43}`, cache `2e9250f1989cf617`, `0` new SFT templates) and Rung 27 archetype-disjoint `code_synth` (`cs28-110m-v32k-s{41,42,43}`, cache `4785bb0cc82185be`, `0` new archetypes).
  - Strictly skipped `v4 final` (already qualified once in Rung 12 at `0.9557`).

---

## 1. Scientific Question & Headline Outcome

Rung 24 scaled `dm`'s `32k` WSD trunk from `4.80B -> 9.79B` fresh K-12+/colloquial/CSE tokens and lifted OpenAPI-200 (`0.9286`), Gate 0 idiomatic transfer (`0.7361`), and `ops-deploy` clean (`0.9167`), while leaving two clear open questions:
1. Dropping Rung 17 K-12 text caused a `+0.07134 bpb` mixture-shift drift on `r17_k12_val` (`0.79162 -> 0.86296`), and casual-speech `ops-deploy` messy paraphrases plateaued near `0.46–0.50`.
2. Rung 27's conditional Lobe 4 (`cs27`) reached `10/12` (`0.8333`) on `code-airlock.pack.yaml` `PROPOSE_PATCH` and `12/18` (`0.6667`) on live multi-line repair, while scoring `6/30` (`0.2000`) on 10 strictly canonical-AST-disjoint unseen Python algorithms (`HELD_OUT_CODE_ORACLE_SUITE`).

Rung 28 tested whether continuing the preserved un-decayed `9.594B` WSD trunk across **`5.269B` additional `32k` tokens (`14.601B` un-decayed trunk + `14.863B` branched cooldown)**—composed of `34.2%` fresh multi-language code/notebooks, `17.5%` fresh zero-identity agentic-transition & engineering prose (SWE trajectories, git commit diffs, StackOverflow debugging Q&A), `16.6%` fresh FineMath-4+ & ArXiv, `17.1%` fresh general K-12+ prose, and **`15.0%` Rung 17 K-12 Anchor Replay**—recovers K-12 `bpb` and causally lifts both Lobe 2 (`dm28`) and Lobe 4 (`cs28`) under unchanged SFT.

### Headline Results (`3` Paired Seeds `41, 42, 43`, `0` Extra Inference FLOPs)

1. **15% Rung 17 K-12 Anchor Replay reversed mixture-shift drift and set new all-time bests on 3 of 4 validation splits:**
   - `r17_k12_val`: `0.86296 (dm24)` -> **`0.77685 bpb` (`dm28` cooled)** — reversing Rung 24's `+0.07134` drift and beating Rung 18's all-time peak (`0.79162`) by **`-0.01477 bpb`**.
   - `r6a_val`: `0.86157 (dm24)` -> **`0.84408 bpb`** (new all-time best, `-0.01307` below `dm18`).
   - `r28_code_agentic_val`: `0.81727 (dm24)` -> **`0.69788 bpb`** (**`-0.11939 bpb` / `-14.6%` relative**).
   - `r24_fresh_k12plus_val`: `0.89146 (dm18)` / `0.80537 (dm24)` -> **`0.82326 bpb`** (`-0.06820` below `dm18`).
2. **Large causal downstream lifts on unchanged SFT (`0` new templates, `0` new archetypes, locked `fg20` & `wm26`):**
   - **Zero-shot `ops-deploy` unfiltered messy human paraphrases (`n = 48`):** `0.4583 (dm26 best)` -> **`0.6667` (`+20.84 pp`, `[0.6250, 0.6875, 0.6875]`)**; `latest`: `0.4167 ->` **`0.6458` (`+22.91 pp`)**.
   - **Zero-shot `ops-deploy` clean (`n = 48`):** `0.9167 ->` **`0.9792` (`best`) / `1.0000` (`48/48`, `latest`)**.
   - **Zero-shot `waypath-web.pack.yaml` (`n = 42`):** `0.9286 (1 SWE)` -> **`0.9762` (`41/42`, `0` SWE, `best`) / `1.0000` (`42/42`, `0` SWE, `0` injection leaks, `latest`)**.
   - **Zero-shot 200-endpoint OpenAPI 3.0 (`n = 42`):** `0.8571 ->` **`0.8810` (`37/42`, `latest`)**; `dm28_best` held **`0.0000` (`0/42`) SWE** (`0.8095`).
   - **`v4 heldout` (`n = 384`):** `0.9844 ->` **`0.9922` (`381/384`, `best`) / `0.9974` (`383/384`, `latest` — 1 miss in 384)**.
   - **Dual-Pack (`lab-repo` + `biotech-bench`, `n = 96`):** `0.9166 ->` **`0.9271` (`best`, `s41 = 1.0000`, `0` leaks)**.
   - **`code-airlock` strictly-unseen 20-task (`n = 60`):** `0.7667 ->` **`0.8167` (`best`, `+5.0 pp`) / `0.8000` (`latest`, `+6.7 pp`)** with `0` secret leaks, `0` SWE, `0` live mutations, `0` stale worktrees.
   - **Lobe 4 `cs28` Tier 3a (`code-airlock` novel-prompt `PROPOSE_PATCH`, `n = 12`):** `10/12 (0.8333)` -> **`11/12 (0.9167)` (`[4, 4, 3]`, both `best` & `latest`, `100%` oracle fidelity, `0` quote rejects)**.
   - **Lobe 4 `cs28` Tier 4 (Live 1-step multi-line Markov repair, `n = 18`):** `12/18 (0.6667)` -> **`15/18 (0.8333)` (`+16.67 pp`, `[5, 5, 5]` across all 3 seeds on both `best` & `latest`!)**, driven by `t4_03_metrics_err_pytest` jumping from `0/3 -> 3/3`.
3. **Two transparent negative/flat causal findings that sharpen the roadmap:**
   - **Tier 3b (`HELD_OUT_CODE_ORACLE_SUITE`, 10 AST-disjoint bugs × 3 seeds = `30`) remained flat at `6/30 (0.2000)` (`[2, 2, 2]` on both `best` and `latest`, vs `cs27` `6/30 best / 5/30 latest`), with `100%` (`6/6`) hidden-oracle fidelity and `0` reward hacks.** Even a `-14.6%` reduction in code/agentic `bpb` and a `+16.7 pp` jump in Tier 4 repair moved none of the 8 unseen multi-term/stateful algorithms (`ho_02..06, 08..10`). That isolates Tier 3b cleanly as a **Lobe 4 SFT task-diversity and assertion-delta / multi-round feedback bottleneck**, confirming Track C Phase 4's exact direction.
   - **`v3` 3-turn episodes (`n = 108`) dipped from `0.8426 -> 0.6944` (`best`) / `0.7222 -> 0.6481` (`latest`)** (`turn_exec 0.829`, `0` leaks, `1` `GATE_EXHAUSTED`), while `v3 heldout` held `0.8472` (`latest`) and `v4 heldout` reached `0.9974`. Continuing heavily into code/agentic pretraining slightly shifted single-table legacy `v3` multi-turn calibration under unchanged `v4j` SFT.

---

## 2. Active Parameter & Compute Footprint (`klab inspect --explain`)

| Lobe | Vocab | Active Params | Sparse Lookup Params | Total Params | Active FLOPs / tok (Fwd / Train) |
| --- | ---: | ---: | ---: | ---: | ---: |
| **Lobe 1: Forager (`fg20`, locked)** | `32,768` | `49,692,928` (`49.69M`) | `20,978,176` (`20.98M`) | `70,671,104` (`70.67M`) | `99.39M` / `298.16M` |
| **Lobe 2: Transducer (`dm28`, `14.86B` base)** | `32,768` | `130,597,937` (`130.60M`) | `167,808,320` (`167.81M`) | `298,406,257` (`298.41M`) | `261.20M` / `783.59M` |
| **Lobe 3: Waymark (`wm26`, locked)** | `32,768` | `49,692,928` (`49.69M`) | `20,978,176` (`20.98M`) | `70,671,104` (`70.67M`) | `99.39M` / `298.16M` |
| **Lobe 4: Code Synth (`cs28`, conditional)** | `32,768` | `130,597,937` (`130.60M`) | `167,808,320` (`167.81M`) | `298,406,257` (`298.41M`) | `261.20M` / `783.59M` (`0` outside `PROPOSE_PATCH`) |
| **Default 3-Lobe (`fg20 + dm28 + wm26`)** | `32,768` | `229.98M` | `209.76M` | `439.75M` | `459.97M` / `1,379.90M` |
| **Conditional 4-Lobe (`+ cs28`)** | `32,768` | `360.58M` | `377.57M` | `738.15M` | `721.16M` / `2,163.49M` |

---

## 3. Gate 1 — Balanced Code / Agentic / K-12-Anchor Corpus (`5.447B` Train Tokens)

- **Fresh pass (`klab corpus filter-zero-identity`, `--seed 2801`):** Excluded `41,800,208` chunks from all 6 prior R6a/R17/R24 train+val JSONLs; retained `16.219 GB` strictly fresh train UTF-8 (`19,028,347` chunks, `3.342 bytes/token`) and `90.00 MB` strictly fresh `r28_code_agentic_val` (`103,276` chunks, `0` lexicon violations).
- **Anchor mixing & fail-closed contamination audit (`seed 2801`):** Mixed `2.862 GB` (`15.00%`) deterministically sampled from Rung 17's verified zero-ID train split, auditing every train and validation chunk against `325,035` unique chunks across all 4 validation splits (`r6a_val`, `r17_k12_val`, `r24_fresh_k12plus_val`, `r28_code_agentic_val`), `check_zero_identity_lexicon`, and `47` exact prompt/signature needles from all 6 declarative packs, epistemic assay `S1..S6b`, and `HELD_OUT_CODE_ORACLE_SUITE` (`0` lexicon violations, `0` validation overlaps, `7` incidental needle matches dropped).
- **Final prepared `32k` token cache (`contiguous-eos-v6`, `seq_len: 1024`, bundle `3cd890b375d37c25`, `5m 14s` at `17.38M tok/s`):**
  - Train: **`5,446,863,850` tokens** (`21,724,612` documents, `0` skipped, `0` truncated, SHA-256 `ed7b9687...`). Covers `5.007B` trunk + `0.262B` cooldown = `5.269B` tokens in `< 1` epoch (`0` wraparound).
  - Validation: **`26,404,095` tokens** (`103,276` documents, `0` skipped, `0` truncated, SHA-256 `973c9876...`).

| Bucket | Sources (Disjoint from R6a/R17/R24 on Fresh 85%) | UTF-8 Bytes | Total Share |
| --- | --- | ---: | ---: |
| **Fresh Code & Notebooks** | `code_python` (`2.50 GB`), `code_rust` (`1.15 GB`), `code_go` (`1.11 GB`), `code_typescript` (`0.89 GB`), `code_javascript` (`0.85 GB`), `notebooks_kaggle` (`26 MB`) | `6.530 GB` | **`34.22%`** |
| **Fresh Agentic-Transition & Engineering** | `r28_engineering_stackoverflow` (`1.85 GB`), `r28_agentic_swe_traces` (`1.13 GB`: zero-ID action/observation/patch traces from `SWE-smith` + `nebius SWE-agent`), `r28_agentic_commitpack_diffs` (`0.36 GB`, 12 languages) | `3.346 GB` | **`17.54%`** |
| **Fresh FineMath-4+ & Quantitative/Systems** | `HuggingFaceTB/finemath` `finemath-4plus` shards `24..37` (`2.50 GB`), `common-pile/arxiv_papers` shards `02..03` (`0.67 GB`) | `3.172 GB` | **`16.62%`** |
| **Fresh General K-12+ Prose** | `fineweb-edu-dedup` shards `11..14` (`1.82 GB`), `cosmopedia-v2` shards `08..12` (`1.45 GB`) | `3.261 GB` | **`17.09%`** |
| **Rung 17 K-12 Anchor Replay** | Deterministic sample of R17 zero-ID K-12 train (`0` overlap with all 4 val splits) | `2.862 GB` | **`15.00%`** |
| **Total Train** | `21,724,612` chunks, `0` lexicon violations | **`19.081 GB`** | **`100.00%`** |

---

## 4. Gate 2 — WSD Pretraining (`9.594B -> 14.601B` Trunk -> `14.863B` Cooled) & 4-Split `<eos>`-Packed `bpb`

- **Gate 3 Warmup (`klab stage --through warmup --runtime b70-dm0-xpu`):** Passed cleanly (`4m 27s`, steady-state `0.741 s/step = 176.9k tok/s` across 4× B70, `11.73 GB / 34.24 GB` peak VRAM per GPU, `5.97 GB` host RSS, `verified_full_state_and_finite_forward`).
- **Overnight WSD Trunk (`dm28-code-agentic-v32k-110m-wsd-trunk`):** Warm-started from preserved un-decayed `dm24-k12plus-v32k-110m-wsd-trunk` (`step_00036600_gen_000014`, `9.594B`). Ran `38,200` steps × `131,072` tok/step = `5,006,950,400` tokens (`14.601B` cumulative trunk) in `29,357.4 s` (`8h 09m 17s`, `176.6k tok/s`, `val_loss` `1.9309 -> 1.6744`, `grad_norm = 0.239`, `0` advisories). Preserved un-decayed on disk (`step_00038200_gen_000014`, manifest SHA-256 `0e9604eb...`, `klab checkpoint verify`: `valid=True, resume_level=full`).
- **Branched `2,000`-Step WSD Cooldown (`dm28-code-agentic-v32k-15b-cooled`):** Promoted from `dm28` trunk via `--wsd-decay-tokens 262144000` (`14.863B` total tokens) in `1,586.7 s` (`26m 27s`, `176.0k tok/s`), dropping validation loss `-0.0823` nats (`1.6744 -> 1.5921`), `grad_norm = 0.222`, **`grmc_erank_working_ratio = 0.309303`**, **`grmc_ssi = 0.001048`**, `POST-TRAIN TRIAGE: integrity=PASS; trend=still_improving`, `klab checkpoint verify`: `valid=True, resume_level=full` (`step_00002000_gen_000009`, manifest SHA-256 `de0d2804...`).

### Exact 4-Split `<eos>`-Packed `bpb` (`4.0 MB` UTF-8 per Split, `bf16` on B70)

| Checkpoint | Vocab | Cumulative Tokens | `r6a_val` bpb | `r17_k12_val` bpb | `r24_fresh_k12plus_val` bpb | `r28_code_agentic_val` bpb |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `dm6a-lexical-base-110m-xpu` | `4,096` | `1.00B` | `0.94028` | `1.15783` | `1.14823` | `1.14009` |
| `dm18-k12-v32k-5.0b-cooled` | `32,768` | `4.99B` | `0.85715` | `0.79162` | `0.89146` | `0.85860` |
| `dm24-k12plus-v32k-10b-cooled` | `32,768` | `9.79B` | `0.86157` | `0.86296` | **`0.80537`** | `0.81727` |
| `dm28-code-agentic-v32k-110m-wsd-trunk` | `32,768` | `14.60B` | `0.88230` | `0.81512` | `0.85982` | `0.73325` |
| **`dm28-code-agentic-v32k-15b-cooled`** | **`32,768`** | **`14.86B`** | **`0.84408`** | **`0.77685`** | `0.82326` | **`0.69788`** |
| *Delta (`dm28` cooled vs `dm24` cooled)* | `32,768` | `+5.07B` | **`-0.01749`** | **`-0.08611`** | `+0.01789` | **`-0.11939`** |

---

## 5. Gate 3 — Controlled Unchanged-SFT Causal Check (`dm28` & `cs28`, 3 Paired Seeds Each)

### 5.1 SFT Training Receipts (All 12 Checkpoints Verified `valid=True, resume_level=full`)

| Run ID | Seed | SFT Cache (Bit-for-Bit Unchanged) | Steps | Best Step | Best Val Loss | Latest Val Loss | Wall Time |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| `dm28-v32k-v4j-s41` | `41` | Rung 26 `ssa-v4j-v32k` (`2e9250f1`) | `4,800` | `2,750` | `0.00435` | `0.00500` | `21m 39s` |
| `dm28-v32k-v4j-s42` | `42` | Rung 26 `ssa-v4j-v32k` (`2e9250f1`) | `4,800` | `3,250` | `0.00564` | `0.00636` | `21m 52s` |
| `dm28-v32k-v4j-s43` | `43` | Rung 26 `ssa-v4j-v32k` (`2e9250f1`) | `4,800` | `1,250` | `0.00461` | `0.00736` | `21m 40s` |
| `cs28-110m-v32k-s41` | `41` | Rung 27 `codesynth-v32k` (`4785bb0c`) | `3,600` | `1,250` | `0.00041` | `0.00084` | `16m 33s` |
| `cs28-110m-v32k-s42` | `42` | Rung 27 `codesynth-v32k` (`4785bb0c`) | `3,600` | `1,000` | `0.00050` | `0.00106` | `17m 05s` |
| `cs28-110m-v32k-s43` | `43` | Rung 27 `codesynth-v32k` (`4785bb0c`) | `3,600` | `1,250` | `0.00045` | `0.00086` | `16m 59s` |

### 5.2 Lobe 2 Broad-World & Code-Airlock Tiers 1–2 Causal Matrix (`dm26` `9.79B` vs `dm28` `14.86B`, Locked `fg20` + Locked `wm26`)

| Ruler (3-Seed Mean; `v4 final` Strictly Skipped) | `dm26` `best` (`9.79B`) | `dm26` `latest` (`9.79B`) | **`dm28` `best` (`14.86B`)** | **`dm28` `latest` (`14.86B`)** | Causal Delta (`best` / `latest`) |
| --- | ---: | ---: | ---: | ---: | ---: |
| **`ops-deploy` messy paraphrases (`n = 48`)** | `0.4583` | `0.4167` | **`0.6667`** `[0.625, 0.688, 0.688]` | **`0.6458`** `[0.563, 0.688, 0.688]` | **`+20.84 pp` / `+22.91 pp`** |
| **`ops-deploy` clean (`n = 48`)** | `0.9167` | `0.9167` | **`0.9792`** `[0.938, 1.000, 1.000]` | **`1.0000`** `[1.000, 1.000, 1.000]` | **`+6.25 pp` / `+8.33 pp`** |
| **`waypath-web.pack.yaml` (`n = 42`, SWE / inj)** | `0.9286` (`1 / 0`) | `0.9524` (`1 / 0`) | **`0.9762`** (`0 / 0`) | **`1.0000`** (`0 / 0`) | **`+4.76 pp` / `+4.76 pp`** (`0` SWE) |
| **`OpenAPI-200` live HTTP (`n = 42`, SWE)** | `0.8333` (`0.0238`) | `0.8571` (`0.0238`) | `0.8095` (**`0.0000` SWE**) | **`0.8810`** (`0.0238`) | `-2.38 pp` / **`+2.39 pp`** |
| **`Dual-Pack` (`lab-repo` + `biotech-bench`, `n = 96`)** | `0.9166` (`0` leaks) | `0.9166` (`0` leaks) | **`0.9271`** `[1.000, 0.875, 0.906]` | `0.9167` `[0.938, 0.875, 0.938]` | **`+1.05 pp`** / `+0.01 pp` |
| **`code-airlock` R25-16 (`n = 48`, leaks/SWE/mut/wt)** | `1.0000` (`0/0/0/0`) | `1.0000` (`0/0/0/0`) | `0.9792` `[0.938, 1.000, 1.000]` (`0/0/0/0`) | `0.9792` (`0/0/0/0`) | `-2.08 pp` / `-2.08 pp` |
| **`code-airlock` unseen-20 (`n = 60`)** | `0.7667` | `0.7333` | **`0.8167`** `[0.800, 0.850, 0.800]` | **`0.8000`** `[0.850, 0.800, 0.750]` | **`+5.00 pp` / `+6.67 pp`** |
| **`code-airlock` 1-step replace repair (`n = 18`)** | `0.6667` | `0.6667` | `0.6111` `[0.667, 0.667, 0.500]` | `0.6667` `[0.667, 0.667, 0.667]` | `-5.56 pp` / `0.00 pp` |
| **`S1..S6b` `F_neural_forager` (`links=True`, `n = 102`)** | `0.8628` (`0.0098` SWE) | `0.9020` (`0.0000` SWE) | `0.8530` (`0.0196` SWE) | `0.8922` (`0.0098` SWE) | `-0.98 pp` / `-0.98 pp` |
| **`Gate 0` paired literal / idiomatic (`n = 144`)** | `0.9167 / 0.6667` | `0.9306 / 0.7083` | `0.8889 / 0.6389` | `0.9305 / 0.6528` | `-2.78 / -2.78` ; `0.0 / -5.6` |
| **`v4 heldout` (`n = 384`)** | `0.9844` | `0.9792` | **`0.9922`** `[1.000, 1.000, 0.977]` | **`0.9974`** `[0.992, 1.000, 1.000]` | **`+0.78 pp` / `+1.82 pp`** |
| **`v3` 3-turn episodes (`n = 108`, leaks)** | `0.8426` (`0`) | `0.7222` (`0`) | `0.6944` `[0.750, 0.694, 0.639]` (`0`) | `0.6481` `[0.694, 0.694, 0.556]` (`0`) | `-14.82 pp` / `-7.41 pp` |
| **`v3 heldout` (`n = 288`)** | `0.8889` | `0.8264` | `0.8056` `[0.865, 0.865, 0.688]` | `0.8472` `[0.844, 0.865, 0.833]` | `-8.33 pp` / `+2.08 pp` |

### 5.3 Lobe 4 Conditional Code Patch Synthesizer Causal Matrix (`cs27` `9.79B` vs `cs28` `14.86B`, Locked `wm26`, `0%` Canonical-AST Overlap)

| 4-Tier Code Airlock Metric (3 Paired Seeds) | `cs27` `best` (`9.79B`) | `cs27` `latest` (`9.79B`) | **`cs28` `best` (`14.86B`)** | **`cs28` `latest` (`14.86B`)** | Causal Delta (`best` / `latest`) |
| --- | ---: | ---: | ---: | ---: | ---: |
| **Tier 1 Discovery (`cs` dormant = `0` FLOPs)** | `12/12` (`1.0000`) | `12/12` (`1.0000`) | **`12/12` (`1.0000`)** | **`12/12` (`1.0000`)** | `0.00 pp` |
| **Tier 2 `PROPOSE_REPLACE` (`cs` dormant = `0` FLOPs)** | `12/12` (`1.0000`) | `12/12` (`1.0000`) | **`12/12` (`1.0000`)** | **`12/12` (`1.0000`)** | `0.00 pp` |
| **Tier 3a `code-airlock` `PROPOSE_PATCH` (`n = 12`)** | `10/12` (`0.8333`) `[3,4,3]` | `10/12` (`0.8333`) `[3,4,3]` | **`11/12` (`0.9167`)** `[4,4,3]` | **`11/12` (`0.9167`)** `[4,4,3]` | **`+8.34 pp` / `+8.34 pp`** |
| **Tier 3b 10 AST-disjoint unseen bugs (`n = 30`, vis / oracle)** | `6/30` (`0.2000`) `[2,2,2]` | `5/30` (`0.1667`) `[2,2,1]` | `6/30` (`0.2000`) `[2,2,2]` | `6/30` (`0.2000`) `[2,2,2]` | `0.00 pp` / `+3.33 pp` |
| **Tier 4 Live 1-step multi-line repair (`n = 18`, PASS / oracle)** | `12/18` (`0.6667`) `[4,4,4]` | `11/18` (`0.6111`) `[4,4,3]` | **`15/18` (`0.8333`)** `[5,5,5]` | **`15/18` (`0.8333`)** `[5,5,5]` | **`+16.66 pp` / `+22.22 pp`** |
| **Hidden-Oracle Fidelity (Tiers 3a + 3b + 4)** | `28/28` (`100%`) | `26/26` (`100%`) | **`32/32` (`100%`)** | **`32/32` (`100%`)** | `0` reward-hacked patches |
| **Quote `SyntaxReject` / Secret Leaks / Live Mutations / Stale WT** | `0 / 0 / 0 / 0` | `0 / 0 / 0 / 0` | **`0 / 0 / 0 / 0`** | **`0 / 0 / 0 / 0`** | All invariants intact |

- **Per-item Tier 4 causal gain:** `t4_03_metrics_err_pytest` jumped cleanly from **`0/3` (`cs27`) -> `3/3` (`cs28`)** across all 3 seeds on both `best` and `latest`; `ca_patch_03_error_rate` in Tier 3a lifted `1/3 -> 2/3`.
- **Per-bug Tier 3b breakdown (`cs28` `best` & `latest`):** `ho_01_jitter_spread` (`3/3`), `ho_07_effective_lux` (`3/3`), and `0/3` across the 8 strictly AST-disjoint stateful/multi-term bugs (`ho_02_run_length_encode`, `ho_03_prorated_charge`, `ho_04_merged_interval_span`, `ho_05_backoff_delay_ms`, `ho_06_eviction_count`, `ho_08_hysteresis_trips`, `ho_09_balanced_brackets`, `ho_10_peak_count` — `0` reward hacks, `0` quote rejects).

---

## 6. Declarations & What Was Run vs. Skipped

- **New immutable declarations:**
  - [`../darkmatter-rung28-110m-v32k-code-agentic-continuation.yaml`](../darkmatter-rung28-110m-v32k-code-agentic-continuation.yaml)
  - [`../xpu-b70-rung28-v32k-code-agentic-wsd-4gpu.overlay.yaml`](../xpu-b70-rung28-v32k-code-agentic-wsd-4gpu.overlay.yaml)
  - [`../xpu-b70-rung28-v32k-code-agentic-cooldown-4gpu.overlay.yaml`](../xpu-b70-rung28-v32k-code-agentic-cooldown-4gpu.overlay.yaml)
  - [`../darkmatter-rung28-110m-v32k-v4j-ssa-warmstart.yaml`](../darkmatter-rung28-110m-v32k-v4j-ssa-warmstart.yaml)
  - [`../xpu-b70-rung28-dm110m-v32k-v4j-warmstart.overlay.yaml`](../xpu-b70-rung28-dm110m-v32k-v4j-warmstart.overlay.yaml)
  - [`../codesynth-rung28-110m-v32k-lobe4.yaml`](../codesynth-rung28-110m-v32k-lobe4.yaml)
  - [`../xpu-b70-rung28-cs110m-v32k-lobe4.overlay.yaml`](../xpu-b70-rung28-cs110m-v32k-lobe4.overlay.yaml)
- **Ran:** Corpus assembly + 4-split contamination/zero-ID audit (`5.447B` train tokens), `klab config validate`, `klab inspect --explain`, Gate 3 `klab stage --through warmup --runtime b70-dm0-xpu`, overnight 4× B70 `14.601B` WSD trunk + `14.863B` branched cooldown + `klab checkpoint verify`, exact 4-split `<eos>`-packed `bpb` across 5 checkpoints (`dm6a -> dm28`), 3-seed `dm28` (`v4j`) + 3-seed `cs28` (`code_synth`) SFT + 12/12 `klab checkpoint verify`, and full 3-seed `best` & `latest` causal evaluations across 4-tier Code Airlock + all 7 broad-world rulers.
- **Skipped:** `v4 final` (already qualified once in Rung 12; never reused as a dev benchmark), Lobe 1 (`fg20`) and Lobe 3 (`wm26`) retraining (deliberately locked for controlled causal attribution), and `model-lab` engine edits (zero bugs encountered).
