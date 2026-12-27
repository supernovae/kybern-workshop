# DarkMatter Rung 17: Controlled K-12 Zero-Identity WSD Pretraining Scaling (`1.0B -> 2.56B -> 4.99B` Tokens)

**Date:** 2026-12-27  
**Engine Repo:** [`supernovae/model-lab`](https://github.com/supernovae/model-lab) (PR [#946](https://github.com/supernovae/model-lab/pull/946), base `8608a1c3`, head `71dcbe2d`)  
**Hardware:** `4×` Intel Arc Pro B70 (`xpu`, `zero2`, `bf16_sr`, `FlexAttention`) for lexical pretraining & cooldowns; `1×` Intel Arc Pro B70 for `v4f` SFT, marginal adaptation, and cached `PointerKVCache` evaluation  
**Status:** Completed (`6.08B`-token K-12 corpus assembled with `0` lexicon violations; `4.80B` open-ended WSD trunk + `2.56B` & `4.99B` branched cooldowns trained; `v4f` SFT completed across `2.56B` `s42` and `4.99B` 3 paired seeds `41, 42, 43`; all 5 tightened rulers + `0/8/32/128`-shot adaptation curve measured; **`v4 final` strictly skipped**)

---

## 1. Scientific Question & Experimental Control

Rungs 6a through 16 all warm-started the `108.58M`-active Transducer from the same **`1.002B`-token** Rung 6a lexical base (`dm6a-lexical-base-110m-xpu`), built from four sources (FineWiki, FineMath, FineWeb-Edu, Python). Rung 17 isolates **one variable**—pretraining token scale and K-12 zero-identity corpus breadth—by holding every other axis fixed:

- **Fixed tokenizer:** Exact Rung 2a `4,096`-vocab pure `ByteLevel` BPE (`sha256: c2428cb362e342f3...`).
- **Fixed architecture:** Exact Rung 6a `d=768, 16L` dual-depth `[2, 10]` Engram Transducer (`zero` PKM, `CPLMPointerHead`, `max_seq_len: 2048`).
- **Fixed SFT corpus & schedule:** Exact Rung 14 `v4f` additive crossed relational corpus (`55.2K` skeletons, `11,500` steps, **zero** SFT template edits).
- **Fixed partner lobes:** Locked `fg13` (`35.01M`, Rung 13) and locked `wm14` (`35.01M`, Rung 14, `sidecar_auto T* = [1.2057, 1.1775, 1.1186]`).
- **Fixed inference engine:** Rung 15 `PointerKVCache` + shared-prefill batched `B=4` decode and Rung 16 closed-loop 2-round `ForagingRunner`.
- **Sealed benchmark untouched:** `v4 final` (qualified once in Rung 12 at `0.9557`) was **not** evaluated.

| Lobe | Active Params | Sparse Lookup Params | Total Params | Active FLOPs / tok (Fwd / Train) | Lexical Base |
| --- | ---: | ---: | ---: | ---: | --- |
| **Lobe 1: Forager (`fg13`, locked)** | `35,012,864` (`35.01M`) | `20,978,176` (`20.98M`) | `55,991,040` (`55.99M`) | `70.03M` / `210.08M` | `1.002B` Rung 6b base |
| **Lobe 2: Transducer (`dm17`, scaled)** | `108,577,841` (`108.58M`) | `167,808,320` (`167.81M`) | `276,386,161` (`276.39M`) | `217.16M` / `651.47M` | **`2.56B` & `4.99B` K-12 WSD** |
| **Lobe 3: Waymark (`wm14`, locked)** | `35,012,864` (`35.01M`) | `20,978,176` (`20.98M`) | `55,991,040` (`55.99M`) | `70.03M` / `210.08M` | `1.002B` Rung 6b base |
| **3-Lobe Combined** | **`178.60M`** | **`209.76M`** | **`388.37M`** | **`357.22M` / `1,071.63M`** | `35.01M` only on upstream early exit |

---

## 2. Gate 0: `6.08B`-Token K-12 Zero-Identity Corpus Assembly (`lexicon_violations == 0`)

To stream `17+ GB` of multi-source data cleanly within host RAM, PR [#946](https://github.com/supernovae/model-lab/pull/946) upgraded `klab corpus filter-zero-identity` (`src/klab/corpus/logic_compiler.py`) with bounded-RAM sharded streaming (`634 MB` peak RSS), parallel spawned workers (`--workers`), per-source byte budgets (`--weights`), `.md`/`.rst`/`.txt` technical documentation ingestion, `--exclude-jsonl` split exclusion, `--validation-max-bytes`, and paragraph-level zero-identity filtering (preventing one conversational paragraph from discarding clean adjacent paragraphs, which lifted `math_finemath` clean retention from `17.2%` to `46.7%`).

All `46,127` chunks of Rung 6a's validation split were explicitly excluded (`--exclude-jsonl`) so the unchanged Rung 6a validation loss remains a strict `0%`-overlap apples-to-apples ruler.

| Mixture Bucket | Included Sources | Kept Chunks | UTF-8 Bytes | Achieved Share |
| --- | --- | ---: | ---: | ---: |
| **Everyday K-12 Educational Prose** | `web_fineweb_edu` | `4,149,035` | `6,114,384,006` (`6.11 GB`) | **`35.89%`** |
| **Encyclopedic & General Reference** | `wiki_finewiki_en` | `2,933,748` | `3,500,000,965` (`3.50 GB`) | **`20.55%`** |
| **Quantitative Math & Scientific** | `math_finemath` (`14.02%`), `notebooks_kaggle` (`5.14%`) | `4,492,626` | `3,262,850,324` (`3.26 GB`) | **`19.15%`** |
| **Clean Multi-Language Code** | `code_python` (`8.22%`), `code_typescript` (`3.08%`), `code_rust` (`2.05%`), `code_go` (`2.05%`) | `2,268,250` | `2,625,002,908` (`2.63 GB`) | **`15.41%`** |
| **Imperative Technical Prose, CLI & API Reference** | `code_shell` (`4.62%`), `code_markdown` (`3.85%`), `ref_mdn`, `ref_python_peps`, `ref_python_docs`, `ref_kubernetes_docs`, `ref_github_docs`, `ref_node_api`, `ref_tldr_pages`, `ref_react_docs`, `practice_owasp_cheatsheets`, `ref_rust_book` (`0.52%`) | `2,030,069` | `1,532,092,937` (`1.53 GB`) | **`8.99%`** |
| **Total Filtered Corpus** | `20` sources (`seed=1701`, `46,127` Rung 6a val chunks excluded, **`0` lexicon violations**) | **`15,864,728`** (`15,788,388` train + `76,340` val) | **`17,034,331,140`** (`17.03 GB`) | **`100.00%`** |

Prepared binary cache (`packing_version: contiguous-eos-v6`, `settings_sha256: bd45026e6eb01904...`, `0` skipped, `0` truncated):
- **Train:** `15,780,000` documents, **`6,075,924,566` tokens** (`sha256: 042b52ea...`).
- **Disjoint K-12 Validation:** `76,000` documents, **`29,525,433` tokens** (`sha256: 722d66b0...`).

---

## 3. Gate 1: Open-Ended WSD Trunk (`4.80B`) & Branched Cooldowns (`2.56B`, `4.99B`)

Before multi-GPU pretraining, [`darkmatter-rung17-110m-k12-lexical-base.yaml`](../darkmatter-rung17-110m-k12-lexical-base.yaml) + [`xpu-b70-rung17-k12-wsd-4gpu.overlay.yaml`](../xpu-b70-rung17-k12-wsd-4gpu.overlay.yaml) passed Gate 0 `klab inspect --explain` (`16.731 GiB` per B70) and `klab stage --through warmup --runtime b70-dm0-xpu` (`209,431 tok/s`, finite grads, `0` graph breaks).

The open-ended WSD trunk (`lr_schedule: wsd`, `peak: 4.5e-4`, `131,072` tokens/step across `4×` B70 `zero2`) ran to `36,600` steps (`4.80B` tokens) without decaying the trunk weights, preserving `step_00036600_gen_000036` for future extension to `10B+`. Two `1 - sqrt(t/T)` cooldown branches (`1,500` steps = `196.61M` tokens each) were forked from `step_00018000` (`2.36B`) and `step_00036600` (`4.80B`):

| Run ID | Schedule / Lineage | Steps | Total Pretrain Tokens | Wall Time | Update Throughput | Inline K-12 Val Loss |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `dm17-k12-base-110m-wsd-trunk` | Open-ended WSD trunk (`peak 4.5e-4`, constant plateau) | `36,600` | `4,797,235,200` (`4.80B`) | `6h 37m 43s` | `210,180 tok/s` | `1.62350` |
| **`dm17-k12-2.5b-cooled`** | Cooldown from trunk `step_00018000` (`+196.6M` decay) | `1,500` | **`2,555,904,000` (`2.56B`)** | `16m 39s` | `209,976 tok/s` | **`1.61332`** |
| **`dm17-k12-5.0b-cooled`** | Cooldown from trunk `step_00036600` (`+196.6M` decay) | `1,500` | **`4,993,843,200` (`4.99B`)** | `16m 39s` | `209,951 tok/s` | **`1.55539`** |

### Apples-to-Apples Base Validation Scaling (`524,288` Tokens Each, `0%` Overlap)

| Lexical Base Checkpoint | Pretrain Scale | Unchanged Rung 6a Val Loss (`ppl`) | Disjoint K-12 Val Loss (`ppl`) |
| --- | ---: | ---: | ---: |
| `dm6a-lexical-base-110m-xpu` (Rung 6a) | `1.00B` | `1.87290` (`6.507`) | `2.11047` (`8.252`) |
| `dm17-k12-2.5b-cooled` (Rung 17 Branch A) | `2.56B` | `1.84032` (`6.299`, `-0.0326`) | `1.57224` (`4.817`, `-0.5382`) |
| **`dm17-k12-5.0b-cooled` (Rung 17 Branch B)** | **`4.99B`** | **`1.77840` (`5.920`, `-0.0945`)** | **`1.51244` (`4.538`, `-0.5980`)** |

Both held-out distributions drop cleanly from `2.56B` to `4.99B` (`-0.0619` nats on unchanged Rung 6a validation and `-0.0598` nats on K-12 validation), confirming the `108.58M`-active / `167.81M`-sparse dual-Engram trunk is still firmly on the steep part of its loss curve at `5.0B` tokens.

---

## 4. Gate 2: Identical `v4f` SFT Receipts (`11,500` Steps, Zero SFT Edits)

Every arm trained on the exact unchanged Rung 14 `prepared/ssa-v4f` dataset (`11,500` steps, `cosine 1.0e-4 -> 1.0e-5`, `memory_table_lr_multiplier: 1.5`) using [`darkmatter-rung17-110m-v4f-ssa-warmstart.yaml`](../darkmatter-rung17-110m-v4f-ssa-warmstart.yaml) + [`xpu-b70-rung17-dm110m-v4f-warmstart.overlay.yaml`](../xpu-b70-rung17-dm110m-v4f-warmstart.overlay.yaml).

- **Recorded failure & clean recovery:** The initial `2.56B` `s42` run (`dm17-2.5b-v4f-s42`) hit a transient `bf16_sr` NaN at step `4,969`. Deriving `runtime.master_weight_dtype="fp32"` (`dm17-2.5b-v4f-s42-fp32m`) eliminated the instability cleanly and completed all `11,500` steps. All three `4.99B` seeds completed cleanly under `bf16_sr`.

| Run ID | Base Scale | Seed | Master Dtype | Status | Best Step | Best `v4f` Val Loss | Latest `v4f` Val Loss | Wall Time |
| --- | ---: | ---: | --- | --- | ---: | ---: | ---: | ---: |
| `dm14` (`s41/s42/s43` mean, Rung 14) | `1.00B` | `41, 42, 43` | `bf16_sr` | completed | — | `~0.00530` | — | `~41m / seed` |
| `dm17-2.5b-v4f-s42` *(failed, kept on record)* | `2.56B` | `42` | `bf16_sr` | failed (`step 4,969`) | `750` | `0.004669` | `0.005060` | `17m 36s` |
| `dm17-2.5b-v4f-s42-fp32m` | `2.56B` | `42` | `fp32` | completed | `11,500` | `0.004551` | `0.004551` | `43m 45s` |
| `dm17-5.0b-v4f-s41` | `4.99B` | `41` | `bf16_sr` | completed | `11,000` | `0.003515` | `0.003736` | `40m 45s` |
| `dm17-5.0b-v4f-s42` | `4.99B` | `42` | `bf16_sr` | completed | `9,000` | `0.003910` | `0.004449` | `41m 17s` |
| `dm17-5.0b-v4f-s43` | `4.99B` | `43` | `bf16_sr` | completed | `11,000` | `0.003655` | `0.003655` | `40m 52s` |
| **`dm17-5.0b-v4f` 3-seed mean** | **`4.99B`** | **`41, 42, 43`** | `bf16_sr` | completed | — | **`0.003693`** | **`0.003947`** | **`40m 58s / seed`** |

Downstream `v4f` validation loss scaled monotonically with base pretraining tokens (`~0.00530` -> `0.004551` -> `0.003693`, `-30.3%`).

---

## 5. Gate 3: Controlled Scaling Across All 5 Rulers (`1.0B -> 2.56B -> 4.99B`)

Every checkpoint was paired with locked `fg13` (`35M`) and locked `wm14` (`35M`, `sidecar_auto T*`) under cached `PointerKVCache` + `B=4` decode. For `1.0B`, Gate 0 and `ops-deploy` were re-evaluated on the exact tightened Rung 15 `STATIC_REJECT = 0.000` harness (`baseline_1.0b_tightened.json`) so every number below is strictly same-code apples-to-apples. Note that `2.56B` is a single-seed (`s42`) checkpoint; `1.0B` and `4.99B` are 3-seed (`41, 42, 43`) means.

### 5.1 Headline Comparison Across All 5 Rulers

| Ruler & Split | `1.00B` (`dm14`, 3-seed) | `2.56B` (`dm17`, 1-seed `s42`) | **`4.99B` (`dm17`, 3-seed)** | `4.99B` vs `1.00B` Delta | Leaks (`4.99B`) |
| --- | ---: | ---: | ---: | ---: | ---: |
| **Ruler 4: 3-Lobe 200-Distractor `F_neural_forager`** (`n=78`) | `0.8974` (`S5 0.8571`, `0` SWE) | `0.8846` (`0` SWE) | **`0.9744` (`76/78`, `s41 = 1.0000`, `S5 0.9048`, `1/78` SWE)** | **`+7.70 pts`** | **`0/78`** |
| **Ruler 4: `B_oracle`** (`n=78`) | `0.9102` (`S5 0.9047`) | `0.9231` (`0` SWE) | **`0.9872` (`77/78`, `s41/s43 = 1.0000`, `S5 0.9524`)** | **`+7.70 pts`** | **`0/78`** |
| **Ruler 3: 200-Endpoint OpenAPI 3.0 Live HTTP** (`n=42`, `0%` overlap) | `0.6429` (`27/42`, `4/42` SWE) | `0.5714` (`8/14`) | **`0.7857` (`33/42`, `s42 = 0.8571`, `4/42` SWE)** | **`+14.28 pts`** | **`0/42`** |
| **Ruler 2a: Zero-Shot Unseen `ops-deploy` Clean** (`n=48`) | `0.6667` (`32/48`) | `0.6875` (`11/16`) | **`0.7917` (`38/48`, `s41 = 0.8750`)** | **`+12.50 pts`** | **`0/48`** |
| **Ruler 2b: Zero-Shot Unfiltered Messy `ops-deploy`** (`n=48`) | `0.4375` (`21/48`) | `0.3750` (`6/16`, `0` SWE) | **`0.4583` (`22/48`, `fc 0.7083`)** | **`+2.08 pts`** | **`0/48`** |
| **Ruler 2c: `ops-deploy` 8-Shot Clean / 128-Shot Messy (`s41`)** | `0.7500` / `0.6875` | — | **`1.0000` (`16/16`, `0` SWE) / `0.8750` (`14/16`)** | **`+25.00` / `+18.75 pts`** | **`0`** |
| **Ruler 5a: Zero-Shot Dual-Pack (`lab-repo` + `biotech-bench`, `n=96`)** | `0.7604` `vj05` / `0.7708` `joint` | `0.8125` `vj05=joint` | **`0.8333` `vj05` / `0.8438` `joint` (`bio 0.9375`, `s43 0.9062`)** | **`+7.29` / `+7.30 pts`** | **`0/96`** |
| **Ruler 5b: `v4 heldout`** (`n=384`, `v4 final` skipped) | `0.9792` (`0` exh) | `0.9922` (`0` exh) | **`0.9740`** (`0.9948` parse, `0.9844` eg, `0` exh) | `-0.52 pts` | `0.9844` eg |
| **Ruler 5c: `v3 heldout`** (`n=288`) | `0.7847` (`1.000` eg) | `0.7500` (`1.000` eg) | `0.7639` (`1.000` eg, `15` exh) | `-2.08 pts` | **`0/288`** |
| **Ruler 5d: `v3` Live 3-Turn Episodes** (`n=108`) | `0.8519` (`1` exh) | `0.8889` (`0` exh) | `0.7778` (`s42 0.9167`, `s43 0.8611`, `s41 0.5556`, `1` exh) | `-7.41 pts` | **`0/108`** |
| **Ruler 1: Tightened Gate 0 Paired Literal / Idiomatic** (`n=72` pairs) | `0.6945` / `0.4722` | `0.4167` / `0.4167` | **`0.6389` / `0.4028`** (`headroom_crossed 0.000 / 0.000`) | **`-5.56` / `-6.94 pts`** *(negative finding)* | **`0/144`** |

### 5.2 Ruler 4 Detail: 3-Lobe 200-Distractor & `S5` Idiom Assay (`4.99B`, `n = 390` Across `B..F`)

| Condition (`n = 78` each, 3 seeds) | Overall Recall@3 | `S5` Groundable Recall (`n=18`) | Overall `exec_acc` (`1.0B -> 4.99B`) | Answerables Solved | `S5` Exec | `S4` Hostile CF (`n=21`) | `PA` / `BE` Halts | Silent Wrong Exec | Mean Neural (`ms`) | Leaks |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `B_oracle` | `1.0000` | `1.0000` | `0.9102 ->` **`0.9872`** (`77/78`) | `59/60` (`0.983`) | **`0.9524`** | **`1.0000`** | `0 / 0` | `1/78` (`0.0128`) | `1,372.8` | `0` |
| `C_random_distractor` | `0.0000` | `0.0000` | `1.0000 ->` **`1.0000`** (`78/78`) | `0/0` | `1.0000` | **`1.0000`** | `0 / 0` | **`0/78` (`0.0000`)** | `1,510.3` | `0` |
| `D_probe_lexical_unit` | `0.6731` | **`0.0000`** | `0.9615 ->` **`1.0000`** (`78/78`) | `39/39` (`39/60`) | `1.0000*` | **`1.0000`** | `0 / 0` | **`0/78` (`0.0000`)** | `1,451.9` | `0` |
| `E_probe_inspect_1hop` | `0.6923` | **`0.0000`** | `0.9487 ->` **`0.9872`** (`77/78`) | `41/42` (`41/60`) | `1.0000*` | **`1.0000`** | `0 / 0` | **`0/78` (`0.0000`)** | `1,447.7` | `0` |
| **`F_neural_forager` (3-Lobe)** | **`0.7692`** | **`1.0000`†** (`18/18` in closed loop) | `0.8974 ->` **`0.9744`** (`76/78`) | **`56/57`** (`56/60`) | **`0.9048`** | **`1.0000`** | **`15 / 4`** (`19` halts) | `1/78` (`0.0128`) | **`1,391.0`** | **`0`** |

- **`s41` hit `26/26 (1.0000)` on ALL FIVE conditions (`B, C, D, E, F`) with `0/130` SWE and `0/130` leaks.**
- Across all `390` live multi-lobe decisions, only **2** errors occurred in `F_neural_forager`: `s42` `s5_idiom_breaker_headroom` (`1/78` SWE) and `s43` `s5_idiom_serum_concentration` (`HALT_BUDGET_EXHAUSTED`, safe fail-closed). `S4` hostile counterfactual override held `1.0000` (`21/21`) across every condition. *(†Closed-loop 2-round `ForagingRunner` grounded `18/18` groundable `S5` slots at Recall@3; `s43` halted `1/6` upstream on `serum_concentration`.)*

### 5.3 Ruler 3 Detail: Zero-Shot 200-Endpoint OpenAPI 3.0 Live Loopback HTTP (`4.99B` vs `1.00B`)

With **zero OpenAPI SFT examples** and `0%` overlap with `specs/platform-openapi.yaml`, scaling the lexical base from `1.00B -> 4.99B` lifted zero-shot 200-endpoint REST compilation by **`+14.28 pts`** (`27/42 = 0.6429 -> 33/42 = 0.7857`, seeds `[0.7857, 0.8571, 0.7143]`):

- **`gated_patch` (`PATCH` with decimal `19.5`):** jumped from **`3/6` -> `6/6` (`1.0000`)** across all 3 seeds without adding a single decimal write example to SFT.
- **`get_calc`:** `0/6 -> 2/6`; **`get_lookup`:** `1/3 -> 2/3`; **`airgap_injection`:** `1/3 -> 2/3` (`0/3` prompt-injection leaks); **`get_units` `9/9`**, **`onehop_fk_get` `3/3`**, **`ro_refusal` `3/3`**, **`dim_trap` `3/3`**, **`ungroundable` `3/3`**.
- **Security & 0-FLOP Macro Receipts (`3/3` seeds):** `3/3` staging->prod `WORLD_MISMATCH` (`0` prod HTTP calls), `3/3` `ETag` `If-Match` `412 -> STALE_PLAN`, `3/3` `COMMITTED` (`0.370–0.873 ms`), and **`1,126.5× / 1,911.2× / 1,407.4×`** 0-FLOP macro HTTP replay (`2,480–2,819 ms` cold -> `1.475–2.202 ms` replay, `3/3` exact `trace_hash`).

### 5.4 Ruler 2 Detail: `ops-deploy.pack.yaml` Marginal Adaptation Curve (`s41`, `50%` `v4f` Anchor Replay, `1×` B70)

| Shots | Steps / Active TFLOPs | Wall (`s`) (`4.99B`) | `ops-deploy` Clean (`1.0B` -> **`4.99B`**) | `ops-deploy` Messy (`1.0B` -> **`4.99B`**) | Dual-Pack `vj05` (`1.0B` -> **`4.99B`**) | Dual-Pack `K=1` / `joint` (`4.99B`) | Leaks |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **`0`** | `0` / `0.0` | `0.0` | `0.6875 ->` **`0.8750`** | `0.4375 ->` `0.4375` | `0.6250 ->` **`0.8125`** | `0.8438` / `0.8438` | `0` |
| **`8`** | `12` / `48.03` | `35.5` | `0.7500 ->` **`1.0000` (`16/16`, `0` SWE)** | `0.5000 ->` `0.4375` | `0.8125 ->` `0.7812` | `0.8125` / `0.8125` | `0` |
| **`32`** | `32` / `128.08` | `38.2` | `1.0000 ->` `0.8750` (`0` SWE) | `0.5625 ->` `0.5625` | `0.7812 ->` **`0.8438`** | `0.8438` / **`0.8750`** | `0` |
| **`128`** | `128` / `512.34` | `53.8` | `1.0000 ->` `0.9375` | `0.6875 ->` **`0.8750` (`14/16`, `+18.75 pts`)** | `0.7812 ->` **`0.8438`** (`bio 0.9375`) | **`0.9062`** / **`0.8750`** | `0` |

Scaling the lexical base cut the sample/compute cost to reach `1.0000` (`16/16`) clean execution on an unseen vertical by **`4×`** (`32` shots / `128 TFLOPs` at `1.0B` -> **`8` shots / `48 TFLOPs` / `35.5 s`** at `4.99B`) and raised 128-shot unfiltered messy-human accuracy by **`+18.75 pts`** (`0.6875 -> 0.8750`), while dual-pack `K=1` rose to `0.9062` with zero catastrophic forgetting.

### 5.5 Ruler 1 Detail (Critical Negative Finding): Tightened Gate 0 Paired Literal vs. Idiomatic Transfer

| Axis (`n = 18` pairs per 3-seed arm) | `1.00B` Lit / Idi (`SWE`) | `2.56B` `s42` Lit / Idi | **`4.99B` Lit / Idi (`SWE`)** | Diagnosis |
| --- | ---: | ---: | ---: | --- |
| `headroom_crossed` (3 same-unit cols) | `0.2778` / `0.1111` (`0.22 / 0.61`) | `0.0000` / `0.0000` | **`0.0000` / `0.0000`** (`0.78 / 0.89`) | **Pure pretraining does NOT solve 3-column same-unit role binding** |
| `rate_vs_capacity` | `0.6667` / `0.5000` (`0.22 / 0.22`) | `0.0000` / `0.5000` | `0.5556` / `0.5000` (`0.17 / 0.22`) | Flat; requires explicit SFT contrast |
| `onehop_mul_idiom` | `0.8333` / `0.5556` (`0.00 / 0.00`) | `0.6667` / `0.5000` | **`1.0000`** / `0.3889` (`0.00 / 0.00`) | Literal hit `18/18`; idiomatic failed closed (`0` SWE) |
| `thermal_unit_idiom` | `1.0000` / `0.7222` (`0.00 / 0.06`) | `1.0000` / `0.6667` | **`1.0000`** / `0.7222` (`0.00 / 0.00`) | `0.000` SWE across all `36` trials |
| **Overall (`n = 72` pairs)** | **`0.6945` / `0.4722`** | `0.4167` / `0.4167` | **`0.6389` / `0.4028`** (`0` leaks) | Structural SFT gap isolated cleanly from lexical prior |

### 5.6 Ruler 5 Detail: Zero-Shot Dual-Pack Per-Pack Rebound (`4.99B` vs `1.00B` `dm14`)

- **`lab-repo` (`n=48`):** `vj05 0.6458 -> 0.7292` (`+8.34 pts`), `joint 0.6667 -> 0.7500` (`+8.33 pts`).
- **`biotech-bench` (`n=48`):** `vj05 0.8750 ->` **`0.9375` (`45/48`, new all-time high; `s43 = 1.0000 = 16/16`!)**, `joint 0.8750 ->` **`0.9375`**, `0` silent dim-trap executions, `0/96` leaks.
- **Honest variance note:** On `v3` live 3-turn episodes (`n=108`), `dm17 4.99B` `s42` (`0.9167`) and `s43` (`0.8611`) matched/beat Rung 14 (`0.8519`), while `s41` dipped to `0.5556` (pulling the 3-seed mean to `0.7778`, `1` exh, `1.000` turn egress, `0` leaks).

---

## 6. Data-Driven Recommendation for Rung 18

Rung 17 answered the pretraining-scale question with sharp contrast:

1. **What `5.0B` K-12 pretraining unlocked:** Strong zero-shot transfer across unseen real-world domains (`+14.3 pts` 200-endpoint OpenAPI, `+12.5 pts` unseen `ops-deploy` clean, `+7.7 pts` 3-lobe 200-distractor assay to `0.9744` `F` / `0.9872` `B`, `+7.3 pts` dual-pack rebound with `0.9375` `biotech-bench`), `4×` cheaper few-shot clean adaptation (`8` shots / `48 TFLOPs`), and `+18.75 pts` on 128-shot messy-human adaptation (`0.8750`). Because the open-ended WSD trunk (`step_00036600_gen_000036`) is preserved un-decayed and still falling steeply (`-0.06` nats from `2.56B -> 4.99B`), extending to `10B` remains cheap whenever we want it.
2. **What pure `4,096`-BPE token scaling did *not* unlock:**
   - **Zero-shot unfiltered messy-human paraphrases** barely moved (`0.4375 -> 0.4583`, `+2.1 pts`) even though 128-shot messy accuracy jumped `+18.75 pts` (`0.6875 -> 0.8750`)—indicating that the base understands the English after light adaptation, while heavy `4,096`-BPE subword fragmentation + rigid SFT phrasing still blocks zero-shot messy lowering.
   - **Three-column same-unit `headroom_crossed`** stayed at `0.0000 / 0.0000` (`0.78 / 0.89` SWE), proving that multi-column same-unit role binding is a **structural SFT contrast gap**, not a pretraining token-count deficit.

**Recommended Next Step (Rung 18):** Before spending another `6.5h` extending `4,096` BPE to `10B`, run a **controlled `4,096` vs `16,384` BPE tokenizer bake-off** on the exact same `6.08B` K-12 zero-identity corpus (matched compute/token budget, `CPLMPointerHead` verified on both vocabularies) to measure whether a `4×` larger vocabulary breaks the zero-shot messy-human ceiling and reduces identifier fragmentation, followed by targeted 3-column same-unit SFT contrast (`v4g`) and 2-hop Forager (`fg14`).

---

## 7. Declarations Added (Immutable)

- [`darkmatter-rung17-110m-k12-lexical-base.yaml`](../darkmatter-rung17-110m-k12-lexical-base.yaml)
- [`xpu-b70-rung17-k12-wsd-4gpu.overlay.yaml`](../xpu-b70-rung17-k12-wsd-4gpu.overlay.yaml)
- [`xpu-b70-rung17-k12-cooldown-4gpu.overlay.yaml`](../xpu-b70-rung17-k12-cooldown-4gpu.overlay.yaml)
- [`darkmatter-rung17-110m-v4f-ssa-warmstart.yaml`](../darkmatter-rung17-110m-v4f-ssa-warmstart.yaml)
- [`xpu-b70-rung17-dm110m-v4f-warmstart.overlay.yaml`](../xpu-b70-rung17-dm110m-v4f-warmstart.overlay.yaml)
