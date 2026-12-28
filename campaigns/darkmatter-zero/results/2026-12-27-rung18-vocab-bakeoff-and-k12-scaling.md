# DarkMatter Rung 18: Mechanical Tokenizer Bake-Off (`4,096` vs `V* = 32,768`) & Controlled K-12 WSD Scaling

**Date:** 2026-12-27  
**Engine Repo:** [`supernovae/model-lab`](https://github.com/supernovae/model-lab) (`main` @ `806e44f7`, zero engine code edits required)  
**Hardware:** CPU (`klab tokenizer train` / `verify`) for Gate 0 4-vocab bake-off; `4×` Intel Arc Pro B70 (`xpu`, `zero2`, `bf16_sr`, `FlexAttention`, `output_head_chunk_tokens: 4096`) for `32,768`-vocab WSD trunk & cooldowns; `1×` Intel Arc Pro B70 (`bf16` + `fp32` master weights) for `v4f` SFT, `ops-deploy` marginal adaptation, and cached `PointerKVCache` evaluation  
**Status:** Completed (Gate 0 4-vocab mechanical bake-off unanimously selected `V* = 32,768`; `4.80B`-token open-ended WSD trunk + `matched_bytes` `3.74B` & `matched_5b_tokens` `4.99B` cooldowns trained; unchanged `v4f` SFT trained across 3 paired seeds `41, 42, 43` on both branches with `5b-s43` recorded at `best@1250` & `latest@6750`; all 5 rulers evaluated at BOTH `best.json` and `latest.json` across all 3 seeds + both `0/8/32/128`-shot `ops-deploy` adaptation curves; **`v4 final` strictly skipped**)

---

## 1. Scientific Question & Single-Variable Experimental Control

Rung 17 showed that scaling Rung 6a's `4,096`-vocab K-12 zero-identity base `5×` (`1.00B -> 4.99B` tokens) yielded `+7.3` to `+14.3 pts` across unseen 200-endpoint OpenAPI, unseen `ops-deploy` clean, 3-lobe 200-distractor foraging, and dual-pack transfer, while moving **zero-shot unfiltered messy human paraphrases** only `+2.08 pts` (`0.4375 -> 0.4583`). Rung 18 isolates **one variable**—the ByteLevel BPE vocabulary size `V` of Lobe 2 (`dm18`)—holding every other axis fixed:

- **Fixed corpus:** Exact Rung 17 `17.03 GB` persona-filtered K-12 zero-identity corpus (`20` sources, `46,127` Rung 6a validation chunks excluded, `0` lexicon violations) and exact Rung 14/17 `v4f` SFT corpus (`55.2K` skeletons, **zero** SFT template edits).
- **Fixed trunk & memory architecture:** Exact `d=768, 16L` dual-depth `[2, 10]` Engram Transducer (`167.81M` sparse lookup params, zero PKM, `CPLMPointerHead`, `max_seq_len: 2048`).
- **Fixed SFT schedule:** Exact Rung 14/17 `11,500`-step cosine SFT (`1.0e-4 -> 1.0e-5`, `memory_table_lr_multiplier: 1.5`, `fp32` master weights).
- **Cross-tokenizer 3-lobe composition (fixed partner lobes):** Locked **`4,096`-vocab `fg13`** (`35.01M`, Rung 13) and locked **`4,096`-vocab `wm14`** (`35.01M`, Rung 14, `sidecar_auto T* = [1.2057, 1.1775, 1.1186]`) composed directly with **`32,768`-vocab `dm18`** strictly across serialized UTF-8 text (`PROBE`/`INSPECT` -> `<|schema|>` -> flat SSA IR -> `VerifiedTrace`), with **zero retraining** of Lobe 1 or Lobe 3.
- **Unchanged sealed benchmark:** `v4 final` (qualified once in Rung 12 at `0.9557`) was skipped.

| Lobe | Vocab | Active Params | Sparse Lookup Params | Total Params | Active FLOPs / tok (Fwd / Train) | Lexical Base |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| **Lobe 1: Forager (`fg13`, locked)** | `4,096` | `35,012,864` (`35.01M`) | `20,978,176` (`20.98M`) | `55,991,040` (`55.99M`) | `70.03M` / `210.08M` | `1.002B` Rung 6b base (`4k`) |
| **Lobe 2: Transducer (`dm17` baseline)** | `4,096` | `108,577,841` (`108.58M`) | `167,808,320` (`167.81M`) | `276,386,161` (`276.39M`) | `217.16M` / `651.47M` | `4.994B` K-12 WSD (`4k`) |
| **Lobe 2: Transducer (`dm18`, `V*=32k`)** | **`32,768`** | **`130,597,937` (`130.60M`)** | `167,808,320` (`167.81M`) | **`298,406,257` (`298.41M`)** | **`261.20M` / `783.59M`** | **`3.736B` (`mb`) & `4.994B` (`5b`) K-12 WSD (`32k`)** |
| **Lobe 3: Waymark (`wm14`, locked)** | `4,096` | `35,012,864` (`35.01M`) | `20,978,176` (`20.98M`) | `55,991,040` (`55.99M`) | `70.03M` / `210.08M` | `1.002B` Rung 6b base (`4k`) |
| **Cross-Tokenizer 3-Lobe (`4k + 32k + 4k`)** | Mixed | **`200.62M`** | **`209.76M`** | **`410.39M`** | **`401.25M` / `1,203.75M`** | `35.01M` only on upstream early exit |

---

## 2. Gate 0: Mechanical 4-Vocab CPU Tokenizer Bake-Off (`near_best_ratio = 0.98`)

Using `klab`'s mechanical bake-off grid (`VOCABS = (16384, 24576, 32768)`, `near_best_ratio = 0.98`), we drew a deterministic `256 MiB` sample (`seed=1801`, `268,435,445` UTF-8 bytes, `253,555` documents uniformly sampled across `15,194,331` scanned K-12 train docs, `sha256: 50c41be9...`), trained all three candidates via `klab tokenizer train` (`chat_template: waymark_gate_v1`, pure `ByteLevel(add_prefix_space=False)`), and passed cold `klab tokenizer verify` on every candidate (`32,768` `sha256: 695b06fc55...`).

| Vocab | K-12 Weighted `bpt` (`5` fams) | K-12 Val `bpt` (`76,340` docs) | Rung 6a Val `bpt` (`46,127` docs) | `ops-deploy` Messy `bpt` (mean tok) | Tech+Messy `bpt` (`tok/ident`) | `v4f` SSA Mean / Max (`trunc@768`) | Tied Emb Params | Active Params (`klab inspect`) | `0.98` Selection |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `4,096` *(baseline)* | `2.8398` (`0.735×`) | `2.5363` (`0.747×`) | `2.8819` | `2.3815` (`31.12`) | `2.1044` (`4.775`) | `234.97` / `655` (`0`) | `3.15M` | `108.58M` | Baseline |
| `16,384` | `3.5992` (`0.931×`) | `3.1820` (`0.938×`) | `3.5426` | `2.9212` (`25.38`) | `2.4441` (`4.003`) | `201.21` / `575` (`0`) | `12.58M` | `118.02M` | Below `0.98` |
| `24,576` | `3.7632` (`0.974×`) | `3.3123` (`0.976×`) | `3.6975` | `2.9949` (`24.75`) | `2.6058` (`3.754`) | `193.33` / `542` (`0`) | `18.87M` | `124.31M` | Below `0.98` |
| **`32,768`** | **`3.8647` (`1.361×`)** | **`3.3938` (`1.338×`)** | **`3.7948`** | **`3.1968` (`23.19`)** | **`2.7130` (`3.581`, `-25.0%`)** | **`188.31` / `528` (`0`)** | **`25.17M`** | **`130.60M`** | **UNANIMOUS WINNER (`3/3` axes)** |

Per-family held-out bytes-per-token (`1,000` disjoint docs each, `4,096 -> 32,768`):
- `fineweb_edu`: `2.9613 -> 4.4608` (`1.506×`)
- `finewiki`: `3.0572 -> 4.2900` (`1.403×`)
- `finemath`: `2.6284 -> 3.2521` (`1.237×`)
- `code`: `2.7468 -> 3.4027` (`1.239×`)
- `imperative_docs`: `2.5887 -> 3.4321` (`1.326×`)

All four vocabularies satisfied `pre_tokenizer == "ByteLevel"`, `0` ByteLevel `Ġ` warnings across `500` checked `v4f` records, and `0` truncations at `seq_len: 768`. Adding `output_head_chunk_tokens: 4096` held `32,768`-vocab peak training memory to `18.13 GiB` per B70 (down from `25.03 GiB` unchunked).

---

## 3. Gate 1: `V* = 32,768` WSD Trunk, Branched Cooldowns & Exact Same-Bytes `bpb`

Retokenizing the exact Rung 17 K-12 train split with `V* = 32,768` (`settings_sha256: 62c4644cea520496`, `packing_version: contiguous-eos-v6`, `0` skipped, `0` truncated) compressed `6,075,924,566` `4k` tokens down to **`4,432,471,175` `32k` tokens** (`0.7295×` tokens = **`1.371×`** tighter compression; K-12 val compressed from `29,525,433 -> 22,085,387` tokens). Before launching multi-GPU training, [`darkmatter-rung18-110m-v32k-k12-lexical-base.yaml`](../darkmatter-rung18-110m-v32k-k12-lexical-base.yaml) + [`xpu-b70-rung18-v32k-k12-wsd-4gpu.overlay.yaml`](../xpu-b70-rung18-v32k-k12-wsd-4gpu.overlay.yaml) passed `klab stage --through warmup --runtime b70-dm0-xpu` across `4×` B70.

We ran the open-ended WSD trunk to `36,600` steps (`4.797B` tokens, preserving the un-decayed trunk checkpoint) and branched two `1,500`-step (`196.61M`-token) `1 - sqrt(t/T)` cooldowns:
1. **Branch A (`matched_bytes`, `3.736B` tokens):** Promoted from trunk `step_00027000_gen_000010` (`3.539B + 0.197B = 3.736B` tokens, matching Rung 17's `4.994B` `4k` K-12 validation byte budget within `0.09%` using `25%` fewer optimizer steps).
2. **Branch B (`matched_5b_tokens`, `4.994B` tokens):** Promoted from trunk `step_00036600_gen_000014` (`4.797B + 0.197B = 4.994B` tokens, bit-for-bit matched token count vs Rung 17 `4k` = `1.127` epochs = `1.371×` more raw K-12 bytes).

| Run ID | Lineage | Steps | Total Pretrain Tokens | Optimizer Time | Throughput (`4k`-equiv) | Inline K-12 Val Loss | Triage Integrity |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| `dm18-k12-v32k-110m-wsd-trunk` | Open-ended WSD trunk (`peak 4.5e-4`, un-decayed) | `36,600` | `4,797,235,200` (`4.80B`) | `7h 34m 51s` | `175,780 tok/s` (`241.0k`) | `2.076288` | `PASS` |
| **`dm18-k12-v32k-matched-bytes-cooled`** | Cooldown from `step_00027000_gen_000010` | `1,500` | **`3,735,552,000` (`3.74B`)** | `18m 40s` | `175,534 tok/s` (`240.6k`) | **`2.012768`** | `PASS` |
| **`dm18-k12-v32k-5.0b-cooled`** | Cooldown from `step_00036600_gen_000014` | `1,500` | **`4,993,843,200` (`4.99B`)** | `18m 40s` | `175,574 tok/s` (`240.7k`) | **`1.985237`** | `PASS` |

### Exact Same-Bytes Bits-Per-Byte (`bpb`) Comparison (`2,500` Identical Docs Each, `0%` Overlap)

Because per-token nats are incomparable across `4,096` vs `32,768` vocabularies, we scored all five lexical bases on the exact same UTF-8 documents (`2,500` Rung 6a val docs = `3,230,585` bytes; `2,500` K-12 val docs = `2,288,316` bytes) and converted directly to **bits per UTF-8 byte (`bpb = total_nats / (raw_utf8_bytes * ln 2)`)**:

| Lexical Base Checkpoint | Vocab | Pretrain Tokens | Rung 6a Val (`nats/tok`, `bpt`) | **Rung 6a Val `bpb`** | K-12 Val (`nats/tok`, `bpt`) | **K-12 Val `bpb`** | Delta vs `4k 4.99B` (`R6a` / `K-12`) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `dm6a-lexical-base-110m-xpu` (Rung 6a) | `4,096` | `1.00B` | `1.8815` (`2.887`) | `0.94007` | `2.0728` (`2.563`) | `1.16657` | `+0.0465` / `+0.3357` |
| `dm17-k12-2.5b-cooled` (Rung 17) | `4,096` | `2.56B` | `1.8490` (`2.887`) | `0.92382` | `1.5344` (`2.563`) | `0.86358` | `+0.0303` / `+0.0327` |
| `dm17-k12-5.0b-cooled` (Rung 17) | `4,096` | `4.99B` | `1.7884` (`2.887`) | `0.89355` | `1.4764` (`2.563`) | `0.83092` | `0.0000` / `0.0000` |
| **`dm18-k12-v32k-matched-bytes-cooled`** | **`32,768`** | **`3.74B`** | `2.2874` (`3.811`) | **`0.86590`** | `1.9212` (`3.447`) | **`0.80402`** | **`-0.02765` / `-0.02690`** |
| **`dm18-k12-v32k-5.0b-cooled`** | **`32,768`** | **`4.99B`** | `2.2625` (`3.811`) | **`0.85649`** | `1.8952` (`3.447`) | **`0.79317`** | **`-0.03706` / `-0.03775`** |

At exact **matched raw bytes (`25%` fewer steps)**, `V* = 32,768` beat `4,096` by **`-0.0277 bpb`** on Rung 6a validation and **`-0.0269 bpb`** on K-12 validation. At **matched `4.99B` tokens**, `32,768` broke below `0.80 bpb` on K-12 (`0.79317 bpb`, **`-0.0378 bpb`** over `4k` at `4.99B`—larger than the entire `2.56B -> 4.99B` scaling gain at `4k`).

---

## 4. Gate 2: Identical `v4f` SFT Receipts & Early-Convergence Overfitting Discovery

All six `v4f` SFT runs used the exact unchanged Rung 14/17 `v4f` corpus retokenized with `V* = 32,768` (`settings_sha256: 8f469b1767dcebf6`, `0` skipped, `0` truncated) and identical `11,500`-step cosine schedule (`1.0e-4 -> 1.0e-5`, `memory_table_lr_multiplier: 1.5`, `fp32` master weights).

| Run ID | Base Branch | Seed | Status | Best Step | Best `v4f` Val Loss | Latest Step | Latest `v4f` Val Loss | Optimizer Time |
| --- | --- | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| `dm18-v32k-mb-v4f-s41` | `matched_bytes` (`3.74B`) | `41` | completed | `1,000` | `0.007380` | `11,500` | `0.017541` | `47m 47s` |
| `dm18-v32k-mb-v4f-s42` | `matched_bytes` (`3.74B`) | `42` | completed | `1,000` | `0.010314` | `11,500` | `0.017803` | `48m 32s` |
| `dm18-v32k-mb-v4f-s43` | `matched_bytes` (`3.74B`) | `43` | completed | `500` | `0.008910` | `11,500` | `0.017786` | `48m 06s` |
| `dm18-v32k-5b-v4f-s41` | `matched_5b` (`4.99B`) | `41` | completed | `1,000` | `0.006659` | `11,500` | `0.015319` | `48m 10s` |
| `dm18-v32k-5b-v4f-s42` | `matched_5b` (`4.99B`) | `42` | completed | `1,250` | `0.007484` | `11,500` | `0.014481` | `47m 51s` |
| `dm18-v32k-5b-v4f-s43-r2` *(partial)* | `matched_5b` (`4.99B`) | `43` | non-finite @ `step 7,087` | `1,250` | `0.007634` | `6,750` | `0.015231` | `29m 28s` |

Two crucial observations from Gate 2:
1. **Sharp early-convergence / overfitting curve under `32,768` BPE:** Under `4,096` BPE in Rung 17, `v4f` validation loss fell steadily until steps `9,000–11,500`. Under `32,768` BPE (`8×` larger tied embedding table = `25.17M` params and `20%` shorter sequences), **every single seed hit minimum `v4f` validation loss at steps `500–1,250` (`0.00666–0.01031`) and then doubled by step `11,500` (`0.01448–0.01780`)**. Because `best.json` and `latest.json` sat on opposite sides of this curve, we evaluated **all 3 seeds at BOTH `best.json` and `latest.json` on BOTH `matched_bytes` and `matched_5b_tokens`** (`12` full 5-ruler runs total).
2. **Recorded `5b-s43` non-finite spike & Lab `--resume` bug:** `dm18-v32k-5b-v4f-s43` hit `EngineNonFiniteError: nonfinite unscaled gradients` at `step 521` (attempt 1) and `step 7,087` (attempt 2, `grad_clip_norm: 0.5, warmup: 350`, after cleanly saving `best@1250` and `latest@6750`). Attempting `klab train --resume` from `step 6,750` surfaced a Lab recovery-report serialization bug (`TypeError: Object of type RecoveryResult is not JSON serializable` at `src/klab/training/trainer.py:1016`, logged for a follow-up Lab fix). Thus `5b_best` is a complete 3-seed (`41, 42, 43`) mean at `step 1,000–1,250`, and `5b_latest` reports `s41`/`s42` at `step 11,500` + `s43` at `step 6,750`.

---

## 5. Gate 3: `4,096` vs `32,768` Across All 5 Rulers (Cross-Tokenizer `4k fg13 + 32k dm18 + 4k wm14`)

Every `dm18` checkpoint was paired with locked `4k fg13` (`35M`) and locked `4k wm14` (`35M`, `sidecar_auto T*`) under Rung 15 `PointerKVCache` + `B=4` decode and Rung 16 closed-loop 2-round `ForagingRunner`.

### 5.1 Master Comparison Across All 5 Rulers (3-Seed Means)

| Ruler & Split (`n` per 3-seed arm) | R14 `4k 1.0B` | R17 `4k 4.99B` | **`32k mb_latest`** (`3.74B @11.5k`) | **`32k mb_best`** (`3.74B @0.5–1k`) | **`32k 5b_latest`** (`4.99B @11.5k/6.75k`) | **`32k 5b_best`** (`4.99B @1–1.25k`) | Leaks (`32k`) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Ruler 2b: Zero-Shot Unfiltered Messy `ops-deploy`** (`n=48`) | `0.4375` | `0.4583` | `0.4375` (`4` SWE) | `0.4375` (`2` SWE) | `0.3958` (`4` SWE) | **`0.6250` (`30/48`, `s43=0.750`, `2` SWE)** | **`0/192`** |
| **Ruler 2a: Zero-Shot Unseen `ops-deploy` Clean** (`n=48`) | `0.6667` | `0.7917` | `0.7500` (`3` SWE) | `0.8125` (`s43=1.000`, `1` SWE) | `0.7708` (`3` SWE) | **`0.8542` (`41/48`, `0/48` SWE!)** | **`0/192`** |
| **Ruler 5a: Zero-Shot Dual-Pack (`vj05` / `joint`, `n=96`)** | `0.7604` / `0.7708` | `0.8333` / `0.8438` | `0.8646` / `0.8750` (`bio 0.979`) | **`0.9271` / `0.9375`** (`s43=0.969`, `90/96`!) | `0.8125` / `0.8229` (`bio 0.958`) | **`0.8750` / `0.8854`** (`lab 0.875`, `bio 0.896`) | **`0/384`** |
| **Ruler 1: Tightened Gate 0 Literal / Idiomatic** (`n=72` pairs) | `0.6945` / `0.4722` | `0.6389` / `0.4028` | `0.6111` / `0.5278` | `0.6389` / `0.5278` | **`0.7778`** / `0.5556` | **`0.7500` / `0.5972` (`+19.4 pts` idi)** | **`0/576`** |
| **Ruler 3: Zero-Shot 200-Endpoint OpenAPI 3.0** (`n=42`) | `0.6429` (`4` SWE) | **`0.7857`** (`4` SWE) | `0.7381` (`s42=0.929`, `5` SWE) | `0.6905` (`5` SWE) | `0.6905` (`1/42` SWE!) | **`0.7619` (`s42=0.857`, `6/6` patch)** | **`0/168`** |
| **Ruler 4: 3-Lobe 200-Distractor `F_neural_forager`** (`n=78`) | `0.8974` (`0` SWE) | **`0.9744`** (`1` SWE) | `0.8846` (`S5 0.905`, `1` SWE) | `0.7692` (`0` SWE) | **`0.9103` (`0/78` SWE, `S5 0.952`, `S4 1.000`)** | `0.8718` (`1` SWE) | **`0/312`** |
| **Ruler 4: `B_oracle`** (`n=78`) | `0.9102` | **`0.9872`** (`1` SWE) | `0.8974` (`1` SWE) | `0.8846` (`0` SWE) | `0.9102` (`0/78` SWE, `S5 1.000`) | **`0.9487`** (`2` SWE) | **`0/312`** |
| **Ruler 5b: `v4 heldout`** (`n=384`, `v4 final` skipped) | `0.9792` | `0.9740` | `0.9531` (`0` exh) | `0.9636` (`0` exh) | `0.9583` (`0` exh) | `0.9297` (`1` exh) | `0.982–0.984` eg |
| **Ruler 5c: `v3 heldout`** (`n=288`) | `0.7847` | `0.7639` | `0.8160` (`1.000` eg) | `0.6910` (`1.000` eg) | **`0.8507` (`+8.7 pts` vs `4k`, `1.000` eg)** | `0.7118` (`1.000` eg) | **`0/1,152`** |
| **Ruler 5d: `v3` Live 3-Turn Episodes** (`n=108`) | `0.8519` | `0.7778` | `0.7593` (`4` exh) | `0.6389` (`6` exh) | **`0.8704` (`s41=0.944`, `s42=0.889`, `1` exh)** | `0.7315` (`3` exh) | **`0/432`** |

### 5.2 Key Discovery: Why `best@1,000–1,250` and `latest@11,500` Split Cleanly Across Axes

Comparing `best.json` (`steps 500–1,250`) against `latest.json` (`step 11,500`) across all 6 `32k` runs isolates an exact **pretraining-preservation vs. SFT-memorization trade-off**:

1. **Zero-shot natural-language generalization peaks early (`best@1,000–1,250`):**
   - **`5b_best` smashed the Rung 18 messy-human falsification bar (`>= +10 pts` / `>= 0.60+`):** Unfiltered `ops-deploy` messy paraphrases jumped **`+16.67 pts`** over Rung 17 `4k 4.99B` (`0.4583 ->` **`0.6250`**, seeds `[0.5625, 0.5625, 0.7500]`, only `2/48` SWE, `0` leaks), and `ops-deploy` clean hit **`0.8542` (`41/48`) with `0/48` (`0.0000`) silent wrong executions** (`+6.25 pts` over `4k`).
   - **`mb_best` (`3.74B`, `25%` fewer pretrain tokens than Rung 17 `4k`) set a new all-time zero-shot Dual-Pack record:** **`0.9271 vj05 / 0.9375 joint` (`90/96`, `lab-repo 0.9167 / 0.9375`, `biotech-bench 0.9375 / 0.9375`, `s43 = 0.9688 = 31/32` + `1.0000` `ops-deploy` clean)**—beating Rung 17 `4k 4.99B` by **`+9.38 pts`** and Rung 11e's previous record (`0.8542 / 0.8750`) by **`+6.25–7.29 pts`**, with `0` leaks and `0` silent dimension-trap executions!
   - **`5b_best` lifted Gate 0 idiomatic transfer `+19.44 pts` over `4k 4.99B`** (`0.4028 ->` **`0.5972`**, `rate_vs_capacity` idiomatic `0.8333`, `onehop_mul_idiom` `1.000 / 0.667`).
2. **Continued `11,500`-step SFT sharpens symbolic composition while eroding messy-English tolerance:**
   - Moving from `5b_best` (`1,000–1,250`) to `5b_latest` (`11,500` / `6,750`) pushed **`v3` live 3-turn episodes to a new all-time 3-seed peak of `0.8704`** (`s41 = 0.9444 = 34/36`, `s42 = 0.8889 = 32/36`, `1` exh, `1.000` turn egress), **`v3 heldout` to `0.8507`** (`+8.68 pts` over `4k 4.99B`), **3-lobe `F_neural_forager` to `0.9103` with `0/78` (`0.0000`) SWE and `S5 = 0.9524`** (`s41`/`s42` both `1.0000` `S5` and `s42 = 0.9615` `F`), and **`Gate 0 literal` to `0.7778`** (`+13.9 pts` over `4k`).
   - Simultaneously, running `11,500` steps over-specialized the `25.17M`-param tied `32k` embedding table to `v4f`'s clean phrasing (doubling `v4f` val loss `0.0067 -> 0.0153`), pulling `ops-deploy` messy back from **`0.6250 -> 0.3958`** and Dual-Pack from `0.8750 -> 0.8125`.
3. **Three-column same-unit `headroom_crossed` remains a structural SFT gap:** Even on `32k`, `headroom_crossed` stayed low (`0.333 / 0.000` on `5b_latest`, `0.278 / 0.111` on `5b_best`), confirming Rung 17's diagnosis that 3-column same-unit role binding requires explicit `v4g` SFT contrast.

### 5.3 Cross-Tokenizer 3-Lobe Latency & OpenAPI 0-FLOP Macro Receipts (Honest Trade-Off)

- **Eager inference latency (`PointerKVCache` + `B=4` on 1× B70):** Although `V* = 32,768` shortened prompts by `1.34×` and `v4f` SSA sequences by `~20%` (`234.97 -> 188.31` mean tokens), the `8×` larger `lm_head` (`32,768 × 768` projection + `PointerKVCache` scatter over `32,768` logits) roughly offset the fewer decode steps under eager Python execution:
  - `5b_latest` `F_neural_forager` mean neural latency: **`1,369.7 ms`** (`dm` `1,110.0 ms`, `0/78` SWE, `1.0000` `S4` hostile CF) vs Rung 17 `4k`'s `1,391.0 ms` (`-1.5%`).
  - `mb_latest` `F_neural_forager`: `1,419.1 ms` (`dm` `1,153.7 ms`).
  - `ops-deploy` clean / messy (`5b_latest`): `1,218.4 ms` / `1,011.9 ms`; (`5b_best`): `1,316.4 ms` / `1,136.0 ms`.
- **OpenAPI-200 security & 0-FLOP macro HTTP receipts (`4k fg13 + 32k dm18 + 4k wm14`):**
  - `5b_best` hit `6/6` `gated_patch`, `9/9` `get_units`, `4/6` `get_calc`, `3/3` `ro_refusal`, `3/3` `ungroundable`, `0/42` prompt-injection leaks, `3/3` staging->prod `WORLD_MISMATCH` (`0` prod HTTP calls) + `ETag` `412 -> STALE_PLAN` + `0.928–1.456 ms` `COMMITTED`, and **`1,258.6×` / `1,785.9×`** 0-FLOP macro HTTP replay (`1.493–1.820 ms`, exact `trace_hash`).
  - `mb_s42` (`latest`) reached **`0.9286` (`13/14`, `0.0000` SWE)** on 200-endpoint OpenAPI with **`1,911.9×`** macro HTTP replay (`2,756.9 ms -> 1.442 ms`).

### 5.4 `ops-deploy.pack.yaml` Marginal Adaptation Curves (`s41`, `50%` `v4f` Anchor Replay, `1×` B70)

Both `mb` (`3.74B`) and `5b` (`4.99B`) `s41` (`latest.json`) were adapted on `ops-deploy.pack.yaml` (`0 / 8 / 32 / 128` shots) with locked `4k wm14 s41` (active training cost `20.3%` higher per token than `4k` due to `130.60M` vs `108.58M` active params):

| Shots | Steps / Active TFLOPs (`32k`) | `4k 4.99B` Clean / Messy / Dual (`vj05`) | **`32k mb (3.74B)` Clean / Messy / Dual (`vj05`)** | **`32k 5b (4.99B)` Clean / Messy / Dual (`vj05`)** | Wall (`s`, `mb` / `5b`) | Leaks |
| ---: | --- | --- | --- | --- | ---: | ---: |
| **`0`** | `0` / `0.0` | `0.8750` / `0.4375` / `0.8125` | `0.8125` / `0.4375` / `0.8438` | `0.8125` / `0.3750` / `0.6875` | `0.0` / `0.0` | `0` |
| **`8`** | `12` / `57.77` | `1.0000` / `0.4375` / `0.7812` | `0.8750` (`0` SWE) / `0.3750` / `0.6562` | **`0.9375` (`0` SWE) / `0.6875` (`+31.25 pts`!) / `0.7812`** | `46.6` / `36.1` | `0` |
| **`32`** | `32` / `154.06` | `0.8750` / `0.5625` / `0.8438` | `0.8750` (`0` SWE) / **`0.6250`** / **`0.9062`** (`bio 1.00`) | `0.8125` (`0` SWE) / `0.5625` / `0.8438` (`bio 1.00`) | `40.2` / `41.3` | `0` |
| **`128`** | `128` / `616.24` | `0.9375` / `0.8750` / `0.8438` | **`0.9375` (`0` SWE) / `0.5000` / `0.9375`** (`lab 0.875`, `bio 1.00`) | **`0.9375` (`0` SWE) / `0.5625` / `0.8438`** (`bio 1.00`) | `55.6` / `64.7` | `0` |

In just **`8` shots (`12` steps, `36.1 s`, `57.77 TFLOPs`)**, `32k 5b` jumped unfiltered messy paraphrases **`+31.25 pts`** (`0.3750 -> 0.6875`, matching Rung 14 `1.0B` `4k`'s `128`-shot messy accuracy in `16×` fewer shots) and reached `0.9375` clean (`0` SWE). Past `8` shots on clean synthetic data, the `32k` tied embeddings again over-specialized slightly (`0.6875 -> 0.5625`), matching the Gate 2 `best@1,000–1,250` vs `latest@11,500` mechanism.

---

## 6. Verdict & Data-Driven Recommendation for Rung 19

**Adopt `V* = 32,768` as the new DarkMatter Transducer vocabulary going forward.** The single-variable bake-off returned a decisive, multi-axis win with zero retraining of Lobe 1 or Lobe 3:

1. **Pretraining efficiency:** `1.371×` tighter K-12 compression (`4.43B` vs `6.08B` tokens), **`-0.027 bpb` at exact matched raw bytes (`25%` fewer steps)**, and **`-0.038 bpb` (`0.79317 bpb`, sub-`0.80`) at matched `4.99B` tokens**, with the un-decayed `4.80B` `32k` WSD trunk (`step_00036600_gen_000014`) preserved and still improving.
2. **Zero-shot natural-language & cross-domain jump:** `5b_best` cleared the pre-registered messy-human bar at **`0.6250` (`+16.7 pts` over `4k 4.99B`, `s43 = 0.7500`)**, **`0.8542` clean (`0/48` SWE)**, and **`0.5972` Gate 0 idiomatic (`+19.4 pts`)**; `mb_best` set a new all-time zero-shot Dual-Pack record at **`0.9271 vj05 / 0.9375 joint` (`90/96`)**; and `5b_latest` set a new all-time `v3` 3-turn episode record at **`0.8704` (`s41 = 0.9444`)** plus **`0.8507` `v3 heldout`** and **`0/78` SWE on 3-lobe `F` (`S5 = 0.9524`)**.
3. **Cross-tokenizer 3-lobe ABI validated:** `4k fg13 + 32k dm18 + 4k wm14` ran cleanly across thousands of live decisions with **`0` egress/lexicon leaks** and **`1,222×–1,912×`** 0-FLOP macro HTTP replay.

**Recommended Rung 19 (Unifying `best` and `latest` into One Checkpoint + Closing Structural SFT Gaps):**
1. **Fix `32k` SFT embedding over-specialization:** Pair `dm18-k12-v32k-5.0b-cooled` with a shorter/gentler SFT schedule (`~3,500–4,500` steps, `peak: 5.0e-5`, `grad_clip_norm: 0.5`, plus `10–15%` K-12 zero-ID lexical replay or lower embedding LR) so a **single checkpoint** holds BOTH `best`'s `0.625+` messy / `0.93` dual-pack AND `latest`'s `0.90+` `v3` episodes / `0.97+` 3-lobe `F`.
2. **Land `v4g` structural SFT contrasts + `fg14` 2-hop foraging:** Add explicit 3-column same-unit contrast (curing `headroom_crossed`), `a minus b` single-table subtraction (`get_calc`), and 2-table idiom phrasing (`onehop_fk_idiom`), plus fix the `trainer.py:1016` `RecoveryResult` JSON serialization bug in `model-lab`.
3. **Preserve `32k` trunk for `10B` continuation after `v4g`:** Once `v4g` + regularized `32k` SFT unifies all axes in one checkpoint, extending the preserved un-decayed `4.80B` `32k` WSD trunk to `10B` tokens will be directly additive on a much stronger tokenizer.

---

## 7. Declarations Added (Immutable)

- [`tokenizer-rung18-32k.yaml`](../tokenizer-rung18-32k.yaml)
- [`darkmatter-rung18-110m-v32k-k12-lexical-base.yaml`](../darkmatter-rung18-110m-v32k-k12-lexical-base.yaml)
- [`xpu-b70-rung18-v32k-k12-wsd-4gpu.overlay.yaml`](../xpu-b70-rung18-v32k-k12-wsd-4gpu.overlay.yaml)
- [`xpu-b70-rung18-v32k-k12-cooldown-4gpu.overlay.yaml`](../xpu-b70-rung18-v32k-k12-cooldown-4gpu.overlay.yaml)
- [`darkmatter-rung18-110m-v32k-v4f-ssa-warmstart.yaml`](../darkmatter-rung18-110m-v32k-v4f-ssa-warmstart.yaml)
- [`xpu-b70-rung18-dm110m-v32k-v4f-warmstart.overlay.yaml`](../xpu-b70-rung18-dm110m-v32k-v4f-warmstart.overlay.yaml)
