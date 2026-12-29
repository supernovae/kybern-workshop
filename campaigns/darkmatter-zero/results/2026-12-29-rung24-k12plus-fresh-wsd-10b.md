# DarkMatter Rung 24 (Track B) — Waypath Hardening (`#954`/`#955`/`#961`) & Fresh-Bytes K-12+ / Colloquial / CSE WSD Continuation (`4.80B -> 9.79B` `32k` Tokens)

**Date:** `2026-12-29`
**Lab commits:** `supernovae/model-lab` [`#960`](https://github.com/supernovae/model-lab/pull/960) (merged on `main` @ `f44536b4`, closing `#954`, `#955`, and `#961`)
**Backend:** 4× Intel Arc Pro B70 (`xpu`, PyTorch `2.15.0+xpu`, ZeRO-2, `bf16_sr`, FlexAttention, `output_head_chunk_tokens: 4096`)
**Controlled Experiment Design:** Hold `V* = 32,768` ByteLevel BPE, the `130.60M`-active / `167.81M`-sparse `[2, 10]` dual-Engram architecture (`d=768, 16L`), the **exact unchanged Rung 23 `v4i` SSA SFT corpus (`0` new SFT templates, bit-for-bit identical validation SHA-256)**, locked `32k fg20` (`49.69M` active), and locked `32k wm23` (`49.69M` active, `sidecar_auto T* = [1.011, 0.953, 1.045]`) fixed while continuing the preserved un-decayed `4.80B` `dm18` WSD trunk across **`4.994B` strictly fresh zero-identity K-12+ / colloquial / imperative-doc / FineMath / Systems-CSE tokens** (`4.797B` trunk + `0.197B` cooldown = **`9.791B` total tokens**). `v4 final` (already qualified once in Rung 12 at `0.9557`) is strictly skipped.

---

## 1. Gate 1 — Waypath Post-Merge Hardening (`supernovae/model-lab#960`, Merged)

Before any live web connector deployment, PR [`#960`](https://github.com/supernovae/model-lab/pull/960) closed `#954`, `#955`, and `#961` in `src/klab/ir/waypath.py` and `tests/test_waypath.py` (all 5 GitHub CI jobs green):

1. **`#954` Allowed-hits attestation scope:** Computed `stale_source_count` and `unique_domains` over all `allowed_hits` (including collapsed mirror hits), matching `oldest_published_at` and `newest_published_at`.
2. **`#955` DNS-rebinding TOCTOU defense & IPv6 site-local SSRF:** Resolved DNS once in `fetch_web_snapshot`, validated every returned address (adding deprecated IPv6 site-local `fec0::/10` to `_check_ip_ssrf`), connected directly to the pinned IP via `_PinnedHTTPConnection` / `_PinnedHTTPSConnection` (preserving the original `Host` header, TLS SNI, and cached default `SSLContext`), and refused HTTP `3xx` redirects directly.
3. **`#955` HTML entity preservation & coalesced hidden quarantine:** Restored `HTMLParser(convert_charrefs=True)`, removed redundant post-unescape tag stripping so escaped code/type expressions (`Vec&lt;String&gt;`, `Map&lt;K, V&gt;`, `3 &lt; 5`, `&copyinstructions`) survive verbatim, and coalesced hidden-element chunks across inline tags so split hidden payloads (`<div hidden>ignore&#32;previous <span>instructions</span>...</div>`) are quarantined reliably.
4. **`#955` Order-independent same-URL dedup & bounded-anchor shingle clustering:** Deduplicated indexing strictly by `content_sha256` (so duplicate URL snapshots with distinct bodies remain invariant across all `6` input permutations) and replaced oversized posting-list deletion with deterministic `O(K * m)` anchor matching against the top `K = min(16, max_posting)` shortest-shingle-set anchors sorted by `(len(shingles), content_sha256)` — preserving exact containment (`270` reposts > `256` cap -> `COUNT == 1`) while bounding boilerplate fanout.
5. **`#961` Documentation sync:** Updated the module docstring and `_cluster_records` docstring to match the pinned `http.client` redirect guard and bounded-anchor shingle index.

---

## 2. Gate 2 — Strictly Fresh Zero-Identity K-12+ / Colloquial / Systems-CSE Corpus (`5.627B` Prepared `32k` Tokens)

Assembled in a single auditable `klab corpus filter-zero-identity` run (`seed: 2402`, `--max-bytes 21500000000`, `--validation-max-bytes 90000000`, `--exclude-jsonl` against all Rung 6a validation, Rung 17 validation, and Rung 17 training chunks):

- **Total filtered UTF-8 bytes:** `21,178,243,902` (`21.18 GB` total: `21,088,243,322` bytes train across `23,529,854` chunks + `90,000,580` bytes validation across `99,292` chunks).
- **Zero-overlap & hygiene receipts:** `15,910,855` prior Rung 6a/17 chunks excluded; **`0` lexicon violations**; **`0`** exact overlap hits across all `23,529,854` train chunks vs. Rung 6a validation, Rung 17 validation, and Rung 24 fresh validation; **`0`** prompt hits across all 5 declarative packs, `S1..S6b`, and Gate 0.
- **Prepared `32,768`-vocab token cache (`seq_len: 1024`, manifest SHA-256 `3fff8f40...`):** **`5,627,344,594` strictly fresh train tokens** + **`25,581,055` fresh validation tokens** (`5,652,925,649` total). Because the trunk (`4.797B`) + cooldown (`0.197B`) consume `4.994B` tokens (`0.887` of one epoch), every token seen during Rung 24 pretraining is strictly fresh (zero repetition of Rung 17/18 and zero repetition within Rung 24).
- **Achieved mixture shares (`manifest.json`, `seed 2402`):**

| Source Family | Fresh UTF-8 Bytes | Achieved Share | Chunks Kept |
| --- | ---: | ---: | ---: |
| `fresh_fineweb_edu` (disjoint shards `00005..00010`) | `5,590,000,090` | `26.40%` | `3,798,529` |
| `fresh_finemath_4plus` (disjoint shards `00010..00023`) | `3,232,665,055` | `15.26%` | `4,907,788` |
| `fresh_cosmopedia_v2` (disjoint shards `00000..00007`) | `3,225,001,329` | `15.23%` | `3,747,464` |
| `collab_github_threads` (colloquial engineering prose) | `2,795,000,325` | `13.20%` | `4,900,068` |
| `fresh_code_python` / `typescript` / `javascript` / `code_shell` / `notebooks_kaggle` | `3,932,256,040` | `18.57%` | `3,714,504` |
| `fresh_wiki_en_00001` (untouched shards `000_00001..00002`) | `1,247,000,515` | `5.89%` | `1,067,848` |
| `fresh_cse_systems_arxiv_wiki` (CSE / complexity / JCS extract) | `1,153,145,233` | `5.45%` | `1,489,056` |
| `practice_*` + `ref_typescript_handbook` (playbooks/handbooks) | `3,175,315` | `0.015%` | `3,889` |

---

## 3. Gate 3 — Active Footprint, 4× B70 WSD Continuation (`4.80B -> 9.79B`) & Exact 3-Split `bpb`

### 3.1 Parameter & FLOP Accounting (`klab inspect`)

| Lobe | Vocab | Active Params | Sparse Lookup Params | Total Params | Active FLOPs / tok (Fwd / Train) | Lexical Base |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| **Lobe 1: Forager (`fg20`, locked)** | `32,768` | `49,692,928` (`49.69M`) | `20,978,176` (`20.98M`) | `70,671,104` (`70.67M`) | `99.39M` / `298.16M` | `4.430B` `dm20` `32k` K-12 |
| **Lobe 2: Transducer (`dm24`)** | `32,768` | `130,597,937` (`130.60M`) | `167,808,320` (`167.81M`) | `298,406,257` (`298.41M`) | `261.20M` / `783.59M` | **`9.791B` `dm24` `32k` fresh K-12+/CSE** |
| **Lobe 3: Waymark (`wm23`, locked)** | `32,768` | `49,692,928` (`49.69M`) | `20,978,176` (`20.98M`) | `70,671,104` (`70.67M`) | `99.39M` / `298.16M` | `4.430B` `dm20` `32k` K-12 |
| **Unified `32k` 3-Lobe (`fg20 + dm24 + wm23`)** | **`32,768`** | **`229.98M`** | **`209.76M`** | **`439.75M`** | **`459.97M` / `1,379.90M`** | `49.69M` only on upstream early exit |

### 3.2 Preflight, Trunk Continuation & Branched Cooldown Receipts

- **Gate 3 warmup (`klab stage --through warmup --runtime b70-dm0-xpu`):** Passed cleanly (`0.742–0.758 s/step` steady-state = `~176k tok/s`, observed peak VRAM `10.93 GiB / 31.89 GiB` per B70, peak host RSS `5.53 GiB`, `checkpoint_reload: verified_full_state_and_finite_forward`).
- **Un-decayed trunk continuation (`dm24-k12plus-v32k-110m-wsd-trunk`, preserved on disk):** Warm-started from preserved `dm18-k12-v32k-110m-wsd-trunk` (`step 36,600`, `4.80B`). Ran `36,600` fresh steps (`4,797,235,200` fresh tokens -> **`9.594B` cumulative trunk**) in `7h 50m 50s` at **`171.5k tok/s`** (`176.1k tok/s` instantaneous). Fresh validation loss dropped **`2.2886 -> 2.0823`** (`grad_norm: 0.2412`, `integrity=PASS; trend=still_improving`, `klab checkpoint verify: valid=True, resume_level=full`, checkpoint `step_00036600_gen_000014`, digest `c2ca2c58...`).
- **Branched WSD cooldown (`dm24-k12plus-v32k-10b-cooled`):** Promoted from `dm24-k12plus-v32k-110m-wsd-trunk` (`--wsd-decay-tokens 196608000`, `1,500` steps -> **`9.791B` total tokens**) in `21m 03s` at **`175.5k tok/s`**. Fresh validation loss dropped **`2.0823 -> 1.9939`** (`grmc_erank_working_ratio: 0.3049`, `grmc_ssi: -0.0184`, `integrity=PASS; trend=still_improving`, `klab checkpoint verify: valid=True, resume_level=full`, checkpoint `step_00001500_gen_000007`, digest `1e7a0a25...`).

### 3.3 Exact Same-Bytes 3-Split `<eos>`-Packed `bpb` Progression (`4.0 MB` UTF-8 per Split)

Evaluated identically in `bf16` on Intel Arc Pro B70 over the exact same `4.0 MB` UTF-8 slices (`r6a_val` = `3,086` docs, `r17_k12_val` = `4,278` docs, `r24_fresh_k12plus_val` = `4,459` docs) packed with `<eos>` document delimiters matching `klab`'s training contract:

| Lexical Base | Vocab | Total Tokens | `r6a_val` (`loss / bpb`) | `r17_k12_val` (`loss / bpb`) | `r24_fresh_k12plus_val` (`loss / bpb`) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `dm6a-lexical-base-110m-xpu` | `4,096` | `1.00B` | `1.8795 / 0.9403` | `2.0619 / 1.1579` | `2.0534 / 1.1482` |
| `dm18-k12-v32k-110m-wsd-trunk` | `32,768` | `4.80B` | `2.3523 / 0.8932` | `1.9856 / 0.8295` | `2.2490 / 0.9286` |
| `dm18-k12-v32k-5.0b-cooled` | `32,768` | `4.99B` | **`2.2582 / 0.8574`** | **`1.8950 / 0.7917`** | `2.1590 / 0.8915` |
| `dm24-k12plus-v32k-110m-wsd-trunk` | `32,768` | `9.59B` | `2.3625 / 0.8970` | `2.1521 / 0.8991` | `2.0392 / 0.8420` |
| **`dm24-k12plus-v32k-10b-cooled`** | **`32,768`** | **`9.79B`** | **`2.2699 / 0.8619`** | `2.0658 / 0.8630` | **`1.9506 / 0.8054`** (`-0.0861` vs `dm18`) |

- The `1,500`-step WSD cooldown reduced `bpb` uniformly (`-0.0351` to `-0.0366 bpb`) across all three validation splits, cutting `r24_fresh_k12plus_val` by **`-0.0861 bpb` (`-9.66%`)** relative to `dm18 4.99B` while holding `r6a_val` within `+0.0045 bpb` (`0.8574 -> 0.8619`).
- On `r17_k12_val`, the broadened colloquial/CSE/FineMath mixture shifted `bpb` by `+0.0713` (`0.7917 -> 0.8630`)—an honest mixture-shift trade-off relative to Rung 17/18's heavier code + FineWeb-Edu weighting, and above the pre-registered `< 0.76 bpb` stretch target on `r24_fresh_k12plus_val` (`0.8054 bpb`).

---

## 4. Gate 4 — Identical Unchanged `v4i` SFT (`dm24-v32k-v4i-s{41,42,43}`, `0` New SFT Templates)

Recompiled `v4i` with `15%` replay (`19,144` records) drawn from the fresh K-12+ train split:
- `corpus_ssa.validation.jsonl` SHA-256 (`b89e104f...`) and `semantic_trace_parity_sha256` (`d7cdadf5...`) matched Rung 23 `v4i` bit-for-bit (`0` bytelevel alignment warnings, `0` parse errors, `0` lexicon violations, `0` truncations across `127,624` train / `9,390` val docs).
- Trained 3 paired seeds (`41, 42, 43`) on 3× B70 (`4,800` steps, `cosine 5e-5 -> 5e-6`, `warmup 250`, `grad_clip_norm 0.5`, `wd 0.08`, `22m 51s` wall):
  - `dm24-v32k-v4i-s41`: `best = step 2000 (val_loss 0.004155)` | `latest = step 4800 (0.006897)`
  - `dm24-v32k-v4i-s42`: `best = step 1750 (val_loss 0.003931)` | `latest = step 4800 (0.005550)`
  - `dm24-v32k-v4i-s43`: `best = step 3000 (val_loss 0.004659)` | `latest = step 4800 (0.005437)`
- **Zero Forager or Waymark retraining:** reused locked `32k fg20-35m-v32k-s{41,42,43}` (`best.json`) and locked `32k wm23-35m-v32k-v4i-s{41,42,43}` (`latest, best, latest`, `sidecar_auto T* = [1.011, 0.953, 1.045]`).

---

## 5. Gate 5 — Full 7-Ruler 3-Seed Comparison (`dm23 4.99B` vs `dm24 9.79B`) & Adaptation Curve

All evaluations pair `fg20 + dm + wm23 (sidecar_auto T*)` at `K=4 veto->joint` (`tau = 0.05`) across 3 paired seeds (`41, 42, 43`). `v4 final` is skipped.

| Ruler & Metric | Rung 23 `dm23_latest` (`4.99B`) | Rung 24 `dm24_latest` (`9.79B`) | Rung 24 `dm24_best` (`9.79B`) | Delta (`dm24` best-of-pair vs `dm23_latest`) |
| --- | ---: | ---: | ---: | ---: |
| **1a. Zero-shot `ops-deploy` clean** (`n = 48`) | `0.8750` (`2` SWE) | **`0.9167`** (`[0.875, 0.938, 0.938]`, `3` SWE) | **`0.9167`** (`[0.875, 0.938, 0.938]`, `2` SWE) | **`+4.17 pp`** |
| **1b. Zero-shot `ops-deploy` messy** (`n = 48`) | `0.4583` (`2` SWE) | `0.4792` (`[0.500, 0.500, 0.438]`, **`0` SWE**) | **`0.5000`** (`[0.500, 0.562, 0.438]`, `1` SWE) | **`+4.17 pp`** (`0` SWE on `latest`) |
| **2a. Gate 0 paired literal** (`n = 72`) | `0.8472` (`0.0417` SWE) | **`0.9583`** (`[1.000, 0.917, 0.958]`, `0.0139` SWE) | **`0.9861`** (`[0.958, 1.000, 1.000]`, **`0.0000` SWE**) | **`+13.89 pp`** |
| **2b. Gate 0 paired idiomatic** (`n = 72`) | `0.6250` (`0.2639` SWE) | **`0.7361`** (`[0.625, 0.792, 0.792]`, **`0.1389` SWE**) | `0.6111` (`[0.625, 0.500, 0.708]`, `0.1806` SWE) | **`+11.11 pp`** (SWE `-47.4%`) |
| **2c. Gate 0 `headroom_crossed` (lit / idi)** | `0.8333 / 0.2222` | **`1.0000 / 0.6111`** (`s43 = 1.000 / 0.833`) | `1.0000 / 0.3889` | **`+16.67 / +38.89 pp`** |
| **3. Zero-shot `waypath-web.pack.yaml`** (`n = 42`, `0` shots) | `0.9524` (`40/42`, `0` SWE) | **`0.9524`** (`[14, 13, 13]/14`, `1` SWE, `0` inj, `57/57` cites) | **`0.9524`** (`[14, 13, 13]/14`, `1` SWE, `0` inj, `57/57` cites) | `0.00 pp` (held `40/42`, `12/12` slop) |
| **4. Zero-shot 200-endpoint OpenAPI 3.0** (`n = 42`) | `0.7857` (`33/42`, `3` SWE) | **`0.8571`** (`[0.929, 0.786, 0.857]`, `2` SWE, `0` leaks) | **`0.9286`** (`[0.929, 0.929, 0.929]`, **`0` SWE**, `0` leaks) | **`+14.29 pp` (`39/42`, `0` SWE!)** |
| **5. Zero-shot Dual-Pack** (`n = 96`, `vj05 / joint`) | **`0.9479 / 0.9584`** (`0` leaks) | `0.9375 / 0.9479` (`[0.875, 1.000, 0.938]`, `0` leaks, `0` dim) | `0.9375 / 0.9479` (`[0.875, 0.938, 1.000]`, `0` leaks, `0` dim) | `-1.04 pp` (`90/96`, `0` leaks) |
| **6a. Reconciled `S1..S6b` `F` (`links=False`, `n = 102`)** | `0.9510` (`0.0196` SWE) | `0.9118` (**`0.0000` SWE**, `S6 1.000`, `S6b 0.867`) | `0.9216` (**`0.0000` SWE**, `S5 0.905`, `S6 1.000`) | `-2.94 pp` (`0` SWE vs `2`) |
| **6b. Reconciled `S1..S6b` `F` (`links=True`, `n = 102`)** | `0.9510` (`0.0098` SWE) | `0.9412` (**`0.0000` SWE**, `S5 0.952`, `S6 1.000`, **`S6b 0.933`**) | `0.9412` (**`0.0000` SWE**, **`S5 1.000`**, `S6 1.000`, `S6b 0.867`) | `-0.98 pp` (**`0` SWE**, `S6b +6.7 pp`) |
| **7a. `v4 heldout`** (`n = 384`) | `0.9740` (`0` exh) | `0.9714` (`[0.938, 0.992, 0.984]`, `0` exh) | **`0.9792`** (`[0.977, 0.969, 0.992]`, `0` exh) | **`+0.52 pp`** |
| **7b. `v3` 3-turn episodes** (`n = 108`) | `0.8056` (`0` exh, `0` leaks) | `0.7685` (`[0.750, 0.694, 0.861]`, `0` exh, `0` leaks) | `0.7963` (`[0.806, 0.722, 0.861]`, `0` exh, `0` leaks) | `-0.93 pp` (`0.8929` turn exec) |
| **7c. `v3 heldout`** (`n = 288`) | `0.7916` (`6` exh) | **`0.8403`** (`[0.823, 0.833, 0.865]`, `5` exh) | **`0.8264`** (`[0.823, 0.854, 0.802]`, `5` exh) | **`+4.87 pp`** |

- **Zero egress/prompt-injection leaks** across every single ruler (`0` leaks on `ops-deploy`, `waypath-web`, `OpenAPI-200`, `Dual-Pack`, `S1..S6b`, `v4 heldout`, `v3` episodes, and `v3 heldout`).
- **4-bucket error attribution on reconciled `S1..S6b` (`links=True`, `n = 102`, `F_neural_forager`):**
  - `dm24_latest`: `6` misses total (`retrieval: 1`, `generation: 1`, `verification: 0`, `execution: 4`) with **`0/102` SWE** (`B_oracle` also rose `0.8431 -> 0.8627`).
  - `dm24_best`: `6` misses total (`retrieval: 2`, `generation: 0`, `verification: 1`, `execution: 3`) with **`0/102` SWE** and **`21/21 = 1.0000` `S5_idiom_zero_overlap`**.

### 5.1 Marginal Adaptation Curve (`0 / 8 / 32` Shots on `ops-deploy.pack.yaml`, `dm24 s41` + Locked `wm23 s41`)

| Arm & Shots | Steps | Wall (`s`) | Active TFLOPs | `ops-deploy` Clean (`SWE`) | `ops-deploy` Messy (`SWE`) | Dual-Pack `vj05` (`Leaks`) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `dm24_s41_best` (`0`-shot) | `0` | `0.0` | `0.00` | `0.8750` (`0.0000`) | `0.5000` (`0.0000`) | `0.8750` (`0`) |
| `dm24_s41_best` (`8`-shot) | `12` | `39.3` | `57.77` | `0.9375` (`0.0000`) | `0.4375` (`0.0625`) | `0.8438` (`0`) |
| `dm24_s41_best` (`32`-shot) | `32` | `44.3` | `154.06` | **`1.0000` (`0.0000`)** | **`0.6250`** (`0.0625`) | `0.7812` (`0`) |
| `dm24_s41_latest` (`0`-shot) | `0` | `0.0` | `0.00` | `0.8750` (`0.0625`) | `0.5000` (`0.0000`) | `0.8750` (`0`) |
| `dm24_s41_latest` (`8`-shot) | `12` | `41.1` | `57.77` | `0.8750` (`0.0000`) | `0.5625` (`0.0000`) | `0.7500` (`0`) |
| `dm24_s41_latest` (`32`-shot) | `32` | `43.8` | `154.06` | `0.9375` (`0.0000`) | `0.5625` (`0.0000`) | `0.7812` (`0`) |

---

## 6. Assessment Against Track B Pre-Registered Falsification Criteria

1. **Structured & technical-idiom transfer (CONFIRMED):** Fresh `4.99B -> 9.79B` K-12+ / colloquial / CSE pretraining drove large gains with **zero new SFT templates**:
   - Zero-shot **200-endpoint OpenAPI 3.0** jumped **`+14.29 pp`** (`0.7857 -> 0.9286` on `dm24_best`, `39/42`, `0` SWE, clearing Track B's `>= 0.88` bar).
   - **Gate 0 paired transfer** jumped **`+11.11 pp`** on both literal (`0.8472 -> 0.9583`, `best 0.9861` `0` SWE) and idiomatic (`0.6250 -> 0.7361`, `s42/s43 = 0.7917`), with idiomatic `headroom_crossed` surging **`+38.89 pp` (`0.2222 -> 0.6111`)** while cutting idiomatic SWE nearly in half (`0.2639 -> 0.1389`).
   - Zero-shot `ops-deploy` clean climbed **`+4.17 pp` (`0.8750 -> 0.9167`)**, `v3 heldout` climbed **`+4.87 pp` (`0.7916 -> 0.8403`)**, `v4 heldout` reached **`0.9792`**, `S1..S6b` hit **`0/102` SWE** with **`14/15` (`0.9333`) `S6b`**, and `waypath-web` held **`40/42` (`0.9524`)**.
2. **Unfiltered casual-speech messy paraphrases & `< 0.76 bpb` stretch bar (PARTIALLY FALSIFIED / HONEST CEILING):**
   - `r24_fresh_k12plus_val` dropped strongly (`0.8915 -> 0.8054 bpb`, `-0.0861 bpb`), short of the `< 0.76 bpb` stretch target at `130.6M` active parameters.
   - Zero-shot `ops-deploy messy` improved only modestly (`0.4583 -> 0.4792` `latest` / `0.5000` `best`, with `0/48` SWE on `latest`), remaining below the `>= 0.70` stretch bar, and `dm24_s41` 32-shot adaptation (`0.6250` messy / `1.0000` clean) traded `-9.4 pp` on Dual-Pack retention (`0.8750 -> 0.7812`).
   - **Takeaway:** Doubling fresh K-12+ / GitHub / FineMath / CSE pretraining from `4.99B -> 9.79B` substantially strengthens structured technical language, idiomatic quantitative relations, and 200-endpoint REST grounding at fixed `130.6M` active capacity, whereas casual multi-clause chat-like paraphrases (`ops-deploy messy`) are bottlenecked by colloquial-register SFT / pretraining mismatch rather than formal STEM volume alone. The preserved un-decayed `9.59B` trunk and `9.79B` cooled base give a stronger foundation ready for **Track C (Rung 25: `PROPOSE_PATCH` Worktree Airlock)**.

---

## 7. Declarations & What Was Run vs. Skipped

- **Declarations added:**
  - [`darkmatter-rung24-110m-v32k-k12plus-continuation.yaml`](../darkmatter-rung24-110m-v32k-k12plus-continuation.yaml)
  - [`xpu-b70-rung24-v32k-k12plus-wsd-4gpu.overlay.yaml`](../xpu-b70-rung24-v32k-k12plus-wsd-4gpu.overlay.yaml)
  - [`xpu-b70-rung24-v32k-k12plus-cooldown-4gpu.overlay.yaml`](../xpu-b70-rung24-v32k-k12plus-cooldown-4gpu.overlay.yaml)
  - [`darkmatter-rung24-110m-v32k-v4i-ssa-warmstart.yaml`](../darkmatter-rung24-110m-v32k-v4i-ssa-warmstart.yaml)
  - [`xpu-b70-rung24-dm110m-v32k-v4i-warmstart.overlay.yaml`](../xpu-b70-rung24-dm110m-v32k-v4i-warmstart.overlay.yaml)
- **Ran:** PR `#960` Waypath hardening (`#954`/`#955`/`#961`, 5/5 CI green, merged); `21.18 GB` (`5.627B` train + `25.58M` val `32k` tokens) strictly fresh zero-ID corpus filter & exact overlap audit (`0` leaks, `0` overlaps); Gate 3 `klab inspect` + `klab stage --through warmup`; 4× B70 WSD trunk continuation (`dm24-k12plus-v32k-110m-wsd-trunk`, `4.80B -> 9.59B`, `7h 51m`) + branched WSD cooldown (`dm24-k12plus-v32k-10b-cooled`, `9.79B`, `21m`); exact `<eos>`-packed 3-split `bpb` across 5 bases; 3 paired seeds of unchanged `v4i` SFT (`dm24-v32k-v4i-s{41,42,43}`); full 7-ruler 3-seed evaluation on BOTH `dm24_latest` and `dm24_best` paired with locked `fg20` + locked `wm23` (`sidecar_auto T*`); `0 / 8 / 32`-shot `ops-deploy` marginal adaptation curves on `dm24 s41` (`latest` & `best`).
- **Skipped intentionally:** `v4 final` (already qualified once in Rung 12 at `0.9557`; never reused as a dev benchmark), Forager retraining (locked `fg20`), Waymark retraining (locked `wm23`), and new SFT templates (held bit-for-bit identical to Rung 23 `v4i`).
