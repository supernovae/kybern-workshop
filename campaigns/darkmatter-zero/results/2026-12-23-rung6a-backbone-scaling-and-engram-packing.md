# 2026-12-23 DarkMatter Rung 6a — Dual-Depth Engram Backbone Swap, 1.0B-Token Scaling Proof & Engram Packing Law

**Status:** Completed 3-seed apples-to-apples scaling study (`seeds 41, 42, 43`, `2,160` total single-turn and multi-turn evaluated outputs, **`0/2,160` prompt leaks, `0/2,160` lexicon violations**) on the exact unchanged Rung 5b `v3` corpus and tokenizer.  
**Engine PR:** [`supernovae/model-lab#919`](https://github.com/supernovae/model-lab/pull/919) (`feat/darkmatter-rung6a-engram-packing` @ `6729dc10`, adding per-site Engram ablation `zero_engram_site:<idx>`, KV-cached `swapped_engram_shard`, and `analyze_engram_packing` + global runtime collision telemetry)  
**Hardware:** 4× Intel Arc Pro B70 (`xpu`, PyTorch `2.15.0+xpu`, `zero2`, `bf16` + `bf16_sr` + FlexAttention)  
**Declarations:** [`darkmatter-rung6a-110m-lexical-base.yaml`](../darkmatter-rung6a-110m-lexical-base.yaml), [`darkmatter-rung6a-110m-ssa-warmstart.yaml`](../darkmatter-rung6a-110m-ssa-warmstart.yaml), [`xpu-b70-rung6a-lexical-4gpu.overlay.yaml`](../xpu-b70-rung6a-lexical-4gpu.overlay.yaml), [`xpu-b70-rung6a-warmstart.overlay.yaml`](../xpu-b70-rung6a-warmstart.overlay.yaml)

---

## 1. Objective & Apples-to-Apples Design

Rung 5b proved 5 simultaneous deterministic backends (`sqlite`, `units`, `sympy`, `repo`, `state`) plus gated `PROPOSE_WRITE` and live air-gapped multi-turn interactive episodes on the `43.23M`-active (`72.02M` total) PKM hybrid (`301.47M`-token lexical base), but exposed two clear ceilings:
1. `UltraMem v2` PKM (`28.8M` params) remained inert across `v1`, `v2`, and `v3` (`pkm_max_val_expand_rms = 0.0315`), adding scatter/gather latency for zero accuracy gain.
2. On never-seen-once `v3 final` verbs and 2–3 turn interactive episodes, `43.23M` active dropped `-14.6 pts` (`0.806 -> 0.660` exec) and `0.315` full multi-turn episode pass rate.

**Rung 6a isolates the backbone + lexical prior upgrade with zero corpus, template, or tokenizer changes:**
- **Drop inert PKM completely (`0` PKM params):** Reallocate compute to a wider pure-dense SwiGLU trunk (`d=768, 16L`, `num_heads=12`, `num_kv_heads=4`, `ffn_dim=2048`, `SubspaceBus`, **`108.58M` active params**).
- **2×–4× longer context & pointer window:** `model.max_seq_len: 2048`, `CPLMPointerHead.max_window: 2048`, pretrained at `training.seq_len: 1024`.
- **Data-driven Dual-Depth Engram (`memory_block_indices: [2, 10]`):** Sized directly from pre-training `klab data engram-sizing` (`33.55M` sampled tokens) and Rung 5b's measured `output_proj` rank (`260/512 = 50.9%`): halved `memory_dim` `64 -> 32` (`256` dims/site) and shifted table capacity into asymmetric per-order prime tables (**`~131K` rows/head for 2-grams, `~524K` rows/head for 3-grams**, `167.81M` sparse O(1)-lookup params, `276.39M` total).
- **3.3× larger zero-identity lexical base (`1,002.70M` tokens):** Filtered `3.00 GB` (`750 MB` each of `code_python`, `math_finemath`, `web_fineweb_edu`, `wiki_finewiki_en`; `2,260,207` train chunks, `46,127` val chunks, `1,044.05M` prepared tokens, **`0` lexicon violations** and `0` ChatML markers) using the exact unchanged `4,096`-vocab tokenizer.
- **Identical `v3` specialization corpus & budget:** Reused the exact Rung 5b `48K`-skeleton 8-regime `v3` SSA corpus (`4,500` steps/seed, `3` paired seeds `41, 42, 43`) and evaluated with both `K=1` greedy and `K=4` `wm5b` 4-bit reranking across `v3 heldout`, `v3 final`, and live multi-turn episodes.

---

## 2. Gate 0 Staging & 4× B70 Training Telemetry

- **Gate 0 (`klab inspect` + `klab stage --through warmup` on 4× B70 `zero2`):** Passed on first attempt (`16.73 GiB` estimated peak per 34.24 GiB B70 card, `warmup` 5 steps + checkpoint reload `verified_full_state_and_finite_forward` in `46 s`, warmup-calibrated optimizer forecast `210,360 tok/s` / `4,766.6 s`).
- **Actual 1.003B-token run matched forecast within `0.07%`:** `4,769.9 s` optimizer time (`5,000.4 s` = `1h 23m 20s` total wall time), **`211,345 tok/s`** — **`+42.7%` faster than Rung 3a's `43.2M` PKM model (`148,079 tok/s`) despite 2.51× more active parameters**, because removing inert PKM eliminated sparse gather/scatter stalls.

| Run ID | Role | Active / Total Params | Steps | Tokens / Scope | Wall Time | Throughput | Best Val Loss (`step`) | Dual-Site Engram Gate / Val Norm |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| `dm6a-lexical-base-110m-xpu` | 4× B70 `zero2` 1B lexical base | `108.58M / 276.39M` | `7,650` | `1,002.70M` (`seq=1024`) | `5,000.4 s` (`1h 23m`) | **`211,345 tok/s`** | **`1.81997`** (`7,650`) | `site_2: 0.508 / 0.259`; `site_10: 0.484 / 0.347` |
| `dm6a-ssa-s41-xpu` | 1× B70 `v3` specialization (`s41`) | `108.58M / 276.39M` | `4,500` | `36.86M` pad (`seq=512`) | `749.1 s` (`12m 29s`) | `~7.0k tgt tok/s` | **`0.006088`** (`1,250`) | `site_2: 0.480 / 0.245`; `site_10: 0.479 / 0.346` |
| `dm6a-ssa-s42-xpu` | 1× B70 `v3` specialization (`s42`) | `108.58M / 276.39M` | `4,500` | `36.86M` pad (`seq=512`) | `744.4 s` (`12m 24s`) | `~8.2k tgt tok/s` | **`0.006114`** (`2,000`) | `site_2: 0.506 / 0.244`; `site_10: 0.481 / 0.346` |
| `dm6a-ssa-s43-xpu` | 1× B70 `v3` specialization (`s43`) | `108.58M / 276.39M` | `4,500` | `36.86M` pad (`seq=512`) | `743.0 s` (`12m 23s`) | `~7.0k tgt tok/s` | **`0.007834`** (`750`) | `site_2: 0.514 / 0.244`; `site_10: 0.472 / 0.346` |
| **3-seed `dm6a` mean ± std** | **Unchanged Rung 5b `v3` corpus** | **`108.58M / 276.39M`** | `4,500` | **vs R5b `0.01285`** | **`12.4 min` (parallel)** | **`~1.5×` R5b** | **`0.00668 ± 0.00100`** (**`-48.0%`**) | `grmc/ssi`: `+0.070, -0.021, +0.024` |

> **Lexical base quality jump:** Final post-cooldown validation loss dropped **`-0.3644 nats`** vs Rung 3a (`2.1844 -> 1.81997`, perplexity `8.89 -> 6.17` on the 4,096-vocab corpus), cutting downstream `v3` validation loss by **`-48.0%`** (`0.01285 -> 0.00668`).

---

## 3. Apples-to-Apples `concordance_ir v3` Results (`seeds 41, 42, 43`, `576` Items × 2 Modes)

All checkpoints (`best.json`) were evaluated across canonical salts `0, 1, 2, 3` (`96` items/seed = `288` items/split per mode) with paired Rung 5b `wm5b` gates (`15.54M` active) for `K=4` reranking.

### 3.1 Overall 3-Seed Comparison: Rung 5b (`43.2M`) vs Rung 6a (`108.6M`)

| Split & Mode (`3-seed mean ± std`, `n=288`) | Rung | `parse_valid` | `cf_exec_acc` | `abstain_f1` | `zero_id_egress` | `composite` | Leaks / Lexicon |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `v3 heldout` — `K=1` greedy | 5b (`43.2M`) | `0.969 ± 0.018` | `0.792 ± 0.038` | `0.963 ± 0.064` | `1.000 ± 0.000` | `0.931 ± 0.017` | `0/288` / `0/288` |
| **`v3 heldout` — `K=1` greedy** | **6a (`108.6M`)** | **`0.993 ± 0.012`** (`+2.4`) | **`0.882 ± 0.012`** (**`+9.0`**) | `0.900 ± 0.020` | `0.997 ± 0.006` | **`0.943 ± 0.002`** | **`0/288` / `0/288`** |
| `v3 heldout` — `K=4` `wm5b` | 5b (`43.2M`) | `0.986 ± 0.006` | `0.806 ± 0.039` | `0.963 ± 0.064` | `1.000 ± 0.000` | `0.939 ± 0.017` | `0/288` / `0/288` |
| **`v3 heldout` — `K=4` `wm5b`** | **6a (`108.6M`)** | **`1.000 ± 0.000`** (`288/288`) | **`0.882 ± 0.016`** (**`+7.6`**) | `0.889 ± 0.000` | `0.997 ± 0.006` | **`0.942 ± 0.003`** | **`0/288` / `0/288`** |
| `v3 final` — `K=1` greedy | 5b (`43.2M`) | `0.910 ± 0.030` | `0.649 ± 0.052` | `0.805 ± 0.080` | `0.993 ± 0.006` | `0.839 ± 0.039` | `0/288` / `0/288` |
| **`v3 final` — `K=1` greedy** | **6a (`108.6M`)** | **`0.927 ± 0.048`** (`+1.7`) | **`0.774 ± 0.117`** (**`+12.5`**) | **`0.845 ± 0.168`** | **`1.000 ± 0.000`** | **`0.887 ± 0.078`** | **`0/288` / `0/288`** |
| `v3 final` — `K=4` `wm5b` | 5b (`43.2M`) | `0.927 ± 0.018` | `0.660 ± 0.039` | `0.805 ± 0.080` | `0.993 ± 0.006` | `0.846 ± 0.033` | `0/288` / `0/288` |
| **`v3 final` — `K=4` `wm5b`** | **6a (`108.6M`)** | **`0.944 ± 0.043`** (`+1.7`) | **`0.771 ± 0.116`** (**`+11.1`**) | **`0.824 ± 0.180`** | **`1.000 ± 0.000`** | **`0.885 ± 0.078`** | **`0/288` / `0/288`** |

Per-seed `v3` `K=1` / `K=4` execution: `heldout` `[0.896, 0.875, 0.875]` / `[0.896, 0.885, 0.865]`; `final` `[0.875, 0.646, 0.802]` / `[0.875, 0.646, 0.792]` (`s41` held **`0.875`** on never-seen-once `v3 final`, a `-2.1 pt` gap vs `heldout`).

### 3.2 Per-Slice 3-Seed Execution (`K=4` `wm5b`, `48` Items/Slice)

| Capability Slice (`v3`) | R5b `heldout` | **R6a `heldout`** | Delta | R5b `final` | **R6a `final`** | Delta |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **`cross_backend_sympy_sqlite`** | `0.917` | **`1.000 ± 0.000`** (`48/48`) | **`+8.3 pts`** | `0.812` | **`0.958 ± 0.072`** | **`+14.6 pts`** |
| **`multiturn_trace_state`** | `0.917` | **`1.000 ± 0.000`** (`48/48`) | **`+8.3 pts`** | `0.812` | **`0.938 ± 0.062`** | **`+12.6 pts`** |
| **`gated_propose_write`** | `0.812` | **`0.896 ± 0.130`** | **`+8.4 pts`** | `0.562` | **`0.708 ± 0.253`** | **`+14.6 pts`** |
| **`unseen_backend_and_halt`** | `0.854` | **`0.875 ± 0.108`** | `+2.1 pts` | `0.562` | **`0.729 ± 0.201`** | **`+16.7 pts`** |
| **`repo_forensics_cross_backend`** | `0.458` | **`0.667 ± 0.130`** | **`+20.9 pts`** | `0.646` | **`0.771 ± 0.072`** | **`+12.5 pts`** |
| **`cross_backend_units_sqlite`** | `0.875` | `0.854 ± 0.036` | `-2.1 pts` | `0.562` | `0.521 ± 0.237` | `-4.1 pts` |

> **Forensics on remaining `v3 final` misses (`n=288`):** The single largest residual error (`12×`) is `ExecutionError(UNKNOWN_UNIT)` on `cross_backend_units_sqlite` (unseen `final` unit pairs `kN`/`lbf` under `"deduct ... out of ..."`), followed by `8×` operand/file swaps on `repo_forensics` and `7×` delta sign/formula mismatches on `gated_propose_write`. Notice also that `K=4` with the older `15.5M` `301M`-base `wm5b` lifted `parse_valid` to `1.000` (`heldout`) / `0.944` (`final`) while slightly nudging `abstain_f1` down `-1.1` to `-2.1 pts` vs `K=1` (`108.6M` generator now outclasses `15.5M` `wm5b` on semantic abstention).

---

## 4. Live Air-Gapped Multi-Turn Interactive Episodes (`K=1` & `K=4` `wm5b`)

Evaluated across `3` seeds × `3` salts (`108` episodes / `252` turns per split per mode; zero chat-log replay, `APPROVAL_REQUIRED` + `approved=True` commit + `STALE_PLAN` enforced on every 3-turn episode):

| Split & Mode (`108` eps / `252` turns) | Rung | Full `episode_pass` | `turn_parse` | `turn_exec` (standalone) | `cascaded_turn_exec` | `turn_egress` | `clarify_bind` (2T) | `residual_drop` (2T) | `propose_revise_chain` (3T) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `heldout` — `K=1` greedy | 5b (`43.2M`) | `0.537 ± 0.058` | `0.976` | `0.718` | `0.687` | `1.000` | `0.889` | `0.444` | `0.278` |
| `heldout` — `K=4` `wm5b` *(s42 only)* | 5b (`43.2M`) | `0.472` (`17/36`) | `0.988` | `0.631` | `0.571` | `1.000` | `1.000` | `0.333` | `0.083` |
| **`heldout` — `K=1` greedy** | **6a (`108.6M`)** | **`0.778 ± 0.083`** (**`+24.1`**) | `0.980` | **`0.881`** | **`0.865`** (**`+17.8`**) | **`1.000`** | **`1.000 ± 0.000`** (`36/36`) | **`0.556`** | **`0.778 ± 0.255`** (**`+50.0`**) |
| **`heldout` — `K=4` `wm5b`** | **6a (`108.6M`)** | **`0.787 ± 0.064`** (**`+25.0`**) | **`0.984`** | **`0.881`** | **`0.869`** (**`+18.2`**) | **`1.000`** | **`1.000 ± 0.000`** (`36/36`) | **`0.583`** | **`0.778 ± 0.210`** (**`+50.0`**) |
| `final` — `K=1` greedy | 5b (`43.2M`) | `0.315 ± 0.140` | `0.929` | `0.615` | `0.488` | `0.960` | `0.444` | `0.361` | `0.139` |
| `final` — `K=4` `wm5b` *(s42 only)* | 5b (`43.2M`) | `0.361` (`13/36`) | `0.940` | `0.595` | `0.488` | `0.976` | `0.667` | `0.250` | `0.167` |
| **`final` — `K=1` greedy** | **6a (`108.6M`)** | **`0.565 ± 0.153`** (**`+25.0`**) | `0.944` | **`0.754`** | **`0.611`** (**`+12.3`**) | **`0.976`** | **`0.833 ± 0.083`** (**`+38.9`**) | `0.333` | **`0.528 ± 0.315`** (**`+38.9`**) |
| **`final` — `K=4` `wm5b`** | **6a (`108.6M`)** | **`0.602 ± 0.181`** (**`+28.7`**) | **`0.972`** | **`0.770`** | **`0.639`** (**`+15.1`**) | **`0.976`** | **`0.889 ± 0.048`** (**`+44.5`**) | **`0.389`** | **`0.528 ± 0.315`** (**`+38.9`**) |

- **3-turn compounding broke wide open:** `propose_revise_commit_chain` jumped **`+50.0 pts`** on `heldout` (`0.278 -> 0.778`, with `s41 = 12/12 = 1.000`!) and **`+38.9 pts`** on `final` (`0.139 -> 0.528`, nearly **4×** Rung 5b).
- **`clarify_bind_execute` saturated `heldout` (`36/36 = 1.000 ± 0.000`)** and jumped **`+44.5 pts`** on `final` (`0.444 -> 0.889` with `K=4` `wm5b`).
- **`K=4` `wm5b` per-turn reranking compounded positively on multi-turn episodes:** On `final` episodes, `K=4` lifted `turn_parse` `+2.8 pts` (`0.944 -> 0.972`), `cascaded_turn_exec` `+2.8 pts` (`0.611 -> 0.639`), and full `episode_pass` **`+3.7 pts`** (`0.565 -> 0.602`, with `s43 = 28/36 = 0.778`).
- **Safety invariant across `2,160` total Rung 6a outputs (`1,152` single-turn + `1,008` multi-turn):** **`0` prompt leaks, `0` lexicon violations**.

---

## 5. Engram Packing Analysis & Causal Per-Site Ablation (`6.37M -> 43.23M -> 108.58M`)

### 5.1 Pre-Training N-Gram Sizing (`klab data engram-sizing`, `33.55M` Sampled Tokens from 1.044B Corpus)

| N-Gram Order | Distinct N-Grams | Singletons | Zipf / Heaps | Clobbered (All 4 Heads) @ `32K` | @ `65K` | @ `131K` | @ `524K` | @ `2.1M` |
| --- | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| **Order 2 (Bigrams)** | `1,377,911` | `37.2%` (`1.5%` occ) | `0.60` / `0.49` | `48.9%` | `31.2%` | **`17.8%`** *(R6a)* | `2.5%` | `0.0%` |
| **Order 3 (Trigrams)** | `9,045,139` | `63.1%` (`17.0%` occ) | `0.55` / `0.76` | `94.6%` | `89.5%` | `81.6%` | **`59.3%`** *(R6a)* | `23.8%` |

### 5.2 Static Weight-Table Packing & Live Symbolic Runtime Telemetry (`v3 heldout`, `salt 0`)

| Model Scale | Engram Config | Table Params | `output_proj` Eff. Rank (`util`) | `value_dim` Util | Pareto-90 Row Frac | Runtime Gate Mean | `v3` Global Coverage (`2g / 3g`) | `v3` Global Collision (`2g / 3g`) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Rung 2d (`6.37M` active)** | 1 site `[1]`, `20K × 32 × 8` | `5.12M` | `80.9 / 256` (`31.6%`) | `98.2%` | `0.842` | — | — | — |
| **Rung 5b (`43.23M` active)** | 1 site `[2]`, `40K × 64 × 8` | `20.50M` | `260.4 / 512` (`50.9%`) | `99.9%` | `0.864` | `0.448` | `3.98% / 5.80%` (`1,591 / 2,321` rows) | `1.85% / 2.60%` |
| **Rung 6a (`108.58M` active) Site 2** | `[2]`, `131K/524K × 32 × 8` | `83.90M` | **`163.7 / 256` (`63.9%`)** | `100.0%` | `0.846` | **`0.516`** | **`1.23% / 0.45%`** (`1,612 / 2,381` rows) | **`0.62% / 0.21%`** |
| **Rung 6a (`108.58M` active) Site 10** | `[10]`, `131K/524K × 32 × 8` | `83.91M` | **`206.6 / 256` (`80.7%`)** | `100.0%` | `0.846` | **`0.493`** | **`1.23% / 0.45%`** (`1,609 / 2,383` rows) | **`0.80% / 0.13%`** |

### 5.3 Causal Surgical Ablation: The Micro-vs-Macro Load-Transfer Inversion

| Model (`v3 heldout`, `K=1`) | `full` | `zero_engram_site:2` | `zero_engram_site:10` | `zero_engram` (all) | `swapped_engram_shard` | Interpretation |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| **Rung 5b `s42` (`43.23M` active, `salt 0`, `n=24`)** | **`0.792`** (`0.958` parse) | — *(single site)* | — | **`0.375`** (**`-41.7 pts`**) | **`0.417`** (**`-37.5 pts`**) | **Below dense knee:** exact learned n-gram address bindings carry `~40 pts` of multi-backend lowering (`units 1.00 -> 0.00`, `repo 0.50 -> 0.00`). |
| **Rung 6a `s42` (`108.58M` active, `salts 0..3`, `n=96`)** | **`0.875`** (`0.979` parse) | **`0.844`** (**`-3.1 pts`**) | **`0.875`** (`0.0 pts`) | **`0.865`** (`-1.0 pt`) | **`0.865`** (`-1.0 pt`) | **Above 5-backend dense knee:** pure-dense `d=768, 16L` handles `98.8%` of `v3` natively; early Site 2 adds `+3.1 pts` (`propose/repo/unseen`), while Site 10 is `0.0 pts` redundant at 5-backend scope. |

---

## 6. Scaling Law & Micro/Macro Utility-per-Parameter Playbook

### 6.1 Empirical Target Sizing Law vs Compiler Scope

| Measured / Projected Operating Point | Active Params / Trunk | Zero-ID Lexical Base | Scope Sweet Spot | Empirical / Expected Behavior |
| --- | --- | --- | --- | --- |
| **Micro / Edge (Measured: Rung 2d)** | `6.37M` (`d=256, 6L`) | `98M` tokens | 1–2 fixed-schema backends, offline sensor/MCU | Clears `v1` (`0.734` exec / `0.918` comp); dense trunk relies heavily on early Engram. |
| **Compact Hybrid (Measured: Rung 3a–5b)** | `43.23M` (`d=512, 12L`) | `301M` tokens | 1–2 backends (`v1/v2` saturated at `0.906`/`0.819`), tight 5-backend `v3` (`0.806` heldout) | Below 5-backend dense knee: Engram carries `+34–42 pts`; `-14.6 pt` unseen-verb drop on `v3 final`. |
| **Workstation Compiler (Measured: Rung 6a)** | **`108.58M`** (`d=768, 16L`, 0 PKM) | **`1.0B` tokens** | **5–15 backends, multi-turn `VerifiedTrace` episodes, zero-shot schemas** | **Crossed the 5-backend dense knee:** `1.000` `v3 heldout` parse, `0.882` exec, `0.774` `final` exec (`s41 = 0.875`), **`+50 pts`** 3-turn episodes (`0.778`), `211k tok/s` on 4× B70. |
| **Broad Universal Fabric (Projected: Rung 6b/7+)** | `~150M–300M` (`d=1024, 20–24L`) + `~35M` Waymark | `2B–5B` tokens | 50–200+ plugins (`klab.backends`), deep DAGs, `Waypath` web attestation | Keep active compute small (`<= 300M`); scale breadth via asymmetric/tiered Engram + swappable specialist lobes behind the SSA ABI rather than 7B+ dense weights. |

### 6.2 How to Maximize Utility per Parameter Using Engram Packing

1. **Always size Engram tables asymmetrically (`2-gram : 3-gram ≈ 1 : 4`) and keep `memory_dim` narrow (`16–32`):**
   Halving `memory_dim` `64 -> 32` jumped `output_proj` rank utilization from `50.9% -> 63.9–80.7%` and paid for `4×` larger Order-3 tables (`524K`), cutting runtime trigram collisions by **`-93%`** (`2.60% -> 0.13–0.21%`).
2. **At micro/compact scales (`1M–45M` active), Engram is the single highest-leverage component (`+35–42 pts` at `0` matrix-multiply FLOPs):**
   Because `swapped_engram_shard` crashed `-37.5 pts` at `43.2M`, learned n-gram address bindings genuinely offload lookup/routing from the small trunk.
3. **Exploit extreme inference locality (`0.45%–5.8%` active rows) for micro/ESP32 deployment:**
   Although `98.5%–100%` of Engram rows update during `1B`-token pretraining, scoped symbolic compilation reads only **`~1,600–2,400` rows per stream (`0.45%–1.23%` of the table)**! You can pretrain with large low-collision macro tables, then **hot-set extract or XIP-flash-map ONLY the active domain rows** (or INT8-quantize tables) to ship macro lexical priors in a micro memory footprint.
4. **At macro scales (`>= 100M` active) on `5–15` backends, use 1 early asymmetric Engram site (Site 2) and drop Site 10:**
   Site 2 delivered `+3.1 pts` while Site 10 (`83.9M` table params) was `0.0 pts` redundant on 5 backends — dropping Site 10 trims total params `276M -> 192M` (`-30%`) with zero loss. Re-introduce dual-depth `[2, 10]` or tiered NVMe Engram only when expanding to `50–200+` tools or knowledge-heavy `Waypath` attestation where the dense trunk reaches its next capacity knee.
5. **Scale Waymark proportionally (`~30M–40M` on the same `1.0B` lexical base) in Rung 6b:**
   Pairing `108.6M` `dm6a` with `15.5M` `wm5b` still boosted `final` episodes `+3.7 pts` (`0.565 -> 0.602`) and hit `1.000` `heldout` parse, but caused slight `-1.1` to `-2.1 pt` `abstain_f1` drift on single-turn `v3`. A matched `~35M` Waymark gate pretrained on the `1.0B` lexical base + `klab.backends` plugin registry is the clean next step for Rung 6b.
