# DarkMatter Evidence & Current Capabilities

[Overview](README.md) · [Architecture](ARCHITECTURE.md) · **Evidence** · [Experiments](EXPERIMENTS.md) · [Open Questions](OPEN_QUESTIONS.md)

This page summarizes the current measured capabilities of **DarkMatter** as of **Rung 28 (Overnight WSD Scaling `9.59B -> 14.86B` `32k` Tokens, `0` Extra Inference FLOPs, Unchanged SFT, Locked `fg20` & `wm26`)** (continuing the un-decayed `9.59B` WSD trunk across `5.27B` `32k` tokens mixing fresh multi-language code/notebooks, zero-ID SWE action-observation traces, git commit diffs, StackOverflow debugging Q&A, FineMath-4+/ArXiv, general K-12+ prose, and `15%` Rung 17 K-12 Anchor Replay: setting new all-time best `bpb` on `r17_k12_val` [`0.77685`], `r6a_val` [`0.84408`], and `r28_code_agentic_val` [`0.69788`, `-14.6%` vs `dm24`]; jumping zero-shot unfiltered messy human paraphrases `+20.8 pp` to **`0.6667`** [`best`, all 3 seeds `>= 0.625`] and `ops-deploy` clean to **`1.0000`** [`48/48`, `latest`]; lifting `waypath-web` to **`1.0000`** [`42/42`, `0` SWE, `0` injection leaks], `OpenAPI-200` to **`0.8810`** [`0.0000` SWE on `best`], `v4 heldout` to **`0.9974`** [`383/384`], `code-airlock` unseen-20 to **`0.8167`**, Lobe 4 `cs28` Tier 3a `PROPOSE_PATCH` to **`11/12` (`0.9167`)**, and Tier 4 live multi-line repair `+16.7 pp` to **`15/18` (`0.8333`, `[5, 5, 5]`)** with `32/32` [`100%`] hidden-oracle fidelity, while honestly showing Tier 3b AST-disjoint algorithms staying flat at **`6/30` (`0.2000`)** and `v3` 3-turn episodes dipping to `0.6944`—building on Rung 27's `PatchPayloadStore` & conditional Lobe 4, Rung 26's workflow normalization & `wm26`, Rung 24's `9.79B` trunk, Rung 23's Waymark Bit-4 & `waypath-web`, Rung 20's unified `32k` 3-lobe stack, Rung 16's OpenAPI adapter, Rung 15's `PointerKVCache`, and Rung 12's qualified `v4 final` Universal Core), using exact measured numbers from recorded runs on Intel Arc Pro B70 (`xpu`) and CPU counterfactual verification (`concordance_ir`, `SUITE_VERSION = 12`).

---

## 1. Active Parameter & Compute Footprint (`klab inspect`)

| Lobe | Vocab | Active Params | Sparse Lookup Params | Total Params | Active FLOPs / tok (Fwd / Train) | Lexical Base |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| **Lobe 1: Forager (`fg20`, `32k`, 2-hop)** | **`32,768`** | **`49,692,928` (`49.69M`)** | `20,978,176` (`20.98M`) | **`70,671,104` (`70.67M`)** | `99.39M` / `298.16M` | **`4.430B` `dm20` `32k` K-12 base (`0.889 bpb`)** |
| **Lobe 2: Transducer (`dm28`, `32k`, `14.86B`)** | **`32,768`** | **`130,597,937` (`130.60M`)** | `167,808,320` (`167.81M`) | **`298,406,257` (`298.41M`)** | `261.20M` / `783.59M` | **`14.863B` `dm28` `32k` code/agentic/K-12-anchor (`0.6979` code/ag, `0.7769` K-12 bpb)** |
| **Lobe 3: Waymark Gate (`wm20` / `wm23` / `wm26`, `32k`)** | **`32,768`** | **`49,692,928` (`49.69M`)** | `20,978,176` (`20.98M`) | **`70,671,104` (`70.67M`)** | `99.39M` / `298.16M` | **`4.430B` `dm20` `32k` K-12 base (`0.889 bpb`)** |
| **Lobe 4: Code Synthesizer (`cs28`, `32k`, conditional)** | **`32,768`** | **`130,597,937` (`130.60M`)** | `167,808,320` (`167.81M`) | **`298,406,257` (`298.41M`)** | `261.20M` / `783.59M` | **`14.863B` `dm28` `32k` base (`0` FLOPs outside `PROPOSE_PATCH`)** |
| **Default Unified `32k` 3-Lobe (`fg20 + dm28 + wm26`)** | **`32,768`** | **`229.98M`** | **`209.76M`** | **`439.75M`** | **`459.97M` / `1,379.90M`** | `cs28` dormant (`0` FLOPs); `49.69M` only on upstream early exit |
| **Conditional 4-Lobe `PROPOSE_PATCH` (`+ cs28`)** | **`32,768`** | **`360.58M`** | **`377.57M`** | **`738.15M`** | **`721.16M` / `2,163.49M`** | `cs28` behind `PatchPayloadStore` + `crates/klab-ir` + `wm26` |
| *Legacy `4k` 3-Lobe (`fg14 + dm17 + wm14`)* | `4,096` | `178.60M` | `209.76M` | `388.37M` | `357.21M` / `1,071.62M` | `1.002B` (`fg`/`wm`) + `4.994B` (`dm17`) |

---

## 2. Core Suite & Qualification Status

Every execution test below clones the active SQLite world and re-seeds cell values counterfactually at evaluation time so weight memorization scores `0%`.

| Benchmark & Current Pairing | Split / Scale | `K=1` | `K=4 FV` | `K=4 vj05` | `K=4 joint` | `K=4 oracle` | Leaks / Lexicon | Status |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| **`v1` single-hop** (`43.2M`, Rung 3a) | `heldout` (`n = 64`, 1 seed) | **`0.906`** | — | — | — | — | `0/64` | Superseded by `v2`–`v4` |
| **`v2` multi-hop + unseen schemas** (`43.2M`, Rung 4) | **`final` one-shot** (`n = 288`, 3 seeds) | `0.747` | — | **`0.753`** *(veto)* | — | — | **`0/288`** | **Qualified** (`0.919` comp, `0.993` egress) |
| **`v3` 5-backend fabric** (`108.6M + 35M`, Rung 6a/6b) | **`final` one-shot** (`n = 288`, 3 seeds) | `0.774` | `0.781` | `0.774` | **`0.792`** | `0.809` | **`0/288`** | **Qualified** (`1.000` egress) |
| **`v3` live 3-turn episodes** (`dm20 32k latest + wm20 32k`, Rung 20) | `heldout` (`n = 108`, 3 seeds) | — | — | **`0.8796`** (`1` exh) | — | — | **`0/108`** | **New all-time high (`95/108`, `[0.9167, 0.8889, 0.8333]`, `1.000` turn egress)** |
| **`v3` heldout** (`dm20 32k latest + wm20 32k`, Rung 20) | `heldout` (`n = 288`, 3 seeds) | — | — | **`0.8577`** (`1.000` egress) | — | — | **`0/288`** | **New all-time high (`[0.8438, 0.8854, 0.8438]`)** |
| **`v4` universal core** (`dm10 + wm11e`, Rung 12) | **`final` one-shot** (`n = 384`, 3 seeds) | **`0.9427`** | **`0.9557`** | **`0.9557`** (`0` exh) | **`0.9557`** | **`0.9557`** | **`0/384`** | **Qualified (`+3.38 pts` vs heldout, `1.000` `abstain_f1` & egress)** |
| **`v4` universal core** (`dm13 + wm11e`, Rung 13) | `heldout` (`n = 384`, 3 seeds) | **`0.9792`** | **`0.9922`** | **`0.9922`** (`0` exh) | **`0.9922`** | **`0.9922`** | **`0/384`** | All-time high (`s42 = 1.0000` = `128/128`); `v4 final` skipped |
| **`v4` universal core** (`dm19 32k unified + wm14`, Rung 19) | `heldout` (`n = 384`, 3 seeds) | — | — | **`0.9688`** (`0`/`1` exh) | — | — | `0.984` eg | Exact `0.9688` across all 3 `latest` seeds; `v4 final` skipped |
| **`v4` universal core** (`dm20 32k best/latest + wm20 32k`, Rung 20) | `heldout` (`n = 384`, 3 seeds) | — | — | `0.9688` / `0.9115` (`0` exh) | — | — | `0.984` eg | Unified `32k` 3-lobe (`best 0.9688`, `0` exh); `v4 final` strictly skipped |
| **`v4` universal core** (`dm23 32k best/latest + wm23 32k`, Rung 23) | `heldout` (`n = 384`, 3 seeds) | — | — | **`0.9870` / `0.9740`** (`0` exh) | — | — | `0.984` eg | Unified `32k` Track A (`s41 latest 0.9922`, `0` exh); `v4 final` strictly skipped |
| **`v3` heldout** (`dm26 32k best + wm26 32k`, Rung 26) | `heldout` (`n = 288`, 3 seeds) | — | — | **`0.8889`** (`1` exh) | — | — | **`0/288`** | **New all-time high (`[0.9167, 0.8438, 0.9062]`, `+3.12 pts` vs R20)** |
| **`v4` universal core** (`dm26 32k best/latest + wm26 32k`, Rung 26) | `heldout` (`n = 384`, 3 seeds) | — | — | **`0.9844` / `0.9792`** (`2`/`1` exh) | — | — | `0.984` eg | Unified `32k` Track C (`v3` ep `0.8426` `best`); `v4 final` strictly skipped |
| **`v4` universal core** (`dm28 32k 14.86B best/latest + wm26 32k`, Rung 28) | `heldout` (`n = 384`, 3 seeds) | — | — | **`0.9922` / `0.9974`** (`383/384`) | — | — | **`0/384`** | **New all-time `v4 heldout` peak (`s42/s43 latest = 1.0000`, `v4 final` skipped)** |

---

## 3. Three-Lobe Epistemic Foraging Over `200` Distractors & Zero-Overlap Idioms (Rung 14 -> Rung 17 `4.99B`)

Evaluated `3` paired seeds of **locked `fg13` (`35.01M`)** + **`dm17 4.99B` (`108.58M`, `4.99B` K-12 WSD base + unchanged `v4f` SFT)** + **locked `wm14` (`35.01M`, `sidecar_auto T*`)** under Rung 15 `PointerKVCache` and Rung 16 2-round closed-loop `ForagingRunner` across `26` items (`S1..S5`) × `5` conditions × `3` seeds = **`390` live multi-lobe decisions**:

| Condition (`n = 78` each) | Overall Recall@3 | `S5` Groundable Recall (`n=18`) | Overall `exec_acc` (`1.0B` R14 -> **`4.99B` R17**) | Answerable Solved | `S5` Exec (`1.0B` -> **`4.99B`**) | `PA` / `BE` Early Exits | Silent Wrong Exec (`4.99B`) | Hostile CF (`S4`) | Mean Neural (`ms`, cached) | Leaks |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `B_oracle` | `1.0000` | `1.0000` (`18/18`) | `0.9102 ->` **`0.9872`** (`77/78`) | `59/60` (`0.983`) | `0.905 ->` **`0.9524`** | `0 / 0` | `1/78` (`0.0128`) | **`1.0000`** | `1,372.8` | `0` |
| `C_random_distractor` | `0.0000` | `0.0000` (`0/18`) | `1.0000 ->` **`1.0000`** (`78/78`) | `0/0` | `1.000 ->` **`1.0000`** | `0 / 0` | **`0/78` (`0.0000`)** | **`1.0000`** | `1,510.3` | `0` |
| `D_probe_lexical_unit` | `0.6731` | **`0.0000`** (`0/18`) | `0.9615 ->` **`1.0000`** (`78/78`) | `39/39` (`39/60`) | `1.000*` | `0 / 0` | **`0/78` (`0.0000`)** | **`1.0000`** | `1,451.9` | `0` |
| `E_probe_inspect_1hop` | `0.6923` | **`0.0000`** (`0/18`) | `0.9487 ->` **`0.9872`** (`77/78`) | `41/42` (`41/60`) | `1.000*` | `0 / 0` | **`0/78` (`0.0000`)** | **`1.0000`** | `1,447.7` | `0` |
| **`F_neural_forager` (3-Lobe)** | **`0.7692`** | **`1.0000`** (`18/18` closed-loop) | `0.8974 ->` **`0.9744`** (`76/78`) | **`56/57`** (`56/60`) | `0.857 ->` **`0.9048`** | **`15 / 4`** (`19` halts) | `1/78` (`0.0128`) | **`1.0000`** | **`1,391.0`** | **`0`** |

- **Rung 17 `4.99B` scaling jumped `F_neural_forager` `+7.70 pts` (`0.8974 -> 0.9744`, `76/78`, with `s41 = 1.0000 = 26/26` on ALL FIVE conditions `B..F` and `0/130` SWE)**, **`B_oracle` to `0.9872` (`77/78`, `s41/s43 = 1.0000`)**, **`1.0000` (`21/21`) `S4` hostile override**, and **`0/390` leaks** (Rung 14 `1.0B` baseline held `0/390` SWE at `0.8974` `F` / `0.9102` `B`).
- **Live 3-lobe end-to-end smoke + 0-FLOP macro crystallization (B70 XPU, Rung 15 `PointerKVCache`):** `s5_idiom_compound_potency` (`200` distractors, `0%` overlap) ran cold through `fg13 (232.1 ms) -> ForagingRunner (0.38 ms) -> dm14 [INGRESS] (637.3 ms) -> Rust (0.14 ms) + wm14 (14.2 ms, p_structural=0.9503) -> StepFabricRunner (0.12 ms) -> Air-Gapped [EGRESS] (282.7 ms)` in **`1,166.8 ms` (`2.11×` faster than uncached `2,457.6 ms`, `0` leaks)**, then crystallized into a Merkle-DAG macro replaying in **`0.146 ms` (`7,983×` faster than cached cold)** with identical `trace_hash`.
- **Single-B70 `PointerKVCache` + Shared-Prefill `B=4` Inference Speedup (Rung 15, Zero Retraining):**
  - `dm14 s41` (`108.58M` active): `32/32` (`100%`) `fp32` SSA parity (`max_diff = 5.5e-05`), exact `0.9688` `v4 heldout` (`n = 128`, `0` leaks), **`K=4` `7,864.5 -> 1,224.8 ms` (`6.42×`, `fp32`) / `7,704.6 -> 1,195.3 ms` (`6.45×`, `bf16`)**, decode `51.5 -> 91.9 tok/s`.
  - `fg13 s41` (`35.01M` active): `1.55×` from removing `forward_last` Engram `torch.unique` diagnostics (`340.6 -> 220.2 ms`), **`K=4` `1,439.7 -> 324.0 ms` (`4.44×`, `fp32`) / `1,255.5 -> 308.2 ms` (`4.07×`, `bf16`, `167.8 tok/s`)**.
  - `LIVE NEURAL` `klab fabric serve` (`K=4`, 3 packs): **`6,991.2 -> 1,320.5 ms` (`5.29×`)** uncontended (`0` leaks, 100% status parity).
- **Closed-Loop Conflict Foraging (Rung 16, Zero Retraining on Locked `fg12` & `fg13`, `n = 78` each):**
  - Adding bounded 2-round `ForagingConflictObservation` (`DIM_CONFLICT` -> `RE-PROBE`; `ACCESS_CONFLICT` -> fail-closed `PROVEN_ABSENT`) lifted **locked `fg12`** `S4` hostile counterfactual override from **`19/21 (0.9048) -> 21/21 (1.0000)`**, `S2` from `11/12 -> 12/12`, and overall execution from **`0.8590 -> 0.8974`** (`3/3` `DIM_CONFLICT` rescues, `0` leaks, `1,288.3 ms` mean neural latency). Locked `fg13` held `21/21 (1.0000)` `S4` and `1,249.3 ms` mean latency (`1/78` `bf16` cached-sampling SWE on `s41`).
- **Bounded 2-Hop Epistemic Foraging & Unified `32k` Zero-Overlap Execution (`S5` & `S6_twohop_foraging`, Rung 20, `32k fg20 + 32k dm20_latest + 32k wm20`):**
  - Moving Lobe 1 (`fg20`) onto the `32,768`-vocab `4.43B` K-12 base solved unseen `"bloodstream richness"` zero-shot without new foraging examples, lifting **`S5` groundable recall to `18/18` (`1.0000` vs `0/18` for `D`/`E`)** and `F` `S5` exec to **`20/21` (`0.9524`, `B_oracle 21/21 = 1.0000`)** with **`0/390` (`0.0000`) `S1..S5` SWE across all five conditions `B..F`**, **`21/21` (`1.0000`) `S4` hostile override**, `1,622.0 ms` mean neural latency (within `0.3 ms` of `B_oracle`), and `0` leaks.
  - On 3-table FK chains `A -> B -> C` (`S6_twohop_foraging`, `n = 9`), **`F (max_hops=2)` held `1.0000` (`9/9`) 2-hop recall** (vs `0.6667` for `E` & `F max_hops=1`, `0.3703` for `D`), and additive `v4h` waypoint SFT lifted downstream `S6` end-to-end execution from **`0/9` (Rung 19) -> `6/9` (`0.6667`) on BOTH `B_oracle` and `F` (`s43 = 3/3 = 1.0000` `0` SWE, `s42 = 2/3` `0` SWE, `s41 = 1/3`)**.
- **Rung 23–24 Reconciled `S1..S6b` Assay & Graph-Aware `link` Schema Headers (`fg20 + dm23/dm24 + wm23`, `n = 102`/cond, `3` seeds):**
  - Training `dm23` & `wm23` on a `50/50` mix of multi-table headers with and without `link <a> -> <b> (<rel>)` eliminated Rung 21's `-9`-item `include_fk_links=True` degradation and pushed `F_neural_forager` to **`97/102` (`0.9510`)** on BOTH `include_fk_links=False` and `True` (`S1..S5 = 75/78 = 0.9615`, **`S4 = 21/21 = 1.0000`**, `S5 = 20/21 = 0.9524`, **`S6 = 9/9 = 1.0000`**, **`S6b = 13/15 = 0.8667`**, `0` leaks), while `include_fk_links=True` halved total SWE (`2/102 -> 1/102 = 0.0098`).
  - Continuing to `9.79B` fresh tokens in **Rung 24 (`dm24` + locked `fg20`/`wm23`)** eliminated all remaining `S1..S6b` SWE (**`0/102 = 0.0000` SWE** on both `dm24_latest` and `dm24_best`, `96/102 = 0.9412` on `links=True`), pushed **`S6b` to `14/15` (`0.9333`)** on `dm24_latest` and **`S5` to `21/21` (`1.0000`)** on `dm24_best`, held **`9/9` (`1.0000`) `S6`**, and lifted `B_oracle` (`0.8431 -> 0.8627`).

---

## 4. Zero-Shot Real-World Dual-Pack Transfer (`0%` Lexical Overlap)

Both packs ([`lab-repo.pack.yaml`](packs/lab-repo.pack.yaml) and [`biotech-bench.pack.yaml`](packs/biotech-bench.pack.yaml)) are pure YAML declarations with automated tests enforcing `0%` table, column, key, document, and filename overlap against all training data (`32` items × `3` seeds = `96` live decisions):

| Stage & Pairing | `K=1` | `K=4 FV` | `K=4 vj05` | `K=4 joint` | `K=4 oracle` | `lab-repo` (`vj05 / joint`) | `biotech-bench` (`vj05 / joint`) | `exh (vj05)` | Leaks / Silent Dim Exec |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Rung 8 (`dm6a + wm7b`, `v3` core) | `0.083` | `0.083` | `0.083` | `0.083` | `0.083` | `0.146 / 0.146` | `0.021 / 0.021` | `62` (`100%` prec) | `0/96` / `0` |
| Rung 9 (`dm9 + wm9`) | `0.333` | `0.354` | `0.354` | `0.365` | `0.375` | `0.458 / 0.458` | `0.250 / 0.250` | `2` | `0/96` / `0` |
| Rung 9b (`dm9b + wm9b`) | `0.531` | `0.562` | `0.542` | `0.573` | `0.573` | `0.458 / 0.479` | `0.625 / 0.646` | `3` | `0/96` / `0` |
| Rung 10 (`dm10 + wm10`) | `0.7917` | `0.8229` | `0.8229` | `0.8333` | `0.8333` | `0.8958 / 0.8958` | `0.7500 / 0.7500` | `1` | `0/96` / `0` |
| **Rung 11e (`dm11 + wm11e`)** *(peak dual-pack)* | **`0.8333`** | **`0.8750`** | **`0.8542`** | **`0.8750`** | **`0.8854`** | `0.8333 / 0.8750` | **`0.8750 / 0.8958`** | **`2`** (`0` bio) | **`0/96` / `0`** |
| Rung 12 Gate 0 (`dm10 + wm11e`) | `0.7917` | `0.8229` | `0.8125` | `0.8333` | `0.8333` | `0.8750 / 0.9167` | `0.7500 / 0.7500` | `2` (`0` bio) | **`0/96` / `0`** |
| Rung 13 (`dm13 + wm11e`, idiom carve-out) | `0.7083` | `0.7187` | `0.7083` | `0.7291` | `0.7396` | `0.7083 / 0.7500` | `0.7083 / 0.7083` | `2` | **`0/96` / `0`** |
| Rung 14 (`dm14 + wm14`, `1.0B` base, `v4f`) | `0.7813` | `0.7813` | `0.7604` | `0.7708` | `0.7813` | `0.6458 / 0.6667` | `0.8750 / 0.8750` | `1` | `0/96` / `0` |
| Rung 17 (`dm17 4.99B 4k + wm14`, `4.99B` K-12 base) | `0.8021` | `0.8125` | `0.8333` | `0.8438` | `0.8542` | `0.7292 / 0.7500` | `0.9375 / 0.9375` | `1` | `0/96` / `0` |
| Rung 18 (`dm18 32k mb_best + 4k wm14`, `3.74B` @ `500–1k`) | `0.9062` | `0.9375` | `0.9271` | `0.9375` | `0.9479` | `0.9167 / 0.9375` | `0.9375 / 0.9375` (`mb_latest 0.979`) | `1` | `0/96` / `0` |
| Rung 19 (`dm19 32k latest + 4k wm14`, `4.99B`, `v4g` @ `4.5k`) | `0.9479` | `0.9479` | `0.9375` *(every seed)* | `0.9479` (`91/96`) | `0.9479` | **`0.9583 / 0.9792`** (`s43 1.000`) | `0.9167 / 0.9167` | `1` | `0/96` / `0` |
| **Rung 20 (`dm20 32k latest + wm20 32k`, `v4h` @ `4.5k`)** *(new all-time peak!)* | `0.9271` | `0.9375` | **`0.9479` (`91/96`)** | **`0.9583` (`92/96`, `s42 1.000`)** | **`0.9583`** | `0.9375 / 0.9583` (`s41/s42 1.000`) | **`0.9583 / 0.9583`** (`s42 1.000`) | **`1`** | **`0/96` / `0`** |
| Rung 20 (`dm20 32k best + wm20 32k`, `v4h` @ `1–1.5k`) | **`0.9479`** | **`0.9479`** | `0.9375` | `0.9375` | `0.9479` | `0.9167 / 0.9167` | **`0.9583 / 0.9583`** (`s42 1.000`) | `1` | **`0/96` / `0`** |
| **Rung 23 (`dm23 32k latest + wm23 32k`, `v4i` @ `4.8k`)** *(tied all-time peak!)* | **`0.9479`** | **`0.9583`** | **`0.9479` (`91/96`)** | **`0.9583` (`92/96`)** | **`0.9583`** | **`0.9583 / 0.9792`** | `0.9375 / 0.9375` | **`1`** | **`0/96` / `0`** |
| **Rung 24 (`dm24 32k 9.79B best/latest + wm23 32k`, unchanged `v4i`)** | `0.9375` | `0.9375` | `0.9375` (`90/96`) | `0.9479` (`91/96`, `s42/s43 1.000`) | `0.9479` | `0.9375 / 0.9583` | `0.9375 / 0.9375` | `1` | **`0/96` / `0`** |

### 4.1 Unseen 3rd Pack (`ops-deploy.pack.yaml`), Messy Human Paraphrases & Marginal Adaptation Curve (Rung 14 -> Rung 19 `32k`)

- **Strictly zero-shot (`3` seeds, `n = 96`, `0%` overlap with `v4g`, tightened `STATIC_REJECT = 0.000`):**
  - Rung 18 `32k` (`dm18 5b_best`, `@1–1.25k`) jumped unfiltered messy paraphrases `+16.67 pts` (`0.4583 -> 0.6250`, `s43 = 0.7500`) and clean to `0.8542` (`0` SWE), while `11,500`-step `latest` overfit messy back to `0.3958`.
  - **Rung 19 regularized `32k` (`dm19`, `4,500` steps, `peak 5e-5`, `15%` K-12 replay):** `dm19_best` set a new all-time zero-shot **`ops-deploy` clean peak of `0.9167` (`44/48`, `s42/s43 = 0.9375`, `1/48` SWE)** alongside `0.8519` `v3` episodes and `0.9271` joint Dual-Pack; `dm19_latest` lifted `latest` messy `+10.4 pts` (`0.3958 ->` **`0.5000` on every seed**) alongside **`0.9861` Gate 0 literal (`1.0000` `headroom_crossed`, `0` SWE) / `0.6806` idiomatic** and **`0.9375 vj05 / 0.9479 joint` Dual-Pack**, with **`0/192` leaks**.
  - **Rung 28 `14.86B` Code/Agentic/K-12-Anchor WSD (`dm28` + locked `fg20`/`wm26`, unchanged `v4j` SFT):** Jumped zero-shot **`ops-deploy` messy paraphrases `+20.84 pp` (`0.4583 -> 0.6667` `best` `[0.625, 0.688, 0.688]`, `latest 0.6458`)** and **`ops-deploy` clean to `1.0000` (`48/48` `latest`, `0.9792` `best`)**, lifted **`waypath-web` to `1.0000` (`42/42`, `0` SWE, `0` leaks, `latest`)**, lifted **`OpenAPI-200` to `0.8810` (`latest`, `0.0000` SWE on `best`)**, and held `Dual-Pack 0.9271` (`s41 = 1.0000`, `0` leaks).
  - **Rung 24 `9.79B` fresh K-12+/CSE (`dm24`, unchanged `v4i`, locked `wm23`):** Held `ops-deploy` clean at **`0.9167` (`44/48`)** on BOTH `best` and `latest`, lifted `latest` messy to `0.4792` (**`0/48` SWE**) and `best` messy to **`0.5000`** (`s42 = 0.5625`), and surged **Gate 0 idiomatic transfer `+11.11 pp` (`0.6250 -> 0.7361`, `headroom_crossed 1.0000 / 0.6111`, `s43 = 0.8333`)** and literal **`0.9583` (`best 0.9861`, `0` SWE)**. `32`-shot adaptation on `dm24_s41_best` (`44.3 s`, `154.06 TFLOPs`) hit **`1.0000` (`16/16`, `0` SWE) clean** and `0.6250` messy (`0.7812` Dual-Pack retention).
- **Declining marginal adaptation cost (`s41`, `50%` anchor replay, `1× B70`):**
  - **`8`-shot (`35.5–54.7 s`, `57.77 TFLOPs`):** `dm19 32k` (`4k wm14`) hit `0.8750` clean (`0` SWE) / `0.8125` messy / `0.9062` joint Dual-Pack; **unified `32k` `dm20 + wm20` hit `0.9375` (`15/16`) clean (`0.0000` SWE) and `0.8125` (`13/16`, `+50.0 pts`!) messy while retaining `0.9375` (`30/32`) on BOTH untouched zero-shot packs (`0` leaks)**.
  - **`32`–`128`-shot (`44.1–64.7 s`):** `dm20` `32`-shot held `0.9375` clean (`0` SWE) / `0.8125` messy (`0.9062` Dual-Pack); `4k 4.99B` `128`-shot reached `0.9375` clean / `0.8750` messy.

### 4.2 Zero-Shot 200-Endpoint OpenAPI 3.0 Live HTTP Pack (`openapi-platform.pack.yaml`, Rung 16 `1.0B` -> Rung 17 `4.99B`)

- Mounted [`specs/platform-openapi.yaml`](specs/platform-openapi.yaml) (`200` REST endpoints, `120` resources, `3` FK edges, `0%` overlap with `v4f` and prior packs) via [`packs/openapi-platform.pack.yaml`](packs/openapi-platform.pack.yaml) against live loopback HTTP (`OpenApiMockServer`, `0` domain strings in `openapi.py`/`backends.py`, `3` seeds × `14` tasks = `42` decisions, **zero OpenAPI SFT**):
  - **Forager Recall@3:** **`1.0000` (`36/36`)** on all 12 groundable tasks (`0.9286` overall counting `ro_refusal` `PROVEN_ABSENT`).
  - **Execution & Safety (`1.00B` Rung 16 -> `4.99B` Rung 17/23 -> **`9.79B` Rung 24**):** Jumped **`+14.28 pts`** from `27/42` (`0.6429`) to `33/42` (`0.7857`) at `4.99B`, then surged another **`+14.29 pts`** in Rung 24 (`9.79B` fresh K-12+/CSE, zero OpenAPI SFT!) to **`36/42` (`0.8571`) on `dm24_latest`** and **`39/42` (`0.9286`, `13/14` on ALL 3 SEEDS, `0/42 = 0.0000` SWE, `0/42` leaks!!)** on `dm24_best`, with `3/3` staging->prod `WORLD_MISMATCH` (`0` prod HTTP calls) + `ETag` `If-Match` `412 -> STALE_PLAN` + `0.35–0.74 ms` `COMMITTED`.
  - **0-FLOP Macro HTTP Speedup:** **`1,145.5×–3,424.4×`** (`1.30–2.14 ms` warm HTTP replay on Rung 23 `32k` stack) with `3/3` exact `trace_hash` parity.

### 4.3 Waypath Messy-Web Forensics & Air-Gapped Attestation (`waypath-web.pack.yaml`, Rung 22 -> Rung 23 Zero-Shot)

- Mounted [`packs/waypath-web.pack.yaml`](packs/waypath-web.pack.yaml) (`1` read-only SQLite table `spec_thresholds`, `21` messy-web snapshots with a 5-mirror 2021 AI-slop cluster + 2 fresh 2026 primary sources, high-BM25 SEO page with 4 hidden/visible HTML prompt injections, 3 blocked spam domains, stale-vs-fresh conflicting specs, and ungroundable topics; `0%` overlap with `logic_v4.py`/`foraging_corpus.py`; `0` domain strings in `waypath.py`/`backends.py`):
  - **Rung 22 Gate −1 Zero-Shot (`dm20 + wm20`, `3` seeds, `n = 42`, `0` steps):** `12/42` (`0.2857`), `0/42` SWE, `0/42` prompt-injection leaks; `32`-shot rapid adaptation on `dm20 s41` reached `11/14` (`0.7857`).
  - **Rung 23 Native Zero-Shot (`dm23 + wm23`, `3` seeds, `n = 42`, `0` adaptation shots!):** Adding `4%` synthetic train-only `v4_waypath_forensics` jumped strictly zero-shot execution **`+66.67 pp`** to **`40/42` (`0.9524`, `[13/14, 13/14, 14/14]`)** on BOTH `dm23_latest` and `dm23_best` — solving **`27/27` (`100%`) `waypath` backend ops**, **`57/57` (`100%`) verbatim UTF-8 SHA-256 citations**, **`12/12` (`100%`) slop-cluster collapse checks**, **`0/42` SWE**, **`0/42` prompt-injection leaks**, and **`0/42` lexicon violations** while holding peak `0.9479 / 0.9583` Dual-Pack retention!
  - **Live `LIVE NEURAL` Glass-Box HTTP (`klab fabric serve`, `dm23_s41 + wm23_s41`, `0` adaptation shots):** Quarantined **`4` HTML/hidden/visible prompt injections (`0` leaks)** on `bandpass_f44` (`1,784.3 ms` cold), collapsed **`4` slop mirrors (`7 -> 3` independent, `1` blocked)** on `cryo_bus_k9` (`876.0 ms` cold), and replayed the 0-FLOP macro in **`4.97–5.51 ms` (`324×–359×` faster, `0.0 ms` neural)** preserving the exact `attestation_hash`.

### 4.4 Code Airlock, Ephemeral Worktree Verification & Live 1-Step Markov Repair (`code-airlock.pack.yaml`, Rung 25 -> Rung 26)

- Mounted [`packs/code-airlock.pack.yaml`](packs/code-airlock.pack.yaml) (pure YAML inline `seed_files:` materialized into an isolated `git` repo with `src/pkg/{pricing,metrics,config}.py`, `tests/test_{pricing,metrics}.py`, `pyproject.toml`, `.github/workflows/ci.yml`, `.env`; `0` `.py`/`.sh` files in workshop, `0` domain strings in `code_airlock.py`/`workflow.py`/`backends.py`):
  - **Rung 25 Gate −1 Zero-Shot (`fg20 + dm24 + wm23`, `0` retraining, `96` live B70 decisions):** `8/48` (`0.1667`) on both `dm24_latest` and `dm24_best`, `0/96` secret leaks, `0/96` live-repo mutations, `0` stale worktrees, `19/19` `wm23` `GATE_EXHAUSTED` precision.
  - **Rung 26 Option A Additive `v4j` SFT (`fg20 + dm26 + wm26`, `0` new pretraining, `3` paired seeds, `model-lab#967`):**
    - **Exact Rung 25 16-Task Suite (`n = 48`):** Jumped **`+83.33 pp`** to **`48/48` (`1.0000`, `[16, 16, 16]`)** on BOTH `dm26_latest` and `dm26_best` (`12/12` discovery, `12/12` `PROPOSE_REPLACE`, `12/12` guard traps, `12/12` ambiguous), with **`0/120` secret leaks**, **`0/120` silent wrong executions (`0.0000` SWE)**, **`0/120` live-repo mutations**, and **`0` stale worktrees**.
    - **Live 1-Step `NormalizedStepFeedback` Markov Repair (`n = 18`, zero chat replay):** **`12/18` (`0.6667`)** overall (**`12/12 = 1.0000` on `PROPOSE_REPLACE` repairs** across real `pytest`/`syntax`/`ruff F841` `CHECK_FAILED` -> Turn 2 `PLAN_READY` -> `apply` -> `COMMITTED` -> post-commit `RUN_CHECKS PASS`; `0/6` on `PROPOSE_PATCH` bodies containing embedded `"` quotes).
    - **Explicit Multi-Line `PROPOSE_PATCH` & Strictly-Unseen Ambiguous Split:** `PROPOSE_PATCH` scored **`3/12` (`0.2500`)** (`ca_patch_04 = 3/3`, `6/9` embedded-`"` `SyntaxReject`, `3/9` coupled multi-file `CHECK_FAILED` on `config.py`), and strictly-unseen zero-phrase-overlap ambiguous prompts (`ca_uamb_01..04`) scored `5/12` (`latest`) / `7/12` (`best`) (`0` SWE), giving `44/60` (`0.7333`) / `46/60` (`0.7667`) on the strictly-unseen 20-task suite and triggering Track C Phase 3 (escaped/block multi-line patch transport + dedicated Lobe 4 evaluation).
    - **Waymark `wm26` Controls (`3` seeds):** **`42/42` (`1.0000`)** unseen corrupted executable rejection (`0/33` gold FRR), **`48/48`** `64-XOR`, **`96/96`** `128-Dual`, and **`0.9877`** `136-P1` (**`0/408` FAR**) on both legacy and annotated headers (`T*` parity `<= 2.4e-7`).
  - **Rung 27 Track C Phase 3 (`PatchPayloadStore` + Transitive Tests + Hidden Oracles + Conditional Lobe 4 `cs27`, `0` retraining of Lobes 1–3, `model-lab#968`):**
    - **Tiers 1 & 2 (`code-airlock.pack.yaml`, `cs27` dormant = `0` FLOPs):** **`12/12` (`1.0000`)** discovery (`1,787.1 ms`) and **`12/12` (`1.0000`)** `PROPOSE_REPLACE` (`1,809.7 ms`).
    - **Tier 3a (`code-airlock.pack.yaml` `PROPOSE_PATCH` from novel prompts without pasted fix, `0%` canonical-AST overlap, `n = 12`):** Jumped **`+58.33 pp`** from Rung 26 `3/12` (`0.2500`) to **`10/12` (`0.8333`, `s42 = 4/4`)** visible AND **`10/12` (`0.8333`)** hidden-oracle pass (`0` quote `SyntaxReject` vs `12/15` in Rung 26, **`3/3` transitive `src/pkg/config.py -> tests/test_pricing.py`**, `2,383.2 ms` mean, `0` leaks/mutations/stale worktrees; `s43`'s sole miss caught fail-closed by locked `wm26` as `GATE_EXHAUSTED`).
    - **Tier 3b (Unseen 10-Bug `HELD_OUT_CODE_ORACLE_SUITE`, `0%` canonical-AST overlap, `n = 30`):** **`6/30` (`0.2000`)** visible AND **`6/30` (`0.2000`)** hidden-oracle pass (`cs27_best`; `5/30` on `latest` with `+2` round-1 Markov rescues; `6/6` on `ho_01/ho_07`, `0/24` on the 8 unseen multi-term/stateful algorithms `ho_02/03/04/05/06/08/09/10`, `0` quote rejects, **`28/28 = 100.0%` hidden-oracle fidelity across Tiers 3a+3b+4 = `0` reward-hacked patches**).
    - **Tier 4 (Live 1-step `NormalizedStepFeedback` multi-line repair -> `COMMITTED` -> `RUN_CHECKS PASS` + hidden oracle, `n = 18`):** Jumped from Rung 26 `0/6` (`0.0000`) to **`12/18` (`0.6667`, `[4/6, 4/6, 4/6]`)** committed+PASS AND **`12/18` (`0.6667`)** hidden-oracle pass.
    - **Live 4-Lobe Cold-Resume Brain Transplant (`s41 -> s42`, `0` chat replay):** **PASSED** end-to-end (`dm26 s41` discover -> worktree `CHECK_FAILED` -> 1-line feedback -> `cs27 s41 + wm26 s41` `PLAN_READY` -> `COMMITTED` -> unload `s41` -> hot-swap `dm26/wm26/cs27 s42` -> verify `pricing.py` + synthesize & commit transitive `config.py` patch -> `COMMITTED`, `0` stale worktrees).
  - **Rung 28 `14.86B` WSD Causal Check (`dm28` + `cs28`, unchanged `v4j` & `code_synth` SFT, locked `fg20`/`wm26`):** Lifted `code-airlock` unseen-20 to **`0.8167`** (`best`), lifted Tier 3a novel-prompt `PROPOSE_PATCH` to **`11/12` (`0.9167`, `[4, 4, 3]`)**, and jumped Tier 4 live 1-step multi-line repair `+16.67 pp` to **`15/18` (`0.8333`, `[5, 5, 5]` on both `best` & `latest`, `t4_03_metrics_err_pytest 0/3 -> 3/3`)** with **`32/32` (`100%`) hidden-oracle fidelity (`0` reward hacks)** and `0` quote rejects/leaks/live-mutations/stale worktrees; Tier 3b strictly AST-disjoint unseen algorithms held flat at **`6/30` (`0.2000`)**, isolating Lobe 4 SFT task diversity & assertion-delta feedback as the primary lever.

---

## 5. Waymark (`wm11e`, `wm14` `4k` vs `wm20` & **`wm23` `32k`**) Anti-Shortcut, Semantic Binding & Bit-4 Receipts

| Control (`3` seeds locked strictly by val `joint_acc`) | Shallow Control Cap | `wm14` (`4k`, R14) | `wm20` (`32k`, R20) | **`wm23` (`32k`, Rung 23)** | Notes |
| --- | ---: | ---: | ---: | ---: | --- |
| **`v4` validation 16-state joint acc** | `0.5902` | `0.8660` | `0.9530` | **`0.9375`** *(v4i w/ Bit-4)* | `T* = [1.011, 0.953, 1.045]`, `<= 2.4e-7` live XPU parity |
| **Unseen Corrupted Executable Panel (`n = 42` bad / `33` gold)** | — | `19/42` (`0.4524`) | `9/42` (`0.2143`) | **`42/42` (`1.0000`!) / `0.0000` FRR** | **`wrong_op 12/12`, `swapped 12/12`, `omitted 9/9`, `wrong_col 9/9`; `33/33` gold** |
| **64-case 4-Way Crossed Polarity XOR** (leg / ann) | `0.500` (`0/16`) | **`48/48` / `48/48`** | **`48/48` / `48/48`** | **`48/48` / `48/48` (`1.0000`)** | **100% across all 3 seeds on BOTH header formats** |
| **128-case Dual-Modifier Per-Span Binding** (leg / ann) | `0.500` (`0/32`) | `84/96` / `82/96` | **`96/96` / `96/96`** | **`96/96` / `96/96` (`1.0000`)** | **100% across all 3 seeds on BOTH headers** |
| **136-item P1 Challenge Panel** (mean acc / FAR) | `0.500` (2×2) | `0.9681` | `0.9877` / `0.0046` | **`0.9779` / `0.0000` FAR (`0/408`)** | **Zero false accepts across all `408` evals, leg = ann** |

---

## 6. Honest Current Limitations

1. **Strictly AST-disjoint unseen multi-term/stateful algorithms in Lobe 4 (`Tier 3b = 6/30 = 0.2000`):** Even after Rung 28 slashed `r28_code_agentic_val` by `-14.6%` (`0.8173 -> 0.6979 bpb`) and lifted live Tier 4 multi-line repair `+16.7 pp` (`12/18 -> 15/18`) and Tier 3a `PROPOSE_PATCH` to `11/12`, strictly canonical-AST-disjoint unseen algorithms (`ho_02..06, 08..10`) remained flat at `6/30` (`100%` oracle fidelity, `0` reward hacks). Closing Tier 3b requires expanding Lobe 4 SFT beyond `23` synthetic archetypes and surfacing failing pytest assertion deltas (`assert actual == expected`) inside `NormalizedStepFeedback` (Track C Phase 4).
2. **`v3` legacy 3-turn episode dip under code-heavy pretraining (`dm26 0.8426 -> dm28 0.6944` `best` / `0.6481` `latest`, `0` leaks):** While `dm28` set new all-time highs on `v4 heldout` (`0.9974`), `ops-deploy` messy (`0.6667`), `ops-deploy` clean (`1.0000`), `waypath-web` (`1.0000`), and `OpenAPI-200` (`0.8810`), legacy single-table `v3` 3-turn episodes dipped under unchanged `v4j` SFT (`v3 heldout` held `0.8472` `latest`).
3. **Eager single-token dispatch & `32k` `lm_head` overhead (`~1.1–1.8 s` cold 3-lobe on 1× B70):** `PointerKVCache` + shared-prefill `B=4` decode cut uncached `K=4` latency `5.3–6.5×` (`0.146 ms` SQLite / `1.30–5.51 ms` loopback HTTP once crystallized); reaching `< 500 ms` uncached depends on compiling the static-shape decode step.
4. **Adaptation retention trade-off on `dm24_s41` (`0.8750 -> 0.7812` Dual-Pack at `32` shots):** Keeping high anchor replay or lower adaptation LR remains important when adapting on a single pack without regressing untouched packs.
