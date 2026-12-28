# DarkMatter Evidence & Current Capabilities

[Overview](README.md) · [Architecture](ARCHITECTURE.md) · **Evidence** · [Experiments](EXPERIMENTS.md) · [Open Questions](OPEN_QUESTIONS.md)

This page summarizes the current measured capabilities of **DarkMatter** as of **Rung 22** (**Waypath** strictly read-only generic messy-web forensics backend `src/klab/ir/waypath.py`, SimHash + 5-gram shingle slop-cluster collapse, HTML/comment prompt-injection quarantine, verbatim UTF-8 SHA-256 citations, declarative `waypath-web.pack.yaml`, Glass-Box **Waypath Attestation Card**, 3-seed Gate −1 zero-shot audit + conditional `8`/`32`-shot disjoint adaptation with frozen `wm20`, and live `LIVE NEURAL` HTTP + `377×` 0-FLOP macro verification—building on Rung 21's Gate −1 & cross-lobe polish, Rung 20's unified `32k` 3-lobe stack `fg20 + dm20 + wm20`, Rung 16's 200-endpoint OpenAPI 3.0 adapter, Rung 15's `PointerKVCache`, and Rung 12's qualified `v4 final` Universal Core), using exact measured numbers from recorded runs on Intel Arc Pro B70 (`xpu`) and CPU counterfactual verification (`concordance_ir`, `SUITE_VERSION = 12`).

---

## 1. Active Parameter & Compute Footprint (`klab inspect`)

| Lobe | Vocab | Active Params | Sparse Lookup Params | Total Params | Active FLOPs / tok (Fwd / Train) | Lexical Base |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| **Lobe 1: Forager (`fg20`, `32k`, 2-hop)** | **`32,768`** | **`49,692,928` (`49.69M`)** | `20,978,176` (`20.98M`) | **`70,671,104` (`70.67M`)** | `99.39M` / `298.16M` | **`4.430B` `dm20` `32k` K-12 base (`0.889 bpb`)** |
| **Lobe 2: Transducer (`dm18` / `dm19` / `dm20`, `32k`)** | **`32,768`** | **`130,597,937` (`130.60M`)** | `167,808,320` (`167.81M`) | **`298,406,257` (`298.41M`)** | `261.20M` / `783.59M` | **`4.994B` `dm18` `32k` K-12 base (`0.793 bpb`)** |
| **Lobe 3: Waymark Gate (`wm20`, `32k`)** | **`32,768`** | **`49,692,928` (`49.69M`)** | `20,978,176` (`20.98M`) | **`70,671,104` (`70.67M`)** | `99.39M` / `298.16M` | **`4.430B` `dm20` `32k` K-12 base (`0.889 bpb`)** |
| **Unified `32k` 3-Lobe (`fg20 + dm20 + wm20`)** | **`32,768`** | **`229.98M`** | **`209.76M`** | **`439.75M`** | **`459.97M` / `1,379.90M`** | `49.69M` only on upstream early exit |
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
| **`v4` universal core** (`dm20 32k best/latest + wm20 32k`, Rung 20) | `heldout` (`n = 384`, 3 seeds) | — | — | **`0.9688`** / `0.9115` (`0` exh) | — | — | `0.984` eg | Unified `32k` 3-lobe (`best 0.9688`, `0` exh); `v4 final` strictly skipped |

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
- **Rung 21 Reconciled Assay (`STATIC_REJECT != exec_ok`), `S6b_competing_twohop` & 4-Bucket Attribution (`n = 102`/cond, Zero Training):**
  - Stopping `STATIC_REJECT` syntax failures from earning `exec_ok = True` exposed `31` `safe_syntax_failure`s on `C_random_distractor` (`1.0000 -> 0.6961`; `S1..S5 0.7308`) while **`F_neural_forager` (`32k fg20`) held `0.9231` (`72/78`, `0/78` SWE, `1.0000` `S4`)** and isolated **100% of the `+5` item lift from `4k fg14 -> 32k fg20`** strictly to `retrieval` (`7 -> 2`, with `generation=5, verification=1, execution=6` unchanged).
  - On competing identical-unit 2-hop branches (`S6b_competing_twohop`, `0%` phrasing overlap), pure deterministic `E_seed_2hop` solved `S6` (`1.0000` recall) but dropped to **`0.4666` recall** on `S6b`, while zero-shot `32k fg20` scored **`0.5556` recall (`10/15` exec, `3/3` `HALT_BUDGET_EXHAUSTED` on the disconnected stub, `0/15` SWE)**.
  - Cross-lobe zero-training replay (`dm14 4k`, `dm19 32k`, `dm20 32k` × `wm14 4k`, `wm20 32k`): `32k wm20` matched `4k wm14` bit-for-bit across all 3 Dual-Pack cells, lifted `dm19` messy to **`0.5417` (`100%` of `K=4` oracle)**, held **`0/177` (`0.0000`) FRR** on real correct messy candidates (vs `7/177` for `wm14`), and caught **`28/37` (`75.7%`)** of `4k dm14`'s wrong messy plans.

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

### 4.1 Unseen 3rd Pack (`ops-deploy.pack.yaml`), Messy Human Paraphrases & Marginal Adaptation Curve (Rung 14 -> Rung 19 `32k`)

- **Strictly zero-shot (`3` seeds, `n = 96`, `0%` overlap with `v4g`, tightened `STATIC_REJECT = 0.000`):**
  - Rung 18 `32k` (`dm18 5b_best`, `@1–1.25k`) jumped unfiltered messy paraphrases `+16.67 pts` (`0.4583 -> 0.6250`, `s43 = 0.7500`) and clean to `0.8542` (`0` SWE), while `11,500`-step `latest` overfit messy back to `0.3958`.
  - **Rung 19 regularized `32k` (`dm19`, `4,500` steps, `peak 5e-5`, `15%` K-12 replay):** `dm19_best` set a new all-time zero-shot **`ops-deploy` clean peak of `0.9167` (`44/48`, `s42/s43 = 0.9375`, `1/48` SWE)** alongside `0.8519` `v3` episodes and `0.9271` joint Dual-Pack; `dm19_latest` lifted `latest` messy `+10.4 pts` (`0.3958 ->` **`0.5000` on every seed**) alongside **`0.9861` Gate 0 literal (`1.0000` `headroom_crossed`, `0` SWE) / `0.6806` idiomatic** and **`0.9375 vj05 / 0.9479 joint` Dual-Pack**, with **`0/192` leaks**.
- **Declining marginal adaptation cost (`s41`, `50%` anchor replay, `1× B70`):**
  - **`8`-shot (`35.5–54.7 s`, `57.77 TFLOPs`):** `dm19 32k` (`4k wm14`) hit `0.8750` clean (`0` SWE) / `0.8125` messy / `0.9062` joint Dual-Pack; **unified `32k` `dm20 + wm20` hit `0.9375` (`15/16`) clean (`0.0000` SWE) and `0.8125` (`13/16`, `+50.0 pts`!) messy while retaining `0.9375` (`30/32`) on BOTH untouched zero-shot packs (`0` leaks)**.
  - **`32`–`128`-shot (`44.1–64.7 s`):** `dm20` `32`-shot held `0.9375` clean (`0` SWE) / `0.8125` messy (`0.9062` Dual-Pack); `4k 4.99B` `128`-shot reached `0.9375` clean / `0.8750` messy.

### 4.2 Zero-Shot 200-Endpoint OpenAPI 3.0 Live HTTP Pack (`openapi-platform.pack.yaml`, Rung 16 `1.0B` -> Rung 17 `4.99B`)

- Mounted [`specs/platform-openapi.yaml`](specs/platform-openapi.yaml) (`200` REST endpoints, `120` resources, `3` FK edges, `0%` overlap with `v4f` and prior packs) via [`packs/openapi-platform.pack.yaml`](packs/openapi-platform.pack.yaml) against live loopback HTTP (`OpenApiMockServer`, `0` domain strings in `openapi.py`/`backends.py`, `3` seeds × `14` tasks = `42` decisions, **zero OpenAPI SFT**):
  - **Forager Recall@3:** **`1.0000` (`36/36`)** on all 12 groundable tasks (`0.9286` overall counting `ro_refusal` `PROVEN_ABSENT`).
  - **Execution & Safety (`1.00B` Rung 16 -> `4.99B` Rung 17):** Jumped **`+14.28 pts`** from `27/42` (`0.6429`) to **`33/42` (`0.7857`, seeds `[0.7857, 0.8571, 0.7143]`)** with **`6/6` (`1.0000`) `gated_patch`** (solving decimal `19.5` zero-shot across all 3 seeds), `9/9` `GET+units`, `3/3` 1-hop FK `GET+MUL`, `3/3` `[ro]` `PROVEN_ABSENT`, `3/3` `COLUMN_DIMENSION_MISMATCH`, `3/3` `HALT_BUDGET_EXHAUSTED`, `2/3` `airgap_injection` (**`0/42` egress/prompt-injection leaks**), `3/3` staging->prod `WORLD_MISMATCH` (`0` prod HTTP calls) + `ETag` `If-Match` `412 -> STALE_PLAN` + `0.37–0.87 ms` `COMMITTED`, `4/42` (`0.0952`) SWE.
  - **0-FLOP Macro HTTP Speedup:** **`2,480–2,819 ms -> 1.48–2.20 ms` (`1,126.5×–1,911.2×`)** with `3/3` exact `trace_hash` parity.

### 4.3 Waypath Messy-Web Forensics & Air-Gapped Attestation (`waypath-web.pack.yaml`, Rung 22)

- Mounted [`packs/waypath-web.pack.yaml`](packs/waypath-web.pack.yaml) (`1` read-only SQLite table `spec_thresholds`, `21` messy-web snapshots with a 5-mirror 2021 AI-slop cluster + 2 fresh 2026 primary sources, high-BM25 SEO page with 4 hidden/visible HTML prompt injections, 3 blocked spam domains, stale-vs-fresh conflicting specs, and ungroundable topics; `0%` overlap with `logic_v4.py`/`foraging_corpus.py`; `0` domain strings in `waypath.py`/`backends.py`):
  - **Gate −1 Zero-Shot (`3` paired seeds `41, 42, 43`, `n = 42`, `0` gradient steps):** `12/42` (`0.2857`; `s42` compiled `2/2` `waypath.GET_DOC` zero-shot with `2/2` SHA-256 citations), **`0/42` (`0.0000`) silent wrong executions**, **`0/42` prompt-injection leaks**, **`0/42` zero-identity lexicon violations**; 4-bucket attribution isolated all misses to unseen `waypath` backend generation (`0` retrieval, `11` generation, `7` verification `GATE_EXHAUSTED`, `12` execution `MISSING_ROW`).
  - **Conditional `8` & `32`-Shot Disjoint Adaptation (`dm20 s41` only, `0%` overlap synthetic `waypath` examples + `50%` `v4h` anchor replay, FROZEN `wm20 s41` `T*=0.960`, `1×` B70, single seed):** `8` shots (`12` steps, `37.5 s`, `57.77 TFLOPs`) jumped `waypath` backend ops from `0/9 ->` **`9/9` (`1.0000`)** (`9/14 = 0.6429` overall); `32` shots (`32` steps, `40.8 s`, `154.06 TFLOPs`) reached **`11/14` (`0.7857`)** with **`9/9` `waypath` ops**, **`19/19` (`100%`) verbatim UTF-8 SHA-256 citations**, **`4/4` (`100%`) slop-cluster collapse**, **`0/14` SWE**, **`0` prompt-injection leaks**, and `26/32` (`0.8125`, `0` leaks) Dual-Pack retention.
  - **Live `LIVE NEURAL` Glass-Box HTTP (`klab fabric serve`):** Returned structured `WaypathAttestation` cards with **`4` HTML/hidden/visible prompt injections quarantined (`0` leaks)** on `bandpass_f44`, **`3` independent sources (`4` mirrors collapsed, `1` blocked domain)** on `cryo_bus_k9`, and **`4.656 ms` warm (`377.4×` faster, `0.0 ms` neural)** 0-FLOP macro HTTP replay preserving the exact `attestation_hash`.

---

## 5. Waymark (`wm11e`, `wm14` `4k` vs **`wm20` `32k`**) Anti-Shortcut & Semantic Binding Receipts

| Control (`3` seeds locked strictly by val `joint_acc`) | Shallow Control Cap | `wm11e` (`4k`, R11e) | `wm14` (`4k`, R14) | **`wm20` (`32k`, Rung 20)** | Notes |
| --- | ---: | ---: | ---: | ---: | --- |
| **`v4` validation 16-state joint acc** | `0.5734` | `0.8512` | `0.8660` | **`0.9530`** | `T* = [0.960, 0.936, 0.945]`, `<= 2.4e-7` live XPU parity |
| **64-case 4-Way Crossed Polarity XOR** (leg / ann) | `0.500` (`0/16`) | **`48/48` / `48/48`** | **`48/48` / `48/48`** | **`48/48` / `48/48`** | **100% across all 3 seeds on BOTH header formats** |
| **128-case Dual-Modifier Per-Span Binding** (leg / ann) | `0.500` (`0/32`) | `93/96` / `92/96` | `84/96` / `82/96` | **`96/96` / `96/96` (`1.0000`!)** | **FIRST PERFECT `96/96` across all 3 seeds on BOTH headers** |
| **136-item P1 Challenge Panel** (mean acc / FAR) | `0.500` (2×2) | `0.9020` | `0.9681` | **`0.9877` / `0.0046` FAR** | **`0.9926` (`0.0000` FAR) on `s41` & `s43`**, leg = ann |

---

## 6. Honest Current Limitations

1. **`S6_twohop_foraging` seed variance (`6/9` overall, `s43 = 3/3` `0` SWE vs `s41 = 1/3` `2` SWE):** Additive `4%` `v4h` unlocked `S6` downstream execution from `0/9 -> 6/9` (`s42 = 2/3` `0` SWE, `s43 = 3/3` `0` SWE) on both `B_oracle` and `F (max_hops=2)`, while `s41` still made `2` wrong-table waypoint lookups; modest `v4h` weighting (`4% -> 8%`) targets `8–9/9` with `0/9` SWE.
2. **Zero-shot unfiltered messy paraphrases (`0.4167–0.5000` on `dm19`/`dm20`, vs `0.6250` on `dm18 5b_best`, jumping to `0.8125` in `8` shots):** Regularized `dm20` unified all 3 lobes onto `32k` and set new highs on Dual-Pack (`0.9583`), `v3` episodes (`0.8796`), `S5` recall (`18/18`), and `wm20` (`96/96` Dual), while `10B` `32k` WSD trunk continuation + colloquial phrasing diversity remain open for `>= 0.70+` zero-shot messy English.
3. **`dm20_latest` `v4 heldout` trade-off (`0.9115` vs `dm20_best 0.9688`) & remaining idiomatic `headroom_crossed` (`0.2222–0.3889`):** `dm20_best` held `0.9688` `v4 heldout` and `1.0000` `headroom_crossed` literal while `dm20_latest` peaked on Dual-Pack, `v3`, and `S1..S5` (`0/390` SWE).
4. **Eager single-token dispatch & `32k` `lm_head` overhead (`~1.6 s` cold 3-lobe on 1× B70):** `PointerKVCache` + shared-prefill `B=4` decode cut uncached `K=4` latency `5.3–6.5×` (`0.146 ms` SQLite / `1.41–4.22 ms` loopback HTTP once crystallized); reaching `< 500 ms` uncached depends on compiling the static-shape decode step.
5. **Remaining zero-shot OpenAPI misses (`0.7857` `4k` / `0.6905` `dm20`, `s41 best = 0.8571` `0` SWE):** `get_calc` and `onehop_fk_idiom` account for most remaining OpenAPI misses despite `3/3` `WORLD_MISMATCH` (`0` prod calls), `ETag 412 STALE_PLAN`, `656×–2,547×` macro replay, and `0` leaks.
6. **Waymark 4th bit (`op_entailment_ok`) on unseen-domain executable corruptions & `S6b` unseen phrasing (Rung 21):** On unseen `ops-deploy` adversarial perturbations (`n = 75`), both `wm14` and `wm20` caught `9/9` (`1.000`) `wrong_column` with `0.0000` gold FRR, yet both missed `0/12` `wrong_op` (`ADD<->SUB`, `MUL<->DIV`) and `wm20` missed `0/12` `swapped_operand` and `0/9` `omitted_convert` (`0.2143` combined vs `0.4524` `wm14`). Similarly, on unseen `S6b` phrasings (`"Trace the downstream..."`), locked `fg20` dropped explicit seed table names (`0.5556` recall) and zero-shot `include_fk_links=True` dipped locked `dm20` (`89/102 -> 80/102` on `B_oracle`) because `dm20` has not yet trained on `link` schema lines.
