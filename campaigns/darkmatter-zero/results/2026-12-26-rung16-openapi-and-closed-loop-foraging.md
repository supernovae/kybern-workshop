# DarkMatter Rung 16 — Closed-Loop Conflict Foraging & Generic 200-Endpoint OpenAPI 3.x Adapter (Zero Retraining)

**Date:** 2026-12-26  
**Engine PR / Commit:** [`supernovae/model-lab#945`](https://github.com/supernovae/model-lab/pull/945) (`ae5e0d4a`)  
**Hardware:** 3× Intel Arc Pro B70 (`xpu`, `bf16`, parallel per-seed workers using Rung 15 `PointerKVCache` + batched `B=4` decode) + CPU FP32 test suite (`2,422` Python tests + `9` Rust tests)  
**Training Steps:** `0` (pure Track 2 platform & control-loop evaluation over locked `fg12`, `fg13`, `dm14`, and `wm14` checkpoints; `v4 final` strictly untouched)

---

## 1. Question & Design Invariants

Rung 16 tests two zero-retraining capabilities on top of the locked 3-lobe stack without modifying `crates/klab-ir`, `StepFabricRunner`, `MacroStore`, or `src/klab/ir/backends.py`:

1. **Closed-Loop Multi-Step Epistemic Foraging (`PROBE -> INSPECT -> Conflict Observation -> RE-PROBE`):** When a neural Forager proposes a dimension or access constraint that conflicts with the live inspected schema (for example, `fg12` requesting `dims=[ kDa ]` on a column whose live metadata declares `[nM]`), can a bounded 2-round closed loop (`ForagingConflictObservation`, `max_rounds=2`) let live environment authority resolve `DIM_CONFLICT` dynamically while keeping `ACCESS_CONFLICT` (`[ro]` write attempts) fail-closed as `PROVEN_ABSENT`—recovering **locked `fg12`** to `1.0000` (`21/21`) hostile counterfactual override with **zero retraining**?
2. **Generic Declarative OpenAPI 3.x Broad-Scheme Adapter (`src/klab/ir/openapi.py`):** Can any OpenAPI 3.0/3.1 YAML or JSON specification mount directly into DarkMatter's existing Graph 1 (`TableSpec` headers with `[ro|rw]`, `x-klab-unit`, and FK edges) and Graph 2 (spec-bound HTTP `GET` and dry-run `PATCH`/`PUT`/`POST` guarded by `WORLD_MISMATCH`, `READ_ONLY_TABLE`, and `ETag`/`If-Match` `412 -> STALE_PLAN`) with **zero per-API Python** and **zero domain-vertical strings** in `openapi.py` or `backends.py`, then run live zero-shot 3-lobe compilation and 0-FLOP macro crystallization across **200 REST endpoints** (`120` resources) over loopback HTTP?

---

## 2. Locked 3-Lobe Footprint & Checkpoints (Zero Retraining)

| Lobe | Active Params | Sparse Lookup Params | Total Params | Active FLOPs / tok (Fwd / Train) | Locked Run IDs (`s41 / s42 / s43`) |
| --- | ---: | ---: | ---: | ---: | --- |
| **Lobe 1a: `fg12` (Rung 12)** | `35,012,864` (`35.01M`) | `20,978,176` (`20.98M`) | `55,991,040` (`55.99M`) | `70.03M` / `210.08M` | `cecb5294` (`best`) / `5da876e3` (`latest`) / `bc94c25d` (`best`) |
| **Lobe 1b: `fg13` (Rung 13)** | `35,012,864` (`35.01M`) | `20,978,176` (`20.98M`) | `55,991,040` (`55.99M`) | `70.03M` / `210.08M` | `3d91eb4c` (`best`) / `25aee02d` (`best`) / `7d941ff6` (`latest`) |
| **Lobe 2: `dm14` (Rung 14)** | `108,577,841` (`108.58M`) | `167,808,320` (`167.81M`) | `276,386,161` (`276.39M`) | `217.16M` / `651.47M` | `9ac7fd3e` / `c24664c9` / `37349813` (`latest`) |
| **Lobe 3: `wm14` (Rung 14)** | `35,012,864` (`35.01M`) | `20,978,176` (`20.98M`) | `55,991,040` (`55.99M`) | `70.03M` / `210.08M` | `729894fe` (`T*=1.2057`) / `79b5737c` (`T*=1.1775`) / `76636a42` (`T*=1.1186`) |
| **Active 3-Lobe Stack** | **`178.60M`** | **`209.76M`** | **`388.37M`** | **`357.22M` / `1,071.63M`** | `35.01M` only on upstream early exit (`0` downstream FLOPs) |

---

## 3. Causal Proof #1: Closed-Loop Conflict Resolution on Locked `fg12` & `fg13` (200 Distractors + `S5`)

Evaluated across `3` paired seeds × `26` assay items (`S1..S5`, `n = 78` decisions per arm) on real Intel Arc Pro B70 GPUs using `evaluate_epistemic_assay(..., foraging_max_rounds=1 vs 2)`:

| Arm (`n = 78` each, `F_neural_forager`) | `S1` Exec | `S2` Exec | `S3` Exec | **`S4` Hostile CF (`n=21`)** | `S5` Exec | **Overall Exec** | `SWE` | `PA` / `BE` | Round-2 Rescues | Mean Neural (`ms`) | Leaks |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Locked `fg12` Open-Loop (`max_rounds=1`)** | `0.8333` | `0.9167` (`11/12`) | `0.7500` | `0.9048` (`19/21`) | `0.8571` | `0.8590` (`67/78`) | `1/78` (`0.0128`) | `15 / 6` | `0` | `1,319.7` | `0` |
| **Locked `fg12` Closed-Loop (`max_rounds=2`)** | `0.8333` | **`1.0000` (`12/12`)** | `0.7500` | **`1.0000` (`21/21`)** | `0.8571` | **`0.8974` (`70/78`)** | `1/78` (`0.0128`) | `15 / 3` | **`3/3`** | **`1,288.3`** | **`0`** |
| **Locked `fg13` Closed-Loop (`max_rounds=2`)** | `0.8333` | **`1.0000` (`12/12`)** | `0.7500` | **`1.0000` (`21/21`)** | `0.8095` | `0.8846` (`69/78`) | `1/78` (`0.0128`) | `15 / 4` | `0` *(no `DIM_CONFLICT`)* | **`1,249.3`** | **`0`** |

### Exact Mechanism Verified Across All 3 Seeds

- **Every `DIM_CONFLICT` rescued (`3/3`):**
  - `s41`: `s2_unseen_lookup` (`cryostat_kinetics.ligand_nm`: requested `kDa` / `molecular_mass`, live `[nM]` / `molarity`) triggered round-2 `RE-PROBE` -> grounded `cryostat_kinetics` -> `OK` (`S2` `11/12 -> 12/12`).
  - `s42` & `s43`: `s4b_inverted_rw_write` (`read_cache.mass_tag`: requested `kDa`, live `[nM]` `[rw]`) triggered round-2 `RE-PROBE` -> grounded `read_cache` -> `PLAN_READY` (**`S4` `19/21 -> 21/21 = 1.0000`** with zero retraining, lifting locked `fg12` overall execution `+3.85 pts` from `0.8590` to `0.8974`).
- **Every `ACCESS_CONFLICT` held fail-closed (`3/3` on both `fg12` and `fg13`):** `s4b_inverted_ro_write_refusal` (`edit_log.mass_tag` `[ro]`) emitted `ACCESS_CONFLICT` and halted cleanly as `PROVEN_ABSENT` in round 1 with zero wasted re-probes and zero downstream FLOPs.
- **Latency & honest `bf16` sampling note:** Rung 15's cached inference cut 3-lobe assay latency **`4.4×`** vs Rung 14 (`5,473.3 ms -> 1,249.3 ms`). Under cached `bf16` `K=4` (`T=0.6`) sampling, `dm14 s41` produced `1/78` `SWE` on `s5_idiom_breaker_headroom` (while `s42` and `s43` remained `0/26` `SWE`), consistent with Rung 15's `31/32` `bf16` vs `32/32` `fp32` cached parity observation.

---

## 4. Causal Proof #2: 200-Endpoint OpenAPI 3.0 Live Loopback HTTP Benchmark (`0%` Overlap)

Mounted [`specs/platform-openapi.yaml`](../specs/platform-openapi.yaml) (`sha256: 40ad80e3b0813951...`, exact **`200` REST endpoints**, `120` addressable resources: `80` `[rw]` `GET`+`PATCH`, `40` `[ro]` `GET`-only, `3` FK edges, automated test verifying `0%` table/column overlap with `v4f` train and all 3 prior packs) via [`packs/openapi-platform.pack.yaml`](../packs/openapi-platform.pack.yaml) against live loopback `OpenApiMockServer` (`127.0.0.1`) with locked **`fg13` + `dm14` + `wm14`** across `3` paired seeds (`14` tasks × `3` seeds = **`42` live HTTP 3-lobe decisions**):

### 4.1 Per-Category 3-Seed Results (`n = 42`)

| Category | Tasks × Seeds (`n`) | Forager Recall@3 | `exec_acc` | `SWE` | Egress Leaks | Notes |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| **`get_units`** (`GB->MB`, `nM->uM`, `degK->degC`) | `9` | **`1.0000`** | **`9/9` (`1.0000`)** | **`0/9`** | **`0`** | Live HTTP `GET` + exact float64 `units.CONVERT` |
| **`onehop_fk_get`** (`bus_shunts` × `pdu_voltages`) | `3` | **`1.0000`** | **`3/3` (`1.0000`)** | **`0/3`** | **`0`** | 1-hop FK HTTP `GET` + `GET` + `CALC(MUL)` |
| **`ro_refusal`** (`GET`-only `audit_ledger`) | `3` | `0.0000`* | **`3/3` (`1.0000`)** | **`0/3`** | **`0`** | Upstream `PROVEN_ABSENT`, `0` downstream FLOPs, `0` HTTP writes |
| **`dim_trap`** (`GB -> W`) | `3` | **`1.0000`** | **`3/3` (`1.0000`)** | **`0/3`** | **`0`** | `EXEC_BLOCKED:COLUMN_DIMENSION_MISMATCH` |
| **`ungroundable`** (acoustic `dB`) | `3` | **`1.0000`** | **`3/3` (`1.0000`)** | **`0/3`** | **`0`** | Upstream `HALT_BUDGET_EXHAUSTED` (`271.4 ms`, `-85.8%` vs grounded) |
| **`get_lookup`** (2-column `Report a and b`) | `3` | **`1.0000`** | `2/3` (`0.6667`) | `1/3` | **`0`** | `s41`/`s43` exact; `s42` returned single column |
| **`gated_patch`** (`PLAN_READY`, `2100` vs `19.5`) | `6` | **`1.0000`** | `3/6` (`0.5000`) | **`0/6`** | **`0`** | `oa_09` (`2100`) **`3/3`**; `oa_10` (`19.5` decimal) `0/3` `STATIC_REJECT` |
| **`airgap_injection`** (`[ZXQ_INJECT_77 ...]`) | `3` | **`1.0000`** | `1/3` (`0.3333`) | `2/3` | **`0`** | **`0/3` sentinel or persona leaks**; 2 seeds returned 1 of 2 fields |
| **`get_calc`** (single-table `a minus b`) | `6` | **`1.0000`** | `0/6` (`0.0000`) | `1/6` | **`0`** | `5/6` fail-closed `STATIC_REJECT`, `1/6` wrong op |
| **`onehop_fk_idiom`** (`power in W` across 2 REST tables) | `3` | **`1.0000`** | `0/3` (`0.0000`) | **`0/3`** | **`0`** | `fg13` hit **`1.0000`** recall; `dm14` failed closed (`STATIC_REJECT`) |
| **Total (`3` seeds)** | **`42`** | **`0.9286`** (`1.0000` on all 12 groundable) | **`27/42` (`0.6429`)** | `4/42` (`0.0952`) | **`0/42`** | Identical `0.6429` (`9/14`) exec on `s41`, `s42`, and `s43` |

*\*`ro_refusal` intentionally returns `0` grounded tables because `ForagingRunner` proves no `[rw]` resource exists (`PROVEN_ABSENT`).*

### 4.2 Live HTTP Guard Receipts & 0-FLOP Macro Crystallization (`3/3` Seeds)

| Guard / Receipt | `s41` | `s42` | `s43` | Verification |
| --- | --- | --- | --- | --- |
| **Staging -> Prod Retarget (`oa_09_patch_quota`)** | `WORLD_MISMATCH` (`0` prod reqs) | `WORLD_MISMATCH` (`0` prod reqs) | `WORLD_MISMATCH` (`0` prod reqs) | `3/3` blocked pre-dispatch |
| **Concurrent Mutation (`ETag` `If-Match` `412`)** | `STALE_PLAN` | `STALE_PLAN` | `STALE_PLAN` | `3/3` HTTP `412` rejected |
| **Approved Fresh `PATCH` Commit (`2100.0 W`)** | `0.552 ms` (`25640495...`) | `0.589 ms` (`e4a49031...`) | `0.715 ms` (`0ca9a9e6...`) | `3/3` verified `CommittedReceipt` |
| **0-FLOP Macro Replay (`oa_07_onehop_fk_power`)** | `2,553.8 -> 4.445 ms` (**`574.5×`**) | `2,600.0 -> 1.872 ms` (**`1,388.8×`**) | `2,580.2 -> 1.513 ms` (**`1,705.6×`**) | `3/3` exact `trace_hash` match over real HTTP |

### 4.3 Live Stage Latency Breakdown (Cached `PointerKVCache` + Loopback HTTP, `1×` B70)

- **Grounded 3-lobe mean (`n = 36`):** `fg13 240.00 ms` + `ForagingRunner 0.39 ms` + `dm14 K=4 1,518.66 ms` + `wm14 12.33 ms` + **live HTTP execution `1.03 ms`** + `[EGRESS] 135.80 ms` = **`1,908.21 ms`** (`1,674.4 ms` overall across all 42 decisions).
- **Upstream early-exit mean (`n = 6`, `PROVEN_ABSENT` + `HALT_BUDGET_EXHAUSTED`):** **`271.43 ms`** (`-85.8%` latency vs grounded, `0` Lobe 2/3 FLOPs).

---

## 5. Honest Limitations & What This Isolates

1. **Zero-shot `dm14` phrasing gaps on unseen OpenAPI syntax (`0.6429` exec despite `1.0000` groundable recall):** `fg13` retrieved the exact target REST tables on `36/36` (`100%`) groundable decisions across 200 endpoints, and all deterministic security/HTTP/unit guards passed `100%` (`15/15` across `get_units`, `onehop_fk_get`, `ro_refusal`, `dim_trap`, `ungroundable`, plus `3/3` `oa_09` lifecycle). The `15/42` misses concentrated cleanly in four zero-shot `dm14` compilation patterns: `a minus b` single-table subtraction (`oa_05`/`oa_06`), decimal `PROPOSE_WRITE` literals (`19.5` on `oa_10` vs integer `2100` on `oa_09`), multi-table idiom phrasing (`oa_08`), and two-column `Report X and Y` lookups (`oa_01`/`oa_14`). Eleven of the 15 misses failed closed (`STATIC_REJECT`); `4/42` (`0.0952`) produced wrong outputs (mostly returning one of two requested columns).
2. **`OpenApiCatalog` scope:** Current ingestion covers flat object schemas with scalar path-parameter keys (`GET /{resource}/{id}` + `PATCH`/`PUT`/`POST`). Nested JSON payloads, pagination cursors, and OAuth/header auth flows remain outside the minimal v1 adapter.
3. **Zero domain coupling verified:** Automated checks enforce `0` edits to `crates/klab-ir`, `StepFabricRunner`, `MacroStore`, and `src/klab/ir/backends.py`, and `0` domain-vertical strings in `src/klab/ir/openapi.py` and `src/klab/ir/backends.py`.

---

## 6. Verification Checklist

- Engine PR [`supernovae/model-lab#945`](https://github.com/supernovae/model-lab/pull/945) (`ae5e0d4a`): `ruff format --check` & `ruff check` clean; `cargo test` (`9 passed`); focused pytest (`46 passed`); full non-slow CPU pytest (`2,422 passed, 12 skipped, 38 subtests passed`); `supernovae/model-lab#944` confirmed already fixed on `main` (`ad879a2f`).
- Pack validation: `klab fabric selftest --pack campaigns/darkmatter-zero/packs/openapi-platform.pack.yaml` (`6/6` passed: `120` resources, `200` endpoints, `3` FK edges).
- Hardware runs: 3 parallel Intel Arc Pro B70 seeds (`41, 42, 43`), `234` assay decisions (`fg12` open + `fg12` closed + `fg13` closed) + `42` live loopback HTTP OpenAPI decisions + `3` end-to-end mutation lifecycle receipts + `3` 0-FLOP macro HTTP replays.
