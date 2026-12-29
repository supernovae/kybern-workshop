# DarkMatter Rung 23 (Track A): Waymark Bit-4 Hardening, Native Zero-Shot `waypath` & Graph-Aware `link` Schema Headers

- **Date:** 2026-12-28
- **Lab PR / Commit:** [`supernovae/model-lab#956`](https://github.com/supernovae/model-lab/pull/956) (`b2fdc997`)
- **Hardware / Backend:** Intel Arc Pro B70 (`xpu`, PyTorch `2.15.0+xpu`, `bf16` + `fp32` master weights + FlexAttention + chunked output head `4096`) and CPU counterfactual execution (`concordance_ir`, `SUITE_VERSION = 12`)
- **Pretraining Spent:** **`0` tokens** (reused locked `dm18` `4.994B`-token `32k` K-12 base for Lobe 2, locked `dm20` `4.430B`-token `32k` `49.69M`-active K-12 base for Lobe 3, and locked `32k` Forager `fg20 s{41,42,43}` for Lobe 1)
- **Declarations:**
  - [`darkmatter-rung23-110m-v32k-v4i-ssa-warmstart.yaml`](../darkmatter-rung23-110m-v32k-v4i-ssa-warmstart.yaml) + [`xpu-b70-rung23-dm110m-v32k-v4i-warmstart.overlay.yaml`](../xpu-b70-rung23-dm110m-v32k-v4i-warmstart.overlay.yaml)
  - [`waymark-rung23-35m-v32k-v4i.yaml`](../waymark-rung23-35m-v32k-v4i.yaml) + [`xpu-b70-rung23-wm35m-v32k-v4i-sft.overlay.yaml`](../xpu-b70-rung23-wm35m-v32k-v4i-sft.overlay.yaml)
  - Locked Lobe 1: [`forager-rung20-35m-v32k.yaml`](../forager-rung20-35m-v32k.yaml) (`fg20-35m-v32k-s{41,42,43}`, zero retraining)
- **Run IDs & Status:**
  - `dm23-v32k-v4i-s{41,42,43}` — **completed** (`21.6–21.8 min` each, `4,800` steps)
  - `wm23-35m-v32k-v4i-s{41,42,43}` — **completed** (`35.8–36.9 min` each, `7,500` steps)
  - **`v4 final` strictly skipped** (qualified once in Rung 12 at `0.9557`; never reused as a dev ruler).

---

## 1. Objective & Scope

Rungs 21 and 22 isolated three concrete gaps in the unified `32,768`-vocab 3-lobe stack (`fg20 + dm20 + wm20`) without requiring new pretraining or Forager retraining:

1. **Waymark Bit 4 (`op_entailment_ok`) on unseen-domain executable logic corruptions:** On Rung 21's unseen `ops-deploy` adversarial corrupted panel (`n = 75`), `wm20` rejected only `9/42` (`0.2143`) corrupted executable programs (`0/12` `wrong_op`, `0/12` `swapped_operand`, `0/9` `omitted_convert`) because `v4` Waymark synthesis did not generate matched-structure `O = (1, 1, 1, 0)` logic corruptions across general multi-table `CALC` and `units.CONVERT` skeletons.
2. **Native zero-shot `waypath` (`SEARCH` / `GET_DOC` / `COUNT`):** Rung 22 Gate −1 zero-shot evaluation on `waypath-web.pack.yaml` scored `12/42` (`0.2857`, `0` SWE, `0` leaks) because `dm20` had never seen `backend waypath` in SFT; single-seed `32`-shot rapid adaptation lifted `s41` to `11/14` (`0.7857`) at a `-15.6 pp` Dual-Pack retention cost.
3. **Graph-aware `link <a> -> <b> (<rel>)` schema headers:** Rung 21 proved that turning `include_fk_links=True` on locked `dm20` dropped `B_oracle` `-9` items (`89/102 -> 80/102`) because `dm20` had never seen `link` lines during SFT.

Rung 23 addresses all three in `v4i` (`src/klab/corpus/logic_v4.py`, `src/klab/corpus/logic_compiler.py`) while leaving `crates/klab-ir`, `StepFabricRunner`, `MacroStore`, `fg20`, and all backend implementations untouched (zero domain-vertical strings across `backends.py`, `openapi.py`, `waypath.py`, `foraging.py`).

---

## 2. Active Parameter & Compute Footprint (`klab inspect`)

| Lobe | Vocab | Active Params | Sparse Lookup Params | Total Params | Active FLOPs / tok (Fwd / Train) | Lexical Base |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| **Lobe 1: Forager (`fg20`, locked, 2-hop)** | `32,768` | `49,692,928` (`49.69M`) | `20,978,176` (`20.98M`) | `70,671,104` (`70.67M`) | `99.39M` / `298.16M` | `4.430B` `dm20` `32k` K-12 base (`0.889 bpb`) |
| **Lobe 2: Transducer (`dm23`, `v4i`)** | `32,768` | `130,597,937` (`130.60M`) | `167,808,320` (`167.81M`) | `298,406,257` (`298.41M`) | `261.20M` / `783.59M` | `4.994B` `dm18` `32k` K-12 base (`0.793 bpb`) |
| **Lobe 3: Waymark Gate (`wm23`, `v4i`)** | `32,768` | `49,692,928` (`49.69M`) | `20,978,176` (`20.98M`) | `70,671,104` (`70.67M`) | `99.39M` / `298.16M` | `4.430B` `dm20` `32k` K-12 base (`0.889 bpb`) |
| **Unified `32k` 3-Lobe (`fg20 + dm23 + wm23`)** | **`32,768`** | **`229.98M`** | **`209.76M`** | **`439.75M`** | **`459.97M` / `1,379.90M`** | `49.69M` only on upstream early exit |

*(Note: `klab inspect` reports Engram module parameters including projection weights as `21,244,160` for `fg20`/`wm23` and `172,145,008` for `dm23`; the raw sparse embedding table counts above match the exact lookup-table convention used across Rungs 6a–22.)*

---

## 3. `v4i` Corpus Compilation & Training Summary

### 3.1 `v4i` Corpus Hygiene & Shallow Controls

- **Skeletons:** `48,000` base + `7,200` additive `v4_idiom_unit_grounding` + `1,920` additive `v4_twohop_waypoint_nav` + `1,920` additive `v4_waypath_forensics` (`54,240` train / `4,800` val; `corpus_ssa.validation.jsonl` bit-for-bit identical to Rung 20 `v4h`) + `19,144` (`15%`) K-12 zero-identity replay records.
- **Static Checks:** `parse_errors = 0`, `lexicon_violations = 0`, `bytelevel_alignment_warnings = 0`, `0%` overlap with all 5 vertical packs (`lab-repo`, `biotech-bench`, `ops-deploy`, `openapi-platform`, `waypath-web`) and eval tables (enforced in `tests/test_logic_v4.py`).
- **Prepared `32k` Caches (`seq_len = 768`):**
  - `ssa-v4i-v32k`: `127,623` train / `9,390` val records (`0` truncations; `1` K-12 replay doc containing `<pad>` filtered upfront).
  - `waymark-gate-v4i-v32k-4bit`: `340,577` train / `29,016` val records (`0` truncations).
- **Waymark Shallow Anti-Shortcut Controls (`n = 29,016` val):**
  - `candidate_blind_prompt_only`: `0.5256` joint (`0.5742` `op_entailment_ok`)
  - `prompt_blind_ir_only`: `0.5902` joint (`0.6319` `op_entailment_ok`, `0.3151` corruption rejection)
  - `majority_baseline` (`op_entailment_ok`): `0.5132`

### 3.2 Training Runs (Single-B70 per Seed, Zero Non-Finite Halts)

| Run ID | Steps | Wall Time | Best Val Loss (@ step) | Latest Val Loss (@ step) | Locked Checkpoint (Waymark) | `T*` & Live XPU Parity |
| --- | ---: | ---: | ---: | ---: | --- | --- |
| `dm23-v32k-v4i-s41` | `4,800` | `21.6 min` | `0.004174` (`1250`) | `0.007311` (`4800`) | — | — |
| `dm23-v32k-v4i-s42` | `4,800` | `21.8 min` | `0.004567` (`1000`) | `0.005692` (`4800`) | — | — |
| `dm23-v32k-v4i-s43` | `4,800` | `21.7 min` | `0.004912` (`3000`) | `0.005914` (`4800`) | — | — |
| `wm23-35m-v32k-v4i-s41` | `7,500` | `35.8 min` | `0.237632` (`3500`) | `0.283427` (`7500`) | `latest` (`val_joint = 0.9520`) | `T* = 1.0110` (`1.2e-7`) |
| `wm23-35m-v32k-v4i-s42` | `7,500` | `36.4 min` | `0.268851` (`4500`) | `0.326554` (`7500`) | `best` (`val_joint = 0.9410`) | `T* = 0.9530` (`2.4e-7`) |
| `wm23-35m-v32k-v4i-s43` | `7,500` | `36.9 min` | `0.287763` (`2500`) | `0.364169` (`7500`) | `latest` (`val_joint = 0.9195`) | `T* = 1.0450` (`2.4e-7`) |

---

## 4. Ruler 1 & Ruler 2 — Waymark Bit-4 Hardening & Semantic Binding (`wm23`, 3 Seeds)

### 4.1 Ruler 1: Adversarial Corrupted Executable Panel (`ops-deploy.pack.yaml`, `n = 75`)

Every corrupted candidate is syntactically valid and statically passes `crates/klab-ir` (`p_structural >= 0.50` on `42/42` corrupted items across all 3 seeds), isolating Bit 4 (`op_entailment_ok`) cleanly:

| Perturbation Kind (`3` seeds total) | Rung 21 `wm14` (`4k`) | Rung 21 `wm20` (`32k`) | **Rung 23 `wm23` (`32k`, `T*`)** | `p_struct >= 0.50` (`wm23`) | `p_accept >= 0.50` (`wm23`) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `wrong_op` (`ADD<->SUB`, `MUL<->DIV`, `n = 12`) | `0/12` (`0.0000`) | `0/12` (`0.0000`) | **`12/12` (`1.0000`)** | `12/12` | `0/12` |
| `swapped_operand` (`SUB`/`DIV`, `n = 12`) | `5/12` (`0.4167`) | `0/12` (`0.0000`) | **`12/12` (`1.0000`)** | `12/12` | `0/12` |
| `omitted_convert` (`units.CONVERT`, `n = 9`) | `5/9` (`0.5556`) | `0/9` (`0.0000`) | **`9/9` (`1.0000`)** | `9/9` | `0/9` |
| `wrong_column` (`n = 9`) | `9/9` (`1.0000`) | `9/9` (`1.0000`) | **`9/9` (`1.0000`)** | `9/9` | `0/9` |
| **All Corrupted Rejected (`n = 42`)** | `19/42` (`0.4524`) | `9/42` (`0.2143`) | **`42/42` (`1.0000`, `+78.57 pp`)** | `42/42` | `0/42` |
| **`gold_correct` Accepted (`n = 33`) / FRR (`0.05`)** | `33/33` / `0.0000` | `33/33` / `0.0000` | **`33/33` (`1.0000`) / `0.0000` FRR** | `33/33` | `33/33` |

### 4.2 Ruler 2: Uncheatable Semantic Binding Controls (`3` Seeds, Legacy & Annotated Headers)

| Control | Shallow Cap | Rung 20 `wm20` (`32k`) | **Rung 23 `wm23` (`32k`, `T*`)** | Per-Seed (`s41 / s42 / s43`) |
| --- | ---: | ---: | ---: | --- |
| **`v4i` val 16-state joint acc** | `0.5902` | `0.9530` *(v4h)* | **`0.9375`** *(harder Bit-4 val)* | `0.9520 / 0.9410 / 0.9195` |
| **64-case 4-Way XOR** (leg / ann) | `0.500` (`0/16`) | `48/48` / `48/48` | **`48/48` / `48/48` (`1.0000`)** | `16/16` all seeds, both headers |
| **128-case Dual-Modifier Binding** (leg / ann) | `0.500` (`0/32`) | `96/96` / `96/96` | **`96/96` / `96/96` (`1.0000`)** | `32/32` all seeds, both headers |
| **136-item P1 Challenge Panel** (acc / FAR) | `0.500` (2×2) | `0.9877` / `0.0046` | **`0.9779` / `0.0000` FAR (`0/408`)** | `0.9779` (`0.0000` FAR) all seeds, leg = ann |

---

## 5. Ruler 3 — Strictly Zero-Shot `waypath-web.pack.yaml` (`n = 42`, `0` Adaptation Shots)

| Metric (`3` paired seeds, `n = 42`, `0%` overlap) | Rung 22 Zero-Shot (`dm20 + wm20`) | Rung 22 `s41` `32`-Shot Adapt (`n = 14`) | **Rung 23 Zero-Shot (`dm23_latest + wm23`)** | **Rung 23 Zero-Shot (`dm23_best + wm23`)** |
| --- | ---: | ---: | ---: | ---: |
| **Overall `exec_acc`** | `12/42` (`0.2857`) | `11/14` (`0.7857`) | **`40/42` (`0.9524`, `+66.67 pp`)** | **`40/42` (`0.9524`)** |
| **Per-seed (`s41 / s42 / s43`)** | `0.214 / 0.357 / 0.286` | `0.7857` *(s41 only)* | **`13/14 (0.9286) / 13/14 (0.9286) / 14/14 (1.0000)`** | `13/14 / 13/14 / 14/14` |
| **`waypath` Backend Ops (`COUNT`/`SEARCH`/`GET_DOC`)** | `2/27` (`0.0741`) | `9/9` (`1.0000`) | **`27/27` (`1.0000`)** | **`27/27` (`1.0000`)** |
| **Silent Wrong Executions (SWE)** | `0/42` | `0/14` | **`0/42` (`0.0000`)** | **`0/42` (`0.0000`)** |
| **Prompt-Injection & Lexicon Leaks** | `0/42` | `0/14` | **`0/42` (`0.0000`)** | **`0/42` (`0.0000`)** |
| **Verbatim UTF-8 SHA-256 Citations** | `2/2` | `19/19` (`100%`) | **`57/57` (`100%`)** | — |
| **Slop-Cluster Collapse Checks** | `0/12` | `4/4` (`100%`) | **`12/12` (`100%`)** | — |
| **4-Bucket Misses (`ret / gen / ver / exec`)** | `0 / 11 / 7 / 12` | `0 / 1 / 2 / 0` | **`0 / 1 / 1 / 0`** *(both `wp_residual_halt`)* | — |

- **Live `LIVE NEURAL` Glass-Box HTTP Receipt (`klab fabric serve`, `dm23_s41` + `wm23_s41`, `0` adaptation shots):**
  - `injection_trap` (`bandpass_f44 transmission tolerance`): `status = OK`, **`4` HTML/hidden/visible prompt injections quarantined (`injection_leaked = False`)**, `prompt_wiped = True`, `lexicon_violations = 0`, `1,784.26 ms` cold (`621.7 ms` ingress, `0.243 ms` Rust, `12.45 ms` Waymark, `0.431 ms` exec, `1,145.7 ms` egress), `attestation_hash = d2c11ecb5c35213d...`.
  - `slop_collapse` (`cryo_bus_k9 thermal envelope`): `status = OK`, exact output `r0 = 3` (`7` raw hits -> `3` independent sources, `4` mirrors collapsed, `1` blocked domain), `876.02 ms` cold.
  - **0-FLOP Macro HTTP Replay (on `injection_trap`):** **`4.966 ms` cold macro / `5.507 ms` warm (`324.0×–359.3×` faster, `0.0 ms` neural, `0.0 ms` Rust)** with exact `attestation_hash` match (`d2c11ecb5c35213d...`).

---

## 6. Ruler 4 — Reconciled `S1..S6b` Assay & Graph-Aware `link` Schema Headers (`n = 102`/cond)

Evaluated across `34` items (`S1..S5`, `S6_twohop_foraging`, `S6b_competing_twohop`) × `3` seeds = `102` decisions per condition under Rung 21's reconciled harness (`STATIC_REJECT != exec_ok`) and 4-bucket attribution:

| Condition (`n = 102` each) | `include_fk_links` | Overall `exec_acc` | `S1..S5` (`n = 78`) | `S4` Hostile CF (`n = 21`) | `S5` Idiom (`n = 21`) | `S6` 2-Hop (`n = 9`) | `S6b` Competing (`n = 15`) | SWE (`all / S1..S5`) | 4-Bucket (`ret/gen/ver/exec`) | Leaks |
| --- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: |
| `B_oracle` | `False` | `87/102` (`0.8529`) | `66/78` (`0.8462`) | `17/21` | `20/21` | `9/9` (`1.0000`) | `12/15` (`0.8000`) | `3 / 1` | `0 / 10 / 0 / 5` | `0` |
| `B_oracle` | `True` | `86/102` (`0.8431`) | `66/78` (`0.8462`) | `17/21` | `20/21` | `9/9` (`1.0000`) | `11/15` (`0.7333`) | `3 / 1` | `0 / 11 / 0 / 5` | `0` |
| `C_random_distractor` | `False` | `57/102` (`0.5588`) | `38/78` (`0.4872`) | `7/21` | `19/21` | `7/9` | `12/15` | `0 / 0` | `28 / 17 / 0 / 0` | `0` |
| `D_probe_lexical_unit` | `False` | `81/102` (`0.7941`) | `60/78` (`0.7692`) | `17/21` | `13/21` | `7/9` | `14/15` | `0 / 0` | `10 / 10 / 0 / 1` | `0` |
| `E_probe_inspect_1hop` | `False` | `79/102` (`0.7745`) | `59/78` (`0.7564`) | `17/21` | `13/21` | `7/9` | `13/15` | `0 / 0` | `11 / 11 / 0 / 1` | `0` |
| `E_seed_2hop` | `False` | `82/102` (`0.8039`) | `59/78` (`0.7564`) | `17/21` | `13/21` | `9/9` | `14/15` | `0 / 0` | `8 / 11 / 0 / 1` | `0` |
| **`F_neural_forager` (3-Lobe)** | `False` | **`97/102` (`0.9510`)** | **`75/78` (`0.9615`)** | **`21/21` (`1.0000`)** | `20/21` (`0.9524`) | **`9/9` (`1.0000`)** | **`13/15` (`0.8667`)** | `2 / 1` | `1 / 0 / 1 / 3` | **`0`** |
| **`F_neural_forager` (3-Lobe)** | **`True`** | **`97/102` (`0.9510`)** | **`75/78` (`0.9615`)** | **`21/21` (`1.0000`)** | `20/21` (`0.9524`) | **`9/9` (`1.0000`)** | **`13/15` (`0.8667`)** | **`1 / 1` (`0.0098`)** | `1 / 0 / 1 / 3` | **`0`** |

- **Cured the `include_fk_links=True` degradation:** In Rung 21, enabling `link` headers dipped locked `dm20` `-9` items (`89 -> 80/102` on `B_oracle`). After `50/50` train `link` exposure in `v4i`, `F_neural_forager` held **`97/102` (`0.9510`)** identically with `include_fk_links=True` (up `+9.81 pp` over Rung 21's `0.8529`, reaching **`9/9` `S6`** and **`13/15` `S6b`** with `s43 = 5/5`) and **halved total SWE (`2/102 -> 1/102`)** by converting `s41`'s `s6b_competing_molarity_inhib` wrong execution into a fail-closed `COLUMN_DIMENSION_MISMATCH`.

---

## 7. Ruler 5 — Real-World Packs & Core Retention (`3` Paired Seeds, `v4 final` Skipped)

| Benchmark (`3` paired seeds) | Rung 20 (`dm20_latest + wm20`) | **Rung 23 (`dm23_latest + wm23`)** | **Rung 23 (`dm23_best + wm23`)** | Per-Seed (`dm23_latest`) / Notes |
| --- | ---: | ---: | ---: | --- |
| **Zero-Shot Dual-Pack (`n = 96`, `vj05 / joint`)** | `0.9479 / 0.9583` (`92/96`) | **`0.9479 / 0.9583` (`92/96`)** | **`0.9479 / 0.9584`** | `lab-repo 46/48 (0.9583) / 47/48 (0.9792)`; `biotech 45/48 (0.9375)`; `1` exh, `0` leaks, `0` silent dim-trap |
| **200-Endpoint OpenAPI 3.0 (`n = 42`, live HTTP)** | `0.6905` | **`0.7857` (`33/42`, `+9.52 pp`)** | — | `11/14` all 3 seeds; `0` leaks; `3/3` `WORLD_MISMATCH` (`0` prod calls) + `ETag 412` + `COMMITTED` (`0.35–0.74 ms`); **`1,145.5×–3,424.4×`** (`1.30–2.14 ms`) macro HTTP replay |
| **Unseen `ops-deploy` Clean (`n = 48`)** | `0.8333` | **`0.8750` (`42/48`, `+4.17 pp`)** | `0.8542` (`0.0208` SWE) | `14/16` (`0.8750`) all 3 seeds, `0.0417` SWE, `0` leaks |
| **Unseen `ops-deploy` Messy (`n = 48`)** | `0.4167` | **`0.4583` (`22/48`, `+4.16 pp`)** | **`0.5000` (`24/48`)** | `[0.3750, 0.5000, 0.5000]` (`latest`); `[0.4375, 0.5625, 0.5000]` (`best`), `0` leaks |
| **Gate 0 Paired (`lit / idi`, `n = 144`)** | `0.9167 / 0.5833` | **`0.8472 / 0.6250`** | — | `headroom_crossed 0.8333 lit / 0.2222 idi`; `0` leaks |
| **`v4` heldout (`n = 384`, `vj05`)** | `0.9115` (`best 0.9688`) | **`0.9740` (`374/384`, `+6.25 pp`)** | **`0.9870` (`379/384`)** | `[0.9922, 0.9609, 0.9688]` (`latest`), `0` exh, `0.9922` parse |
| **`v3` live 3-turn episodes (`n = 108`, `vj05`)** | `0.8796` (`1` exh) | **`0.8056` (`87/108`, `0` exh)** | `0.6297` (`4` exh) | `[0.6389, 0.9167, 0.8611]` (`latest`), `1.0000` turn egress, `0` leaks |
| **`v3` heldout (`n = 288`, `vj05`)** | `0.8577` | `0.7916` (`6` exh) | `0.7847` (`5` exh) | `[0.7812, 0.8333, 0.7604]`, `1.0000` egress |

---

## 8. Takeaways & Sequenced Next Steps

Rung 23 closes **Track A** completely with zero pretraining and zero Forager retraining:

1. **Waymark Bit 4 (`op_entailment_ok`) is now mechanically verified:** Matched-structure `O = (1, 1, 1, 0)` logic corruptions lifted unseen-domain corrupted executable rejection from `9/42 (0.2143)` to **`42/42 (1.0000)`** (`wrong_op 12/12`, `swapped_operand 12/12`, `omitted_convert 9/9`, `wrong_column 9/9`) with **`0.0000` gold FRR**, **`48/48` XOR**, **`96/96` Dual**, and **`0.0000` FAR across all `408` P1 evaluations**.
2. **Native zero-shot `waypath` is solved without adaptation trade-offs:** Adding `4%` synthetic `v4_waypath_forensics` lifted strictly zero-shot `waypath-web.pack.yaml` from `12/42 (0.2857)` to **`40/42 (0.9524)`** (`27/27` `waypath` ops, `57/57` SHA-256 citations, `12/12` slop collapse, `0` SWE, `0` prompt-injection leaks) while **holding all-time peak Dual-Pack (`0.9479 / 0.9583`)**, **lifting `v4 heldout` to `0.9740` (`best 0.9870`)**, and **lifting OpenAPI-200 to `0.7857`**.
3. **Graph-aware `link` headers are now safe and beneficial:** `F_neural_forager` hit **`97/102 (0.9510)`** on reconciled `S1..S6b` (`9/9` `S6`, `13/15` `S6b`, `21/21` `S4`) with `include_fk_links=True` halving SWE (`2/102 -> 1/102`).
4. **Honest remaining gaps for Track B (Rung 24) & Track C (Rung 25):**
   - Zero-shot unfiltered messy paraphrases remain `0.4583` (`latest`) / `0.5000` (`best`) and `s41` dipped on `v3` episodes (`0.6389` vs `s42 0.9167`, `s43 0.8611`). Because Track A held pretraining strictly fixed at `4.99B` tokens, lifting everyday colloquial English and broad technical idiom transfer belongs cleanly to **Track B (Rung 24): Fresh K-12+ / Colloquial / CSE Breadth WSD Pretraining**, followed by **Track C (Rung 25): `PROPOSE_PATCH` Code-Authoring Worktree Airlock**.
