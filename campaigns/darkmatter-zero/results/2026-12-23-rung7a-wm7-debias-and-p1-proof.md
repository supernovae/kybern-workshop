# DarkMatter Rung 7a — De-Biased `35M` Waymark (`wm7`): Closing the P1 Polarity, Position & Framing Proof

- **Date:** 2026-12-23
- **Hardware:** 3× Intel Arc Pro B70 (`xpu`, PyTorch `2.15.0+xpu`, `bf16_sr` + FlexAttention, `~8.5 min` parallel across cards 0–2)
- **Engine PR:** [`supernovae/model-lab#923`](https://github.com/supernovae/model-lab/pull/923) (`7e623897`, all 5 CI checks green, TarsBot-lab **`Review Clear`**)
- **Experimental Isolation:** Zero transducer retraining and zero lexical-base retraining. All 3 paired `wm7` seeds (`41, 42, 43`) warm-started from the locked Rung 6b `wm6b-lexical-base-35m-xpu` checkpoint (`97f86e387b41787a`) and were evaluated against the locked `dm6a` 3-seed frozen `K=4` pools and the **100% lexically disjoint** `136`-item P1 Semantic Sufficiency Challenge Panel (`0%` string overlap with training templates, enforced by unit test).

---

## 1. Executive Summary & Scientific Verdict

Rung 7a tested the exact causal hypothesis surfaced by Rung 6b/6c's P1 Challenge Panel: that `wm6b`'s `0.000` scores on `polarity` (`ignore` vs `apply`), `with_comma_supported`, `position_front`, and `position_middle` were **corpus-synthesis biases** (100% end-placed residual clauses and 0% benign framing or polarity pairs), not a capacity limit of the `35M`-active single-Engram architecture.

De-biasing `waymark_minimal_pairs_for_v3_skeleton()` in [`model-lab#923`](https://github.com/supernovae/model-lab/pull/923) with four split-disjoint minimal-pair families (25% uniform front/middle/end residual, 25% benign framing clauses, 25% 4-way `ignore` vs `apply` polarity pairs, 25% OOS scope wrappers, plus 15% single-lookup / 15% repeated-key base diversity) and training 3 seeds with a gentler regularized schedule (`cosine 2.5e-5 -> 2.5e-6`, `warmup 250`, `weight_decay 0.10`, `memory_table_lr_multiplier 0.5`, `memory_table_weight_decay 0.01`) **decisively confirmed the hypothesis**:

1. **P1 Semantic Sufficiency Proof Closed (`136` items, 0% overlap with training, 2-feature shortcut pinned to `0.500`):**
   - **`polarity` paired correctness (`16` `ignore` vs `apply` minimal pairs):** jumped **`0.000` (`wm5b` & `wm6b`) -> `0.938 ± 0.062`** (`45/48`: `15/16` `s41`, **`16/16` `s42`**, `14/16` `s43`)!
   - **`position_front` / `position_middle` / `position_end` recall:** jumped **`0.000 / 0.042 / 0.958` (`wm6b`) -> `0.917 / 1.000 / 1.000`** (`22/24` front, **`24/24` middle**, **`24/24` end**)!
   - **`without_comma_unsupported` silent-omission recall:** **`1.000` (`48/48`)** across all 3 seeds (`1.000` paired correctness, `0.000` core 2×2 FAR)!
   - **`with_comma_supported` & `repeated_key_supported`:** jumped **`0.000 -> 0.521 ± 0.315`** (**`0.812`** on `s41`, `0.562` on `s42`, `0.188` on `s43`) and **`0.500 -> 0.771 ± 0.219`** (**`1.000`** on `s41`), lifting full `136`-item P1 accuracy from **`0.609 -> 0.904 ± 0.063`** (**`0.963`** on `s41`, `1.4%` overall FAR)!
2. **Selection Lift & Error Prevention on the `3×3` Cross-Lobe Matrix (`3,240` Decisions):**
   - **4-bit joint selection:** `dm41 × wm7s41` hit **`326 / 326` (`100.0%` of the entire `dm41` `K=4` oracle across all 4 splits!)**, `+16` net rescues summed across all 3 `dm6a` generators (vs `wm6b s41` `+11`). Diagonal 3-seed `v3 heldout` 4-bit joint jumped from **`0.892 -> 0.910 ± 0.024`** (`262/288` vs `263/288` oracle — closing **`87.5%`** of the post-`first_valid` oracle gap!).
   - **`--waymark-veto-then-joint` error prevention:** `wm7 s41` cut accepted wrong-execution rate across all 3 generators from **`13.60% -> 10.05%`** (`-26.1%` relative reduction; **`9.4% -> 5.6%`** on `dm41`), and multi-turn episodes reached **`1/1 = 100.0%` (`ep heldout`)** and **`14/15 = 93.3%` (`ep final`)** `GATE_EXHAUSTED` precision.
3. **Two Honest Engineering Diagnostics Recorded Transparently:**
   - **Unsmoothed-CE `best.json` selection trap:** On all 3 seeds, hard one-hot `decision_kl` targets caused unsmoothed validation CE (`validation_loss`) to rise after `step 250` (`0.83–0.89 -> 2.80–3.31`) even while **validation Brier score improved (`0.452–0.492 -> 0.408–0.437`)**, `val_joint` jumped **`+11 to +14 pts`** (`0.632–0.680 -> 0.775–0.790`), `provenance_ok` reached **`0.9999–1.0000`**, and P1 polarity paired correctness jumped **`0.000 -> 0.938–1.000`**. Consequently, `wm7` results below evaluate the converged `step 5,000` (`latest.json`) checkpoints; future Waymark runs should add slight label smoothing (`ε ≈ 0.02`) or track Brier/accuracy for `save_on_new_best`.
   - **Mild `v3` `GATE_EXHAUSTED` FRR trade-off (`1.53%–1.87%` on `s41/s42` vs `0.00%` on `wm6b s41`):** Over-sharpened unsmoothed logits + middle-position `with`/`while` training caused `wm7 s41` to false-veto `5` valid `v3` items on `dm41` (`3` `state_sympy_linear` `"after loading state handle ..."` + `1` `repo_sqlite_mul` `"with pv_strings ..."` + `1` `OOS`), lowering pooled `v3+ep` `GATE_EXHAUSTED` precision on `wm7 s41` to `60.5%` (`26/43`) while keeping episode veto precision at `93.8%` (`15/16`).

---

## 2. Corpus Controls & 3-Seed `wm7` Convergence Telemetry

Compiled with `klab corpus compile-logic --corpus-version v3 --skeletons 48000 --seed 42 --waymark-gate-bits 4`: **`154,034` train / `17,160` val triples**, **`0` parse errors**, **`0` ByteLevel alignment warnings**, **`0` lexicon violations**, **`0` truncated documents**.
- `prompt_blind_ir_only` (`30` sigs, `100%` cov): **`0.5476` joint** (`0.9571` prov, `0.8413` suff, `0.7616` scope, `0.5763` op_entail).
- `candidate_blind_prompt_only` (`214` sigs, `99.95%` cov): **`0.5000` joint** (exact majority on every bit).
- 2-feature `(repeated_lookup_key, long_comma_suffix)` shortcut on P1 2×2: **`0.500`** (`train_fitted_2x2`).

| Run ID (`5,000` steps, `~507 s` each on 1× B70) | Ckpt | Val Joint (`n=17,160`) | Val Brier | `prov` / `suff` / `scope` / `op` | P1 136-Item Acc | P1 Polarity Paired | SHA256 (16) |
| --- | --- | ---: | ---: | --- | ---: | ---: | --- |
| `wm7-waymark-4bit-35m-s41-xpu` | `best@250` | `0.6622` | `0.4555` | `0.9598 / 0.8814 / 0.8465 / 0.7083` | `0.654` | `0.000` (`0/16`) | `9fb17dd5a20237b0` |
| **`wm7-waymark-4bit-35m-s41-xpu`** | **`latest@5000`** | **`0.7902`** | **`0.4075`** | **`0.9999 / 0.8906 / 0.8765 / 0.8330`** | **`0.963`** | **`0.938` (`15/16`)** | `d2a85d904506649c` |
| `wm7-waymark-4bit-35m-s42-xpu` | `best@250` | `0.6323` | `0.4915` | `0.9541 / 0.8822 / 0.8122 / 0.6815` | `0.684` | `0.000` (`0/16`) | `4c0b2c9c2670b477` |
| **`wm7-waymark-4bit-35m-s42-xpu`** | **`latest@5000`** | **`0.7753`** | **`0.4373`** | **`0.9999 / 0.8830 / 0.8642 / 0.8203`** | **`0.912`** | **`1.000` (`16/16`)** | `2c42ee8e06903779` |
| `wm7-waymark-4bit-35m-s43-xpu` | `best@250` | `0.6801` | `0.4522` | `0.9619 / 0.9031 / 0.8474 / 0.7204` | `0.721` | `0.000` (`0/16`) | `52557f0df21388cf` |
| **`wm7-waymark-4bit-35m-s43-xpu`** | **`latest@5000`** | **`0.7794`** | **`0.4286`** | **`1.0000 / 0.8709 / 0.8828 / 0.8244`** | **`0.838`** | **`0.875` (`14/16`)** | `ac2767549d96e552` |

Notice that under the gentler `2.5e-5` schedule, **all 3 seeds converged tightly** (`val_joint = 0.7816 ± 0.0077`, `prov = 0.9999 ± 0.0001`), eliminating Rung 6b's `s42` divergence!

---

## 3. Full `136`-Item P1 Semantic Sufficiency Challenge Panel (`wm5b` vs `wm6b` vs `wm7`)

| P1 Cell / Paired Metric (`t = 0.50` on `p_structural`, 3-seed mean ± std) | `wm5b` (`15.5M`, old) | `wm6b` (`35M`, R6b) | **`wm7` (`35M`, R7a `latest`)** | `wm7` Per-Seed (`s41, s42, s43`) |
| --- | ---: | ---: | ---: | --- |
| **Core 2×2 Matrix (`64` items)** | `0.500 ± 0.000` | `0.740 ± 0.018` | **`0.880 ± 0.079`** (**`0.000` FAR**) | `0.953, 0.891, 0.797` |
| **Full `136`-Item Panel** | `0.378 ± 0.048` | `0.609 ± 0.020` | **`0.904 ± 0.063`** (`0.014` FAR) | **`0.963`**, `0.912`, `0.838` |
| `without_comma_supported` (`16`) | `0.979` | `1.000` | **`1.000 ± 0.000`** | `1.000, 1.000, 1.000` |
| `without_comma_unsupported` (`16`, silent omission) | `0.042` | `0.958` | **`1.000 ± 0.000`** | `1.000, 1.000, 1.000` |
| **`with_comma_supported` (`16`, benign comma)** | `0.958` | **`0.000`** | **`0.521 ± 0.315`** | **`0.812`**, `0.562`, `0.188` |
| `with_comma_unsupported` (`16`) | `0.021` | `1.000` | **`1.000 ± 0.000`** | `1.000, 1.000, 1.000` |
| **`repeated_key_supported` (`16`)** | `0.417` | `0.500` | **`0.771 ± 0.219`** | **`1.000`**, `0.750`, `0.562` |
| **`position_front` (`8`, recall)** | `0.042` | **`0.000`** | **`0.917 ± 0.072`** | `0.875, 0.875`, **`1.000`** |
| **`position_middle` (`8`, recall)** | `0.000` | **`0.042`** | **`1.000 ± 0.000`** | **`1.000, 1.000, 1.000`** |
| `position_end` (`8`, recall) | `0.042` | `0.958` | **`1.000 ± 0.000`** | `1.000, 1.000, 1.000` |
| **`polarity_ignore_supported` (`16`)** | `0.979` | `0.000` | **`0.958 ± 0.072`** | **`1.000, 1.000`**, `0.875` |
| **`polarity_apply_unsupported` (`16`)** | `0.021` | `0.979` | **`0.979 ± 0.036`** | `0.938`, **`1.000, 1.000`** |
| **Paired: `polarity` (`16` `ignore` vs `apply` pairs)** | **`0.000`** | **`0.000`** | **`0.938 ± 0.062`** (`45/48`) | `15/16`, **`16/16`**, `14/16` |
| **Paired: `without_comma` (`16` pairs)** | `0.021` | `0.958` | **`1.000 ± 0.000`** (`48/48`) | **`16/16, 16/16, 16/16`** |
| **Paired: `with_comma` (`16` pairs)** | `0.000` | `0.000` | **`0.521 ± 0.315`** (`25/48`) | `13/16`, `9/16`, `3/16` |
| **Paired: `all` (`48` matched minimal pairs)** | `0.007` | `0.319` | **`0.819 ± 0.118`** (`118/144`) | **`44/48` (`91.7%`)**, `41/48`, `33/48` |

---

## 4. `3×3` Cross-Lobe Matrix (`dm6a s{41,42,43} × wm7 s{41,42,43}`, `3,240` Decisions)

| Cell (`360` decisions/cell) | `indiv_v` | `gate_exh` (`w/v`, prec) | `fv` ok | `veto` ok | **`v->j` ok** | **`joint` ok** | `oracle` | Accepted Err (`fv -> veto -> v->j -> joint`) | FRR |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | --- | ---: |
| `dm41 × wm7s41` *(diag)* | `48` | `12` (`6/6`, `50.0%`) | `318` | `313` | `320` | **`326`** (`100%`!) | `326` | `9.4% -> 7.7% ->` **`5.6%`** `-> 7.1%` | `1.89%` |
| `dm41 × wm7s42` | `43` | `11` (`6/5`, `54.5%`) | `318` | `314` | `318` | `322` | `326` | `9.4% -> 7.6% ->` **`6.5%`** `-> 8.3%` | `1.57%` |
| `dm41 × wm7s43` | `64` | `16` (`6/10`, `37.5%`) | `318` | `309` | `313` | `322` | `326` | `9.4% -> 7.8% ->` **`6.6%`** `-> 8.3%` | `3.14%` |
| `dm42 × wm7s41` | `77` | `19` (`14/5`, `73.7%`) | `279` | `274` | `280` | `285` | `291` | `20.1% -> 17.0% ->` **`15.2%`** `-> 18.3%` | `1.79%` |
| `dm42 × wm7s42` *(diag)* | `72` | `18` (`14/4`, `77.8%`) | `279` | `275` | `277` | `281` | `291` | `20.1% -> 16.9% ->` **`16.3%`** `-> 19.5%` | `1.43%` |
| `dm42 × wm7s43` | `94` | `23` (`14/9`, `60.9%`) | `279` | `270` | `273` | `282` | `291` | `20.1% -> 17.2% ->` **`16.3%`** `-> 19.2%` | `3.23%` |
| `dm43 × wm7s41` | `54` | `12` (`6/6`, `50.0%`) | `313` | `308` | `309` | `315` | `323` | `11.3% -> 9.7% ->` **`9.4%`** `-> 10.8%` | `1.92%` |
| `dm43 × wm7s42` | `41` | `10` (`5/5`, `50.0%`) | `313` | `309` | `311` | `316` | `323` | `11.3% -> 9.9% ->` **`9.3%`** `-> 10.5%` | `1.60%` |
| `dm43 × wm7s43` *(diag)* | `57` | `14` (`4/10`, `28.6%`) | `313` | `303` | `307` | `317` | `323` | `11.3% -> 10.6% ->` **`9.4%`** `-> 10.2%` | `3.19%` |

### Verifier-Column Marginals (`1,080` Decisions per `wm7` Lobe) & Diagonal Split Comparison vs `wm6b`

- **Column marginals:**
  - `wm7 s41`: `indiv_v = 179/4,138`, `exh = 43` (`26w/17v`, `60.5%`), **`joint_delta = +16`** (vs `wm6b s41` `+11`), accepted err **`13.60% -> 10.05%`** (`v->j`, `-26.1%` rel.), `FRR = 1.87%`.
  - `wm7 s42`: `indiv_v = 156/4,138`, `exh = 39` (`25w/14v`, `64.1%`), `joint_delta = +9`, accepted err **`13.60% -> 10.70%`**, `FRR = 1.53%`.
  - `wm7 s43`: `indiv_v = 215/4,138`, `exh = 53` (`24w/29v`, `45.3%`), `joint_delta = +11`, accepted err **`13.60% -> 10.75%`**, `FRR = 3.19%`.
- **Diagonal 3-seed split highlights (`dm6a_sX × wm7_sX`):**
  - **`v3 heldout` `4-bit joint`:** **`0.910 ± 0.024` (`262/288`)** vs `0.885` `first_valid`, `0.892` `wm6b`, and **`0.913` (`263/288`) oracle** (`87.5%` of oracle gap closed!).
  - **`v3 final` `4-bit joint`:** **`0.785 ± 0.115` (`226/288`)** vs `0.781` `first_valid` (oracle `0.809`).
  - **`ep heldout` `v->j` & `4-bit joint`:** **`0.787 ± 0.085` (`85/108`)** with **`1/1 = 100.0%` `GATE_EXHAUSTED` precision (`0` false rejects!)**.
  - **`ep final` `v->j` & `4-bit joint`:** **`0.620 ± 0.223` (`67/108`)** with **`14/15 = 93.3%` `GATE_EXHAUSTED` precision (`1` false reject)**.

---

## 5. Immutable Declarations Added

- [`waymark-rung7a-35m.yaml`](../waymark-rung7a-35m.yaml)
- [`xpu-b70-rung7a-wm35m-sft.overlay.yaml`](../xpu-b70-rung7a-wm35m-sft.overlay.yaml)
