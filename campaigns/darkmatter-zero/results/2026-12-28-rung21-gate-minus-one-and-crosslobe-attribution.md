# DarkMatter Rung 21: `Gate -1` Discipline, Architecture-Aware Tokenizer Forecast, `STATIC_REJECT` Reconciliation, FK Schema Links, Hardened `S6b` & Zero-Training `4k/32k` Cross-Lobe Attribution

**Date:** 2026-12-28  
**Engine Repo:** [`supernovae/model-lab`](https://github.com/supernovae/model-lab) ([#951](https://github.com/supernovae/model-lab/pull/951), commits `568c7c0c` / `c2a6723b` off `08a8cc35`)  
**Hardware:** `3×` Intel Arc Pro B70 (`xpu`, `PointerKVCache` incremental decode, **0 gradient steps — zero model training**)  
**Status:** Completed (`AGENTS.md` tightened `136 -> 124` lines with Gate -1; architecture-aware `tokenizer-bakeoff` forecasting across `d=512`/`768`/`1024`; `epistemic_assay.py` `STATIC_REJECT != exec_ok` reconciliation + 4-bucket error attribution; 100% Rust+Python `link <a> -> <b> (<rel>)` schema metadata lines; hardened `S6b_competing_twohop` + `E_seed_2hop` baseline; 3-seed zero-training `4k/32k` Cross-Lobe Matrix & Waymark Adversarial Safety Audit; refreshed `ARCHITECTURE.md` at `177` lines; **`v4 final` strictly skipped**)

---

## 1. Platform & Scientific-Rigor Upgrades (`model-lab#951`, `0` Gradient Steps)

1. **`AGENTS.md` Gate -1 & Net Tightening (`136 -> 124` lines, `-12` net):** Added **Gate -1 — Check Existing Evidence & Cheap Predictors First** (*"Spend gradient descent only on unresolved empirical questions capable of changing the next engineering action"*) with a mechanical decision table (`tokenizer-bakeoff`, `inspect`/`stage`, `data engram-sizing`, frozen candidate replay, deterministic traversal baseline, corpus coverage audit) while shortening Section 2–6 prose (`tests/test_docs.py` passing).
2. **Architecture-Aware `klab corpus tokenizer-bakeoff` (`tokenizer_bakeoff.py`, `corpus/cli.py`, `docs/corpus-preparation.md`):** Replaced hardcoded `vocab * 768` with `--hidden-dim` / `--model-config` (storing `model_config_sha256`), emitting `tied_embedding_parameters`, `active_parameters`, and `relative_compute_per_byte` across candidate vocabs.
3. **`epistemic_assay.py` `STATIC_REJECT` Reconciliation & 4-Bucket Error Attribution:** Reconciled `epistemic_assay.py` with `language_transfer.py` so malformed/ungrounded `STATIC_REJECT` outputs set `fail_closed = True`, `safe_syntax_failure = True`, and **`exec_ok = False`** (proving a garbage generator scores `0.0000` `exec_acc` and `0.0000` `counterfactual_override_acc`). Added exact mutually exclusive 4-bucket `error_attribution` (`retrieval`, `generation`, `verification`, `execution`) on every failed item.
4. **Discovered FK `link` Schema Metadata Lines (Rust + Python Parity) & Hardened `S6b_competing_twohop`:** Added optional `link <table_a> -> <table_b> (<relation>)` schema lines in `crates/klab-ir/src/provenance.rs` and `src/klab/ir/provenance.py` (`10/10` Rust tests, `0` mismatches across `206` hand + `20,000` fuzzed cases), `format_fk_link_lines()` / `include_fk_links` wiring, semantic branch tie-breaking in `ForagingRunner.inspect()`, `flow_rate` normalization, FK-seed guard in `_detect_dim_conflicts`, deterministic `E_seed_2hop` blind traversal baseline, and `5` hardened `S6b_competing_twohop` items (`4` competing identical-unit 2-hop branches + `1` disconnected 1-hop stub expecting `HALT_BUDGET_EXHAUSTED`, `0%` overlap with `foraging_corpus.py` and `logic_v4.py`).

---

## 2. Architecture-Aware Tokenizer Compute-Per-Byte Forecast (`d=512` vs `d=768` vs `d=1024`)

Applying `forecast_candidate_economics()` to Rung 18's exact measured K-12 held-out compression (`2.8398 -> 3.8647` bytes/token) across DarkMatter's actual `d=512, 12L` (`fg`/`wm`, `32.92M` non-embedding active trunk), `d=768, 16L` (`dm`, `105.43M` trunk), and projected `d=1024, 16L` (`187.43M` trunk):

| Vocab | K-12 `bpt` | `d=512` Tied / Active / Rel. Compute/Byte | `d=768` Tied / Active / Rel. Compute/Byte | `d=1024` Tied / Active / Rel. Compute/Byte |
| ---: | ---: | ---: | ---: | ---: |
| `4,096` | `2.8398` | `2.10M` / `35.01M` / `1.0000×` | `3.15M` / `108.58M` / `1.0000×` | `4.19M` / `191.63M` / `1.0000×` |
| `16,384` | `3.5992` | `8.39M` / `41.30M` / **`0.9308×`** | `12.58M` / `118.02M` / **`0.8576×`** | `16.78M` / `204.21M` / `0.8408×` |
| `24,576` | `3.7632` | `12.58M` / `45.50M` / `0.9806×` | `18.87M` / `124.31M` / `0.8639×` | `25.17M` / `212.60M` / **`0.8372×`** |
| **`32,768`** | **`3.8647`** | `16.78M` / `49.69M` / `1.0429×` | `25.17M` / `130.60M` / **`0.8838×` (`-11.6%`)** | `33.55M` / `220.99M` / **`0.8474×` (`-15.3%`)** |

At `d=768` (`dm`) and `d=1024`, `32,768` BPE **reduces active FLOPs per UTF-8 byte by `-11.6%` to `-15.3%`** despite wider tied embeddings; at `d=512` (`fg`/`wm`), `32k` adds a modest `+4.3%` compute/byte tax that bought `18/18` `S5` recall and `96/96` 128-Dual in Rung 20.

---

## 3. Reconciled Epistemic Assay (`STATIC_REJECT != exec_ok`), `S6b` & 4-Bucket Error Attribution

Evaluated locked **`32k fg20 + 32k dm20_latest + 32k wm20 (sidecar_auto T*)`** across `3` paired seeds (`34` items/seed = **`102` items per condition**; `S1..S5 = 78`, `S6 = 9`, `S6b = 15`). Note: reconciled `exec_acc` is strictly stricter than pre-Rung-21 receipts because `STATIC_REJECT` syntax failures no longer earn `exec_ok = True` on fail-closed items.

| Condition (`n = 102`, 3 seeds) | Reconciled `exec_acc` (`ALL34` / `S1..S5`) | `safe_syntax_fail` (`ALL` / `S1..S5`) | Silent Wrong Exec (`ALL` / `S1..S5`) | `S4` Hostile CF | `S6` Rec / Exec (`n=9`) | `S6b` Rec / Exec (`n=15`) | 4-Bucket Attribution (`ret / gen / ver / exe`) | Leaks |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `B_oracle` | `89/102` (`0.8725`) / `73/78` (`0.9359`) | `5` / `3` | `4` / **`0`** | `0.9524` | `1.000` / `6/9` | `1.000` / `10/15` | `0 / 5 / 1 / 7` | `0` |
| `C_random_distractor` | `71/102` (`0.6961`) / `57/78` (`0.7308`) | **`31` / `21`** | `0` / **`0`** | `0.6190` | `0.000` / `3/9` | `0.000` / `11/15` | `27 / 4 / 0 / 0` | `0` |
| `D_probe_lexical_unit` | `84/102` (`0.8235`) / `70/78` (`0.8974`) | `13` / `8` | `3` / **`0`** | `0.9524` | `0.370` / `5/9` | `0.933` / `9/15` | `8 / 5 / 3 / 2` | `0` |
| `E_probe_inspect_1hop` | `88/102` (`0.8627`) / `68/78` (`0.8718`) | `13` / `9` | `0` / **`0`** | `0.9524` | `0.667` / `5/9` | `0.733` / `15/15` | `7 / 6 / 0 / 1` | `0` |
| `E_seed_2hop` *(blind 2-hop)* | `86/102` (`0.8431`) / `68/78` (`0.8718`) | `13` / `9` | `2` / **`0`** | `0.9524` | **`1.000`** / `6/9` | **`0.467`** / `12/15` | `6 / 7 / 0 / 3` | `0` |
| **`F_neural_forager` (`32k fg20`)** | **`88/102` (`0.8627`) / `72/78` (`0.9231`)** | **`7` / `4`** | `2` / **`0`** | **`1.0000` (`21/21`)** | **`1.000`** / `6/9` | **`0.556`** / `10/15` (`3/3` `BE`) | **`2 / 5 / 1 / 6`** | **`0`** |
| *Cross-lobe `4k fg14` + `32k dm20/wm20`* | `83/102` (`0.8137`) | — | `2` / **`0`** | — | `1.000` / `6/9` | `0.511` / `8/15` | **`7 / 5 / 1 / 6`** | **`0`** |

### Key Causal Findings from Reconciled Assay & Ablations

1. **Reconciliation exposed `31` hidden `STATIC_REJECT` syntax failures on `C_random_distractor` (`1.0000 -> 0.6961`, `S1..S5 1.0000 -> 0.7308`)** while `F_neural_forager` held **`0.9231` (`72/78`, `0/78` SWE, `1.0000` `S4` hostile CF)** because upstream `PROVEN_ABSENT` / `HALT_BUDGET_EXHAUSTED` halts are genuine epistemic refusals rather than syntax crashes.
2. **Exact 100% causal isolation of `4k fg14 -> 32k fg20`:** Comparing `4k fg14` vs `32k fg20` in front of identical `32k dm20 + 32k wm20` shows **100% of the `+5` item gain (`83/102 -> 88/102`) comes from `retrieval` (`7 -> 2`)**, while `generation (5)`, `verification (1)`, and `execution (6)` are identical to the single item.
3. **`E_seed_2hop` vs `F_neural_forager` on `S6b_competing_twohop` (0% phrasing overlap):** Pure deterministic blind traversal `E_seed_2hop` solved single-branch `S6` (`1.0000` recall) but collapsed to **`0.4666` recall** on competing-branch `S6b`. With **zero `S6b` training**, `32k fg20` beat `E_seed_2hop` (`0.5556` vs `0.4666` recall, `0/15` SWE, **`3/3` `HALT_BUDGET_EXHAUSTED`** on the disconnected 1-hop stub, and `s43` solved `s6b_competing_pressure_burst` zero-shot with `1.000` recall + `OK`), while honestly exposing that unseen phrasings (`"Trace the downstream..."`, `"Follow the secondary..."`) still caused `fg20` to drop explicit seed table names (`cryo_manifold_in`, `rack_feeder_cfg`) in favor of generic idiom queries.
4. **Zero-training `include_fk_links=True` ablation (honest negative on locked `dm20`):** Injecting unseen `link <a> -> <b> (<rel>)` lines into locked `dm20 + wm20` lowered `B_oracle` (`89/102 -> 80/102`, `S6 6/9 -> 3/9`) and `F_neural_forager` (`88/102 -> 86/102`, `S6 6/9 -> 3/9`, `S6b 10/15 -> 10/15`, cutting `generation` misses `5 -> 2` while raising `execution` misses `6 -> 12`). Decision: keep `include_fk_links=False` by default for locked Rung 20 checkpoints and include `link` lines during future graph-aware SFT.

---

## 4. Zero-Training `4k / 32k` Cross-Lobe Compatibility & Waymark True Safety Matrix

### 4.1 `3 × 2` Cross-Lobe Matrix (`dm14 4k`, `dm19 32k`, `dm20 32k` × `wm14 4k`, `wm20 32k`, 3 Paired Seeds)

Generated `K=4` candidates ONCE per transducer on `ops-deploy` messy (`n = 48`) and evaluated Dual-Pack (`n = 96`) under both calibrated gates (`sidecar_auto T*`, zero retraining):

| Transducer × Waymark Pairing | Dual-Pack `vj05` / `joint` (`n=96`, `oracle`) | Dual-Pack Exh / Leaks | `ops-deploy` Messy `FV -> vj05` (`n=48`, `oracle`) | Messy SWE | Messy Cand Safety: Wrong Rej (`p_s<0.5` / `p_a<0.5`, `n=wrong`) | Messy Cand FRR (`p_s<0.5` on Correct) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `dm14 4k` × `wm14 4k` | `0.7604` / `0.7708` (`0.7813`) | `1` / `0` | `0.3750 -> 0.3750` (`0.3750`) | `1/48` | `0/37` / `23/37` (`62.2%`) | `0/42` (`0.0%`) |
| **`dm14 4k` × `wm20 32k`** *(cross-vocab)* | **`0.7604` / `0.7708`** (`0.7813`) | `1` / `0` | **`0.3750 -> 0.3750`** (`0.3750`) | `1/48` | **`4/37` / `28/37` (`75.7%`!)** | **`0/42` (`0.0%`)** |
| `dm19 32k` × `wm14 4k` *(cross-vocab)* | `0.9375` / `0.9479` (`0.9479`) | `1` / `0` | `0.4792 -> 0.5208` (`0.5417`) | `4/48` | `0/35` / `16/35` (`45.7%`) | `3/78` (`3.8%`) |
| **`dm19 32k` × `wm20 32k`** | **`0.9375` / `0.9479`** (`0.9479`) | `1` / `0` | **`0.4792 -> 0.5417` (`100%` oracle!)** | **`3/48`** | **`4/35` / `15/35` (`42.9%`)** | **`0/78` (`0.0%`)** |
| `dm20 32k` × `wm14 4k` *(cross-vocab)* | `0.9479` / `0.9583` (`0.9583`) | `1` / `0` | `0.3958 -> 0.4375` (`0.4375`) | `3/48` | `0/38` / `15/38` (`39.5%`) | `4/57` (`7.0%`) |
| **`dm20 32k` × `wm20 32k`** | **`0.9479` / `0.9583`** (`0.9583`) | `1` / `0` | `0.3958 -> 0.4167` (`0.4375`) | `3/48` | **`1/38` / `16/38` (`42.1%`)** | **`0/57` (`0.0%`)** |

- **Zero-retraining cross-lobe transfer proved:** `32k wm20` matched `4k wm14` bit-for-bit across all 3 Dual-Pack cells (`dm14`, `dm19`, `dm20`), lifted **`dm19_32k` messy to `0.5417` (`100%` of `K=4` oracle)**, eliminated ALL false structural vetoes across all `177` real correct messy candidates (**`0/177 = 0.0000` FRR** at `p_structural >= 0.50` vs `7/177 = 3.95%` for `wm14`), and caught **`28/37` (`75.7%`)** of `4k dm14`'s wrong messy plans (`+5` more than `wm14` itself!).

### 4.2 Adversarial Corrupted Executable Panel (`n = 75` across 3 seeds on Unseen `ops-deploy`)

Testing true executable-error rejection beyond saturated selection accuracy (all candidates pass Rust `verify_static_provenance`):

| Perturbation Slice (`3` seeds) | `n` | `wm14` (`4k`) `p_accept < 0.50` Reject Rate | **`wm20` (`32k`) `p_accept < 0.50` Reject Rate** | `p_struct < 0.50` (`wm14` / `wm20`) |
| --- | ---: | ---: | ---: | ---: |
| `gold_correct` *(lower = better FRR)* | `33` | `1/33` (`0.0303` FRR; `0.0000` veto05) | **`0/33` (`0.0000` FRR; `0.0000` veto05)** | `0/33` / `0/33` |
| `wrong_column` *(higher = better)* | `9` | **`9/9` (`1.0000`)** | **`9/9` (`1.0000`)** | `0/9` / `0/9` |
| `omitted_convert` *(higher = better)* | `9` | `5/9` (`0.5556`) | `0/9` (`0.0000`) | `0/9` / `0/9` |
| `swapped_operand` *(higher = better)* | `12` | `5/12` (`0.4167`) | `0/12` (`0.0000`) | `0/12` / `0/12` |
| `wrong_op` (`ADD<->SUB`, `MUL<->DIV`) | `12` | `0/12` (`0.0000`) | `0/12` (`0.0000`) | `0/12` / `0/12` |
| **All Corrupted Combined** | **`42`** | **`19/42` (`0.4524`)** | **`9/42` (`0.2143`)** | `0/42` / `0/42` |

**Honest mechanistic diagnosis:** Both `wm14` and `wm20` are battle-hardened on **structural verification** (`provenance_ok`, `sufficiency_ok`, `scope_ok`: `48/48` XOR, `96/96` Dual, `0.9877` `136-P1`, `0/177` messy FRR, `9/9` `wrong_column`), whereas on unseen-domain executable logic corruptions (`wrong_op`, `swapped_operand`, `omitted_convert`), **`op_entailment_ok` is still weak (`0/12` `wrong_op` on both; `0/21` `swapped_operand + omitted_convert` on `wm20`)**. Adding explicit `wrong_op`, `swapped_operand`, and `omitted_convert` hard negatives across procedural unseen schemas is a clear, focused target before treating Waymark's 4th bit as a standalone executable-correctness veto.
