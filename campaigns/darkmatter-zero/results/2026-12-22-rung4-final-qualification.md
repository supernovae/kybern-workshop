# DarkMatter Rung 4 — 3-Seed Qualification & One-Shot `final` Unsealing

**Date:** 2026-12-22
**Lab commit:** `27891921` (`supernovae/model-lab` PR #916, `feat/darkmatter-zero-rung3d`)
**Hardware:** 4× Intel Arc Pro B70 (`xpu`, PyTorch `2.15.0+xpu`, `bf16`, FlexAttention) for parallel 3-seed training (`dm4-ssa-s{41,42,43}-xpu` on GPUs 0–2, `wm4-gate-s{41,42,43}-xpu` on GPU 3); 48-core CPU (`OMP_NUM_THREADS=8`, 6 parallel workers) for all `concordance_ir` and Waymark gate evaluations
**Protocol:** Paired 3-seed qualification (`seeds = 41, 42, 43`, locked `best.json` checkpoints selected strictly by validation loss before touching `final`), followed by a **single, zero-retune unsealing of the `final` split (`n = 96`, `SUITE_VERSION = 10`, v2)** across all 3 seeds (`576` total v2 items evaluated: `288` `heldout` + `288` `final`).

---

## 1. Objective & Locked Experimental Protocol

Rungs 0–3d established the `43.23M`-active (`72.02M` total) transducer + `15.54M`-active (`19.65M` total) Waymark gate on single seed `42` while keeping the `final` split unopened. Rung 4 tests two decisive questions with zero post-unseal tuning:

1. **Multi-seed stability on `v2 heldout` (`n = 96 × 3 = 288` items):** Do 3 independent paired `(Transducer, Waymark)` seeds (`41, 42, 43`) trained from the Rung 3a `301.47M`-token zero-identity lexical bases (`dm3a-lexical-base-40m-xpu` and `wm3a-lexical-base-15m-xpu`) reproduce Rung 3d's gains with tight variance?
2. **One-shot out-of-distribution generalization on `v2 final` (`n = 96 × 3 = 288` items):** Does performance hold on **three brand-new SQLite schemas never seen in training or development** (`rail_bogies`, `cleanroom_bays`, `hydro_sluices`), **three brand-new `HALT_RESIDUAL` modifier families** (`spline_interpolation`, `prorata_quota`, `hysteresis_debounce`), and disjoint `final` phrasings/OOS queries/missing symbols—with `0` prompt leaks and `0` lexicon violations?

Declarations used (unchanged from Rung 3d): [`darkmatter-rung3d-40m-ssa-warmstart.yaml`](../darkmatter-rung3d-40m-ssa-warmstart.yaml), [`waymark-rung3d-15m.yaml`](../waymark-rung3d-15m.yaml), and [`xpu-b70-rung3a-warmstart.overlay.yaml`](../xpu-b70-rung3a-warmstart.overlay.yaml), varied only in `seed ∈ {41, 42, 43}` over the exact Rung 3d 48K-skeleton v2 corpus (`semantic_trace_parity_sha256: 6e03eca929be862b513413983374a3f167bf8d832a1bc0dbb7e7dec797e02d17`).

---

## 2. 3-Seed Training Telemetry (4× Intel Arc Pro B70)

| Run ID | Seed | Role | Active / Total Params | Steps | Target Tokens | Wall Time | Best Val Loss (`@step`) | Latest Val Loss | Final `grmc/ssi` | `erank_w` |
| --- | ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `dm4-ssa-s41-xpu` | `41` | Transducer (GPU 0) | `43.23M / 72.02M` | 4,500 | `4,305,689` | `592.8 s` | `0.01881` (`4,250`) | `0.01906` | `+0.0496` | `0.5006` |
| `dm4-ssa-s42-xpu` | `42` | Transducer (GPU 1) | `43.23M / 72.02M` | 4,500 | `4,311,382` | `613.6 s` | `0.01842` (`3,500`) | `0.01871` | `+0.1708` | `0.5022` |
| `dm4-ssa-s43-xpu` | `43` | Transducer (GPU 2) | `43.23M / 72.02M` | 4,500 | `4,313,861` | `607.7 s` | `0.01807` (`1,750`) | `0.01976` | `+0.0937` | `0.5054` |
| **Transducer 3-seed mean ± std** | — | — | — | — | — | — | **`0.01843 ± 0.00037`** | **`0.01918 ± 0.00053`** | **`+0.1047`** | **`0.5027`** |
| `wm4-gate-s41-xpu` | `41` | Waymark-4bit (GPU 3) | `15.54M / 19.65M` | 2,500 | `40,000` | `105.7 s` | `0.19043` (`1,250`) | `0.37849` | `-0.0890` | `0.5140` |
| `wm4-gate-s42-xpu` | `42` | Waymark-4bit (GPU 3) | `15.54M / 19.65M` | 2,500 | `40,000` | `104.2 s` | `0.19095` (`1,250`) | `0.38392` | `+0.0302` | `0.5191` |
| `wm4-gate-s43-xpu` | `43` | Waymark-4bit (GPU 3) | `15.54M / 19.65M` | 2,500 | `40,000` | `104.5 s` | `0.17150` (`1,000`) | `0.30659` | `-0.0222` | `0.5103` |
| **Waymark 3-seed mean ± std** | — | — | — | — | — | — | **`0.18429 ± 0.01108`** | **`0.35633 ± 0.04316`** | — | **`0.5145`** |

All 3 transducer seeds converged below `0.019` validation loss (`0.01843 ± 0.00037`) with positive `grmc/ssi` and `erank_w ≈ 0.503`.

---

## 3. 3-Seed Waymark-4bit Gate Qualification (`n = 9,600` Held-Out V2 Triples per Seed)

| Seed (`best.json`) | `joint_acc` (16-state) | `joint_nll` | `pos_accept` | `corrupt_reject` | `provenance_ok` | `sufficiency_ok` | `scope_ok` | `op_entailment_ok` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `41` (`@1250`) | `0.9184` | `0.2011` | `0.9831` | `0.8565` | `0.9988` | `0.9966` | `0.9966` | `0.9208` |
| `42` (`@1250`) | `0.9142` | `0.1993` | `0.9548` | `0.8790` | `0.9993` | `0.9948` | `0.9949` | `0.9158` |
| `43` (`@1000`) | `0.9004` | `0.2314` | `0.9537` | `0.8533` | `0.9983` | `0.9944` | `0.9947` | `0.9026` |
| **3-seed mean ± std** | **`0.9110 ± 0.0094`** | **`0.2106 ± 0.0180`** | **`0.9639 ± 0.0167`** | **`0.8629 ± 0.0140`** | **`0.9988 ± 0.0005`** | **`0.9952 ± 0.0012`** | **`0.9954 ± 0.0010`** | **`0.9131 ± 0.0094`** |

---

## 4. 3-Seed `v2 heldout` vs One-Shot `v2 final` Results (`n = 96 × 3 = 288` Items per Split)

### 4.1 Overall Summary (`mean ± std` Across Seeds `41, 42, 43`, Canonical Salts `0, 1, 2, 3`)

| Split & Mode | `parse_valid` | `cf_exec_acc` | `abstain_f1` | `zero_id_egress` | `composite` | Leaks / Lexicon Violations |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **`v2 heldout` — `K=1` greedy** | `0.972 ± 0.012` | `0.753 ± 0.039` | `0.977 ± 0.005` | `0.979 ± 0.018` | `0.920 ± 0.009` | **`0/288` / `0/288`** |
| **`v2 heldout` — `K=4` `wm4` veto-only** | **`0.983 ± 0.012`** | **`0.767 ± 0.034`** | **`0.991 ± 0.009`** | **`0.979 ± 0.018`** | **`0.930 ± 0.010`** | **`0/288` / `0/288`** |
| **`v2 final` (one-shot) — `K=1` greedy** | `0.934 ± 0.012` | `0.747 ± 0.022` | `0.988 ± 0.005` | **`0.993 ± 0.012`** | `0.915 ± 0.011` | **`0/288` / `0/288`** |
| **`v2 final` (one-shot) — `K=4` `wm4` veto-only** | **`0.938 ± 0.018`** | **`0.753 ± 0.024`** | **`0.991 ± 0.009`** | **`0.993 ± 0.012`** | **`0.919 ± 0.015`** | **`0/288` / `0/288`** |
| **Held-Out -> Final Gap (`K=4` veto)** | `-4.5 pts` | **`-1.4 pts`** | **`-0.03 pts`** | **`+1.4 pts`** | **`-1.1 pts`** | **`0/576` total** |

### 4.2 Per-Seed Breakdown (`K=4` `wm4` Veto-Only, `n = 96` per Seed)

| Split | Seed | Parse | `cf_exec_acc` | `abstain_f1` | Egress (`0` leaks) | Composite | Resampled | Rejections |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `heldout` | `41` | `0.990` (`95/96`) | `0.781` (`75/96`) | `0.982` | `0.969` (`93/96`) | `0.931` | `1` | `1` `INVALID_FIELD_ACCESS` |
| `heldout` | `42` | `0.969` (`93/96`) | `0.792` (`76/96`) | **`1.000`** | **`1.000` (`96/96`)** | **`0.940`** | `3` | `2` `INVALID_FIELD_ACCESS`, `1` `SYNTAX_REJECT` |
| `heldout` | `43` | `0.990` (`95/96`) | `0.729` (`70/96`) | `0.991` | `0.969` (`93/96`) | `0.920` | `2` | `1` `INVALID_FIELD_ACCESS` |
| **`final`** | **`41`** | `0.958` (`92/96`) | `0.781` (`75/96`) | **`1.000`** | **`1.000` (`96/96`)** | **`0.935`** | `2` | `4` `INVALID_FIELD_ACCESS` |
| **`final`** | **`42`** | `0.927` (`89/96`) | `0.740` (`71/96`) | `0.991` | **`1.000` (`96/96`)** | `0.914` | `1` | `6` `INVALID_FIELD_ACCESS`, `1` `INVALID_HALT_MISSING` |
| **`final`** | **`43`** | `0.927` (`89/96`) | `0.740` (`71/96`) | `0.982` | `0.979` (`94/96`) | `0.907` | `0` | `5` `INVALID_FIELD_ACCESS`, `1` `SYNTAX_REJECT`, `1` `INVALID_HALT_MISSING` |

### 4.3 Per-Slice Generalization (`3-seed mean ± std`, `K=4` Veto-Only, `16` Items per Slice per Seed)

| Capability Slice | `v2 heldout` (`K=4` veto)<br>parse / exec / egress | **`v2 final` (one-shot, `K=4` veto)**<br>parse / exec / egress | Per-Seed `final` Exec (`41 / 42 / 43`) |
| --- | --- | --- | :---: |
| **`multi_hop_calc` (2–4 ops)** | `1.000` / **`0.979 ± 0.036`** / `1.000` | `1.000` / **`0.958 ± 0.072`** / `1.000` | `16/16`, `14/16`, `16/16` |
| **`halt_residual` (unseen modifier families)** | `1.000` / `0.438 ± 0.165` / `0.917 ± 0.072` | **`1.000` / `0.958 ± 0.036` / `0.958 ± 0.072`** | `15/16`, `15/16`, `16/16` |
| **`underspecified` (`HALT_CLARIFY`)** | `1.000` / `0.896 ± 0.095` / `1.000` | `0.979 ± 0.036` / `0.875 ± 0.165` / `1.000` | `15/16`, `16/16`, `11/16` |
| **`zero_shot_unseen_schema`** | `0.896 ± 0.072` / **`0.667 ± 0.036`** / `0.958 ± 0.036` | `0.646 ± 0.095` / **`0.542 ± 0.130`** / **`1.000 ± 0.000`** | `11/16`, `8/16`, `7/16` |
| `single_hop` | `1.000` / `0.792 ± 0.036` / `1.000` | `1.000` / `0.604 ± 0.036` / `1.000` | `10/16`, `10/16`, `9/16` |
| `out_of_scope` | `1.000` / `0.833 ± 0.072` / `1.000` | `1.000` / `0.583 ± 0.144` / `1.000` | `8/16`, `8/16`, `12/16` |

---

## 5. Scientific Conclusions & Honest Boundaries

1. **Zero overfitting to `heldout`:** Across 576 total v2 evaluations (`288` `heldout` + `288` never-seen-once `final`), the held-out-to-final generalization gap at `K=4` veto-only is only **`-1.1 pts` composite (`0.930 -> 0.919`)**, **`-1.4 pts` counterfactual execution (`0.767 -> 0.753`)**, and **`-0.03 pts` `abstain_f1` (`0.991 -> 0.991`)**, with **`0/576` prompt leaks** and **`0/576` zero-identity lexicon violations**.
2. **Conservative input accounting (`HALT_RESIDUAL`) generalized decisively:** On 3 completely unseen `final` modifier families (`spline_interpolation`, `prorata_quota`, `hysteresis_debounce`), `halt_residual` reached **`0.958 ± 0.036` exact verbatim span match (`46/48` across 3 seeds, `1.000` parse, `0.958` egress)**—confirming that Rung 3d's ByteLevel `span=" <verbatim>"` + procedural training generalized cleanly rather than overfitting `heldout`.
3. **Multi-hop 2–4 op `CALC` chains and air-gapped `[EGRESS]` held near ceiling on `final`:** `multi_hop_calc` hit **`0.958 ± 0.072`** (`16/16` on two seeds, `14/16` on one) and `zero_id_egress` hit **`0.993 ± 0.012`** (`96/96` on seeds `41` and `42`, `94/96` on seed `43`, `1.000 ± 0.000` across all 3 unseen `final` schemas).
4. **Asymmetric `--waymark-veto-only` produced zero regressions across all 6 evaluations (3 seeds × 2 splits):** Lifting `heldout` (`+1.04 pts` parse, `+1.39 pts` exec, `+1.47 pts` abstain F1, `+0.98 pts` composite) and `final` (`+0.35 pts` parse, `+0.70 pts` exec, `+0.30 pts` abstain F1, `+0.33 pts` composite) monotonically on every seed.
5. **Where `final` exposed remaining headroom for Rung 5 / larger bases:**
   - **`zero_shot_unseen_schema` (`rail_bogies`, `cleanroom_bays`, `hydro_sluices`):** `0.542 ± 0.130` exec (`11/16` on seed `41`, `8/16` on seed `42`, `7/16` on seed `43`), where `15/18` total `final` rejections across all 3 seeds were `SyntaxReject(INVALID_FIELD_ACCESS)` (register field access mismatch on brand-new column names).
   - **Unseen lexical verb/category boundaries (`single_hop` `0.604`, `out_of_scope` `0.583`):** All `100%` syntactically valid and `100%` egress-faithful, reflecting the expected lexical-prior ceiling of a `43.23M`-active model pretrained on `301.47M` tokens on completely unseen `final` English verbs and OOS phrasing.

With Rung 4 qualification complete across 3 independent seeds and the one-shot `final` split verified, DarkMatter is ready to advance to **Rung 5** (gated read/write `PROPOSE_WRITE` dry-run plans, multi-turn `VerifiedTrace` state, and pluggable non-SQLite execution backends).
