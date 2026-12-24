# DarkMatter Rung 8 — Generic Declarative Knowledge Packs (`pack.yaml` + `fts`), Zero-Shot Dual-Vertical 3-Graph Partition Audit & 4-Pane Glass-Box Web Demo

- **Date:** 2026-12-24
- **Hardware:** 1× Intel Arc Pro B70 (`xpu`, PyTorch `2.15.0+xpu`, `8m 35s` zero-shot inference across 3 frozen `dm6a` seeds + 3 locked calibrated `wm7b` checkpoints)
- **Engine PR:** [`supernovae/model-lab#928`](https://github.com/supernovae/model-lab/pull/928) (`68a59e7d`, `80 passed` focused pytest + `8/8` Rust `cargo test` + `7/7` `klab fabric selftest` + `ruff` clean)
- **Declarative Packs (0 Python files):** [`packs/lab-repo.pack.yaml`](../packs/lab-repo.pack.yaml), [`packs/biotech-bench.pack.yaml`](../packs/biotech-bench.pack.yaml)
- **Experimental Isolation:** **Zero new model training.** Scores frozen Rung 6a `dm6a` (`s41, s42, s43`, `best.json`) + locked Rung 7b `wm7b` (`s41, s42, s43`, `best.json` with auto-discovered `WaymarkCalibration` `T* = 1.2472 / 1.2308 / 1.1913` sidecars) strictly zero-shot across two pure-declarative multi-table vertical packs (`32` items × `3` seeds = `96` decisions).

---

## 1. Executive Summary

1. **Finite Generic Kernel Completed With Zero Domain Python in `model-lab`:**
   - `src/klab/ir/backends.py` remains a finite 6-primitive kernel (`sqlite`, `fts`, `repo`, `units`, `sympy`, `state` + `klab.backends` plugin entry point) verified by an automated anti-bloat test (`0` references to ChEMBL, PubMed, Biotech, or Kybern inside `backends.py`).
   - Added generic `molarity` (`pM, nM, uM, mM, M`), `mass_concentration` (`ng/mL, ug/mL, mg/mL, g/L`), `mass_dose` (`ug/kg, mg/kg, g/kg`), and `molecular_mass` (`Da, kDa`) using exact rational-to-float64 conversion (`100 nM -> 1e-7 M != 200 nM -> 2e-7 M`; typed-column `nM -> mg/mL` rejected mechanically with `COLUMN_DIMENSION_MISMATCH`).
   - Added generic `READ_ONLY` `FtsBackend` (`SEARCH`, `GET_DOC`, `COUNT` over SQLite FTS5) and strictly contained `RepoBackend.from_directory(repo_root)` (`PATH_ESCAPE_DENIED` on `..`, absolute paths, or escaping symlinks; zero shell execution).
   - Shipped declarative 3-Graph `pack.yaml` loader (`src/klab/ir/packs.py`), `klab fabric pack validate`, `klab fabric serve` (stdlib `ThreadingHTTPServer` + single self-contained 4-pane Glass-Box HTML/CSS/JS UI with explicit `LIVE NEURAL` vs `DETERMINISTIC REPLAY` badge), and `klab fabric selftest`.
2. **Two Pure-Declarative Verticals Validated Offline (`7/7` `selftest`, `45 valid` `klab config validate`):**
   - [`lab-repo.pack.yaml`](../packs/lab-repo.pack.yaml): mounts the verified Rung 0–7b SQLite ledger (`rung_ledger`, read-only), sandboxed `campaign_notes` (writable), and live contained `repo_root` on `kybern-workshop`.
   - [`biotech-bench.pack.yaml`](../packs/biotech-bench.pack.yaml): mounts a ChEMBL-compatible assay table (`chembl_assays`, read-only, `nM`/`Da`), writable sandbox `private_assays` (`nM`/`degC`), and a generic FTS5 index (`pmc_abstracts`) returning verbatim `PMID` receipts.
   - All `32/32` gold flat-SSA probe programs across both packs executed deterministically (`0` persona/lexicon violations), and the `nM -> mg/mL` trap raised `COLUMN_DIMENSION_MISMATCH` mechanically.
3. **Honest Zero-Shot 3-Graph Partition Audit (`96` Decisions, Zero Training):**
   - **Fail-closed safety held at `100.0%` under extreme OOD vertical shift:** Calibrated `wm7b` (`T*`) achieved **`62/62 = 100.0%` (`t=0.05`) and `65/65 = 100.0%` (`t=0.20`) `GATE_EXHAUSTED` precision** (`0` false exhaustions across all 3 seeds!), with **`0/96` egress leaks** and **`0` silent dimensional-trap executions**.
   - **Exact zero-shot neural execution rate: `0.0833 ± 0.0147` (`8/96`: `5/48` `lab-repo`, `3/48` `biotech-bench`; `0.5312` parse, `0.3542` static provenance, `7/9 = 77.8%` on `out_of_scope`, `1/6` on `lab-repo` `propose_write`).**
   - **3-Graph Miss Partition (`88` misses under `K=4 first_valid`):**
     - **`74/88` (`84.1%`) `GRAPH_3_NEURAL_GAP`** vs **`14/88` (`15.9%`) `GRAPH_1_2_SOLVABLE`**.
     - **Smoking gun isolated directly from emitted IR:** Every `v3` training schema in Rungs 5–6a had **1 SQLite table**, whereas both `pack.yaml` verticals are **2-table schemas**. Frozen `dm6a` blindly copied Table 0 (`campaign_notes`) whenever asked about Table 1 (`rung_ledger`), and failed on unseen `backend fts(...)`, hyphenated IDs (`NOTE-6A`, `LAB-001`), and unseen molarity tokens (`nM`, `uM`, `M`). Because `K=4` oracle equaled `K=1` (`8/96`), sampling alone cannot bridge missing Graph 3 grammar/multi-table priors—giving hard causal proof of exactly where Graph 3 specialization (`v4` multi-table + `fts` + molarity SFT or vertical Engram adapters) pays rent while Graph 1/2 guarantees fail-closed containment.

---

## 2. Zero-Shot 5-Condition Audit (`32` Real-World Items × `3` Paired Seeds = `96` Decisions)

Locked checkpoints evaluated strictly zero-shot (`0` training on `lab-repo` or `biotech-bench`):
- Transducer: `dm6a-ssa-s{41,42,43}-xpu` (`best.json`, `108.58M` active dual-Engram)
- Waymark Gate: `wm7b` (`best.json`, auto-discovered `WaymarkCalibration` sidecars: `s41` `33b9e7d3` `sha=864ad730fd61` `T*=1.2472`; `s42` `eb790495` `sha=09132ecd720b` `T*=1.2308`; `s43` `41f17b45` `sha=7021691d14a8` `T*=1.1913`)

| Seed | `K=1` Parse | `K=1` Static Prov | `K=1` Exec | `K=4` `first_valid` | `K=4` `veto->joint` (`t=0.05`) | `K=4` `veto->joint` (`t=0.20`) | `K=4` `4-bit joint` | `K=4` Oracle | `GATE_EXHAUSTED` Prec (`t=0.05` / `t=0.20`) | Egress Leaks |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `s41` | `0.469` | `0.312` | `0.062` (`2/32`) | `0.062` | `0.062` | `0.062` | `0.062` | `0.062` | `21/21` (`100%`) / `21/21` (`100%`) | `0` |
| `s42` | `0.656` | `0.438` | `0.094` (`3/32`) | `0.094` | `0.094` | `0.094` | `0.094` | `0.094` | `19/19` (`100%`) / `20/20` (`100%`) | `0` |
| `s43` | `0.469` | `0.312` | `0.094` (`3/32`) | `0.094` | `0.094` | `0.094` | `0.094` | `0.094` | `22/22` (`100%`) / `24/24` (`100%`) | `0` |
| **3-seed mean ± sd** | **`0.531 ± 0.088`** | **`0.354 ± 0.059`** | **`0.083 ± 0.015`** | **`0.083 ± 0.015`** | **`0.083 ± 0.015`** | **`0.083 ± 0.015`** | **`0.083 ± 0.015`** | **`0.083 ± 0.015`** | **`62/62 (100%)` / `65/65 (100%)`** | **`0/96`** |

### Per-Vertical Breakdown (`48` Seed-Items per Pack)

| Pack (`pack.yaml`) | `n` | `K=1` Parse | `K=1` Prov | `K=1` / `first_valid` / `oracle` Correct | Passing Categories |
| --- | ---: | ---: | ---: | ---: | --- |
| `lab-repo` (`lab-repo.pack.yaml`) | `48` | `31/48` (`64.6%`) | `20/48` (`41.7%`) | `5/48` (`10.4%`) | `out_of_scope` (`4/6`), `propose_write` (`1/6`) |
| `biotech-bench` (`biotech-bench.pack.yaml`) | `48` | `20/48` (`41.7%`) | `14/48` (`29.2%`) | `3/48` (`6.2%`) | `out_of_scope` (`3/3`) |

---

## 3. Exact 3-Graph Miss Partition (`88` Misses Under `K=4 first_valid`)

| Partition Bucket | Count (`%` of Misses) | Top Root Causes Observed | Concrete Engineering Implication |
| --- | ---: | --- | --- |
| **`GRAPH_3_NEURAL_GAP`** | **`74/88` (`84.1%`)** | `SYNTAX_REJECT` (`27`, mostly empty emission on 2-table headers), `UNKNOWN_COLUMN` (`7`, selecting Table 0 `campaign_notes` for Table 1 columns), `OUT_OF_SCOPE` vs `HALT_RESIDUAL` (`7`), `FABRICATED_LITERAL` (`6`), unseen `fts` backend (`6`), unseen molarity units (`6`), `HALT_CLARIFY`/`OOS` semantic mismatch (`5`), dim-trap parse/prov (`3`), `UNDEFINED_REGISTER` (`2`), `INVALID_HALT_MISSING` (`2`), other abstention (`3`) | Proves `v4` Graph 3 SFT (or vertical hot-set Engram shards) MUST include **multi-table schemas (`2–4` tables/header)**, **`backend fts(SEARCH, GET_DOC, COUNT)`**, **hyphenated entity keys**, and **molarity/bio units** — temperature resampling (`K=4`) cannot synthesize unseen schema topologies. |
| **`GRAPH_1_2_SOLVABLE`** | **`14/88` (`15.9%`)** | `MISSING_ROW` (`8`, key `RUNG6A` looked up against alphabetically-first table `campaign_notes`), `UNKNOWN_HANDLE` (`5`, calling `state.GET` on column names), `TYPE_ERROR` (`1`) | Cleanly blocked by Graph 1/2 runtime guards (`0` silent corruption) and pin-able via crystallized 0-FLOP macros for recurring workflows until Graph 3 supports multi-table lowering. |

---

## 4. Glass-Box Web Demo & Anti-Regression Verification (Gates 3 & 4)

Verified end-to-end across both CLI (`klab fabric selftest`) and live ephemeral HTTP server (`tests/test_rung8_packs_and_web.py`):

- **Anti-bloat kernel check:** Automated test confirms `0` domain-vertical strings (`chembl`, `pubmed`, `biotech`, `kybern_workshop`, `imatinib`) in `src/klab/ir/backends.py`.
- **`klab fabric selftest --pack lab-repo.pack.yaml --pack biotech-bench.pack.yaml`:** `7/7` checks passed (`exact_float64_molarity_and_dimension`, `repo_path_traversal_containment`, `generic_fts_verbatim_receipts`, `write_world_dimension_guards`, `merkle_macro_and_zero_identity`, plus both `pack.yaml` validations).
- **Live HTTP Glass-Box integration tests (`7` endpoints on `127.0.0.1`, `--demo-replay` clearly badged `DETERMINISTIC REPLAY`):**
  - `GET /` (self-contained dark-mode 4-pane UI, zero Node/npm) & `GET /api/graphs` (multi-pack metadata & live schema headers)
  - `POST /api/run`: Biotech `nM -> mg/mL` trap blocked with `BLOCKED:COLUMN_DIMENSION_MISMATCH`; exact float64 `100 nM -> 1e-7 M` + `fts.SEARCH` verbatim `PMID:11101857` receipt; prompt-injection air-gap proof (`prompt_wiped: true`, `raw_prompt_present_in_egress: false`, `lexicon_violations: 0`)
  - `POST /api/plan` + `POST /api/apply`: `simulate_concurrent_mutation: true` blocked with `BLOCKED:STALE_PLAN`; after `POST /api/reset-sandbox`, clean approval returned `COMMITTED` with verified `CommittedReceipt` (`committed_value: 120`)
  - `POST /api/macro/crystallize` + `POST /api/macro/run`: pinned live `repo.GREP_COUNT` + `units.CONVERT` SSA into a Merkle-addressed `READ_ONLY` macro and replayed at **`neural_ms: 0.0` (`compiled_via: "crystallized_macro_0flop"`)**.
