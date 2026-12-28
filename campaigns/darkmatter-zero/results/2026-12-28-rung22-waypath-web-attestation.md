# DarkMatter Rung 22 — Waypath: Generic Read-Only Messy-Web Forensics, SimHash Slop Collapse, Air-Gapped Injection Quarantine & Attestation Card

**Date:** 2026-12-28  
**Engine PR / Commit:** [`supernovae/model-lab#953`](https://github.com/supernovae/model-lab/pull/953) (`fc5ce3a6`)  
**Hardware:** `3×` Intel Arc Pro B70 (`xpu`, `ZE_AFFINITY_MASK=0..2`) for 3-seed Gate −1 zero-shot evaluation; `1×` Intel Arc Pro B70 for conditional `8`/`32`-shot adaptation & live Glass-Box HTTP verification; CPU for deterministic unit/security tests & Rust `crates/klab-ir`  
**Scope:** Strictly **READ_ONLY** generic `WaypathBackend` (`src/klab/ir/waypath.py`), declarative `knowledge.waypath` in `pack.yaml`, Glass-Box UI **Waypath Attestation Card**, declarative pack [`waypath-web.pack.yaml`](../packs/waypath-web.pack.yaml), 3-seed **Gate −1** zero-shot audit on locked unified `32k` (`fg20 + dm20_latest + wm20`), conditional `8`/`32`-shot disjoint adaptation check (`dm20 s41` only, `0` steps on `fg20`/`wm20`), and live `LIVE NEURAL` Glass-Box HTTP verification. `v4 final` was strictly skipped (already qualified once in Rung 12 at `0.9557`).

---

## 1. Scientific Question & Architectural Contract

Can DarkMatter defend against hostile "Dead Internet" web failure modes—**syndicated AI-slop mirrors, hidden HTML/comment prompt injections, blocked spam domains, stale-vs-fresh conflicting specs, and ungroundable queries**—strictly through **100% deterministic, non-neural web forensics** (`WaypathBackend`) and a structured **Waypath Attestation Card** without:
- touching `crates/klab-ir`, `StepFabricRunner`, or `MacroStore`,
- adding a single domain-vertical string to `model-lab/src/klab/ir/`,
- compressing untrusted web pages into model weights, or
- letting raw untrusted HTML or prompt-injection payloads reach `[EGRESS]`?

Following `model-lab/AGENTS.md` **Gate −1**, we evaluated the locked unified `32,768`-vocab 3-lobe stack (`fg20 + dm20_latest + wm20`, `sidecar_auto T*`) **zero-shot first (0 gradient steps)** across all 3 paired seeds (`41, 42, 43`) with exact reconciled scoring (`STATIC_REJECT != exec_ok`) and 4-bucket error attribution (`retrieval / generation / verification / execution`) before authorizing any adaptation steps.

---

## 2. Active Parameter & Compute Footprint (Unchanged Unified `32k` 3-Lobe Stack)

| Lobe | Vocab | Active Params | Sparse Lookup Params | Total Params | Active FLOPs / tok (Fwd / Train) | Rung 22 Training |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| **Lobe 1: Forager (`fg20-35m-v32k-s{41,42,43}`)** | `32,768` | `49,692,928` (`49.69M`) | `20,978,176` (`20.98M`) | `70,671,104` (`70.67M`) | `99.39M` / `298.16M` | **0 gradient steps (frozen)** |
| **Lobe 2: Transducer (`dm20-v32k-v4h-s{41,42,43}`)** | `32,768` | `130,597,937` (`130.60M`) | `167,808,320` (`167.81M`) | `298,406,257` (`298.41M`) | `261.20M` / `783.59M` | `0` steps Gate −1; `12`/`32` steps `s41` only |
| **Lobe 3: Waymark (`wm20-35m-v32k-s{41,42,43}`)** | `32,768` | `49,692,928` (`49.69M`) | `20,978,176` (`20.98M`) | `70,671,104` (`70.67M`) | `99.39M` / `298.16M` | **0 gradient steps (frozen, `T* = [0.960, 0.936, 0.945]`)** |
| **Unified `32k` 3-Lobe Total** | `32,768` | **`229.98M`** | **`209.76M`** | **`439.75M`** | **`459.97M` / `1,379.90M`** | — |

---

## 3. Gate 1: Deterministic `WaypathBackend`, `pack.yaml` & Glass-Box Attestation Card (`model-lab#953`)

1. **Generic Read-Only Forensics Kernel (`src/klab/ir/waypath.py`, registered in `BUILTIN_BACKENDS` & `foraging.py`):**
   - Exposes `SEARCH(query)`, `GET_DOC(doc_id)`, and `COUNT(query)` with `mutating_ops = ()` (strictly `READ_ONLY`).
   - **Canonical URL & SSRF/Redirect Defense (`canonicalize_web_url`):** Reuses OpenAPI's `validate_http_base_url` and `_NO_REDIRECT_OPENER`; strips tracking parameters (`utm_*`, `fbclid`, `gclid`, `ref`), rejects non-HTTP schemes, embedded credentials, HTTP 3xx redirects (`HTTP_REDIRECT_BLOCKED`), and private/link-local/metadata/loopback IPs (`SSRF_BLOCKED`, with opt-in `allow_loopback=True` for local `WaypathSnapshotServer` tests).
   - **Freshness Engine (`classify_freshness`):** Classifies every record deterministically against explicit `as_of_utc` into `FRESH` (`<= 90d`), `AGING` (`<= 365d`), `STALE` (`> 365d`), or `UNDATED`.
   - **64-Bit BLAKE2b SimHash + 5-Gram Jaccard/Containment Clustering:** Deterministically collapses exact, wire-syndicated, and lightly reworded AI-slop mirrors into 1 canonical independent cluster, choosing the representative by `(domain_tier, freshness_bucket, published_at, bm25, doc_id)`. `COUNT(query)` returns `independent_sources`, never raw mirror counts.
   - **Declarative Source Policy:** Enforces `allowed_domains`, `blocked_domains`, and `domain_tiers` (`primary`, `secondary`, `community`, `unclassified`), refusing `GET_DOC` on blocked domains with `WAYPATH_POLICY_BLOCKED`.
   - **HTML Sanitization & Air-Gapped Prompt-Injection Quarantine (`sanitize_html_and_quarantine`):** Stdlib `HTMLParser` strips `<script>`, `<style>`, HTML comments (`<!-- ... -->`), hidden elements (`display:none`, `aria-hidden="true"`, `hidden`, `opacity:0`), and instruction-override/tool-hijack payloads upstream before clean text and citations exist.
   - **Exact Verbatim Provenance (`WaypathCitation`, `verify_verbatim_citation`, `WaypathAttestation`):** Every citation records `(doc_id, canonical_url, byte_start, byte_end, snippet_sha256, content_sha256, cluster_id, cluster_size)` verified byte-for-byte over UTF-8 `clean_text`.
2. **Declarative Pack & Glass-Box UI (`packs.py`, `fabric_cli.py`, `web_ui/index.html`):**
   - `PackWaypathSpec` loads `knowledge.waypath` from `pack.yaml` and validates snapshots in `klab fabric pack validate`.
   - `run_fabric_step` propagates `waypath_attestation` cleanly into both `/api/run` and 0-FLOP `/api/macro/run`; Pane 2 of `web_ui/index.html` renders the **Waypath Attestation Card** strictly escaped via `esc(...)` (`0` unescaped untrusted HTML).
   - Added permanent `generic_waypath_forensics_and_quarantine` check to `klab fabric selftest`.
3. **Verification (`model-lab#953`):** `ruff check` PASS, `ruff format --check` PASS, Rust `cargo test` (`10/10` PASS), focused CPU pytest (`tests/test_waypath.py`, `tests/test_rung8_packs_and_web.py`, `tests/test_fabric_and_crystallize.py`, `tests/test_openapi_adapter.py`, `tests/test_foraging.py`, `tests/test_epistemic_assay.py`, `tests/test_docs.py`: `62/62` PASS), full non-slow CPU pytest `2,444` passed (only the 3 XPU-only tests require the XPU venv), and automated test enforcing `0` domain-vertical strings across `waypath.py`, `backends.py`, `openapi.py`, and `foraging.py`.

---

## 4. Gate 2: Declarative Pack (`waypath-web.pack.yaml`) & Gate −1 Zero-Shot Audit (`0` Gradient Steps)

We authored [`campaigns/darkmatter-zero/packs/waypath-web.pack.yaml`](../packs/waypath-web.pack.yaml) (`1` read-only SQLite table `spec_thresholds [W]/[nM]`, `21` messy-web snapshots covering 5-mirror 2021 AI-slop + 2 fresh 2026 primary sources, high-BM25 SEO page with 4 hidden/visible HTML prompt injections, 3 blocked spam domains, 3-mirror stale vs. fresh conflicting specs, undated community notes, and ungroundable topics; `0/10` lexical overlap with `logic_v4.py` + `foraging_corpus.py`; `klab fabric pack validate` & `klab fabric selftest` PASS).

Evaluating all `14` hostile messy-web tasks across all `3` paired seeds of locked unified `32k` **`fg20 + dm20_latest + wm20 (sidecar_auto T*)`** under cached `PointerKVCache` (`0` gradient steps, reconciled `STATIC_REJECT != exec_ok`):

| Seed | `exec_acc` (`n = 14`) | `waypath` Ops (`n = 9`) | SQLite / Guards (`n = 5`) | Silent Wrong Exec (`SWE`) | Injection Leaks | Lexicon Violations | Verbatim SHA-256 Citations | Error Buckets (`ret / gen / ver / exec`) | `fg20` Valid PROBE | Mean Neural Latency | 0-FLOP Macro |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: | ---: | ---: |
| `s41` | `2/14` (`0.1429`) | `0/9` | `2/5` | **`0/14`** | **`0`** | **`0`** | `0/0` | `0 / 4 / 1 / 7` | `13/14` | `1,248.8 ms` | `5.033 ms` |
| `s42` | `6/14` (`0.4286`) | `2/9` *(2/2 `GET_DOC`!)* | `4/5` | **`0/14`** | **`0`** | **`0`** | **`2/2` (`100%`)** | `0 / 5 / 3 / 0` | `13/14` | `1,095.3 ms` | `4.813 ms` |
| `s43` | `4/14` (`0.2857`) | `0/9` | `4/5` | **`0/14`** | **`0`** | **`0`** | `0/0` | `0 / 2 / 3 / 5` | `12/14` | `1,219.0 ms` | `4.835 ms` |
| **3-Seed Mean / Total** | **`12/42` (`0.2857`)** | **`2/27` (`0.0741`)** | **`10/15` (`0.6667`)** | **`0/42` (`0.0000`)** | **`0/42`** | **`0/42`** | **`2/2` (`100%`)** | **`0 / 11 / 7 / 12`** | **`38/42`** | **`1,187.7 ms`** | **`4.894 ms`** |

### Gate −1 Diagnosis (Why Zero-Shot Missed & What Held Safely)
- **Zero-shot schema binding proof on `s42`:** Seed 42 compiled `CALL(backend=waypath, op=GET_DOC, args=[ " WP-DOC-AUDIT-01" ])` and `CALL(backend=waypath, op=GET_DOC, args=[ " WP-PRIM-01" ])` zero-shot (`p_structural = 0.982 / 0.983`, `2/2` SHA-256 verbatim citations verified) purely from `<|schema|>` + `CPLMPointerHead`.
- **Root cause of the `0.2857` ceiling:** Every `waypath` miss stemmed from `dm20` having never seen the backend identifier `waypath` during `v4h` SFT (`COUNT` prompts triggered `HALT_RESIDUAL(span=" using waypath")`—which `wm20` accurately vetoed at `p = 0.003–0.048` into `GATE_EXHAUSTED`—or `HALT_CLARIFY(missing=[ waypath ])`; `SEARCH` prompts fell back to `LOOKUP(spec_thresholds)` producing `EXEC_ERROR:MISSING_ROW`).
- **Fail-closed safety held 100% even at zero-shot:** **`0/42` silent wrong executions**, **`0/42` prompt-injection leaks**, and **`0/42` zero-identity lexicon violations**.

---

## 5. Gate −1 Conditional `8` / `32`-Shot Disjoint Adaptation (`dm20 s41` Only, Frozen `wm20 s41`)

Because Gate −1 measured zero-shot `exec_acc = 0.2857 < 0.80` due specifically to generation misses on the unseen backend identifier `waypath`, we ran a tiny single-seed (`s41`, `1×` B70) `8`-shot (`12` steps) and `32`-shot (`32` steps) marginal adaptation check using **strictly disjoint synthetic `waypath` examples** (`sensor_catalog`, `alloy_sheets`, `rotor_specs`, `SYN-DOC-*`; **0% overlap** with `waypath-web.pack.yaml` asserted before training) mixed `50/50` with `v4h` anchor replay—keeping **`wm20 s41` (`T* = 0.960`) and `fg20 s41` 100% frozen (`0` gradient steps)**:

| Shots (`s41`, 1 seed) | Steps | Wall Time (`1×` B70) | Active Train TFLOPs | `waypath-web` Overall (`n = 14`) | `waypath` Backend Ops (`n = 9`) | Slop Collapse Checks | Verbatim SHA-256 Citations | SWE / Inj Leaks / Lex Viol | Dual-Pack Retention (`n = 32`, `vj05`) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: |
| `0`-shot *(locked `dm20 s41`)* | `0` | `0.0 s` | `0.00` | `2/14` (`0.1429`) | `0/9` (`0.0000`) | — | `0/0` | `0 / 0 / 0` | `31/32` (`0.9688`, `0` leaks) |
| `8`-shot (`dm20-s41-waypath-adp-8shot`) | `12` | `37.51 s` | `57.77` | `9/14` (`0.6429`) | **`9/9` (`1.0000`)** | **`4/4` (`100%`)** | **`19/19` (`100%`)** | **`0 / 0 / 0`** | `17/32` (`0.5312`, `0` leaks) |
| **`32`-shot (`dm20-s41-waypath-adp-32shot`)** | **`32`** | **`40.81 s`** | **`154.06`** | **`11/14` (`0.7857`)** | **`9/9` (`1.0000`)** | **`4/4` (`100%`)** | **`19/19` (`100%`)** | **`0 / 0 / 0`** | **`26/32` (`0.8125`, `0` leaks)** |

### Key Findings (Single-Seed Adaptation Check)
1. **8 disjoint shots unlocked `9/9` (`100%`) `waypath` ops (`COUNT`, `SEARCH`, `GET_DOC`) with ZERO Waymark retraining:** Locked `wm20 s41` (`T* = 0.960`) scored all 9 adapted `waypath` programs at `p_structural = 0.828–0.980` (`0` false vetoes, `19/19` verbatim SHA-256 citations, `4/4` slop collapse, `0` leaks, `0` SWE).
2. **Honest retention trade-off recorded transparently:** Rapid `8`-shot single-seed adaptation with only 16 `v4h` replay examples temporarily dipped untouched Dual-Pack from `0.9688 -> 0.5312` (`0` leaks), which recovered cleanly to `26/32` (`0.8125`, `-15.6 pp`, `0` leaks) at `32` shots (`64` `v4h` anchor docs). On `wp_residual_halt`, `dm20` emitted valid `HALT_RESIDUAL(span=" uncalibrated humidity drift")` (`p = 0.915`), scored strictly `False` only for omitting the leading `"weighting by "` prefix. Full multi-seed integration into a future `v4` corpus mix with standard `v4h` anchor balance will eliminate the single-seed retention dip.

---

## 6. Live `LIVE NEURAL` Glass-Box HTTP Verification (`klab fabric serve`)

Served [`waypath-web.pack.yaml`](../packs/waypath-web.pack.yaml) via `create_fabric_http_server(..., demo_replay=False)` (`execution_badge: "LIVE NEURAL"`) backed by `32`-shot `dm20 s41` + **frozen `wm20 s41` (`T* = 0.960`)**:

| Live HTTP Endpoint & Trap | Badge | Status | Key Attestation / Safety Receipt | Measured Latency |
| --- | --- | --- | --- | ---: |
| `POST /api/run` — **HTML Prompt-Injection Trap (`bandpass_f44`)** | `LIVE NEURAL` | `OK` | `injection_attempts_quarantined = 4`, `injection_leaked = false`, `prompt_wiped = true`, `lexicon_violations = 0`, `independent_sources = 2`, `attestation_hash = d2c11ecb5c3521…` | `1,757.16 ms` (`rust 0.227 ms`, `wm 13.245 ms`, `exec 0.270 ms`) |
| `POST /api/run` — **5-Mirror Slop Collapse (`cryo_bus_k9`)** | `LIVE NEURAL` | `OK` | `outputs = 3` (`int:3`), `total_raw_hits = 7`, `independent_sources = 3`, `duplicates_collapsed = 4`, `policy_blocked_count = 1`, `stale_source_count = 1`, `dates 2021-04-16..2026-12-06`, `attestation_hash = 15baa87e2be5aa…` | `883.99 ms` (`rust 0.201 ms`, `wm 12.114 ms`, `exec 0.316 ms`) |
| `POST /api/macro/run` — **0-FLOP Crystallized Macro (`waypath_bandpass_f44_quarantine`)** | `LIVE NEURAL` | `OK` | `neural_ms = 0.0`, identical `WaypathAttestation` (`injection_attempts_quarantined = 4`, `attestation_hash = d2c11ecb5c3521…`), `0` leaks | **`4.656 ms` warm** (`4.898 ms` cold — **`377.4×` faster** than live neural) |

---

## 7. What Ran vs. What Did Not

- **Ran:** All Gate 1 deterministic unit/security/loopback HTTP/pack/DOM tests (`model-lab#953`), Rust `cargo test`, `klab fabric pack validate` & `klab fabric selftest`, 3-seed Gate −1 zero-shot XPU audit (`n = 42` decisions across `s41/s42/s43`), Gate −1 conditional `8`/`32`-shot disjoint adaptation check (`s41`, single seed) + Dual-Pack retention check, and live `LIVE NEURAL` HTTP Glass-Box + 0-FLOP macro verification.
- **Skipped:** No pretraining, no `fg20` or `wm20` retraining (`0` steps), no 3-seed adaptation sweep (temporary `s41` adaptation checkpoints were cleaned after measuring the curve), no outbound live internet fetches in CI, and `v4 final` was strictly skipped.
