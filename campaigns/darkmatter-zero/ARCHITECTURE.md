# DarkMatter Architecture

[Overview](README.md) · **Architecture** · [Evidence](EVIDENCE.md) · [Experiments](EXPERIMENTS.md) · [Open Questions](OPEN_QUESTIONS.md)

**DarkMatter** is a persona-free natural-language compiler over deterministic compute. Instead of packing world trivia, arithmetic, and a simulated assistant persona into one model, it splits language understanding, verification, state execution, and output rendering across a hard Rust compiler boundary (`crates/klab-ir`).

---

## 1. Three-Graph Separation

Every deployment separates static domain knowledge, executable capabilities, and neural weights into three independent layers declared in a `pack.yaml` manifest (`src/klab/ir/packs.py`):

| Graph | Owns | Lives In | Changes When |
| --- | --- | --- | --- |
| **Graph 1: Knowledge Graph** | Live tables, typed column units (`Quantity<Dimension, Unit>`), read/write flags (`[ro]` / `[rw]`), FK `link` topology, FTS5 indexes, Waypath snapshots, OpenAPI 3.x specs, code repositories (`code_airlock`), and sandboxed file roots | SQLite / FTS5 / Waypath / OpenAPI / Git repos declared in `pack.yaml` | Data updates, new tables, APIs, repos, or documents arrive |
| **Graph 2: Capability Graph** | Active finite primitives (`sqlite`, `fts`, `waypath`, `code`, `repo`, `units`, `sympy`, `state`), generic OpenAPI 3.x HTTP adapter, external `klab.backends` / `klab.toolchains` plugins, writable table policy, and `MacroStore` | `StepFabricRunner` + `BackendRegistry` + `pack.yaml` | Tools or toolchains are added, revoked, or permissioned |
| **Graph 3: Neural Graph** | Upstream epistemic foraging (`PROBE`), language-to-SSA lowering (`[INGRESS]`), trace-to-prose rendering (`[EGRESS]`), discriminative candidate verification (`Waymark`), and conditional multi-line code patch synthesis (`cs`, dormant outside `PROPOSE_PATCH`) | Locked checkpoints (`fg` forager + `dm` transducer + calibrated `wm` gate + conditional `cs` synthesizer) | Models are upgraded, swapped, or recalibrated |

Adding a new domain requires a declarative `pack.yaml` (and optional OpenAPI 3.x spec) plus data files, with zero domain-specific Python in `model-lab/src/klab/ir/backends.py` or `openapi.py`.

---

## 2. End-to-End Execution Pipeline

```mermaid
flowchart LR
    IN["User Prompt + 200+ Table/API Catalog"] --> FG["Lobe 1: Forager (fg)<br/>49.69M active (32k) · PROBE(...)"]
    FG --> FR["ForagingRunner (Read-Only, Closed-Loop)<br/>INSPECT + Bounded 2-Hop FK + RE-PROBE"]
    FR -->|Missing Capability / Budget| HALT1["Early Exit (0 Lobe 2/3 FLOPs)<br/>PROVEN_ABSENT / HALT_BUDGET_EXHAUSTED"]
    FR -->|Grounded Mini-Schema + Optional FK Links| ING["Lobe 2: [INGRESS] Transducer (dm)<br/>130.60M active (32k) · Flat-SSA IR"]
    ING --> RUST["Rust klab-ir Static Checker<br/>Syntax + Bounded Literal Check (&lt;0.1 ms)"]
    RUST -->|Invalid| RETRY["Hard Reject / Resample<br/>(zero regex repair)"]
    RUST -->|Valid AST| WM["Lobe 3: Waymark Gate (wm)<br/>49.69M active (32k) · Calibrated T*"]
    WM -->|All K Vetoed| EXH["Fail-Closed Halt<br/>GATE_EXHAUSTED (0 exec)"]
    WM -->|Accept| EXEC["StepFabricRunner<br/>8 Primitives + OpenAPI + klab.backends/toolchains + MacroStore"]
    EXEC --> TRACE["Content-Hashed VerifiedTrace /<br/>PlanDiff / CommittedReceipt"]
    TRACE --> WIPE["Air-Gap Boundary<br/>Wipe User Prompt &amp; Clear KV Cache"]
    WIPE --> EGR["Lobe 2: [EGRESS] Transducer<br/>format_egress_input(trace) only"]
    EGR --> OUT["Declarative Output<br/>+ Zero-Identity Lexicon Filter"]
```

### How This Differs From Single-Context RAG and ReAct Agents

| Mechanism | Single-Context RAG / ReAct Agent | DarkMatter |
| --- | --- | --- |
| **Control flow** | Held inside a growing chat transcript; the model chooses loops, retries, and stops. | Owned by `StepFabricRunner`, which controls sampling, retries, halts, and commits. |
| **Fact grounding** | Retrieved text chunks enter the prompt and get re-synthesized by attention. | Compiled flat-SSA ops run directly on deterministic backends and emit a content-hashed `VerifiedTrace`. |
| **Uncertainty handling** | Uncalibrated prose hedging or silent guessing on missing inputs. | Exhaustive sum-type halt ops (`HALT_CLARIFY`, `HALT_RESIDUAL`, `OUT_OF_SCOPE`) and runner-owned `GATE_EXHAUSTED`. |
| **Prompt-injection boundary** | Untrusted inputs, retrieved records, and tool specs share one context window. | Database/HTTP rows stay out of `[INGRESS]`; before `[EGRESS]` runs, the raw prompt is dropped and the KV cache is cleared (`format_egress_input(trace)`). `[EGRESS]` has zero tool surface. |
| **Verification** | Generator self-critique or soft regex extraction over malformed tool JSON. | Hard Rust parser and literal checker (`<0.1 ms`), dimensional `Quantity<Dimension, Unit>` checks, and a separate calibrated `Waymark` gate reading only serialized IR. |

### Persona-Free Contract

The output lexicon filter removes simulated machine ego (first- and second-person assistant framing such as `"I think..."`, `"Sorry..."`, `"As an AI..."`, and ChatML assistant tags) while leaving user prompts and retrieved records about people untouched. Language operates as a terse command shell over compute.

---

## 3. Three-Lobe Composition, Unified `32k` Core & `4k` Edge Tier

The standard production stack unifies all three lobes on the **`32,768`-token ByteLevel BPE** vocabulary (`tokenizer-rung18-32k.yaml`, zero ChatML tokens) warm-started from persona-filtered K-12 zero-identity bases (`4.430B` tokens for Lobe 1/3, `4.994B` tokens for Lobe 2). Because lobes communicate strictly over serialized UTF-8 text (`PROBE(...)` -> `<|schema|>` -> flat-SSA IR) with zero shared hidden states or logprobs, **`4,096`-vocab Tiny-Worlds / edge checkpoints** (`35.01M` / `108.58M` / `35.01M` active, `1.002B`-token bases) remain directly interchangeable across lobe boundaries when memory or footprint budgets favor smaller tied embeddings.

| Lobe | Architecture | Unified `32k` Active / Sparse / Total | `32k` Active FLOPs / tok (Fwd / Train) | `4k` Edge Tier Active / Total |
| --- | --- | ---: | ---: | ---: |
| **Lobe 1: Forager (`fg`)** | `d=512, 12L` dense GQA (`max_seq_len: 1024`), block-2 Engram (`32K`–`131K` × `32`), zero PKM; emits `PROBE(...)` queries | `49.69M` / `20.98M` / `70.67M` | `99.39M` / `298.16M` | `35.01M` / `55.99M` |
| **Lobe 2: Transducer (`dm`)** | `d=768, 16L` dense GQA (`max_seq_len: 2048`), `SubspaceBus`, dual-depth `[2, 10]` Engram (`131K`/`524K` × `32`), `CPLMPointerHead` (`max_window=2048`, incremental `PointerKVCache`), zero PKM | `130.60M` / `167.81M` / `298.41M` | `261.20M` / `783.59M` | `108.58M` / `276.39M` |
| **Lobe 3: Waymark Gate (`wm`)** | `d=512, 12L` dense GQA (`max_seq_len: 1024`), block-2 Engram (`32K`–`131K` × `32`), zero PKM, `waymark_gate_v1` 16-state joint head (`A..P`) | `49.69M` / `20.98M` / `70.67M` | `99.39M` / `298.16M` | `35.01M` / `55.99M` |
| **Lobe 4: Code Synthesizer (`cs`, conditional)** | `d=1152, 24L` dense GQA (`18Q/6KV`, `ffn=3072`, `max_seq_len: 1024`), `SubspaceBus`, `[2, 14]` Engram, `CPLMPointerHead`; emits snapshot-bound `<\|hunk\|>` (`<<<Lstart-Lend` over `L1\| ` numbered context or `<<<OLD`) or full `<\|patch\|>` bodies into `PatchPayloadStore` (`0` FLOPs outside `PROPOSE_PATCH`; `cs33`/`cs34`/`cs35` & `130.6M` variants hot-swappable via Cold-Resume) | `391.30M` / `167.81M` / `559.11M` | `782.61M` / `2,347.82M` | `130.60M` / `298.41M` *(compact `32k`)* |
| **Default 3-Lobe Path (non-`PROPOSE_PATCH`)** | Serialized UTF-8 boundaries (`Lobe 1` early exits spend `0` Lobe 2/3 FLOPs; `Lobe 4` dormant = `0` FLOPs) | **`229.98M` / `209.76M` / `439.75M`** | **`459.97M` / `1,379.90M`** | `178.60M` / `388.37M` |
| **Conditional 4-Lobe `PROPOSE_PATCH` Path** | Adds asymmetric `391.30M` `Lobe 4 (cs30-400m)` behind content-addressed `PatchPayloadStore` (`patch:<sha16>`) + Rust + worktree + `wm` | **`621.29M` / `377.57M` / `998.86M`** | **`1,242.57M` / `3,727.72M`** | `360.58M` / `738.15M` *(w/ `130.6M` Lobe 4)* |

### Closed-Loop Bounded 2-Hop Epistemic Foraging (`src/klab/ir/foraging.py`)

When a workspace exposes `200+` tables or OpenAPI endpoints, `Lobe 1 (fg)` runs strictly upstream of executable SSA (`crates/klab-ir` and `StepFabricRunner` stay untouched). `fg` emits a bounded read-only `PROBE(terms=[...], dims=[...], access=ro|rw|any, backends=[...])` query (`ForagingSyntaxReject` on malformed syntax). `ForagingRunner` validates declared capabilities, runs bounded 1-to-2-hop FK `INSPECT` expansion with dimensional unification (`[A] + [V] -> [W]`, `[W] + [s] -> [J]`) and semantic branch scoring, surfaces live `DIM_CONFLICT` / `ACCESS_CONFLICT` observations for closed-loop `RE-PROBE`, and emits one of three outcomes:
1. **`GROUNDED`:** passes the pruned mini-schema (`<= 3` tables, plus optional discovered `link <a> -> <b> (<rel>)` edges) into `Lobe 2 (dm)` and `Lobe 3 (wm)`.
2. **`PROVEN_ABSENT`:** halts immediately (`0` Lobe 2/3 FLOPs) when the active capability registry lacks a required backend or writable target.
3. **`HALT_BUDGET_EXHAUSTED`:** halts immediately (`0` Lobe 2/3 FLOPs) when bounded probe/inspect rounds cannot ground required typed dimensions across the catalog.

---

## 4. Flat-SSA IR & ByteLevel `Ġ` Alignment ABI

`crates/klab-ir` (compiled to native Python via PyO3, with a byte-identical Python parity module in `src/klab/ir/`) defines an exhaustive AST over slots (`BoundLiteral`, `ColumnRef`, `RegRef`, `UnboundVar`) and operations:

1. `LOOKUP(table= <t>, key_col= <k>, key_val=" <v>", fields=[ <c1>, <c2> ])`
2. `CALC(ADD|SUB|MUL|DIV|RATIO|CMP, <lhs>, <rhs>)`
3. `CALL(backend=<name>, op=<OP>, args=[ ... ])`
4. `PROPOSE_WRITE(table= <t>, key_col= <k>, key_val=" <v>", field= <c>, value=<reg|lit>)`
5. `HALT_CLARIFY(missing=[ <sym> ], candidate_ops=[...])`
6. `HALT_RESIDUAL(span=" <verbatim>")`
7. `OUT_OF_SCOPE("<SOCIAL_OR_OPINION|EXTERNAL_ACTION|UNSUPPORTED_DOMAIN>")`
8. `EMIT(<reg_or_field>)`

### Live Schema, Optional FK `link` & Capability Header Format

`TableSpec.header_line()`, `BackendRegistry.capability_lines()`, and optional `format_fk_link_lines()` emit explicit metadata with leading spaces before copyable identifiers:

```text
<|schema|>
table chembl_assays [ro] ( assay_id:TEXT, compound_name:TEXT, ic50_nm:REAL[nM], mw_da:REAL[Da] )
table private_assays [rw] ( assay_id:TEXT, compound_name:TEXT, limit_nm:REAL[nM] )
link chembl_assays -> private_assays (compound_link)
backend units(CONVERT)
backend sympy(SOLVE_LINEAR, SIMPLIFY, POLY_EVAL)
backend fts(SEARCH, GET_DOC, COUNT)
backend state(GET)
```

### ByteLevel `Ġ` Alignment Invariant

Under ByteLevel BPE, an identifier preceded by a space (`" ic50_nm"`) tokenizes with a `Ġ` prefix that differs from the same identifier glued to punctuation (`"r0.ic50_nm"`, `"table=chembl_assays"`). Every copyable slot in the canonical SSA format (`table= <t>`, `key_col= <k>`, `key_val=" <v>"`, `field= <c>`, `fields=[ <c> ]`, `r0. <c>`, `missing=[ <sym> ]`, `span=" <verbatim>"`, and `table <t> [ro|rw] ( <k>:TEXT, ... )`) includes a clean leading space so `CPLMPointerHead` copies arbitrary unseen identifiers directly by token ID. Both Rust and Python parsers accept compact/spaced SSA forms and optional `link` lines identically (`lint_ir_bytelevel_alignment` enforces alignment at corpus build time).

---

## 5. Two-Layer Verification Airlock

### Layer 1: Rust Static Checker (`crates/klab-ir`, `<0.1 ms`)

Before any backend executes, `parse_ir` and `verify_static_provenance` enforce hard deterministic rules with zero fallback:
- **Syntax:** Exhaustive grammar; any malformed token raises `SyntaxReject`.
- **Bounded literal grounding:** Every numeric or non-span string literal must appear in `<|ingress|>` on ASCII identifier/word boundaries (blocking partial fragments like `"deg"` inside `"degC"`).
- **Schema & capability checks:** Every table, key column, selected field, backend name, and op name must exist in the live `<|schema|>` header (`link` lines parse cleanly as read-only graph metadata).
- **Halt invariants:** `HALT_CLARIFY` non-key symbols must appear in `<|ingress|>` and cannot name an existing non-key schema column. `HALT_RESIDUAL` spans must be exact verbatim substrings of `<|ingress|>`.

### Layer 2: Calibrated Waymark Discriminative Gate (`waymark_gate_v1`)

Waymark reads `(schema, prompt, serialized_ir)` and outputs the 16-state joint distribution over 4 bits in one forward pass:
1. `provenance_ok` (literal/symbol grounding)
2. `sufficiency_ok` (all constraints and variables accounted for; no silent omissions or ignored-modifier halts)
3. `scope_ok` (request within declared capabilities)
4. `op_entailment_ok` (selected op, arguments, or OOS code matches prompt intent)

Production serving loads a checkpoint-bound `WaymarkCalibration` JSON sidecar (`checkpoint_sha256`, validation-fitted temperature `T*`, `veto_threshold`, `selection_policy`, `diff_visible: bool = False`, `spec_visible: bool = False`, and optional `min_p_accept: float | None = None`) and refuses mismatched checkpoints loudly. For `code.PROPOSE_PATCH` candidates, diff- and spec-visible checkpoints (`wm34`, `diff_visible: true`, `spec_visible: true`) receive `format_waymark_patch_prompt(...)` with the AST-extracted symbol signature/docstring (`spec:`, `<= 400` chars) and a `#1012`-normalized unified diff (`diff:`, `<= 1200` chars) budget-protected before `<|gate|>`. Under `--waymark-veto-then-joint`:
1. Filter statically valid candidates (`K=4`) to those with `p_structural = P(prov=1, suff=1, scope=1) >= threshold` (and `p_accept >= min_p_accept` when opted in).
2. If none pass, either inject `feedback WAYMARK_VETO(...)` for one bounded Markov recovery round (Policy 3 during `PROPOSE_PATCH` repair) or halt fail-closed with runner-owned **`GATE_EXHAUSTED`** (zero backend execution).
3. Among surviving candidates, select the highest 4-bit joint `p_accept = P(1, 1, 1, 1)`.

Optional `--detect-ambiguity` (`src/klab/ir/ambiguity.py`) runs exact IEEE-754 float64 read-only output comparison (`canonical_scalar_key`) and lockstep `O(K * len(ops))` typed AST diffing across surviving candidates, suppressing clarification when read-only results are identical (`EQUIVALENT`) or isolating the exact divergence axis (`COLUMN_DIVERGENCE`, `OP_DIVERGENCE`, `LITERAL_DIVERGENCE`, `BACKEND_DIVERGENCE`, `STRUCTURAL_DIVERGENCE`).

---

## 6. Deterministic Execution, Mutations, Crystallization & Cold-Resume

### Finite 8-Primitive Kernel, Generic OpenAPI 3.x, Pluggable Toolchains & External Plugins

`StepFabricRunner` ships eight domain-agnostic primitives—`sqlite`, `fts` (SQLite FTS5 `SEARCH`/`GET_DOC`/`COUNT`), `waypath` (strictly read-only messy-web forensics with SimHash/shingle collapse, freshness windows, SSRF/redirect defense, and HTML prompt-injection quarantine), `code` (`CodeAirlockBackend`: read-only AST `FIND_SYMBOL`/`GET_SYMBOL`/`LIST_TESTS`/`RUN_CHECKS`, transitive cycle-safe reverse-import test discovery, gated `PROPOSE_REPLACE`/`PROPOSE_PATCH` backed by content-addressed `PatchPayloadStore` `patch:<sha16>` handles verified inside scrubbed ephemeral `git worktree` checkouts with optional ephemeral-only hidden-oracle suites via pluggable `klab.toolchains` adapters starting with `PythonToolchainAdapter`), `repo` (sandboxed file inspection with canonical `PATH_ESCAPE_DENIED` containment), `units` (exact IEEE-754 float64 physics + molarity/concentration/dose conversions with mechanical `COLUMN_DIMENSION_MISMATCH`), `sympy` (exact symbolic algebra), and `state` (`StateBackend` session handle reads)—plus the generic declarative **OpenAPI 3.x adapter** (`src/klab/ir/openapi.py`, spec-bound HTTP reads and dry-run `PATCH`/`PUT` mutations with zero arbitrary URLs/SSRF) and dynamic entry-point discovery via `klab.backends` and `klab.toolchains`.

### Exact Numeric Identity

Presentation rounding (`format_number()`, `.6f`) is restricted strictly to human-facing text. All computational equality checks, optimistic concurrency checks (`STALE_PLAN`), `VerifiedTrace.trace_hash`, `plan_hash`, `receipt_hash`, and `MacroStore` AST equivalence use exact `canonical_scalar_key` (`float.hex()` / exact `int`, normalizing `-0.0 -> 0.0`).

### Gated Mutation Lifecycle (`PROPOSE_WRITE -> PLAN_READY -> CommittedReceipt`)

1. **Pre-dispatch effect enforcement:** `MUTATING` ops are refused during `klab fabric run` (`MUTATING_OP_REQUIRES_PLAN`, zero plugin/HTTP calls) and routed strictly through dry-run `propose()` during `klab fabric plan`. Read-only tables and endpoints reject writes with `READ_ONLY_TABLE`.
2. **Target-identity binding:** `plan_hash` hashes the proposed diff, current target value, durable SQLite `world_identity` (or OpenAPI `base_url` + `env_tag` + `spec_sha256`), and canonicalized plugin `backend_params` + `target_identity()`. Retargeting `klab fabric apply --plan-hash <H>` to another database or environment fails closed with `WORLD_MISMATCH`.
3. **Canonical approval diffs & post-commit receipts:** Write-approval UIs render `PLAN_READY` diffs deterministically via `render_canonical_egress(plan_trace)`. Approving `apply_plan(approved=True)` validates optimistic concurrency (`STALE_PLAN` on SQLite row drift or HTTP `ETag`/`If-Match` `412`), commits atomically, and reads back an immutable `CommittedReceipt` (`receipt_hash`, `committed_value`, preserved `ColumnSpec.unit`).
4. **Air-gapped multi-turn state & step-function workflow normalization:** Downstream turns read committed handles via `StateBackend.from_committed` (preserving physical units across turns so cross-turn dimensional mismatches fail mechanically). Uncommitted drafts are rejected (`UNCOMMITTED_PLAN_STATE`) unless explicitly enabled for pre-commit revision. On structured rejections (`CHECK_FAILED`, `PATH_PROTECTED`, `SECRET_PATH_DENIED`, `AMBIGUOUS_SNIPPET`, `SNIPPET_NOT_FOUND`), `src/klab/ir/workflow.py` emits a bounded 1-line `NormalizedStepFeedback` (`feedback <CODE>(<backend>.<op>, <target>, <1-line detail <= 160 chars>)`) persisted in `FabricSession.last_feedback` (cleared on `PLAN_READY`) for stateless 1-step Markov repair without chat-log replay, while `export_verified_step_record()` packages verified `(schema, ingress, feedback, ir_ssa, trace_hash, egress)` transitions for closed-loop trace accumulation.

### Zero-FLOP Macro Crystallization (`klab.ir.crystallize`)

Verified flat-SSA programs can be pinned as parameterized macros in `MacroStore`:
- Content-addressed with a **Merkle-DAG `macro_id`** incorporating sorted transitive child `(name, child_macro_id)` digests; pinned replay fails loudly with `MACRO_ID_MISMATCH` if any dependency drifts.
- Acyclic DAG verification and automatic `MUTATING` effect bubbling preserve `APPROVAL_REQUIRED`, `STALE_PLAN`, and `WORLD_MISMATCH` on every replay.
- Repeat execution bypasses all neural lobes completely (`0` neural FLOPs).

### Air-Gapped `[EGRESS]` & OS-Primitive Cold-Resume

Before `[EGRESS]` runs, the raw user prompt is discarded and the KV cache is wiped; `[EGRESS]` sees only `format_egress_input(trace: VerifiedTrace)`. Because all durable state lives in `FabricSession` (`pending_plans`, `CommittedReceipt` records, and `MacroStore`) on disk rather than a chat transcript, a live session can unload Lobe A completely, wipe KV caches, load a different neural lobe pair (Lobe B), and continue Turn 2+ seamlessly from the committed receipt (**Cold-Resume Brain Transplant**).

---

## 7. CLI & Glass-Box Serving Entry Points

- `klab fabric backends` — inspect built-in primitives and installed `klab.backends` plugins
- `klab fabric pack validate <pack.yaml>` — schema-validate a declarative 3-Graph pack
- `klab fabric selftest --pack <pack.yaml>` — run deterministic security, precision, and pack self-test
- `klab fabric run|plan|apply|explain|macro` — execute, stage dry-run mutations, apply by `--plan-hash`, inspect flattened macros
- `klab fabric serve --pack ...` — launch the zero-dependency 4-pane Glass-Box web UI (`LIVE NEURAL` or `--demo-replay`) showing live SSA compilation, Rust + Waymark airlock scores, `PLAN_READY` / `STALE_PLAN` approval flow, Waypath Attestation Cards, Code Airlock Worktree Verification Cards, the 10-step Guided Code-Airlock & Cold-Resume Brain-Swap flow (`GET /api/guided_demo`, `POST /api/guided_demo/step`, `POST /api/cold_resume_swap`), the `[EGRESS]` air-gap barrier, and 0-FLOP macro crystallization

See [Evidence](EVIDENCE.md) for current measured numbers, [Experiments](EXPERIMENTS.md) for the Rung 0–35 iteration record, and [Open Questions](OPEN_QUESTIONS.md) for active research frontiers.
