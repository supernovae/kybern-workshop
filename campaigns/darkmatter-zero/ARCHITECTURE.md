# DarkMatter Architecture

[Overview](README.md) · **Architecture** · [Evidence](EVIDENCE.md) · [Experiments](EXPERIMENTS.md) · [Open Questions](OPEN_QUESTIONS.md)

**DarkMatter** is a persona-free natural-language compiler over deterministic compute. Instead of packing world trivia, arithmetic, and a simulated assistant persona into one model, it splits language understanding, verification, state execution, and output rendering across a hard Rust compiler boundary (`crates/klab-ir`).

---

## 1. Three-Graph Separation

Every deployment separates static domain knowledge, executable capabilities, and neural weights into three independent layers declared in a `pack.yaml` manifest (`src/klab/ir/packs.py`):

| Graph | Owns | Lives In | Changes When |
| --- | --- | --- | --- |
| **Graph 1: Knowledge Graph** | Live tables, typed column units (`Quantity<Dimension, Unit>`), read/write flags (`[ro]` / `[rw]`), FTS5 text indexes, and sandboxed file roots | SQLite / FTS5 / local files declared in `pack.yaml` | Data updates, new tables or documents arrive |
| **Graph 2: Capability Graph** | Active finite primitives (`sqlite`, `fts`, `repo`, `units`, `sympy`, `state`), external `klab.backends` plugins, writable table policy, and `MacroStore` | `StepFabricRunner` + `BackendRegistry` + `pack.yaml` | Tools are added, revoked, or permissioned |
| **Graph 3: Neural Graph** | Upstream epistemic foraging (`PROBE`), language-to-SSA lowering (`[INGRESS]`), trace-to-prose rendering (`[EGRESS]`), and discriminative candidate verification (`Waymark`) | Locked checkpoints (`fg` forager + `dm` transducer + calibrated `wm` gate) | Models are upgraded, swapped, or recalibrated |

Adding a new domain requires a declarative `pack.yaml` and data files, with zero domain-specific Python in `model-lab/src/klab/ir/backends.py`.

---

## 2. End-to-End Execution Pipeline

```mermaid
flowchart LR
    IN["User Prompt + 200+ Table Catalog"] --> FG["Lobe 1: Forager (fg)<br/>35.01M active · PROBE(...)"]
    FG --> FR["ForagingRunner (Read-Only)<br/>INSPECT + 1-Hop FK Dim Unification"]
    FR -->|Missing Capability / Budget| HALT1["Early Exit (0 Lobe 2/3 FLOPs)<br/>PROVEN_ABSENT / HALT_BUDGET_EXHAUSTED"]
    FR -->|Grounded Mini-Schema| ING["Lobe 2: [INGRESS] Transducer (dm)<br/>108.58M active · Flat-SSA IR"]
    ING --> RUST["Rust klab-ir Static Checker<br/>Syntax + Bounded Literal Check (&lt;0.1 ms)"]
    RUST -->|Invalid| RETRY["Hard Reject / Resample<br/>(zero regex repair)"]
    RUST -->|Valid AST| WM["Lobe 3: Waymark Gate (wm)<br/>35.01M active · Calibrated T*"]
    WM -->|All K Vetoed| EXH["Fail-Closed Halt<br/>GATE_EXHAUSTED (0 exec)"]
    WM -->|Accept| EXEC["StepFabricRunner<br/>6 Primitives + klab.backends + MacroStore"]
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
| **Prompt-injection boundary** | Untrusted inputs, retrieved records, and tool specs share one context window. | Database rows stay out of `[INGRESS]`; before `[EGRESS]` runs, the raw prompt is dropped and the KV cache is cleared (`format_egress_input(trace)`). `[EGRESS]` has zero tool surface. |
| **Verification** | Generator self-critique or soft regex extraction over malformed tool JSON. | Hard Rust parser and literal checker (`<0.1 ms`), dimensional `Quantity<Dimension, Unit>` checks, and a separate calibrated `Waymark` gate reading only serialized IR. |

### Persona-Free Contract

The output lexicon filter removes simulated machine ego (first- and second-person assistant framing such as `"I think..."`, `"Sorry..."`, `"As an AI..."`, and ChatML assistant tags) while leaving user prompts and retrieved records about people untouched. Language operates as a terse command shell over compute.

---

## 3. Three-Lobe Composition & Compute Layout

All three lobes share a `4,096`-token ByteLevel BPE vocabulary with zero ChatML tokens and communicate strictly over serialized text—zero shared hidden states or generator logprobs cross lobe boundaries.

| Lobe | Architecture | Active Params | Sparse Lookup Params | Total Params | Active FLOPs / tok (Fwd / Train) |
| --- | --- | ---: | ---: | ---: | ---: |
| **Lobe 1: Forager (`fg`)** | `d=512, 12L` dense GQA (`max_seq_len: 1024`), single early block-2 Engram (`32K`–`131K` × `32` dim), zero PKM; emits `PROBE(...)` queries | `35.01M` | `20.98M` | `55.99M` | `70.03M` / `210.08M` |
| **Lobe 2: Transducer (`dm`)** | `d=768, 16L` dense GQA (`max_seq_len: 2048`), `SubspaceBus`, dual-depth `[2, 10]` Engram (`131K`/`524K` × `32` dim), `CPLMPointerHead` (`max_window=2048`), zero PKM | `108.58M` | `167.81M` | `276.39M` | `217.16M` / `651.47M` |
| **Lobe 3: Waymark Gate (`wm`)** | `d=512, 12L` dense GQA (`max_seq_len: 1024`), single early block-2 Engram (`32K`–`131K` × `32` dim), zero PKM, `waymark_gate_v1` 16-state joint head (`A..P`) | `35.01M` | `20.98M` | `55.99M` | `70.03M` / `210.08M` |

All three lobes warm-start from matched-shape lexical bases pretrained on `1.002B` persona-filtered zero-identity tokens (Wikipedia, math, technical documentation, and Python code). Because the boundary between lobes is plain serialized text (`PROBE(...)` -> `<|schema|>` -> flat-SSA IR), any lobe checkpoint swaps independently.

### Upstream Epistemic Foraging (`src/klab/ir/foraging.py`)

When a workspace exposes `200+` tables, `Lobe 1 (fg)` runs strictly upstream of executable SSA (`crates/klab-ir` and `StepFabricRunner` remain untouched). `fg` lowers the user prompt into a bounded read-only `PROBE(terms=[...], dims=[...], access=ro|rw|any, backends=[...])` query (`ForagingSyntaxReject` on malformed syntax). `ForagingRunner` checks declared capability headers, executes 1-hop foreign-key `INSPECT` expansion with physical-dimension unification (`[A] + [V] -> [W]`, `[W] + [s] -> [J]`), and emits one of three outcomes:
1. **`GROUNDED`:** passes the pruned mini-schema (`<= 3` tables) into `Lobe 2 (dm)` and `Lobe 3 (wm)`.
2. **`PROVEN_ABSENT`:** halts immediately (`0` Lobe 2/3 FLOPs) when the active capability registry lacks a required backend or writable target.
3. **`HALT_BUDGET_EXHAUSTED`:** halts immediately (`0` Lobe 2/3 FLOPs) when the bounded probe/inspect budget cannot ground required typed dimensions across the catalog.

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

### Live Schema & Capability Header Format

`TableSpec.header_line()` and `BackendRegistry.capability_lines()` emit explicit metadata with leading spaces before every copyable identifier:

```text
<|schema|>
table chembl_assays [ro] ( assay_id:TEXT, compound_name:TEXT, ic50_nm:REAL[nM], mw_da:REAL[Da] )
table private_assays [rw] ( assay_id:TEXT, compound_name:TEXT, limit_nm:REAL[nM] )
backend units(CONVERT)
backend sympy(SOLVE_LINEAR, SIMPLIFY, POLY_EVAL)
backend fts(SEARCH, GET_DOC, COUNT)
backend state(GET)
```

### ByteLevel `Ġ` Alignment Invariant

Under ByteLevel BPE, an identifier preceded by a space (`" ic50_nm"`) tokenizes with a `Ġ` prefix that differs from the same identifier glued to punctuation (`"r0.ic50_nm"`, `"table=chembl_assays"`). Every copyable slot in the canonical SSA format (`table= <t>`, `key_col= <k>`, `key_val=" <v>"`, `field= <c>`, `fields=[ <c> ]`, `r0. <c>`, `missing=[ <sym> ]`, `span=" <verbatim>"`, and `table <t> [ro|rw] ( <k>:TEXT, ... )`) includes a clean leading space so `CPLMPointerHead` copies arbitrary unseen identifiers directly by token ID. Both Rust and Python parsers accept compact and spaced forms identically and produce identical ASTs and content hashes (`lint_ir_bytelevel_alignment` enforces alignment at corpus build time).

---

## 5. Two-Layer Verification Airlock

### Layer 1: Rust Static Checker (`crates/klab-ir`, `<0.1 ms`)

Before any backend executes, `parse_ir` and `verify_static_provenance` enforce hard deterministic rules with zero fallback:
- **Syntax:** Exhaustive grammar; any malformed token raises `SyntaxReject`.
- **Bounded literal grounding:** Every numeric or non-span string literal must appear in `<|ingress|>` on ASCII identifier/word boundaries (blocking partial fragments like `"deg"` inside `"degC"`).
- **Schema & capability checks:** Every table, key column, selected field, backend name, and op name must exist in the live `<|schema|>` header.
- **Halt invariants:** `HALT_CLARIFY` non-key symbols must appear in `<|ingress|>` and cannot name an existing non-key schema column. `HALT_RESIDUAL` spans must be exact verbatim substrings of `<|ingress|>`.

### Layer 2: Calibrated Waymark Discriminative Gate (`waymark_gate_v1`)

Waymark reads `(schema, prompt, serialized_ir)` and outputs the 16-state joint distribution over 4 bits in one forward pass:
1. `provenance_ok` (literal/symbol grounding)
2. `sufficiency_ok` (all constraints and variables accounted for; no silent omissions or ignored-modifier halts)
3. `scope_ok` (request within declared capabilities)
4. `op_entailment_ok` (selected op, arguments, or OOS code matches prompt intent)

Production serving loads a checkpoint-bound `WaymarkCalibration` JSON sidecar (`checkpoint_sha256`, validation-fitted temperature `T*`, `veto_threshold`, `selection_policy`) and refuses mismatched checkpoints loudly. Under `--waymark-veto-then-joint`:
1. Filter statically valid candidates (`K=4`) to those with `p_structural = P(prov=1, suff=1, scope=1) >= threshold`.
2. If none pass, halt fail-closed with runner-owned **`GATE_EXHAUSTED`** (zero backend execution).
3. Among surviving candidates, select the highest 4-bit joint `p_accept = P(1, 1, 1, 1)`.

Optional `--detect-ambiguity` (`src/klab/ir/ambiguity.py`) runs exact IEEE-754 float64 read-only output comparison (`canonical_scalar_key`) and lockstep `O(K * len(ops))` typed AST diffing across surviving candidates, suppressing clarification when read-only results are identical (`EQUIVALENT`) or isolating the exact divergence axis (`COLUMN_DIVERGENCE`, `OP_DIVERGENCE`, `LITERAL_DIVERGENCE`, `BACKEND_DIVERGENCE`, `STRUCTURAL_DIVERGENCE`).

---

## 6. Deterministic Execution, Mutations, Crystallization & Cold-Resume

### Finite 6-Primitive Kernel & External Plugins

`StepFabricRunner` ships six domain-agnostic primitives—`sqlite`, `fts` (SQLite FTS5 `SEARCH`/`GET_DOC`/`COUNT`), `repo` (sandboxed file inspection with canonical `PATH_ESCAPE_DENIED` containment), `units` (exact IEEE-754 float64 physics + molarity/concentration/dose conversions with mechanical `COLUMN_DIMENSION_MISMATCH`), `sympy` (exact symbolic algebra), and `state` (`StateBackend` session handle reads)—plus dynamic entry-point discovery via `klab.backends` for external plugins.

### Exact Numeric Identity

Presentation rounding (`format_number()`, `.6f`) is restricted strictly to human-facing text. All computational equality checks, optimistic concurrency checks (`STALE_PLAN`), `VerifiedTrace.trace_hash`, `plan_hash`, `receipt_hash`, and `MacroStore` AST equivalence use exact `canonical_scalar_key` (`float.hex()` / exact `int`, normalizing `-0.0 -> 0.0`).

### Gated Mutation Lifecycle (`PROPOSE_WRITE -> PLAN_READY -> CommittedReceipt`)

1. **Pre-dispatch effect enforcement:** `MUTATING` ops are refused during `klab fabric run` (`MUTATING_OP_REQUIRES_PLAN`, zero plugin calls) and routed strictly through dry-run `propose()` during `klab fabric plan`. Read-only tables reject writes with `READ_ONLY_TABLE`.
2. **Target-identity binding:** `plan_hash` hashes the proposed diff, current target value, durable SQLite `world_identity` (resolved path, `(st_dev, st_ino)`, schema DDL), and canonicalized plugin `backend_params` + `target_identity()`. Retargeting `klab fabric apply --plan-hash <H>` to another database or environment fails closed with `WORLD_MISMATCH`.
3. **Canonical approval diffs & post-commit receipts:** Write-approval UIs render `PLAN_READY` diffs deterministically via `render_canonical_egress(plan_trace)`. Approving `apply_plan(approved=True)` validates optimistic concurrency (`STALE_PLAN` if the row drifted), commits atomically, and reads back an immutable `CommittedReceipt` (`receipt_hash`, `committed_value`, preserved `ColumnSpec.unit`).
4. **Air-gapped multi-turn state:** Downstream turns read committed handles via `StateBackend.from_committed` (preserving physical units across turns so cross-turn dimensional mismatches fail mechanically). Uncommitted drafts are rejected (`UNCOMMITTED_PLAN_STATE`) unless explicitly enabled for pre-commit revision.

### Zero-FLOP Macro Crystallization (`klab.ir.crystallize`)

Verified flat-SSA programs can be pinned as parameterized macros in `MacroStore`:
- Content-addressed with a **Merkle-DAG `macro_id`** incorporating sorted transitive child `(name, child_macro_id)` digests; pinned replay fails loudly with `MACRO_ID_MISMATCH` if any dependency drifts.
- Acyclic DAG verification and automatic `MUTATING` effect bubbling preserve `APPROVAL_REQUIRED`, `STALE_PLAN`, and `WORLD_MISMATCH` on every replay.
- Repeat execution bypasses both neural lobes completely (`0` neural FLOPs).

### Air-Gapped `[EGRESS]` & OS-Primitive Cold-Resume

Before `[EGRESS]` runs, the raw user prompt is discarded and the KV cache is wiped; `[EGRESS]` sees only `format_egress_input(trace: VerifiedTrace)`. Because all durable state lives in `FabricSession` (`pending_plans`, `CommittedReceipt` records, and `MacroStore`) on disk rather than a chat transcript, a live session can unload Lobe A completely, wipe KV caches, load a different neural lobe pair (Lobe B), and continue Turn 2+ seamlessly from the committed receipt (**Cold-Resume Brain Transplant**).

---

## 7. CLI & Glass-Box Serving Entry Points

- `klab fabric backends` — inspect built-in primitives and installed `klab.backends` plugins
- `klab fabric pack validate <pack.yaml>` — schema-validate a declarative 3-Graph pack
- `klab fabric selftest --pack <pack.yaml>` — run deterministic 7-check security, precision, and pack self-test
- `klab fabric run|plan|apply|explain|macro` — execute, stage dry-run mutations, apply by `--plan-hash`, inspect flattened macros
- `klab fabric serve --pack ...` — launch the zero-dependency 4-pane Glass-Box web UI (`LIVE NEURAL` or `--demo-replay`) showing live SSA compilation, Rust + Waymark airlock scores, `PLAN_READY` / `STALE_PLAN` approval flow, the `[EGRESS]` air-gap barrier, and 0-FLOP macro crystallization

See [Evidence](EVIDENCE.md) for current measured numbers, [Experiments](EXPERIMENTS.md) for the Rung 0–12 iteration record, and [Open Questions](OPEN_QUESTIONS.md) for active research frontiers.
