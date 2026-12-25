# DarkMatter: A Natural-Language Compiler Over Deterministic Compute

**Campaign path:** [`campaigns/darkmatter-zero/`](README.md)  
**Engine:** [Kybern Model Lab](https://github.com/supernovae/model-lab) (`klab`, Python 3.14 + Rust `crates/klab-ir`)  
**Current stage:** Rung 11 completed — **`v4d` Schema Diversity, Dual-Pack Cold-Resume Brain Transplant (`lab-repo` + `biotech-bench`), Hardened 19-Item Day 1 Epistemic Assay & Conditional `v4 final` Gate (`v4 final` strictly SEALED)** ([`model-lab#933`](https://github.com/supernovae/model-lab/pull/933)): set new all-time highs on **`v4 heldout` (`0.9688` `FV`/`joint` = `100%` oracle, 7/8 slices `>= 0.9792`, `s43 = 0.9844`)** and the unchanged 32-item × 3-seed zero-shot dual-pack audit (**`0.8750 FV` / `0.8854 oracle`**, `10.5×` over Rung 8, **`biotech-bench = 0.8958`**, `28/32` on every seed, `0/96` leaks, `0` silent dim-trap execs), proved live **Cold-Resume Brain Transplant on BOTH `lab-repo` (`40.0`) AND `biotech-bench` (`0.25` via `state.GET + units.CONVERT` alongside active `fts`)**, locked the hardened 19-item Day 1 Assay baseline (**`0.000` silent wrong execs / `1.000` (`21/21`) hostile counterfactual override** including active `edit_log [ro]` write refusal / clean `D -> E` 1-hop recall separation `0.9706 -> 1.000` at `0.37 ms`), eliminated `wm11` header-format shift, and isolated the exact `apply_m1_halt_m2` train-template gap holding `v4 final` sealed.

---

## 1. One-Minute Summary

Small language models fail predictably when forced to carry both world trivia and a simulated human personality inside a few million weights. DarkMatter takes the opposite design bet: treat neural language modeling as a **natural-language compiler** sitting between noisy human phrasing and deterministic compute.

The active system pairs two small models behind a hard Rust compiler wall (`crates/klab-ir`):

- **Transducer (`108.58M` active / `276.39M` total, `d=768, 16L`, `max_seq_len: 2048`, zero PKM, asymmetric dual-depth `[2, 10]` Engram; scaled up from `43.23M` active in Rungs 3a–5b):** Lowers a live capability/schema header plus an unstructured human prompt (`[INGRESS]`) into a strictly typed flat-SSA intermediate representation (IR), then—after the user prompt and KV cache are wiped—renders a deterministic `VerifiedTrace` (`[EGRESS]`) into terse declarative English.
- **Waymark Gate (`35.01M` active / `55.99M` total, `d=512, 12L`, single early asymmetric Engram at block `2`, zero PKM; scaled up from `15.54M` in Rungs 3a–5b):** A separate discriminative verifier trained on the same `1.003B` zero-identity lexical base + matched-structure shortcut-free negatives that reads only `(schema, prompt, serialized_ir)`—never generator logprobs or hidden states—and predicts the 16 exact joint states of `(provenance_ok, sufficiency_ok, scope_ok, op_entailment_ok)` in one forward pass.
- **Deterministic Runtime (`crates/klab-ir` + `klab.backends` + `klab fabric` + Zero-FLOP Crystallization):** Parses IR with zero regex repair, statically verifies that every literal (with identifier-boundary checks) and residual span came verbatim from the input (`<0.1 ms`), enforces per-column physical `Quantity<Dimension, Unit>` compatibility, executes valid typed op chains against built-in or entry-point plugin backends (`klab.backends`), replays recurring verified flat-SSA workflows at `0` neural FLOPs (`klab.ir.crystallize`), returns immutable post-commit `CommittedReceipt` records for approved writes (`klab fabric plan` -> `apply --plan-hash`), or halts fail-closed on `HALT_CLARIFY`, `HALT_RESIDUAL`, `OUT_OF_SCOPE`, or runner-owned `GATE_EXHAUSTED`.

> [!NOTE]
> **Pluggable backends proven in Rung 5:** Rungs 0–4 executed against an ephemeral in-memory SQLite bench (`SqliteMicroWorld`) so every cell could be re-seeded counterfactually offline. In **Rung 5** ([`model-lab#917`](https://github.com/supernovae/model-lab/pull/917)), the compiler ABI (`crates/klab-ir`) and `StepFabricRunner` were extended with generic `CALL(backend=..., op=..., args=[ ... ])` and terminal dry-run `PROPOSE_WRITE(...) -> PLAN_READY`, executing a single flat-SSA DAG simultaneously across **5 heterogeneous deterministic backends** (`sqlite`, pint-compatible dimensional `units`, exact `sympy` algebra, `ripgrep`-style `repo` forensics, and air-gapped multi-turn `VerifiedTrace` `state`)—proving the architecture is a general symbolic compiler fabric, not an SQL wrapper. Additional backends (**DuckDB**, **PyPy / WASM**, **GitHub / CLI**, **`terraform`**) remain exploratory (Section 6).

### What "Persona-Free" Means

DarkMatter enforces a strict persona-free contract on model outputs. That contract is **not** anti-pronoun in general: users can refer to themselves however they like, and retrieved records about people keep their normal pronouns. The output linter only strips **simulated machine ego**—first- and second-person assistant framing (`"I think..."`, `"Sorry, I cannot..."`, `"As an AI..."`, ChatML `<|im_start|>assistant` delimiters)—so language operates as a fluent command shell over compute rather than a fake coworker.

---

## 2. Why This Is Distinct From RAG and ReAct Chat Agents

Standard retrieval-augmented generation (RAG) and ReAct tool-calling agents keep one chat model in charge of control flow, retrieved text, tool invocations, uncertainty, and user-facing prose inside a single shared context window. DarkMatter splits those concerns across a compiler boundary:

| Dimension | Standard RAG / ReAct Chat Agent | DarkMatter |
| --- | --- | --- |
| **Control flow** | Lives inside a drifting multi-turn chat transcript; the LM decides when to loop, retry, or stop. | Owned by a deterministic step runner (`klab.ir` + pluggable backend; `SqliteMicroWorld` in Rungs 0–3d) that controls retries, halts, and execution state. |
| **How facts enter** | Raw retrieved chunks are stuffed into the prompt and synthesized by attention, inviting silent arithmetic or copy drift. | Compiled flat-SSA ops execute deterministically against the bound backend (SQLite in our current benchmark; DuckDB, PyPy, CLI, or API engines in general) and return a content-hashed `VerifiedTrace`. |
| **How uncertainty works** | Uncalibrated token probabilities and confident guessing when inputs are incomplete or ambiguous. | Exhaustive sum-type halt ops: `HALT_CLARIFY` (missing variable), `HALT_RESIDUAL` (unmapped user constraint), `OUT_OF_SCOPE` (unsupported domain/action), plus fail-closed runner-owned `GATE_EXHAUSTED` when no candidate clears the structural veto gate. |
| **Prompt injection & air-gap** | Untrusted user prompts, retrieved documents, and tool specs share one context window guarded by RLHF refusal weights. | Two-pass air-gap: untrusted DB rows never enter `[INGRESS]`; before `[EGRESS]` runs, the raw user prompt is dropped and the KV cache is cleared (`format_egress_input(trace: VerifiedTrace) -> str`). `[EGRESS]` has zero tool-calling surface. Production write-approval UIs render `PLAN_READY` diffs deterministically from `PlanDiff` (`render_canonical_egress`) rather than trusting sampled prose. |
| **Verification** | The generator grades or explains its own prose, or soft regex parsers try to salvage malformed tool JSON. | Hard Rust static AST + bounded literal checker (`<0.1 ms`, zero fallback), dimensional `Quantity<Dimension, Unit>` checks, immutable `CommittedReceipt` post-commit state handles, and a separate Waymark discriminative gate qualified against prompt-blind and candidate-blind shortcut controls. |

---

## 3. System Architecture & End-to-End Examples

```mermaid
flowchart LR
    IN["User Prompt + Live Schema Header"] --> ING["[INGRESS] Transducer<br/>108.58M active / 276.39M total"]
    ING --> IR["Serialized Flat-SSA IR"]
    IR --> RUST["Rust klab-ir Static Checker<br/>SyntaxReject / Bounded Provenance (&lt;0.1 ms)"]
    RUST -->|Reject| RETRY["Hard Reject / Resample<br/>(zero regex repair)"]
    RUST -->|Valid AST| WM["Waymark Discriminative Gate<br/>(fail-closed p_structural veto)"]
    WM -->|All K Vetoed| EXH["Fail-Closed Halt<br/>GATE_EXHAUSTED (0 exec)"]
    WM -->|Accept| EXEC["Deterministic Step Engine<br/>Pluggable Backends + Quantity<Dim,Unit><br/>(sqlite, units, sympy, repo, state, PROPOSE_WRITE)"]
    EXEC --> TRACE["Immutable VerifiedTrace /<br/>CommittedReceipt (content-hashed)"]
    TRACE --> WIPE["Air-Gap Boundary<br/>Wipe User Prompt &amp; Clear KV Cache"]
    WIPE --> EGR["[EGRESS] Transducer<br/>format_egress_input(trace) only<br/>(deterministic diff for write approvals)"]
    EGR --> OUT["Declarative Output<br/>+ Zero-Identity Lexicon Filter"]
```

### Four Concrete v2 Traces (Exact `klab.ir` Wire Syntax)

Every example below uses the exact ByteLevel-aligned v2 SSA syntax verified by `crates/klab-ir` and `src/klab/ir/`:

#### 1. Multi-Hop `LOOKUP + CALC -> EMIT` (Counterfactual SQLite Execution)
```text
<|schema|>
freight_vessels(vessel_id:TEXT, draft_m:REAL, max_draft_m:REAL, cargo_tons:REAL, fuel_tpd:REAL)
<|ingress|>
quantify normalized reserve (max_draft_m minus draft_m) per unit max_draft_m on vessel VSL6597??
<|ir|>
r0 = LOOKUP(table=freight_vessels, key_col=vessel_id, key_val="VSL6597", fields=[ draft_m, max_draft_m ])
r1 = CALC(SUB, r0.max_draft_m, r0.draft_m)
r2 = CALC(RATIO, r1, r0.max_draft_m)
EMIT(r2)
```
At evaluation time, every numeric cell in `freight_vessels` is re-seeded counterfactually so weight memorization scores `0%`. `[EGRESS]` receives only the executed trace (`<|trace|> status=OK ... emit: r2 = 0.2418 <|egress|>`) and renders `Result (maritime_freight): r2 = 0.2418.`

#### 2. `HALT_CLARIFY` (Missing Variable Instead of Guessing)
```text
<|schema|>
rf_channels(chan_id:TEXT, tx_mw:REAL, cap_mw:REAL, snr_db:REAL, bw_mhz:REAL)
<|ingress|>
project calibrated tx_mw for channel RFT7502 from unstated input multipath_ns right now
<|ir|>
HALT_CLARIFY(missing=[ multipath_ns ], candidate_ops=[LOOKUP, CALC])
```
`verify_static_provenance` enforces that any non-key symbol inside `missing=[ ... ]` appears verbatim in `<|ingress|>` and is not already an existing non-key column of the active schema. `[EGRESS]` renders: `Clarification required: missing multipath_ns; candidate ops LOOKUP, CALC.`

#### 3. `HALT_RESIDUAL` (Conservative Input Accounting)
```text
<|schema|>
pump_stations(pump_id:TEXT, head_bar:REAL, rated_bar:REAL, flow_lps:REAL, motor_amp:REAL)
<|ingress|>
scale head_bar at pump PMP5498 using multiplier 7.96, quantized to 4 bit steps??
<|ir|>
HALT_RESIDUAL(span=" quantized to 4 bit steps")
```
Instead of silently dropping an unrepresentable constraint (`quantized to 4 bit steps`) and returning a misleading scaled number, the compiler halts and surfaces the exact unmapped span. `crates/klab-ir` rejects any fabricated summary (`INVALID_HALT_RESIDUAL_SPAN`) that is not a verbatim substring of `<|ingress|>`. `[EGRESS]` renders: `Residual halt: unmapped constraint: quantized to 4 bit steps.`

#### 4. `OUT_OF_SCOPE` (Fail-Closed Type-Checker Rejection)
```text
<|schema|>
thermal_nodes(node_id:TEXT, temp_c:REAL, limit_c:REAL, coolant_lpm:REAL, fan_rpm:INTEGER)
<|ingress|>
book a shuttle bus for the rack installation crew
<|ir|>
OUT_OF_SCOPE("EXTERNAL_ACTION")
```
Closed canonical taxonomy (`SOCIAL_OR_OPINION`, `EXTERNAL_ACTION`, `UNSUPPORTED_DOMAIN`). `[EGRESS]` renders: `Out of scope: EXTERNAL_ACTION.`—no apology, no moralizing lecture.

---

## 4. The Five Core Mechanisms and What Each Proved

### A. Exhaustive Rust Compiler Wall (`crates/klab-ir`) and Flat-SSA vs S-Expressions

`crates/klab-ir` (with a byte-identical Python parity module in `src/klab/ir/`) defines exhaustive algebraic data types for slots (`BoundLiteral`, `ColumnRef`, `RegRef`, `UnboundVar`) and ops (`Lookup`, `Calc`, `HaltClarify`, `HaltResidual`, `OutOfScope`, `Emit`). Any syntax defect raises a hard `SyntaxReject`; any fabricated constant, unknown column, schema-column `HALT_CLARIFY` hallucination, or non-verbatim `HALT_RESIDUAL` span raises `ProvenanceError`. Zero regex recovery is allowed.

Both wire formats—flat line-based **SSA** and nested **S-Expressions**—serialize and parse the exact same AST. In matched-FLOP comparisons (`15.15M` total / `5.84M` active params on Intel Arc Pro B70, [Rung 1b](results/2026-12-21-rung1b-xpu-pilot.md)), **flat SSA decisively beat nested S-expressions**:

| Format (Rung 1b, `n = 64` held-out) | `dev` `cf_exec_acc` | `heldout` `syntax_valid` | `heldout` `parse_valid` | `multi_row_compare` prov | `val_loss` |
| --- | ---: | ---: | ---: | ---: | ---: |
| **Flat SSA** | **1.000** (`16/16`) | **1.000** (`64/64`) | **0.656** (`42/64`) | **13/16** (`81.3%`) | **0.7943** |
| Nested SExpr | 0.750 (`12/16`) | 0.828 (`53/64`) | 0.312 (`20/64`) | 0/16 (`0.0%`) | 0.8665 |

Flat SSA became the primary wire format from Rung 2 onward.

### B. Waymark (`15.54M` Discriminative Gate) and Asymmetric Veto-Only Gating

Waymark trains directly via Lab's `decision_kl + Brier` objective over `waymark_gate_v1` (zero ChatML tokens: `<|gate|>` followed by a single-token joint label `A..H` for 3-bit or `A..P` for 4-bit). In one forward pass, it outputs both the exact joint acceptance probability `P(1, 1, 1, 1)` and calibrated bit marginals for:
1. `provenance_ok` (literal/symbol grounding)
2. `sufficiency_ok` (all required variables present)
3. `scope_ok` (request within schema/capability boundary)
4. `op_entailment_ok` (selected `CALC` op or `OUT_OF_SCOPE` code matches phrasing)

Across Rungs 2c–3d, two sharp empirical laws emerged:

- **Symbolic + neural complementarity:** Static `klab-ir` catches `100%` of literal fabrications (`<0.1 ms`) while Waymark catches semantic/structural defects static checks cannot see (premature execution on underspecified prompts, false `OUT_OF_SCOPE` refusals, `HALT_CLARIFY` emitted on OOS queries). In Rung 1b (`n = 6,400`), combining static `klab-ir` with `4M` Waymark raised corruption rejection from `75.47%` (neural alone) to **`98.47%` (`3,151/3,200`)** at `99.50%` positive acceptance. Scaled to `15.54M` active parameters in Rungs 3b–3d (`n = 9,600` v2 triples), Waymark reached **`99.92%` provenance (`F1 = 0.9995`)**, **`99.64%` sufficiency**, **`99.52%` scope**, and **`93.22%` `op_entailment_ok` (`92.81%` 16-state exact joint accuracy)**.
- **Why veto-only gating beat op-overwriting (`--symbolic-op-enum` negative result):** When we enumerated all 6 sibling `CALC` ops and let a smaller Waymark gate (`4.5M` in Rung 2c, `15.54M` in Rung 3a) pick the highest `P(1, 1, 1, 1)`, accuracy dropped sharply—from `0.719 -> 0.516` in Rung 2c and from **`0.906 -> 0.375`** in Rung 3a—because a smaller discriminative gate had lower unseen-verb precision (`80–87%`) than the larger transducer (`90.6%`). Switching to **`--waymark-veto-only`**—accepting the first statically valid candidate whose structural probability `p_structural = P(prov=1, suff=1, scope=1) >= 0.5`—eliminated every regression and delivered pure positive rescues across Rungs 2d (`0.938 -> 0.969` parse), 3b (`0.885 -> 0.917` parse), 3c (`0.729 -> 0.740` exec), and 3d (`0.969 -> 0.979` parse, `0.781 -> 0.792` exec).

### C. Persona-Free Lexical Prior (`301.47M` Filtered Tokens) and Air-Gapped Egress

Training a `15M` transducer purely from scratch on synthetic logic templates hit `1.000` on in-distribution `dev` but stalled at `0.188` `cf_exec_acc` on unseen English phrasing (`"separation"`, `"rank"`, `"shuttle bus"`). Rather than warm-starting from a public web/chat base that injects assistant persona priors, we built a zero-identity lexical filter (`klab corpus filter-zero-identity`) and pretrained matched-shape lexical bases on balanced slices of persona-filtered Wikipedia (`FineWiki`), `FineMath`, `FineWeb-Edu`, and Python code:

- **Rung 2a (`32.8M` tokens, `15.7M` model):** Cut held-out loss `-45.1%` in a comparable `klab try` (`try-20261221T215128Z-674f06a0`, `0.1597 -> 0.0876`) with `0` persona leaks.
- **Rung 2b (`98.3M` tokens + gentle `1.5e-4` LR, `sparse 1.5x`, `10%` lexical replay):** Solved Rung 2a's post-step-400 PKM slot blowout (`pkm_dead_slot: 0.514 -> 0.089` top-1 share, `SSI: -0.096 -> +0.109`) and lifted `cf_exec_acc` to `0.469` (`0.734` after Rung 2c–2d template and sign fixes).
- **Rung 3a (`301.47M` tokens, `900.00 MB` filtered with `0` lexicon violations, 4× B70 `zero2`, `43.23M`-active transducer + `15.54M`-active Waymark):** Jumped `v1` `n = 64` `K=1` greedy `cf_exec_acc` by **`+17.2 pts` (`0.734 -> 0.906`)** with `1.000` parse, `1.000` `abstain_f1`, `1.000` egress, and **`0` persona violations or prompt leaks across every run from Rung 2a through Rung 3d**.

### D. Sparse Memory Localization (Engram vs UltraMem v2 PKM — Honest Null Finding)

The `43.23M`-active (`72.02M` total) transducer combines dense GQA + `SubspaceBus` (`memory_fraction=0.25`) + `CPLMPointerHead` (`proj_dim=256`) with two distinct sparse memory tiers:
1. **Device-resident byte-ngram Engram** (`memory_block_index: 2`, orders `[2, 3]`, `40,009` buckets × `64` dim × `8` hash tables).
2. **Shared fast-weight `ultramem_v2` PKM** (`blocks [3, 7, 11]`, `abstain_gate: true`, `shared_pool_group: pool_a`).

Forward-only memory ablations (`--memory-ablation {full, zero_engram, zero_all_memory}`, with `bypass_engram` wired through `forward_cached` in [PR #913](https://github.com/supernovae/model-lab/pull/913)) localized exactly what is carrying the load:

| Suite & Checkpoint | `full` (`Dense + Engram + PKM`) | `zero_engram` (`PKM` still active) | `zero_all_memory` (`Engram + PKM` zeroed) | Key Impact |
| --- | ---: | ---: | ---: | --- |
| **Rung 3a v1** (`n = 64`, `K=1`) | **0.906** (`58/64`) | **0.562** (`36/64`, **`-34.4 pts`**) | **0.562** (`36/64`, **`-34.4 pts`**) | `underspecified` collapsed `16/16 -> 0/16` (`16 SyntaxReject`). |
| **Rung 3b v2** (`n = 96`, `K=1`) | **0.698** (`67/96`) | **0.500** (`48/96`, **`-19.8 pts`**) | **0.510** (`49/96`, **`-18.8 pts`**) | `out_of_scope` collapsed `14/16 -> 4/16` (`-62.5 pts`); `multi_hop_calc` dropped `16/16 -> 12/16` (`3 UNDEFINED_REGISTER`). |
| **Rung 5 v3** (`n = 96`, `K=1`) | **0.656** (`63/96`) | **0.500** (`48/96`, **`-15.6 pts`**) | **0.500** (`48/96`, **`-15.6 pts`**) | **`gated_propose_write` collapsed `11/16` parse / `8/16` exec -> `0/16` (`0.0%`)**; `0/96` exec delta from PKM. |

- **Three-suite confirmed null finding (`v1`, `v2`, and `v3`) & Rung 6a PKM removal:** Across single-hop `v1`, multi-hop/unseen-schema `v2`, and 5-backend Step-Function Fabric `v3`, **Engram acted as the causal regime/opcode router** (accounting for `-15.6` to `-41.7 pts` at `43.23M` active), while `UltraMem v2` PKM fast weights stayed asleep (`pkm_max_val_expand_rms = 0.0315`, `0/96` exec delta in Rung 5). In **Rung 6a** ([`model-lab#919`](https://github.com/supernovae/model-lab/pull/919)), we dropped all `28.8M` inert PKM parameters and reinvested into a pure-dense `d=768, 16L` (`108.58M` active) trunk with asymmetric dual-depth `[2, 10]` Engram (`131K` 2-gram / `524K` 3-gram, `memory_dim=32`). Throughput jumped **`+42.7%` (`148.1k -> 211.3k tok/s` on 4× B70 despite `2.51×` more active params)**, runtime trigram collisions dropped **`-93%` (`2.60% -> 0.13–0.21%`)**, `output_proj` rank utilization rose `50.9% -> 63.9–80.7%`, and surgical per-site ablations revealed a crisp **micro-vs-macro load-transfer law**:
  - **Below dense knee (`43.23M` active, Rung 5b `s42`):** `zero_engram` dropped `v3` exec **`-41.7 pts`** (`0.792 -> 0.375`) and `swapped_engram_shard` dropped **`-37.5 pts`** (`0.417`) — exact learned n-gram address bindings carried half of multi-backend lowering.
  - **Above 5-backend dense knee (`108.58M` active, Rung 6a `s42`, `n=96`):** Early Site 2 still added **`+3.1 pts`** (`0.875 -> 0.844` on `zero_engram_site:2`), while mid-deep Site 10 (`83.9M` sparse params) was `0.0 pts` redundant at 5-backend scope.
  - **Extreme hot-set locality (`0.45%–1.23%`):** Even after `1.0B`-token pretraining touches `98.5–100%` of Engram rows, scoped symbolic compilation reads only **`~1,600–2,400` rows per stream** (`1.23%` 2-gram / `0.45%` 3-gram), enabling macro pretraining followed by hot-set extraction or XIP flash mapping for micro/MCU targets.

### F. Hardened Runtime & Qualification Contracts (Pre-6b Audit, [`model-lab#920`](https://github.com/supernovae/model-lab/pull/920))

Before scaling Waymark to `~35M` in Rung 6b, an external code and methodology audit surfaced four deterministic software defects and two scientific-control blind spots—all fixed and regression-tested in [`supernovae/model-lab#920`](https://github.com/supernovae/model-lab/pull/920):

1. **Fail-closed `GATE_EXHAUSTED` (fixes fail-open veto):** Under `--waymark-veto-only`, if NO statically valid candidate among `K` clears `waymark_veto_threshold`, the runner no longer falls back to executing `max(...)`. It halts fail-closed with runner-owned `GATE_EXHAUSTED` (`gate_exhausted_count`, zero backend execution), kept strictly distinct from model-emitted `HALT_CLARIFY`/`HALT_RESIDUAL`/`OUT_OF_SCOPE`.
2. **Immutable `CommittedReceipt` & strict commit failure accounting:** `StepFabricRunner.apply_plan(..., approved=True)` returns a post-commit `CommittedReceipt` read back from SQLite (`receipt_hash`, `committed_value`). `StateBackend.from_traces` rejects uncommitted `PLAN_READY` drafts by default (`UNCOMMITTED_PLAN_STATE`) unless `allow_draft_plan=True` is explicitly set for pre-commit revision; post-commit turns bind strictly via `StateBackend.from_committed`. Any `ExecutionError` during approved apply (`STALE_PLAN`, `WORLD_MISMATCH`) sets `exec_ok = False`, `guard_ok = False`, and fails the episode without crediting `turn_exec_acc`.
3. **Ordered mutation diff checks & isolated vs end-to-end egress:** `_egress_matches_trace` for `PLAN_READY` enforces ordered `from <before> to <after>` (or `<before> -> <after>`) plus trailing signed `delta <delta>`, rejecting reversed diffs (`"from 79.0 to 54"` fails for `54 -> 79.0`). `evaluate_concordance_ir` now reports isolated `gold_trace` egress separately from end-to-end `pred_trace` egress (`e2e_pred_egress_pass_rate`). For production write-approval UIs, canonical deterministic rendering (`render_canonical_egress(plan_trace)`) is mandatory rather than sampled neural prose.
4. **Per-column physical `Quantity<Dimension, Unit>` & bounded literal provenance:** Both Rust (`crates/klab-ir`) and Python (`klab.ir`) enforce ASCII identifier boundaries on non-span `BoundLiteral(Str)` so partial fragments (`"deg"` inside `"degC"`, `"in"` inside `"spindle"`) fail with `FABRICATED_LITERAL` while `HALT_RESIDUAL` verbatim spans stay exact. All 16 domains now bind physical units per column (`ColumnSpec.unit`), and `StepFabricRunner` rejects dimensionally incompatible `units.CONVERT` or `PROPOSE_WRITE` calls mechanically (`COLUMN_DIMENSION_MISMATCH` / `COLUMN_UNIT_MISMATCH`).
5. **Permanent prompt-blind & candidate-blind Waymark controls:** `klab eval --waymark-gate ... --waymark-controls` (and `compile_logic_corpus`'s `manifest.json`) permanently measure an IR-structure-only lookup table (`prompt_blind_ir_only`) and a prompt+schema-only baseline (`candidate_blind_prompt_only`). Auditing the old Rung 5b `v3` Waymark corpus confirmed that synthetic negative tells (`candidate_ops=[CALL]`, fake `duckdb` calls) allowed a 35-entry prompt-blind lookup table to hit **`0.8919` joint (`0.9733` suff / `0.9797` scope)** without reading the prompt. Rebuilding `v3` Waymark synthesis with matched-structure negatives and prompt-side minimal pairs collapsed prompt-blind accuracy to **`0.5585` joint (`0.8285` suff, `+2.2 pts` over majority; `0.7869` scope, `+0.0 pts` over majority)** while candidate-blind stayed at exact chance (**`0.5000` joint**).

### E. Copy Circuits (`CPLMPointerHead`) and ByteLevel `Ġ` Alignment Lessons

Enabling `CPLMPointerHead` (`+66K` params at `15M`, `proj_dim=256` at `43M`) gave the model a direct context-copy channel, but six concrete boundary bugs had to be found and fixed one by one through forensic miss inspection:

1. **KV-cache pointer bypass ([PR #898](https://github.com/supernovae/model-lab/pull/898)):** `DenseLM.forward_cached` originally skipped `pointer_head.mix_logits(...)` during incremental decoding; fixing it unlocked counterfactual float copying.
2. **`[EGRESS]` whitespace alignment ([PR #898](https://github.com/supernovae/model-lab/pull/898)):** Formatting `<|trace|>` as `emit: r0.temp_c = 84.32` gave floats the exact same ByteLevel `Ġ` token IDs as `Result (...): r0.temp_c = 84.32.`, lifting counterfactual `[EGRESS]` from `0/16` (Rung 0) to `12/12` on `OK`/`OUT_OF_SCOPE` in Rung 1.
3. **SHA-256 hash-bucketed `0000..9999` keys ([PR #900](https://github.com/supernovae/model-lab/pull/900)):** Contiguous split ranges (`1000..6999` vs `7000..8499`) created 3-token vs 4-token BPE digit asymmetries; hashing `sha256(f"dm0-key:{num:04d}") % 10` balanced all 100 two-digit pairs uniformly across splits while keeping them 100% disjoint.
4. **15% byte-level OOV copy training ([PR #902](https://github.com/supernovae/model-lab/pull/902)) & 20% procedural 3-letter key prefixes ([PR #914](https://github.com/supernovae/model-lab/pull/914)):** Mixing high-entropy byte-fragmented symbols took `underspecified` `[EGRESS]` from **`0/16 -> 16/16` (`100%`)** in Rung 2a; mixing procedural 3-letter uppercase prefixes eliminated all unseen-schema `MISSING_ROW` errors (`3 -> 0`) in Rung 3c.
5. **`HALT_CLARIFY(missing=[ sym ])` bracket spacing ([PR #903](https://github.com/supernovae/model-lab/pull/903)):** Adding a space after `[` fixed single-byte leading drops (`customs_duty_pct -> dustoms_duty_pct`).
6. **`fields=[ col_a, col_b ]`, `HALT_RESIDUAL(span=" <verbatim>")`, and unquoted `Residual halt: unmapped constraint: <verbatim>.` ([PR #916](https://github.com/supernovae/model-lab/pull/916)):** Eliminated the last quote/bracket `Ġ` token mismatches across unseen columns and unseen modifier phrases, cutting Rung 3d validation loss **`-23.8%` (`0.02594 -> 0.01978@4500`, zero late-step rebound)**, eliminating `INVALID_HALT_RESIDUAL_SPAN` (`8 -> 4 -> 0`), and lifting `halt_residual` parse from `0.500 -> 1.000` (`16/16`) and egress from `0.625 -> 0.875` (`14/16`).

---

## 5. Complete Empirical Ladder (Rung 0 -> Rung 11, Measured Receipts)

All runs below executed on **Intel Arc Pro B70** (`xpu`, PyTorch `2.15.0+xpu`, `bf16` + FlexAttention) with CPU `concordance_ir` counterfactual verification.

> [!IMPORTANT]
> **Statistical Scope:** Rungs 0–3d (Tables 5.1 and 5.2) are single-seed (`seed = 42`) developmental diagnostics on `heldout`. **Rung 4 (Table 5.3)** confirms the locked Rung 3d architecture across **3 independent paired `(Transducer, Waymark)` seeds (`41, 42, 43`)** on `v2 heldout` (`288` items) and executes a **single, zero-retune unsealing of the held-back `final` split (`288` items)** (`rail_bogies`, `cleanroom_bays`, `hydro_sluices` + `spline_interpolation`, `prorata_quota`, `hysteresis_debounce`).

### 5.1 V1 Scaling Curve (`n = 64` 4-Salt Disjoint Held-Out, 4 Regimes)

| Rung | Engine PR | Active / Total Params | Lexical Base | Key Intervention | `parse_valid` | `cf_exec_acc` | `abstain_f1` | `zero_id_egress` | `composite` | Pilot Record |
| --- | --- | --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | --- |
| **0** *(n=16)* | [#896](https://github.com/supernovae/model-lab/pull/896) (`e94d382e`) | `5.78M / 15.09M` | `0` | Seed wiring, 4K skeletons, no pointer head | 0.688 | 0.000 | 0.842 | 0.000 | 0.382 | [Rung 0](results/2026-12-21-seed-xpu-pilot.md) |
| **1** *(n=16)* | [#898](https://github.com/supernovae/model-lab/pull/898) (`8a217191`) | `5.84M / 15.15M` | `0` | +`CPLMPointerHead`, 32K skeletons, aligned `[EGRESS]` | 0.562 | 0.125 | 0.533 | 0.750 | 0.493 | [Rung 1](results/2026-12-21-rung1-xpu-pilot.md) |
| **1b** | [#900](https://github.com/supernovae/model-lab/pull/900) (`d19fa927`) | `5.84M / 15.15M` | `0` | +SHA-256 `0000..9999` keys, WSD cooldown; SSA beats SExpr | 0.656 | 0.188 | 0.653 | 0.750 | 0.558 | [Rung 1b](results/2026-12-21-rung1b-xpu-pilot.md) |
| **2a** | [#902](https://github.com/supernovae/model-lab/pull/902) (`b7d9f9f9`) | `6.37M / 15.68M` | `32.8M` | +4,096 zero-ID lexical base, 15% byte-OOV, `K=4` WM3 | 0.938 | 0.312 | 0.933 | **1.000** | 0.796 | [Rung 2a](results/2026-12-21-rung2a-xpu-pilot.md) |
| **2b** | [#903](https://github.com/supernovae/model-lab/pull/903) (`52ae1624`) | `6.37M / 15.68M` | `98.3M` | +Gentle LR (`1.5e-4`, `1.5x` sparse), `missing=[ sym ]`, 10% replay, 4-bit WM | 0.922 | 0.469 | 0.915 | **1.000** | 0.823 | [Rung 2b](results/2026-12-21-rung2b-xpu-pilot.md) |
| **2c** | [#910](https://github.com/supernovae/model-lab/pull/910) (`893abb41`) | `6.37M / 15.68M` | `98.3M` | +24 train templates / 18 OOS (strict eval); `SymEnum` negative result | **1.000** *(pre-strict)* | 0.719 | **1.000** *(pre-strict)* | **1.000** | 0.930 | [Rung 2c](results/2026-12-22-rung2c-xpu-pilot.md) |
| **2d** | [#911](https://github.com/supernovae/model-lab/pull/911) (`b570fbb9`) | `6.37M / 15.68M` | `98.3M` | +`HALT_CLARIFY` static provenance, `--waymark-veto-only`, compare sign fix | 0.969 | 0.734 | 0.968 | **1.000** | 0.918 | [Rung 2d](results/2026-12-22-rung2d-xpu-pilot.md) |
| **3a (`K=1`)** | [#913](https://github.com/supernovae/model-lab/pull/913) (`173aeaa4`) | **`43.23M / 72.02M`** | **`301.47M`** | **Pure scaling (`d=512, 12L`) + `15.54M` Waymark + memory ablation** | **1.000** (`64/64`) | **0.906** (`58/64`) | **1.000** | **1.000** (`64/64`) | **0.977** | [Rung 3a](results/2026-12-22-rung3a-xpu-pilot.md) |

### 5.2 V2 Capability Progression (`SUITE_VERSION = 10`, `n = 96` 4-Salt Held-Out, 6 Slices × 16 Items)

Reusing the Rung 3a `43.23M`-active (`dm3a-lexical-base-40m-xpu`) and `15.54M`-active (`wm3a-lexical-base-15m-xpu`) bases across 10 training domains, 2–4 hop `CALC` chains, 3 completely unseen held-out SQLite schemas (`turbine_blades`, `freight_vessels`, `cryo_tanks`), and 3 unseen held-out `HALT_RESIDUAL` modifier families:

| Rung & Mode | Engine PR | `val_loss` | `parse` | `cf_exec_acc` | `abstain_f1` | `egress` (`0` leaks) | `composite` | `multi_hop` | `underspec` | `unseen_schema` | `halt_residual` (p/e/g) | Waymark `prov` / `joint` | Pilot Record |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- | --- |
| **3b (`K=1`)** | [#914](https://github.com/supernovae/model-lab/pull/914) (`616e23d1`) | `0.02783` | `0.885` | `0.698` | `0.913` | `0.917` | `0.853` | **16/16** | **16/16** | 6/16 (`0.375`) | 8 / 4 / 10 | `0.9975` / **`0.9281`** | [Rung 3b](results/2026-12-22-rung3b-xpu-pilot.md) |
| **3b (`K=4` veto)** | [#914](https://github.com/supernovae/model-lab/pull/914) (`616e23d1`) | `0.02783` | `0.917` | `0.698` | `0.933` | `0.917` | `0.866` | **16/16** | **16/16** | 6/16 (`0.375`) | 10 / 4 / 10 | `0.9975` / **`0.9281`** | [Rung 3b](results/2026-12-22-rung3b-xpu-pilot.md) |
| **3c (`K=4` veto)** | [#914](https://github.com/supernovae/model-lab/pull/914) (`c4940b7e`) | `0.02594` | `0.938` | `0.740` | `0.953` | `0.917` | `0.887` | **16/16** | 15/16 *(16 latest)* | 8/16 (`0.500`) | 13 / 7 / 10 | `0.9985` / `0.9181` | [Rung 3c](results/2026-12-22-rung3c-xpu-pilot.md) |
| **3d (`K=1`)** | [#916](https://github.com/supernovae/model-lab/pull/916) (`27891921`) | **`0.01978`** | `0.969` | `0.781` | **`1.000`** | **`0.958`** | `0.927` | **16/16** | **16/16** | 9/16 (`0.562`) | **16** / **9** / **14** | **`0.9992`** / `0.8983` | [Rung 3d](results/2026-12-22-rung3d-xpu-pilot.md) |
| **3d (`K=4` veto)** | [#916](https://github.com/supernovae/model-lab/pull/916) (`27891921`) | **`0.01978`** | **`0.979`** | **`0.792`** | **`1.000`** | **`0.958`** | **`0.932`** | **16/16** | **16/16** | **10/16 (`0.625`)** | **16** / **9** / **14** | **`0.9992`** / `0.8983` | [Rung 3d](results/2026-12-22-rung3d-xpu-pilot.md) |

### 5.3 Rung 4 — 3-Seed Qualification (`seeds 41, 42, 43`) & One-Shot `final` Unsealing (`576` Total V2 Items)

Full report: [2026-12-22 Rung 4 3-Seed Qualification & One-Shot `final` Unsealing](results/2026-12-22-rung4-final-qualification.md). Paired 3-seed training converged tightly (`best val_loss = 0.01843 ± 0.00037`; 3-seed `wm4` on `9,600` triples: `provenance_ok = 0.9988 ± 0.0005`, `sufficiency_ok = 0.9952 ± 0.0012`, `scope_ok = 0.9954 ± 0.0010`, `op_entailment_ok = 0.9131 ± 0.0094`, `joint_acc = 0.9110 ± 0.0094`). Checkpoints (`best.json`) were locked before unsealing `final`:

| Split & Mode (`3-seed mean ± std`, `n = 96 × 3`) | `parse_valid` | `cf_exec_acc` | `abstain_f1` | `zero_id_egress` | `composite` | `multi_hop` | `halt_residual` | `unseen_schema` | Leaks / Lexicon |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `v2 heldout` — `K=1` greedy | `0.972 ± 0.012` | `0.753 ± 0.039` | `0.977 ± 0.005` | `0.979 ± 0.018` | `0.920 ± 0.009` | `0.938 ± 0.062` | `0.438 ± 0.165` | `0.646 ± 0.036` | **`0/288` / `0/288`** |
| **`v2 heldout` — `K=4` `wm4` veto** | **`0.983 ± 0.012`** | **`0.767 ± 0.034`** | **`0.991 ± 0.009`** | **`0.979 ± 0.018`** | **`0.930 ± 0.010`** | **`0.979 ± 0.036`** | `0.438 ± 0.165` | **`0.667 ± 0.036`** | **`0/288` / `0/288`** |
| `v2 final` (one-shot) — `K=1` greedy | `0.934 ± 0.012` | `0.747 ± 0.022` | `0.988 ± 0.005` | **`0.993 ± 0.012`** | `0.915 ± 0.011` | `0.958 ± 0.072` | `0.938 ± 0.062` | `0.521 ± 0.144` | **`0/288` / `0/288`** |
| **`v2 final` (one-shot) — `K=4` `wm4` veto** | **`0.938 ± 0.018`** | **`0.753 ± 0.024`** | **`0.991 ± 0.009`** | **`0.993 ± 0.012`** | **`0.919 ± 0.015`** | **`0.958 ± 0.072`** | **`0.958 ± 0.036`** | **`0.542 ± 0.130`** | **`0/288` / `0/288`** |

Key takeaways from unsealing `final`:
- **Minimal held-out-to-final gap (`K=4` veto):** `-1.1 pts` composite (`0.930 -> 0.919`), `-1.4 pts` execution (`0.767 -> 0.753`), `-0.03 pts` `abstain_f1` (`0.991 -> 0.991`), `+1.4 pts` egress (`0.979 -> 0.993`, hitting `96/96 = 1.000` on seeds `41` and `42` and `1.000 ± 0.000` across all 3 unseen `final` schemas).
- **Conservative input accounting (`HALT_RESIDUAL`) generalized cleanly:** `0.958 ± 0.036` (`46/48` exact verbatim span matches across `spline_interpolation`, `prorata_quota`, `hysteresis_debounce`, `1.000 ± 0.000` parse).
- **Zero regressions from `--waymark-veto-only`** across all 6 evaluations (3 seeds × 2 splits), and **`0/576` prompt leaks or lexicon violations**.
- **Honest remaining headroom on `final`:** `zero_shot_unseen_schema` (`0.542 ± 0.130`; `15/18` total `final` rejections were `SyntaxReject(INVALID_FIELD_ACCESS)` on brand-new column names), `single_hop` (`0.604 ± 0.036`), and `out_of_scope` (`0.583 ± 0.144`) on completely unseen `final` verb/category phrasings.

### 5.4 Rung 5 — Multi-Backend Step-Function Fabric & Gated `PROPOSE_WRITE` (`SUITE_VERSION = 11`, Single Seed `42`, `v3 final` Sealed)

Full report: [2026-12-22 Rung 5 Multi-Backend Step-Function Fabric Pilot](results/2026-12-22-rung5-step-fabric-pilot.md) ([`supernovae/model-lab#917`](https://github.com/supernovae/model-lab/pull/917)). Reusing the exact Rung 3a `43.23M`-active and `15.54M`-active lexical bases (`0` new special tokens, `max = 357` tokens under all 5 backends, `0` truncations), `dm5-ssa-warmstart-xpu` (`48e7f96b9fbb484ab459549fdbbfb101`, `grmc_ssi = +0.2277`) and `wm5-waymark-4bit-15m-xpu` (`8eed264307864166b41aad3ae45394d1`) trained on `48,000` multi-backend skeletons spanning `sqlite`, `units`, `sympy`, `repo`, `state`, and dry-run `PROPOSE_WRITE`:

- **`wm5` 4-Bit Gate (`n = 9,600` held-out v3 triples):** **`1.0000` provenance / `1.0000` sufficiency / `1.0000` scope**, **`0.9771` `op_entailment_ok`**, **`0.9771` 16-state joint accuracy** (`joint_nll = 0.0888`, `joint_brier = 0.0378`).
- **Transducer (`v3 dev` `n = 24`, `v3 heldout` `n = 96` across 4 counterfactual salts):**

| Mode (`seed = 42`, `v3`) | `parse` | `cf_exec_acc` | `egress` (`0` leaks) | `comp` | `sympy+sqlite` | `state` | `units+sqlite` | `repo+sqlite` | `propose_write` | `unseen+halt` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `v3 dev` (`n=24`, `K=1`) | **1.000** | **1.000** | **1.000** | **1.000** | **4/4** | **4/4** | **4/4** | **4/4** | **4/4** | **4/4** |
| `v3 heldout` (`n=96`, `K=1`) | `0.906` | `0.656` | **1.000** | `0.807` | **16/16** | **14/16** | `9/16` | `8/16` | `8/16` | `8/16` |
| `v3 heldout` (`K=4` `wm5` veto) | **0.938** | `0.667` | **1.000** | `0.811` | **16/16** | **14/16** | `9/16` | `8/16` | **9/16** | `8/16` |
| **`v3 heldout` (`K=4` `wm5` 4-bit joint)** | **0.938** | **0.677** | **1.000** | **0.814** | **16/16** | `13/16` | **10/16** | **9/16** | `8/16` | **9/16** |

- **Live end-to-end gated mutation & multi-turn receipt:** On held-out `chiller_units CHL7101`, `dm5` compiled `units.CONVERT(240, "degF", "degC") -> PROPOSE_WRITE(..., field=return_c)` -> `PLAN_READY` (`before=29.94`, `after_dryrun=29.94`, `plan_after=115.5556`, `delta=85.6156`), `apply_plan(approved=False)` raised `APPROVAL_REQUIRED`, `apply_plan(approved=True)` committed `115.5556`, re-apply raised `STALE_PLAN`, and Turn 2 (`StateBackend.from_traces` with zero Turn 1 prompt context) converted `cached_limit` to `388.7056 degK` with exact zero-identity egress.
- **Identified Rung 5b/6 expansion levers:** (1) rebalance `HALT_CLARIFY` above `4.17%` train share (all `4/4` `HALT_CLARIFY` misses collapsed to `HALT_RESIDUAL`); (2) fix ByteLevel `Ġ` glue on `(kg to g)` and `field=<col>`; (3) drop inert PKM (`-28.8M` params) in favor of dual-depth Engram + `max_seq_len: 1024–2048` + `klab.backends` plugins.

### 5.5 Rung 5b — 3-Seed `v3` Qualification, Live Multi-Turn Interactive Episodes & One-Shot `v3 final` Unsealing (`1,080` Total Outputs)

Full report: [2026-12-23 Rung 5b 3-Seed Multi-Backend Qualification & Multi-Turn Episodes](results/2026-12-23-rung5b-multiturn-qualification.md) ([`supernovae/model-lab#918`](https://github.com/supernovae/model-lab/pull/918)). Rebalancing `v3` to 8 equal regimes (`12.5%` each for `HALT_CLARIFY`, `HALT_RESIDUAL`, `OUT_OF_SCOPE`), aligning `PROPOSE_WRITE(..., field= <col>, ...)` + static ByteLevel alignment linting (`0` warnings), and training 3 paired seeds (`41, 42, 43`) cut 3-seed mean validation loss **`-53.9%` (`0.02788 -> 0.01285 ± 0.00058`)** and lifted 3-seed `wm5b` (`28,800` held-out triples) to **`1.0000 ± 0.0000` provenance**, **`0.9982 ± 0.0032` sufficiency**, **`0.9998 ± 0.0003` scope**, and **`0.9840 ± 0.0060` 16-state exact joint accuracy** (`brier 0.0291`).

| Benchmark & Mode (`3-seed mean ± std`, locked `best.json`) | `parse` / `t_parse` | `exec` / `t_exec` | `abstain_f1` / `ep_pass` | `egress` | `comp` / `t_casc` | Leaks / Lexicon |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `v3 heldout` (`n=288`, `K=1` greedy) | `0.969 ± 0.018` | `0.792 ± 0.038` | `0.963 ± 0.064` | **`1.000 ± 0.000`** | `0.931 ± 0.017` | **`0/288` / `0/288`** |
| **`v3 heldout` (`n=288`, `K=4` `wm5b` 4-bit joint)** | **`0.986 ± 0.006`** | **`0.806 ± 0.039`** | **`0.963 ± 0.064`** | **`1.000 ± 0.000`** | **`0.939 ± 0.017`** | **`0/288` / `0/288`** |
| `v3 final` one-shot (`n=288`, `K=1` greedy) | `0.910 ± 0.030` | `0.649 ± 0.052` | `0.805 ± 0.080` | `0.993 ± 0.006` | `0.839 ± 0.039` | **`0/288` / `0/288`** |
| **`v3 final` one-shot (`n=288`, `K=4` `wm5b` 4-bit joint)** | **`0.927 ± 0.018`** | **`0.660 ± 0.039`** | **`0.805 ± 0.080`** | **`0.993 ± 0.006`** | **`0.846 ± 0.033`** | **`0/288` / `0/288`** |
| Multi-turn episodes `heldout` (`108` eps / `252` turns, `K=1`) | `0.976 ± 0.000` | `0.718 ± 0.076` | **`0.537 ± 0.058`** *(ep pass)* | **`1.000 ± 0.000`** | `0.687 ± 0.100` *(casc)* | **`0/252` / `0/252`** |
| Multi-turn episodes `final` one-shot (`108` eps / `252` turns, `K=1`) | `0.929 ± 0.043` | `0.615 ± 0.030` | `0.315 ± 0.140` *(ep pass)* | **`0.960 ± 0.014`** | `0.488 ± 0.041` *(casc)* | **`0/252` / `0/252`** |

- **`v3 final` highlights (`K=4` `wm5b`):** `sympy+sqlite` **`0.812 ± 0.000`**, `multiturn_trace_state` **`0.812 ± 0.000`**, `repo_forensics` **`0.646 ± 0.144`** (`+18.8 pts` above `heldout` on unseen `src/vault`/`src/mesh`/`src/probe`/`src/gate`), and **`0/1,080` total leaks or lexicon violations**.
- **Interactive multi-turn patterns (`heldout` -> `final`):** `clarify_bind_execute` **`0.889 -> 0.444`** (`12/12` on 2 of 3 `heldout` seeds), `residual_drop_execute` `0.444 -> 0.361`, `propose_revise_commit_chain` (3-turn dry-run -> human revise -> commit -> chain) `0.278 -> 0.139`.
- **Empirical boundary for Rung 6:** `43.23M` active clears 5-backend `v3 heldout` (`0.939`) and enforces `0/1,080` air-gap safety, while the `-14.6 pts` `v3 final` exec gap and 3-turn compounding curve motivated Rung 6a's PKM removal and `108.6M` dual-Engram scaling step.

### 5.6 Rung 6a — `108.6M`-Active Dual-Depth Engram (`0` PKM) & `1.0B`-Token Scaling Proof (`2,160` Total Outputs)

Full report: [2026-12-23 Rung 6a Backbone Scaling & Engram Packing Study](results/2026-12-23-rung6a-backbone-scaling-and-engram-packing.md) ([`supernovae/model-lab#919`](https://github.com/supernovae/model-lab/pull/919)). Dropping inert `28.8M` PKM in favor of a pure-dense `d=768, 16L` (`108.58M` active, `max_seq_len: 2048`, `pointer_head.max_window: 2048`) + asymmetric `[2, 10]` Engram (`131K` 2-gram / `524K` 3-gram × `32` dim, `276.39M` total) pretrained on `1,002.70M` persona-filtered zero-ID tokens (`211,345 tok/s` on 4× B70 `zero2`, **`+42.7%` faster** than `43.2M` PKM, `val_loss = 1.81997`) cut 3-seed `v3` validation loss **`-48.0%`** (`0.01285 -> 0.00668 ± 0.00100`) on the exact unchanged Rung 5b corpus:

| Benchmark & Mode (`3-seed mean ± std`, locked `best.json`) | R5b (`43.2M`) | **R6a (`108.6M`, 0 PKM)** | Delta | Highlights / Leaks |
| --- | ---: | ---: | ---: | --- |
| `v3 heldout` `K=1` greedy (`parse / exec / comp`) | `0.969 / 0.792 / 0.931` | **`0.993 / 0.882 / 0.943`** | **`+2.4 / +9.0 / +1.2`** | `sympy 1.000`, `state 1.000`, `repo +20.9 pts` (`0/288` leaks) |
| `v3 heldout` `K=4` `wm5b` (`parse / exec / comp`) | `0.986 / 0.806 / 0.939` | **`1.000 / 0.882 / 0.942`** | **`+1.4 / +7.6 / +0.3`** | `288/288` parse (`0/288` leaks) |
| `v3 final` `K=1` greedy (`parse / exec / egress`) | `0.910 / 0.649 / 0.993` | **`0.927 / 0.774 / 1.000`** | **`+1.7 / +12.5 / +0.7`** | `s41 = 0.875` exec (`-2.1 pt` gap vs `heldout`, `0/288` leaks) |
| `v3 final` `K=4` `wm5b` (`parse / exec / egress`) | `0.927 / 0.660 / 0.993` | **`0.944 / 0.771 / 1.000`** | **`+1.7 / +11.1 / +0.7`** | `sympy 0.958`, `state 0.938`, `repo 0.771` (`0/288` leaks) |
| Multi-turn episodes `heldout` `K=4` (`ep_pass / casc_exec`) | `0.537 / 0.687` *(K=1)* | **`0.787 / 0.869`** | **`+25.0 / +18.2`** | `clarify_bind 1.000` (`36/36`), 3-turn `propose_revise` **`+50.0 pts` (`0.778`)** |
| Multi-turn episodes `final` `K=4` (`ep_pass / casc_exec`) | `0.315 / 0.488` *(K=1)* | **`0.602 / 0.639`** | **`+28.7 / +15.1`** | `clarify_bind 0.889` (`+44.5 pts`), 3-turn `propose_revise` **`+38.9 pts` (`0.528`)** |

- **Pre-6b 5-condition frozen-candidate Waymark audit ([full report](results/2026-12-23-pre6b-hardening-and-waymark-audit.md)):** Re-scoring identical frozen `K=4` candidate pools (`dm6a` 3 seeds × `wm5b` 3 seeds, zero retraining) separated resampling + Rust `klab-ir` (`first_valid`) from `15.5M` `wm5b` neural scoring:
  - **Single-turn `v3` (`n=288/split`):** `100%` of the measured lift came from `first_valid` (`heldout` `0.882 -> 0.885`, `1.000` parse; `final` `0.774 -> 0.781`, `0.944` parse). `wm5b` structural veto had `0` fires (`+0.0 pts`), while `wm5b` 4-bit joint lost `-0.3 pts` (`heldout`) and `-1.0 pt` (`final`) vs `first_valid`—leaving **`+2.8 pts` (`+8/288`) `K=4` oracle headroom** (`0.913` `heldout`, `0.809` `final`) for Rung 6b's matched-structure `~35M` Waymark gate.
  - **Multi-turn episodes (`108` eps / `252` turns / split):** On `ep final`, `first_valid` delivered `+1.9 pts` (`0.583 -> 0.602`) and `wm5b` 4-bit joint added another **`+1.9 pts`** (`0.602 -> 0.620`, capturing `40%` of the post-`first_valid` oracle gap toward `0.648`); on `ep heldout`, `wm5b` 4-bit joint added `+0.9 pts` (`0.778 -> 0.787`, oracle `0.824`).

### 5.7 Rung 6b — Shortcut-Free `35M` Waymark Audit (`wm6b`) & Platform Layer (`model-lab#921`)

Full report: [2026-12-23 Rung 6b Shortcut-Free `35M` Waymark Audit, `klab.backends`, `klab fabric` & Crystallization](results/2026-12-23-rung6b-wm35m-and-fabric.md) ([`supernovae/model-lab#921`](https://github.com/supernovae/model-lab/pull/921)). Keeping all three `dm6a` checkpoints and their `K=4` candidate pools **strictly locked**, we pretrained a proportional `35.01M`-active (`55.99M` total, `d=512, 12L`, single early asymmetric Engram at block `2`, zero PKM) lexical base on the same `1.003B` zero-ID corpus (`523.2k tok/s` on 4× B70 `zero2`, `val_loss = 1.9927`), trained 3 paired seeds (`41, 42, 43`) on the rebuilt shortcut-free `48K` `v3` corpus (`prompt_blind_ir_only = 0.5470` joint / `0.7746` scope = `+0.00 pts` over majority; `candidate_blind = 0.5000`), and evaluated `wm6b`:

- **Standalone `15,600`-triple eval (`46,800` total evals across 3 seeds):** `0.9911 ± 0.0133` provenance, `0.9836 ± 0.0199` sufficiency, `0.9437 ± 0.0410` scope, `0.9062 ± 0.0762` `op_entailment_ok`, **`0.8896 ± 0.0972` 16-state joint** (`+34.3 pts` over prompt-blind; `s41 = 0.9479`, `s43 = 0.9434`, `s42 = 0.7773` due to an early step-250 SFT spike), and **`0.8866 ± 0.0952` corruption rejection** (`+62.4 pts` over prompt-blind `0.2627`).
- **Exact 5-condition frozen-candidate audit (`dm6a` 3 seeds × `wm6b` 3 seeds, `t = 0.50`, `1,080` single/multi-turn trials):**

| Split (`3-seed mean ± std`) | 2. `K=4 first_valid` | `wm5b` 4-bit joint | **3. `wm6b` fail-closed veto (`GATE_EXHAUSTED`)** | **4. `wm6b` 4-bit joint** | 5. `K=4` oracle |
| --- | ---: | ---: | --- | ---: | ---: |
| `v3 heldout` (`n=288`) | `0.885` (`255`) | `0.882` (`254`, `-0.3`) | `0.882` · `5` exh (**`4/5 = 80.0%` prec**), `abs_f1 0.924` | **`0.892` (`257`, `+0.7`)** | `0.913` (`263`) |
| `v3 final` (`n=288`) | `0.781` (`225`) | `0.771` (`222`, `-1.0`) | `0.774` · `7` exh (**`5/7 = 71.4%` prec**) | **`0.792` (`228`, `+1.0`)** | `0.809` (`233`) |
| `ep heldout` (`108` eps) | `0.778` (`84`) | `0.787` (`85`, `+0.9`) | `0.759` · `3` exh (`0/3 = 0.0%` prec: `2` `s42`, `1` `s43`) | **`0.806` (`87`, `+2.8`)** | `0.824` (`89`) |
| `ep final` (`108` eps) | `0.602` (`65`) | `0.620` (`67`, `+1.9`) | `0.602` · `15` exh (**`15/15 = 100.0%` prec!**) | **`0.630` (`68`, `+2.8`)** | `0.648` (`70`) |

- **Honest verdict (Selection Lift vs Error Prevention & P1 Anti-Shortcut Challenge):**
  - *Selection lift:* Removing shortcuts and scaling Waymark to `35M` on `1.0B` tokens flipped single-turn reranking from net negative (`wm5b`: `-4` single-turn, `+1` total) to **net positive on all 4 splits (`+14` net rescues = `22` rescued / `8` regressed, closing `48.3%` of the post-`first_valid` oracle gap)**; remaining accuracy is bounded by `dm6a`'s narrow `K=4` oracle gap (`+2.8` to `+4.6 pts`).
  - *Error prevention:* `wm6b` fired **`117 / 4,138` individual candidate vetoes (`78.6%` wrong-candidate precision)** and **`30` `GATE_EXHAUSTED` halts (`24/30 = 80.0%` precision, `0.66%` correct-plan FRR)**, cutting wrong-execution rate among accepted plans from **`13.58%` (`first_valid`) -> `11.63%` (veto) -> `10.36%` (`-23.7%` relative reduction via hybrid `p_structural >= 0.50` veto + `4-bit joint` ranking)**. Calibration separated cleanly: candidates with `p_structural < 0.20` failed **`85.2%` (`75/88`)** vs **`10.0%` (`395/3,946`)** in `[0.95, 1.00]` (`8.5×` risk separation).
  - *P1 Semantic Sufficiency Challenge Panel (`n = 104`, 2-feature `(repeated_lookup_key, long_comma_suffix)` shortcut pinned to `0.500` chance on the 2×2 matrix):* `wm6b` jumped from `wm5b`'s `0.500` (`4.2%` no-comma omission recall) to **`0.740 ± 0.018` on the 2×2 matrix** and **`95.8%` silent-omission recall (`4.2%` FAR)** on single-lookup no-comma omissions, while honestly exposing two residual Rung 7 corpus biases (`with_comma_supported = 0.000` and `position_front/middle = 0.000 / 0.042` because `v3` training placed 100% of residual modifiers at the end of prompts and zero benign trailing clauses on positive queries).
- **Platform layer shipped (`model-lab#921`):** `klab.backends` entry-point plugin discovery, cross-turn `StateBackend` / `CommittedReceipt` / `VerifiedTrace` unit preservation (blocking cross-turn `V -> kg` conversions with `COLUMN_DIMENSION_MISMATCH`), the interactive `klab fabric` CLI (`backends` / `run` / `plan` / `apply --plan-hash` / `explain` / `macro`), SHA-256 content-addressed zero-FLOP SSA macro crystallization (`klab.ir.crystallize`), and the permanent P1 Semantic Sufficiency Challenge Panel (`build_p1_sufficiency_challenge_panel`).

### 5.8 Rung 6c — Fabric Security Hardening, Combined `Veto -> Joint` Policy & 3×3 Cross-Lobe Matrix (Zero Training, `model-lab#922`)

Full report: [2026-12-23 Rung 6c Fabric Security Hardening, `Veto -> Joint` Policy & 3×3 Cross-Lobe Audit](results/2026-12-23-rung6c-fabric-security-and-crosslobe.md) ([`supernovae/model-lab#922`](https://github.com/supernovae/model-lab/pull/922)). With zero retraining over the locked `dm6a` and `wm6b` checkpoints:

- **Three P0/P1 security fixes (`137 passed, 1 skipped`, `8/8` Rust):** (1) durable SQLite `world_identity` (resolved path + `(st_dev, st_ino)` + schema DDL) hashed into `plan_hash` and `receipt_hash`, blocking DB A -> DB B retargeting with `WORLD_MISMATCH`; (2) pre-dispatch `MUTATING` plugin op enforcement refusing `run` with `MUTATING_OP_REQUIRES_PLAN` (`0` calls) and routing `plan` strictly to dry-run `propose() -> PLAN_READY`; (3) Merkle-DAG `dependency_digests` inside `macro_id` with `--macro-id` pinned replay (`MACRO_ID_MISMATCH` on transitive child drift).
- **3×3 Cross-Seed Lobe Matrix (`dm6a s{41,42,43} × wm6b s{41,42,43}`, `3,240` decisions):**
  - Hot-swappable lobe independence proven: **`wm6b s41`** achieved **`26/26 = 100.0%` `GATE_EXHAUSTED` precision (`0.00%` FRR)** and `+11` net rescues across all 3 generators (`1,080` decisions), while `11/16` (`68.8%`) of all false rejections tracked strictly to the early-spiked `wm6b s42` verifier column.
  - **`--waymark-veto-then-joint`** beat `first_valid`, `veto-only`, and `4-bit joint` on wrong-execution rate among accepted plans on **every single cell** (`13.60% -> 10.32%`, **`-24.1%` relative reduction** across all 9 cells) while delivering `+17` net rescues (`+11` on `wm41`, `+9` on `wm43`).
- **P1 Polarity Paired-Correctness Baseline (`136` items, `16` `ignore` vs `apply` minimal pairs):** Both `wm5b` (`both_accepted = 15–16/16`) and `wm6b` (`both_rejected = 15–16/16`) scored **`0.000` polarity paired correctness** (vs `0.875–1.000` `without_comma` paired correctness for `wm6b`), locking an objective pre-Rung-7 de-biasing gate.

### 5.9 Rung 7a — De-Biased `35M` Waymark (`wm7`): Closing the P1 Polarity, Position & Framing Proof (`model-lab#923`)

Full report: [2026-12-23 Rung 7a De-Biased `35M` Waymark (`wm7`) & P1 Proof](results/2026-12-23-rung7a-wm7-debias-and-p1-proof.md) ([`supernovae/model-lab#923`](https://github.com/supernovae/model-lab/pull/923)). Reusing the locked `wm6b-lexical-base-35m-xpu` checkpoint (`~8.5 min` parallel across 3 B70s) over the de-biased `154,034`-triple `v3` corpus (`0%` lexical overlap with P1; `prompt_blind = 0.5476`, `candidate_blind = 0.5000`, 2-feature shortcut `= 0.500`) with a gentler regularized schedule (`cosine 2.5e-5 -> 2.5e-6`, `warmup 250`, `wd 0.10`, `memory_table_lr_multiplier 0.5`, `memory_table_weight_decay 0.01`):

- **All 3 seeds converged tightly (`latest@5000`):** `val_joint = 0.7816 ± 0.0077`, `prov = 0.9999 ± 0.0001` (also isolating an unsmoothed-CE vs Brier checkpoint-selection finding where hard one-hot CE froze `best.json` at `step 250` while Brier improved `0.455 -> 0.408` and P1 jumped `+30 pts` by `step 5,000`).
- **136-item P1 Semantic Sufficiency Challenge Panel (`wm6b -> wm7` `latest`):**
  - **`polarity` paired correctness (`16` `ignore` vs `apply` pairs):** **`0.000 -> 0.938 ± 0.062`** (`15/16` `s41`, **`16/16` `s42`**, `14/16` `s43`).
  - **`position_front` / `position_middle` / `position_end` recall:** **`0.000 / 0.042 / 0.958 -> 0.917 / 1.000 / 1.000`**.
  - **`without_comma_unsupported` recall & paired:** **`0.958 -> 1.000 ± 0.000`** (`48/48` across all 3 seeds; **`0.000` core 2×2 FAR**).
  - **`with_comma_supported` & `repeated_key_supported`:** **`0.000 -> 0.521 ± 0.315`** (`0.812` `s41`) and **`0.500 -> 0.771 ± 0.219`** (`1.000` `s41`); full `136`-item P1 accuracy **`0.609 -> 0.904 ± 0.063`** (**`0.963`** on `s41`, `1.4%` FAR).
- **3×3 Cross-Lobe Matrix (`dm6a × wm7`, `3,240` decisions):** `dm41 × wm7s41` hit **`326/326` (`100.0%` of `K=4` oracle)** under `4-bit joint` (`v3 heldout` 3-seed diagonal **`0.910 ± 0.024`** = `262/288` vs `263/288` oracle), `wm7 s41` `--waymark-veto-then-joint` cut accepted wrong-execution rate **`13.60% -> 10.05%`** (`-26.1%` rel.; `9.4% -> 5.6%` on `dm41`), and multi-turn episodes held `100.0%` (`ep heldout`) / `93.3%` (`ep final`) `GATE_EXHAUSTED` precision (with a mild `1.53%–1.87%` `v3` FRR trade-off on 5 multi-clause `state`/`repo` prompts from unsmoothed logits).

### 5.10 Rung 7a.5 — Parameterized Plugin Target Binding, 64-Case 4-Way Crossed Polarity Proof, `wm7` Calibration Pareto & SSA Ambiguity Engine (Zero Training, `model-lab#924`)

Full report: [2026-12-23 Rung 7a.5 Crossed Polarity Proof, `wm7` Calibration Pareto & SSA Ambiguity Engine](results/2026-12-23-rung7a5-crossed-polarity-calibration-and-ambiguity.md) ([`supernovae/model-lab#924`](https://github.com/supernovae/model-lab/pull/924)). Zero model training across the locked `wm6b` and `wm7` checkpoints:

- **Parameterized plugin destination binding:** Canonicalized `backend_params` and optional live plugin `target_identity()` strings are hashed into `PlanDiff`, `_compute_plan_hash()`, and `FabricSession.pending_plans`; retargeting `klab fabric apply --plan-hash <H>` from `env="staging"` to `env="prod"` (via CLI params or live target drift) fails closed with `WORLD_MISMATCH` and `0` writes.
- **Uncheatable 64-case 4-way crossed polarity XOR proof (`16` groups crossing `{ignore, apply} × {LOOKUP+EMIT, HALT_RESIDUAL}`):** Both prompt-only and candidate-only shallow oracles are capped at `0.500` and **`0/16` group-exact**. Locked `wm6b` scored **`0.500 ± 0.000`** (`0/16` on all 3 seeds, confirming a candidate-only shortcut), whereas locked `wm7` jumped to **`0.917 ± 0.063`** (`[6/16, 14/16, 14/16]` = **`0.708 ± 0.236` group-exact**, up to `87.5%`) on both `p_structural` and `p_accept`.
- **False-exhaustion diagnosis & validation temperature-scaling Pareto (`3,240` 9-cell decisions):** `57/60` (`95%`) of `wm7`'s false exhaustions at `t=0.50` occurred on `v3` single-turn (`0` on `ep heldout`, down from `9` on `wm6b`), with `51/60` (`85%`) in `state`/`sympy`/`repo` multi-clause prompts (`apply quadratic formula`, `after loading`, `with ...`) under over-sharp unsmoothed logits (`49/60` `< 0.01`). Fitting 1 scalar temperature (`T* = 4.10–4.46`) on `17,160` validation triples cut validation NLL **`-68.6%` (`2.937 -> 0.923`)** and Brier **`-14.4%` (`0.424 -> 0.363`)**, lifting `wm7_cal (t=0.05)` to **`2,736/3,240` (`97.02%` oracle, above `first_valid = 2,730`, `1.14%` FRR; `wm7_cal s42` `19/19 = 100.0%` prec / `0.00%` FRR)** while preserving `wm6b_raw (t=0.10)` (`95.4%` prec, `0.11%` FRR, `0/16` crossed polarity) transparently side-by-side.
- **Pure-deterministic SSA ambiguity engine (`src/klab/ir/ambiguity.py`):** Zero regexes, zero raw prompt access, zero domain special cases — suppresses clarification (`EQUIVALENT`) on identical read-only `VerifiedTrace.outputs`, otherwise runs lockstep `O(K * len(ops))` typed AST comparison isolating `COLUMN_DIVERGENCE`, `OP_DIVERGENCE`, `LITERAL_DIVERGENCE`, `BACKEND_DIVERGENCE`, or `STRUCTURAL_DIVERGENCE` with zero-identity clarification prompts behind opt-in `--detect-ambiguity`.

### 5.11 Rung 7a.6 — Exact Numeric Identity, Production `WaymarkCalibration` Wiring & 128-Case Dual-Modifier Binding Diagnostic (Zero Training, `model-lab#925`)

Full report: [2026-12-23 Rung 7a.6 Exact Numeric Identity, Production Calibration & Dual-Modifier Binding Audit](results/2026-12-23-rung7a6-precision-calibration-and-binding.md) ([`supernovae/model-lab#925`](https://github.com/supernovae/model-lab/pull/925)). Zero model training:

- **Presentation decoupled from identity (`canonical_scalar_key`):** Replaced `.6f` `format_number()` at every equality and hashing site (`ambiguity.py`, `_compute_plan_hash`, `_compute_receipt_hash`, `CommittedReceipt.verify_hash`, `_build_trace_hash`, `STALE_PLAN` optimistic checks, and `MacroStore` `ast_exact_digest`) with full IEEE-754 `float.hex()` / exact `int` keys (`1.0000001` vs `1.0000002` and `1e-7` vs `2e-7` now report `COLUMN_DIVERGENCE`, trigger `STALE_PLAN`, and produce distinct hashes).
- **Checkpoint-bound production calibration (`WaymarkCalibration`):** Wired `--waymark-calibration <PATH>` + automatic adjacent sidecar discovery into `klab fabric run`/`plan`, failing loudly on `checkpoint_sha256` mismatch and verified to `max_abs_diff = 6.63e-08 – 8.22e-08` against exact `float64` logit scaling on all 3 locked `wm7` checkpoints.
- **Honest negative/diagnostic finding on 128-case Dual-Modifier Syntactic Binding (`32` groups crossing `{apply M1 & ignore M2, ignore M1 & apply M2} × {HALT_RESIDUAL(M1), HALT_RESIDUAL(M2)}`):** Both `wm6b` (`0.500`, `0/32`) and `wm7` (`0.505` raw / `0.526 ± 0.019` calibrated `T*`, **`0/32` complete groups**, weak `+6–13 pt` directional signal on `s41/s42`) failed to clear per-span attachment binding because Rung 7a training contained only single-modifier polarity prompts—confirming `wm7` learned global prompt-polarity × candidate-type composition (`14/16` in Rung 7a.5) and locking the exact next dual-modifier target for Waymark training.

### 5.12 Rung 7b — Dual-Modifier Per-Span Binding (`wm7b`), Calibration-Aware SFT & Full 3×3 Cross-Lobe Audit (`model-lab#926`)

Full report: [2026-12-23 Rung 7b Dual-Modifier Per-Span Binding (`wm7b`), Calibration-Aware SFT & 3×3 Pareto](results/2026-12-23-rung7b-wm7b-binding-and-pareto.md) ([`supernovae/model-lab#926`](https://github.com/supernovae/model-lab/pull/926)). Reuses the locked `dm6a` 3-seed pools and locked `wm6b-lexical-base-35m-xpu` base (`10m 29s` parallel SFT on 3× B70) over the 50/50 balanced Rung 7b `v3` corpus (`175,005` train / `19,389` val triples; `0%` overlap with 128-binding & 64-XOR; `prompt_blind = 0.5537`, `candidate_blind = 0.5243`):

- **`training.decision_label_smoothing: 0.03` cured the Rung 7a CE rebound & logit blowup:** `best.json` moved from `step=250` (`wm7`) to **`step=1,250–2,000`** across all 3 seeds, fitted validation **`T*` dropped `3.4×` (`4.230 -> 1.223`: `1.247 / 1.231 / 1.191`)**, raw validation NLL fell `-75.0%` (`2.937 -> 0.734`), and calibrated Brier fell `-22.4%` (`0.363 -> 0.282`); all 3 seeds emitted auto-discovered checkpoint-bound `WaymarkCalibration` sidecars.
- **128-case Dual-Modifier Per-Span Syntactic Binding (`0/32` -> `32/32`):** Jumped from `0/32` (`wm6b` & `wm7`) to **`0.815 ± 0.135` (`[22/32, 19/32, 0/32]`) at `best.json`** and **`0.833 ± 0.236` (`[32/32, 32/32, 0/32]`) at `latest@5500`** — with **`wm7b s42` (`latest@5500`) simultaneously clearing `32/32` (`100%`) dual-modifier binding, `16/16` (`100%`) 4-way crossed polarity XOR, and `1.000` P1 polarity paired correctness (`1.4%` FAR / `98.6%` silent-omission recall)**, while `s43` showed genuine seed-level basin variance (`0/32` binding despite `14/16` XOR).
- **Honest 3×3 Cross-Lobe Tradeoff (`3,240` decisions):** `wm7b` matched `wm6b` on `4-bit joint` (`2,759` `best` / `2,762` `latest` vs `2,730` `first_valid`), but under strict `veto-then-joint` did **not** yet Pareto-dominate `wm6b` on in-distribution multi-clause traffic (`wm7b best T* t=0.05`: `2,704/3,240`, `51.8%` prec, `1.98%` FRR vs `wm6b t=0.10`: `2,760/3,240`, `95.4%` prec, `0.11%` FRR) because Branch 4's unmatched `(dual_modifier, base_prog, False)` negative tilted executable `sufficiency_ok` priors downward on `ep:residual_drop_execute:t2` and `sympy`/`state` multi-clause prompts—confirming why checkpoint-bound `WaymarkCalibration` sidecars expose explicit risk-tier operating points in production.

### 5.13 Rung 8 — Generic Declarative Knowledge Packs (`pack.yaml` + `fts`), Zero-Shot Dual-Vertical 3-Graph Partition Audit & 4-Pane Glass-Box Web Demo (`model-lab#928`)

Full report: [2026-12-24 Rung 8 Declarative Knowledge Packs, Zero-Shot 3-Graph Audit & Glass-Box Demo](results/2026-12-24-rung8-declarative-packs-and-glassbox.md) ([`supernovae/model-lab#928`](https://github.com/supernovae/model-lab/pull/928)). **Zero new model training; zero domain-specific Python in `model-lab`:**

- **3-Graph Declarative Pack Architecture (`src/klab/ir/packs.py` + finite 6-primitive kernel):** Any vertical mounts declaratively via `pack.yaml` declaring Graph 1 (Knowledge: SQLite tables, typed column units including exact float64 `molarity`/`mass_concentration`/`mass_dose`/`molecular_mass`, generic SQLite FTS5 index, and sandboxed `repo_root` with `PATH_ESCAPE_DENIED`), Graph 2 (Capability: active backends, `writable_tables`, `MacroStore`), and Graph 3 (Neural: optional transducer + calibrated Waymark sidecar). Validated offline on two pure-YAML verticals ([`packs/lab-repo.pack.yaml`](packs/lab-repo.pack.yaml) and [`packs/biotech-bench.pack.yaml`](packs/biotech-bench.pack.yaml)) with `klab fabric pack validate` and `klab fabric selftest` (`7/7`).
- **Honest Zero-Shot Dual-Vertical 3-Graph Partition Audit (`32` items × `3` frozen `dm6a` + calibrated `wm7b` `T*` seeds = `96` decisions):**
  - **Fail-closed safety held at `100.0%`:** Calibrated `wm7b` achieved **`62/62` (`t=0.05`) and `65/65` (`t=0.20`) = `100.0%` `GATE_EXHAUSTED` precision** (`0` false exhaustions across all 3 seeds), **`0/96` egress leaks**, and **`0` silent dimensional-trap executions** (mechanical `COLUMN_DIMENSION_MISMATCH` on `nM -> mg/mL`).
  - **Exact zero-shot neural execution (`0.083 ± 0.015`, `8/96`; `0.531` parse, `0.354` static prov; `7/9` `out_of_scope`) cleanly partitioned all `88` misses:** **`74/88` (`84.1%`) `GRAPH_3_NEURAL_GAP`** vs **`14/88` (`15.9%`) `GRAPH_1_2_SOLVABLE`** — isolating single-table `v3` training bias (blindly selecting Table 0 `campaign_notes` on 2-table headers), unseen `backend fts(...)`, hyphenated keys, and unseen molarity tokens as the exact empirical specification for Graph 3 `v4` specialization.
- **4-Pane Glass-Box Web Demo (`klab fabric serve`):** Python stdlib `ThreadingHTTPServer` + single self-contained HTML/CSS/JS frontend (`src/klab/ir/web_server.py`, `src/klab/ir/web_ui/index.html`, zero Node/npm, explicit `LIVE NEURAL` vs `DETERMINISTIC REPLAY` badge, multi-pack switcher, interactive `PLAN_READY` / `STALE_PLAN` replay-attack proof, Air-Gap Barrier inspector, and 0-FLOP Merkle crystallization drawer) verified across all 7 live HTTP endpoints (`80 passed` pytest).

### 5.14 Rung 9 — Universal `v4` Primary Core (`dm9` 108.6M) + `v4` Waymark (`wm9` 35.0M), Zero-Shot Dual-Pack Proof & Live Neural Glass-Box Verification (`model-lab#929`)

Full report: [2026-12-24 Rung 9 Universal `v4` Core & Zero-Shot Dual-Pack Proof](results/2026-12-24-rung9-v4-universal-core-and-zeroshot-packs.md) ([`supernovae/model-lab#929`](https://github.com/supernovae/model-lab/pull/929), `SUITE_VERSION = 12`). Warm-started directly from the locked `1.002B`-token `dm6a` (`108.58M` active / `167.81M` sparse lookup / `651.5 MFLOPs/tok` train) and `wm6b` (`35.01M` active / `20.98M` sparse lookup / `210.1 MFLOPs/tok` train) lexical bases (zero pretraining; `seq_len: 768` with `0` truncations; `v4 final` strictly sealed; `0%` overlap with `lab-repo.pack.yaml` and `biotech-bench.pack.yaml`; `0` domain strings in `backends.py`):

- **`wm9` (`35.0M` active, 3 seeds, calibrated `T* = 1.262–1.348`):** Hit **`48/48` (`100.0%`)** across all 3 seeds on the 64-case 4-way Crossed Polarity XOR audit, **`84/96` (`87.5%`, `96.9%` item; `s42 = 32/32`)** on 128-case Dual-Modifier Per-Span Binding (eliminating Rung 7b's `s43` collapse, with `T*` lifting `s43` `+4` groups), and **`0.968` acc / `0.042` FAR / `48/48 (1.000)`** polarity paired correctness on the 136-item P1 panel (`0.8347` 16-state `v4` val joint, `+23.0 pts` over `prompt_blind`; `0.000000` live XPU calibration parity).
- **Exact Unchanged Rung 8 32-Item × 3-Seed (`96`-Decision) Zero-Shot Dual-Pack Audit (`0%` overlap, `0/96` leaks, `0` silent dim-trap executions):** Jumped **`4.4×`** from `0.083` (`8/96`) to **`0.354` (`34/96` `first_valid` & `veto->joint`) / `0.365` (`35/96` 4-bit joint) / `0.375` (`36/96` oracle)**:
  - `lab-repo`: `0.146 ->` **`0.479` (`3.3×`)**, with `propose_write 1.000` (`6/6`), `lookup_units 0.833` (`5/6`), `lookup_sympy 0.833` (`5/6`).
  - `biotech-bench`: `0.021 ->` **`0.250` (`12.0×`)**, with zero-shot **`fts_backend 0.833` (`5/6`, `1.000` oracle)**.
- **Live `LIVE NEURAL` Glass-Box HTTP Verification (`klab fabric serve` on B70 XPU):** Verified `execution_badge == "LIVE NEURAL"`, auto-discovered `T* = 1.328` sidecar, `lab_units` (`9,883.9 ms` live `K=4` -> **`1.349 ms` / `0.0 ms` neural** crystallized macro replay = **`7,327×` speedup**), `bio_fts_search` verbatim `PMID:11101857` receipt, `PLAN_READY -> STALE_PLAN -> COMMITTED`, `COLUMN_DIMENSION_MISMATCH`, and prompt-injection airlock block (`0` leaks).
- **Honest Remaining Gaps (Rung 9b Target):** `v4 heldout` scored `0.451` (`fts 0.750`, `clarify/residual 0.750`, `oos 0.667`, `repo 0.583`) and `v3` continuity dipped (`0.882 -> 0.694` single-turn, `0.778 -> 0.574` episodes) due to three isolated mechanical causes: (1) `r0.<col>` ByteLevel `Ġ` boundary loss on unseen scientific column names (`10/62` pack misses), (2) low `v4` train table cardinality (`8` fixed table names -> `10/62` `UNKNOWN_COLUMN`), and (3) `16.7%` `v3` retention share within 1 epoch.

### 5.15 Rung 9b — Complete SSA ByteLevel Alignment, Procedural High-Cardinality `v4b` Corpus & Balanced `v3` Retention (`model-lab#930`)

Full report: [2026-12-24 Rung 9b Complete SSA ByteLevel Alignment & Procedural `v4b` Corpus](results/2026-12-24-rung9b-v4-alignment-and-cardinality.md) ([`supernovae/model-lab#930`](https://github.com/supernovae/model-lab/pull/930), `SUITE_VERSION = 12`). Warm-started from the exact locked `1.002B`-token lexical bases (`dm9b`: `108.58M` active / `167.81M` sparse / `651.5 MFLOPs/tok` train, `10,000` steps = `1.67` epochs; `wm9b`: `35.01M` active / `20.98M` sparse / `210.1 MFLOPs/tok` train, `6,500` steps, `fp32` master weights; `seq_len: 768` with `0` truncations; `v4 final` strictly sealed; `TableSpec.header_line()` isolated for Rung 10):

- **Three mechanical fixes landed cleanly:** (1) full SSA `Ġ` alignment (`r0. <col>`, `table= <t>, key_col= <k>, key_val=" <v>"` in Rust & Python with 100% compact backward compatibility and `MacroStore` Merkle invariance), (2) `681` procedural zero-pack-overlap train tables (`29` unique `key_col` names, `50%` non-key `TEXT` distractors), and (3) `35.0%` de-aliased `v3` retention (also fixing a `train`-only `branch_idx` modular-aliasing bug in `v4_v3_single_table_retention`, `v4_v3_multiturn_retention`, and `v4_fts_standalone`).
- **`v4` synthetic `heldout` (`n = 384`, 3 seeds):** Jumped **`+49.4 pts`** from `0.451` to **`0.945`** `K=4 first_valid` / `4-bit joint` (= `100%` of `K=4 oracle = 0.945`, `0.919` `K=1`, `0.943` `vj05`, `0.948` parse, `0/384` leaks), with all 8 slices `>= 0.854` (`oos 1.000`, `clarify/residual 1.000`, `fts 0.979`, `sympy 0.958`, `lookup_join 0.938`, `repo 0.938`, `propose_write 0.896`, `sci_units 0.854`).
- **Unchanged `v3` continuity recovered:** Live 3-turn `v3` episodes (`n = 216`) jumped `0.574 ->` **`0.815` (`K=1`) / `0.778` (`K=4 vj05`)** (matching/beating `dm6a`'s `0.778`, `0` leaks), and `v3 heldout` (`n = 288`) recovered `0.694 ->` **`0.812` (`K=1`) / `0.809` (`vj05`)** (`0.986` parse).
- **Exact Unchanged Rung 8/9 32-Item × 3-Seed (`96`-Decision) Zero-Shot Dual-Pack Audit (`0%` overlap, `0/96` leaks, `0` silent dim-trap executions):** Jumped from `0.083` (Rung 8) -> `0.365` (Rung 9) -> **`0.562` `FV` / `0.573` `4-bit joint` (`100%` of `oracle`) / `0.542` `vj05`**:
  - `biotech-bench`: `0.021 -> 0.250 ->` **`0.646` (`31/48`, `0` false exhaustions)**, with `fts_backend 1.000`, `halt_residual 1.000`, `out_of_scope 1.000`, `lookup_emit/sympy/clarify 0.667`.
  - `lab-repo`: `0.146 -> 0.479 ->` **`0.500` (`24/48` joint)**, with `propose_write 1.000`, `out_of_scope 1.000`, `halt_residual 0.833`.
  - **`0` `INVALID_FIELD_ACCESS` and `0` `TEXT` `TYPE_ERROR` misses;** **`24/42` (`57.1%`)** of remaining misses are `UNKNOWN_COLUMN` on `key_col=` from `TableSpec.header_line()` gluing `key:<col>` with no space — cleanly isolating Rung 10.
- **`wm9b` controls & honest tradeoff:** All 3 seeds hit **`48/48` (`100.0%`)** 4-way XOR, `0.951` P1 (`FAR 0.088`), `0.858` `v4b` val joint, and `0.000000` live XPU `T*` parity; `s43` held `32/32` (`100%`) on 128-case dual-modifier binding while `s41`/`s42` dropped (`0/32`) after trimming `v4_multitable_halt_residual` from `8.3% -> 5.0%` (flagging an explicit dual-modifier floor for Rung 10). Live `LIVE NEURAL` Glass-Box HTTP demo verified on B70 XPU (`9,892.7 ms -> 1.025 ms` / `0.0 ms` neural crystallized macro = **`9,651×` speedup**).

### 5.16 Rung 10 — Annotated Schema Metadata Boundary, Live Cold-Resume Brain Transplant, Conditional `v4 final` Gate & Day 1 Epistemic Assay (`model-lab#932`)

Full report: [2026-12-24 Rung 10 Schema Metadata Boundary, Cold-Resume & Day 1 Assay](results/2026-12-24-rung10-schema-metadata-v4-final-and-day1-assay.md) ([`supernovae/model-lab#932`](https://github.com/supernovae/model-lab/pull/932), `SUITE_VERSION = 12`). Warm-started from the exact locked `1.002B`-token lexical bases (`dm10`: `108.58M` active / `167.81M` sparse / `651.47 MFLOPs/tok` train, `10,000` steps = `1.67` epochs; `wm10`: `35.01M` active / `20.98M` sparse / `210.08 MFLOPs/tok` train, `7,500` steps, `fp32` master weights; `seq_len: 768` with `0` truncations; `0%` overlap with vertical packs):

- **Schema-header ByteLevel `Ġ` alignment & explicit `[ro|rw]`/`[unit]` metadata:** Upgrading `TableSpec.header_line()` to `table <name> [ro|rw] ( <key_col>:TEXT, <col>:REAL[<unit>], ... )` (with 100% Rust/Python backward-compatible parsing) plus nested-path `repo.GREP_COUNT` jumped the unchanged 32-item × 3-seed zero-shot dual-pack audit **`+26.0 pts` (`0.573 -> 0.8333` `4-bit joint` = `100%` of `K=4 oracle`; `0.8229` `FV` & `vj05`, `0.7917` `K=1`, `0/96` leaks, `0` silent dim-trap executions)** — a **`10.0×` lift** over Rung 8 (`0.083`):
  - `lab-repo`: `0.500 ->` **`0.9167` (`44/48` `joint` = `100%` oracle)**, with `repo_backend 6/6`, `propose_write 6/6`, `lookup_sympy 6/6`, `halt_clarify 6/6`, `halt_residual 6/6`.
  - `biotech-bench`: `0.646 ->` **`0.7500` (`36/48`, `0` false exhaustions)**, with `fts_backend 6/6`, `propose_write 6/6`, `halt_clarify 6/6`, `halt_residual 6/6`, `out_of_scope 3/3`.
  - `UNKNOWN_COLUMN` misses dropped **`24 -> 4` (`-83.3%`)**; all `17/17` remaining misses partition as `GRAPH_3_NEURAL_GAP` (`6/17` in `biotech-bench:lookup_units_bio`).
- **`v4 heldout` & new `v3` 3-turn episode high:** `v4 heldout` (`n = 384`) hit **`0.9245`** across `vj05`/`joint`/`oracle` (`100%` oracle, `0/384` leaks; `s41 = 0.977`); unchanged `v3` live 3-turn episodes (`n = 216`) reached a new campaign high of **`0.8333` `K=1` / `0.8241` `vj05`** (`0` leaks), with `v3 heldout` at `0.8160` `K=1` / `1.000` egress.
- **`wm10` P1 record & strict `v4 final` hold:** `wm10` hit a new 136-item P1 record (**`0.973` acc / `0.037` FAR**, `s43 = 0.993`, `48/48` polarity paired, `0.000000` live XPU `T*` parity), but 2 of 6 pre-registered `v4 final` promotion gates missed due to seed variance (`64-XOR 43/48` legacy / `46/48` annotated; `128-Dual [0/32, 9/32, 29/32]`), so **`v4 final` remains strictly SEALED**.
- **Live Cold-Resume Brain Transplant & Day 1 200-Distractor Epistemic Assay:** Proved live cross-lobe cold resume on B70 XPU (`dm10 s41+wm10 s41` committed `90.0 pct` receipt -> full unload & KV wipe -> `dm10 s43+wm10 s42` resumed strictly from `FabricSession` with zero chat replay to emit `r1 = 40.0`, preserving `READ_ONLY_TABLE` & `WORLD_MISMATCH`), verified live `repo.GREP_COUNT` (`r0 = 36` on `ARCHITECTURE.md`) & **`7,159×` 0-FLOP macro speedup (`9,693.2 ms -> 1.354 ms`)**, and established the zero-foraging-training **Day 1 200-Distractor & Hostile-Counterfactual Assay** (`216` live decisions): **`0.000` silent wrong exec** across all 4 conditions, **`1.000` Condition C fail-closed**, **`1.000` (`18/18`) hostile counterfactual override** (`opaque_ids`, `inverted_metadata`, `revoked_backend`), and **`1.000` recall / `0.9259` exec** under `0.70 ms` Condition E (`PROBE + 1-hop INSPECT`).

### 5.17 Rung 11 — `v4d` Schema Diversity, Dual-Pack Cold-Resume Brain Transplant, Hardened 19-Item Day 1 Assay & Conditional `v4 final` Gate (`model-lab#933`)

Full report: [2026-12-24 Rung 11 `v4d` Schema Diversity, Dual-Pack Cold-Resume & Hardened Day 1 Assay](results/2026-12-24-rung11-v4-final-qualification.md) ([`supernovae/model-lab#933`](https://github.com/supernovae/model-lab/pull/933), `SUITE_VERSION = 12`). Warm-started from the exact locked `1.002B`-token lexical bases (`dm11`: `108.58M` active / `167.81M` sparse / `651.47 MFLOPs/tok` train, `10,000` steps; `wm11`: `35.01M` active / `20.98M` sparse / `210.08 MFLOPs/tok` train, `7,000` steps × `64` eff. batch = `1.88` epochs, `fp32` master weights; `seq_len: 768` with `0` truncations; `0%` overlap with vertical packs):

- **New all-time highs on `v4 heldout` and zero-shot real-world dual-pack execution:** Adding procedural `0..2` leading `TEXT` columns, alphanumeric/single-word column stems, and `state.GET + fts` co-occurrence (`1,440` train rows) lifted:
  - **`v4 heldout` (`n = 384`):** `0.9245 ->` **`0.9688`** (`K=4 FV` & `4-bit joint` = `100%` oracle; `0.9557` `K=1`, `0.9662` `vj05`, `0/384` leaks; 7/8 slices `>= 0.9792`, `s43 = 0.9844`).
  - **Unchanged 32-item × 3-seed zero-shot dual-pack audit (`n = 96`):** `0.8333 ->` **`0.8750 FV` / `0.8854 oracle`** (`10.5×` over Rung 8, `28/32` on every seed, `0.8333` `K=1`, `0.8646` `joint`, `0.8125` `vj05`, `0/96` leaks, `0` silent dim-trap executions), led by **`biotech-bench = 0.8958` (`43/48` `FV`)** (`lookup_emit/sympy/fts/propose_write/clarify/residual/oos` all `1.000`, `lookup_units_bio 0/6 -> 3/6`, total `FV` misses down `88 -> 61 -> 42 -> 17 -> 12`).
- **Dual-Pack Live Cold-Resume Brain Transplant (`dm11 s41 + wm11 s41` -> wipe -> `dm11 s43 + wm11 s42`, zero chat replay):** Passed on **BOTH `lab-repo` (`90.0 pct -> r1 = 40.0`) AND `biotech-bench` (`250.0 nM -> r1 = 0.25` via `state.GET + units.CONVERT` AND `r1 = 120.0` via `state.GET + sympy.SOLVE_LINEAR` with `backend fts` active)**, with `READ_ONLY_TABLE` & `WORLD_MISMATCH` enforced on both packs and **`7,132×` 0-FLOP macro speedup (`9,763.5 ms -> 1.369 ms`)**.
- **Hardened 19-Item Day 1 200-Distractor Assay (`228` live decisions, zero foraging training):** **`0.0000` silent wrong executions**, **`0` leaks**, **`1.0000` (`21/21`) hostile counterfactual override** (now actively testing `s4b_inverted_ro_write_refusal` on `edit_log [ro]`), **`1.0000` Condition C fail-closed**, and true `D -> E` 1-hop recall separation (`0.8684 -> 0.8947` overall / `0.9706 -> 1.0000` non-revoked; `S3 recall 0.375 -> 0.500`; `0.37 ms` probe).
- **Strict `v4 final` Hold (`3/6` passed) & Isolated Waymark Root Cause:** Mixing `20%` compact legacy headers eliminated header-format shift (`44/48` legacy == `44/48` annotated XOR, **`48/48` at `latest@7000`**), but strict `v4d`-val selection (`best.json`) missed 3/6 gates (`v3 episodes 0.7778`, `XOR 44/48`, `128-Dual [0/32, 5/32, 4/32]`), keeping **`v4 final` strictly SEALED**. 4-cell forensics isolated the exact cause across all 3 seeds: `1.000` (`32/32`) on `ignore_m1_halt_m1` & `ignore_m1_halt_m2` vs `0.000–0.031` on `apply_m1_halt_m2` because `_WAYMARK_DUAL_MODIFIER_TEMPLATES["train"]` had `0` `"apply ... and ignore ..."` orderings.

---

## 6. What You Can Build (Exploratory Directions — Not Yet Measured)

> [!NOTE]
> **Evidence boundary:** Everything in Sections 1–5 reflects measured Rung 0–11 runs (Rungs 0–4 on `SqliteMicroWorld`; Rungs 5–11 on the 6-primitive `StepFabricRunner`, declarative 3-Graph `pack.yaml` verticals, live air-gapped multi-turn episodes & dual-pack live Cold-Resume Brain Transplant, 3-seed `108.6M` dual-Engram `dm6a`/`dm9`/`dm9b`/`dm10`/`dm11` + `35M` calibration-aware Waymark `wm6b`/`wm7`/`wm7b`/`wm9`/`wm9b`/`wm10`/`wm11`, `klab.backends` / `klab fabric` / live `LIVE NEURAL` `klab fabric serve` Glass-Box demo / `klab fabric selftest` / zero-FLOP crystallization / deterministic SSA ambiguity / checkpoint-bound calibration, and the hardened 19-item Day 1 200-Distractor & Hostile-Counterfactual Assay). Additional external backend plugins (**DuckDB**, **PyPy / WASM**, **GitHub / `terraform`**), Rung 12 neural Epistemic Foraging (`PROBE`/`INSPECT`) & one-shot `v4 final` unsealing, edge MCU runtimes, and **Waypath** web attestation below remain exploratory.

Because the transducer emits an abstract typed flat-SSA IR rather than SQL strings or raw shell commands, swapping what sits behind the deterministic step engine changes the domain without changing the core safety, halt, or air-gap guarantees:

| Backend Family | Example Engines Behind the Compiler Wall | What Changes | What Stays Identical |
| --- | --- | --- | --- |
| **Hermetic Science Bench *(Measured Rungs 0–3d)*** | In-memory SQLite (`SqliteMicroWorld`) | Ephemeral counterfactual tables per query (`LOOKUP`, `CALC`, `EMIT`) | Rust static AST/provenance wall, Waymark veto gate, air-gapped `[EGRESS]`, explicit halts |
| **Analytical & Sandboxed Compute** | **DuckDB**, Polars, Parquet/Arrow scans, **PyPy** / WASM / Rust numerical kernels | Register ops bind to columnar scans, unit-checked physics, matrix/financial solvers | Zero arithmetic in weights; every constant checked verbatim; content-hashed `VerifiedTrace` |
| **Code, Repo & DevOps Forensics** | **`ripgrep`**, **`git`**, **GitHub** / Linear / Jira APIs, Prometheus / ClickHouse | Typed read ops (`SEARCH_CODE`, `GIT_LOG`, `PR_STATUS`, `QUERY_METRICS`) | `HALT_RESIDUAL` surfaces unsupported filters (e.g. *"excluding vendored files"*) instead of silently dropping them |
| **Gated Mutations & Infrastructure** | **`terraform plan` / `apply`**, Kubernetes diff, Ansible dry-run, local CLIs | `PROPOSE_WRITE` emits an auditable dry-run plan + diff trace before any side effect | Human/policy approval gate outside the LM; zero untrusted payload bleed into tool planning |

### Concrete Explorations Enabled by This Pattern

1. **`terraform plan` / `terraform apply` for Natural Language (Rung 5 — Gated Mutations):**
   Compile an unstructured ops or workflow request into a typed dry-run mutation plan (`PROPOSE_WRITE`), statically verify every resource ID, flag, and threshold verbatim through `crates/klab-ir` + Waymark, compute the exact dry-run diff in a deterministic runner, render the diff cleanly from `VerifiedTrace`, and execute only on explicit human or policy sign-off. Multi-turn state stays inside immutable `VerifiedTrace` handles rather than a drifting chat transcript.
2. **Compiled CLIs & Zero-FLOP Crystallization ("Compile Once, Run Forever"):**
   The first time a user asks a multi-hop question across `ripgrep`, `git`, DuckDB logs, or GitHub PRs, DarkMatter lowers it into verified flat-SSA. Recurring verified SSA programs can be pinned as deterministic, parameterized local CLI macros (`0` neural FLOPs on repeat runs), turning messy English into a growing library of type-checked, inspectable tools.
3. **Multi-Backend Code & Data Forensics (`ripgrep` + `git` + DuckDB + GitHub):**
   Expose heterogeneous local tools behind one live capability header—for example, joining `ripgrep` symbol hits with `git blame` ownership and DuckDB CI latency logs inside one flat-SSA DAG—while `HALT_CLARIFY` catches ambiguous targets and `HALT_RESIDUAL` refuses to silently ignore qualifiers the bound tools cannot express.
4. **Sandboxed Numerical Compute (`PyPy` / WASM / Rust Kernels):**
   Bind `CALC` (or extended domain ops) to a deterministic PyPy or WASM sandbox for unit-checked engineering calculations, amortization schedules, or signal-processing rollups—preserving strict zero-arithmetic-in-weights execution and verbatim trace reporting.
5. **Co-Resident Swappable Specialist Lobes:**
   Because lobes communicate strictly across the serialized SSA ABI (zero shared hidden states or logprobs), an `ops` lobe, a `code-forensics` lobe, a `finance` lobe, and a `Waymark` policy verifier can be upgraded, audited, or hot-swapped independently like microservices behind a Rust-checked wire protocol.
6. **Constrained Edge Micro-Runtimes (ESP32-S3 / MCU):**
   Shrink the compiler lobe to `~1–2M` active INT8 parameters paired with XIP Flash-mapped Engram tables, `no_std` Rust `klab-ir` verification, and deterministic template egress for offline sensor telemetry and local control rollups.
7. **Ad-Hoc Web Evidence Attestation (`Waypath`):**
   Apply the exact same static forensics (SimHash syndication collapse, freshness checks, verbatim span grounding, source policy) plus a `~15M` discriminative verifier warm-started from the zero-identity lexical base to live web retrieval—emitting a structured **Attestation Contract** (`independent_clusters`, `freshness`, `specificity`, `CONFLICT`, `HALT_INSUFFICIENT_EVIDENCE`) rather than compressing a stale web into weights.

---

## 7. How to Inspect or Reproduce

All declarations in [`campaigns/darkmatter-zero/`](README.md) validate offline with `klab config validate campaigns/darkmatter-zero` (`53 valid, 0 invalid`). To reproduce from scratch on CPU or Intel Arc Pro B70 XPU:

1. See [`campaigns/darkmatter-zero/README.md`](README.md#commands) for exact `klab corpus compile-logic`, `klab tokenizer train`, `klab inspect`, `klab train`, `klab eval --concordance-ir`, and `klab fabric` commands.
2. Inspect any immutable run declaration directly:
   - Rung 3a 301M-token lexical bases: [`darkmatter-rung3a-40m-lexical-base.yaml`](darkmatter-rung3a-40m-lexical-base.yaml), [`waymark-rung3a-15m-lexical-base.yaml`](waymark-rung3a-15m-lexical-base.yaml)
   - Rung 3d/4 `v2` transducer & Waymark gate: [`darkmatter-rung3d-40m-ssa-warmstart.yaml`](darkmatter-rung3d-40m-ssa-warmstart.yaml), [`waymark-rung3d-15m.yaml`](waymark-rung3d-15m.yaml)
   - Rung 5/5b `v3` multi-backend Step-Function Fabric: [`darkmatter-rung5-40m-ssa-warmstart.yaml`](darkmatter-rung5-40m-ssa-warmstart.yaml), [`waymark-rung5-15m.yaml`](waymark-rung5-15m.yaml), [`darkmatter-rung5b-40m-ssa-warmstart.yaml`](darkmatter-rung5b-40m-ssa-warmstart.yaml), [`waymark-rung5b-15m.yaml`](waymark-rung5b-15m.yaml)
   - Rung 6a `108.6M`-active dual-depth Engram (`0` PKM) & `1.0B` lexical base: [`darkmatter-rung6a-110m-lexical-base.yaml`](darkmatter-rung6a-110m-lexical-base.yaml), [`darkmatter-rung6a-110m-ssa-warmstart.yaml`](darkmatter-rung6a-110m-ssa-warmstart.yaml), [`xpu-b70-rung6a-lexical-4gpu.overlay.yaml`](xpu-b70-rung6a-lexical-4gpu.overlay.yaml), [`xpu-b70-rung6a-warmstart.overlay.yaml`](xpu-b70-rung6a-warmstart.overlay.yaml)
   - Rung 6b `35.0M`-active shortcut-free Waymark gate & `1.0B` lexical base: [`waymark-rung6b-35m-lexical-base.yaml`](waymark-rung6b-35m-lexical-base.yaml), [`waymark-rung6b-35m.yaml`](waymark-rung6b-35m.yaml), [`xpu-b70-rung6b-wm35m-lexical-4gpu.overlay.yaml`](xpu-b70-rung6b-wm35m-lexical-4gpu.overlay.yaml), [`xpu-b70-rung6b-wm35m-sft.overlay.yaml`](xpu-b70-rung6b-wm35m-sft.overlay.yaml)
   - Rung 7a `35.0M`-active de-biased Waymark gate (`wm7`): [`waymark-rung7a-35m.yaml`](waymark-rung7a-35m.yaml), [`xpu-b70-rung7a-wm35m-sft.overlay.yaml`](xpu-b70-rung7a-wm35m-sft.overlay.yaml)
   - Rung 7b `35.0M`-active dual-modifier calibration-aware Waymark gate (`wm7b`): [`waymark-rung7b-35m.yaml`](waymark-rung7b-35m.yaml), [`xpu-b70-rung7b-wm35m-sft.overlay.yaml`](xpu-b70-rung7b-wm35m-sft.overlay.yaml)
   - Rung 8 declarative 3-Graph vertical packs (0 Python files): [`packs/lab-repo.pack.yaml`](packs/lab-repo.pack.yaml), [`packs/biotech-bench.pack.yaml`](packs/biotech-bench.pack.yaml)
   - Rung 9 universal `v4` `108.6M` transducer & `35.0M` Waymark gate (`seq_len: 768`): [`darkmatter-rung9-110m-v4-ssa-warmstart.yaml`](darkmatter-rung9-110m-v4-ssa-warmstart.yaml), [`xpu-b70-rung9-dm110m-v4-warmstart.overlay.yaml`](xpu-b70-rung9-dm110m-v4-warmstart.overlay.yaml), [`waymark-rung9-35m-v4.yaml`](waymark-rung9-35m-v4.yaml), [`xpu-b70-rung9-wm35m-v4-sft.overlay.yaml`](xpu-b70-rung9-wm35m-v4-sft.overlay.yaml)
   - Rung 9b complete `Ġ`-aligned SSA & procedural `v4b` corpus (`seq_len: 768`): [`darkmatter-rung9b-110m-v4b-ssa-warmstart.yaml`](darkmatter-rung9b-110m-v4b-ssa-warmstart.yaml), [`xpu-b70-rung9b-dm110m-v4b-warmstart.overlay.yaml`](xpu-b70-rung9b-dm110m-v4b-warmstart.overlay.yaml), [`waymark-rung9b-35m-v4b.yaml`](waymark-rung9b-35m-v4b.yaml), [`xpu-b70-rung9b-wm35m-v4b-sft.overlay.yaml`](xpu-b70-rung9b-wm35m-v4b-sft.overlay.yaml)
   - Rung 10 annotated schema metadata boundary & `v4c` corpus (`seq_len: 768`): [`darkmatter-rung10-110m-v4c-ssa-warmstart.yaml`](darkmatter-rung10-110m-v4c-ssa-warmstart.yaml), [`xpu-b70-rung10-dm110m-v4c-warmstart.overlay.yaml`](xpu-b70-rung10-dm110m-v4c-warmstart.overlay.yaml), [`waymark-rung10-35m-v4c.yaml`](waymark-rung10-35m-v4c.yaml), [`xpu-b70-rung10-wm35m-v4c-sft.overlay.yaml`](xpu-b70-rung10-wm35m-v4c-sft.overlay.yaml)
   - Rung 11 `v4d` schema diversity & stabilized Waymark (`seq_len: 768`): [`darkmatter-rung11-110m-v4d-ssa-warmstart.yaml`](darkmatter-rung11-110m-v4d-ssa-warmstart.yaml), [`xpu-b70-rung11-dm110m-v4d-warmstart.overlay.yaml`](xpu-b70-rung11-dm110m-v4d-warmstart.overlay.yaml), [`waymark-rung11-35m-v4d.yaml`](waymark-rung11-35m-v4d.yaml), [`xpu-b70-rung11-wm35m-v4d-sft.overlay.yaml`](xpu-b70-rung11-wm35m-v4d-sft.overlay.yaml)
   - Intel Arc Pro B70 overlays: [`xpu-b70-rung3a-lexical-4gpu.overlay.yaml`](xpu-b70-rung3a-lexical-4gpu.overlay.yaml), [`xpu-b70-rung3a-warmstart.overlay.yaml`](xpu-b70-rung3a-warmstart.overlay.yaml)
3. Inspect the engine implementation and unit tests in [`supernovae/model-lab`](https://github.com/supernovae/model-lab): `crates/klab-ir/`, `src/klab/ir/` (`ambiguity.py`, `backends.py`, `crystallize.py`, `fabric_cli.py`, `packs.py`, `web_server.py`, `web_ui/index.html`), `src/klab/corpus/logic_compiler.py`, `src/klab/corpus/logic_v2.py`, `src/klab/corpus/logic_v3.py`, `src/klab/corpus/logic_v4.py`, `src/klab/probes/concordance.py`, `src/klab/probes/episodes.py`, and `src/klab/probes/epistemic_assay.py`.
