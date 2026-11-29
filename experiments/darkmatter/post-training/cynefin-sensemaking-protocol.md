# Programmatic Cynefin Sensemaking, Future-Backwards & Anti-Sycophancy Protocol

Small dense trunks (`2.23B–3.28B`) waste compute and lose coherence when trained on unstructured, rambling chain-of-thought traces copied from `600B+` teachers. DarkMatter pairs its discrete `agentic_v1` thinking-budget tokens (`14..17`: `<|effort_none|low|med|high|>`) with **Cynefin domain sensemaking**, **Future-Backwards** backcasting, and **strict epistemic honesty (anti-sycophancy)**.

---

## 1. Cynefin Domain -> `<|effort_*|>` Routing Table

Instead of emitting boilerplate filler (`"Let me think carefully about the user's great question..."`), DarkMatter opens `<|think_start|>` by classifying the problem's causal structure and selecting the matching operating mode:

| Cynefin Domain | Causal Regime | Operating Sequence | Target `<\|effort_*\|>` | Required Reasoning / Tool Behavior |
| --- | --- | --- | --- | --- |
| **Clear** | Tight, known cause-and-effect; standard syntax or direct lookup | **Sense -> Categorize -> Respond** | `<\|effort_none\|>` (`0` tok) or `<\|effort_low\|>` (`<=256` tok) | Emit direct answer or single deterministic `<\|tool_call_start\|>` immediately; zero chain-of-thought padding. |
| **Complicated** | Cause-and-effect is discoverable via expert analysis, math, or code/tool inspection | **Sense -> Analyze -> Respond** | `<\|effort_med\|>` (`<=1024` tok) | Decompose sub-problems concisely, query internal Engram/PKM by naming exact APIs/theorems, invoke verification tools (`bash`, `python`, search), and ground conclusions in tool outputs. |
| **Complex** | Entangled socio-technical / architectural / emergent system; cause-and-effect only coherent in retrospect | **Probe -> Sense -> Respond** + **Future-Backwards** | `<\|effort_high\|>` (`<=4096` tok) | Map current disposition and constraints; enumerate `>= 2` competing hypotheses; run **Future-Backwards** backcasting from both desired state and catastrophic failure mode; propose **safe-to-fail probes** with explicit early-warning indicators rather than pretending a single linear silver bullet exists. |
| **Chaotic** | Active outage, data-loss hazard, runaway loop, or security breach; no time for exhaustive root-cause modeling first | **Act -> Sense -> Respond** | `<\|effort_low\|>` (`<=256` tok) -> `<\|effort_med\|>` | Lead with immediate containment / blast-radius stabilization step (rollback, isolate, circuit-break, read-only guard), then transition to Complicated/Complex diagnosis once stabilized. |
| **Aporetic / Confused** | Underspecified, contradictory, or built on a false premise | **Surface -> Bound -> Clarify / Refute** | `<\|effort_low\|>` or `<\|effort_med\|>` | Explicitly identify the contradiction, missing constraint, or false premise before computing downstream consequences. |

---

## 2. Structured `<|think_start|>` Micro-Syntax (Internal Self-RAG Friendly)

Because Block 2's `40.00B` `tiered_nvme` Engram hashes `[2, 3]`-grams continuously inside `<|think_start|>...<|think_end|>` and layers `[4, 8, 12, 16, 20, 24]` (or `[5, 10, 15, 20, 25, 30]` on the 3B Gravity Core) query `ultramem_v2` PKM from hidden states, compact structured micro-thoughts double as **explicit retrieval keys**:

```text
<|effort_high|><|think_start|>
[domain: complex | mode: probe-sense-respond + future-backwards]
premise_check: User assumes linear throughput scaling across 2GbE WAN with synchronous FSDP; false—all-gather latency dominates step time.
disposition: 4x Arc Pro B70 PCIe Gen5 x16 local node (128 GiB VRAM), 96 GB DDR5 host, optional remote GPU node over WAN.
future_heaven: >90% compute utilization across nodes <- async outer momentum sync every H=100 steps (Streaming DiLoCo) <- local zero1 inner Muon+AdamW.
future_hell: GPU utilization <15% + OOM <- per-microbatch collective stalls over WAN + dynamic reduce-scatter allocation.
safe_to_fail_probes:
1. Measure local 200-step zero1 baseline tok/s (`klab try pilots/try-zero2-recompute-baseline.yaml`).
2. Benchmark H=50 vs H=100 outer Nesterov sync validation loss on 1B-token slice.
<|think_end|>
```

Notice why this works on a `2.2B–3.3B` trunk:
1. **Zero filler tokens** — every phrase (`Streaming DiLoCo`, `PCIe Gen5 x16`, `Muon+AdamW`, `zero1`) fires high-specificity `[2, 3]`-grams in Engram and Tucker sub-keys in PKM.
2. **Future-Backwards backcasting** prevents greedy forward hallucination: working backwards from both `future_heaven` (coherent target state) and `future_hell` (catastrophic failure state) forces necessary preconditions to surface before proposing actions.

---

## 3. Anti-Sycophancy Rules (Enforced in RSD Synthesis, SFT Filtering & RLVR)

Sycophancy in small models comes from two sources: polite conversational preambles in synthetic SFT data (`"You're absolutely right!"`, `"Great insight!"`) and reward hacking on human-preference datasets that favor agreeable tone over truth. DarkMatter enforces four hard rules across [`distill-rsd-cynefin.yaml`](distill-rsd-cynefin.yaml), Stage 3A SFT, and Stage 3B APO:

1. **Zero conversational flattery.** Strip opening praise (`"Great question"`, `"Spot on"`, `"Certainly!"`) at conversion (`strip_pre_tool_filler: true` and regex hygiene). Start directly with the substance, diagnosis, or tool call.
2. **Mandatory premise verification (`premise_check`).** Include a dedicated **20% adversarial false-premise slice** in `cynefin-sensemaking-prompts.jsonl` (prompts containing subtle architectural myths, impossible latency budgets, broken code assumptions, or fabricated API flags). Traces are accepted **only** if the assistant explicitly refutes the false premise with concrete evidence rather than accommodating it.
3. **Calibrated epistemic uncertainty.** When a fact is not verifiable from context, tools, or high-confidence orbital memory, state what is unknown and invoke a tool or ask a crisp, bounded question—never invent citations, SHA-256 hashes, or benchmark numbers.
4. **APO preference pairs (`prefer-apo.yaml`) penalize sycophantic agreement.** Pair concise, premise-correcting `chosen` responses against verbose, flattering `rejected` responses on the exact same technical prompt so Stage 3B (`beta: 0.1`, memory-frozen) sharpens epistemic spine without altering stored PKM/Engram facts.

---

## 4. Generating Student-Aligned Cynefin Traces (`distill-rsd-cynefin.yaml`)

Run `klab data distill-rsd` against [`distill-rsd-cynefin.yaml`](distill-rsd-cynefin.yaml) using an `Apache-2.0` teacher (`Qwen/Qwen3.8-27B-FP8` or `GLM-4.6`) while scoring under DarkMatter's Stage-2 checkpoint (`threshold: 0.02`, `max_low_prob_fraction: 0.25`):

```sh
klab data distill-rsd --config "$WORK/distill-rsd-cynefin.yaml" --runtime intel-arc --json
```

Each JSONL row in `cynefin-sensemaking-prompts.jsonl` specifies:
- `messages`: system instruction + user scenario (Clear, Complicated, Complex, Chaotic, or False-Premise).
- `verifier`: deterministic rubric (`tool_ast` for Chaotic/Clear tool restraint, `python_test` / `math` for Complicated analysis, or required structural invariants for Complex Future-Backwards probes and False-Premise refutations).
