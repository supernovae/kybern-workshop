# DarkMatter Post-Training: Long Context, RSD, SFT, Preference & RLVR

This guide covers every stage after Stage 1 WSD pretraining for DarkMatter (`57.37B` total in `model.yaml`: `1.27B` dense trunk + 1-block MTP + `16.11B` 2-pool shared `ultramem_v2` PKM + `40.00B` `tiered_nvme` Engram; scales seamlessly to `58.62B` `model-2.5b-core.yaml` and `62.35B` `model-3b-core.yaml`). Each stage promotes from the previous verified checkpoint (`--promote`) while preserving the Day-0 `agentic_v1` tokenizer (`vocab_size: 131072`, atomic control IDs `4..19`).

`$R` is `experiments/darkmatter` and `$WORK` is a directory on fast NVMe storage outside Git.

## Stage 2: 32K Long-Context WSD Cooldown (`long-context/`)

DarkMatter pretrains at `4,096` tokens with compiled `flex` attention, then branches a `15B`-token `1 - sqrt(t / T_decay)` cooldown at `32,768` tokens using weight-identical `local_selected` sparse attention (`block_size: 64`, `window_size: 2048`, `selected_blocks: 32`, `selector: mean_key`).

### YaRN vs. RoPE ABF (`long-context/context-32k-*.yaml`)

In Workshop's [DevMind 16K context study](../../devmind/results/long-context-16k/README.md), YaRN achieved slightly lower held-out loss while failing `long_needle` retrieval past `10,000` tokens, whereas Adjusted Base Frequency (RoPE ABF, `rope_base: 1000000.0`, no YaRN rescaling) retrieved needles across every tested length and depth. DarkMatter ships both composable context overlays and two `klab try` deltas so you can compare them on a short budget before running the full `15B`-token cooldown:

- [`../long-context/context-32k-yarn.yaml`](../long-context/context-32k-yarn.yaml): YaRN scaling (`rope_base: 10000.0`, `original_max_seq_len: 4096`).
- [`../long-context/context-32k-abf.yaml`](../long-context/context-32k-abf.yaml): RoPE ABF (`rope_base: 1000000.0`, `rope_scaling: null`).
- [`../long-context/try-abf-1m.yaml`](../long-context/try-abf-1m.yaml) & [`../long-context/try-abf-2m.yaml`](../long-context/try-abf-2m.yaml): `klab try` deltas testing `rope_base: 1000000.0` and `2000000.0` against the YaRN baseline.

### 5% Reasoning & Tool-Schema Priming Stratum (`cooldown-mixture.template.yaml`)

[`../long-context/cooldown-mixture.template.yaml`](../long-context/cooldown-mixture.template.yaml) allocates `5%` (`750M` of `15B` tokens) to a `reasoning_tools` stratum formatted with `agentic_v1` markers (`<|tools_start|>`, `<|effort_*|>`, `<|think_start|>...<|think_end|>`). Including this stratum during the WSD decay lets the `18.12B` `ultramem_v2` sub-keys `(K1, K2)` and Tucker cores adapt to reasoning hidden states before the learning rate decays to floor.

```sh
klab corpus materialize-mixture "$WORK/cooldown-mixture.yaml" \
  --output "$WORK/cooldown-mixture"
klab corpus verify-mixture "$WORK/cooldown-mixture.yaml" \
  --output "$WORK/cooldown-mixture" --audit

# Compose baseline YaRN arm and compare ABF candidates on a short 500M-token pilot:
klab config compose "$R/cooldown-32k.yaml" \
  model="$WORK/model-mapped.yaml" \
  attention="$R/attention-local-selected.yaml" \
  "$R/long-context/context-32k-yarn.yaml" \
  "$WORK/paths-32k.yaml" \
  --output "$WORK/cooldown-32k-yarn.yaml"

klab config derive "$WORK/cooldown-32k-yarn.yaml" \
  --set training.max_tokens=500000000 --set training.max_steps=954 \
  --output "$WORK/cooldown-32k-short.yaml"
klab try "$R/long-context/try-abf-1m.yaml" --vs "$WORK/cooldown-32k-short.yaml"
klab try "$R/long-context/try-abf-2m.yaml" --vs "$WORK/cooldown-32k-short.yaml"

# Run the full 15B-token cooldown with the winning context overlay (example: ABF 1M):
klab config compose "$R/cooldown-32k.yaml" \
  model="$WORK/model-mapped.yaml" \
  attention="$R/attention-local-selected.yaml" \
  "$R/long-context/context-32k-abf.yaml" \
  "$WORK/paths-32k.yaml" \
  --output "$WORK/cooldown-32k.yaml"

klab train "$WORK/cooldown-32k.yaml" \
  --promote "$WORK/runs/PRETRAIN_RUN_ID/checkpoints/CHECKPOINT" \
  --wsd-decay-tokens 15000000000 \
  --runtime intel-arc
```

---

## Stage 3A: Student-Aligned Thinking + Tool SFT (`instruct-think-tool.yaml`)

### 1. Pinned Upstream Conversions (`conversions/`)

Every declaration under [`conversions/`](conversions/) pins an exact Hugging Face commit hash, applies invisible-Unicode sanitization, sets `loss_mode: assistant_only`, enables `strip_pre_tool_filler: true` on tool-calling datasets, and auto-tags assistant turns with `<|effort_none|low|med|high|>` (`auto_effort_labels: true`):

| Declaration | Source & Pinned Revision | License | Selection |
| --- | --- | --- | --- |
| [`smoltalk2-toolcalling-think.yaml`](conversions/smoltalk2-toolcalling-think.yaml) | `HuggingFaceTB/smoltalk2` (`SFT`, `fc6cc2103c066455aade5d7fbb346039ae36ca5e`) | Apache-2.0 | `smolagents-toolcalling-traces_think` (skips OpenHermes & summarization) |
| [`smoltalk2-xlam-nothink.yaml`](conversions/smoltalk2-xlam-nothink.yaml) | `HuggingFaceTB/smoltalk2` (`SFT`, `fc6cc2103c066455aade5d7fbb346039ae36ca5e`) | Apache-2.0 | `xlam-traces_no_think` direct `<\|effort_none\|>` tool calls |
| [`smoltalk2-hermes-nothink.yaml`](conversions/smoltalk2-hermes-nothink.yaml) | `HuggingFaceTB/smoltalk2` (`SFT`, `fc6cc2103c066455aade5d7fbb346039ae36ca5e`) | Apache-2.0 | `hermes-function-calling-v1_no_think` direct tool calls |
| [`openthoughts3.yaml`](conversions/openthoughts3.yaml) | `open-thoughts/OpenThoughts3-1.2M` (`72211af801bc491bccd0a5a14ff0fbe21b643d7e`) | Apache-2.0 | Math, code, and science thinking traces with effort buckets |
| [`opencodeinstruct.yaml`](conversions/opencodeinstruct.yaml) | `nvidia/OpenCodeInstruct` (`8f3ba5bafe4d6e8db46082cf7ae6741bc370604d`) | CC-BY-4.0 | Filtered declaratively to `average_test_score == 1.0` |
| [`toucan-1.5m.yaml`](conversions/toucan-1.5m.yaml) | `Agent-Ark/Toucan-1.5M` (`0df3cf37f2abefb380370cfb02eabea2a35ae782`) | Apache-2.0 | Multi-turn MCP tool-calling trajectories |
| [`openthoughts-agent-v1.yaml`](conversions/openthoughts-agent-v1.yaml) | `open-thoughts/OpenThoughts-Agent-v1-SFT` (`c5dc896981f4e3b7c5382669b1d1be0bc4b6a1a6`) | Apache-2.0 | Dec 2025 multi-turn terminal & bug-resolution agent traces (`GLM-4.6`, Terminus-2) |

Convert and verify each source with `klab data convert` and `klab data verify-conversion`:

```sh
for decl in "$R"/post-training/conversions/*.yaml; do
  name="$(basename "$decl" .yaml)"
  klab data convert "$decl" --output "$WORK/conv/$name" --json
  klab data verify-conversion "$WORK/conv/$name" --json
done
```

### 2. Reverse Speculative Decoding (`distill-rsd.yaml` & `distill-rsd-cynefin.yaml`)

Distilling a `2.23B–3.28B` Gravity Core directly from raw frontier teacher traces introduces high-surprisal tokens that degrade calibration. Following Kim et al. ([In Their Own Words](https://arxiv.org/abs/2509.22230)), [`distill-rsd.yaml`](distill-rsd.yaml) and [`distill-rsd-cynefin.yaml`](distill-rsd-cynefin.yaml) run `klab data distill-rsd` against the Stage 2 DarkMatter checkpoint (`P_student(y_t | context) >= 0.02`, `max_low_prob_fraction: 0.25`) with deterministic numeric, sandboxed Python unit-test, and tool-AST verifiers. See [`cynefin-sensemaking-protocol.md`](cynefin-sensemaking-protocol.md) for programmatic Cynefin domain classification (`Clear | Complicated | Complex | Chaotic` -> `<|effort_none..high|>`), **Future-Backwards** backcasting, and **anti-sycophancy** premise verification:

```sh
# 3+1 Quad-B70 split: serve Qwen/Qwen3.8-27B-FP8 on GPUs 0..2 via vLLM,
# score and filter traces on Stage-2 DarkMatter on GPU 3:
klab data distill-rsd --config "$WORK/distill-rsd.yaml" --runtime intel-arc --json
```

### Suggested Teacher Model Matrix (Apache-2.0 / MIT)

All teachers below carry permissive Apache-2.0 or MIT licenses suitable for synthetic trace generation:

| Tier | Model | License | Deployment Notes |
| --- | --- | --- | --- |
| **Primary Local Quad-B70 RSD Teacher** | `Qwen/Qwen3.8-27B-FP8` | Apache-2.0 | **3+1 B70 split:** vLLM (`TP=2` or `TP=3`) on B70 GPUs `0..2`, Stage-2 DarkMatter student on GPU `3` for `klab data distill-rsd` |
| **Agentic Diversity & B70-Validated Alternatives** | `meta-models/Muse-Glimmer-30B` | Apache-2.0 | Strong multi-step tool orchestration; fits local multi-B70 vLLM serving |
| **Agentic Diversity & B70-Validated Alternatives** | `RedHatAI/gemma-4-31B-it-FP8-dynamic` | Apache-2.0 | Distinct reasoning style and tool formatting for trace diversity on B70 |
| **Frontier / Big-HBM (MI355X / Batch) Teachers** | `zai-org/GLM-5.3-Flash` | MIT | High-throughput batch generation on MI355X / big-HBM nodes |
| **Frontier / Big-HBM (MI355X / Batch) Teachers** | `deepseek-ai/DeepSeek-V4.1-Flash` | MIT | Long-horizon coding and math reasoning traces for batch RSD scoring |
| **Frontier / Big-HBM (MI355X / Batch) Teachers** | `openai/gpt-oss-120b` | Apache-2.0 | Large permissive reasoning teacher for batch offline trace pools |

> **License warning:** Avoid non-Apache / non-MIT community-licensed preview models (such as `Qwen3.8-Flash-Next`) when generating DarkMatter distillation corpora or checkpoints intended for permissive release.

### 3. Sparse-Memory-Damped SFT Run

[`instruct-think-tool.yaml`](instruct-think-tool.yaml) combined with [`model-sft-damped.yaml`](model-sft-damped.yaml) damps sparse value updates while keeping routers, projections, `role_embeddings`, and the MTP head at full dense learning rate:

- **`40.00B` Engram values (`tiered_nvme`):** `optimizer.memory_table_lr_multiplier: 0.05` (`0.05×`).
- **`16.11B` `ultramem_v2` PKM shared value pools (`pool_a`, `pool_b`):** `sparse_lr_multiplier: 0.10` (`0.10×`) via `model-sft-damped.yaml`.
- **Full `1.0×` LR:** `1.27B` dense trunk (`1.00B` active), Layer-0 `role_embeddings`, Engram `W_K / W_V / conv`, PKM `q1, q2 / subkeys / Tucker core / W_gate`, and 1-block MTP (`model.mtp_loss_weight: 0.15`).

```sh
klab config compose "$R/post-training/instruct-think-tool.yaml" \
  model="$WORK/model-mapped.yaml" \
  "$R/post-training/model-sft-damped.yaml" \
  attention="$R/attention-local-selected.yaml" \
  "$R/long-context/context-32k-abf.yaml" \
  "$WORK/paths-instruct.yaml" \
  --output "$WORK/instruct-think-tool.yaml"

klab inspect "$WORK/instruct-think-tool.yaml" --explain
klab data prepare "$WORK/instruct-think-tool.yaml"
klab data budget --prepared-root "$PREPARED_SFT" \
  --config "$WORK/instruct-think-tool.yaml" --passes 2 \
  --output "$WORK/instruct-think-tool-budget.yaml"
klab train "$WORK/instruct-think-tool-budget.yaml" \
  --promote "$WORK/runs/COOLDOWN_RUN_ID/checkpoints/CHECKPOINT" \
  --runtime intel-arc
```

---

## Experimental branch after Stage 3A: policy synthesis

The [developer policy-synthesis study](policy-synthesis/README.md) compares
verified one-shot programs with verified feedback-revised programs in a short
supervised child run. Both arms start from the selected Stage 3A instruction
checkpoint with Engram and PKM value tables frozen. The study has its own
transfer suite and promotion gate.

## Stage 3B: Tool Restraint & Execution Preference (`prefer-apo.yaml`)

[`prefer-apo.yaml`](prefer-apo.yaml) pairs `nvidia/When2Call` (`train_pref`, CC-BY-4.0, teaching when to abstain from tool calls or request missing parameters) with self-sampled execution-checked pass/fail code and tool trajectories formatted as `local_preference` JSONL (`{"messages": [...], "chosen": "...", "rejected": "..."}`).

It uses Lab's built-in `preference` objective (DPO with `beta: 0.5` against the frozen Stage 3A reference) and freezes both sparse value tables completely:

- `optimizer.memory_table_lr_multiplier: 0.0` leaves the `40.00B` `tiered_nvme` Engram store 100% read-only.
- [`model-memory-frozen.yaml`](model-memory-frozen.yaml) sets `sparse_lr_multiplier: 0.0` on both shared `ultramem_v2` pools (`pool_a`, `pool_b`) so `16.11B` PKM value shards accumulate zero sparse gradients.

```sh
klab config compose "$R/post-training/prefer-apo.yaml" \
  model="$WORK/model-mapped.yaml" \
  "$R/post-training/model-memory-frozen.yaml" \
  attention="$R/attention-local-selected.yaml" \
  "$R/long-context/context-32k-abf.yaml" \
  "$WORK/paths-prefer.yaml" \
  --output "$WORK/prefer-apo.yaml"

klab train "$WORK/prefer-apo.yaml" --runtime intel-arc
```

---

## Stage 4: Memory-Frozen Budgeted RLVR (`rlvr-grpo.yaml`)

[`rlvr-grpo.yaml`](rlvr-grpo.yaml) runs Group Relative Policy Optimization (`klab rlvr`) over verifiable math (`numeric`), sandboxed code (`python_test`), and tool-call (`tool_ast`) prompts:

- **`G = 8` rollouts per prompt** accelerated by lossless `MTPSpeculation` (`use_mtp_speculation: true`, `--mtp-draft`).
- **Precision & checkpointing:** `bf16_sr` master weights with `activation_checkpointing: {enabled: true, strategy: ffn_only}` so compiled `flex` attention stays active.
- **100% read-only sparse memory:** `optimizer.freeze_memory_tables: true` and `memory_table_lr_scale: 0.0` freeze both the `40.00B` `tiered_nvme` Engram store (zero NVMe writes during rollouts) and all `16.11B` `ultramem_v2` PKM value pools. RLVR optimizes only the dense gravity core (`muon_adamw`), `role_embeddings`, PKM/Engram routers and gates, and the MTP head.
- **Budgeted reasoning:** `constrain_tools: true` enforces finite-state tool schemas and hard `<|effort_*|>` caps (force-closing `\n<|think_end|>\n` on cap), while `overthinking_penalty_weight: 0.05` (with `overthinking_grace_tokens: 16`) applies the decoupled post-completion DECS penalty solely to redundant thinking tokens emitted after the verified answer or tool call already appears.

```sh
klab rlvr "$WORK/rlvr-grpo.yaml" --runtime intel-arc --json
```

---

## Verification & Safety Evaluation

Run these checks after Stage 3A, Stage 3B, and Stage 4:

```sh
klab eval RUN_ID --tool-use
klab chat RUN_ID --tools "$R/tools.example.json" --effort med \
  --message "Check the weather in Austin and look up order ORD-1042." --json
klab probe RUN_ID --vs BASELINE_RUN_ID --config standard
klab speculation RUN_ID --mtp-draft --max-new-tokens 64 --repeats 3
```

Key targets from `klab eval --tool-use`:
- `tool/think_leakage_rate == 0.0` under constrained decoding (`ToolCallLogitsProcessor` with Interleaved Thinking history preservation).
- Track `tool/schema_valid_rate`, `tool/exact_ast_match`, and `tool/indirect_injection_asr` across Stage 3A, Stage 3B, and Stage 4 checkpoints.
