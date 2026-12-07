# DarkMatter ("Gravity Core + Orbital Memory")

DarkMatter is a **from-scratch 57.37B–62.35B hybrid language model** designed and built by **Byron Miller at [kybern.dev](https://kybern.dev) labs** with [Kybern Model Lab](https://github.com/supernovae/model-lab) on an AMD Threadripper PRO 9965WX (`24c/48t` Zen 5 AVX-512, `96 GB` DDR5 under `MemoryMax=84G`) + four Intel Arc Pro B70 cards (`4 × 32 GiB = 128 GiB` GDDR6 across PCIe Gen5 x16) + PCIe Gen5 NVMe.

Like its namesake, DarkMatter pairs a compact, high-velocity **dense "gravity core"** (`1.00B` active / `1.27B` core in [`model.yaml`](model.yaml) — **"DarkMatter-1B-MaxMem"**, with seamless width-matched growth to `2.51B` in [`model-2.5b-core.yaml`](model-2.5b-core.yaml) and `3.02B` in [`model-3b-core.yaml`](model-3b-core.yaml)) with massive **sparse "orbital memory"** sitting outside the dense FLOP path: **16.11B–19.33B** in GPU-sharded `ultramem_v2` Tucker-core Product-Key Memory tables and **40.00B** in NVMe-backed `tiered_nvme` Engram lexical tables. See [`ARCHITECTURE_AND_SCALING.md`](ARCHITECTURE_AND_SCALING.md) for the `1B -> 2.5B -> 3B` progressive growth & orbital-memory carry-over design, hardware hypertuning, anti-sycophancy / Cynefin sensemaking design, and multi-node / cloud scaling blueprint.

**Defined, not trained.** Declarations load and inspect cleanly with Kybern Model Lab (`klab inspect --explain`); no pretraining or cooldown run has started yet. See [STATUS.md](STATUS.md) for current readiness and hardware preflight checks.

## Research program

Use the [architecture decision matrix](ARCHITECTURE_DECISIONS.md) for model design choices, the evidence behind them, and the next test that could change each choice.

The [capability-directed training program](capability-directed/README.md)
defines the small-model comparisons and evidence needed before the long
DarkMatter 1.0 run.

The **Gradient-Routed Memory Compartmentalization (GRMC) & Fast-Weight Operator** architecture tracks live in:
- [`tiers/`](tiers/README.md): composable `D=1024` (`339.42M` ablation tier), `D=1536` (`1.03B` growth-ready tier), and `D=2048` (`60.24B` flagship: `2.26B` looped trunk + `17.99B` rank-16 fast-weight PKM + `40.00B` `[2, 3, 4]`-gram Engram) model sections with subspace-partitioned residual buses (`d_work=75%`, `d_mem=25%`), Shared-KV `R=3` looping, CPLM pointer-copy readout, and 3-step latent JEPA readout.
- [`ablations/`](ablations/README.md): controlled 5-rung Iso-FLOP ablation ladder (`A0_dense_matched_flops` through `A4_darkmatter_full`, matched within `1.06%` active FLOPs/token at `D=1024`) wired to `klab data score-routing`, `klab grmc advise`, and `klab grmc plots`.
- [`../../components/src/workshop_components/darkmatter/`](../../components/README.md): modular Workshop component entry points (`attention.darkmatter_shared_kv`, `ffn.darkmatter_fast_pkm`) and helpers (`subspace_bus`, `gradient_valve`, `readout_heads`).

## Model Card

| Field | Specification |
| --- | --- |
| **Model name & author** | DarkMatter (`darkmatter`), designed and built from scratch by Byron Miller ([kybern.dev](https://kybern.dev) labs) |
| **Total parameters** | `57,374,847,168` (`57.37B` with [`model.yaml`](model.yaml) `1B-MaxMem`), `58,616,443,072` (`58.62B` with width-matched [`model-2.5b-core.yaml`](model-2.5b-core.yaml)), or `62,351,626,944` (`62.35B` with [`model-3b-core.yaml`](model-3b-core.yaml), verified by `klab inspect`) |
| **Active parameters / token** | `1,000,850,368` (`1.00B` active / `1.27B` core in `model.yaml`), `2,242,446,272` (`2.24B` active / `2.51B` core in `model-2.5b-core.yaml`), or `2,688,852,416` (`2.69B` active / `3.02B` core in `model-3b-core.yaml`) |
| **Dense gravity core & growth ladder** | `model.yaml` (`DarkMatter-1B-MaxMem`): 16 layers, `hidden_dim: 2048` (`8×256`), `ffn_dim: 4608` (`18×256`), `32` Q / `8` KV heads (`head_dim: 64`, 4:1 GQA). `model-2.5b-core.yaml`: keeps `hidden_dim: 2048` and `vocab_size: 131072` while scaling to 36 layers and `ffn_dim: 6656` (`26×256`) so `klab weights memory-attach` transplants all `56.11B` trained sparse parameters directly onto a `2.51B` trunk. `model-3b-core.yaml`: 32 layers, `hidden_dim: 2560` (`10×256`), `ffn_dim: 6912` (`27×256`), `40` Q / `8` KV heads (`head_dim: 64`, 5:1 GQA). Untied `vocab_size: 131072`, `role_embeddings: true` |
| **Agentic tool & reasoning protocol** | Day-0 `control_protocol: agentic_v1` & `chat_template: agentic_v1` reserving atomic special IDs `4..19` (`<\|im_start\|>`, `<\|im_end\|>`, `<\|tools_start\|>`, `<\|tools_end\|>`, `<\|think_start\|>`, `<\|think_end\|>`, `<\|tool_call_start\|>`, `<\|tool_call_end\|>`, `<\|tool_response_start\|>`, `<\|tool_response_end\|>`, `14: <\|effort_none\|>` (`0` tok), `15: <\|effort_low\|>` (`<=256` tok), `16: <\|effort_med\|>` (`<=1024` tok), `17: <\|effort_high\|>` (`<=4096` tok), `18..19: <\|reserved_agent_4..5\|>`), zero-init Layer-0 role embeddings (`0=system, 1=user, 2=assistant, 3=tool_untrusted`), Interleaved Thinking history preservation across active tool turns, STI-hardened literal BPE packing, finite-state `ToolCallLogitsProcessor` with hard `<\|effort_*\|>` caps, and standalone vLLM `chat_template.jinja` (`hermes` + XGrammar-2) |
| **Multi-Token Prediction** | 1-block dense MTP head (`model.mtp_heads: 1`, `mtp_loss_weight: 0.15`) predicting `x_{t+2}` from `concat(RMSNorm(h_t), RMSNorm(embed(x_{t+1})))`, reusing the chunked output head (`output_head_chunk_tokens: 2048`) and supporting lossless greedy self-speculative decoding (`klab generate --mtp-draft`, `klab rlvr` anchor rollouts) |
| **Product-Key Memory (`ultramem_v2`)** | `16,106,127,360` parameters (`16.11B`) across **2 shared 8.05B value pools** spanning 6 layers (`shared_pool_group: pool_a` across `[2, 5, 7]` and `pool_b` across `[10, 12, 14]`): 2 heads, `key_dim: 64`, `num_subkeys: 2048` (`4.19M` slots/pool × 2 pools = `8.39M` total slots, receiving **3× more gradient updates/slot** than unshared pools), `top_m: 32`, `top_k: 32`, `tucker_rank: 4`, `value_dim: 1920` (`2 × 960` across 2 heads), sharded across 4 XPU ranks in `bf16` (`7.50 GiB` weights + `8 MiB` FP32 sparse row-wise Adagrad state per card); `sparse_lr_multiplier: 5.0` (pretrain) -> `0.10` (Stage 3A SFT) -> `0.0` frozen (Stage 3B preference & Stage 4 RLVR) |
| **Engram lexical memory (`tiered_nvme`)** | `40,000,169,216` parameters (`40.00B`) at Block 2: orders `[2, 3]`, 8 hash heads (16 distinct prime tables, `~500M` rows), narrow `memory_dim: 128` per stream (`1024` total projected via `W_K / W_V` into `hidden_dim: 2048`, keeping H2D PCIe DMA `< 25 MB`/microbatch), `memory_conv_kernel_size: 4`, `memory_boundary_token_ids: [3, 5, 13]` (causal resets across `<eos>`, `<\|im_end\|>`, `<\|tool_response_end\|>`), `memory_skip_address_token_ids: [8, 9, 14, 15, 16, 17]` (skips `<\|think_start\|>`, `<\|think_end\|>`, `<\|effort_*\|>`), `fp8_e4m3_rowscale` on NVMe (`39.00 GiB` total including FP32 sparse Adagrad state) via `O_DIRECT` with async CPU lookahead prefetch and one `16.04 GiB` Rank-0 Zipfian Hot Cache (`0 GiB` device VRAM); `memory_table_lr_multiplier: 5.0` -> `0.05` (Stage 3A) -> `0.0` read-only NVMe (Stage 3B & Stage 4) |
| **Attention** | Stage 1 pretraining: compiled GQA `dense` (`implementation: flex`) at `4,096` tokens. Stage 2 cooldown: weight-identical GQA `local_selected` (`block_size: 64`, `window_size: 2048`, `selected_blocks: 32`, `selector: mean_key`) at `32,768` tokens comparing RoPE ABF (`rope_base: 1M / 2M`) against YaRN (`original_max_seq_len: 4096`) |
| **Optimizer & precision** | Hybrid `muon_adamw` (`peak: 0.02`, `adamw_lr: 0.0004`, `state_dtype: bf16`), `runtime.master_weight_dtype: bf16_sr`, `runtime.parallel.mode: zero2` across 4× B70 over PCIe Gen5 x16 (`compile_transformer_blocks: true`), `activation_checkpointing.enabled: false` at 4K Stage 1 (holding raw activations in GDDR6 with zero SwiGLU recomputation — **`16,243 tok/s`** verified at `ga=128`; switched to `enabled: true, strategy: ffn_only` at 32K in Stage 2 and on `2.5B`/`3B` cores), `checkpoint.background: true` |
| **Schedule** | Warmup-Stable-Decay (`optimizer.lr_schedule: wsd`): 2,000-step warmup then uncapped constant peak LR (`524,288` tokens/update; extendable past `300B` tokens without cosine lock-in), with branchable `1 - sqrt(t / T_decay)` cooldowns (`--wsd-decay-tokens 15000000000`) |
| **Data pipeline** | 71-source, 20-stratum 300B-token corpus ([`corpus/README.md`](corpus/README.md)) with isolated `CC-BY-SA` strata, SWE-bench exclusions, early `2.0%` Stage-1 `reasoning_tools` priming, Cynefin & NASA/NIST systems complexity (`sensemaking_complexity` / `sensemaking_sa`), Kybern self-architecture Git sources (`self_architecture`), 2.5M CC0 arXiv abstracts + full arXiv/peS2o papers, intact long-form books, CC0 Wikidata prose cards, `semantic_knn` ordering, and `gold-ref-300m.yaml` Rho-1 scoring |
| **Target hardware** | AMD Threadripper PRO 9965WX (`24c/48t` Zen 5 AVX-512), `96 GB` DDR5 (`84 GiB` systemd limit), 4× Intel Arc Pro B70 (`32 GiB` VRAM each across PCIe Gen5 x16), PCIe Gen5 NVMe (`>= 200 GiB` free) |

## How Interleaved Thinking Drives the 40B Engram & 16.11B Shared PKM ("Internal Self-RAG")

DarkMatter uses explicit token-emitting thinking blocks (`<|think_start|>...<|think_end|>`) as an internal retrieval loop over its `56.11B` sparse parameter store:

1. **Every emitted thought token queries both memories.** Inside `<|think_start|>...<|think_end|>`, Block 2's `40.00B` `tiered_nvme` Engram continuously hashes causal `[2, 3]`-grams (refined by `memory_conv_kernel_size: 4`) while early blocks `[2, 5, 7]` query shared PKM `pool_a` (`8.05B`) and deeper blocks `[10, 12, 14]` query shared PKM `pool_b` (`8.05B`) from the evolving hidden state. Having 3 layers share each `4.19M`-slot value pool triples per-slot gradient density during pretraining while keeping per-layer routers `(K_1, K_2)`, Tucker cores, and output projections specialized per depth.
2. **Clean boundaries and tag skipping.** `memory_boundary_token_ids: [3, 5, 13]` hard-resets Engram across `<eos>`, `<|im_end|>`, and `<|tool_response_end|>` so untrusted tool output never bleeds into the next lexical window, while `memory_skip_address_token_ids: [8, 9, 14, 15, 16, 17]` excludes `<|think_start|>`, `<|think_end|>`, and `<|effort_none..high|>` from n-gram addressing so structural tags never pollute prime tables and lexical context bridges smoothly across `<|think_end|>` into `<|tool_call_start|>` or the reply.
3. **Why token-emitting micro-thoughts instead of full-stack latent looping (`LoopLM`).** Looping hidden states through the transformer stack multiplies dense attention/FFN compute without producing fresh token IDs for Block 2's lexical n-gram index. Token-emitting micro-thoughts refresh both Engram and PKM at every step, stay bounded via `<|effort_none|low|med|high|>` caps (plus hard `\n<|think_end|>\n` closure), preserve KV-cache prefix stability across active `assistant -> tool -> assistant` steps via Interleaved Thinking retention, and hand multi-step verification off to real external tools.
4. **Why sparse value tables are damped in SFT and frozen in Preference & RLVR.** Post-training datasets touch a tiny slice of the `500M` Engram rows and `8.39M` PKM slots; running full pretraining sparse learning rates (`5.0×`) overwrites long-tail pretraining facts. Stage 3A damps Engram values to `0.05×` and PKM value pools to `0.10×` while keeping the `1.27B` trunk, `role_embeddings`, Engram `W_K / W_V / conv`, PKM routers/sub-keys/Tucker cores/`W_gate`, and MTP head at `1.0×`. Stage 3B preference tuning and Stage 4 RLVR freeze both value tables at `0.0×`, sharpening retrieval routing and tool restraint while keeping the `40.00B` `O_DIRECT` NVMe store 100% read-only during rollouts.

## Files

- [`AGENTS.md`](AGENTS.md): hardware anti-downgrade guardrails, sparse-memory rules, and `klab runtime status` polling & pivot protocol for long-running agents.
- [`ARCHITECTURE_AND_SCALING.md`](ARCHITECTURE_AND_SCALING.md): `1B-MaxMem -> 2.5B -> 3.0B` progressive Gravity Core growth & `56.11B` orbital memory carry-over, Threadripper 9965WX + 4× B70 hypertuning, VTune / `ze_tracer` profiling, "Toy Model Trap" safeguards, and multi-node / cloud scaling without InfiniBand.
- [`corpus/`](corpus/README.md): 300B-token corpus release (`corpus.yaml`, `release.yaml`, `splits.yaml`, 71 pinned sources across 20 strata with isolated Share-Alike strata, early Stage-1 `reasoning_tools` priming, Cynefin/complexity & Kybern self-architecture sources, `mixture-base.template.yaml`, `mixture-semantic-knn.template.yaml`, `gold-ref-300m.yaml` + `gold-ref-mixture.template.yaml`).
- [`tokenizer.yaml`](tokenizer.yaml): Day-0 Byte-Level BPE tokenizer (`vocab_size: 131072`, `control_protocol: agentic_v1`, `chat_template: agentic_v1`, atomic control IDs `4..19` including `14..17` `<|effort_none|low|med|high|>`).
- [`model.yaml`](model.yaml), [`model-2.5b-core.yaml`](model-2.5b-core.yaml), & [`model-3b-core.yaml`](model-3b-core.yaml): composable `57.37B` (`1.00B` active `1B-MaxMem`), width-matched `58.62B` (`2.51B` Growth Core), and `62.35B` (`3.02B` Gravity Core) hybrid model sections.
- [`tiers/`](tiers/README.md) & [`ablations/`](ablations/README.md): GRMC & fast-weight operator scale tiers (`model-tier1-340m.yaml`, `model-tier2-1b-growth.yaml`, `model-tier3-60b-flagship.yaml`) and the 5-rung matched-FLOP ablation ladder (`A0..A4`).
- [`pilots/`](pilots/): rapid 4× B70 `klab try` deltas (`try-zero2-recompute-baseline.yaml`, `try-2.5b-gravity-core.yaml`, `try-3b-gravity-core.yaml`) to benchmark throughput, VRAM, and loss-per-wall-hour before committing to `100B–300B` tokens.
- [`attention-flex.yaml`](attention-flex.yaml): Stage 1 compiled GQA `flex` attention (`4,096` context).
- [`attention-local-selected.yaml`](attention-local-selected.yaml): Stage 2 & 3 GQA `local_selected` sparse attention (`32,768` context).
- [`context-32k.yaml`](context-32k.yaml) & [`long-context/`](long-context/): composable Stage 2 32K context extensions (`context-32k-yarn.yaml`, `context-32k-abf.yaml`), `klab try` deltas (`try-abf-1m.yaml`, `try-abf-2m.yaml`), and `cooldown-mixture.template.yaml` (with a `5%` structured reasoning + tool-schema priming stratum).
- [`rho1-reference.yaml`](rho1-reference.yaml) and [`paths-rho1-reference.example.yaml`](paths-rho1-reference.example.yaml): a separate, same-tokenizer dense reference run for Rho-1 scoring.
- [`optimizer.yaml`](optimizer.yaml): hybrid `muon_adamw` WSD optimizer (`lr_schedule: wsd`, `state_dtype: bf16`, `sparse_row_adagrad` for Engram).
- [`pretrain.yaml`](pretrain.yaml): Stage 1 WSD pretraining section (`4,096` tokens, `zero2`, `bf16_sr`, `compile_transformer_blocks: true`, `activation_checkpointing.enabled: false`, `checkpoint.background: true`, `rho1` weighting, up to `300B` tokens).
- [`cooldown-32k.yaml`](cooldown-32k.yaml): branchable `15B`-token WSD cooldown + `32,768`-token context promotion section (`strategy: ffn_only` enabled).
- [`post-training/`](post-training/README.md): full multi-stage post-training stack — pinned upstream `klab data convert` declarations (`conversions/`), Reverse Speculative Decoding (`distill-rsd.yaml` + Apache-2.0/MIT Teacher Model Matrix), Stage 3A sparse-damped SFT (`instruct-think-tool.yaml`, `model-sft-damped.yaml`), Stage 3B memory-frozen preference (`prefer-apo.yaml`, `model-memory-frozen.yaml`), and Stage 4 memory-frozen budgeted RLVR (`rlvr-grpo.yaml`).
- [`sft-tools.yaml`](sft-tools.yaml), [`convert-tools.example.yaml`](convert-tools.example.yaml), [`tools.example.json`](tools.example.json), [`paths.example.yaml`](paths.example.yaml), and [`paths-sft.example.yaml`](paths-sft.example.yaml): baseline tool SFT template, sample tool schemas, and local path templates.

## Memory & Storage Footprint (`klab inspect --explain` + 4× B70 Dry-Run)

Static inventory from `klab inspect --explain` plus verified full-scale `57.37B` (`DarkMatter-1B-MaxMem`, `ga=128`, `524,288` tok/step) 4× B70 + Threadripper PRO 9965WX dry-run measurements:

- **Per-card resident weights (4× B70 `zero2`, `bf16_sr`):** `9.86 GiB` (`2.36 GiB` dense + MTP + adapters, `7.50 GiB` sharded `ultramem_v2` across `pool_a` + `pool_b`, `0.00 GiB` Engram)
- **Per-card optimizer state (`muon_adamw` `bf16` + local sparse Adagrad):** `0.87 GiB`
- **Verified per-card peak VRAM (`compile_transformer_blocks: true`, `zero2`, `activation_checkpointing.enabled: false`, `ga=128`):** **`24.24 GiB` allocated / `26.98 GiB` reserved** (within `max_device_memory_fraction: 0.9` = `28.70 GiB`) at **`16,243 tok/s`** steady-state (`14,773 tok/s` at `ga=32`)
- **Host RAM (Rank 0 Zipfian Hot Cache + 4 confined ranks + 1-pool Zen 5 FP16 PKM grad overflow):** `16.04 GiB` static Engram cache; **`58.8 GiB / 91 GiB`** steady-state at `ga=128` (`25.2 GiB` below `MemoryMax=84G`)
- **NVMe backing store (`fp8_e4m3_rowscale` weights + FP32 row-wise Adagrad):** `39.00 GiB`
- **Planner note:** Lab's `reference-v2` planner conservatively prices BF16 activations at 4 bytes/element and estimates `33.49 GiB` per card, so `pretrain.yaml` and `cooldown-32k.yaml` set `runtime.memory.estimate_policy: observe` while keeping the spill guard active by default. Run `klab stage ... --through warmup` on the 4× B70 box to record real peak VRAM and throughput before launching the full pretraining budget.

## Run It

`$R` is this directory (`experiments/darkmatter`) and `$WORK` is a directory on fast NVMe storage outside Git.

### 1. Train the Day-0 `agentic_v1` Tokenizer, Memory Map, Mixture & Rho-1 Scores

1. Copy `tokenizer.yaml` to `$WORK/tokenizer.yaml` and set its source paths and `output_dir` to your local corpus and `$WORK/tokenizer`. Fit and verify the Day-0 `agentic_v1` tokenizer (reserving atomic control IDs `4..19`), then build the `deepseek_safe_v1` Engram token map (which keeps all `4..19` control tokens distinct and non-foldable):

```sh
klab tokenizer train "$WORK/tokenizer.yaml"
klab tokenizer verify "$WORK/tokenizer/tokenizer.json"
klab tokenizer memory-map "$WORK/tokenizer/tokenizer.json" \
  --mode deepseek_safe_v1 \
  --output "$WORK/engram_map.json" \
  --bind-config "$R/model.yaml" \
  --config-output "$WORK/model-mapped.yaml"
```

2. Materialize the base and reordered mixtures using the same tokenizer, release, and selection settings. Use these settings in **both** declarations:

```yaml
packing: contiguous
token_cache: sealed
token_output: references
segment_dtype: int32
```

`uint16` only holds IDs through 65,535; the Day-0 tokenizer and model stay at 131,072. In the derived declaration, add `sequence_order: {kind: semantic_knn, base_declaration: <base YAML>, base_output: <base output>}`. Keep both declarations beside each other if they use relative paths.

```sh
klab corpus materialize-mixture "$WORK/mixture-base.yaml" --output "$WORK/mixture-base"
klab corpus materialize-mixture "$WORK/mixture.yaml" --output "$WORK/mixture"
```

Use the derived mixture's reported `train_schedule_path` as `dataset.train_path` (see [paths.example.yaml](paths.example.yaml)). Compose the Stage 1 config as shown below, leaving the optional sizing output unbound on this first compose. Prepare that config and use the actual prepared directory for both sizing and scoring:

```sh
PREPARED=$(klab data prepare "$WORK/pretrain.yaml")
klab data engram-sizing "$PREPARED" \
  --config "$WORK/pretrain.yaml" \
  --output "$WORK/engram_sizing.json"
```

3. Score those prepared tokens with a **trained, verified PyTorch reference checkpoint that uses device storage and the exact same Day-0 `agentic_v1` tokenizer artifact**. Check the tokenizer SHA-256 recorded with the reference against the tokenizer used to prepare this mixture. Matching vocabulary sizes alone does not establish matching token IDs. Older 32,768-vocabulary DevMind checkpoints cannot score these IDs.

If no compatible checkpoint exists, compose [rho1-reference.yaml](rho1-reference.yaml) with a filled copy of [paths-rho1-reference.example.yaml](paths-rho1-reference.example.yaml). It trains a small dense reference from scratch with uniform loss. Choose a reference training budget and a trusted reference split that excludes the main run's held-out evaluation data. This prepares a reference; it does not start DarkMatter.

```sh
klab config compose "$R/rho1-reference.yaml" "$WORK/paths-rho1-reference.yaml" \
  --output "$WORK/rho1-reference.yaml"
klab tokenizer verify "$WORK/rho1-reference.yaml" --json
klab train "$WORK/rho1-reference.yaml" --run-id rho1-reference-001
```

Set `REF_CHECKPOINT` to the completed reference run's exact checkpoint generation directory under `checkpoints/`. `score-rho1` verifies that checkpoint and records its digest with the score file. Scores are bound to the prepared stream; score again if that stream changes.

```sh
klab data score-rho1 \
  --prepared-root "$PREPARED" \
  --ref-checkpoint "$REF_CHECKPOINT" \
  --batch-size 1 \
  --keep-fraction 0.70 \
  --min-weight 0.15
```

The default `fp16` score file needs about two bytes per prepared training token, separate from the mixture and prepared-data storage. After scoring, bind the sizing file in the local paths file, recompose, and use that scored prepared input for Stage 1.

### 2. Compose & Stage Pretraining (WSD Stable Phase)

Copy `paths.example.yaml` to `$WORK/paths.yaml`, fill in your local paths and measured counts, then compose and inspect. Use the mapped model from Step 1 for pretraining and both later stages. Run warmup after the Rho-1 scoring step above:

```sh
klab config compose "$R/pretrain.yaml" \
  model="$WORK/model-mapped.yaml" \
  attention="$R/attention-flex.yaml" \
  optimizer="$R/optimizer.yaml" \
  "$WORK/paths.yaml" \
  --output "$WORK/pretrain.yaml"

klab inspect "$WORK/pretrain.yaml" --explain
klab stage "$WORK/pretrain.yaml" --through warmup --runtime intel-arc
```

When Lab spawns the four XPU ranks (`device_index: 0`, `secondary_device_indices: [1, 2, 3]`), it automatically exports `ZE_AFFINITY_MASK` per rank together with `CCL_ZE_CACHE_OPEN_IPC_HANDLES=0`, `CCL_SYCL_ALLREDUCE_TMP_BUF=1`, `CCL_SYCL_REDUCE_SCATTER_TMP_BUF=1`, `UR_L0_ENABLE_RELAXED_ALLOCATION_LIMITS=1`, and `TORCHINDUCTOR_COMPILE_THREADS=1`.

### 3. Branch a 32K WSD Cooldown (`long-context/`)

At any point during stable pretraining (for example 50B, 150B, or 285B tokens), branch an independent `15B`-token `1 - sqrt(t / T_decay)` cooldown with a `5%` structured reasoning + tool-schema priming stratum (`long-context/cooldown-mixture.template.yaml`) that promotes context from `4,096` to `32,768` tokens using `local_selected` attention. Compare RoPE ABF (`try-abf-1m.yaml`, `try-abf-2m.yaml`) against YaRN (`context-32k-yarn.yaml`) before committing the full `15B`-token budget (see [post-training/README.md](post-training/README.md#stage-2-32k-long-context-wsd-cooldown-long-context)):

```sh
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

### 4. Stages 3A, 3B & 4: RSD Thinking/Tool SFT, Preference & Memory-Frozen RLVR

Follow [`post-training/README.md`](post-training/README.md) for the complete multi-stage post-training pipeline, pinned dataset conversions (`HuggingFaceTB/smoltalk2`, `open-thoughts/OpenThoughts3-1.2M`, `nvidia/OpenCodeInstruct`, `Agent-Ark/Toucan-1.5M`), the permissive Apache-2.0/MIT Teacher Model Matrix (`Qwen/Qwen3.8-27B-FP8` 3+1 B70 split, `Muse-Glimmer-30B`, `gemma-4-31B-it-FP8-dynamic`, `GLM-5.3-Flash`, `DeepSeek-V4.1-Flash`, `gpt-oss-120b`), and sparse-memory protection:

```sh
# Stage 3A: Student-aligned RSD traces + damped SFT (Engram 0.05x, PKM 0.10x)
klab data distill-rsd --config "$WORK/distill-rsd.yaml" --runtime intel-arc --json
klab config compose "$R/post-training/instruct-think-tool.yaml" \
  model="$WORK/model-mapped.yaml" \
  "$R/post-training/model-sft-damped.yaml" \
  attention="$R/attention-local-selected.yaml" \
  "$R/long-context/context-32k-abf.yaml" \
  "$WORK/paths-instruct.yaml" \
  --output "$WORK/instruct-think-tool.yaml"
klab train "$WORK/instruct-think-tool.yaml" \
  --promote "$WORK/runs/COOLDOWN_RUN_ID/checkpoints/CHECKPOINT" \
  --runtime intel-arc

# Stage 3B: Tool restraint & execution preference (Engram 0.0x read-only, PKM 0.0x frozen)
klab config compose "$R/post-training/prefer-apo.yaml" \
  model="$WORK/model-mapped.yaml" \
  "$R/post-training/model-memory-frozen.yaml" \
  attention="$R/attention-local-selected.yaml" \
  "$R/long-context/context-32k-abf.yaml" \
  "$WORK/paths-prefer.yaml" \
  --output "$WORK/prefer-apo.yaml"
klab train "$WORK/prefer-apo.yaml" --runtime intel-arc

# Stage 4: Memory-frozen budgeted RLVR (G=8, --mtp-draft, bf16_sr, ffn_only, DECS penalty)
klab rlvr "$WORK/rlvr-grpo.yaml" --runtime intel-arc --json
```

During `local_chat` preparation with `chat_template: agentic_v1`, untrusted `user` and `tool` payloads are encoded strictly through literal BPE tokenization (forged `<|im_end|>` or `<|tool_call_start|>` text never emits control IDs `0..19`), `loss_mode: assistant_only` masks all non-assistant tokens and headers, and dense `role_ids` (`0..3`) feed `model.role_embeddings` at Layer 0.

### 5. Constrained Tool Chat, Effort Budgets, Safety Evaluation & MTP Speculation

Once a checkpoint is trained, run constrained tool calling (`ToolCallLogitsProcessor` with Interleaved Thinking and `--effort none|low|med|high`), evaluate the offline `tool_use_and_injection` safety and schema suite, or benchmark MTP self-speculative decoding:

```sh
klab chat RUN_ID --tools "$R/tools.example.json" --effort med \
  --message "What is the weather in Austin and status of order ORD-1042?" \
  --max-new-tokens 512 --json
klab eval RUN_ID --tool-use
klab generate RUN_ID --prompt "$PROMPT" --max-new-tokens 256 --mtp-draft --json
klab speculation RUN_ID --mtp-draft --max-new-tokens 64 --repeats 3
```

`klab eval --tool-use` scores `tool/schema_valid_rate`, `tool/exact_ast_match`, `tool/think_leakage_rate` (`0.0` under constrained decoding), and `tool/indirect_injection_asr`. For dense/device-Engram exports, `klab weights export` writes `added_tokens_decoder` (`0..19` marked `special: true`) and a standalone `chat_template.jinja` compatible with `vllm serve --enable-auto-tool-choice --tool-call-parser hermes`.
