# DarkMatter: operational instructions for agents

Read the root [`AGENTS.md`](../../AGENTS.md), [`README.md`](README.md), and [`ARCHITECTURE_AND_SCALING.md`](ARCHITECTURE_AND_SCALING.md) before changing or launching any DarkMatter declaration.

DarkMatter is built to saturate an **AMD Threadripper PRO 9965WX** (`24c/48t` Zen 5 AVX-512, `96 GB` DDR5 under `MemoryMax=84G`), **four Intel Arc Pro B70 cards** (`4 × 32 GiB = 128 GiB` GDDR6 across PCIe Gen5 x16), and **PCIe Gen5 NVMe**—and to scale outward over Ethernet or ConnectX-7 RDMA without assuming an H100/NVLink pod.

## 1. Do not downgrade hardware-tuned execution settings

Agents trained primarily on CUDA/H100/NVLink examples often try to "simplify" unfamiliar XPU, PCIe, or tiered-memory levers. Keep these settings intact unless a measured `klab runtime tune` or `klab try` run on the target machine beats them:

1. **Xe2 XMX tile geometry & compiled attention:** keep `hidden_dim`, `ffn_dim`, and width-matched growth settings aligned (`hidden_dim: 2048 = 8×256` and `ffn_dim: 4608 = 18×256` in `model.yaml`, scaling to `ffn_dim: 6656 = 26×256` in `model-2.5b-core.yaml`) with `head_dim: 64`. Keep `attention.implementation: flex` in Stage 1 (`4,096` tokens) and `local_selected` in Stage 2 (`32,768` tokens). Before changing attention settings on a new driver or backend, measure with `klab runtime attention CONFIG --json` and `klab runtime tune CONFIG`.
2. **PCIe Gen5 x16 sharding & recompute balance:** keep `runtime.parallel.mode: zero2`, `runtime.compile_transformer_blocks: true`, `runtime.master_weight_dtype: bf16_sr`, and `checkpoint.background: true`. On the `1.00B`-active `DarkMatter-1B-MaxMem` trunk (`model.yaml`) at `4,096` context (`pretrain.yaml`), keep `activation_checkpointing.enabled: false` so each 32 GiB B70 holds raw activations in GDDR6 without recomputing SwiGLU blocks (verified on `4 × 32 GiB` B70s at `ga=128`: **`16,243 tok/s`**, `24.24 GiB` allocated / `26.98 GiB` reserved VRAM per card, `58.8 / 91 GiB` DDR5 RAM); switch `activation_checkpointing: {enabled: true, strategy: ffn_only}` on when promoting to `32,768` context in Stage 2 (`cooldown-32k.yaml`) or when training the `2.51B` (`model-2.5b-core.yaml`) or `3.02B` (`model-3b-core.yaml`) Gravity Cores on 32 GiB cards. Do not disable `compile_transformer_blocks` on Stage 1 or switch `zero2` back to `zero1` on 32 GiB cards.
3. **2-Pool Shared PKM + Threadripper Zen 5 + Gen5 NVMe Engram pipeline:** keep `shared_pool_group: pool_a` / `pool_b` (`num_subkeys: 2048`, `value_dim: 1920` = `16.11B` across 6 layers so each of the `8.39M` slots receives 3× more gradient updates) and keep narrow Engram rows (`memory_dim: 128` × 8 hash heads = `1024`, `< 25 MB` H2D PCIe DMA/microbatch) with `memory_storage: tiered_nvme`, `memory_storage_dtype: fp8_e4m3_rowscale`, `memory_io_mode: o_direct`, `memory_prefetch_lookahead: true`, `memory_prefetch_workers: 8`, and `memory_hot_cache_gib: 16.0`. Do not switch `o_direct` to buffered I/O (which bloats the Linux page cache under `MemoryMax=84G`) or shrink the 16 prime tables (`40.00B` parameters) to fit Engram into GPU VRAM.
4. **Scaling across more B70s, ConnectX-7, or cloud nodes:** follow [`ARCHITECTURE_AND_SCALING.md`](ARCHITECTURE_AND_SCALING.md)—keep dense parameters replicated (`zero1` or outer DiLoCo sync over Ethernet/RDMA), shard `ultramem_v2` PKM slots across ranks, and place a node-local `O_DIRECT` NVMe Engram copy on each host. Benchmark the actual interconnect with `klab stage --through warmup` before launching a long run.

## 2. Keep training open-ended and protect sparse memory

1. **Warmup-Stable-Decay (`lr_schedule: wsd`):** Stage 1 runs at constant peak learning rate after warmup (`wsd_decay_steps` unset) so training is never artificially capped at `300B` tokens if loss continues to drop. Always fork `1 - sqrt(t / T_decay)` cooldown branches (`--resume ... --wsd-decay-tokens 15000000000`) into separate run IDs while preserving the main WSD trunk checkpoints.
2. **Stage-specific sparse learning rates:**
   - **Stage 1 & 2 (pretrain & 32K cooldown):** `sparse_lr_multiplier: 5.0` (`ultramem_v2`) and `memory_table_lr_multiplier: 5.0` (`tiered_nvme` Engram) so rare long-tail facts write briskly.
   - **Stage 3A (`post-training/instruct-think-tool.yaml`):** damp PKM values to `0.10` and Engram tables to `0.05` while keeping the dense core, `role_embeddings`, routers, sub-keys, Tucker cores, and adapters at `1.0×`.
   - **Stage 3B & Stage 4 (`prefer-apo.yaml`, `rlvr-grpo.yaml`):** freeze PKM and Engram value tables (`0.0` / `freeze_memory_tables: true`) so preference and RLVR updates sharpen reasoning, tool restraint, and memory routing without overwriting pretraining knowledge.
3. **Thinking & boundary token rules:** keep `memory_boundary_token_ids: [3, 5, 13]` (`<eos>`, `<|im_end|>`, `<|tool_response_end|>`) and `memory_skip_address_token_ids: [8, 9, 14, 15, 16, 17]` (`<|think_start|>`, `<|think_end|>`, `<|effort_none..high|>`) unchanged across every stage.
4. **Student-aligned distillation & clean licensing:** generate reasoning and Cynefin sensemaking traces through `klab data distill-rsd` (`post-training/distill-rsd.yaml`, `post-training/distill-rsd-cynefin.yaml`) rather than raw teacher SFT. Keep Share-Alike corpus strata (`*_sa`) isolated from the default Apache-2.0-compatible release unless the owner explicitly opts in.

## 3. Poll status, advisories, and pivot points during long runs

Every long phase (`train`, `stage`, `score-rho1`, `engram-sizing --output`, `distill-rsd`, `rlvr`) emits live status inspectable with one command:

```sh
klab runtime status "$RUN_ID_OR_PATH" --runs-dir "$WORK/runs" --json
```

When monitoring a multi-hour or multi-week phase:

- **Verify liveness before reporting:** if `state` is `NO_PROGRESS` (or `stale_heartbeat` appears in `advisories`), say so immediately with the snapshot age; never report a stale `"running"` file as active training.
- **Act on `warn` advisories before changing configs:**
  - `throughput_degradation`: check PCIe/NVMe contention, thermals, or competing host processes.
  - `engram_hot_cache_thrash` (`hit_rate < 60%`): verify Zipfian hot-row seeding (`klab data engram-sizing --hot-rows-limit`) or raise `memory_hot_cache_gib` / `memory_prefetch_workers` within `MemoryMax=84G`.
  - `checkpoint_sync_overhead`: confirm `checkpoint.background: true` is active.
  - `pkm_slot_collapse` or `grad_norm_spike`: inspect recent batches and router health (`ultramem_v2/layer_*/top1_slot_share`) before altering optimizer settings.
  - `low_accept_rate` / `high_surprisal_rejection` (RSD) or `zero_advantage_collapse` / `post_solution_overthinking` (RLVR): tune `--mode interactive`, prompt difficulty, or `overthinking_penalty_weight` as suggested in `recommended_action`.
- **Evaluate `pivot` advisories with the owner:**
  - At `wsd_branch_milestone` (`25%`, `50%`, `75%`, `100%`), `validation_loss_plateau`, or `sparse_coadaptation_check` (`val_expand_rms >= 0.15`), export a stripped dense checkpoint (`klab weights export --strip-sparse-memory`) and run `klab probe` on both the full hybrid checkpoint and the core-only checkpoint to verify the dense Gravity Core is strengthening alongside PKM and Engram. Report the metrics, ETA, and branch options to the owner before branching a cooldown or changing the mixture.
