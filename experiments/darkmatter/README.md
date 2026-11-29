# DarkMatter ("Dark Matter 2.25B")

DarkMatter is a **60.35B-parameter hybrid decoder** with a **2.23B dense compute trunk** (`1.92B` active parameters per token), trained from scratch with [Kybern Model Lab](https://github.com/supernovae/model-lab) on four Intel Arc Pro B70 cards (`4 × 32 GiB` VRAM) inside a strict `84 GiB` systemd host RAM budget (`MemoryMax=84G`, `MemorySwapMax=0`) and a fast NVMe scratch volume.

Like its namesake, most of DarkMatter's parameter mass sits outside the dense attention/FFN compute path: **18.12B** in GPU-sharded `ultramem_v2` Tucker-core Product-Key Memory tables and **40.00B** in NVMe-backed `tiered_nvme` Engram lexical tables, giving a 2.25B-class dense FLOP budget the parametric capacity of a 60B model.

**Defined, not trained.** Declarations load and inspect cleanly with Kybern Model Lab (`klab inspect --explain`); no pretraining or cooldown run has started yet. See [STATUS.md](STATUS.md) for current readiness and hardware preflight checks.

## Model Card

| Field | Specification |
| --- | --- |
| **Model name** | DarkMatter (`darkmatter`, "Dark Matter 2.25B") |
| **Total parameters** | `60,345,143,744` (`60.35B`, verified by `klab inspect`) |
| **Active parameters / token** | `1,923,872,192` (`1.92B` active per token; `~2.23B` dense trunk + untied embeddings + 1-block MTP + sparse adapters) |
| **Dense trunk** | 26 layers, `hidden_dim: 2304`, `ffn_dim: 6400` (multiples of 256 for Xe2 XMX tiles), `num_heads: 36`, `num_kv_heads: 9` (`head_dim: 64`, 4:1 GQA), `vocab_size: 131072` (untied), `rms_norm_eps: 1e-6` |
| **Multi-Token Prediction** | 1-block dense MTP head (`model.mtp_heads: 1`, `mtp_loss_weight: 0.15`) predicting `x_{t+2}` from `concat(RMSNorm(h_t), RMSNorm(embed(x_{t+1})))`, reusing the chunked output head (`output_head_chunk_tokens: 2048`) and supporting lossless greedy self-speculative decoding (`klab generate --mtp-draft`) |
| **Product-Key Memory (`ultramem_v2`)** | `18,119,393,280` parameters (`18.12B`) across blocks `[4, 8, 12, 16, 20, 24]`: 2 heads, `key_dim: 64`, `num_subkeys: 2048` (`4.19M` slots/layer), `top_m: 32`, `top_k: 32`, `tucker_rank: 4`, `value_dim: 720`, sharded across 4 XPU ranks in `bf16` (`8.44 GiB` weights + `24 MiB` FP32 sparse row-wise Adagrad state per card) |
| **Engram lexical memory (`tiered_nvme`)** | `40,000,169,216` parameters (`40.00B`) at Block 2: orders `[2, 3]`, 8 hash heads (16 distinct prime tables), `memory_dim: 128`, `fp8_e4m3_rowscale` on NVMe (`39.00 GiB` total including FP32 sparse Adagrad state) via `O_DIRECT` with async CPU lookahead prefetch and one `16.04 GiB` Rank-0 Zipfian Hot Cache (`0 GiB` device VRAM) |
| **Attention** | Stage 1 pretraining: compiled GQA `dense` (`implementation: flex`) at `4,096` tokens. Cooldown: weight-identical GQA `local_selected` (`block_size: 64`, `window_size: 2048`, `selected_blocks: 32`, `selector: mean_key`) at `32,768` tokens with YaRN RoPE scaling (`original_max_seq_len: 4096`) |
| **Optimizer & precision** | Hybrid `muon_adamw` (`peak: 0.02`, `adamw_lr: 0.0004`, `state_dtype: bf16`), `runtime.master_weight_dtype: bf16_sr`, `runtime.parallel.mode: zero2` across 4× B70, `activation_checkpointing: {enabled: true, strategy: ffn_only}` in Stage 1 |
| **Schedule** | Warmup-Stable-Decay (`optimizer.lr_schedule: wsd`): 2,000-step warmup then indefinite peak LR up to `300B` tokens (`524,288` tokens/update), with branchable `1 - sqrt(t / T_decay)` cooldowns (`--wsd-decay-tokens 15000000000`) |
| **Data pipeline** | Sealed `uint16` reference token mixture ordered by `sequence_order: {kind: semantic_knn}` (multi-core LSH + greedy NN-TSP) and offline Rho-1 selective token weighting (`klab data score-rho1 --keep-fraction 0.70 --min-weight 0.15`, `training.token_loss_weighting: rho1`) |
| **Target hardware** | 4× Intel Arc Pro B70 (`32 GiB` VRAM each), `84 GiB` systemd host RAM limit, PCIe Gen4/Gen5 NVMe scratch volume (`>= 200 GiB` free for Engram NVMe store + incremental checkpoints) |

## Files

- [`model.yaml`](model.yaml): the 60.35B hybrid model section (`2.23B` dense + MTP + `18.12B` `ultramem_v2` + `40.00B` `tiered_nvme` Engram).
- [`attention-flex.yaml`](attention-flex.yaml): Stage 1 compiled GQA `flex` attention (`4,096` context).
- [`attention-local-selected.yaml`](attention-local-selected.yaml): Stage 2 cooldown GQA `local_selected` sparse attention with YaRN RoPE scaling (`32,768` context).
- [`context-32k.yaml`](context-32k.yaml): `model.max_seq_len: 32768` override for cooldown runs.
- [`optimizer.yaml`](optimizer.yaml): hybrid `muon_adamw` WSD optimizer (`lr_schedule: wsd`, `state_dtype: bf16`, `sparse_row_adagrad` for Engram).
- [`pretrain.yaml`](pretrain.yaml): Stage 1 WSD pretraining section (`4,096` tokens, `zero2`, `bf16_sr`, `ffn_only`, `rho1` weighting, up to `300B` tokens).
- [`cooldown-32k.yaml`](cooldown-32k.yaml): branchable `15B`-token WSD cooldown + `32,768`-token context promotion section.
- [`paths.example.yaml`](paths.example.yaml): template for local tokenizer, mixture, NVMe Engram store, `sizing.json`, and run-store paths. Copy outside Git and fill in before composing.

## Memory & Storage Footprint (`klab inspect --explain`)

Computed statically from declarations via `klab inspect --explain` (no hardware measurements yet):

- **Per-card resident weights (4× B70 `zero2`, `bf16_sr`):** `12.58 GiB` (`4.15 GiB` dense + MTP + adapters, `8.44 GiB` sharded `ultramem_v2`, `0.00 GiB` Engram)
- **Per-card optimizer state (`muon_adamw` `bf16` + local sparse Adagrad):** `1.37 GiB`
- **Host RAM (Rank 0 Zipfian Hot Cache + init bitmap):** `16.04 GiB` (well within `MemoryMax=84G`)
- **NVMe backing store (`fp8_e4m3_rowscale` weights + FP32 row-wise Adagrad):** `39.00 GiB`
- **Planner note:** Lab's `reference-v2` planner conservatively prices BF16 activations at 4 bytes/element and estimates `38.43 GiB` per card, so `pretrain.yaml` and `cooldown-32k.yaml` set `runtime.memory.estimate_policy: observe` while keeping the spill guard active by default. Run `klab stage ... --through warmup` on the 4× B70 box to record real peak VRAM and throughput before launching the full pretraining budget.

## Run It

`$R` is this directory (`experiments/darkmatter`) and `$WORK` is a directory on fast NVMe storage outside Git.

### 1. Prepare Mixture, Engram Sizing & Rho-1 Scores

1. Build your sealed `uint16` reference mixture with `sequence_order: {kind: semantic_knn}` so semantically related documents pack into adjacent context windows.
2. Measure corpus n-gram frequencies so the `16.0 GiB` Rank-0 Zipfian Hot Cache pre-populates the hottest rows:

```sh
klab data engram-sizing "$WORK/prepared" \
  --config "$WORK/pretrain.yaml" \
  --output "$WORK/engram_sizing.json"
```

3. Score the prepared token cache once offline with a small reference model (e.g. 340M dense BF16 on XPU) to write `loss_weights.fp16.npy`:

```sh
klab data score-rho1 \
  --prepared-root "$WORK/prepared" \
  --ref-checkpoint "$WORK/ref-340m" \
  --keep-fraction 0.70 \
  --min-weight 0.15
```

### 2. Compose & Stage Pretraining (WSD Stable Phase)

Copy `paths.example.yaml` to `$WORK/paths.yaml`, fill in your local paths and measured counts, then compose and inspect:

```sh
klab config compose "$R/pretrain.yaml" \
  model="$R/model.yaml" \
  attention="$R/attention-flex.yaml" \
  optimizer="$R/optimizer.yaml" \
  "$WORK/paths.yaml" \
  --output "$WORK/pretrain.yaml"

klab inspect "$WORK/pretrain.yaml" --explain
klab stage "$WORK/pretrain.yaml" --through warmup --runtime intel-arc
```

When Lab spawns the four XPU ranks (`device_index: 0`, `secondary_device_indices: [1, 2, 3]`), it automatically exports `ZE_AFFINITY_MASK` per rank together with `CCL_ZE_CACHE_OPEN_IPC_HANDLES=0`, `CCL_SYCL_ALLREDUCE_TMP_BUF=1`, `CCL_SYCL_REDUCE_SCATTER_TMP_BUF=1`, `UR_L0_ENABLE_RELAXED_ALLOCATION_LIMITS=1`, and `TORCHINDUCTOR_COMPILE_THREADS=1`.

### 3. Branch a 32k WSD Cooldown from Any Verified Checkpoint

At any point during stable pretraining (for example 50B, 150B, or 285B tokens), branch an independent `15B`-token `1 - sqrt(t / T_decay)` cooldown that simultaneously extends context from `4,096` to `32,768` tokens with YaRN and `local_selected` attention:

```sh
klab config compose "$R/cooldown-32k.yaml" \
  model="$R/model.yaml" \
  attention="$R/attention-local-selected.yaml" \
  "$R/context-32k.yaml" \
  "$WORK/paths-32k.yaml" \
  --output "$WORK/cooldown-32k.yaml"

klab train "$WORK/cooldown-32k.yaml" \
  --promote "$WORK/runs/PRETRAIN_RUN_ID/checkpoints/CHECKPOINT" \
  --wsd-decay-tokens 15000000000 \
  --runtime intel-arc
```

### 4. Generate with MTP Self-Speculative Decoding

Once a checkpoint is trained, use the built-in MTP head for lossless greedy self-speculative decoding:

```sh
klab generate RUN_ID --prompt "$PROMPT" --max-new-tokens 256 --mtp-draft --json
klab speculation RUN_ID --mtp-draft --max-new-tokens 64 --repeats 3
```
