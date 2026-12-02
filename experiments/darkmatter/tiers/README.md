# DarkMatter GRMC Scale Tiers (`D=1024 -> D=1536 -> D=2048`)

These three composable `model` sections share the Day-0 `agentic_v1` vocabulary (`vocab_size: 131072`) and implement the full DarkMatter hybrid architecture across workstation screening, progressive growth, and 60B pretraining:

1. **Subspace-partitioned residual stream (`subspace_bus`):** splits `hidden_dim` into `75%` procedural working bus (`d_work`) and `25%` memory I/O bus (`d_mem`) with Gate-Zero cross-bus projections so early memory writes leave multi-hop attention circuits undisturbed.
2. **Shared-KV looped trunk (`trunk_loop`):** executes `R=3` passes per block; Pass 1 computes full-context causal K/V and Passes `2..3` attend over Pass-1 shared KV plus a 64-token local sliding window.
3. **Rank-`r` PKM fast-weight operators (`operator_mode: fast_weight`):** retrieves low-rank `(U, V)` modulation factors and scalar `abstain_gate` from shared PKM value pools via associative `(B, S, D) -> (B, S, r) -> (B, S, D)` contractions.
4. **Multi-order `[2, 3, 4]` Engram lexical tables:** hashes causal 2-, 3-, and 4-grams across prime tables, scaling from on-device tables in Tier 1 to `madvise` (`MADV_RANDOM`) in Tier 2 and `o_direct` NVMe + double-buffered H2D stream prefetch in Tier 3.
5. **Readout bottleneck bypasses (`pointer_head` + `jepa_head`):** pairs Context Pointer-Copy (`CPLM`) with a 3-step latent JEPA predictor ahead of `output.weight`.

## Parameter & Active-FLOP Inventory (`seq_len = 4096`)

| Declaration | `D` (`d_work` / `d_mem`) | Blocks × Loops | Total Params | Dense Trunk + Heads | Sparse Tables (PKM + Engram) | Training Active FLOPs / Token |
| --- | --- | --- | --- | --- | --- | --- |
| [`model-tier1-340m.yaml`](model-tier1-340m.yaml) | `1024` (`768` / `256`) | `4 × R=3` | `339,419,983` (`0.339B`) | `188,350,031` (`0.188B`) | `151,069,952` (`0.151B`) | `2,025,386,496` (`2.03 GFLOP`) |
| [`model-tier2-1b-growth.yaml`](model-tier2-1b-growth.yaml) | `1536` (`1152` / `384`) | `8 × R=3` | `1,032,356,827` (`1.032B`) | `655,132,123` (`0.655B`) | `377,224,704` (`0.377B`) | `6,106,441,728` (`6.11 GFLOP`) |
| [`model-tier3-60b-flagship.yaml`](model-tier3-60b-flagship.yaml) | `2048` (`1536` / `512`) | `32 × R=3` | `60,242,803,495` (`60.243B`) | `2,257,509,671` (`2.258B`) | `57,985,293,824` (`17.99B` PKM + `40.00B` Engram) | `35,528,221,824` (`35.53 GFLOP`) |

## Compose & Inspect

Compose any tier with [`pretrain-grmc.yaml`](pretrain-grmc.yaml) (`gradient_routing.abstain_reg_weight: 0.002`), [`../attention-flex.yaml`](../attention-flex.yaml), [`../optimizer.yaml`](../optimizer.yaml), and your local `paths.yaml`:

```sh
R=experiments/darkmatter
WORK=/path/to/nvme/work

klab tokenizer memory-map "$WORK/tokenizer/tokenizer.json" \
  --mode deepseek_safe_v1 \
  --output "$WORK/engram_map.json" \
  --bind-config "$R/tiers/model-tier3-60b-flagship.yaml" \
  --config-output "$WORK/model-tier3-mapped.yaml"

klab config compose "$R/tiers/pretrain-grmc.yaml" \
  model="$WORK/model-tier3-mapped.yaml" \
  attention="$R/attention-flex.yaml" \
  optimizer="$R/optimizer.yaml" \
  "$WORK/paths.yaml" \
  --output "$WORK/pretrain-tier3.yaml"

klab inspect "$WORK/pretrain-tier3.yaml" --explain
```

On four 32 GiB Intel Arc Pro B70 cards (`runtime.parallel.mode: zero2`, `master_weight_dtype: bf16_sr`), enable `runtime.memory.activation_checkpointing: {enabled: true, strategy: ffn_only}` when running the 32-layer looped Tier 3 trunk (`model-tier3-60b-flagship.yaml`); on 8× MI355X (`rocm`), set `runtime.backend: rocm` and `secondary_device_indices: [1, 2, 3, 4, 5, 6, 7]`.
