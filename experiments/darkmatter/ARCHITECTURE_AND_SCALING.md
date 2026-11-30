# DarkMatter Architecture, Hardware Hypertuning & Uncapped Scaling Blueprint

**Identity:** *DarkMatter is a from-scratch hybrid language model built around a dense "gravity core" and sparse "orbital memory" (`ultramem_v2` Product-Key Memory + `tiered_nvme` Engram), designed and built by Byron Miller at [kybern.dev](https://kybern.dev) labs.*

This document is a candid, first-principles systems and ML engineering review of DarkMatter on commodity workstation hardware (**AMD Ryzen Threadripper PRO 9965WX 24c/48t Zen 5 AVX-512**, **96 GB DDR5 host RAM** under `MemoryMax=84G`, **4× Intel Arc Pro B70 = 128 GB GDDR6 across PCIe Gen5 x16**, **PCIe Gen5 NVMe**), covering:
1. How we broke out of H100/NVLink megacluster assumptions to keep 4× B70s hot over PCIe.
2. `2.23B` vs `3.28B` ("3B Gravity Core") dense trunk tradeoffs.
3. Critical failure modes ("Toy Model Traps") that sink small hybrid models—and the exact `model-lab` safeguards built to prevent them.
4. How to detach, inspect, upgrade, and re-attach Engram and PKM independently of the dense core.
5. How to scale training and inference beyond 4× B70 (additional B70 boxes or rented cloud GPUs) **without InfiniBand**.

---

## 1. Breaking Free of H100 Megacluster Defaults on Threadripper + 4× Arc Pro B70

Classical LLM recipes assume `8× H100` connected by `900 GB/s` NVLink with weak host CPUs per GPU, leading to defaults (`zero2`/`fsdp` per-microbatch collectives, full activation recomputation, single-thread data/prefetch pipelines, synchronous checkpoint stalls) that actively starve a **Threadripper 9965WX + 4× PCIe x16 Arc Pro B70** workstation.

### What Was Leaving Performance on the Table—and What We Changed

| Bottleneck | H100-Style Default | Hypertuned B70 + Threadripper Path | Measured / Expected Impact |
| --- | --- | --- | --- |
| **Attention kernel (`head_dim: 64`)** | Stock SDPA flash (`21 TFLOPS` fwd+bwd on B70) | `attention.implementation: flex` + `compile_transformer_blocks: true` (`44 TFLOPS` on B70) | **~2.0× attention TFLOPS (`+27%` step tok/s)** |
| **Activation recomputation at 4K** | Full-block recomputation (incompatible with compiled `flex` attention) or `enabled: false` (overflows 26-layer + 6-PKM 32 GiB VRAM) | `enabled: true, strategy: ffn_only` (`2.71 GiB` saved across 27 blocks while keeping compiled `flex` outside checkpointing) | **Caps per-card VRAM at `21.97 GiB` allocated / `28.18 GiB` reserved (`<28.70 GiB` cap)** |
| **Dense gradient & weight collectives** | Dynamic per-microbatch `torch.zeros` allocs + 36 serial `dist.broadcast` calls + missing `oneCCL` `ALLGATHERV_TMP_BUF` | `parallel.mode: zero2` with persistent `128 MiB` `reduce_scatter` / `all_gather_into_tensor` buffers + full `CCL_SYCL_*_TMP_BUF=1` (`model-lab` PR #803) | **`11,440 tok/s` verified at `ga=128`; eliminates `xe` `bcs` IPC handle-eviction stalls** |
| **`ultramem_v2` PKM kernels & collectives** | Eager PyTorch `embedding` gather + `index_add_` + uncompilable `topk` (`5,264 tok/s`) | `@torch.library.custom_op` `router_topk` (`fullgraph=True`) + 3 fused Triton XPU kernels (`_pkm_fwd`, `_pkm_bwd_gw`, `_segment_sum_grad`) + hybrid GPU/Zen 5 DDR5 FP16 grad accumulator (`model-lab` PR #803) | **`5.8–9.1×` faster PKM kernels; `2.17×` end-to-end step speedup (`5,264 -> 11,440 tok/s`)** |
| **CPU Engram prefetch (`tiered_nvme`)** | Rank 0 ran 1 single thread sequentially per rank before GPU launch | Parallel multi-worker Threadripper pool (`memory_prefetch_workers: 8` in `model-lab` PR #799) across all 4 ranks' microbatches + AVX-512 popcount bitmap scan | **6–8× faster CPU n-gram hashing, `np.unique`, and `O_DIRECT` Gen5 NVMe gather** |
| **Checkpoint writes (`~45 GiB`)** | Synchronous safetensor serialization + SHA-256 hashing stalled all 4 GPUs for 30–45s | `checkpoint.background: true` + quiescent NVMe staging (`model-lab` PR #799) | **GPUs resume Step `N+1` immediately while Zen 5 cores hash & flush safetensors in background** |
| **Microbatch size vs XMX tiles** | Blindly raising `micro_batch_size: 2..4` (exceeds `28.70 GiB` B70 cap) | Keep `micro_batch_size: 1` (`4,096` tokens/launch saturates Xe2 XMX DPAS systolic tiles) with `zero2` + `ffn_only` + compiled Triton PKM | **`11,440 tok/s` steady-state at `21.97 GiB` allocated VRAM & `73.7 / 91 GiB` DDR5 RAM** |

### Profiling with Intel VTune & Level Zero (`ze_tracer`)

Before launching a multi-week pretraining run, profile 20 steady-state steps on the 4× B70 workstation to verify zero host stalls or unexpected `xccl` copy-engine fallbacks:

```sh
# 1. Rapid A/B throughput & VRAM check with `klab try` (200 steps):
klab try "$R/pilots/try-zero2-recompute-baseline.yaml" --vs "$WORK/pretrain.yaml" --runtime intel-arc

# 2. Level Zero kernel + PCIe DMA timeline on a 20-step warmup slice:
UNIT_TRACE=1 ze_tracer -c -h \
  klab train "$WORK/pretrain.yaml" --stop-after-step 20 --run-id profile-b70 --runtime intel-arc

# 3. Intel VTune hotspots + threading on Threadripper 9965WX (check Engram prefetch & OpenMP pinning):
vtune -collect hotspots -knob sampling-mode=hw -- \
  klab train "$WORK/pretrain.yaml" --stop-after-step 20 --run-id profile-vtune --runtime intel-arc
```

**Threadripper 9965WX NUMA / CCD pinning tip:** With 24 Zen 5 cores (`48` threads) feeding 4 PCIe Gen5 x16 root complexes, leave 8 threads for Rank-0 `engram-prefetch` + `klab-checkpoint` and 4 threads per XPU rank (`OMP_NUM_THREADS=4`), avoiding thread oversubscription across all 4 spawned worker processes.

---

## 2. Sizing the "Gravity Core": `2.23B` (`model.yaml`) vs `3.02B` (`model-3b-core.yaml`)

Why do `~3B`-active models (e.g., `Qwen3-30B-A3B` with `~3.0B` active parameters, `SmolLM3-3B`) exhibit a noticeable qualitative jump over `1.7B–2.2B` models on multi-step tool calling, premise verification, and post-training resilience?

1. **Circuit depth (`32` vs `26` layers):** Compositional tool loops (`user -> effort_high think -> tool_call -> untrusted tool_response -> think -> second tool_call -> synthesis`) require sequential induction and state-tracking heads stacked in depth. Sparse tables (`ultramem_v2` PKM and `tiered_nvme` Engram) add massive **associative width** (key-value lookup capacity), **not sequential reasoning depth**. If the dense trunk is too shallow, it retrieves the right facts from PKM/Engram yet fails to compose 4-hop constraints.
2. **Residual rank & post-training plasticity (`hidden_dim: 2560` vs `2304`):** A wider residual stream gives SFT, APO, and GRPO orthogonal subspace room to align tool formatting and Cynefin reasoning without overwriting pretraining circuits ("alignment tax").

| Dimension / Metric | `model.yaml` (`2.23B` Core) | `model-3b-core.yaml` (`3.02B` Gravity Core) |
| --- | --- | --- |
| `num_layers` | `26` | **`32`** (`+23%` sequential circuit depth) |
| `hidden_dim` / `ffn_dim` (XMX `256×`) | `2304` (`9×256`) / `6400` (`25×256`) | **`2560` (`10×256`) / `6912` (`27×256`)** |
| `num_heads` / `num_kv_heads` (`head_dim=64`) | `36` Q / `9` KV (`4:1` GQA) | **`40` Q / `8` KV (`5:1` GQA — 11% smaller KV per layer!)** |
| `ultramem_v2` PKM (`6` layers) | `18.12B` (`value_dim: 720`, `8.44 GiB`/card) | **`19.33B` (`value_dim: 768 = 3×256`, `9.00 GiB`/card)** |
| `tiered_nvme` Engram (Block 2) | `40.00B` (`0 GiB` VRAM, `16 GiB` host cache) | **`40.00B` (`0 GiB` VRAM, `16 GiB` host cache)** |
| Total / Active Parameters | **`60.35B` / `1.92B` active** | **`62.35B` (`62,351,626,944`) / `2.69B` active** |
| Static VRAM / B70 (`bf16_sr` weights + opt) | **`13.95 GiB` / `32 GiB`** | **`~16.5 GiB` / `32 GiB`** |
| Recommended Stage-1 Recompute | `enabled: true, strategy: ffn_only` (`21.97 GiB` alloc) | `enabled: true, strategy: ffn_only, every_n_layers: 1` |
| Relative Dense FLOPs / Token | `1.00×` (reaches `300B` ~32% sooner) | `~1.47×` (higher ceiling per token & stronger cloud scale-up) |

**How to decide empirically before spending weeks of electricity:** Run [`pilots/try-3b-gravity-core.yaml`](pilots/try-3b-gravity-core.yaml) on a 1B-token slice of your prepared mixture and compare **validation loss per wall-clock hour** (not just loss per step!). If `model-3b-core.yaml` beats `model.yaml` at equal wall-clock hours—or if you plan to continue pretraining on additional B70s / cloud GPUs later—pick **`model-3b-core.yaml`** from Day 0, because you can always swap/grow orbital memory later (`klab weights memory-attach`), whereas changing `hidden_dim` requires retraining from scratch.

---

## 3. Critical Review: Where Small Hybrid Models Fail ("Toy Traps") & How We Prevent Them

If we are brutally honest, four failure modes turn ambitious small-lab hybrid models into brittle "toys." Here is each risk and the exact counter-measure wired into `model-lab` and `darkmatter`:

### Risk 1: Sparse-Memory Co-Adaptation ("Lazy Trunk" Syndrome)
- **The Trap:** Because `40B` Engram (`lr_mult: 5.0`) and `18B–19B` PKM (`lr_mult: 5.0`) have 25× more parameters and 5× higher sparse Adagrad learning rates than the dense core, they learn surface continuations *fast*. If the dense core relies passively on memory lookups for basic syntax and common reasoning patterns, stripping memory or encountering out-of-distribution phrasing exposes a weak trunk.
- **How We Diagnose & Prevent It (`model-lab` PR #799):**
  1. **Watch live telemetry every 10 steps:** Track `ultramem_v2/layer_*/val_expand_rms`, `gate_rms`, `active_row_fraction`, `key_entropy`, and `engram/tiered_hot_cache_hit_rate`. Healthy training shows `key_entropy` staying high (broad slot utilization, not collapsing onto `<1%` of slots) and `val_expand_rms` growing gradually rather than spiking above SwiGLU norm.
  2. **Run Core-Only Stripped Probes at every milestone (10B, 50B, 100B tokens):**
     ```sh
     klab weights export "$WORK/runs/$RUN_ID" "$WORK/core-check" --strip-sparse-memory
     ```
     Compare core-only perplexity on syntax/code/math reasoning vs full hybrid perplexity on factual recall (`structured_facts_cc0`, `open_science`). Factual recall **should** drop when orbital memory is stripped (proving PKM/Engram stores world facts!), while syntax, Python execution logic, and arithmetic **must stay strong** in the stripped gravity core!
  3. **Early 2% Stage-1 `reasoning_tools` priming:** Forces multi-step reasoning and tool-schema circuits into the dense attention layers from Step 1.

### Risk 2: Corpus Poisoning from Historical OCR & Boilerplate
- **The Trap:** Public-domain book scans (`OpenCulture`, older `Gutenberg`) and raw web text contain broken OCR (`tliat`, `1l1`, garbled tables) that waste valuable `bf16` capacity and pollute `[2, 3]`-gram Engram tables.
- **Counter-measure:** Never skip Step 3 of [`corpus/README.md`](corpus/README.md) (`gold-ref-300m.yaml` + `klab data score-rho1 --keep-fraction 0.70 --min-weight 0.15`). Rho-1 downweights unlearnable OCR noise and boilerplate tokens by `6.7×` (`0.15` vs `1.0`) without breaking `32,768`-token chapter continuity.

### Risk 3: Post-Training Clobbering & Sycophantic Collapse
- **The Trap:** Aggressive SFT learning rates overwrite pretraining depth and teach small models to flatter users and hallucinate confident nonsense when premises are flawed.
- **Counter-measures:**
  1. **RSD Student-Aligned Distillation (`distill-rsd.yaml` & `distill-rsd-cynefin.yaml`):** Rejects high-surprisal teacher tokens (`P_student < 0.02`) so DarkMatter learns in *its own distribution* rather than memorizing foreign teacher phrasing.
  2. **Sparse-Damped SFT (`0.10×` PKM / `0.05×` Engram) -> Memory-Frozen APO & RLVR (`0.0×`):** Keeps the 58B+ orbital knowledge bank intact while sharpening routing and epistemic honesty (see [`post-training/cynefin-sensemaking-protocol.md`](post-training/cynefin-sensemaking-protocol.md)).

### Risk 4: Capped Training Lifespan (Cosine LR Lock-In)
- **The Trap:** Classical cosine schedules decay LR to `floor` at a fixed token horizon (`max_tokens`), "baking" the checkpoint so adding better data later requires destructive LR re-warming.
- **Counter-measure:** DarkMatter trains Stage 1 on **Warmup-Stable-Decay (`lr_schedule: wsd`)** with `wsd_decay_steps: 0` (indefinite constant peak LR!). The main trunk is **never capped**: you can pause at 50B, 150B, 300B, or 600B+ tokens, branch a 15B `1 - sqrt(t / T_decay)` cooldown (`--wsd-decay-tokens 15000000000`) to test and ship a model, and keep extending the un-decayed Stage-1 trunk (`klab train ... --extend-budget ... --append-data`) whenever new curated data or extra compute arrives!

---

## 4. Modular Orbital Memory Lifecycle (Extract, Upgrade, Re-Attach)

With `supernovae/model-lab` PR #799, DarkMatter's dense Gravity Core and sparse Orbital Memory are decoupled artifacts:

```sh
# 1. Seal standalone 18B-19B PKM + 40B Engram orbital memory bundle:
klab weights memory-export "$WORK/runs/darkmatter-pretrain" "$WORK/bundles/orbital-v1"

# 2. Export pure dense Gravity Core for standalone benchmarking or edge deployment:
klab weights export "$WORK/runs/darkmatter-pretrain" "$WORK/exports/gravity-core" \
  --strip-sparse-memory \
  --default-system-prompt "You are DarkMatter, a hybrid language model built around a dense gravity core and sparse orbital memory, designed and built by Byron Miller at kybern.dev labs."

# 3. Attach or transplant an orbital memory bundle onto an upgraded compatible core
#    (--reset-routers zeroes val_expand & memory.output for zero-shock warmstart):
klab weights memory-attach "$WORK/runs/upgraded-core" \
  "$WORK/bundles/orbital-v1" \
  "$WORK/runs/darkmatter-reattached" \
  --reset-routers
```

---

## 5. Scaling Beyond 4× B70 (More B70 Boxes or Cloud Burst Without InfiniBand)

Because DarkMatter concentrates `~95%` of its parameter mass (`58B–59B` out of `60B–63B`) in **sparse local-lookup memory** and keeps its dense compute trunk compact (`2.23B–3.28B` = only `4.4–6.1 GiB` of `bf16` weights!), DarkMatter is uniquely suited to **low-bandwidth commodity multi-node and cloud burst scaling** without `$30,000` InfiniBand switches:

```mermaid
flowchart TD
    subgraph NodeA["Workstation Node A: Threadripper 9965WX + 4x Arc Pro B70 (PCIe Gen5 x16)"]
        A_Core["Dense Gravity Core (2.23B-3.28B)\nLocal ZeRO-1 + Muon+AdamW"]
        A_PKM["Sharded UltraMemV2 PKM (18B-19B)\n4.5 GiB/card + Sparse Row Adagrad"]
        A_Engram["Tiered NVMe Engram (40B)\n16 GiB DDR5 Hot Cache + Gen5 NVMe"]
    end

    subgraph NodeB["Node B: Second 4x B70 Box OR Rented Cloud 4x/8x GPU Worker"]
        B_Core["Dense Gravity Core Replica\nLocal ZeRO-1 + Muon+AdamW"]
        B_PKM["Sharded UltraMemV2 PKM\nSparse Touched-Row Delta Only"]
        B_Engram["Tiered NVMe Engram\nPortable Sealed Segments + Touched Rows"]
    end

    A_Core <-->|"Every H=100 inner steps (~4.5-6.1 GiB Outer Nesterov Sync)\n< 2s over 25GbE, < 12s over 5Gbps WAN!"| B_Core
    A_PKM -.->|"Coalesced Top-K Touched Rows Only\n(Sparse Adagrad Delta Merge)"| B_PKM
```

### Three Concrete Scale-Out Paths

1. **Immediate Zero-Code Cloud Burst (Single-Node 8× H100 / B200 / MI300X via `klab workers`):**
   - Because `checkpoint` + `engram_nvme_snapshot` + `sealed` token mixture segments are 100% backend-portable (`xpu` <-> `cuda` <-> `rocm`, `0-ULP` deterministic stochastic rounding!), you can prototype, curate Rho-1 scores, and run the first 30B–50B tokens on your local 4× B70s at $0 marginal GPU cost, then burst a Stage-1 continuation (`--resume` with `--allow-runtime-drift`) onto an 8× GPU cloud worker (`runtime.backend: cuda` or `rocm`) where the entire `60B` model (including Engram as `memory_storage: device` when `8 × 80–192 GiB` VRAM is available!) runs in HBM at `>300k tok/s`, then bring the checkpoint right back to your 4× B70s for 32K cooldown, RSD distillation, and RLVR!
2. **Adding a Second 4× B70 Workstation Over Standard 10GbE / 25GbE (**Streaming DiLoCo / Local-SGD Outer Momentum**):**
   - Standard per-step FSDP across two PCIe boxes over Ethernet stalls completely. Instead, with a `2.23B–3.28B` Gravity Core, **Outer Nesterov Momentum (DiLoCo)** runs $H = 100$ independent `zero1` inner steps on each 4× B70 box (`52.4M` tokens per sync!) and all-reduces **only** the `4.4–6.1 GiB` dense core pseudogradient + coalesced touched sparse rows once every ~15 minutes—requiring **<0.1% network overhead** even on cheap 10GbE!
3. **Disaggregated Commodity Inference (`vLLM` + `TensorFold XPU`):**
   - At inference time, DarkMatter's active FLOPs per token are just **`1.9B–2.9B`**. On a single `32 GiB` B70 (with `int8`/`fp8` PKM shards or `TP=2/4` across your 4× B70s via Level Zero `zeCommandListAppendMemoryCopy`), `16 GiB` of host DDR5 holds the Zipfian Engram Hot Cache (`>92%` hit rate in RAM, `0 GiB` VRAM!), leaving massive VRAM for **parallel 32K KV caches** and lossless `1-block MTP` self-speculative decoding (`~1.6–1.9×` decode tok/s).
   - Exported checkpoints carry a clean, overridable `chat_template.jinja` (`agentic_v1`) that drops straight into `vllm serve --enable-auto-tool-choice --tool-call-parser hermes` while preserving DarkMatter's identity whenever callers omit a custom `system` prompt.
