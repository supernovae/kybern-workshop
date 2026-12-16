# Can INT8 weights learn as well as BF16?

[Experiment catalog](../README.md) · [TinyStories reference](../tinystories/README.md) · [Math of Learning: gradient flow and efficiency](../mathematics-of-learning/README.md)

**Status: two matched TinyStories seeds complete.** The direct and master-backed INT8 weight grids met the predeclared loss tolerance at both late saves. The [B70 forward timing screen](results/README.md) is a separate kernel study.

On a fixed decoder, does INT8 constrain the learned function, the ability to update it, or both? Separately, does native INT8 arithmetic save time to the same quality on an Arc Pro B70 after charging conversions and optimizer work?

[Direct Quantized Training](https://arxiv.org/html/2412.04787#S4.SS5) demonstrates no-master INT8 pretraining but reports a gap to FP32 (WikiText-2 perplexity 25.43 vs. 19.99 in its FineWeb 1B test). [Q-GaLore](https://arxiv.org/html/2407.08296#S4.SS2) reports 16.25 vs. 15.56 for 1B C4 against a full BF16 baseline and changes optimizer state and gradient projection as well. [Jetfire](https://proceedings.mlr.press/v235/xi24b.html) tests INT8 compute/dataflow against FP16. [ECO](https://proceedings.mlr.press/v306/nikdan26a.html) tests feedback of quantization error through optimizer momentum; its pretraining evidence is FP8. [DUET](https://arxiv.org/html/2612.18371v1#S5.SS1) reports ternary Gemma-1B pretraining without master weights over 20B C4 tokens, but changes the discrete update and momentum rules and compares against a ternary master-backed baseline, not BF16. These motivate a matched comparison, not a claim of novelty or B70 parity.


## What ran and what changed

The 58.9M TinyStories decoder trained to 200,015,872 supervised targets on one Intel Arc Pro B70 per arm. The matched [seed 1 receipt](results/tinystories-seed1.json) and [seed 2 receipt](results/tinystories-seed2.json) use the same packed training and validation inputs, tokenizer, checkpoint cadence, and 1,048,576 held-out targets per score. Seed 2 uses one pinned Model Lab revision across all arms and synchronous checkpoint writes. The final two A/B/C checkpoints verified with full resume state on both seeds.

| Seed | BF16 endpoint | Direct INT8 Δ | INT8 + master Δ | Convert BF16 → INT8 Δ |
| --- | ---: | ---: | ---: | ---: |
| 1 | 1.545183 | +0.005601 | +0.005447 | +0.00004949 |
| 2 | 1.544410 | +0.009143 | −0.004557 | +0.00005179 |

Loss and differences are in nats per held-out target; lower is better. Both INT8 training arms stayed within the +0.02 engineering tolerance at both late saves on each seed (largest late penalty +0.00931). The pointer control also passed at the same sampled checkpoints with the same strict group scores. At 65.536M targets, direct INT8 led seed 1 and trailed seed 2; master-backed INT8 did the reverse. Seed 1 direct INT8 then slipped behind BF16 at the next save. The near-zero conversion differences answer a different question: what one rounding pass changes in a frozen model. The measurements are aggregate held-out losses, with no per-document uncertainty intervals. Two seeds establish a repeat of this bounded tolerance result, not a universal quality ranking or equivalence across model sizes.

**Time to quality.** In seed 2, the time to the last scored save at 200M was 37:47 BF16, 37:56 direct INT8, and 37:51 master-backed INT8 (1,048,576 held-out targets at each save; normal validation and checkpoint overhead included, staging excluded). All three first cleared the fixed BF16-endpoint-plus-0.02 target at the 196.608M save. For the stricter BF16 endpoint of 1.544410, the master-backed arm cleared it by the 196.608M save at 37:07, about 39 seconds ahead of BF16's *first observed qualifying score*. The underlying crossing intervals overlap, so this does not identify which model reached the target first between saves. It did not repeat in seed 1, and direct INT8 never hit the exact target at a sampled save on either seed. The experiment does not estimate how many more tokens it needs. Timing is descriptive: concurrent runs on different B70 cards, all with BF16 matmuls. The end-to-end speed of native INT8 training remains unmeasured.

**Where to use the result.** The tested 58.9M recipe already meets the declared practical tolerance. This is neither the smallest possible model nor an estimate of the parameter premium for matching exact loss. A larger direct INT8 model against the fixed 58.9M BF16 target would test compensation; comparing it with BF16 at that same larger size would test whether the gap changes with scale. We did not run either comparison.

## Precision matrix

| Arm | Weight used for forward/backward | Weight state kept between updates | Purpose |
| --- | --- | --- | --- |
| A | BF16 | FP32 master; FP32 AdamW first and second moments | Matched baseline |
| B | INT8 grid, dequantized to BF16 | INT8 codes and group scales; FP32 AdamW moments; no master/residual | Test direct updates |
| C | Same INT8 grid policy as B, dequantized to BF16 | FP32 master, INT8 codes and group scales; FP32 AdamW moments | Test retaining fractional updates |
| D | A's saved weights quantized to the same INT8 format, dequantized to BF16 | Evaluation only | Measure the post-training conversion gap |

Quantize only decoder-block linear weights; list each affected tensor and the unquantized embedding, output head, norm and bias exceptions. Report their parameter shares, because a large unquantized head can dominate these small models. Keep activations, attention, gradient computation, accumulation and reductions otherwise matched. C uses a straight-through gradient for the quantized weight view; B computes the same gradient with respect to the decoded view. The intended AdamW update in B is calculated in FP32; only its rounded weight representation persists. Audit actual device and checkpoint state rather than inferring it from a precision flag.

Use a symmetric signed grid, codes −127 through 127, contiguous groups of 64 weights within each output row, with one FP32 scale per group. Start B and C from the same deterministic nearest-rounded view of the same random draw as A; initialize C's master to that decoded value. Both B and C compute a fresh group absmax divided by 127 after each proposed update (use a documented positive scale for zero groups), and apply the same stochastic rounding policy with paired draws keyed by update and tensor. C retains the unrounded updated master and uses the saved INT8 view for the next window; B discards the unrounded update. This keeps the rounding policy fixed across the direct-versus-master contrast. The numerical scale values can diverge as weights diverge. D projects A's BF16 evaluation weights with nearest rounding and no training. If B trails C, a follow-up can isolate the role of scale policy or use explicitly bounded feedback. Declare any deviation before quantitative training.

## Order of work and decision rules

1. **Verify the instrument.** Check signed values, zero groups, clipping, the expected direction/frequency of sub-grid updates, matching starting views, and restart with a recorded rounding RNG independent of the data order. Inspect the real persistent tensor tree for hidden masters; an FP32 temporary update is allowed. CPU checks are numerical checks only. For the small behavioral control, reuse the qualified [receipt-pointer width experiment](../receipt-pointer-width/README.md) at 1.20M and its public replay. Use the fixed original/flip panels and require at least 58/64 strict groups in both agreement and conflict at consecutive saves, plus the published flip check. Report time/targets to pass and whether exact answers fail even when loss is close. If A fails on the replay, that behavioral readout is unqualified.
2. **Measure matched language learning.** Use the [58.9M TinyStories base](../tinystories/README.md), its pinned snapshot and tokenizer, and the existing [200M-target schedule](../tinystories/calibration/lr-base.yaml) as the first language-quality screen. Preserve architecture, data and ordering, initial draw, target budget, microbatch, gradient accumulation, warmup/cooldown, holdout and checkpoint cadence. If the direct-update mode is initially eager-only, use eager mode across measured numerical arms and retain the normal compiled BF16 path as a separate performance reference. Start with one seed and one B70 per arm; parallel arms only when cards are free and resolved settings match. Confirm any candidate for parity on a second matched seed. Use the same held-out stream for A/B/C/D at comparable saves. Publish signed paired nats/target differences, per-document uncertainty, exact applied targets and whether a predeclared loss target was sustained. Use +0.02 nats/target as the engineering tolerance at the final two scored saves, roughly 2% in perplexity, alongside the behavioral gate. Two starts are a replication check, not a population equivalence proof. Do not retune individual cells or extrapolate the outcome to full-length pretraining.
3. **Benchmark the B70 separately.** Profile matched, warmed native BF16 and signed INT8-input matmuls at the actual decoder shapes. Verify INT8 execution and record accumulator dtype, scale/layout and conversion work. Report prepacked kernel time and packing + compute + scale application; alternate the order on one physical card. Time forward, backward, update, data movement and the complete step with correct XPU synchronization. Record peak allocated/reserved VRAM, sustained targets/s and wall time to the same loss/behavior gate. If INT8 is supported only for a subset of operations, report the subset and its time share. If no verified native path exists, report that limitation; a dequantized BF16 path is not evidence of INT8 TOPS or a speedup. One-card numerical results come first; repeat performance on the same card sequentially before interpreting card-to-card effects or adding multi-GPU communication.

At each save, record saturation, scale changes, norms of intended and applied updates, fraction of proposed steps below one grid interval, fraction of decoded weights that actually moved, and peak memory.

- **D ≈ A, C ≈ A, B worse:** the exact format can express A's learned solution; inspect update rounding before changing the architecture.
- **D worse, C ≈ A:** training on the grid can compensate for a post-training conversion penalty.
- **B and C both worse:** this does not locate a minimum bit width. First check scale/clipping and whether D also loses quality. Try at most one follow-up justified by observed diagnostics.
- **Numerical pass without time-to-quality gain:** useful numerical result; no speed claim. Keep BF16 as the training reference if throughput or quality regression makes the INT8 path worse in practice.

## Reproduction and receipts

Start with the linked TinyStories materialization and receipt-pointer replay. Record Model Lab revision, resolved commands/configs, pinned dataset and packed array/tokenizer hashes, exact batches/seeds, runtime/driver and device identity, dtype inventory, and initial/periodic/endpoint checkpoint verification. Keep checkpoints outside Git. Commit compact per-arm receipts, observation and deviation notes, raw and aggregate evaluation counts, and native replay commands once the Lab path is verified. Do not relabel an inference-only quantization setting as a training arm. Verify the native B/C/D paths on XPU before interpreting a training result. The forward timing screen is a separate diagnostic.

### Arm A: derive and preflight on one B70

In a writable local copy of the TinyStories recipe, materialize the inputs using the [base workflow](../tinystories/README.md#2-data). The first language screen uses the 1,526-update / 200,015,872-target one-card calibration schedule and the chosen 0.003 peak, not the default 0.001 sweep anchor. From that local recipe copy:

```sh
export KLAB_WORK_DIR="$PWD/work/int8-grid-lab"
mkdir -p "$PWD/work"
klab config derive calibration/lr-base.yaml \
  --set 'name="tinystories-int8-grid-a"' \
  --set optimizer.peak=0.003 --set optimizer.floor=0.0003 \
  --set 'optimizer.state_dtype="fp32"' \
  --set 'runtime.master_weight_dtype="fp32"' \
  --set 'runtime.gradient_dtype="fp32"' \
  --set checkpoint.keep_periodic=true \
  --set "logging.root_dir=\"$PWD/work/int8-grid-runs\"" \
  --output "$PWD/work/int8-grid-a.yaml"
klab config validate work/int8-grid-a.yaml --kind run
klab inspect work/int8-grid-a.yaml --explain
klab stage work/int8-grid-a.yaml --through warmup --runtime b70-xpu --output work/int8-grid-a-stage
```

The derivation and schema check were exercised at Model Lab `d8c737dfacfb6cbcdcd9188c5f02afadc316bb9d`. The one-card BF16 smoke and warmup passed on a B70. Pin the actual runtime and verify prepared arrays before training. This reference command does not exercise direct INT8 updates. Model Lab's existing inference INT8 converter uses per-output-row scales and is not the matched group-64 D arm; record a per-row conversion separately if used as a diagnostic. Use the opt-in group-size path below for D; the existing default converter remains an independent per-row diagnostic.

### B70 kernel ceiling versus the actual group-64 path

[Intel's B70 specification](https://www.intel.com/content/www/us/en/products/sku/245797/intel-arc-pro-b70-graphics/specifications.html) lists 367 dense INT8 TOPS. Treat that as a hardware ceiling. For the current TinyStories microbatch, use M=16,384 and measure Q/K/V/output (K=512, N=512), FFN expansion (K=512, N=1,376) and contraction (K=1,376, N=512). A first check, when a GPU-enabled [oneDNN benchdnn](https://github.com/uxlfoundation/oneDNN/blob/main/tests/benchdnn/doc/driver_matmul.md) is available on the target, is the following unscaled pair. Pin the benchdnn build and run on the same verified GPU. Check implementation and engine in verbose output separately from timing.

```sh
ONEDNN_VERBOSE=1 benchdnn --mode=C --matmul --engine=gpu --dt=s8:s8:s32 16384x512:512x512
benchdnn --mode=P --matmul --engine=gpu --dt=bf16:bf16:bf16 16384x512:512x512
benchdnn --mode=P --matmul --engine=gpu --dt=s8:s8:s32 16384x512:512x512
```

These are proposed commands, not executed B70 measurements. Swapping argument order across independent repeats is a check against run-order effects. Replace the shape using the other projections above. A single unscaled INT32 dot product also does **not** implement the experiment's weight format: scales differ along K, so each partial dot product must be scaled before it is summed. The FFN contraction includes a partial final 64-wide group. Verify scale-aware arithmetic against the decoded reference and charge activation quantization, group reduction, output casts and any packing. A per-row INT8 kernel or a plain INT8 benchdnn win is a useful upper bound, not that measurement.

Ignoring temporary tensors, the proposed FP32-master A holds 12 persistent bytes per weight including AdamW moments. B uses one byte for the code, eight for the moments, and one FP32 scale per group: 9.0625 bytes per affected weight in a full 64-weight group, about 24.5% below A for those tensors (slightly less saving at a partial tail). This is not a whole-model or peak-VRAM estimate. Report exempt matrices, any resident forward views, and opt-in buffers separately.

### B, C and D: native experimental weight grids

Use the dedicated Model Lab [draft implementation](https://github.com/supernovae/model-lab/pull/893). The B/C pilot initially used `4e630067ea5c94b11e7e99fe91553a0f03206f98` and stopped at the strict model-reload gate after two finite XPU updates in each arm. The retry pins `b895716a3d4cc44b73d62c04e6749dc9bd7d4b30`, which fixes the pilot's verified packed-state reload. Matched BF16-source D on XPU pins `a45a3047f794a431b6179e6bac40fb926aae92fc`, which adds explicit runtime authorization for the conversion command. Set `RUNTIME` to a verified one-card XPU runtime. Keep the scoring masks, prepared arrays, targets and seed fixed. Start each training arm only after its warmup passes. The synchronous checkpoint setting below is required by native B/C; use it in all arms for a new matched timing run rather than comparing checkpoint throughput against an asynchronous reference.

```sh
: "${RUNTIME:?Set the verified B70 runtime ID}"
for arm in a b c; do
  case "$arm" in
    a) set -- ;;
    b) set -- --set 'runtime.int8_training={"storage":"direct","group_size":64}' ;;
    c) set -- --set 'runtime.int8_training={"storage":"master","group_size":64}' ;;
  esac
  klab config derive work/int8-grid-a.yaml \\
    --set "name=\"int8-grid-${arm}\"" \\
    --set 'checkpoint.background=false' \\
    --set 'runtime.compile_transformer_blocks=false' \\
    --set 'runtime.compile_output_head_loss=false' \\
    "$@" --output "work/int8-grid-${arm}-match.yaml"
  klab config validate "work/int8-grid-${arm}-match.yaml" --kind run
  klab stage "work/int8-grid-${arm}-match.yaml" --through warmup \\
    --runtime "$RUNTIME" --output "work/stage-${arm}"
  klab train "work/int8-grid-${arm}-match.yaml" --runtime "$RUNTIME" \\
    --require-prepared --run-id "int8-grid-${arm}"
done
: "${A_CHECKPOINT:?Set the verified A checkpoint to convert}"
klab weights quantize int8-grid-a --runs-dir work/int8-grid-runs \\
  --checkpoint "$A_CHECKPOINT" --backend xpu --runtime "$RUNTIME" --bits 8 --group-size 64 \\
  --output work/quantized-d
```

Prepare the pinned dataset as described above before running these commands. Use a fresh quantized output directory for each A checkpoint. The conversion receipt includes paired held-out losses; `klab eval --quantized` can score the same loaded artifact on behavioral panels. This mode dequantizes into the BF16 compute path. Neither the CPU replay nor this training path claims native INT8 matmul throughput.
