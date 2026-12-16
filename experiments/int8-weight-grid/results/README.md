# B70 forward-matmul screen (December 15, 2026)

[Study protocol](../README.md) · [Raw timing samples](xpu-matmul-ceiling.json)

One Arc Pro B70, PyTorch 2.15.0+xpu, synthetic contiguous BF16 operands, no model training. Matrix shapes use 16,384 flattened token positions and the width-512, FFN-1,376 TinyStories dimensions. Signed `torch._int_mm` produced INT32 on XPU and matched a CPU INT32 reference slice exactly at every shape.

| M × K × N | BF16, ms | INT8 prepacked, ms | INT8 + activation packing + BF16 output, ms | INT8 + both packs + BF16 output, ms |
| --- | ---: | ---: | ---: | ---: |
| 16384 × 512 × 512 | 0.090 | 0.087 | 1.381 | 1.427 |
| 16384 × 512 × 1376 | 0.238 | 0.217 | 2.150 | 2.209 |
| 16384 × 1376 × 512 | 0.195 | 0.133 | 2.901 | 2.957 |

The unscaled prepacked INT8 operation was about 1.04–1.47× as fast. This eager conversion path erased that gain: even with weights already packed, it took 9–15× the BF16 time. This is a first result for the installed primitives, not a limit on fused kernels or a measurement of the group-64 representation or training throughput. A fused pack/output route is a better performance follow-up than extrapolating peak TOPS.

**Timing recipe.** Use one B70 with the recorded XPU build, seed 45, and BF16 normal draws. For each shape create contiguous A and B with the specified dimensions. BF16 arm is `a @ b`; nearest INT8 packing uses `round(x.float() / (absmax(x)/127)).clamp(-127,127).to(torch.int8)`. The raw INT8 arm calls `torch._int_mm(qa,qb)` with prepacked inputs. The conversion arms recompute the named scale(s) and packs each dispatch; multiply the INT32 result cast to FP32 by the product of both scales and cast to BF16. Warm five dispatches per arm; alternate the order of four arms over 12 trials; call `torch.xpu.synchronize()` before and after four dispatches per sample. Divide elapsed wall time by four. Check the first 4 × 8 results of the raw INT32 output against CPU INT32 multiplication of the matching packed slices. No group-wise scales, backward, optimizer, training loss, kernel profiling, or multi-device comparison was included here.

## Can compilation remove the packing penalty?

On a second B70, compare four cases locally at 16,384 × 1,376 × 512 with the same alternating timing cadence. Keep weights prepacked and compile the packing and output conversion functions separately using `torch.compile(fullgraph=True, dynamic=False)`. The matmul still calls native `torch._int_mm` outside those functions. Compilation is excluded after warmup.

| BF16 | INT8 prepacked | INT8 eager activation pack + output cast | INT8 compiled activation pack + output cast |
| ---: | ---: | ---: | ---: |
| 0.190 ms | 0.132 ms | 2.605 ms | 0.447 ms |

Compiled and eager INT8 outputs were identical on the synthetic inputs. Compilation improved this INT8 path by 5.8×, but the remaining path ran 2.35× slower than BF16 in the same comparison. The first screen and this follow-up used different cards; compare within each table. The baseline preparation queue was separately active on the host. This still does not measure group-64 scaling, backward, an optimizer update, or time to train. [Raw timing samples](xpu-pack-fusion.json).

## Is the integer matmul using XMX?

Yes for these shapes. oneDNN verbose output confirmed a SYCL GPU JIT matmul for both dtypes. With JIT dumping enabled, Intel IGA's Xe2 decoder disassembled all six kernels successfully in dispatch order. The signed INT8 kernels contain signed-byte DPAS operands with INT32 accumulation. BF16 kernels use BF16 DPAS operands and FP32 accumulation. This establishes use of the matrix instruction path for these matmuls, not peak utilization or how many instructions actually executed. Packing and dequantization were not disassembled. [DPAS receipt](xpu-dpas-dispatch.json).

## Fusing scale application and BF16 output

At the same FFN contraction dimensions, `torch.ops.onednn.qlinear_pointwise.tensor` accepted signed INT8 inputs with scalar scale tensors, zero points of zero, one BF16 output, and no other post-op. Its complete BF16 output exactly matched the separate INT32-dot, FP32-scale, BF16-cast reference on this fixture. Using the same alternating measurement within this card:

| BF16 | Native INT8 → BF16, prepacked | Compiled activation pack + split output | Compiled activation pack + fused output |
| ---: | ---: | ---: | ---: |
| 0.181 ms | 0.139 ms | 0.451 ms | 0.360 ms |

The prepacked fused INT8 path was 1.30× BF16; with dynamic activation packing it was still 1.99× slower than BF16. The remaining opportunity here is activation packing/reuse, not the separate cast alone. It is a one-shape single-scale forward diagnostic with other cards in use, not equivalence or performance evidence for the row-grouped training path. [Raw samples](xpu-native-epilogue.json).

At this shape the measured prepacked path leaves about **42 µs** before matching BF16 (0.181 − 0.139 ms). The observed dynamic-minus-prepacked difference was **221 µs**. Under an additive model with the same GEMM, it would need to shrink by about **5.3×**. These are differences between timing medians, not a component profile. Use this as a screening threshold for this scalar-scale forward shape only, not for group-64 or full training.
