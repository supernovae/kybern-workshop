# Put a nearly fixed parameter budget into width or depth?

[Workshop catalog](../README.md) · [Replay](REPRODUCE.md) · [Results](results/result.json) · [Pointer swap](results/flip-result.json) · [Verification](results/verification.json)

Compare the qualified five-layer, width-128 receipt-pointer control
with a two-layer, width-192 candidate. Native inspection gives
1,197,440 versus 1,192,896 trainable parameters, a 0.38% difference.
Both have eight attention heads and use FFNs of width 384 and 608,
respectively. The head dimension, FFN, width and serial depth all
change, so this compares allocations, not the isolated effect of depth.

Both seeds reuse the exact ordinary 50% training and validation arrays
from the [width experiment](../receipt-pointer-width/README.md). The
tokenizer, optimizer recipe, sequence length, evaluated saves and held
answers are the same. Both contrasts use the same physical B70 per seed.

| Seed | First observed strict conflict pass, 5 × 128 | First observed strict conflict pass, 2 × 192 |
| --- | ---: | ---: |
| 619 | 128 | 128 |
| 773 | 256 | 128 |

Both shapes got 64/64 strict agreement everywhere and 64/64 in both
scopes at the endpoint. When only the pointer was flipped, with the
checkpoint ID fixed, both candidates also got 64/64 strict agreement
and conflict jointly with their original answers. This only qualifies
supplied-pointer use.

Recorded optimizer time to the observed passing save was 3.07 → 2.17 s
and 5.07 → 2.20 s. These are observations from these runs, not an
isolated throughput benchmark or a performance guarantee. The shape
matched the gate in one seed and advanced it in the other; the two seeds
do not establish an average or universal preference.

**Decision.** Retain the 2 × 192 candidate as an inexpensive pointer
baseline, not an architecture choice for general models. Close this
bounded shape contrast rather than doing a size/shape sweep.

Model Lab commit `6b488cbdbc7796ed57d0d386e35608e60de0acbe`,
PyTorch 2.15.0+xpu. Candidate run IDs:
`mol-pointer-shape192x2-{619,773}-b70`.
