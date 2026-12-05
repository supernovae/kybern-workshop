# DarkMatter A2: did learned PKM rows get read? (Phase 3G)

**Decision:** Do not scale the Phase 3F repeat-and-write recipe. Query routing changed substantially between training and evaluation, and forcing recently used slots back into the query did not recover reliable recall. Routing stability is not enough by itself to explain this result.

## Checkpoint and route replay

This reuses the four-B70 A2 endpoint and packed stream from [Phase 3F](https://github.com/supernovae/kybern-workshop/pull/184), with no training. On one B70, the scorer replayed 656 sampled occurrences in their original 4,096-token blocks. It sampled 32 facts per dose at k=1, 4, 16, and 64, at most two occurrences per twenty-update window. Replay used the preceding saved checkpoint (0, 20, 40 or 60); the held-tag development query used step 80. These are reconstructed forward lookups, not step-exact trainer traces or measured gradients. The unchanged observer reproduced the uninstrumented forward output.

For each query the score is the probability mass assigned to slots also selected in each replay, compared within the same layer/loop call and averaged across six calls. Other-fact donors are matched within dose and restricted to the same counts and update windows on each comparison. Percentages below use the resulting matched samples; intervals bootstrap 32 query facts per dose, conditional on this donor bank and seed.

| New exposures | Replays | Same fact | Other fact | Difference, percentage points (95% interval) |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 32 | 38.88% | 38.51% | +0.38 [-0.73, +1.43] |
| 4 | 117 | 37.04% | 37.12% | -0.08 [-0.81, +0.67] |
| 16 | 251 | 37.62% | 37.50% | +0.12 [-0.26, +0.47] |
| 64 | 256 | 37.18% | 37.15% | +0.02 [-0.33, +0.34] |

## Changing context or checkpoint

For the 32 k64 facts (256 occurrences), changing only the snapshot while replaying identical packed tokens retained 48.44% of endpoint routing weight. At the fixed endpoint, changing from packed context to the common evaluation prefix, with the training tag preserved, retained 53.85%. Changing only the tag inside the common prefix retained 94.22%. On a common tag and prefix, changing the fact retained 83.20%. These are separate comparisons, not additive causes. Held-tag queries and packed cues both at step 80 matched 53.79% for the same fact versus 53.27% for another (+0.52 points, interval [-0.54, +1.49]). Pure checkpoint drift does not account for the lack of specificity.

## Would supplying the old route rescue the answer?

For 16 disjoint reciprocal pairs formed within the same 32 facts, the scorer gave each held query the six slot-ID lists from its latest sampled packed occurrence at step 80. A fixed donor permutation supplied a different fact with a nearby sample time. Only first-answer slot IDs changed; query routing weights were retained. A same-ID replay reproduced natural scores. The full comparison was repeated after replacing the value pool with the exact parent table. This is an oracle read intervention; it does not test what would happen if training routes were stabilized from the start.

Every condition got **0/16** strict first-token and full-answer pairs. The learned pool's correct-over-foil margin improved by +0.0059 nats with same-fact versus donor routes for the first token (95% paired interval [-0.0146, +0.0254]); adjustment for the parent pool yielded +0.0098 [-0.0039, +0.0225]. The corresponding whole-answer adjusted difference was +0.0104 [-0.0031, +0.0233]. This panel does not establish native value writing under a correct route. The natural-routing parent and learned value paths both kept their original checkpoint weights on disk.

A smaller next test is whether answer gradients on the same PKM values point in consistent directions across occurrences, compared with other facts. That distinguishes a weak or conflicting value-writing signal from an address-only failure. [Large Memory Layers with Product Keys](https://arxiv.org/abs/1907.05242) and [UltraMemV2](https://arxiv.org/abs/2508.18756) motivate tracking selection and utilization; their aggregate results do not resolve the per-fact write/read question here.
