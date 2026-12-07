# Does distractor variation change when lookup generalizes?

Two paired seeds trained 9,982,080-parameter models from the same within-seed weight bytes on four Arc Pro B70s. All arms completed 2,048 updates and 393,216 supervised targets. The repeat arm presents an identical copy of each of 16,384 observations. The contrast arm instead swaps the positions of all three irrelevant values, preserving tokens as a multiset, the query, the answer and the decisive list slot. Native preparation confirmed all supervision masks and supervised IDs matched. Different arrangements are not independent new answer labels. Existing development families are reused; finals remain unopened.

This is an intervention on nuisance arrangement, not identifier diversity, depth or model size. The retained operating point is the [varied-name lookup study](../../../darkmatter/capability-directed/iterator-state/README.md#identifier-diversity-across-model-sizes).

## Acquisition trajectories

Each strict pair requires both exact answers to two different queried indices under unseen names. Each cell below has 96 pairs. Values are `repeat → contrast`.

| Applied targets | Seed 43 familiar values | Seed 47 familiar values | Seed 43 novel values | Seed 47 novel values |
| ---: | ---: | ---: | ---: | ---: |
| 98,304 | 2 → 0 | 27 → 34 | 0 → 0 | 0 → 0 |
| 196,608 | 10 → 0 | 57 → 88 | 2 → 0 | 0 → 53 |
| 294,912 | 51 → 6 | 66 → 90 | 15 → 1 | 2 → 79 |
| 393,216 | 84 → 29 | 68 → 91 | 61 → 1 | 2 → 84 |

Neither arm qualified at both seeds under the predeclared sustained familiar-value gate. Novel-value performance moved strongly in opposite directions. Do not promote the data treatment or infer a universal training threshold. The 128 shared training-item checks score format and fit, not closed-book recall; there is no true multistep composition probe here. See [paired counts and digests](result.json).

## What distinguishes the failures?

All 384 unseen-name answers per endpoint stopped normally and were nonblank. Most novel-value misses returned a string not in the displayed list. Using native forced-candidate scoring on the same checkpoint and novel-value prompts, putting the two correct alternatives from the counterfactual pair on equal footing, both seed-43 arms ranked both answers correctly in **90/96** pairs and both seed-47 arms in **94/96** pairs. This is favorable relative discrimination within a two-choice set, not free recall, explanation, or proof of the model's internal mechanism. Exact generation and two-choice rankings tell different stories. The next diagnostic measures both trajectories at existing saved checkpoints to see whether relative discrimination appears before unconstrained emission, without training another model.

## Replay

Use the original study's pinned tokenizer and retained generated varied-name training, validation and development inputs. Model Lab trained with the original 384-wide five-layer decoder, 12 attention heads, 1,152 FFN width, vocabulary 1,024, sequence length 128, batch 32, AdamW peak 0.001, floor 0.0001, warmup 16, BF16. Checkpoints are saved every 512 updates. Rebuild in a new work directory; pin input hashes against the result receipt. Populate the two matched streams via the declared permutation rule and verify the exact prepared target masks/IDs before training with the supported per-device XPU profiles; use `klab checkpoint verify` and `klab eval --answers` or `--ranking` for the recorded CPU scoring. Exact fixture-generation code lives with the retained run; the portable result here does not by itself reconstruct that input. No Model Lab feature was needed to measure the distinction.
