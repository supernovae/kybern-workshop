# Lookup controls: distractors and unseen answer strings

Two retained ~10M varied-name checkpoints from the [identifier diversity study](README.md#identifier-diversity-across-model-sizes) were verified at step 2,048, then evaluated with native CPU generation on the 5900X. No training, model selection, or changes to the earlier panels.

## Familiar answer strings

The development panel uses 96 fresh four-value list groups with held-out identifier templates from the previous study. All list multisets are distinct and absent from the checked training, validation, and earlier panel manifests. The four prompts in each group share the query and code layout. One changes the selected value; others put the same replacement at a neighboring or farther position. Answers are computed directly from the displayed Python lists. Prompt lengths match within a group. These are familiar answer strings, not unseen control-flow skeletons.

| Seed | Base /96 | Target changed /96 | Adjacent distractor /96 | Far distractor /96 | All four /96 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 43 | 95 | 94 | 96 | 95 | 93 |
| 47 | 96 | 96 | 96 | 96 | 96 |

Both qualified on the base, but neither showed the predetermined adjacent-distractor deficit relative to far edits on base-correct cases (0/95 and 0/96 net, vs at least 8 per seed required). Do not train a proximity fix for this task.

## Unseen whole strings from familiar token positions

Reuse the 96 base prompts as a matched control. Put the same novel literal at the queried or adjacent position. The 16 strings are absent from the training list vocabulary, evenly used six times each, and all five answer token positions are supervised elsewhere in the retained run's original train corpus. Prompt length remains unchanged.

| Seed | Base /96 | Novel target /96 | Novel adjacent distractor /96 | All three /96 |
| ---: | ---: | ---: | ---: | ---: |
| 43 | 95 | 79 | 96 | 79 |
| 47 | 96 | 95 | 96 | 95 |

Novel distractors did not break selection on this development panel. Generating the unseen whole answer is harder for seed 43, but seed 47 is near ceiling; don't assume a consistent large deficit or run a broad literal-diversity treatment solely from this. Strict matched performance is a useful positive control, not a causal comparison of training methods or evidence of transfer to new APIs/compositions.

## Receipt anchors

- Familiar panel SHA-256: `15a976779f270e9ea9c2a5eaa2360978a3c4929259b08f8894bb67a19d823908`. Aggregate SHA-256: `74837a49585610dc9237ab311c40baf989968152407341974efa6fec4f0da427`.
- Novel panel SHA-256: `532620b39f79c7ff5fdb45d15a8512734b93f13040c17368bde933e483e6b3a3`. Protocol SHA-256: `b567627b3a3d653794e195e8258a4b8e40ccaca894c5ce5aef69225503b8305b`.
- Novel endpoint evaluation hashes: 43: `3bae3c35199174886ab6c3f7301303a32a8db0229a723d5bd3c2b72d6566a22d`; 47: `2e64d0cbdf471c78931bb19581ec41cc2a7f176e423fafe0a043175a1fe50b5f`.
