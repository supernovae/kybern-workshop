# Waymark 1.49B mixed decision fine-tune · 2026-11-30

The [first quad run](2026-11-30-quad-b70.md) raised retrieval validation
accuracy by learning to answer “no” on the yes/no items. A read of its
per-item predictions shows that all 128 yes/no answers were “no,” including
the 16 positive examples. It also moved the predicted probabilities an
average of 0.393 total variation when the options rotated.

The follow-up promotes the same pretrained generation
`step_00000512_gen_000003` from `waymark-dense-1p5b-quad-pretrain-41`.
The pretrained model saw 16,777,216 FineWeb-Edu `sample-10BT` targets at
revision `87f09149ef4734204d70ed1d046ddc9ca3f2b8f9`. Both fine-tunes use the
same 16K ChatML tokenizer and the same 464 retrieval validation decisions.

## Training data

All three training shards come from [Open-Jev](https://huggingface.co/datasets/ZefanCai/Open-Jev)
at revision `c67699e13d0ae25e35b77165a4b6b079bedc8aba` under CC0-1.0.

| Training shard | Source decisions | Targeted work |
| --- | ---: | --- |
| `ir-control-v1` | 7,366 | Retrieved evidence selection, yes/no and ordinal scores |
| `citation-control-v1` | 2,520 | Whether a citation supports, contradicts or fails to establish a claim |
| `entity-alignment-control-v1` | 1,736 | Ordinal entity alignment with an explicit review outcome |

Model Lab renders all cyclic rotations of a seeded order per item, sharing
one sampled semantic answer across the rotations. It shuffles the 38,168
training views from 11,622 source decisions. The train pack retained every
view and contains 26,267,254 tokens including prompts. The supervised target
budget is 48,000. Lab checked that training shares no group, ID or exact
decision prompt with validation, calibration, test or OOD across the sources.

The mixed chat bundle receipt is
`25f95f24748857566ea9371dac4dbe7c32ff7f238c5a9a28d2162d8d2b24da0d`.
The rendered retrieval validation file matches the baseline byte for byte.

## Four-card training

`waymark-dense-1p5b-quad-rotations-41` completed at 19:10:27 UTC with
Model Lab `634dfcc1`, PyTorch `2.15.0+xpu`, and seed 41. Each of the four
Intel Arc Pro B70s ran one BF16 ZeRO-2 rank. The run retained compiled
FlexAttention, feed-forward recomputation, 2,048-token sequences, and
16 accumulation rounds per update. With peak AdamW learning rate 0.00005
and 12 warmup updates, it processed 48,000 assistant-only supervised
targets over 251 updates in 11 minutes 44 seconds end to end. Optimizer
updates accounted for 9 minutes 17 seconds, averaging 86.2 supervised
targets per second. A startup gradient clipping advisory cleared during
warmup, and Lab had no active advisory at completion.

| Updates | Supervised targets | Retrieval validation loss | Retained generation |
| ---: | ---: | ---: | --- |
| 0 | 0 | 9.208 | `step_00000000_gen_000001` |
| 120 | 23,027 | 0.304 | `step_00000120_gen_000002` |
| 240 | 45,914 | 0.278 | `step_00000240_gen_000003` |
| 251 | 48,000 | 0.272 | `step_00000251_gen_000004` |

The selected final generation passed full checkpoint verification. Its
manifest digest is
`edd61563a3d0aa3a9517059bc2d6da02c6d2f594182030c5c0e82b367bf49d08`.

## Retrieval decisions

Lab scored both final fine-tunes at unit temperature on the same 986 test
decisions across 17 held-out retrieval groups. Both models answered all
items. The uniform-choice accuracy is 33.19%. The test file's SHA-256 is
`b7687c10453ef507898c3d9c531b59b0df93f26f9e200a06d78f6f6d71d7380d`.

| Checkpoint | Accuracy | Ordinal | Choice | Yes/no | NLL | Brier | ECE | Option-order TV |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Retrieval fine-tune | 36.33% | 12.50% | 30.69% | 87.50% | 1.581 | 0.749 | 0.216 | 0.397 |
| Mixed rotations | 49.62% | 35.11% | 35.44% | 87.50% | 1.113 | 0.608 | 0.121 | 0.120 |

Accuracy improved on all 17 groups, and ordinal mean absolute error fell
from 1.135 to 0.788 levels. Both models chose “no” on all 272 yes/no test
items. Recall was 100% for “no” (238 of 238) and 0% for “yes” (0 of 34).
The new checkpoint's yes probabilities ranked positive and negative cases
at near chance, with an ROC AUC of 0.506.

On the original 464 validation items, accuracy moved from 36.30% to
47.84%, and option-order TV fell from 0.393 to 0.124.

## Citation and entity decisions

Both checkpoints answered all 552 held-out donor items. Each has three
options, giving a 33.33% uniform-choice reference. The concatenated test
file's SHA-256 is
`289f6490e2c394db40d7f45f2679474300d9b2fd065bb1226b16f8c819f096a8`.

| Test set | Items | Retrieval fine-tune | Mixed rotations |
| --- | ---: | ---: | ---: |
| Citation support | 300 | 32.33% | 35.00% |
| Entity alignment | 252 | 27.78% | 29.37% |

Across the donor sets, Brier fell from 0.739 to 0.665, and option-order TV
fell from 0.266 to 0.132. Combined accuracy rose from 30.25% to 32.43%.

## Public JevBench

Both final fine-tunes answered all 231 public items at unit temperature
through the same Model Lab loopback interface, with one B70 per server.
The benchmark used revision `609a664e81f46e03731600bd7bd9f1b7a61257c5`
and the concatenated easy, original and hard files, SHA-256
`758521e9b09dbdb1adbcac469ff6e1b11e6830f9f396a8ea9cdc4be5741eb092`.
The local requests incurred zero provider charges.
[JevBench harness and public data](https://github.com/fstandhartinger/jevbench/tree/609a664e81f46e03731600bd7bd9f1b7a61257c5)

| Checkpoint | Correct | Accuracy | Family macro accuracy | Brier | ECE | Median request |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Retrieval fine-tune | 81 of 231 | 35.06% | 37.30% | 0.741 | 0.129 | 56.3 ms |
| Mixed rotations | 77 of 231 | 33.33% | 32.11% | 0.762 | 0.114 | 56.8 ms |

The mixed run gained eight correct multi-hop items (2 to 10 of 18), lost
four temporal/numeric items (6 to 2 of 15), and lost three hard routing items
(3 to 0 of 5). Agreement on paraphrase pairs improved from 26 to 32 of 36.
Both checkpoints answered both items correctly on 10 of those pairs.

## Scope

This single-seed run changed the data mix, order augmentation, supervised
budget and learning rate together. The retrieval scores justify keeping
this checkpoint for the retrieval study. Broader gains await confirmation
on new tasks and paired seeds. Held-out temperature fitting, OOD scoring,
policy-synthesis tuning, simulator rollouts and RL were outside this run.
