# Muon and AdamW rate controls

[Model Lab #874](https://github.com/supernovae/model-lab/issues/874) asked
whether to lower the default Muon peak under Kimi-style RMS matching.
The older Waymark comparison moved peak/floor, decay and WSD cooldown
together. This small screen keeps RMS matching fixed and separates the two
optimizer-group rates. [Muon is Scalable for LLM Training](https://arxiv.org/abs/2502.16982)
describes the RMS adjustment; it does not establish a portable optimal rate.

## Results

Tiny dense 320K-class model, next-token cross-entropy, PyTorch CPU FP32.
The short screen ran 240 updates (122,880 targets) per arm per seed.
Values are final validation nats/target; lower is better.

| Muon peak | AdamW peak | Seed 41 | Seed 43 | Seed 47 |
| ---: | ---: | ---: | ---: | ---: |
| 0.020 | 0.020 (inherited) | 3.5706 | 3.5476 | 3.5762 |
| 0.002 | 0.020 | 3.6557 | 3.6202 | 3.6546 |
| 0.020 | 0.0006 | 4.7068 | 4.7212 | 4.7277 |
| 0.002 | 0.0006 | 4.7442 | 4.7320 | 4.7396 |

Reducing only the Muon amplitude hurt by 0.0730.085 nats across all three
seeds at the default AdamW rate. Cutting the AdamW rate to 0.0006 made much
more difference at this short horizon (roughly +1.15 nats with Muon fixed).

Fresh runs at 960 updates (491,520 targets), seed 43, held Muon at 0.020:
AdamW 0.020 finished at 3.1755, 0.005 at 3.1692, and 0.0006 at 3.7424.
One seed cannot establish a 0.0063-nat improvement, but it did not show that
the default AdamW peak is necessary at a longer budget.

**Decision: keep defaults.** The small CPU screen does not justify reducing
Muon tenfold. It also does not pick a Waymark rate: this is dense prose
pretraining, not a hybrid decision model, and it does not vary the RMS rule,
weight decay or WSD. For a larger comparison start with an explicit AdamW
rate on the intended recipe, then change Muon's amplitude alone. Do not modify
an ongoing run or assume a warmup result will survive cooldown.

[Compact evidence](results.json) includes the exact Lab commit, data and
initial weight digests, native validation receipt digests, and all measured
validation points. Within each seed the step-zero weight shards were
byte-identical across arms (whole checkpoint manifests bind different
optimizer configurations). Every arm used the same prepared train and
validation arrays. Each validation read the same first 12,288 targets.
The early set-up attempt that clipped the selected train stories was rejected
before a run; the token caps below allow the complete selected documents.

## Rerun

Copy the two declarations to a clean work directory. Use a local snapshot of
TinyStories revision f54c09fd23315a6f9c86f9dc80f725de7d8f9c64. Put the first
4,000 train and 400 validation stories from its Lab snapshot JSONL into
work/train.jsonl and work/validation.jsonl. Preserve order. For the exact
input digests, serialize each row as one UTF-8 JSON object with only the
text key, one space following the colon, standard JSON escaping without
ASCII-escaping Unicode, and one LF per row. Do not combine the train and
validation splits or reuse these paths for a final benchmark.

The base run is seed 41 at 240 steps. Derive the other arms at seeds 41, 43
and 47. Keep warmup (24), RMS multiplier (0.2), other group settings, model,
architecture, data and total targets fixed. The Muon floor stays at one
tenth of each Muon peak. AdamW follows the same schedule shape times the
explicit peak ratio, or inherits the Muon rate when omitted.

~~~sh
klab tokenizer train tokenizer.json
klab train base.json --run-id default-41 --tokenizer-batch-documents 128
klab config derive base.json \
  --set seed=41 --set optimizer.peak=0.002 --set optimizer.floor=0.0002 \
  --set optimizer.adamw_lr=0.02 --output muon-low.json
klab train muon-low.json --run-id muon_low-41 --tokenizer-batch-documents 128
~~~

For the 960-update screen use seed 43, training.max_steps=960,
training.max_tokens=491520, evaluation.every_steps=240 and
checkpoint.every_steps=960. Change only optimizer.adamw_lr between the
three long arms. Read the step-960 validation receipt, not whichever
checkpoint happened to have the best earlier loss.
