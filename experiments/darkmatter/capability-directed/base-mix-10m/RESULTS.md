# Results: 10M base mix, one paired seed

| Run | Targets since initialization | Adaptive priority | Development strict pairs | Unseen template strict pairs | Transfer NLL | Story validation NLL | Train wall |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| bootstrap 0 | 4,194,304 |  | 0/72 | 1/72 | 0.6841 | 2.5483 | 95.9s |
| fixed 1 | 5,242,880 |  | 0/72 | 0/72 | 0.6921 | 2.4525 | 53.7s |
| adaptive 1 | 5,242,880 | eligibility | 0/72 | 0/72 | 0.7086 | 2.4540 | 52.1s |
| fixed 2 | 6,291,456 |  | 0/72 | 0/72 | 0.7536 | 2.3854 | 52.8s |
| adaptive 2 | 6,291,456 | state_update | 0/72 | 0/72 | 0.7452 | 2.3894 | 54.5s |
| fixed 3 | 7,340,032 |  | 0/72 | 0/72 | 0.7429 | 2.3395 | 54.8s |
| adaptive 3 | 7,340,032 | state_update | 0/72 | 0/72 | 0.7096 | 2.3455 | 52.5s |

NLL uses natural logs. Transfer NLL is conditional on the two declared
single-token candidates (uniform NLL = 0.6931). Story NLL is ordinary
next-token loss on the same TinyStories validation windows. Strict pair
counts require the model to prefer the correct answer in both contexts;
ties earn no strict credit. The controller used native fractional credit,
which is reported separately in [result.json](result.json) alongside
option-level score ties, binary Brier, answer margins, and per-family data.
Training wall time includes loading, preparation, evaluation and writes;
it is not direct GPU-busy time or energy.

The ordered replay SHA matched within each interval. The verified native
packed array for each run contained exactly one pass of full blocks for
the specified target budget; only a trailing partial block went unused.
Mechanism rows were intentionally recycled from 384 eligible rows per
stratum. This comparison does not establish what replacing replay with
new rather than repeated mechanism examples would buy.

## Fit and precision diagnostics

The three endpoint/parent checkpoints were also tested on a seen-example
panel. It samples 24 paired contexts per training stratum, using seed
118. It does not enter the adaptive selection or the held-out metric.
We also loaded the same checkpoints on CPU with forward precision forced
to FP32 and rescored the fit and transfer panels. This is a post-hoc
precision/device sensitivity check; the adaptive decisions were frozen
before it. Native ROCm ranking uses the trained run's autocast policy,
though the log-softmax itself casts logits to FP32.

| Checkpoint | Seen strict | Native transfer ties | CPU FP32 seen strict | CPU FP32 transfer strict |
| --- | ---: | ---: | ---: | ---: |
| bootstrap 0 | 24/72 | 16/144 | 27/72 | 5/72 |
| fixed 3 | 42/72 | 0/144 | 43/72 | 0/72 |
| adaptive 3 | 24/72 | 12/144 | 24/72 | 2/72 |

This is one seed and a small synthetic fixture. Both branches started at
the same parent and committed 3,145,728 continuation targets, with AdamW
reset equally between intervals. There was no teacher, RL or paid compute.
No comparison to OLMicro, and no claim about the minimum tokens or size
for a production base model, follows from this screen.

## What this changes

At 7,340,032 cumulative targets per branch, neither arm solved any of
the 72 held-back answer-changing pairs under native strict scoring.
On the separate CPU FP32 check the fixed arm solved 0/72 and the
adaptive arm 2/72. That does not establish a useful transfer gain;
the shared parent solved 5/72 in the same FP32 check. Both arms improved
overall TinyStories loss, which was 2.340 nats for fixed and 2.346 for
adaptive versus 2.548 at the shared parent. Story loss isn't a substitute
for the targeted capability readout.

The development controller sent extra exposure to eligibility, then to
state updates twice. Eligibility was already 24/24 on seen strict
pairs at the shared parent, yet did not transfer. The fixed endpoint
improved fit on the familiar reference template; it did not recover
held-out transfer. A low development score alone did not distinguish a
missing skill from a data-coverage problem. Reweighting 384 existing
examples per family does not add new forms of supervision.

The next comparison should hold the parent, mechanism-token budget and
story replay fixed, and change **what** fills the target slice: repeated
template examples versus fresh mechanism examples that vary the
expression and state path. Require a learnable positive control before
treating the controller's rankings as a useful steering signal. Measure
seen fit, new forms and new compositions separately; use a fresh transfer
panel for the next comparison. This is a data intervention, not an
argument to scale the same mix or to switch to RL.

The [eligibility coverage follow-up](eligibility-coverage/RESULTS.md) holds the 10M parent and budget fixed and changes the actual examples rather than the stratum weights.
