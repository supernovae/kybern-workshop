# DarkMatter capability experiment results

Record each completed, failed, or inconclusive iteration here. Add the
question, treatment and control, seed, Lab revision, data and evaluation
digests, run and checkpoint IDs, measured cost, outcome, and the decision
that followed. Keep the measured per-condition results and learning curves
alongside the summary. Keep weights, raw corpora, and full working directories
in the run store.

## 2026-11-30 local ROCm series

The training runs used one RX 7900 XTX under WSL2 ROCm, PyTorch 2.15.0+rocm10.0,
and FP32. The teacher-format comparisons used a pinned local Qwen2.5-Coder
7B via Ollama. The synthetic typed-decision experiments used verified actions
from the scripted simulator policy. All model comparisons here use one seed.

| Iteration | Measurement | Outcome | Evidence |
| --- | --- | --- | --- |
| CPU and ROCm capability smoke | Dense and lexical Engram runs, 16 targets per arm | Each of six checkpoint observations per backend scored 0/30. | [CPU record](2026-11-30-cpu-smoke.md) · [ROCm record](2026-11-30-rocm-smoke.md) |
| Policy-synthesis rehearsal | 984,000 parameters and 414 supervised targets per continuation | The parent and both arms completed 0/4 fresh episodes. The fixture produced no changed program pair. | [Native run and evaluation summary](2026-11-30-policy-rehearsal.json) |
| Local teacher output | Eight workflows, two source conditions, and one revision each | Ordinary text produced 32/32 invalid programs, JSON-object decoding 28/32, and the prototype simulator schema 0/32. The schema selected programs completed 16/32 episodes per source condition. No pair qualified for student training. | [Collection receipts and attempt diagnostics](2026-11-30-teacher-output.json) · [Lab #816](https://github.com/supernovae/model-lab/pull/816) |
| Engram recall | Dense and hybrid matched at 65,536 tokens. The hybrid was also scored with Engram bypassed. | Every condition scored 1/16 each on recall, retrieval, and override at the endpoint. Hybrid held-out loss was 1.1757 versus 1.1816 dense. | [Named checkpoint trajectory](2026-11-30-engram-recall.json) |
| Typed decisions | 910,464 parameters. A 1,048,576-target bootstrap followed by two 4,096-target continuations. | Held-out action accuracy ranged from 6.7% to 7.9% at 7.8% chance. All four checkpoints completed 0/48. Training-state scores also stayed near chance. | [Run summary](2026-11-30-typed-decisions.json) · [Episode outcomes](2026-11-30-typed-rollouts.csv) · [Recipe](../typed-decision-rocm/README.md) |
| Two-choice positive control | Same bootstrap, label-only loss, two state views and two learning rates | At `0.0003`, both views fit 64/64. On fresh views, full state scored 19/64 and named-item state 53/64. Both views stayed at chance at `0.002`. | [Panels, protocol digests, and learning curves](2026-11-30-two-choice-control.json) |
| Action widening | Same parent, 32 training and 32 fresh layouts, two visible items in both arms, and 16,384 option-label targets per arm | With two choices, fresh accuracy was 96/128 with 24/32 states correct in every presentation. With four, it was 33/128 with 2/32 states correct in every presentation. | [Matched protocol and calibration curves](2026-11-30-action-width.json) |

### Action widening

Each case had one verified progress-making action. In the four-choice arm,
the additional two actions targeted the second visible item and made no
progress. The two-choice arm repeated both orders to match the four
presentations per case. Train and fresh layout groups were disjoint.
The action-width report records the named parent, dataset and output hashes,
target counts, prompt tokens, accuracy by training update, negative
log-likelihood, Brier score, confidence, and option-order sensitivity.

The four-choice arm fit all 128 training views. Its endpoint mean confidence
on fresh views was 97.5% with 25.8% accuracy. The two-choice arm reached
75.0% accuracy with 96.9% confidence. Chance was 25% and 50% respectively.
The repeated views share 32 underlying states per split. These direct
label-only diagnostics used the Lab model and readout. They saved aggregate
curves and exercised no closed-loop episodes.

Keep action widening at this scale. The next comparison should hold layout
and targets fixed and compare a flat four-way readout with choosing a
candidate item and then its verb. Measure completion on fresh layouts only
after the choice-level transfer and confidence checks improve.
