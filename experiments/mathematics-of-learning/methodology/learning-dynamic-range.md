# Deep Well: learning dynamic range

This is a measurement lens across MOL-04, MOL-05, MOL-06, MOL-09 and
MOL-10. The astronomy analogy suggests a question: can training preserve
weak but repeatable structure alongside the dominant signal? It does not
imply that layers are wells, model parameters are sensor bits, or a second
pathway is needed. Leave the active experiment and its gates unchanged.

The [retained stable-key specimens](../../lookup-stable-key/REFERENCE-SPECIMENS.md) separate a strong first-component readout from complete output binding, with the source and exact answers preserved. This is a controlled readout contrast, not an established weak-fact or memory capacity result.

## What to separate

| Property | Evidence to record | What it does not establish |
| --- | --- | --- |
| Numerical precision | At the same weights and inputs, compare named dtypes against a higher-precision reference; record the difference in logits or applied updates and the error tolerance. | Surviving floating-point bits don't measure semantic information. |
| Information depth | On a known source, estimate which declared source variables are recoverable from a frozen representation with a capacity-limited readout. Report the true source-only and label-shuffled nulls. | A successful readout needn't be available to the model's own output; a failed probe doesn't bound information from above. |
| Learning dynamic range | Score strong and weak relationships **in the same model**, across checkpoints. Vary how often a relation is observed separately from how much trusted evidence a single occurrence carries. Count independent observations and repeats separately. | Pooled loss may improve even as a rare target gets worse. Novel patterns absent from the source aren't low-prevalence observations. |
| Retention | Repeat the fixed readout before and after matched subsequent training or interference, with unchanged controls. | Stability on an old prompt doesn't prove transfer or successful reuse. |
| Computational accessibility | Compare a readout with the model's own open answer, evidence-flip response and unchanged sham. Measure on held-out families. | Correct ranking over a short list is neither open recall nor justified reasoning. |
| Reconstruction or complementarity | Test whether combining two views beats the best single view at matched training, inference and storage cost. Measure overlap, remove each component, and include a sham view. | A larger beam, more parameters, or greater residual energy doesn't identify complementary information. |

Use the [experiment card](../EXPERIMENT-CARD.md) to declare each measured
relationship, source or oracle, prevalence, evidence strength or noise,
description/compute cost, and decision. Pin the split, dtype, checkpoint
and units. Keep raw counts and uncertainty on individual strata. One
minimal example distinguishes a **rare, reliable exception** from a
**frequent, unreliable cue**; the two can have equal average weight and
different value. Use existing Model Lab scoring and receipts before proposing
a general instrument, and calibrate any new measurement on a source with
known answers and on a control that cannot contain the signal.

## Apply it to evidence we already have

- **MOL-00 separates identifiable from merely correct.** The analytical
  cube distinguishes identification of a full system, enough evidence
  for one query, and apparent correctness without that evidence. It is a
  calibration, not a neural result. The closed cube branch stays closed.
  [Query evidence](../mol-00/query-coverage/RESULT.md)
- **TinyStories separates energy from recoverable signal.** Two synthetic
  arms with the same mean squared residual energy (0.500) had paired
  inner products near 0.330 and zero. On real checkpoints the frequency
  control explained nearly all of the early excess over the drift null.
  Do not infer useful residual memory from a large residual, or that
  ordinary text has a measured signal-to-noise ratio here.
  [Gradient-routing evidence](../../tinystories/gradient-routing/README.md#what-we-learned)
- **Lookup separates exposure, access, and chronology.** The [source
  audit](../../lookup-batch-grouping/PROJECTION.md#source-prevalence-check)
  found no training instances of the two held-out label offsets in
  either inputs or targets. It measures transfer to recombinations,
  not retrieval of a rare observation. [Expanded candidate
  scoring](../mol-02/reciprocal-query-coverage/README.md#can-the-novel-answer-beat-familiar-completions)
  also showed why restricted ranking isn't proof of access in generation.

For relationships that a source already determines, [compiled conditional
memory](compiled-conditional-memory.md) separates fixed payloads from
learned access, interpretation and reconstruction.

## Prior work and limits

[Equitz and Cover](https://research.ibm.com/publications/successive-refinement-of-information)
give conditions for successive refinement under a defined source and
distortion, not a universal guarantee for a nested model representation.
[Saxe et al.](https://arxiv.org/abs/1312.6120) provide exact learning
dynamics in deep linear settings, a place to calibrate a spectral
instrument. [Jacot et al.](https://arxiv.org/abs/1806.07572) motivate
measuring function-space sensitivity under the kernel regime rather
than treating parameter movement as capability. [Matryoshka Representation
Learning](https://proceedings.neurips.cc/paper_files/paper/2022/hash/c32319f4868da7613d78af9993100e42-Abstract-Conference.html)
offers a trained nested-embedding control.
[Gradient Surgery](https://arxiv.org/abs/2001.06782) offers a controlled
gradient-interference intervention in multitask settings. None of these
establishes that a small language model benefits from a complementary
Engram, PKM, nested path, or extra supervision. Compare against shared
representations, balanced data and conventional capacity where appropriate.

For later joint cognitive systems work, condition the value of deeper
computation on task-specific evidence gaps and user corrections, not a
global classification of a person's expertise. Reuse a verified solution
when it beats rebuilding at equal usefulness and lifetime cost. This is
a linked question, not a new execution queue.

[Adaptation Spectroscopy](adaptation-spectroscopy.md) poses the inverse
problem: given a relationship to add, predict the cost and disturbance
of incorporating it before running the adaptation.

[Matched-accuracy evidence calibration](rare-evidence-calibration.md) separates how often a cue appears from how reliable it is. The two analytic oracles tie on top-one accuracy and differ by about elevenfold in information; native packing preserves both distributions.
