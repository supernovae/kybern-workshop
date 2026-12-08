# Adaptation Spectroscopy

Given a frozen model, a known original source, and a new relationship,
can we predict **how much new evidence and work it will take**, how
reliably the relationship will generalize, and what existing behaviors
will change? [Deep Well](learning-dynamic-range.md) asks what useful
information survives and remains accessible. This direction starts
with the destination we want and works backward to the smallest
update or external representation that can reach it.

This connects MOL-04 (accessible capacity), MOL-05 (optimization and
interference), MOL-06 (memory and specialization), and MOL-09
(cost and scaling). It is a cross-stage direction. It does not change
the current decision in [STATUS.md](../STATUS.md), reorder the
[Learning Collider](learning-collider.md), or authorize a new run.

The [retained stable-key specimens](../../lookup-stable-key/REFERENCE-SPECIMENS.md) give matched starting functions and known-source behavioral anchors for future comparisons of calculated interventions, conventional adaptation, and external memory. They do not authorize an intervention or establish a mechanism.

## Specify what is new

Pin the original source, base checkpoint, and oracle for both the new
relationship and the behavior that should survive. Use controlled
cases with known boundaries:

| Relationship | What would count as integration? |
| --- | --- |
| New instance of a known abstraction | Transfer the established rule to unseen values and surface forms. Test the unchanged checkpoint first; it may already do this. |
| Independent new fact | Recall the fact from independently phrased queries without it printed in the prompt. Use withheld arbitrary facts as a guessing control. |
| Novel composition | Apply a new combination on held-out instances while both primitives still pass on their own and in the joint context. |
| Exception | Change the answer only in the exception's declared scope. Test nearby cases where the old rule still holds. |
| Contradiction or replacement | Follow the stated source of authority in scope and preserve the earlier answer outside it. Separate a context-specific override from a deliberate replacement. |
| New governing relationship | Generalize across fresh instances of the new law and reject plausible old-rule foils. Use designed observations that distinguish the competing rules. |

Report independently: (1) source information needed for generalization
(independent observations or an analytic lower bound, and repeats);
(2) optimization effort (updates, applied targets, wall/device time
and censoring); (3) recoverability from frozen features versus native
use; (4) adapter rank/bytes, memory entries/bytes, or tool state
required at a fixed quality bar; and (5) change to established behavior
per invariant, including unrelated anchors, nearby exceptions and
retention after subsequent adaptation. A small weight change can have
a large behavioral cost. Track preparation, measurement, adaptation,
verification, and serving costs rather than counting just training steps.

## A calibration with an exact answer

At a named checkpoint θ₀, let **A** be the Jacobian of the selected
new-task outputs (e.g., correct-vs-foil logits or margins) and **B**
the Jacobian of the old outputs to preserve, both with respect to the
same allowed parameters. Let **r** be the desired new-output change.
Use a declared parameter metric; the following calibration uses
ordinary Euclidean coordinates. If **P** is the orthogonal projector onto the null space
of **B**, the exact linearized problem becomes:

```text
C = A P
minimum-norm update with the best reachable fit: δ* = C⁺ r
unreachable residual under zero first-order disturbance: r − C δ*
```

Here C⁺ is the Moore–Penrose pseudoinverse. Its solution lies in the
range of Cᵀ, which is contained in the null space of B. If the residual
is zero, this is the smallest Euclidean update that attains r while
keeping Bδ=0. Otherwise the residual is the closest one can get under
those constraints in this **linearized** model. Report infeasibility
as such rather than interpreting it as missing training data.

For example, take B = (1, 0), r = 1. New-task rows A = (1, 0) and
A = (0, 1) have identical norms and starting residuals. The former is
unreachable without disturbance; the latter is reached by (0, 1)
with zero disturbance. The unit row A = (24/25, 7/25) is reachable
without disturbance, but needs (0, 25/7). A measured singular value
only matters in relation to the desired correction, and a local
least-change result is not a guarantee about nonlinear fine-tuning.

For finite tolerances, compare reachable error at different old-task
disturbance budgets instead of insisting on exact invariance. Candidate
diagnostics include the spectrum of the projected Jacobian, how much
of r lies in its well-conditioned directions, and the minimum update
cost under a declared metric. The old-task model Fisher can approximate
local predictive KL under regularity and a fixed anchor distribution;
a label-conditioned empirical Fisher is a different quantity. State
which was estimated and how it is damped. The tangent kernel, J Jᵀ,
describes output sensitivity in the selected parameterization. Its
eigenvalues can describe linearized optimization under stated
assumptions, not an AdamW step count. An adapter may have directions
that a linearization at its particular initialization misses.

Use the tiny exact cases to check numerical rank, tolerances and
minimum change, then prefer Jacobian-vector and transpose-vector
products, low-rank sketches, and iterative solves when a real task
warrants them. Check the approximation on small exact problems and
compare linearized predictions with actual held-out behavior.

## What would earn a neural comparison?

Use an already learnable source and preserve its known answer key.
First run the unchanged checkpoint against the new and old panels,
and verify that the intended abstraction or source control qualifies.
Use one competitive conventional adaptation on a known-rule extension
and a matched independent fact or scoped exception before expanding
the methods. Vary independent evidence separately from repeat exposure.
Fit or tune a predictor on a development cohort only; freeze it before
opening adaptation trajectories from independently trained base checkpoints (not adjacent checkpoints of one run),
source families and adaptation random streams. If the predictor consumes
labeled adaptation examples, charge them to its evidence budget.

The baseline predictors include initial target loss, model size,
adaptation exposure, a cheap frozen-feature similarity score and,
when practical, [LogME](https://proceedings.mlr.press/v139/you21b.html).
Compare forecasts of probability/effort to reach the **same** novel
capability at a fixed retention floor, plus disturbance on independent
old examples. Keep failure by budget separate from an observed pass.
If a diagnostic offers no better decision than the cheap baseline or
costs more than it saves, leave the baseline in place. Run
full fine-tuning, LoRA, conditional memory, complementary paths,
or a deterministic external mechanism only when the qualified assay
creates a choice between them. A fixed tool may solve the operation
without changing model weights; score it as external system capability
and account for its storage, lookup, verification and serving costs.

Reuse the [experiment card](../EXPERIMENT-CARD.md), existing checkpoint
and exact-evaluation interfaces, and paired run records. Add a reusable
measurement to Model Lab only when an active comparison exposes a
specific gap. One successful edit or a clean fitted spectrum is not
evidence of generalization.

## Research to build on

- [Scaling Laws for Transfer](https://arxiv.org/abs/2102.01293) defines
  effective transferred data relative to scratch training in tested
  distributions. It is not an estimate of independent observations for
  a particular new rule.
- [LogME](https://proceedings.mlr.press/v139/you21b.html) is a cheap
  frozen-feature evidence comparator for ranking transfer candidates.
- [A Kernel-Based View of Language Model Fine-Tuning](https://proceedings.mlr.press/v202/malladi23a.html)
  and [Linearization Explains Fine-Tuning in Large Language Models](https://proceedings.neurips.cc/paper_files/paper/2025/hash/becc00fe2e0ade58213cff16a166fa25-Abstract-Conference.html)
  motivate testing when the local kernel or linearized model predicts
  fine-tuning. They do not remove the need to check the local regime
  and old-task constraints.
- [Scaling Laws for Forgetting during Finetuning with Pretraining Data Injection](https://proceedings.mlr.press/v267/bethune25a.html)
  gives a measured forgetting and replay reference. Evaluate retention
  alongside the new task rather than equating it with parameter norm.
- [ROME](https://arxiv.org/abs/2202.05262) gives a targeted factual-update
  comparator with specificity and generalization tests. A successful
  factual edit does not establish acquisition of a new law.
- [AlphaEdit](https://proceedings.iclr.cc/paper_files/paper/2025/hash/29c8c615b3187ee995029284702d3f43-Abstract-Conference.html)
  applies null-space preservation to targeted editing. The proposed
  comparison here is whether measurable local constraints predict
  adaptation cost on untouched tasks and save resources after
  accounting for the diagnostic.
- [Successive Refinement of Information](https://research.ibm.com/publications/successive-refinement-of-information)
  motivates a budget-versus-distortion comparison when distortion is
  explicitly defined. It does not establish that information in a
  checkpoint naturally comes in independently editable layers.
