# Mathematics of Learning: research thesis

[Research questions](README.md) | [Current decision](STATUS.md) | [Findings](LEARNINGS.md)

Can the mathematical structure of knowledge, representation, optimization and computation explain how systems acquire, retain, generalize and apply capabilities, and help them do so with less real compute? Next-token prediction already learns useful capabilities by compressing observations. We want to know when that compression yields reusable rules, when it stores facts or shortcuts, and which changes improve the compute–capability frontier on commodity hardware.

Conventional scaling is both a competing explanation and a reference. An improvement might shift efficiency constants, scaling exponents, capability thresholds, resource allocation or system cost. If a well-tuned conventional baseline wins, document where and use that result. DarkMatter can benefit from these decisions; its architecture does not determine the answers.

| Hypothesis | What to distinguish |
| --- | --- |
| **T1. Mathematical learnability** | Can entropy, identifiability, redundancy, interaction order, dimensionality, compositionality, observability or uncertainty predict acquisition cost better than token count? Test whether the relationships survive changes in surface representation and domain. |
| **T2. Memorization and generalization** | Facts and exceptions may need storage; reusable rules may be computed. Test whether memory and computation can be sized separately to reduce interference. Score recall, derivation, composition, retention and uncertainty separately. |
| **T3. Representations and learning dynamics** | Trace exposure through gradient, realized update and representation change to actual capability change. Width, depth, rank, attention, memory, output parameterization and optimizers are candidates; large gradients alone are not evidence of learning. |
| **T4. Combinatorial compression** | Test genuinely new combinations when many configurations depend on relatively few rules. Compare coverage, contrastive examples, representations and objectives against matched conventional and independent-label controls. Missing abstractions and intrinsic complexity are different problems. |
| **T5. Directionality and intervention** | Measure consequences, invariants, uncertainty, goal drift and recovery under interventions and novel sequences. A goal can be a set of acceptable states; deterministic outputs do not imply reliable control. |
| **T6. Joint cognitive systems** | Test whether shared textual, symbolic, geometric, graphical or executable representations of goals, dependencies and uncertainty reduce human corrections, coordination and unintended effects. This need not involve training a model. |
| **T7. Computational amortization** | Determine when repeated reasoning should become a portable rule, tool, database, learned representation or hybrid. Count human and computational cost over its lifetime, including verification, repair and reuse under change. The goal includes more human agency and less repeated work. |

[Deep Well](methodology/learning-dynamic-range.md) connects T2–T4 and T7: when weak source relationships are present, measure what is acquired, retained and usable before proposing a different representation. It does not add a stage or change the active question.

[Adaptation Spectroscopy](methodology/adaptation-spectroscopy.md) connects T1–T3 and T5: with a frozen model and a declared new relationship, measure what change would reach it while preserving behavior that should stay put.

[Structural Learning Spectroscopy](methodology/structural-learning-spectroscopy.md) connects T1, T4–T7: distinguish correct source information from correct delivery and scoped use, then test whether independently verified transitions reduce acquisition or serving cost.

## How evidence changes the program

Before running anything, name the live uncertainty, competing explanations, what existing evidence or mathematics can settle, the cheapest discriminating test, and which decision changes under each outcome. Separate proof, measurement, mechanistic interpretation and conjecture. State assumptions, test counterexamples and reserve fresh evaluations for confirmation. Match tokens, compute, model capacity and wall time where relevant; include preparation, evaluation and serving costs when they change the decision. Micro-model effects need independent confirmation before they inform a foundation model.

After a result, explicitly advance, narrow, confirm, consolidate, prune, pivot, promote or close the relevant question. The program is a map, not a required sequence. Preserve original hypotheses, recipes and negative results. Keep the live question, competing explanations, resources, blockers and decision in [STATUS.md](STATUS.md); keep exact commands and evidence with the independent experiments.

Continue bounded and reversible work within authorized resources without waiting for another prompt. Stop or escalate for real blockers, exhausted resources, consequential changes outside scope, low expected value, a warranted pivot or a met development objective. Do not spend unlimited compute proving the thesis. Workshop records the science; Model Lab stays neutral and adds reusable capabilities when an experiment demonstrates a real need. Success is a better explanation and a better decision, even if it eliminates most of the planned experiments.
