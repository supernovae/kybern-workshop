# Research experiment card

Use this in the first real recipe under a stage. Leave future stages in the program index until there is a specific experiment to run.

## Before the run

- **Question and source:** What decision should this answer? Link the earlier finding, its scope, and the condition that makes this follow-up worth running.
- **Competing explanations:** What would we expect under each? Name the one thing that changes, the strongest feasible baseline, and the controls that can catch a false win.
- **Comparable inputs:** Pin declarations, Lab revision, seeds, data/tokenizer or oracle, split, backend and precision. State the observation or target budget, and what will be measured end to end.
- **Decision rule:** Say what earns adoption, what would keep the default, and what would leave the result inconclusive. State the stop point. Keep any final test unreachable during selection.
- **Reproduce:** Give native commands and expected outputs. If an existing command can run it, do not build another one. If blocked, write the smallest reusable gap and a neutral acceptance test for Model Lab.

## When measuring learnability

Keep separate curves on the same saved checkpoints rather than collapsing them to one score.

| Behavior | What earns credit | What does not qualify |
| --- | --- | --- |
| **Factual recall** | Recover a trained fact without the answer in context, under a changed query surface; separate repetition counts and post-interference retention. | Exact replay with the answer printed in the input; label it format/fit instead. |
| **Abstraction** | The same rule works on new values, identifiers or held-out families. A decisive edit changes the answer and a matched irrelevant edit preserves it. | Correctness under paraphrase alone, or a proxy that a shortcut can pass. |
| **Composition** | Solve an untrained combination of independently qualified primitives. Score the joint case, the standalone primitives, and a deterministic oracle or shortcut control. | Unfamiliar syntax by itself; failure of a whole task when a required primitive never qualified. |

Plot observed capability versus applied targets and wall time, with parameter count, active compute, architecture, optimizer, exposure profile and precision as conditions. Report raw paired counts and seed spread. Report the first **observed sustained** threshold with the checkpoint interval (or not reached by budget), and a continuous score such as correct-vs-foil margin where available. A threshold gap can be metric granularity rather than sudden acquisition ([metric sensitivity study](https://arxiv.org/abs/2304.15004)). Track causal evidence alignment separately from both exact correctness and confidence. Use existing commands and receipts first; no new dashboard or trainer is required.

For cross-domain claims, first render the **same executable underlying rule, evidence and holdout** in two surfaces, such as Python, symbolic arithmetic, or a small dimensionally checked physical system. Record tokenization, prompt and answer lengths, available evidence, independent observations versus repeats, primitive difficulty and composition depth. Match budgets and use a verified oracle; vary one knob before crossing domains, sizes or architectures. A different curve across matched renderings is evidence about representation, not that one entire domain is harder. Changing both the rule and the domain cannot isolate why capacity requirements moved. [Cross-domain loss scaling](https://arxiv.org/abs/2010.14701) motivates measurement, but cross-entropy curves do not establish the same thresholds for causal or compositional behavior.

The current list-lookup assay measures in-context retrieval and transfer to held-out values and names. Its exact training-item score is a fit control, and its unfamiliar syntax slice does not establish multi-step composition. Use the existing [single-operator versus composition study](../darkmatter/capability-directed/iterator-state/README.md#standard-library-composition-emitted-versus-consumed-counts) as a warning: high count scores coexisted with weak next-value primitives, so its low strict composition score did not isolate a composition limit.

When the question is about weak but known source structure, add the optional [dynamic-range readout](methodology/learning-dynamic-range.md): record independent exposure and conditional evidence strength separately, then compare held-out recovery, retention and native use. Do not add a measurement just to fill fields.

## After the run

Record the actual protocol, run IDs, receipt links and digests; include failures, exclusions, skipped comparisons and actual resource costs. Report raw denominators, not just percentages. Distinguish proof, measurement and explanation. Say what generalization was not tested.

Write **one line per decision or reusable lesson** in [LEARNINGS.md](LEARNINGS.md), not one line per job. Link the full receipt instead of copying run history. Update [STATUS.md](STATUS.md) with one next discriminating action or an explicit blocker. If a result overturns an earlier decision, link both and mark the old one superseded; never rewrite the original receipt.

A stage is ready to hand off when another person can answer: *Why this test? What happened? What should I do next without rereading chat?*
