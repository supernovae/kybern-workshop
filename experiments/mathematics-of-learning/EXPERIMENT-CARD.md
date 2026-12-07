# Research experiment card

Use this in the first real recipe under a stage. Leave future stages in the program index until there is a specific experiment to run.

## Before the run

- **Question and source:** What decision should this answer? Link the earlier finding, its scope, and the condition that makes this follow-up worth running.
- **Competing explanations:** What would we expect under each? Name the one thing that changes, the strongest feasible baseline, and the controls that can catch a false win.
- **Comparable inputs:** Pin declarations, Lab revision, seeds, data/tokenizer or oracle, split, backend and precision. State the observation or target budget, and what will be measured end to end.
- **Decision rule:** Say what earns adoption, what would keep the default, and what would leave the result inconclusive. State the stop point. Keep any final test unreachable during selection.
- **Reproduce:** Give native commands and expected outputs. If an existing command can run it, do not build another one. If blocked, write the smallest reusable gap and a neutral acceptance test for Model Lab.

## After the run

Record the actual protocol, run IDs, receipt links and digests; include failures, exclusions, skipped comparisons and actual resource costs. Report raw denominators, not just percentages. Distinguish proof, measurement and explanation. Say what generalization was not tested.

Write **one line per decision or reusable lesson** in [LEARNINGS.md](LEARNINGS.md), not one line per job. Link the full receipt instead of copying run history. Update [STATUS.md](STATUS.md) with one next discriminating action or an explicit blocker. If a result overturns an earlier decision, link both and mark the old one superseded; never rewrite the original receipt.

A stage is ready to hand off when another person can answer: *Why this test? What happened? What should I do next without rereading chat?*
