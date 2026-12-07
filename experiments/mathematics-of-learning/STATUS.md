# Current research status

- **Active (T1/T4):** Does coverage help a learner that is not given the rule basis?
- **Evidence:** [MOL-00.1](mol-00/results/2026-12-07.md) qualified the instrument, [MOL-00.2](mol-00/rank-curve/RESULT.md) separated exact predictions from coefficient identification, and [MOL-00.3](mol-00/rank-screen/RESULT.md) got 8/8 exact recoveries with rank-screened uniform at 23 labels against 4/8 first draws.
- **Resolved / pruned:** Stop noiseless rank and intermediate-budget sweeps; no bespoke greedy sampler for this setting. Greedy's lower modeled noise amplification stays a separate lead. Combine the first MOL-01/02 acquisition checks in one neural assay; defer model shape, memory, retention and cross-family variants until the assay is interpretable.
- **Open explanations:** A neural learner might exploit balanced coverage, find different features, or use surface shortcuts. Unknown bases, misspecification, label noise and real acquisition costs are separate uncertainties.
- **Next gate:** Qualify native CPU exact-answer scoring with a simple rule, disjoint seen/unseen configurations and matched independent labels. Only compare uniform and screened selection if a positive control can learn and transfer. The previous one-update Try verified wiring alone.
- **Resources / blockers:** Existing local CPU only; small generated data, no GPU or paid compute at this gate. No known technical blocker; the neural assay is unqualified.
- **DarkMatter:** No architecture, data-policy or scale-up recommendation from this calibration.
