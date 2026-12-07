# Current research status

- **Active: MOL-00**, instrument calibration. [Question and protocol](mol-00/README.md) | [Observed results](mol-00/results/2026-12-07.md).
- **Known:** 64 configurations, 23 declared coefficients. The rank-aware acquisition reached 23/23 at 23 observations. Uniform reached 23, 23 and 22; restricting one sign always gave 16. The oracle and matched noiseless fits behaved as predicted; rich fitting did not help independent random labels.
- **Still uncertain:** how often the gap appears beyond three random draws or a single untouched panel, how much it costs at larger sizes, and whether acquisition helps a neural learner. This is not evidence against scaling.
- **Next discriminating test:** measure random full-rank rate at and just above 23 labels with a new predeclared holdout. Promote a neural acquisition comparison only if that test finds a useful gap or there is a concrete reason to measure neural deviation from the analytic control.
- **Capabilities and blockers:** the reusable CPU design diagnostic is the only new Lab capability. Native Try completed the dense wiring check. No GPU work, real neural acquisition test, large run, or later stage has been started.
