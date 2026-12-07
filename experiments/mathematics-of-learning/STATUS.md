# Current research status

- **Active: MOL-00**, instrument calibration. [First protocol and readout](mol-00/README.md) | [Rank-curve decision](mol-00/rank-curve/RESULT.md).
- **Known:** the instrument flags non-identifiability and recovers a declared noiseless law under full rank. On the second panel, a fixed rank-aware design recovered at 23 labels; uniform passed the predeclared recovery bar at 28, the first tested passing budget.
- **Still uncertain:** whether this transfers to a neural learner, another world, or real-data acquisition costs. No new trainer capability follows from this result.
- **One next action:** design a bounded CPU neural acquisition comparison, holding architecture, loss-bearing targets, and holdout constant. Use exact unseen-answer behavior and a uniform baseline, not just text loss.
- **State:** two CPU analytical comparisons complete; dense Try wiring checked. No GPU work or later stage started. [Stable findings](LEARNINGS.md) link the receipts; [copyable experiment card](EXPERIMENT-CARD.md) sets the stop or promote rule before each run.
