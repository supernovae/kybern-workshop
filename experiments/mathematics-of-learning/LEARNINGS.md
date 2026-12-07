# What we learned and what it changed

[Program](README.md) | [Current handoff](STATUS.md) | [Experiment card](EXPERIMENT-CARD.md)

Use this index for conclusions that change a decision. Keep detailed measurements with the recipe. IDs remain stable if a later experiment supersedes a decision.

| ID | Lesson and scope | Evidence | Decision / when to revisit |
| --- | --- | --- | --- |
| MOL-00-L01 | In the noiseless six-factor calibration, 23 observations are enough only if the declared 23-column design has full rank. Three random draws gave 23, 23 and 22; deliberately fixing one sign gave 16. This is not an observed label saving. | [MOL-00.1](mol-00/results/2026-12-07.md) | Measure the random recovery curve before paying for a special sampler. |
| MOL-00-L02 | More fitted structure does not help independent labels; with a known higher-order law, the additive fit misses structure even when identifiable. Training fit, rank and untouched prediction answer different questions. | [MOL-00.1](mol-00/results/2026-12-07.md) | Keep both negative controls when testing neural acquisition. Revisit only after a predeclared correlated or noisy world changes the assumption. |
| MOL-00-L03 | Both one-update dense CPU Try arms trained and scored, which qualifies the wiring only. | [Native Try receipt summary](mol-00/results/2026-12-07.md#native-cpu-wiring-check) | Reuse native Try for a real neural follow-up; do not promote an architecture from this smoke result. |
| MOL-00-L04 | On one fresh eight-state holdout, uniform recovery rose from 7/16 at 23 labels to 13/16 at 25 and 15/16 at 28. One label-blind design recovered at 23. This is the first tested passing random budget, not a universal rate or a neural result. | [MOL-00.2, readout](mol-00/rank-curve/RESULT.md) | Stop scanning this cube. Carry a uniform control into a tiny neural acquisition test; keep the trainer default unchanged. |
| MOL-00-L05 | Label-blind rank screening recovered in 8/8 streams at the same 23 labels; the first unscreened proposal recovered in 4/8. Greedy has lower analytical noise gain under an independent observation-noise model. | [MOL-00.3](mol-00/rank-screen/RESULT.md) | Close noiseless rank sweeps. Carry screened uniform as the strong control when the basis is known; retain greedy only for a live robustness question. |
| MOL-00-L06 | The first neural assay failed its positive control: exact generation all length-limited, ranking at chance even in reconstructed training contexts. | [MOL-00.4](mol-00/neural-positive/RESULT.md) | Verify targeted supervision before claiming a coverage effect. Do not scale this assay on loss alone. |
