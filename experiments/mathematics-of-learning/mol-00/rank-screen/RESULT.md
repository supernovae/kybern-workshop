# MOL-00.3: Screened random matched greedy at 23 noiseless labels

[Protocol](README.md) | [Per-stream results and native receipt hashes](result.json) | [Previous sweep](../rank-curve/RESULT.md)

| Acquisition | Full rank and holdout RMSE <= 1e-9 | Median condition | Median noise gain |
| --- | ---: | ---: | ---: |
| First uniform draw | 4/8 | — | — |
| Screened uniform, up to eight proposals | 8/8 | 23.96 | 4.57 |
| Greedy | 1/1 deterministic design | 4.16 | 1.77 |

Screening took 1–7 proposals per stream (median 2). All three acquired
23 labels after selection. The first draw also scored 4/8 on held-out
prediction alone. All train/test masks were disjoint, oracle error was
zero, and restricted designs stayed at rank 16. Four native batches took
about 8 ms each internally on one CPU thread (NumPy 2.5.3), including
diagnostic fits but excluding startup. Eight streams share one world and
holdout; this is not a measure of real label collection cost.

**Mathematics.** With a correct noiseless basis, full rank identifies the
coefficients. When rank is deficient, a held-out prediction is uniquely
identified across all compatible coefficients exactly when its feature
row is in the training row span. All compatible solutions differ by a
training null-space vector, and precisely those rows annihilate that
space. A rank-deficient fit can also make a correct prediction for the
particular true law by coincidence. Exact answers alone cannot tell
which happened.

**Decision.** Screening cleared the frozen 7/8 gate. Close this noiseless
rank/budget sweep. Keep screened uniform as the strong known-basis
control; no bespoke greedy sampler or trainer change follows.

**Robustness under assumptions.** Greedy's predicted RMS error coefficient
is 61% lower than the median screened design under independent,
equal-variance observation noise and a correct linear basis. Keep greedy
as a candidate if a live problem has meaningful label noise; this does
not establish robustness under correlated errors, a wrong basis or
neural optimization. Next qualify the neural learner against an easy
structured positive control and an independent-label negative control.
