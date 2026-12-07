# The fewest labels did not make the best noisy evidence plan

[Frozen comparison](README.md) | [Exact weights and results](result.json)

All values below are prediction variance in units of independent,
equal-variance measurement noise. Lower is better. The same held-out
query is never measured; the rule class is known and correctly specified.

| Rule | Measurements | Repeat smallest face | Broad full-rank | Query-directed shells | Continuous lower bound |
| --- | ---: | ---: | ---: | ---: | ---: |
| Additive | 6 | 1.500 | 1.000 | 0.375 | 0.375 |
| Additive | 12 | 0.750 | 0.542 | 0.188 | 0.188 |
| Additive | 24 | 0.375 | 0.238 | 0.094 | 0.094 |
| Additive | 31 | 0.291 | 0.231 | 0.073 | 0.073 |
| Pairwise | 16 | 3.167 | 1.000 | 1.000 | 0.766 |
| Pairwise | 24 | 2.083 | 1.000 | 0.531 | 0.510 |
| Pairwise | 31 | 1.600 | 1.000 | 0.402 | 0.395 |

The broad design beats repeating the smallest face at all seven matched
budgets. A query-directed design can beat broad coverage when it uses
which *other* measurements matter. At budget 24, the pairwise shell plan
cuts prediction variance by about 47% relative to broad coverage. Both
estimators put exactly the same signed weights on the same 16 masks.
Broad coverage measures eight additional masks with zero weight for
this query; the shell design instead takes eight fresh measurements of
the 16 useful masks. This is a remeasurement gain, not a gain from
observing more distinct configurations. Neither comparison scores
full-rule recovery; both score one fixed query.
All 31 distinct pairwise rows give variance 1, independently checked
against the full-cube information matrix minus the held-out row.

## Fixed labels and wrong assumptions

When each mask instead has one fixed error, repeated reads share that
error. At budget 24, the pairwise shell plan rises from **0.531 to 1.000**,
tying broad coverage; the minimal face rises from 2.083 to 7.000.
The fixed-error additive shell reaches 0.375 at all tested budgets
because it always uses the same six distinct masks; broad coverage
is better by budget 24. Repeating a corpus example does not provide a
new independent label. This calculation does not address the separate
benefit of giving an optimizer more exposure to a fixed example.

For the one predeclared missing interaction with unit amplitude, the face
underestimates the query by 1 in both classes. The shell underestimates by
0.25 in both; broad underestimates by 0.25 for pairwise, and by 0.31 to 0.50
for additive across these budgets. Lower variance does not remove
systematic bias, and this one perturbation gives no worst-case guarantee
under an incorrect basis.

## Why shells and how to reproduce

For a fixed point with a symmetric candidate pool, permutation-averaging
signed observation weights preserves the unbiasedness equations and does
not increase their sum of absolute values. For radial weights, those
equations are the degree-d moment equations in Hamming distance: the
permutation averages of products of up to d mismatch indicators are
polynomials of that degree. A minimum-absolute-weight solution exists
on at most d+1 radii by the extreme-point argument for the linear program
in positive and negative weight parts. The winning shells are (1,5)
with weights (5/4,-1/4) and (1,3,5) with (15/8,-5/4,3/8), respectively.

For B independent measurements, if n_i is the count at point i and w_i
its signed total weight, variance is the sum of w_i^2/n_i. Cauchy-Schwarz
lower-bounds this by (sum |w_i|)^2/B, attainable with continuous allocations
proportional to |w_i|. The tested integer allocations need not attain it.
For fixed per-mask noise, use sum w_i^2 instead. Compute omitted-term bias
as the weighted omitted-term values minus the true omitted-term value at
the query. All comparisons verify unbiasedness exactly in the declared
basis. The receipt stores counts and rational weights to recompute each
cell directly; no sampling seeds or hardware-dependent fits are required.

**Decision:** Close the noiseless/noisy cube branch. The actionable split is
between collecting fresh evidence for a known question and revisiting
fixed labels in a training corpus. Neither the minimal face nor the noisy
shell result justifies increasing training repeats or running a larger
model. Reopen when a concrete acquisition problem supplies a query,
realistic noise, and comparable measurement costs.
