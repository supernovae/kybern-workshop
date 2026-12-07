# Three observations for one additive query; seven with pair interactions

[Frozen protocol](README.md) | [Design](design.json) | [Exact CPU receipt](result.json)

| Declared rule class | One query: face design | Whole rule: first full-rank design | Uniform at the face budget | Same-budget sham |
| --- | --- | --- | --- | --- |
| Additive | 8/8 queries certified with 3 labels each | 6 labels | 48/2,048 certified (2.34%) | 0/8 |
| Additive plus pairs | 8/8 queries certified with 7 labels each | 16 labels | 0/2,048 certified | 0/8 |

These are exact row-span checks for eight independent query-specific
acquisitions on a five-bit cube. A random draw that happens to predict a
correct value is not counted unless the observations determine it for
every legal coefficient vector. Zero successes in the sampled draws
doesn't prove uniform can never succeed. The eight face plans used 22
distinct masks for additive and 31 for pairwise rules; respectively two
and seven designated queries were other plans' acquisitions. Do not
read the single-query savings as savings for a common held-out panel or
for training one model.

## Why these counts are the minimum

Let d be the largest interaction degree in the known basis. For any
nonzero signed measure on binary masks that annihilates every monomial
through degree d, its support has at least 2^(d+1) masks. For d=0, total
mass zero requires at least two. For d>0, choose a bit that differs
between two support masks and restrict the measure to each side of that
bit. Multiply any degree-(d-1) monomial in the remaining bits by the
linear indicator of either side. The original measure annihilates that
product, so each nonzero restriction annihilates the lower-degree basis
and needs at least 2^d support masks by induction.

A certificate that a held-out row is in the span of k observed rows
gives just such a measure: put weight +1 on the query and subtract the
certificate weights on the observations. Thus k is at least 2^(d+1)-1.
Conversely, take a face with d+1 free bits through the query. The
alternating sum on its 2^(d+1) vertices kills every monomial of degree
at most d, so the other vertices determine that query. For d=1 the
formula is the two adjacent labels minus the diagonal; for d=2 use the
seven neighbors with coefficients +1 at odd flip counts and -1 at even
flip counts. Full-rule recovery instead needs at least the number of
basis coefficients, six or sixteen on this cube.

## Boundary and practical decision

Allow one additional interaction: the product of the d+1 indicators that
the free bits match the query. This polynomial is zero at every acquired
neighbor and one at the query. The original and perturbed rules are
indistinguishable from acquired labels, so the exact certificate is
conditional on the allowed basis. Even when the degree is right, with
independent observation errors of common variance v, the alternating-sum
estimator has variance 3v or 7v. The minimum possible number of observations
is not necessarily the best use of a noisy budget. The contrasting
variance objective is classical [c-optimal design](https://doi.org/10.1214/AOMS/1177729442).

**Decision:** Stop enlarging the known noiseless cube. Use the result as a
reference for choosing evidence for a specific question, not as a
training-data savings claim. The next practical step is a contrasting
evaluation on an already learnable task: decisive evidence, irrelevant
evidence, missing evidence, and an alternate true outcome. Compare the
retained learner against a simple exact reference before training anew.

## Reproduce the CPU check

Use the five-bit degree-d feature row of all products of up to d distinct
signs, including the intercept. For every query, reduce rows over the
rationals and check whether adding the query increases rank. The result
file gives each face, its signed coefficients, the sham, and the shortest
greedy full-rank baseline. Reproduce the 256 uniform draws per query with
the seed and traversal order in the protocol. To verify the out-of-class
witness, enumerate every acquired face vertex and the query and evaluate
the indicator product. The observed CPU check took about 0.47 s without
imports, training or an accelerator.
