# MOL-00.3: Does rank screening already buy the noiseless result?

[Prior calibration](../README.md) | [Rank curve](../rank-curve/RESULT.md)

At 23 labels, a uniform draw can miss directions in the declared Walsh basis.
In a noiseless, correctly specified world, any full-rank square design
recovers the coefficients. The open question is whether that guarantee is
cheap to obtain without a greedy sampler, and whether the resulting designs
are equally robust to noisy observations.

Keep the published 23-label law, pool and eight held-out masks. Draw eight
independent proposal streams with eight draws each (seeds 200–263, consecutive
groups of eight, NumPy streams as defined by Lab). The first is the ordinary
uniform arm. The screened arm takes the first rank-23 draw in each stream,
or records exhaustion. Screening may inspect input rows and their rank, but
does not acquire any rejected labels or see held-out answers. The output of
the native command includes results for every proposed draw to audit the
selection; the selection itself reads only rank. The deterministic greedy
comparator is one design.

**Decision declared before measurement.** If at least 7/8 screened streams
recover within the cap, use screened uniform as the strong control in a
future neural test and drop a bespoke greedy sampler for the noiseless
known-basis case. If fewer pass, keep greedy as a potentially practical
candidate. The noiseless recovery threshold is rank 23 and held-out RMSE
at most 1e-9. Any exactness failure with full rank invalidates the instrument.
Report proposal counts and the model-based noise coefficient, with no
extrapolation to a different world. A greedy coefficient at least 20% below
the screened median warrants retaining greedy in a separate robustness
comparison; otherwise omit it there. This coefficient is an analytical
expectation for independent, zero-mean, equal-variance observation noise,
not a measured real-world noise benefit. No GPU or training.

For train design matrix A and held-out design H, the coefficient is
`||H A^-1||_F / sqrt(8)`: the square root of expected mean squared
prediction error per unit standard deviation of observation noise. Compute it
only for full-rank square A by solving `A.T @ X = H.T`. The rows come from
the native receipts and their `basis_terms`, with sign `2*bit-1`.

## Reproduce

Run from the Workshop root with [Model Lab #886](https://github.com/supernovae/model-lab/pull/886)
at `160d92258d1c8bac190a1cc35f1aafa275220084`:

```sh
R="$PWD/experiments/mathematics-of-learning/mol-00/rank-screen"
WORK="$HOME/klab-experiments/mol-00/rank-screen"
mkdir -p "$WORK"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
for i in 1 2 3 4; do
  klab data binary-design "$R/proposals-$i.json" --output "$WORK/proposals-$i.json"
done
```

Group the ordered `runs` in each receipt into two sets of eight. Compare
the first `designs.random` draw with the first whose `interaction.rank`
is 23, then read `interaction.rmse`. Count identical
`designs.informative` masks once. Build A and H from `train_masks`,
`test_masks`, and `basis_terms` as above. Timings and receipt hashes can
differ in a rerun. See the [readout](RESULT.md) and [measurements](result.json).
