# MOL-00: Calibrate on binary interaction worlds

[Program stages](../README.md) | [Current status](../STATUS.md) | [Results](results/2026-12-07.md) | [Rank curve](rank-curve/README.md) | [Rank-screened control](rank-screen/README.md)

## Question

Can we tell the difference between learning a compact rule, remembering individual answers, and having insufficient observations to identify either? This stage tests the instruments where the answer is known. It is not a model-size or architecture comparison.

The [declaration](binary-design.json) uses six variables in {-1,+1}; a set mask bit means +1. There are 64 states. The richer design has **23 columns**: one intercept, six main effects, fifteen pairwise products and the product of variables 0, 1 and 2. The additive model has seven columns. The ground-truth functions are declared before fitting: independent random values, an additive polynomial, a pairwise polynomial, and a polynomial containing the selected three-way term. The independent random values are seeded and unavailable to fitted learners except at the acquired states. The oracle has privileged truth and is not a competing learner.

### Analytical expectations

On the full cube the Walsh columns are orthogonal: multiplying two different terms leaves a nonempty set of signs, and every assignment to one remaining sign cancels its opposite. Thus X transpose X = 64 I. For a sampled matrix with fewer than 23 independent rows there is a nontrivial null space: multiple coefficient vectors reproduce the same observed values. A full-rank 23-row design uniquely identifies the declared coefficients in exact noiseless arithmetic; numerical conditioning still controls sensitivity to noise. This is standard [Boolean Fourier expansion](https://arxiv.org/abs/2105.10386), not a new result. Any fit with rank below the column count can make a prediction, but we must not call its coefficients recovered.

The restricted acquisition is a known negative control. With factor 0 fixed, entries from a term containing factor 0 equal a signed column for the term with that factor removed (each retained term's complement is present). Full interaction rank can therefore be at most 16: one intercept, five remaining main effects and ten pairs. An independent random table can be memorized on observed keys; without a relation there is no information about a new key from the sampled values. Finite test panels fluctuate, so no seed's random-label error is required to equal a theoretical expected value exactly.

## Comparison and decision rules

- Use the exact same 23-label budget for seeded uniform acquisition without replacement, selection based on design rows alone, and a rank-aware sampler restricted to factor 0 fixed. Keep the same eight designated states out of every acquisition pool. Selection must never inspect prospective labels. Treat seeds 11, 29 and 47 separately. Report the selected masks and design rank before interpreting held-out predictions.
- Compare lookup with the observed mean as the unseen fallback, least-squares additive and interaction predictors, and the privileged oracle. Score every arm on the same eight unobserved configurations. Record rank, singular-value conditioning for full-rank fits, coefficients only where identifiable, held-out RMSE, acquired labels and measured CPU time. Training-fit error alone is not evidence of a recovered rule.
- **Instrument pass:** a full-rank fitted interaction model recovers each declared noiseless polynomial to floating-point tolerance (absolute held-out RMSE at most 1e-9); the oracle is exact; restricted acquisition is flagged as not identifying the richer coefficients. Additive fit should remain meaningfully wrong on at least one designated pairwise/higher-order comparison even if its own design is full rank. A good result on independent labels is a cue to inspect overlap, not a claim of structure. Optional noise and exceptions are deliberately not active.
- **Scientific pass, separate from instrument pass:** compare random and informative rank/conditioning and error at equal measured observations. Do not claim fewer labels unless a later budget sweep measures a difference, and do not claim a sampling win at this budget if the random arms give the same recovery. If random is already adequate, target a smaller observed budget or a predeclared shifted test where the designs diverge rather than adding a training feature.

## Reproduce with Model Lab

Use a fresh work directory and [Model Lab #886](https://github.com/supernovae/model-lab/pull/886) at commit `160d92258d1c8bac190a1cc35f1aafa275220084`. Start in the Workshop root:

```sh
R="$PWD/experiments/mathematics-of-learning/mol-00"
WORK="$HOME/klab-experiments/mol-00"
mkdir -p "$WORK"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
klab data binary-design "$R/binary-design.json" --output "$WORK/calibration.json"
```

The [Relational Knowledge Microlab](../../../examples/relational-knowledge-microlab/README.md) already supplies deterministic worlds, family split and native compilation. Its bounded-transfer rules answer a different question; reuse its split discipline instead of extending that generator to discover arbitrary symbolic laws. The only new Lab primitive needed here evaluates a bounded declared binary design. No training-controller state is required.

## Optional next step: native dense Try wiring check

[Neural run](neural/run.json), [tokenizer](neural/tokenizer-config.json) and [one-field delta](neural/wider-ffn.json) adapt Workshop's [offline CPU smoke](../../../examples/synthetic-cpu/README.md). This tests the handoff through real native Try, not whether a model learned the binary rule. The two dense arms differ only in FFN 32 versus 48; each gets one step at 16 training targets, on the same fixed synthetic data. It needs no GPU or network. Run it from a fresh copy so artifacts never land in the checkout:

```sh
mkdir -p "$WORK/neural"
cp "$R"/neural/*.json "$WORK/neural/"
cd "$WORK/neural"
export KLAB_WORK_DIR="$WORK/neural-state"
klab config validate run.json --kind run
klab config validate tokenizer-config.json --kind tokenizer
klab tokenizer train tokenizer-config.json
klab try wider-ffn.json --vs run.json --config no-probes --backend cpu --json
```

Record the Try ID and report hashes if run. The first real neural acquisition comparison belongs after this calibration: bind a serialization, identical loss-bearing targets, an untouched configuration/family split and a new objective correctness readout. Use a bounded CPU budget before allocating accelerators. Do not interpret untrained or smoke-sized loss as evidence about a usable model.

[Answer-supervision follow-up](answer-supervision/README.md) | [Exact identifiability witnesses](rank-curve/IDENTIFIABILITY.md)

[Optimal query-specific coverage](query-coverage/RESULT.md)

[Noisy query-specific evidence](noisy-evidence/RESULT.md)
