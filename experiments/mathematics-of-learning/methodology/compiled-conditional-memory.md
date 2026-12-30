# Compiled conditional memory

**Hypothesis.** If a declared source determines a relationship, compiling
the relationship may be cheaper and more faithful than teaching a neural
model to retrieve it through gradient descent. The learned core still
has to decide what applies in context, bind values, compose relationships
and transfer to a new problem.

This is a direction across [MOL-03, MOL-05 and MOL-06](../README.md#methodology-candidates)
and [Deep Well](learning-dynamic-range.md). It is not a change to the
current experiment or an implementation proposal.

## Contract and insertion points

For a versioned source and declared compiler, the payload is deterministic.
It may store typed fact associations, conditional counts and distributions,
or sufficient statistics for a named task. It receives no gradient
updates. A learned projection, reader, gate, routing mechanism or generator
can still train. An address computed from tokens does not make a learned
row into a compiled payload.

| Where it enters | Candidate use | Failure to separate |
| --- | --- | --- |
| Input embedding | Use fixed source statistics to produce a feature in the core's coordinate system. | Do the statistics actually identify the task relationship, and does the input projection preserve it? |
| Intermediate memory | Address a typed payload; let the core select, gate, and use it with the current context. | Is the payload correct, did the query address it, and can the reader use it without ignoring live overrides? |
| Output reconstruction | Apply a conditional distribution or copy an exact value from observed evidence after the model selects a key. | Is the key determinate without the answer? Is the interface supplying missing information, or only exposing what the model already selected? |

CPU is a natural place to compile and check the source. Measure its
build time, memory/storage bytes, update or refresh cost, transfer,
accelerator work and end-to-end inference before claiming a saving.
Hold out source families appropriately. Mark source-available lookup
apart from generalization to a fact unavailable to either arm. Compare
a conventional learned baseline and a simple deterministic or
statistical baseline at matched capability and source access. Count
exceptions, wrong routing and override failures, not just mean loss.

## What the existing evidence permits

- The [stable-key specimens](../../lookup-stable-key/REFERENCE-SPECIMENS.md)
  separate what can be copied from the prompt from what the model
  emits. The [frozen output readout](../../lookup-stable-key/BINDING-READOUT.md)
  found a useful reconstruction rule only when the emitted component
  identified a unique visible answer. The source-compiled tag map also
  resolves shared prefixes, using information the prefix-only rule
  does not receive. This does not establish a neural memory mechanism.
- The [rare-evidence calibration](rare-evidence-calibration.md) and
  [visible-hint controls](rare-evidence-positive-result.md) measure how
  often explicit evidence appears, how reliable it is and whether a
  model uses it. They do not measure rare fact retention in weights.
- In [DarkMatter Phase 3D](../../sparse-memory-ablations/phase3d-device-engram-reader.md),
  the exact-map reference was correct on 16/16 labels; the proposed
  frozen-reader vector substitutions failed all eight strict reciprocal
  pairs. Keep payload correctness, coordinate compatibility, exact
  addressing, optimizer behavior and learned utilization separate.
  Exact addressing and a nonzero delivered residual did not certify
  that those vectors represented the intended facts. Failure of the
  tested substitution does not reject source compilation.

Let the active evidence choose which mechanism, if any, earns a test.
An accessible incomplete readout suggests a reconstruction control;
loss through a verified shared projection suggests complementary
representations. Selective loss of rare reliable relations could justify
information-aware allocation. Validated local functional corrections
could justify an intervention through
[Adaptation Spectroscopy](adaptation-spectroscopy.md). If corpus geometry
predicts acquisition on untouched starts, test deterministic source
preparation. Treat these as alternatives, not parallel projects.

## Prior work

- [COUNT](https://arxiv.org/abs/2610.20456) ([implementation](https://github.com/IanMagnusson/COUNT))
  compiles host-side continuation counts and combines them with the
  model's own unembedding vectors at the input. Counts are fixed;
  their resulting coordinates need not be.
- [Engram](https://arxiv.org/abs/2601.07372) uses deterministic n-gram
  addressing with learned payloads and contextual integration, a
  comparison arm rather than this compilation contract.
- [N-gram Is Back](https://arxiv.org/abs/2210.14431) trains a neural
  residual over a separate n-gram distribution.
- [Language Modeling Is Compression](https://arxiv.org/abs/2309.10668)
  connects predictive probability and code length. A lossless archive
  also has to pay for its decoder, the compiled state and residuals
  unless both parties already possess them.
