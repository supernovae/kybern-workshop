# Coverage and matching protocol

The initial lesson qualification has nine fixed program templates. The next
qualification should measure how many distinct behaviors the generator can
teach before trying to fill the 5.12M-target paired slot. An input or wording
change within a template is a new instance, never a new family.

1. Declare **program families** in terms of operations, state transitions,
   and control/data flow. Assign a family and split before choosing values,
   rendering any text, or fitting the tokenizer. Use a typed, bounded
   generator with compiler-owned operations; do not execute corpus prose or
   external code to construct the lesson. Validate the displayed program and
   its counterfactual with the pinned interpreter.
2. Inventory families separately from normalized ASTs and observed behavior.
   Different ASTs can have identical behavior, and equivalent API spellings
   should not cross the final split. Count same-family fresh inputs, new
   combinations, and deeper compositions separately. Keep source provenance
   and the representation-independent ID of each pair. Independently author
   final executable tasks on held-out compositions, before scoring any
   checkpoint. The public development fixture remains a grading smoke test.
3. Run the two renderings through the same tokenizer and actual packer.
   Compare pair IDs and multiplicities retained in each arm, per-concept
   first exposure and dose at each scoring checkpoint, target counts by
   stratum, and the common stream's ordered tokens. Avoid silently dropping
   or truncating half a pair. If different lengths force a tradeoff between
   matched examples and matched tokens, report it and resolve it before
   training; prefer complete pairs and bounded, matched token totals, with
   any extra ordinary text explicitly accounted for. Do not substitute
   repeated templates when a stratum misses its target.

### Why count structure and behavior separately?

A development-only scratch probe crossed three choices: list versus one-shot
iterator, one pre-consumed item versus none, and reuse versus recreation of
the `map` wrapper. It executed 40 cases on Python 3.12, across eight distinct
ASTs and five literal sets. Each literal set gave only four distinct pairs of
first and second traversal results: recreating a wrapper cannot rewind an
exhausted source. This probe is a design check, not part of the pinned corpus
or an eval panel. The production oracle remains pinned CPython v3.14.2.

[TinyTracing](https://openreview.net/pdf/a09f8ce43a2e6ad85e6d808e951d4346c79adf23.pdf#page=3)
is a precedent for building skeletons before instantiating them and testing
structural transfer separately. It uses a narrower tracing task and does not
establish the effect of enrichment in this experiment.
