# DarkMatter Micro: Python semantics

Can the same randomly initialized model learn to write working Python faster
when some of its base-training text is replaced by grounded Python lessons?
The first domain is synchronous, single-process Python: list and dictionary
behavior; functions and bounded recursion; generators, iterators, map and
filter; FIFO queues, LIFO stacks, and hashing. No teacher model, inherited
weights, SFT, or RL in the main experiment.

## Source and ontology

`anchors.json` maps reviewed claims to exact spans in CPython v3.14.2,
commit `df793163d5821791d4e7caf88885a2c11a107986`. It covers all the listed
concepts as a seed ontology, not a complete language model. ASTs ground syntax
and declarations. The reference grounds semantic rules. A pinned interpreter
is the oracle for executable examples; distinguish language guarantees from
implementation observations and never learn or score concrete randomized
hash values. Keep source and license notices with the original acquisition.

```bash
git -c core.autocrlf=false clone --branch v3.14.2 --depth 1 https://github.com/python/cpython.git "$CPYTHON"
git -C "$CPYTHON" rev-parse HEAD
klab corpus relations anchor anchors.json --source-root "$CPYTHON" --output "$WORK/assertions.jsonl"
```

Compare the returned digest to the source entry in `relations.json`. Place
`assertions.jsonl`, `relations.json` and `scope.jsonl` together in the run work
directory (do not commit the generated assertions). Then:

```bash
klab corpus relations extract "$WORK/relations.json"
klab corpus relations compile INDEX_KEY compiler.json
```

The compiler output is an inspection fixture. Repeating its dozen-plus facts
to fill the enrichment quota would not be a valid run. The next increment is a
Corpus lesson generator that produces typed examples from assertion IDs, with
preconditions, an answer-changing mutation, source evidence, and verified
outcomes. Render each example as ordinary Python/documentation and as a
worked lesson. Partition program families and source repositories before
rendering, and compare normalized AST shapes as well as text when screening
duplicates. Do not count renamed identifiers or changed constants as novel
semantic coverage.

### Executable lesson qualification

Copy `lessons-qualification.json` next to the verified `assertions.jsonl`,
then run `klab corpus relations python-lessons "$WORK/lessons-qualification.json" --output "$WORK/lesson-pairs.jsonl"`.
The compiler executes only its own bounded Python operations. It verifies the
evidence digest, requires an operation-specific reviewed assertion, and
rejects a mutation that leaves the result unchanged. Each record has both
renderings, one evidence trail and a structural shape label. The nine
templates qualify code paths, not corpus-scale diversity. Do not count
literal substitutions or synonyms as independent program shapes.

`sources-qualification.json` pins five actual CPython files and the upstream
license by digest; it is not either arm's release inventory. The Python web
stratum and production token quotas are still unfilled. The public dev
fixture remains excluded from training and does not substitute for sealed
independent program families for the final eval.

## Model and data

The two run files declare the same DarkMatter Micro (114,342,144 parameters, 97,574,464 active per token): a 12-layer 768-wide
decoder, GQA, SwiGLU, small shared product-key memory and device-resident
Engram, one MTP head, and a 16K tokenizer with the DarkMatter tool vocabulary.
No production NVMe tables or 32K context. Both arms start from scratch with
paired seeds and have the same tokenizer, optimizer, architecture, sequence
length, objective and training target count. The tokenizer is fitted once on
common training data without final items. The graph is used to prepare data,
not supplied to the model at inference.

| Arm | Python code | Docs | Reference | Python web | Worked lessons |
| --- | ---: | ---: | ---: | ---: | ---: |
| Reference | 55% | 20% | 15% | 10% | 0% |
| Enriched | 55% | 20% | 13% | 10% | 2% |

Use 256M targets per arm for the first paired seed 41. Use the common 98%
from identical pinned data and bind the reference slot to conventional
renderings of the same concepts/evidence. Inspect actual packed targets and
exposures; do not silently backfill a missing stratum or add enrichment on
top of the compute budget. The templates expect matched Corpus releases
with retained rights, family inventories and separately pinned dev/final
panels. Build the releases before starting either run. The 2% slot is
5.12M targets per arm at this budget, not a claim that those targets exist.
Shared validation must be byte-identical. Reference-slot placement needs to
be audited across checkpoints so a curve is not just a dose-schedule artifact.

If the early comparison warrants confirmation, add seeds 43 and 47 before
changing the intervention. If the enriched arm wins, a follow-up same-evidence
plain worked example versus graph-structured worked example separates the
effect of the representation from additional supervised practice. A larger
run or matched post-training continuation answers a separate durability
question. Do not present a post-training gain as evidence about acquisition.

## Score what the model does

Use checkpoint evaluations about every 32M targets. Record actual primary
tokens, device time, parameter count, held-out Python loss and pass@1 for
each capability, not a training loss winner. Score in increasing order of
difficulty:

1. Trace both sides of an answer-changing mutation: a second traversal of
   an exhausted iterator versus a restartable iterable, or FIFO versus LIFO.
2. Complete or repair real Python functions. Require compilation and hidden
   behavioral tests, including empty inputs, one-shot iterables, and
   equality/hash contracts. Test all cases, not merely one plausible output.
3. From a plain-language spec, compose capabilities on held-out program
   skeletons. Example: consume a one-shot stream, drop repeated keys while
   preserving first-seen order, and return the first matching values without
   materializing the entire stream.
4. In a separate condition, score whether a tool call is warranted, then
   validate its schema and arguments, execute it, and verify the result the
   model uses. Count parse failures and no-call failures separately. A base
   model with the reserved vocabulary has not necessarily learned a tool
   protocol; use an identical few-shot wrapper in both arms and treat
   standalone tool use as a separate measurement.

The six-item [development fixture](bench-dev.yaml) is loadable by Lab's
existing sandboxed code benchmark. Use it to check the grading path only:

```bash
klab bench CHECKPOINT --task bench-dev.yaml --backend cpu
klab compare REFERENCE_BENCH_ID ENRICHED_BENCH_ID
```

The fixture's reference implementations passed all six checks and deliberately
wrong completions failed all six. This does not establish panel coverage or
model capability. Exclude this directory and any copied tasks from corpus
acquisition. For the real panel, reserve independent families before any
lesson construction and keep executable hidden tests out of the prompt.

Use an isolated no-network evaluator with fixed dependencies, no credentials
or writable host mounts, and bounded memory, output, and runtime for candidate
execution. Keep final task families out of graph-derived lessons, tokenizer
fit, checkpoint selection, and the dashboard; checkpoint plots use dev only.
Verify that the reference solutions pass and deliberate wrong variants fail.

Plot each metric against tokens and GPU-hours, with enriched-minus-reference
differences on the same tasks and checkpoints. Keep training-seed spread
separate from uncertainty across task families. Track first *sustained*
crossing of a preset usefulness threshold, whether the gap closes, and
whether a gain transfers beyond the enriched family without hurting ordinary
Python completion. Neither arm crossing the coding floor is inconclusive,
not equivalence. A formatting-only or seen-family gain is not transfer.
Do not extrapolate one domain or one size to a trillion-token general model.

For retention, add a separately declared matched continuation on identical
ordinary Python batches. Eval before and just after enrichment, then after
shared ordinary tokens with no enrichment replay. Record when each concept
was encountered, not just its aggregate token count. Report parse, runtime,
and behavioral failures plus a paired correct-vs-distractor margin on a
companion probe. A margin without execution is not mastery; loss of an
earlier execution gain is evidence of washout at that dose.

## Status

Source anchors and model/mixture declarations plus the grading fixture are the first implementation
slice. The scalable executable lesson generator, sealed source releases, and
checkpoint scoring panel still need to land before the 256M pair. No training
result is claimed.
