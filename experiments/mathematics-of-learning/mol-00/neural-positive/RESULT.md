# MOL-00.4: The first neural assay did not qualify

[Protocol](README.md) | [Native checkpoint and receipt summary](result.json)

All four CPU runs completed, with a 28,960-parameter dense decoder, 256
updates and 32,768 applied targets per run. PyTorch 2.15.0 CPU FP32, Lab
`160d92258d1c8bac190a1cc35f1aafa275220084`. Tokenizer and prepared validation
hashes match across arms. Each arm prepared 760 train and 456 validation
tokens before repetition. Cumulative trainer wall time was 0.86–0.88 s
per arm, excluding separate preparation and scoring.

| Arm | Seed | Seen exact / 40 | Unseen exact / 24 | Seen digit ranking | Unseen digit ranking |
| --- | ---: | ---: | ---: | ---: | ---: |
| Copy first bit | 11 | 0 | 0 | 50% | 50% |
| Copy first bit | 29 | 0 | 0 | 50% | 50% |
| Shuffled labels | 11 | 0 | 0 | 50% | 50% |
| Shuffled labels | 29 | 0 | 0 | 50% | 50% |

Every completion reached the four-token limit. The follow-up two-choice
ranking on the same terminal checkpoints, which does not need a newline
or EOS, also scored at chance. This rules out *only* the finish rule
as an explanation of the failed positive control; it does not establish
why the model could not discriminate labels in this prompt format.

A direct check of the prepared token stream found 19 tokens per record,
including the intended newline and EOS. The training stream was flattened
and trained in 32-target windows, while evaluation presented an isolated
15-token prefix. Inspect that mismatch before spending a larger budget.
Other possibilities include ineffective answer supervision or insufficient
optimization at this budget. Neither the shuffled arm nor the failed
positive arm provides evidence that a learned rule would not transfer.

**Decision:** Do not open a curriculum or sparse architecture comparison on
this assay. Keep the original result. In one bounded diagnostic, verify
the answer positions and compare the same terminal model on actual training
prefixes versus the isolated prompts, before deciding whether an aligned
native recipe earns a fresh CPU run. Do not add a Lab feature to repair an
unqualified benchmark.

To reproduce the secondary ranking, after the primary evaluation:
```sh
for arm in copy shuffled; do
  jq '{schema_version:1,name:(.name+"-ranking"),items:[.items[]|{id,category,prefix:.prompt,candidates:["0","1"],answer:.accepted[0]}]}' \
    "$arm/answers.json" > "$arm/ranking.json"
  for seed in 11 29; do
    klab eval "mol-positive-$arm-$seed" --runs-dir "$W/runs" --ranking "$arm/ranking.json"
  done
done
```
