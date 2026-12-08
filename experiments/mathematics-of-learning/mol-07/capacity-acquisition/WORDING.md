# Does more wording coverage improve capacity transfer?

The earlier screen fit the training questions but failed held-out wording,
names and counts. This comparison changes **wording coverage**, not model
size, objective, supervised target count or numeric examples. The repeat
arm has 12 distinct questions; the coverage arm has 24. Both keep all
48 declared rows (96 after option rotation), and the same names, state,
labels, options, row permutation, checkpoint schedule, tokenizer, and seed.
Only one zero/positive pair per training name is reworded. The changed
pairs are balanced between positive counts 1 and 2. Candidate variations
are matched for prompt token length before training. The exact input audit
checks the rendered records row by row, packed shape, supervision masks,
and supervised token IDs. A second fixed panel uses new wording and names
and is not used as validation data. New wording and names still change
together at evaluation time; the intervention itself changes only wording.

Count the zero/positive pair only if both decisions are correct in both
option orders. Keep the pre-existing 7/8 bar for each of counts 1, 2, 3
and 7, on both development and confirmation. A one-seed gain below
the gate is a lead, not a qualified primitive. No composition or size
conclusion follows.

## Reproduce

Use Model Lab at public commit
[`6b488cb`](https://github.com/supernovae/model-lab/tree/6b488cbdbc7796ed57d0d386e35608e60de0acbe)
and its documented XPU profile. Profile provisioning is local; no special
paths, model weights, or external training data are required by the recipe.
Run from the capacity-acquisition directory in a
[frozen replay worktree](REPLAY.md):

```bash
python3 generate.py
export KLAB_WORK_DIR="$PWD/work/lab"
klab data prepare-decisions --train work/panels/train.decisions.jsonl \
  --validation work/panels/development.decisions.jsonl --seed 17 \
  --rotate-train-options --output work/decision-chat
klab tokenizer train tokenizer.yaml
python3 generate-wording.py
export STUDY_RUNTIME_PROFILE=/absolute/path/to/local-b70.profile.yaml
bash run-wording.sh
python3 summarize-wording.py > work/wording-result.json
```

The Python environment for this recipe needs the ordinary Model Lab
dependencies, including Tokenizers and NumPy. The study used the existing
vendor PyTorch 2.15.0+XPU in an isolated interpreter bound to the public
checkout; the normal Model Lab profile and BF16 optimizer checks remained
in force. A disposable two-step native pilot verified that the public
checkout could write and verify a full-generation checkpoint on the B70.

## Measured result

Both runs started from byte-identical weights, applied 131,072 supervised
targets, and passed native checkpoint verification at each scored step.
Same B70, seed 43, BF16, public source, and tokenizer. Training
invocations took 65.56 seconds (repeat) and 65.25 seconds (coverage);
these single measurements do not establish a speed difference.

| Applied targets | Development: repeat | Development: coverage | Confirmation: repeat | Confirmation: coverage |
| ---: | --- | --- | --- | --- |
| 32,768 | 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 |
| 65,536 | 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 |
| 131,072 | 1 / 1 / 1 / 0 | 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 |

Each entry lists strict correct pairs (out of eight per count) for
counts 1, 2, 3 and 7, respectively. Doubling wording coverage in this
recipe did not improve held-out acquisition at fixed compute. Neither
arm qualified on any count in either panel. This does not establish that
diversity generally hurts or that a larger model is required. Close this
wording-only branch; no further seed/size sweep or composition claim from
these checkpoints.

The public-revision repetition arm also reproduces the original baseline:
the rendered training and validation streams and tokenizer match byte for
byte, as do the saved weight shards at all four matched updates. The complete
per-item development records match at updates 256, 512 and 1,024. This is
a local replay on the same B70, not a cross-hardware claim.

[Matched scores and checkpoint receipt](results/wording-result.json) |
[Exact input audit](results/wording-input-audit.json) |
[Public B70 replay](results/public-b70-replay.json).

The [paired wording population](POPULATION.md) tests this intervention across fresh seeds.
