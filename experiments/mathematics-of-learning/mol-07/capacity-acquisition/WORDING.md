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
Run from this directory in a fresh work tree:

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
