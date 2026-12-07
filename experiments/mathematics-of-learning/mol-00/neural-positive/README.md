# MOL-00.4: Can the neural assay detect transfer at all?

[Current question](../../STATUS.md) | [Acquisition control that motivated this gate](../rank-screen/RESULT.md)

This is a positive-control qualification, not a curriculum comparison.
A two-layer dense decoder gets 40 six-bit configurations. In the copy arm
the answer is the first bit; in the shuffled arm the same answers are
permuted within each split, retaining identical output counts. The 24
unseen configurations withhold entire five-bit suffix pairs (both values
of the first bit). Every evaluation prefix is scored by the native exact
integer answer evaluator and uses the same completion cap. Keep the two
paired seeds (11, 29), training stream length, architecture, tokenizer,
applied targets and update budget fixed. Validation text is identical
in both arms and is never used for tuning or checkpoint selection; score
the terminal checkpoint only. The separately permuted unseen keys for the
shuffled arm are never used during training.

**Decision fixed before running.** Qualify only if both copy seeds get at
least 38/40 seen and 22/24 unseen correct, and exceed their paired shuffled
unseen scores by at least 6 items. An unfinished generated line is wrong.
A failure to fit seen examples means the training or serialization gate
failed; a seen-only fit means the assay has not shown transfer. Do not use
either failure to rank acquisition policies. A pass qualifies only this
easy task and scoring path, not interaction learning or architecture.

## Reproduce

Use Lab commit `160d92258d1c8bac190a1cc35f1aafa275220084`. Set `R` to this
recipe's absolute path and `W` to a fresh local working folder. If reusing
the independent smoke tokenizer, place its verified `payload/tokenizer`
under `W`. Otherwise first copy `../neural/tokenizer-config.json` into
`W` and run `klab tokenizer train tokenizer-config.json` there (the
config's output path is relative to its location). Outputs remain outside
Workshop.

```sh
set -eu
R=${R:?Set R to the absolute path of the neural-positive recipe}
W=${W:?Set W to a fresh work directory outside Workshop}
mkdir -p "$W"
cd "$W"
export KLAB_WORK_DIR="$W/state" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
test -f payload/tokenizer/tokenizer.json
for arm in copy shuffled; do
  mkdir -p "$arm"
  jq -c --arg a "$arm" '
    def prompt: "B " + (.bits | map(tostring) | join(" ")) + " =";
    .[] | select(.split=="seen") | {text:(prompt + " " + (.[$a]|tostring) + "\n")}
  ' "$R/panel.json" > "$arm/train.jsonl"
  jq -c '
    def prompt: "B " + (.bits | map(tostring) | join(" ")) + " =";
    .[] | select(.split=="unseen") | {text:(prompt + " " + (.copy|tostring) + "\n")}
  ' "$R/panel.json" > "$arm/validation.jsonl"
  jq --arg a "$arm" '
    def prompt: "B " + (.bits | map(tostring) | join(" ")) + " =";
    {schema_version:1,name:("mol-positive-"+$a),max_new_tokens:4,
      items:[.[] | {id:(.id|tostring),category:.split,prompt:prompt,kind:"integer",accepted:[(.[$a]|tostring)]}]}
  ' "$R/panel.json" > "$arm/answers.json"
  for seed in 11 29; do
    jq --argjson seed "$seed" '.seed=$seed' "$R/run.json" > "$arm/run.json"
    klab config validate "$arm/run.json" --kind run
    id="mol-positive-$arm-$seed"
    klab train "$arm/run.json" --backend cpu --runs-dir "$W/runs" --run-id "$id" > "$arm/train-$seed.log" 2>&1
    klab eval "$id" --runs-dir "$W/runs" --answers "$arm/answers.json" > "$arm/eval-$seed.json"
  done
done
```
