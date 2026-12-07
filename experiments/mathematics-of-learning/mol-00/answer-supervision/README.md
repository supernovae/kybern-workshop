# MOL-00.5: Does focusing the loss on answers qualify the assay?

The previous full-token packed test never cleared chance, even on seen
examples. On a fresh split, compare three paired arms: full-token copy,
assistant-only copy, and assistant-only balanced shuffled labels. Use
identical isolated 32-token rows, tokenizer, seed, row order, architecture
and 256 optimizer steps. The first two arms differ only in the loss mask;
both see the same number of label exposures, but total supervised targets
differ by design. This is an assay test, not a claim of superiority at
equal training loss tokens or general pretraining efficiency.

Withhold both values of bit 0 for every suffix in the held-out split.
Freeze seeds 11 and 29. Use exact integer generation as the primary test:
both masked copy seeds must reach 38/40 seen, 22/24 unseen and beat their
paired shuffled unseen score by at least six. Read the two-choice score if
generation does not qualify, without overriding the gate. Verify the actual
label, newline, EOS and mask on every prepared row before training. If
the matched full-token arm also passes, alignment and the changed split
are enough to qualify this setup and the mask is not necessary. If neither
copy arm passes, stop this assay and reuse an already learnable task.

## Reproduce

Use Model Lab at `160d92258d1c8bac190a1cc35f1aafa275220084`. Set `R` to
the absolute recipe path and `W` to a fresh working directory outside
Workshop. Generate the tokenizer's source from the full-token training
split only; the 260-entry byte vocabulary is shared across all arms. The
tokenizer manifest uses the same local-chat source and revision as the runs.
With the pinned runtime and `klab` on PATH:

```sh
set -eu
cd "$W"
mkdir -p copy-full
for split in seen unseen; do
  target=train; if [ "$split" = unseen ]; then target=validation; fi
  jq -c --arg s "$split" '
   .[]|select(.split==$s)|{format_version:2,loss_mode:"all_tokens",messages:[
   {role:"user",content:(.bits|map(tostring)|join(" "))},
   {role:"assistant",content:(.copy|tostring)}]}' "$R/panel.json" > "copy-full/$target.jsonl"
done
jq --slurpfile r "$R/run.json" '
 .dataset=($r[0].dataset|.train_path="copy-full/train.jsonl"|.validation_path="copy-full/validation.jsonl")
 |.max_documents=40' "$R/../neural/tokenizer-config.json" > tokenizer-config.json
klab tokenizer train tokenizer-config.json
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 KLAB_WORK_DIR="$W/state"
for arm in copy-full copy-masked shuffled-masked; do
 mkdir -p "$arm"
 mode=assistant_only
 label=copy
 if [ "$arm" = copy-full ]; then mode=all_tokens; fi
 if [ "$arm" = shuffled-masked ]; then label=shuffled; fi
 for split in seen unseen; do
  target=train
  if [ "$split" = unseen ]; then target=validation; fi
  jq -c --arg s "$split" --arg m "$mode" --arg l "$label" '
   .[] | select(.split==$s) | {format_version:2,loss_mode:$m,messages:[
    {role:"user",content:(.bits|map(tostring)|join(" "))},
    {role:"assistant",content:(.[$l]|tostring)}]}
   ' "$R/panel.json" > "$arm/$target.jsonl"
 done
 jq --arg label "$label" --arg name "$arm" '
  {schema_version:1,name:("mol-supervision-"+$name),max_new_tokens:4,items:[
   .[]|{id:(.id|tostring),category:.split,kind:"integer",
   prompt:("B "+(.bits|map(tostring)|join(" "))+" ="),accepted:[(.[$label]|tostring)]}]}
 ' "$R/panel.json" > "$arm/answers.json"
 jq '{schema_version:1,name:(.name+"-rank"),items:[.items[] | {id,category,prefix:.prompt,candidates:["0","1"],answer:.accepted[0]}]}' "$arm/answers.json" > "$arm/ranking.json"
 cp "$R/run.json" "$arm/run.json"
 klab config validate "$arm/run.json" --kind run
 klab data prepare "$arm/run.json" > "$arm/prepare.log" 2>&1
done
for arm in copy-full copy-masked shuffled-masked; do
 for seed in 11 29; do
  jq --argjson s "$seed" '.seed=$s' "$arm/run.json" > "$arm/run-$seed.json"
  id="mol-answer-$arm-$seed"
  klab train "$arm/run-$seed.json" --backend cpu --runs-dir "$W/runs" --run-id "$id" > "$arm/train-$seed.log" 2>&1
  klab eval "$id" --runs-dir "$W/runs" --answers "$arm/answers.json" > "$arm/eval-$seed.json"
  klab eval "$id" --runs-dir "$W/runs" --ranking "$arm/ranking.json" > "$arm/rank-$seed.json"
  jq -c --arg arm "$arm" --arg seed "$seed" '{arm:$arm,seed:$seed,step:.identity.step,targets:.identity.tokens_seen,seen:.answers.categories.seen.correct,unseen:.answers.categories.unseen.correct,valid:.answers.overall.valid_form}' "$arm/eval-$seed.json"
 done
done
```

Before training, verify each native `train.npy` and `train_supervision.npy`
using the 32-token block layout; the answer digit, LF and EOS must all be
supervised, matching the source labels. The two copy arms must have equal
packed-token hashes across train and validation, and 18 vs. 3 supervised
targets per eligible row. Do not run the train loop if the contract fails.
See the [readout](RESULT.md).
