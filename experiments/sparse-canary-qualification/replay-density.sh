#!/usr/bin/env bash
# Execute in a new empty scratch directory, with an idle B70 for run mode.
set -euo pipefail
B=$(realpath "${BASELINE:?Set BASELINE to the rebuilt 1% study scratch directory}")
P=${CPU_PY:?Set CPU_PY to the Model Lab CPU interpreter}
D=$(pwd)
test "$D" != "$B"
test -z "$(find . -mindepth 1 -maxdepth 1 -print -quit)"
test "$(cat "$B/model-lab.sha")" = 1622e7eb591e483b3357d76c7f9e7e421e8f3047
if [ "${1:-run}" != run ] && [ "$1" != prepare ]; then
  printf 'Usage: bash %s [prepare|run]\n' "$0" >&2
  exit 2
fi
export CPU_PY
mkdir sham
cp "$B"/{development.json,source.json} .
cp "$B/sham/validation.jsonl" sham/
ln -s "$B/pinned" pinned
cp "$B/model-lab.sha" .
export PYTHONPATH="$D/pinned/src" KLAB_WORK_DIR="$D/sham/lab"
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
c=$(dirname "$(realpath "$0")")
"$P" "$c/density.py" "$B"
"$P" -m klab config derive "$B/sham/run.yaml" \
  --set "dataset.cache_dir=\"$D/sham/prepared\"" --set "dataset.train_path=\"$D/sham/train.jsonl\"" \
  --set "dataset.validation_path=\"$D/sham/validation.jsonl\"" --set "logging.root_dir=\"$D/sham/runs\"" \
  --output "$D/sham/run.yaml"
"$P" -m klab config validate "$D/sham/run.yaml" --kind run
"$P" -m klab data prepare "$D/sham/run.yaml"
"$P" "$c/density.py" "$B" audit | tee packed.json
date -u +%FT%TZ > PACKED
if [ "${1:-run}" = prepare ]; then exit 0; fi
# Reuse the native train/verify/eval with identical seed, cadence, and panel.
# Baseline scripts must come from REPRODUCE.md, with the documented interpreter/profile variables.
for f in launch.sh collect.py; do
  grep -Fq mol-sparse-canary-sham-619-b70 "$B/$f"
  sed 's/mol-sparse-canary-sham-619-b70/mol-canary-density-r08-619-b70/g' "$B/$f" > "$f"
done
bash launch.sh
