#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p population
export KLAB_WORK_DIR="$PWD/work/lab" OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
: "${STUDY_RUNTIME_PROFILE:?}"
K="${KLAB_CLI:-klab}"
if pgrep -f '[k]lab.* train |[t]orchrun' > population/compute-owners.txt; then
  echo 'Compute busy; no training launched' >&2
  exit 1
fi
for seed in 59 61 67 71; do
  arms=(repetition coverage)
  if [[ $seed == 61 || $seed == 71 ]]; then arms=(coverage repetition); fi
  for arm in "${arms[@]}"; do
    run="capacity-population-$arm-$seed"
    cfg="population-$arm-$seed.yaml"
    sed -E 's@^seed: 43$@seed: '"$seed"'@' "$arm.yaml" > "$cfg"
    mkdir "population/$arm-$seed"
    log="population/$arm-$seed"
    /usr/bin/time -f '%e' -o "$log/train-wall-seconds.txt" "$K" train "$cfg" \
      --require-prepared --run-id "$run" --runtime-profile "$STUDY_RUNTIME_PROFILE" > "$log/train.log" 2>&1
    for step in 256 512 1024; do
      printf -v s '%08d' "$step"
      cp=$(find "$PWD/work/runs/$run/checkpoints" -name "step_${s}_*" -type d -print -quit)
      "$K" checkpoint verify "$cp" --json > "$log/verify-$step.json"
      for split in development confirmation; do
        "$K" eval "$run" --runs-dir "$PWD/work/runs" --checkpoint "$cp" --backend cpu \
          --decisions "work/panels/$split.decisions.jsonl" > "$log/$split-$step.tmp"
        mv "$log/$split-$step.tmp" "$log/$split-$step.json"
      done
    done
  done
done
touch population/DONE
