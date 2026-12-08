#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export KLAB_WORK_DIR="$PWD/work/lab" OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
K="${KLAB_CLI:-klab}"
PY="${STUDY_PYTHON:-python3}"
: "${STUDY_RUNTIME_PROFILE:?set STUDY_RUNTIME_PROFILE to a local registered-compatible runtime profile}"
for arm in repetition coverage; do
  cfg="$arm.yaml"
  mkdir -p "work/$arm"
  sed -E "s@work/decision-chat/@work/$arm/chat/@g; s@work/data@work/$arm/data@; s@typed-capacity-from-scratch@capacity-wording-$arm@" capacity-b70.yaml > "$cfg"
  "$K" data prepare-decisions --train "work/panels/$arm.decisions.jsonl" \
    --validation work/panels/development.decisions.jsonl --seed 17 \
    --rotate-train-options --output "work/$arm/chat" > "work/$arm/render.log" 2>&1
  "$K" data prepare "$cfg" > "work/$arm/prepare.log" 2>&1
done
"$PY" audit-wording.py > work/input-audit.json
if [[ ${1:-} == --prepare-only ]]; then exit 0; fi
if pgrep -f '[k]lab.*train|[t]orchrun' > work/compute-owners.txt; then
  echo 'Compute busy; no training launched' >&2
  exit 1
fi
for arm in repetition coverage; do
  run="capacity-wording-$arm-43"
  /usr/bin/time -f '%e' -o "work/$arm/train-wall-seconds.txt" \
      "$K" train "$arm.yaml" --require-prepared --run-id "$run" \
      --runtime-profile "$STUDY_RUNTIME_PROFILE" > "work/$arm/train.log" 2>&1
  for step in 256 512 1024; do
    printf -v s '%08d' "$step"
    cp=$(find "$PWD/work/runs/$run/checkpoints" -name "step_${s}_*" -type d -print -quit)
    "$K" checkpoint verify "$cp" --json > "work/$arm/verify-$step.json"
    for split in development confirmation; do
      "$K" eval "$run" --runs-dir "$PWD/work/runs" --checkpoint "$cp" \
        --backend cpu --decisions "work/panels/$split.decisions.jsonl" > "work/$arm/$split-$step.json"
    done
  done
done
touch work/DONE
