# Reproduce the intact-batch chronology contrast

Start from the [public inputs and native audit](REPRODUCE.md). Use the
same Model Lab revision, Python and ROCm profile. Run from this recipe
directory with an absolute `PROFILE` path. Materialize the original
training inputs, original schedule-113 batch audit, and both step-zero
donors as described in the main recipe and
[positive anchor](POSITIVE-ANCHOR.md). The reciprocal reference cells
are 79/113 and 103/113.

The packing trick is to expand the two deterministic epochs into one
explicit set of 131,072 rows. Write the intended batch sequence into the
inverse of the loader's epoch-0 permutation, so that the native loader
still performs its ordinary permutation. A reshuffle can then change
when each **complete** batch appears without changing its contents.
With the pinned inputs the reference trace digest begins `234b58b4` and
the permuted trace begins `1a33a34e`. The full digests and dataset audit
are checked at execution.

~~~sh
export STUDY_RECIPE="$PWD"
export STUDY_PY="${PY:-python}"
export CHRONOLOGY="$PWD/work/chronology"
mkdir -p "$CHRONOLOGY"
export KLAB_WORK_DIR="$CHRONOLOGY/work/lab"
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
cd "$CHRONOLOGY"
mkdir -p work/inputs work/audit
cp -r "$STUDY_RECIPE"/assets .
cp "$STUDY_RECIPE"/run.yaml .
for f in tokenizer-fit.jsonl tokenizer-validation.jsonl validation.jsonl; do
 cp "$STUDY_RECIPE/work/inputs/$f" work/inputs/
done
"$STUDY_PY" - <<'PY'
from pathlib import Path
import hashlib,json,os,random
from klab.data.packing import epoch_order

r=Path(os.environ["STUDY_RECIPE"])
original=(r/"work/inputs/train.jsonl").read_bytes().splitlines(keepends=True)
expected=[json.loads(row) for row in (r/"work/audit/order-113.expected.ndjson").read_bytes().splitlines()]
rows=len(original); batches=len(expected)
assert (rows,batches)==(65536,4096)
positions=[*epoch_order(rows,113,0).tolist(),*epoch_order(rows,113,1).tolist()]
view=list(range(batches))
rng=random.Random(2026120802)
# Preserve the first 64 updates exactly; thereafter only permute intact batches
# within 256-update windows, including fixed epoch boundaries.
for lo in range(0,batches,256):
 a,b=max(64,lo),lo+256
 chunk=view[a:b];rng.shuffle(chunk);view[a:b]=chunk
assert view[:64]==list(range(64)) and len(set(view))==4096
runtime=epoch_order(2*rows,113,0).tolist()
for tag,order in (("reference",list(range(batches))),("chronology",view)):
 material=[None]*(rows*2)
 ledger=[]
 for step,source in enumerate(order):
  dest=step*32; source_start=source*32
  for j in range(32):
   material[runtime[dest+j]]=original[positions[source_start+j]]
  old_step,targets,digest=expected[source]
  assert targets==192 and old_step==source+1
  ledger.append([step+1,targets,digest])
 assert all(material)
 Path(f"work/inputs/{tag}.jsonl").write_bytes(b"".join(material))
 Path(f"work/audit/{tag}.expected.ndjson").write_text("".join(json.dumps(row)+"\n" for row in ledger))
 Path(f"work/audit/{tag}.batch-permutation.json").write_text(json.dumps(order)+"\n")
 assert sorted(row[2] for row in ledger)==sorted(row[2] for row in expected)
print("Both epoch materializations contain the exact same ordered contents within each batch.")
PY
for arm in reference chronology; do
 "$STUDY_PY" -m klab config derive run.yaml --set 'seed=113' \
  --set 'dataset.train_max_documents=131072' --set 'dataset.train_max_tokens=8388609' \
  --set "dataset.train_path=\"work/inputs/$arm.jsonl\"" --output "$arm.yaml"
 "$STUDY_PY" -m klab data prepare "$arm.yaml" >"work/audit/$arm.prepare.log"
 "$STUDY_PY" - "$arm" <<'PY'
import hashlib,json,sys
from pathlib import Path
import numpy as np
from klab.data.packing import TokenBlockDataset,epoch_order
arm=sys.argv[1]
p=Path(Path(f"work/audit/{arm}.prepare.log").read_text().splitlines()[-1])
ds=TokenBlockDataset(np.load(p/"train.npy"),64,supervision=np.load(p/"train_supervision.npy"))
assert len(ds)==131072
ri=epoch_order(len(ds),113,0).tolist()
wanted=[json.loads(x) for x in Path(f"work/audit/{arm}.expected.ndjson").read_text().splitlines()]
for s,row in enumerate(wanted):
 blocks=[ds.numpy_microblock(i) for i in ri[32*s:32*(s+1)]]
 x=np.stack([t[0] for t in blocks]).astype("<i8")
 y=np.stack([t[1] for t in blocks]).astype("<i8")
 d=hashlib.sha256(x.tobytes()+y.tobytes()+(x!=0).astype("u1").tobytes()).hexdigest()
 assert [s+1,np.count_nonzero(y!=-100),d]==row,(arm,s)
print(arm,"verified all",len(wanted),"batches; no training launched")
PY
done
~~~

For each start, use the same verified step-zero weight file for both
arms via `--promote`, just as in the original receipt. Repacking is a
potential confound until the nine reference weight files byte-match
the original schedule-113 run. Stop if that or either batch trace fails.

~~~sh
set -e
for init in 79 103; do
  if [ "$init" = 79 ]; then
    donor_run=confirm-anchor-init-79
    baseline=confirm-schedule-79-113
  else
    donor_run=confirm-init-103
    baseline=confirm-103-113
  fi
  donor=$(find "$STUDY_RECIPE/work/runs/$donor_run/checkpoints" -maxdepth 1 \
    -type d -name 'step_00000000_gen_*' -print -quit)
  test -n "$donor"
  "$STUDY_PY" -m klab checkpoint verify "$donor" --json
  for arm in reference chronology; do
    cell="reciprocal-chrono-$init-$arm"
    MOL_BATCH_TRACE="$PWD/work/audit/$cell.ndjson" "$STUDY_PY" \
      "$STUDY_RECIPE/work/observe_update.py" train "$arm.yaml" \
      --require-prepared --run-id "$cell" --runtime-profile "$PROFILE" --promote "$donor"
    cmp "work/audit/$cell.ndjson" "work/audit/$arm.expected.ndjson"
    cmp "$donor/weights-00001.safetensors" \
      "$PWD/work/runs/$cell"/checkpoints/step_00000000_gen_*/weights-00001.safetensors
    if [ "$arm" = reference ]; then
      for cp in "$PWD/work/runs/$cell"/checkpoints/step_*_gen_*; do
        name=${cp##*/}; step=${name%_gen_*}
        cmp "$cp/weights-00001.safetensors" \
          "$STUDY_RECIPE/work/runs/$baseline"/checkpoints/"$step"_gen_*/weights-00001.safetensors
      done
    fi
  done
done
~~~

If reproducing with different run IDs, substitute those names without
changing the config or streams. Score the original
`assets/answers.json` exact-answer panel using the native evaluator at
512, 1,024, 2,048 and 4,096 updates. Pair both items using
`assets/pairs.json`, as in the main recipe. Keep the original per-position
learning rate schedule; the intervention can move a particular batch to a
different rate inside its fixed 256-update window.
