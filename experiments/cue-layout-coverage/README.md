# Does layout coverage protect learned cue use?

[Mathematics of Learning](../mathematics-of-learning/README.md) ·
[Earlier frozen layout test](https://github.com/supernovae/kybern-workshop/blob/6e3773ef45a28ea62f950ddac96bb1c897cca860/experiments/mathematics-of-learning/methodology/evidence-scope.md#a-perfect-learned-cue-can-be-tied-to-layout)

Two earlier ROCm checkpoints failed when we moved the fields around a
reliable hint while keeping the hint second. Here we ask whether training
on both field orders protects that skill on new pairs, without spending
more assistant targets or hurting the original layout.

- **Fixed:** all rows use Choices / Hint / Tag (CHT).
- **Mixed:** half the rows use CHT and half Tag / Hint / Choices (THC).
  Each training world sees one candidate order in each layout. Alternate
  which candidate order gets THC by world index. The hint still selects
  the displayed left or right candidate; Tag A/B is a sham in both arms.
- Both arms use the same ordered cases, answer tokens, supervision mask,
  validation data, and initial weight bytes. Only 2,048 of 4,096 input
  rows change. The native packed files verify this before training.
- Each layout is scored on the same 64 unordered pairs withheld from
  both training and validation, half with a shared prefix. A world
  passes only when all eight exact answers pass: two candidate orders
  × two hints × two tags. The oracle passes 64/64; ignoring the hint can
  get at most 256/512 items and no complete worlds.

The predeclared endpoint gate is at least 58/64 for fixed CHT and
for mixed on both layouts, with mixed CHT no more than four worlds below
fixed CHT. The 4,524,800-parameter dense model uses the same tokenizer
and base [lookup recipe](../lookup-order-confirmation/README.md). Both
seed-271 runs used BF16 on one ROCm GPU and 294,912 assistant targets
each; exact generation was scored on CPU.

| Update | Assistant targets | Fixed CHT | Fixed THC | Mixed CHT | Mixed THC |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 512 | 98,304 | 64/64 | 0/64 | 64/64 | 64/64 |
| 1,024 | 196,608 | 63/64 | 0/64 | 64/64 | 64/64 |
| 1,536 | 294,912 | 64/64 | 0/64 | 64/64 | 63/64 |

At 1,536, mixed THC got 510/512 individual items (32/32 shared-prefix
and 31/32 different-prefix worlds). Fixed THC answered 23/512 items
and did not pass a full world. The check clears the gate in one
matched start. This shows that both layouts are learnable at the fixed
budget without losing the original layout. It does not show that the
model can handle a layout it never saw, that particular internal
representations drove the gain, or that the ordinary tag-mediated
binding gate has passed. No rare-exception training follows. An
independent matched start is warranted before promoting the recipe;
test a third, unseen field order separately from the two covered ones.

[Source plan and digests](plan.json) · [Native pack audit](packed-match.json) ·
[Checkpoint and score receipts](result.json)

## Reproduce the source and the runs

Use the [lookup environment](../lookup-order-confirmation/REPRODUCE.md)
with Lab commit `6b488cbdbc7796ed57d0d386e35608e60de0acbe`, the
verified ROCm profile and the pinned tokenizer. Run from
`experiments/lookup-order-confirmation` after rebuilding its tokenizer.
Set `D` to an empty absolute scratch directory and `PROFILE` to the local
runtime profile. `PY` is the Python from that environment.

~~~sh
: "${D:?Set an empty absolute scratch directory}"
: "${PROFILE:?Set the verified ROCm profile}"
: "${PY:=python}"
mkdir -p "$D"
export KLAB_WORK_DIR="$D/lab" OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
klab() { "$PY" -m klab "$@"; }

"$PY" - "$D" assets/tokenizer.json <<'PY'
from collections import Counter
from itertools import combinations,product
from pathlib import Path
from hashlib import sha256
import json,sys,random
from tokenizers import Tokenizer
d,tokfile=map(Path,sys.argv[1:])
tok=Tokenizer.from_file(str(tokfile))
assert sha256(tokfile.read_bytes()).hexdigest()=='80a77dba669ebbaa184202cea69ed5bddd8cc1fd67f4a028729d627115c3b3d0'
values=[f'{p}_{s}' for p,s in product('abcdefgh','mnpqrstw')]
pools={False:[],True:[]}
for a,b in combinations(values,2): pools[a[0]==b[0]].append((a,b))
train=[];val=[];held=[]
for shared, pairs in pools.items():
    random.Random(20261209084+int(shared)).shuffle(pairs)
    held+=pairs[:32];val+=pairs[32:64]
    train+=pairs[64:64+(128 if shared else 384)]
assert (len(set(train)),len(set(val)),len(set(held)))==(512,64,64)
assert not (set(train)&set(val) or set(train)&set(held) or set(val)&set(held))
def line(x):return json.dumps(x,sort_keys=True)+'\n'
def prompt(a,b,h,t,alt):
    c,e,g=f'Choices: {[a,b]!r}',f'Hint: {h}',f'Tag: {t}'
    return '\n'.join((g,e,c) if alt else (c,e,g))
def chat(p,y):return dict(format_version=2,loss_mode='assistant_only',messages=[dict(role='user',content=p),dict(role='assistant',content=y)])
def verify_match(p,q,y):
    a=tok.encode(p+'\nResult: '+y,add_special_tokens=False).ids
    b=tok.encode(q+'\nResult: '+y,add_special_tokens=False).ids
    pids=tok.encode(p+'\nResult:',add_special_tokens=False).ids
    qids=tok.encode(q+'\nResult:',add_special_tokens=False).ids
    assert len(a)==len(b) and a[:len(pids)]==pids and b[:len(qids)]==qids
    assert a[len(pids):]==b[len(qids):]
    return len(a)
paired=[]
for i,pair in enumerate(train):
    for ori in (0,1):
        a,b=pair if ori==0 else pair[::-1]
        for j,t in product((0,1),'AB'):
            h='LR'[j];y=repr((a,b)[j])
            p,q=(prompt(a,b,h,t,s) for s in (False,bool(ori^(i%2))))
            verify_match(p,q,y)
            paired.append((chat(p,y),chat(q,y)))
random.Random(20261209085).shuffle(paired)
for j,mode in enumerate(('fixed','mixed')):
    (d/f'{mode}.train.jsonl').write_bytes(''.join(line(x[j]) for x in paired).encode())
valid=[]
for pair in val:
    for a,b in (pair,pair[::-1]):
        for j,t in product((0,1),'AB'):
            valid.append(chat(prompt(a,b,'LR'[j],t,False),repr((a,b)[j])))
(d/'validation.jsonl').write_bytes(''.join(map(line,valid)).encode())
audit={}
for alt,layout in enumerate(('CHT','THC')):
    truth=[];groups=[]
    for world,pair in enumerate(held):
        for ori,(a,b) in enumerate((pair,pair[::-1])):
            for j,t in product((0,1),'AB'):
                h='LR'[j]
                p,q=(prompt(a,b,h,t,s) for s in (False,True)); y=repr((a,b)[j])
                verify_match(p,q,y)
                truth.append(dict(id=f'{world}:{ori}:{h}:{t}',kind='text',
                                  category=('shared-prefix' if a[0]==b[0] else 'different-prefix'),
                                  prompt=(q if alt else p)+'\nResult:',accepted=[y]))
        groups.append([i['id'] for i in truth[-8:]])
    assert len(truth)==len({e['id'] for e in truth})==512
    (d/f'{layout}.json').write_bytes(line(dict(schema_version=1,name=f'cue-layout-{layout}',
                                              split='development',items=truth,max_new_tokens=12)).encode())
    (d/f'{layout}.groups.json').write_bytes(line(groups).encode())
    # parse serialized evidence independently of generation code
    for i in truth:
        import ast
        fields=dict(j.split(': ',1) for j in i['prompt'].splitlines()[:-1])
        a,b=ast.literal_eval(fields['Choices']); h=fields['Hint']; t=fields['Tag']
        assert i['accepted']==[repr((a,b)['LR'.index(h)])] and t in 'AB'
    audit[layout]=dict(items=len(truth),oracle_worlds=64,ignore_hint_max_items=256,
                       ignore_hint_worlds=0)
record=dict(schema_version=1,kind='predeclared single-seed cue-layout qualification',
    train_worlds=512,validation_worlds=64,held_worlds=64,held_shared_prefix_worlds=32,
    training_rows=len(paired),rows_per_alternate_layout=2048,exact_ordered_answer_match=True,
    removed_held_pairs_from_training=True,train_seed=271,stop_step=1536,
    checkpoints=[512,1024,1536],original_floor=58,alternate_floor=58,
    max_original_loss_groups=4,allowed_fail_outcome='No layout robustness claim or automatic scale-up',
    score_gate='fixed CHT >=58, mixed CHT and THC >=58, mixed CHT no more than four below fixed CHT; report both prefix strata and item accuracy; one seed only',
    audit=audit,source_sha256={p.name:sha256(p.read_bytes()).hexdigest() for p in sorted(d.glob('*.json*'))})
(d/'plan.json').write_bytes(line(record).encode())
print(json.dumps(record,sort_keys=True))
PY
# Check the frozen plan before spending compute.
cmp "$D/plan.json" ../cue-layout-coverage/plan.json
for mode in fixed mixed; do
  klab config derive run.yaml --set 'name="cue-layout-matched"' \
    --set 'seed=271' --set 'optimizer.floor=0.001' --set 'training.max_steps=1536' \
    --set "dataset.train_path=\"$D/$mode.train.jsonl\"" \
    --set "dataset.validation_path=\"$D/validation.jsonl\"" \
    --set "dataset.cache_dir=\"$D/$mode.prepared\"" \
    --set "logging.root_dir=\"$D/runs\"" \
    --set 'dataset.train_max_documents=4096' --set 'dataset.train_max_tokens=262145' \
    --set 'dataset.validation_max_documents=512' --set 'dataset.validation_max_tokens=32769' \
    --output "$D/$mode.yaml"
  klab data prepare "$D/$mode.yaml"
done
"$PY" - "$D" ../cue-layout-coverage/packed-match.json <<'PACK'
import json, sys
from hashlib import sha256
from pathlib import Path
import numpy as np

root, receipt = map(Path, sys.argv[1:])
audit = json.loads(receipt.read_bytes())
for arm in ('fixed', 'mixed'):
    paths = list((root / f'{arm}.prepared').glob('*/manifest.json'))
    assert len(paths) == 1
    for name, digest in audit['files'][arm].items():
        if name.endswith('.npy'):
            assert sha256((paths[0].parent / name).read_bytes()).hexdigest() == digest
    train = np.load(paths[0].parent / 'train.npy', mmap_mode='r')
    mask = np.load(paths[0].parent / 'train_supervision.npy', mmap_mode='r')
    assert train.shape == mask.shape == (262145,)
    assert int(mask.sum()) == 24576
    assert (mask[:-1].reshape(-1, 64).sum(1) == 6).all()
    assert sha256(train[mask].tobytes()).hexdigest() == audit['applied_target_stream_hash']
PACK
for mode in fixed mixed; do
  name="cue-layout-$mode-271"
  klab train "$D/$mode.yaml" --require-prepared --run-id "$name" --runtime-profile "$PROFILE"
  for step in 0 512 1024 1536; do
    stem=$(printf 'step_%08d_gen_' "$step")
    set -- "$D/runs/$name/checkpoints/$stem"*
    test "$#" = 1 && test -d "$1" || exit 1
    checkpoint=$1
    klab checkpoint verify "$checkpoint" --json > "$D/$mode.$step.verify.json"
    if [ "$step" = 0 ]; then continue; fi
    for layout in CHT THC; do
      klab eval "$name" --runs-dir "$D/runs" --checkpoint "$checkpoint" \
        --backend cpu --answers "$D/$layout.json" > "$D/$mode.$step.$layout.eval.json"
    done
  done
done
~~~

Match the initial weight shard hashes across arms and check each native
verification reports validity. Match recipe, seed, update, tokenizer,
and target count before joining `answers.items` by ID to the published
generator's groups. Count only exact accepted answers, and credit a
world only when its eight items are all correct. Report shared and
different prefixes separately. The packed array digests check the
actual replay inputs; manifest and native eval output bytes can differ
where they include machine-specific metadata.

## B70 repeat and untaught field order

A second matched start, seed 419, ran both arms sequentially in BF16
on one Intel Arc Pro B70. Each arm again used 1,536 updates and
294,912 assistant targets. All four native train/validation arrays in
each arm matched the corresponding ROCm arrays byte for byte, and
update-zero weights matched within the B70 pair. Both studies score
the same 64 held pairs. The start and device both changed, so the
cross-study difference cannot isolate a hardware effect.

| Update | Assistant targets | Fixed CHT | Fixed THC | Mixed CHT | Mixed THC |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 512 | 98,304 | 64/64 | 0/64 | 23/64 | 47/64 |
| 1,024 | 196,608 | 64/64 | 0/64 | 61/64 | 63/64 |
| 1,536 | 294,912 | 64/64 | 0/64 | 57/64 | 61/64 |

The gain on the second **taught** order repeated. The full endpoint
gate did not: mixed training lost seven worlds on the original order,
below both the 58/64 floor and the maximum allowed drop of four.
The 1,024-step observation would meet the numerical bar, but it is
not the declared endpoint. Do not select it using these scores.

The separately frozen **untaught** order was Choices / Tag / Hint
(CTH), where the hint moves from the middle to the last field.
The oracle remained perfect, with the same 31 prompt tokens and the
same assistant targets. At 1,536 the fixed arm got **32/64** worlds
and 394/512 items; every passing world had a shared prefix. The mixed
arm got **0/64** worlds and 109/512 items. This is a real regression
on that untaught format in this pair, not a general finding about
other field permutations. It does not isolate hint position from
the rest of the field order.

**Decision:** Keep matched format coverage as a targeted technique,
not an invariance claim or a training default. It teaches the added
format at this budget, but original and untaught formats can regress.
For a genuinely typed input, compare deterministic, semantics-preserving
normalization before adding more training variants. Keep raw and
normalized evaluations separate. No rare-exception escalation or
further dose sweep follows from this assay alone.

[Frozen B70 plan](b70-plan.json) · [B70 scores and checkpoint receipts](b70-result.json)

### Reproduce the B70 pair

Start from the rebuilt fixed and mixed source and verified tokenizer
above. Follow the same Lab commit and use a verified single-device XPU
profile in `B70_PROFILE`. Bind the same tokenizer files locally; preserve
their content and source digests. Set `PY` to the interpreter from that
profile. This changes the starting seed and backend from the ROCm run,
not the architecture, optimizer, targets or checkpoint cadence.

~~~sh
"$PY" - "$D" <<'PY'
from pathlib import Path
from hashlib import sha256
import json, sys

d = Path(sys.argv[1])
p = json.loads((d / 'CHT.json').read_bytes())
p['name'] = 'cue-layout-CTH-untrained'
for item in p['items']:
    c, h, t, end = item['prompt'].splitlines()
    assert c.startswith('Choices: ') and h.startswith('Hint: ')
    assert t.startswith('Tag: ') and end == 'Result:'
    item['prompt'] = '\n'.join((c, t, h, end))
blob = (json.dumps(p, sort_keys=True) + '\n').encode()
assert sha256(blob).hexdigest() == '62b572eb121060cda1ed53de22a1687b584ba36d46c396cdc3a4ddbe06e4ad87'
(d / 'CTH.json').write_bytes(blob)
(d / 'CTH.groups.json').write_bytes((d / 'CHT.groups.json').read_bytes())
PY
export ZE_AFFINITY_MASK=0 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
klab() { "$PY" -m klab "$@"; }
for mode in fixed mixed; do
  klab config derive "$D/$mode.yaml" --set 'seed=419' \
    --set 'runtime.backend="xpu"' --set "logging.root_dir=\"$D/b70-runs\"" \
    --output "$D/$mode.b70.yaml"
  klab data prepare "$D/$mode.b70.yaml"
  # Recheck the four array digests against packed-match.json before training.
  run="cue-layout-$mode-419-b70"
  klab train "$D/$mode.b70.yaml" --require-prepared --run-id "$run" \
    --runtime-profile "$B70_PROFILE"
  for step in 0 512 1024 1536; do
    stem=$(printf 'step_%08d_gen_' "$step")
    set -- "$D/b70-runs/$run/checkpoints/$stem"*
    test "$#" = 1 && test -d "$1" || exit 1
    checkpoint=$1
    klab checkpoint verify "$checkpoint" --json > "$D/$mode.b70.$step.verify.json"
    test "$step" = 0 && continue
    for layout in CHT THC CTH; do
      if [ "$layout" = CTH ] && [ "$step" != 1536 ]; then continue; fi
      klab eval "$run" --runs-dir "$D/b70-runs" --checkpoint "$checkpoint" \
        --backend cpu --answers "$D/$layout.json" > "$D/$mode.b70.$step.$layout.eval.json"
    done
  done
done
~~~

Verify the two update-zero weight shards match within the B70 pair and
that every native checkpoint verification passed. Use the same strict
eight-item world recount for each layout. Keep CTH outside the original
gate, whether its result is high or low.

## Source audit: normalize field names, preserve choice order

The strict source parser normalized **3,072/3,072** field-order
variants of the existing 512 held cases to byte-identical original
CHT prompts, with the same gold answers. This includes the archived
THC and CTH panels, joined by item ID. It rejected all nine malformed
fixtures. Sorting the *values inside Choices*, by contrast, changes
the correct left/right answer for **1,536/3,072** variants. So only the
three named fields can be reordered; do not reorder the list.

The fixed B70 checkpoint already scored 64/64 worlds on these exact
canonical bytes. For the same tokenizer, checkpoint and decode
settings, a wrapper that supplies those bytes presents the same inputs
to the model. The [receipt](field-normalization-audit.json) records
that equivalence, not a second model score or a serving deployment.
This does not repair ambiguous, missing or open-text evidence or
qualify the separate tag-mediated lookup test. No GPU or model forward
was needed for this check.

To replay the source audit, rebuild the CHT, THC, and CTH panels
above. For each of the 512 canonical prompts, permute its three
field lines six ways while leaving the exact Result boundary last.
Accept exactly one field each for Choices, Hint and Tag. Require
Choices to be two distinct, ordered, valid vocabulary values; Hint
to be L/R; Tag to be A/B. Render in CHT order and compare bytes
and gold to the original by ID. Independently compute gold by
indexing the parsed original list with the hint. For the negative
control, sort only the two values and recount changed gold. Reject
duplicates, missing or unknown fields, extra lines, invalid hint
or tag, duplicate or malformed choices, and an inexact Result
boundary. Check the archived CHT receipt separately if you have
its native outputs; the byte check needs no checkpoint.
