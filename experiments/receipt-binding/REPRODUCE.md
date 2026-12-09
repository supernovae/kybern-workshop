# Rebuild and replay the checkpoint receipt pilot

Use Model Lab at commit 6b488cbdbc7796ed57d0d386e35608e60de0acbe,
one B70 and a verified native XPU BF16 runtime profile. Use the
[published lookup tokenizer](../lookup-order-confirmation/REPRODUCE.md#build-the-original-task-rows-and-tokenizer-inputs)
and the complete lookup-order-confirmation run as the base. Perform that
recipe's source checkout and tokenizer-source build first, including
the fit and validation JSONL under its work/inputs directory. Lab
verifies the fit-source fingerprint during preparation even when using
the supplied tokenizer. Run from
this experiment directory, with a new absolute scratch directory D,
the local runtime profile PROFILE, and the runtime Python PY.

~~~sh
set -euo pipefail
: "${D:?Set a new absolute scratch directory}"
: "${PROFILE:?Set a verified XPU runtime profile}"
: "${PY:=python}"
: "${ZE_AFFINITY_MASK:=0}"
mkdir -p "$D"
R="$PWD"
BASE=$(realpath ../lookup-order-confirmation)
TOK="$BASE/assets/tokenizer.json"
export KLAB_WORK_DIR="$D/lab" OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 ZE_AFFINITY_MASK
klab() { "$PY" -m klab "$@"; }

cat > "$D/build.py" <<'PY'
from collections import Counter, defaultdict
from itertools import combinations, product
from hashlib import sha256
from pathlib import Path
import json, random, sys
from tokenizers import Tokenizer

d, tokfile = map(Path, sys.argv[1:])
def digest(p): return sha256(p.read_bytes()).hexdigest()
assert digest(tokfile) == '80a77dba669ebbaa184202cea69ed5bddd8cc1fd67f4a028729d627115c3b3d0'
tok=Tokenizer.from_file(str(tokfile))
def line(x): return json.dumps(x,sort_keys=True)+'\n'
def record(name, x): (d/name).write_text(line(x))
def extract(prompt):
    a,b,q,z=prompt.split('\n')
    rows=[r.split()[1:] for r in (a,b)]
    matches=[status for key,status,_ in rows if key==q.split()[1]]
    assert len(matches)==1 and z.split()[1] in ('A','B')
    return rows, q.split()[1], z.split()[1], matches[0]
pools={i:[] for i in (0,1)}
for a,b in combinations([f'{p}_{s}' for p,s in product('abcdefgh','mnpqrstw')],2):
    pools[int(a[0]==b[0])].append((a,b))
sets={k:[] for k in ('train','validation','held')}
for shared,pairs in pools.items():
    random.Random(20261209191+shared).shuffle(pairs)
    sets['held'].extend(pairs[:32])
    sets['validation'].extend(pairs[32:48])
    sets['train'].extend(pairs[48:112])
assert [len(v) for v in sets.values()]==[128,32,64]
assert len(set().union(*map(set,sets.values())))==224
assert all(set(k for p in v for k in p)<=set(k for p in sets['train'] for k in p) for v in sets.values())
plan={}
for name, pairs in sets.items():
    chat=[]; items=[]; groups=defaultdict(list); targetlens=Counter(); totals=Counter()
    shortcuts={k:defaultdict(Counter) for k in ('ignore_query','first','last','newest','oldest','query_identity')}
    qcross=defaultdict(list); scross=defaultdict(list)
    for world,pair in enumerate(pairs):
        for inv,y0,y1,newest,query,tag in product((0,1),('pass','fail'),('pass','fail'),(0,1),(0,1),('A','B')):
            stat=(y0,y1)
            rows=[(pair[j],stat[j],('A' if j==newest else 'B')) for j in (inv,1-inv)]
            p='\n'.join([f'Record: {key} {status} {age}' for key,status,age in rows]+[f'Checkpoint: {pair[query]}',f'Tag: {tag}'])
            y=stat[query]
            archive,q,z,res=extract(p)
            assert q==pair[query] and z==tag and res==y
            pre=tok.encode(p+'\nResult:',add_special_tokens=False).ids
            full=tok.encode(p+'\nResult: '+y,add_special_tokens=False).ids
            assert full[:len(pre)]==pre and tok.decode(full[len(pre):]).strip()==y
            targetlens[(y,len(full)-len(pre))]+=1; totals[len(full)]+=1
            assert len(full)<64
            key=f'{world}:{inv}:{y0}:{y1}:{newest}:{query}:{tag}'
            scope='opposite' if y0!=y1 else 'agree'
            groups[(world,scope)].append(key)
            qcross[(world,inv,y0,y1,newest,tag)].append(y)
            scross[(world,inv,y0,y1,newest,query)].append(y)
            preds={'first':archive[0][1],'last':archive[1][1],
                   'newest':next(r[1] for r in archive if r[2]=='A'),
                   'oldest':next(r[1] for r in archive if r[2]=='B')}
            for f,v in preds.items(): shortcuts[f][scope]['correct']+=(v==y)
            shortcuts['ignore_query'][scope][p.splitlines()[0]+'\n'+p.splitlines()[1]+'\n'+p.splitlines()[3],y]+=1
            shortcuts['query_identity'][scope][q,y]+=1
            chat.append(dict(format_version=2,loss_mode='assistant_only',messages=[dict(role='user',content=p),dict(role='assistant',content=y)]))
            items.append(dict(id=key,kind='text',category=('shared' if pair[0][0]==pair[1][0] else 'different')+'-'+scope,prompt=p+'\nResult:',accepted=[y]))
    assert len({i['prompt'] for i in items})==len(items)==64*len(pairs)
    assert all(len(g)==32 for g in groups.values())
    assert all(len(v)==2 and (v[0]!=v[1])==(k[2]!=k[3]) for k,v in qcross.items())
    assert all(len(v)==2 and v[0]==v[1] for v in scross.values())
    assert all(shortcuts[f]['opposite']['correct']==16*len(pairs) and shortcuts[f]['agree']['correct']==32*len(pairs) for f in ('first','last','newest','oldest'))
    assert all(v==shortcuts['ignore_query']['opposite'][p,('pass' if y=='fail' else 'fail')] for (p,y),v in shortcuts['ignore_query']['opposite'].items())
    assert all(v==shortcuts['query_identity'][s][q,('pass' if y=='fail' else 'fail')] for s in ('agree','opposite') for (q,y),v in shortcuts['query_identity'][s].items())
    plan[name]=dict(worlds=len(pairs),rows=len(items),target_counts={f'{a}:{b}':n for (a,b),n in sorted(targetlens.items())},token_length_counts=totals,
                    query_flips=sum(k[2]!=k[3] for k in qcross),query_same=sum(k[2]==k[3] for k in qcross),shams=len(scross),
                    opposite_oracle_worlds=len(pairs),opposite_query_blind_max_items=len(items)//4,opposite_query_blind_strict_worlds=0)
    if name=='held':
        record('held.json',dict(schema_version=1,name='receipt-binding',split='development',items=items,max_new_tokens=6))
        record('groups.json',[dict(world=w,scope=s,items=g) for (w,s),g in sorted(groups.items())])
    else:
        if name=='train':random.Random(20261209193).shuffle(chat)
        (d/(name+'.jsonl')).write_text(''.join(map(line,chat)))
record('plan.json',dict(schema_version=1,question='Can a native model retrieve the result from the receipt for the requested checkpoint?',
    selector='query checkpoint equality; A/B age and Tag are not authoritative',source_seed=20261209191,order_seed=20261209193,
    training_seed=619,training_max_steps=1536,score_steps=[512,1024,1536],
    gate='endpoint >=58/64 strict opposite worlds AND >=58/64 strict agreeing worlds; single start qualifies as a pilot, not a general claim',
    evidence_variant='No absent or duplicate receipt in training or this gate',sets=plan,
    input_sha256={p.name:digest(p) for p in (d/n for n in ('groups.json','held.json','train.jsonl','validation.jsonl'))},tokenizer_sha256=digest(tokfile)))
print((d/'plan.json').read_text(),end='')
PY
"$PY" "$D/build.py" "$D" "$TOK"
cmp "$R/results/plan.json" "$D/plan.json"

klab config derive "$BASE/run.yaml" \
  --set 'name="mol-receipt-binding"' --set 'seed=619' \
  --set 'runtime.backend="xpu"' --set 'runtime.device_index=0' \
  --set 'training.deterministic=true' --set 'training.max_steps=1536' \
  --set 'optimizer.floor=0.001' \
  --set "tokenizer.path=\"$TOK\"" \
  --set "dataset.train_path=\"$D/train.jsonl\"" \
  --set "dataset.validation_path=\"$D/validation.jsonl\"" \
  --set "dataset.cache_dir=\"$D/prepared\"" \
  --set 'dataset.train_max_documents=8192' --set 'dataset.validation_max_documents=2048' \
  --set 'dataset.train_max_tokens=524289' --set 'dataset.validation_max_tokens=131073' \
  --set "logging.root_dir=\"$D/runs\"" --output "$D/run.yaml"
klab data prepare "$D/run.yaml"

cd "$D"
"$PY" - "$TOK" <<'PY'
from collections import Counter
from hashlib import sha256
from pathlib import Path
from tokenizers import Tokenizer
import json, numpy as np, sys
base=Path('.')
tok=Tokenizer.from_file(sys.argv[1])
def digest(p): return sha256(p.read_bytes()).hexdigest()
def encode(x): return tuple(tok.encode(x,add_special_tokens=False).ids)
plan=json.loads(Path('plan.json').read_text())
for path,sha in plan['input_sha256'].items():
 assert digest(Path(path))==sha
assert all({k.split(':')[1] for k in section['target_counts']}=={'2'} for section in plan['sets'].values())
p=next(base.glob('prepared/*/manifest.json')).parent
audit={}
for name in ('train','validation'):
 raw=Path(f'{name}.jsonl').read_text().splitlines()
 t=np.load(p/f'{name}.npy');m=np.load(p/f'{name}_supervision.npy')
 assert t.shape==m.shape==(len(raw)*64+1,) and not m[-1]
 signatures=Counter(); streams=Counter(); actual=Counter(); a=Counter()
 for l in raw:
  prompt,value=[v['content'] for v in json.loads(l)['messages']]
  pref=encode(prompt+'\nResult:'); full=encode(prompt+'\nResult: '+value)
  assert full[:len(pref)]==pref
  signatures[full]+=1; streams[pref]+=1
 for row,mask in zip(t[:-1].reshape(-1,64),m[:-1].reshape(-1,64)):
  ix=np.flatnonzero(mask)
  assert len(ix)==3 and list(ix)==list(range(ix[0],ix[0]+3)) and row[ix[-1]]==3
  actual[tuple(row[:ix[-1]])]+=1; a[tuple(row[ix[0]:ix[-1]+1])]+=1
 assert len(streams)==len(raw), 'tokenized prompt collision'
 assert actual==signatures, 'packing changed prefix or target'
 assert len(a)==2 and len(set(a.values()))==1,'unbalanced target encoding'
 audit[name]=dict(rows=len(raw),mask_targets=int(m.sum()),unique_prefixes=len(streams),
                  packed_sha256=digest(p/f'{name}.npy'),supervision_sha256=digest(p/f'{name}_supervision.npy'))
panel=json.loads(Path('held.json').read_text())['items']
prefix=[encode(x['prompt']) for x in panel]
assert len(set(prefix))==len(panel)
audit['terminal_token']=tok.id_to_token(3)
audit['held_prompt_prefixes']=len(prefix)
audit['plan_sha256']=digest(Path('plan.json'))
audit['train_script_sha256']=digest(Path('build.py'))
Path('pack-audit.json').write_text(json.dumps(audit,sort_keys=True)+'\n')
print(Path('pack-audit.json').read_text(),end='')
PY
"$PY" - "$R/results/pack-audit.json" <<'PY'
from pathlib import Path
import json, sys
measured, replay = (json.loads(Path(f).read_text()) for f in (sys.argv[1], 'pack-audit.json'))
# The checked-in inline source has trailing whitespace normalized.
for receipt in (measured, replay):
    receipt.pop('train_script_sha256')
assert measured == replay
PY

run=mol-receipt-binding-619-b70
klab train run.yaml --require-prepared --run-id "$run" --runtime-profile "$PROFILE"
"$PY" - <<'PY'
from pathlib import Path
from hashlib import sha256
import json
raw=Path('held.json').read_bytes(); data=json.loads(raw)
assert len(data['items'])==4096
shards=[]
for i in range(4):
    p=Path(f'held.{i}.json')
    p.write_text(json.dumps({**data,'items':data['items'][1024*i:1024*(i+1)]},sort_keys=True)+'\n')
    shards.append({'file':p.name,'sha256':sha256(p.read_bytes()).hexdigest()})
assert data['items']==[i for row in shards for i in json.loads(Path(row['file']).read_text())['items']]
Path('score-shards.json').write_text(json.dumps({'parent_sha256':sha256(raw).hexdigest(),'shards':shards},sort_keys=True)+'\n')
PY
cmp "$R/results/score-shards.json" score-shards.json
for step in 0 512 1024 1536; do
  stem=$(printf 'step_%08d_gen_' "$step")
  set -- "$D/runs/$run/checkpoints/$stem"*
  test "$#" = 1 && test -d "$1" || exit 1
  cp=$1
  klab checkpoint verify "$cp" --json > "$step.verify.json"
  if [ "$step" = 0 ]; then continue; fi
  for shard in 0 1 2 3; do
    klab eval "$run" --runs-dir "$D/runs" --checkpoint "$cp" \
      --backend cpu --answers "$D/held.$shard.json" > "$step.$shard.eval.json"
  done
done
printf '0\n' > score.EXIT
"$PY" - <<'PY'
from pathlib import Path
from collections import defaultdict
from hashlib import sha256
import json

p=Path('.')
def load(n): return json.loads((p/n).read_text())
def h(n):return sha256((p/n).read_bytes()).hexdigest()
assert (p/'score.EXIT').read_text().strip()=='0'
plan=load('plan.json')
audit=load('pack-audit.json')
assert h('plan.json')==audit['plan_sha256']
for file,digest in plan['input_sha256'].items(): assert h(file)==digest
shards=load('score-shards.json')
assert shards['parent_sha256']==h('held.json')
panel=load('held.json')['items']
assert all(shard['sha256']==h(shard['file']) for shard in shards['shards'])
assert panel==[i for s in shards['shards'] for i in load(s['file'])['items']]
truth={r['id']:r for r in panel}
groups=load('groups.json')
allids=[i for g in groups for i in g['items']]
assert len(allids)==len(truth)==len(set(allids))==4096 and set(allids)==truth.keys()
assert all(load(f'{s}.verify.json')['valid'] for s in (0,512,1024,1536))
result={'schema_version':1,'scope':'one positive-control pilot; no treatment comparison, absent evidence, layout, or memorization claim',
        'plan_sha256':h('plan.json'),'pack_audit_sha256':h('pack-audit.json'),
        'score_shards_sha256':h('score-shards.json'),'lab_commit':'6b488cbdbc7796ed57d0d386e35608e60de0acbe','rows':len(panel),'scores':{}}
for step in plan['score_steps']:
 files=[f'{step}.{i}.eval.json' for i in range(len(shards['shards']))]
 reports=[load(f) for f in files]
 ident=reports[0]['identity']
 assert all(n['identity']==ident for n in reports)
 native=[]
 for i,n in enumerate(reports):
  s=shards['shards'][i]
  assert n['answers']['sha256']==s['sha256']
  items=n['answers']['items']
  assert len(items)==len(load(s['file'])['items']) and {r['id'] for r in items}=={r['id'] for r in load(s['file'])['items']}
  native.extend(items)
 assert ident['run_id']=='mol-receipt-binding-619-b70' and ident['step']==step
 assert ident['tokens_seen']==step*96,(ident['tokens_seen'],step*96)
 assert ident['config']['seed']==619 and ident['tokenizer_sha256']==plan['tokenizer_sha256']
 assert ident['training_runtime']['backend']=='xpu' and ident['runtime']['backend']=='cpu'
 rows={r['id']:r for r in native}
 assert truth.keys()==rows.keys() and len(rows)==len(native)
 ok={}; norm={}; sham=defaultdict(list); q=defaultdict(list)
 for i,r in rows.items():
  assert r['accepted']==truth[i]['accepted'] and r['category']==truth[i]['category']
  norm[i]=r['normalized_answer']; ok[i]=norm[i] in truth[i]['accepted']
  assert ok[i]==r['correct']
  f=i.split(':'); sham[tuple(f[:-1])].append(i); q[tuple(f[:-2]+f[-1:])].append(i)
 result['scores'][step]=dict(supervised_targets=ident['tokens_seen'],checkpoint_sha256=ident['checkpoint_sha256'],
     native_eval_sha256={f:h(f) for f in files},native_verify_sha256=h(f'{step}.verify.json'),
     by_scope={scope:dict(items_correct=sum(ok[i] for g in groups if g['scope']==scope for i in g['items']),
                          strict=sum(all(ok[i] for i in g['items']) for g in groups if g['scope']==scope),
                          worlds=64,items=2048) for scope in ('agree','opposite')},
     correct_across_sham=sum(all(ok[i] for i in g) for g in sham.values()),
     same_answer_across_sham=sum(norm[g[0]]==norm[g[1]] for g in sham.values()),
     correct_decisive_flips=sum(all(ok[i] for i in g) for k,g in q.items() if k[2]!=k[3]),
     correct_no_change_on_agreement=sum(all(ok[i] for i in g) for k,g in q.items() if k[2]==k[3]))
result['gate_passed']=all(g['strict']>=58 for g in result['scores'][1536]['by_scope'].values())
(p/'result.json').write_text(json.dumps(result,indent=2,sort_keys=True)+'\n')
print(json.dumps(result,sort_keys=True))
PY
~~~

The first failed attempt to score all 4,096 items in one command is not
needed for replay. Shards are part of the input declaration, not new
experimental samples. The checkpoint identifiers are treated as plain
text; there is no external model judge. Compare scores and exact counts
first; native file hashes can differ if a local receipt contains
different machine metadata.

## Familiar-input check

Use the endpoint with a new answer panel sampled from the already
generated training rows. The first eight lexicographically sorted
unordered pairs in each ID prefix stratum reproduce the 16 checked
pairs. Evaluate and report both agreement and conflict separately.
Run from D after the previous commands.

~~~sh
"$PY" - <<'PY'
from collections import defaultdict
from pathlib import Path
import json
groups=defaultdict(list)
for row in map(json.loads,Path('train.jsonl').read_text().splitlines()):
    text,y=(m['content'] for m in row['messages'])
    fields=text.splitlines()[:2]
    keys=tuple(sorted(r.split()[1] for r in fields))
    groups[keys].append((text,y))
assert all(len(v)==64 for v in groups.values())
pairs=[k for shared in (False,True)
         for k in sorted(k for k in groups if (k[0][0]==k[1][0])==shared)[:8]]
items=[]
for j,key in enumerate(pairs):
    for i,(prompt,answer) in enumerate(sorted(groups[key])):
        a,b=prompt.splitlines()[:2]
        scope='agree' if a.split()[2]==b.split()[2] else 'opposite'
        items.append(dict(id=f'{j}:{i}',kind='text',category=scope,
                          prompt=prompt+'\nResult:',accepted=[answer]))
assert len({i['prompt'] for i in items})==1024
held=json.loads(Path('held.json').read_text())
Path('familiar.json').write_text(json.dumps({**held,'name':'receipt-binding-familiar','items':items},sort_keys=True)+'\n')
PY
klab eval "$run" --runs-dir "$D/runs" --checkpoint "$cp" \
  --backend cpu --answers "$D/familiar.json" > familiar.eval.json
~~~

Join by ID and compare the exact answer against the generated key.
For each agreement/conflict slice, group by the ID component before
the colon. A world must pass all 32 items within its slice. See the
[familiar receipt](results/familiar-result.json).

## First-token diagnostic

From the same scratch directory D and after generating the held panel
above, use the existing native ranking command. Preserve the original
prompt bytes and independently verify the two fragments encode exactly
the first answer tokens. Use the same four contiguous shards.

~~~sh
"$PY" - "$TOK" <<'PY'
from hashlib import sha256
from pathlib import Path
from tokenizers import Tokenizer
import json,sys
t=Tokenizer.from_file(sys.argv[1])
items=json.loads(Path('held.json').read_bytes())['items']
def encode(s): return t.encode(s,add_special_tokens=False).ids
for shard in range(4):
    rows=[]
    for item in items[1024*shard:1024*(shard+1)]:
        p=item['prompt']
        for fragment,whole,token in [('pa','pass',959),('f','fail',339)]:
            one=encode(p+' '+fragment)
            full=encode(p+' '+whole)
            assert one==encode(p)+[token] and full[:-1]==one
        answer={'pass':'pa','fail':'f'}[item['accepted'][0]]
        rows.append(dict(id=item['id'],category=item['category'],prefix=p,
                         candidates=['pa','f'],answer=answer))
    Path(f'margins.{shard}.json').write_text(json.dumps(
        dict(schema_version=1,name='receipt-first-answer',items=rows),
        sort_keys=True)+'\n')
PY
for step in 512 1024 1536; do
  stem=$(printf 'step_%08d_gen_' "$step")
  set -- "$D/runs/$run/checkpoints/$stem"*
  test "$#" = 1 && test -d "$1" || exit 1
  for shard in 0 1 2 3; do
    klab eval "$run" --runs-dir "$D/runs" --checkpoint "$1" \
      --backend cpu --ranking "$D/margins.$shard.json" > "$D/margin-$step.$shard.json"
  done
done
~~~

Join native scores by the original colon-separated item ID. Define
\(m = \mathrm{score}(\text{pa})-\mathrm{score}(\text{f})\).
For each pair/order/recency/tag cell use the respective pass-query
minus fail-query margin under each of the two opposite verdict
assignments. The sham comparator is the maximum absolute tag-only
change over the four query/assignment cases in that cell.
