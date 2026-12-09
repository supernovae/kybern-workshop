# Replay the visible-choice swap readout

Pin Model Lab to 6b488cbdbc7796ed57d0d386e35608e60de0acbe. Use the
workstation CPU and the [reference archive](REFERENCE-SPECIMENS.md).
Set P to its absolute root and verify SHA256SUMS against the reference
receipt. Set K to the interpreter in the pinned runtime, and D to an
empty scratch directory. Put reference-specimens.json,
suffix-readout-design.json and held.ranking.json in D. The first two
are checked in beside this document; [rebuild the held ranking
panel](SUFFIX-READOUT.md#rebuild-the-panels) and verify its pinned hash.
The readout verifies checkpoint identities, uses native loading and
FP32 score parity, and writes only scratch results. It never writes
an evaluation receipt into the immutable run store.

~~~sh
set -euo pipefail
: "${D:?}" "${P:?}" "${K:?}"
export P K OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
cd "$D"
cat > protocol.json <<'SWAP_EOF'
{"scope":"Exploratory readout intervention on the existing 61 shared-prefix development worlds. No adaptation or optimizer experiment. Reuse all matched snapshots; no fresh-confirmation claim.","prediction":"If candidate identity preference hides a model's response to position, antisymmetrizing same-tag margins across the two orders should recover opposite-key decisions without using a source tag map for prediction.","primary_gate":"At cutoff, balanced 283 retains 61/61 worlds, and balanced 281 passes >=31/61 worlds and gains >=10 worlds over both native and matched hint-flip average in strict exact visible-label selection. All 32 choices required per world. Ties within 1e-6 nats fail. Thresholds fixed before loading any model for this contrast.","controls":["native two-choice margin","two-forward same-order average with irrelevant hint switched","same-form exact source router (a separate, privileged reference)","tag-independent left-choice and lexical-choice shortcuts (must pass 0 complete worlds)","four archived matched trajectories and their untrained baselines"],"test":"No fitting, labels or tag-side mapping as model inputs. Query original prompt and its swap with hint and key unchanged; use half the sum of displayed-left-minus-displayed-right margins, return the corresponding label in original order."}
SWAP_EOF
cat > readout.py <<'SWAP_EOF'
from collections import defaultdict
from dataclasses import replace
from hashlib import sha256
from pathlib import Path
from time import perf_counter
import ast,json,os,sys
import numpy as np
import torch
from klab.evaluation.inference import load_run
from klab.evaluation.rankings import read_ranking
from klab.probes.scoring import encode,score_encoded_choices
torch.set_num_threads(2)
torch.set_num_interop_threads(1)
torch.use_deterministic_algorithms(True)
R=Path(os.environ["P"])/"runs"; name=sys.argv[1]; step=int(sys.argv[2])
def j(p): return json.loads(Path(p).read_bytes())
def h(p): return sha256(Path(p).read_bytes()).hexdigest()
t0=perf_counter()
design=j('suffix-readout-design.json'); ref=j('reference-specimens.json')
c,=(q for q in ref['run_records'][name]['checkpoints'] if q['step']==step)
v=load_run(name,R,str(R/name/'checkpoints'/c['directory']),backend='cpu',expected_checkpoint_sha256=c['checkpoint_sha256'])
assert v.identity['step']==step and v.identity['tokens_seen']==c['applied_targets']
assert v.identity['tokenizer_sha256']==ref['shared_tokenizer_file_sha256']
assert v.identity['runtime']['precision']=='fp32' and not v.model.training
cfg=v.config.model_copy(update={'runtime':v.config.runtime.model_copy(update={'precision':'fp32'})})
measuring=replace(v,config=cfg)
panel,digest=read_ranking(Path('held.ranking.json'))
assert digest==design['splits']['held']['panel_sha256']
rows=list(panel.items)
assert len(rows)==1952
table={}
all_ids=[]
by_len=defaultdict(list)
for n,p in enumerate(rows):
    w,o,key,hint=p.id.split(':'); idx=(w,int(o),key,hint)
    assert idx not in table
    table[idx]=n
    context=p.prefix.splitlines()
    assert list(map(repr,ast.literal_eval(context[0].split(': ',1)[1])))==list(p.candidates)
    assert context[1:]==[f'Hint: {hint}',f'Tag: {key}','Result:']
    a=encode(v,p.prefix); b=[encode(v,p.prefix+' '+k) for k in p.candidates]
    assert all(c[:len(a)]==a and len(c)-len(a)==5 for c in b)
    assert b[0][:-2]==b[1][:-2] and b[0][-2]!=b[1][-2] and b[0][-1]==b[1][-1]
    by_len[len(b[0])].append(n)
    all_ids.append((a,b))
margin=np.empty(len(rows),dtype=np.float64)
parity=0.
with torch.inference_mode():
    for ns in by_len.values():
        for beg in range(0,len(ns),64):
            take=ns[beg:beg+64]
            x=torch.tensor([seq for i in take for seq in all_ids[i][1]],dtype=torch.int64)
            logits=torch.log_softmax(v.model(x[:,:-1])[:,-5:,:].float(),-1)
            score=torch.gather(logits,-1,x[:,-5:].unsqueeze(-1)).squeeze(-1).double().mean(-1).reshape(-1,2)
            margin[take]=(score[:,0]-score[:,1]).numpy()
    for i,p in enumerate(rows[::113]):
        n=i*113; a,b=all_ids[n]
        q=score_encoded_choices(measuring,a,{k:c[len(a):] for k,c in zip(p.candidates,b,strict=True)})
        got=q[p.candidates[0]]-q[p.candidates[1]]
        parity=max(parity,abs(margin[n]-got))
        assert abs(margin[n]-got)<=2e-4 and (margin[n]>1e-6)==(got>1e-6) and (margin[n]< -1e-6)==(got< -1e-6)
ok=defaultdict(dict)
def choice(values,m):
    return values[0] if m>1e-6 else values[1] if m< -1e-6 else None
for (w,o,key,hint),i in table.items():
    p=rows[i]; sidx=table[w,1-o,key,hint]; hidx=table[w,o,key,'L' if hint=='R' else 'R']
    assert p.candidates==rows[sidx].candidates[::-1] and p.candidates==rows[hidx].candidates
    # Decisions made without source rules or any answer keys.
    y={"native":choice(p.candidates,margin[i]),"swap":choice(p.candidates,(margin[i]+margin[sidx])/2),
       "hint_average":choice(p.candidates,(margin[i]+margin[hidx])/2),
       "always_left":p.candidates[0],"lexical":min(p.candidates)}
    y["source_oracle"]=p.candidates[design['source_tag_to_side'][key]]
    for condition,value in y.items():
        ok[condition][(w,o,key,hint)]=value==p.answer
out={}
for method,res in ok.items():
    by_world=defaultdict(list)
    by_cross=defaultdict(list)
    keypair={k:tuple(pair) for pair in design['key_pairs'] for k in pair}
    for (w,o,k,hint),val in res.items():
        by_world[w].append(val); by_cross[w,keypair[k],hint].append(val)
    assert len(by_world)==61 and {len(g) for g in by_world.values()}=={32}
    assert len(by_cross)==488 and {len(g) for g in by_cross.values()}=={4}
    out[method]=dict(item_correct=sum(res.values()),strict_worlds=sum(all(v) for v in by_world.values()),
                     strict_crosses=sum(all(v) for v in by_cross.values()))
assert out['source_oracle']['strict_worlds']==61 and not any(out[k]['strict_worlds'] for k in ('always_left','lexical'))
print(json.dumps(dict(run=name,step=step,checkpoint=c['checkpoint_sha256'],panel_sha256=digest,
    protocol_sha256=h('protocol.json'),scores=out,parity_max_error=parity,seconds=perf_counter()-t0),sort_keys=True))
SWAP_EOF
cat > launch.sh <<'SWAP_EOF'
set -euo pipefail
trap 'rc=$?; echo "$rc" > EXIT; date -u +%FT%TZ > END' EXIT
date -u +%FT%TZ > START
sha256sum protocol.json > protocol.sha256
for n in stable-key-281-stable balanced-key-281 stable-key-283-stable balanced-key-283; do
 for s in 0 512 1024 1536; do printf '%s %s\n' "$n" "$s"; done
done | xargs -n2 -P8 bash -c '
export KLAB_WORK_DIR="$PWD/lab"
"$0" readout.py "$1" "$2" > "$1-$2.part" 2> "$1-$2.log"
rc=$?; test "$rc" = 0 && mv "$1-$2.part" "$1-$2.json"
' "$K"
"$K" - <<'PY'
from pathlib import Path
import json
r={}
for n in ('stable-key-281-stable','balanced-key-281','stable-key-283-stable','balanced-key-283'):
    r[n]={}
    for s in (0,512,1024,1536):
        p=json.loads(Path(f'{n}-{s}.json').read_text())
        assert p["run"]==n and p["step"]==s
        r[n][str(s)]=p
def result(n,s,m): return r[n][str(s)]["scores"][m]["strict_worlds"]
assert result('balanced-key-283',1536,'native')==61 and result('balanced-key-281',1536,'native')==4
n='balanced-key-281'; x=result(n,1536,'swap')
qual=(x>=31 and x-max(result(n,1536,'native'),result(n,1536,'hint_average'))>=10 and result('balanced-key-283',1536,'swap')==61)
summary=dict(cells=r,passed=qual,interpretation="Reused development panel; no claim of held confirmation or training improvement.")
Path('result.json').write_text(json.dumps(summary,sort_keys=True,indent=2)+'\n')
for n,g in r.items(): print(n,{s:{k:q['scores'][k]['strict_worlds'] for k in ('native','swap','hint_average')} for s,q in g.items()})
print("Gate",qual)
PY
SWAP_EOF
bash launch.sh
~~~

Compare the strict and item counts with position-swap-result.json. Elapsed time
and runtime details may differ across machines. This replay performs no training.
