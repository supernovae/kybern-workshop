# Does balancing the candidate components restore transfer?

The [stable-key pilot](RESULT.md) showed failure under an unselected
suffix edit. Before changing capacity or testing rarity, replace its
structured pairings with two balanced matchings. Keep the same 128
distinct training pairs, 4,096 training records, all keys, label
counts, deterministic starts 281 and 283, native optimizer and exact
1,536 updates / 294,912 applied targets. Retain the same validation
dataset and checkpoint schedule. Compare to the already-trained
structured stable models on a fresh evaluation panel. Do not retrain
the structured arm or the volatile control.

A finite-field map with independently permuted coordinates supplies each
left and right value once per matching. In each of the four cross-side
prefix/suffix tables, every combination occurs twice across the two
training matchings. Thus no one component of the other candidate
predicts any component of the desired value, including the earlier
modulo-four suffix shortcut. Both full candidates can still have joint
dependencies. We change how candidates are paired, not just one scalar
correlation; a rescue establishes a same-budget design improvement
rather than an exclusive explanation of the previous failure.

The fresh, completed-before-training test matching contains all 64
values on both sides, with no unordered pair from either training arm
or prior validation/test. Score both arms at steps 512, 1,024 and
1,536. Report exact items, strict groups and off-list completions, plus
the strict breakdown by opposite-key pair. Treat the four groups
sharing a context as related. Advance only if both balanced endpoints
score at least **232/256** strict groups and **52/64** in every key-pair
slice, and beat the matching structured endpoint by **128/256** or
more. If structured also qualifies, diagnose the domain dependence;
do not promote the balanced recipe on this evidence alone.

[Observed result](BALANCED-RESULT.md).

## Reproduce the balanced corpus

The [design record](balanced-design.json) fixes the three matchings and
the generated file digests. The [native pack check](balanced-packed.json)
matches supervision positions, target-string multiplicities and
validation bytes to the structured arm. Run the following with the
same pinned Python from the [stable-key replay](README.md#native-reproduction),
setting `D` to a new absolute scratch directory.

~~~sh
mkdir -p "$D"
"$PY" - "$D" <<'PY'
from collections import Counter
from itertools import product
from pathlib import Path
import hashlib,json,random,sys

d=Path(sys.argv[1])
ring=[f'{a}_{b}' for a in 'abcdefgh' for b in 'mnpqrstw']
keys=[('A','F'),('G','B'),('C','D'),('E','I')]
left={x for x,_ in keys}
keyset=sorted(x for p in keys for x in p)
def gf(x,y):
 z=0
 while y:
  if y&1:z^=x
  y>>=1
  x<<=1
  if x&8:x^=0b1011
 return z
def canonical(p): return tuple(sorted(p))
def edges(p): return {canonical(e) for e in p}
board=[]
for i in range(64):
 a,b=divmod(i,8)
 board.append((gf(2,a)^gf(3,b),gf(4,a)^gf(5,b)))
known={h:edges((i,(i+h)%64) for i in range(64)) for h in (1,5,21,27)}
rng=random.Random(2026120857)
taken=set(known[21] | known[27])
made=[]
for slot in range(3):
 forbidden=taken | (known[1] | known[5] if slot>=2 else set())
 for attempt in range(1000000):
  u,v=(rng.sample(range(8),8) for _ in range(2))
  pair=[]; s=set()
  for i,(a,b) in enumerate(board):
   j=8*u[a]+v[b]; edge=canonical((i,j))
   if i==j or edge in forbidden or edge in s:break
   pair.append((i,j));s.add(edge)
  if len(pair)==64:
   assert len({r for _,r in pair})==64
   made.append((u,v,pair)); taken|=s
   break
 else: raise RuntimeError(f'failed to find matching {slot}')
 print(slot,attempt)
train=made[0][2]+made[1][2]; test=made[2][2]
assert len(edges(train))==128 and len(edges(test))==64
assert not (edges(train)&edges(test) or edges(test)&set().union(*known.values()))
def components(p, side):return [divmod(v[side],8) for v in p]
def atlas(p):
 l,r=components(p,0),components(p,1)
 cnts=[Counter((a[i],b[j]) for a,b in zip(l,r,strict=True)) for i,j in product((0,1),repeat=2)]
 assert all(len(c)==64 and set(c.values())=={len(p)//64} for c in cnts)
 candidates=Counter(k for p_ in p for k in p_)
 assert len(candidates)==64 and set(candidates.values())=={len(p)//32}
 return dict(distinct_pairs=len(edges(p)),component_tables=[sorted(c.values()) for c in cnts])
def write(n,obj): (d/n).write_bytes((json.dumps(obj,sort_keys=True)+'\n').encode())
def line(p,y):
 obj=dict(format_version=2,loss_mode='assistant_only',
          messages=[dict(role='user',content=p),dict(role='assistant',content=repr(y))])
 return json.dumps(obj,sort_keys=True)+'\n'
def prompt(p,k,h):return f'Choices: {p!r}\nHint: {h}\nTag: {k}'
rows=[]
for a,b in train:
 pair=[ring[a],ring[b]]
 for key in keyset:
  for hint in 'LR':
   rows.extend([line(prompt(pair,key,hint),pair[int(key not in left)])]*2)
assert len(rows)==4096
random.Random(2026120819).shuffle(rows)
(d/'balanced-train.jsonl').write_bytes(''.join(rows).encode())

# All left labels in both untouched mappings. Score the four key pairs
# under two hints; combine both worlds only after reporting each panel.
for slot,(_,_,ps) in enumerate(made[2:]):
 items,quads=[],[]
 for i,(a,b) in enumerate(ps):
  p=[ring[a],ring[b]]
  for k0,k1 in keys:
   group=[]
   for k,y in ((k0,p[0]),(k1,p[1])):
    for hint in 'LR':
     ident=f'{i}-{k}-{hint}'
     group.append(ident)
     items.append(dict(id=ident,category=k,kind='text',prompt=prompt(p,k,hint)+'\nResult:',accepted=[repr(y)]))
   quads.append(group)
 write(f'panel-{slot}.json',dict(schema_version=1,split='final',name=f'stable-key-balanced-{slot}',max_new_tokens=12,items=items))
 write(f'quads-{slot}.json',quads)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
audit=dict(schema_version=1,field='GF(8), polynomial x^3 + x + 1',output_permutations=[(x,y) for x,y,_ in made],
           train=atlas(train),held_out=atlas(test),sha256={p.name:sha(p) for p in sorted(d.glob('*')) if p.name.endswith(('.json','.jsonl')) and p.name!='design-audit.json'})
write('design-audit.json',audit)
PY
cmp "$D/design-audit.json" ../lookup-stable-key/balanced-design.json
~~~

Use the same stable configuration from the prior replay for each seed.
Derive just the new train/cache/run paths and prepare natively. Score
the balanced run and the retained structured stable run on
`$D/panel-0.json` for each listed checkpoint using the prior exact scorer
command. Keep the structured validation file unchanged.

~~~sh
for seed in 281 283; do
  klab config derive "$STRUCTURED/$seed-stable.yaml" \
    --set "dataset.train_path=\"$D/balanced-train.jsonl\"" \
    --set "dataset.cache_dir=\"$D/prepared\"" --set "logging.root_dir=\"$D/runs\"" \
    --output "$D/$seed.yaml"
  klab data prepare "$D/$seed.yaml"
  klab train "$D/$seed.yaml" --require-prepared --run-id "balanced-key-$seed" --runtime-profile "$PROFILE"
done
~~~
