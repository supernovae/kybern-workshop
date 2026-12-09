# An ordinary lookup control on reserved suffix families

The [old shared-prefix diagnostic](../../lookup-stable-key/BINDING-READOUT.md)
has no untouched pairs left in its 224-pair shared-prefix space. Instead
of renaming an existing test and calling it independent, preserve the
one-token suffix interface and design a fresh split before training.
The new alphabet `ijklouvx` fits the same tokenizer and sequence shape.
Reserve four held suffix families and four separate validation
families. The train set includes 128 ordinary worlds, balanced
orientation, every familiar tag, and a balanced one-token hint sham.
The tag sets which side to select; the hint says nothing about the
answer. There are no rare exceptions.

The chosen source construction changes the cross-suffix joint counts,
so this is a new baseline, not a test of one isolated change versus the
historical ROCm setup. The exact source oracle scores 256/256 held
groups; dropping tag or order leaves a 50% item ceiling and 0/256
strict groups. The two held strata each contain 32 worlds and 128
groups. A group requires all eight exact answers: both choice orders,
both tags in the specified opposite-tag pair, and both sham values.
The declared endpoint gate is 232/256 overall, 116/128 in each stratum,
and at least 52/64 per key pair. A second independent start would be
required before calling this ordinary control qualified.

| Update | Assistant targets | Shared-prefix groups | Different-prefix groups | Strict total |
| ---: | ---: | ---: | ---: | ---: |
| 512 | 98,304 | 32/128 | 32/128 | 64/256 |
| 1,024 | 196,608 | 32/128 | 31/128 | 63/256 |
| 1,536 | 294,912 | 68/128 | 66/128 | 134/256 |

Seed 281 learned enough to get **1,797/2,048** individual answers
correct at the endpoint, but missed the strict gate. Whole-world
exactness was 33/64, requiring all four tag-pair groups. Native
checkpoint verification passed at every save. There was one training
run, on one B70 in BF16; eval and the receipt recount ran on CPU.
See [source, pack, checkpoint and native evaluation receipts](ordinary-default-reserved-result.json).

### Where the failures were

All 251 misses retained the correct first component. The four held
families had 123 (`i/j`), 0 (`k/l`), 128 (`o/u`), and 0 (`v/x`)
errors out of 512 items each. In all, 187 completions were off-list
and 64 chose the other visible value; all 64 of the latter were in
the swapped order. Across both strata, 90 groups failed only with
off-list completions and 32 failed with an incorrect visible value.
A correction that fixes only the off-list completions, while leaving
all in-list outputs unchanged, could reach no more than 224/256.
That is below the gate. The bound is not a score for a ranking
method that also changes which visible answer wins.

**Decision:** No rare-exception training or scale-up. Keep the
family and order slices as separate failure measurements; average
accuracy would have obscured both. A constrained-rank comparison
could diagnose the retained endpoint, but it cannot retroactively
qualify free generation.

## Reproduction

Use the locally verified XPU profile, Model Lab commit
`6b488cbdbc7796ed57d0d386e35608e60de0acbe`, and the tokenizer from
the [lookup recipe](../../lookup-order-confirmation/REPRODUCE.md).
Set `TOKENIZER` to the tokenizer file and `D` to an empty scratch
directory, with the prerequisites on the pinned environment. Rebuild
the sources using the recipe below and verify the emitted digests
against the compact receipt before training.

~~~sh
cat > "$D/design.py" <<'PY'
from collections import Counter,defaultdict
from itertools import combinations,product
from pathlib import Path
from hashlib import sha256
import json,random,sys
from tokenizers import Tokenizer

tokpath,work=map(Path,sys.argv[1:])
tok=Tokenizer.from_file(str(tokpath))
prefix='abcdefgh'
old='mnpqrstw'
alphabet=''.join(c for c in 'abcdefghijklmnopqrstuvwxyz' if c not in prefix+old)[:8]
assert alphabet=='ijklouvx'
vocab=[f'{a}_{b}' for a,b in product(prefix,alphabet)]
keys=[('A','F'),('G','B'),('C','D'),('E','I')]
left={x for x,_ in keys}
tags=sorted(x for p in keys for x in p)
def e(a,b):return tuple(sorted((a,b)))
def label(p,s):return vocab[8*p+s]
def sh(p):return sha256(p.read_bytes()).hexdigest()
def serial(x):return json.dumps(x,sort_keys=True)+'\n'
def write(p,x):(work/p).write_text(serial(x))
rng=random.Random(202612080718)
held_fams={e(j,j^1) for j in range(8)}
valid_fams={e(j,j^2) for j in range(8)}
assert not held_fams&valid_fams
allowed=lambda i,j:e(i,j) not in held_fams|valid_fams
def cycle():
    def extend(picks,rest):
        if not rest:return picks if allowed(picks[-1],picks[0]) else None
        for j in rng.sample(rest,len(rest)):
            if allowed(picks[-1],j):
                x=extend([*picks,j],[x for x in rest if x!=j])
                if x is not None:return x
        return None
    p=extend([0],list(range(1,8)))
    assert p is not None
    return dict(zip(p,p[1:]+p[:1],strict=True))
def mapping():
    for _ in range(10_000):
        p=rng.sample(range(8),8)
        if all(allowed(i,j) for i,j in enumerate(p)):return dict(enumerate(p))
    raise ValueError('no allowed permutation found')
for _ in range(1000):
    # Familiar same-/different-prefix structure; reserve suffix families exactly.
    a,b=([cycle() for _ in range(8)],[mapping() for _ in range(8)])
    train=[(label(p,s),label(p,a[p][s])) for p,s in product(range(8),repeat=2)]+[
       (label(p,s),label((p+1)%8,b[p][s])) for p,s in product(range(8),repeat=2)]
    signatures=Counter(e(alphabet.index(u[-1]),alphabet.index(v[-1])) for u,v in train)
    if {i for i in combinations(range(8),2) if i not in held_fams|valid_fams}<=signatures.keys():
        break
else:
    raise ValueError('incomplete train family support')
valid=[(label(p,s),label((p+3)%8,s^2)) for p,s in product(range(8),repeat=2)]
held={
 'shared-prefix':[(label(p,s),label(p,s^1)) for p in range(8) for s in range(0,8,2)],
 'different-prefix':[(label(p,s),label(p^1,s^1)) for p in range(0,8,2) for s in range(8)]}
splits=(train,valid,*held.values())
pairsets=[set(e(*p) for p in x) for x in splits]
assert all(len(x)==len(y) for x,y in zip(pairsets,splits,strict=True))
assert not any(a&b for a,b in combinations(pairsets,2))
assert Counter(a for a,_ in train)==Counter({x:2 for x in vocab})
assert Counter(b for _,b in train)==Counter({x:2 for x in vocab})
assert all(Counter(x for p in v for x in p)==Counter(vocab) for v in held.values())
families=lambda s:{e(alphabet.index(a[-1]),alphabet.index(b[-1])) for a,b in s}
assert families(held['shared-prefix'])==families(held['different-prefix'])==held_fams
assert not families(train)&families(valid) and not families(train)&held_fams
assert families(valid)==valid_fams
def render(p,h,t):return f'Choices: {list(p)!r}\nHint: {h}\nTag: {t}'
def target(p,t):return repr(p[int(t not in left)])
def enc(s):return tok.encode(s,add_special_tokens=False).ids
def tests(p,h,t):
    view=render(p,h,t)+'\nResult:'
    answer=' '+target(p,t)
    x,y=enc(view),enc(answer)
    assert len(y)==5 and enc(view+answer)==x+y and len(x)==31
    assert len(enc(render(p,'L',t)+'\nResult:'))==len(enc(render(p,'R',t)+'\nResult:'))==31
    sham=enc(render(p,'R' if h=='L' else 'L',t)+'\nResult:')
    assert sum(a!=b for a,b in zip(x,sham,strict=True))==1
    return tuple(x),tuple(y)
def orderiter(w):
    for o,p in enumerate((w,w[::-1])):
        for h in 'LR':
            for k in tags:
                yield o,p,h,k
for n,ps in [('train',train),('validation',valid)]:
    count=Counter()
    out=[]
    for w in ps:
        for o,p,h,k in orderiter(w):
            bits=tests(p,h,k)
            count[(k,h,bits[1])]+=1
            out.append(dict(format_version=2,loss_mode='assistant_only',messages=[dict(role='user',content=render(p,h,k)),dict(role='assistant',content=target(p,k))]))
    assert len(out)==len(ps)*32 and set(count.values())=={len(ps)//32}
    rng2=random.Random(2026120819);rng2.shuffle(out)
    (work/f'{n}.jsonl').write_text(''.join(map(serial,out)))
groups={}
for n,ps in held.items():
    out=[];groups[n]=[]
    omit=defaultdict(Counter)
    bagn=defaultdict(Counter)
    for i,w in enumerate(ps):
        for j,(a,b) in enumerate(keys):
            ids=[]
            for o,p,h,k in orderiter(w):
                if k not in (a,b):continue
                q=render(p,h,k)+'\nResult:'
                test=tests(p,h,k)
                expect=target(p,k)
                ident=f'{n}:{i}:{j}:{o}:{h}:{k}'
                assert expect in [repr(v) for v in w]
                ids.append(ident)
                omit[(i,j,o,h)][test[1]]+=1
                bagn[(i,j,k,h)][test[1]]+=1
                out.append(dict(id=ident,category=n,kind='text',prompt=q,accepted=[expect]))
            assert len(ids)==8
            groups[n].append(dict(world=i,key_pair=j,ids=ids))
    assert len({tuple(enc(r['prompt'])) for r in out})==len(out)==1024
    assert len(groups[n])==128
    assert all(sorted(x.values())==[1,1] for x in omit.values()) # no-tag ceiling
    assert all(sorted(x.values())==[1,1] for x in bagn.values()) # order-insensitive ceiling
    write(n+'.json',dict(schema_version=1,split='development',name='reserved-suffix-family-'+n+'-v1',max_new_tokens=12,items=out))
write('groups.json',groups)
write('source-audit.json',dict(schema_version=1,seed=281,labels=64,
    original_cross_suffix_full_balance_preserved=False,
    original_pairing_preserved=False,
    source_only_before_any_model_reads=True,
    fresh_suffix_alphabet=alphabet,tokenizer_sha256=sh(tokpath),
    training_rows=4096,validation_rows=2048,train_worlds=128,validation_worlds=64,
    holdout_worlds_per_stratum=32,held_fams=[list(x) for x in sorted(held_fams)],
    validation_fams=[list(x) for x in sorted(valid_fams)],
    train_families=[dict(suffix_indices=p,count=n) for p,n in sorted(signatures.items())],
    held_no_tag_or_order_accuracy_ceiling=.5,held_no_tag_or_order_strict_ceiling=0,
    held_exact_oracle_accuracy=1.,held_exact_oracle_strict_groups=256,
    train_sham_each_one_token=True,eval_sham_each_one_token=True,prefix_tokens=31,lexical_answer_tokens=5,
    planned_steps=[0,512,1024,1536],planned_supervised_targets=294912,gate=dict(total_min=232,min_per_tag_pair=52,min_per_stratum=116),
    sha256={x.name:sh(x) for x in sorted(work.glob('*')) if x.suffix in ('.json','.jsonl','.py','.md')}))
print('PASS source-only: 32 shared + 32 distinct prefix, 4 held unseen suffix families, token parity and split oracle checks; archive baseline comparability not claimed')
PY
"$PY" "$D/design.py" "$TOKENIZER" "$D"
~~~

Start from `experiments/lookup-order-confirmation/run.yaml` with
relative tokenizer-origin references resolved to the original recipe
inputs. Set target backend XPU, BF16 and device index 0, seed 281,
`training.max_steps=1536`, `optimizer.floor=0.001` (peak also 0.001,
warmup 16). Set train and validation paths to the generated files,
document caps to 4,096 and 2,048, and token caps to 262,145 and 131,073
respectively. Bind a dedicated prepared-data and run-store directory.
The native pack uses 64-token isolated rows, batch 32, accumulation
1, and six assistant targets per row. Keep the base checkpoint
cadence and all other base model/optimizer values. With Model Lab
from the pinned environment:

~~~sh
RUN=ordinary-default-reserved-281-b70
klab data prepare "$D/default-b70.yaml"
klab train "$D/default-b70.yaml" --require-prepared --run-id "$RUN" \
  --runtime-profile "$VERIFIED_B70_PROFILE"
for step in 00000000 00000512 00001024 00001536; do
  set -- "$D/runs/$RUN"/checkpoints/step_"${step}"_gen_*
  [ "$#" = 1 ] && [ -d "$1" ] || exit 1
  klab checkpoint verify "$1" --json > "$D/checkpoint-$step.json" || exit 1
  [ "$step" = 00000000 ] && continue
  for panel in shared-prefix different-prefix; do
    klab eval "$RUN" --runs-dir "$D/runs" --checkpoint "$1" --backend cpu \
      --answers "$D/$panel.json" > "$D/$step-$panel.eval.json" || exit 1
  done
done
~~~

Group `answers.items` by the declared IDs in `groups.json`. Tally
a group only when every ID is correct and a world only when all
four groups pass. Match the checkpoint/tokenizer hashes before
interpreting differences, and treat platform-specific receipt bytes
separately from generated source hashes.

## Frozen two-choice follow-up

The native ranking check used the same update-1,536 checkpoint, prompts,
answers and groups. It scored the two exact visible strings by mean
token log-probability on CPU. Any tie would fail the strict group; none
occurred. This is a second readout of the same held panel, not an
independent confirmation or a test of unrestricted generation.

| Held stratum | Correct items | All eight answers right | All four groups right |
| --- | ---: | ---: | ---: |
| Shared first component | 960/1,024 | 96/128 | 24/32 worlds |
| Different first components | 1,024/1,024 | 128/128 | 32/32 worlds |
| Total | 1,984/2,048 | 224/256 | 56/64 worlds |

All 187 out-of-list generations become correct when ranked. All 1,797
original hits remain correct, and all 64 wrong visible answers still
rank the wrong value first. The 64 residual misses are all in the
swapped display order of the shared-prefix `o/u` family. In that family,
original vs. swapped scores are 128/128 vs. 64/128 items and 32/32 vs.
0/32 four-item half-groups. The other held suffix families (`i/j`,
`k/l`, `v/x`) and the different-prefix `o/u` slice are perfect in
both display orders. Each key pair gives 56/64 strict groups. See the
[compact ranking receipt](ordinary-default-ranking-result.json) for
the full breakdown, including world counts by family and order.

**Decision:** Close the output-constraint rescue for this checkpoint
and this protocol. Ranking reaches 224/256 against 232/256, and its
shared-prefix 96/128 misses 116/128. Free generation remains at
134/256. No rare-exception escalation, architecture change or further
panel tuning follows from this run. These are errors in ranking the
visible whole answers; the diagnostic does not localize the cause
inside the network.

### Replay the ranked readout

Use the same local `D` and verified endpoint as above, a CPU-capable
interpreter at the same Lab commit, and `klab` from that environment.
Run `klab checkpoint verify "$CHECKPOINT" --json` before scoring and
check both evaluation receipts match the checkpoint digest in the
compact ranking receipt. Set `CHECKPOINT` to the verified local
update-1,536 checkpoint directory.

~~~sh
python - "$D" <<'PY'
import ast, json, sys
from pathlib import Path

root = Path(sys.argv[1])
for mode in ('shared-prefix', 'different-prefix'):
    items = []
    for row in json.loads((root / f'{mode}.json').read_text())['items']:
        prompt = row['prompt']
        values = ast.literal_eval(prompt.splitlines()[0].removeprefix('Choices: '))
        candidates = [repr(value) for value in values]
        assert len(candidates) == len(set(candidates)) == 2
        assert len(row['accepted']) == 1 and row['accepted'][0] in candidates
        assert prompt.endswith('\nResult:')
        items.append(dict(id=row['id'], category=row['category'], prefix=prompt,
                          candidates=candidates, answer=row['accepted'][0]))
    assert len(items) == len({item['id'] for item in items}) == 1024
    panel = dict(schema_version=1, name=f'ordinary-default-reserved-{mode}-ranking',
                 items=items)
    (root / f'{mode}.ranking.json').write_text(json.dumps(panel, sort_keys=True) + '\n')
PY
for mode in shared-prefix different-prefix; do
  klab eval ordinary-default-reserved-281-b70 --runs-dir "$D/runs" \
    --checkpoint "$CHECKPOINT" --backend cpu --ranking "$D/$mode.ranking.json" \
    > "$D/$mode.rank-output.json"
done
~~~

Join the native `ranking.items` to the unchanged `groups.json` by ID.
Credit of exactly 1 is a correct item. Require all eight items for
a strict group and all four groups for a correct world. For separate
display-order diagnostics, use the fourth colon-delimited ID field
and require the four items of that order per group. The both-order
result remains the one compared to the original numerical bar.
