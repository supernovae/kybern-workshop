# Reproduce lookup batch grouping

First materialize the pinned inputs using [lookup order
confirmation](../lookup-order-confirmation/REPRODUCE.md). Use its
Model Lab pin and profile, then prepare `work/prepare.log` at that
recipe root. Use a local working directory for generated data; the
study does not distribute training weights.

## Generate grouped and interleaved row orders

Run from the lookup-order-confirmation recipe directory using its
native environment and `PY` as its Python executable.

~~~sh
mkdir -p work/composition-preflight
"$PY" - <<'PY'
from collections import Counter, defaultdict
from pathlib import Path
import hashlib,json,random,re
import numpy as np
from klab.data.packing import TokenBlockDataset,epoch_order

def hd(arr):return hashlib.sha256(np.asarray(arr,dtype="<i8").tobytes()).hexdigest()

n=65536
anchor=epoch_order(n,43,0).tolist()
block_by_row=np.empty(n,dtype=np.int64); block_by_row[anchor]=np.arange(n)//8
blocks=np.asarray(anchor).reshape(-1,8).tolist()
stats={}
epoch_hashes=set()
for seed in (43,83,89,113,127):
 acc=[]
 for k in (0,1):
  order=epoch_order(n,seed,k).tolist()
  m=block_by_row[order].reshape(-1,32)
  hist=[Counter(batch.tolist()) for batch in m]
  digest=hd(order); assert digest not in epoch_hashes
  epoch_hashes.add(digest)
  acc.append({"epoch":k,"permutation_sha256":digest,
     "same_block_pairs":sum(v*(v-1)//2 for h in hist for v in h.values()),
     "whole_blocks_in_one_batch":sum(v==8 for h in hist for v in h.values())})
 stats[str(seed)]=acc
assert hd(epoch_order(n,127,1))==hd(epoch_order(n,128,0))

rows=[]
for line in Path("work/inputs/train.jsonl").read_text().splitlines():
    x=json.loads(line)["messages"]
    user=x[0]["content"].splitlines()
    prefix=user[:-1]
    names=tuple(x[4:].split(" = ",1)[0] for x in prefix)
    query=user[-1][4:]
    m=re.fullmatch("'([a-h])_([mnpqrstw])'",x[1]["content"])
    assert m
    label=(m[1],m[2]); idx="abcdefgh".index(label[0]); off=("mnpqrstw".index(label[1])-idx)%8
    rows.append((names,query,off,idx))
assert len(rows)==n
by=defaultdict(list)
for key,block in enumerate(blocks):
    sig={rows[i][:3] for i in block}; assert len(sig)==1
    assert {rows[i][3] for i in block}==set(range(8))
    if key>=256:by[next(iter(sig))].append(key)
rng=random.Random(2026120804)
lanes=[]; remainder=[]
for s,group in sorted(by.items()):
    rng.shuffle(group)
    m=(len(group)//8)*8
    lanes.extend(group[i:i+8] for i in range(0,m,8)); remainder.extend(group[m:])
rng.shuffle(lanes)
m=(len(lanes)//4)*4
remainder.extend(i for lane in lanes[m:] for i in lane)
rng.shuffle(remainder)
common=anchor[:2048]
grouped=common.copy(); interleaved=common.copy()
for w in range(0,m,4):
    chart=lanes[w:w+4]
    tables=[[{rows[r][3]:r for r in blocks[b]} for b in lane] for lane in chart]
    for k in range(8):
        grouped.extend(r for lane in chart for r in blocks[lane[k]])
        interleaved.extend(lane[j][(j+k)%8] for lane in tables for j in range(8))
prefix=2048; stop=len(grouped)
tail=[r for b in remainder for r in blocks[b]]
grouped.extend(tail); interleaved.extend(tail)
for a in (grouped,interleaved): assert sorted(a)==list(range(n))
assert grouped[:prefix]==interleaved[:prefix] and grouped[stop:]==interleaved[stop:]
prep=Path(Path("work/prepare.log").read_text().splitlines()[-1])
ds=TokenBlockDataset(np.load(prep/"train.npy"),64,supervision=np.load(prep/"train_supervision.npy"))
ys=np.stack([ds.numpy_microblock(i)[1] for i in range(n)])
for j in range(0,n,32):
    a,b=grouped[j:j+32],interleaved[j:j+32]
    assert Counter(rows[i] for i in a)==Counter(rows[i] for i in b),j
    ya,yb=ys[a],ys[b]
    assert (ya!=-100).sum()==(yb!=-100).sum()==192
    assert np.array_equal(np.sort(ya[ya!=-100]),np.sort(yb[yb!=-100])),j
for j in range(prefix,stop,256):
    assert sorted(grouped[j:j+256])==sorted(interleaved[j:j+256]),j
def n_pairs(stream):
    return sum(v*(v-1)//2 for batch in block_by_row[stream].reshape(-1,32) for v in Counter(batch.tolist()).values())
design={"matched_semantics_and_supervised_token_histogram_each_update":True,
        "warmup_fixed_updates":prefix//32,"manipulated_updates":(stop-prefix)//32,
        "matched_unchanged_tail_updates":(n-stop)//32,"rows_matched_per_8_updates":True,
        "grouped_pair_count_manipulated_updates":n_pairs(grouped[prefix:stop]),
        "interleaved_pair_count_manipulated_updates":n_pairs(interleaved[prefix:stop]),
        "grouped_order_sha256":hd(grouped),"interleaved_order_sha256":hd(interleaved),
        "unmodified_second_epoch_sha256":hd(epoch_order(n,43,1))}
assert design["grouped_pair_count_manipulated_updates"]>0 and design["interleaved_pair_count_manipulated_updates"]==0
p=Path("work/composition-preflight")
(p/"summary.json").write_text(json.dumps({"status":"cpu-only","native_trace_audited_orders":stats,
   "adjacent_seed_overlap_witness":"127 epoch 1 = 128 epoch 0","design":design},indent=2)+"\n")
np.savez_compressed(p/"draft-orders.npz",grouped=np.asarray(grouped,dtype="<i8"),interleaved=np.asarray(interleaved,dtype="<i8"))
print(json.dumps({"native_counts":{s:[v["same_block_pairs"] for v in pair] for s,pair in stats.items()},"design":design},indent=2))
PY
~~~

## Materialize and verify what the trainer sees

Prepare a working directory as in the [whole-batch
recipe](../lookup-order-confirmation/CHRONOLOGY-REPRODUCE.md), including
its flat-rate reference YAML and its rate observer. Set `R` to the
absolute lookup-order-confirmation recipe directory and `B` to this
absolute working directory. From `B`, where the local assets, flat YAML
and the tokenizer-fit and validation inputs are already available:

~~~sh
mkdir -p work/co-batch
"$PY" - "$R" "$B" <<'PY'
from collections import Counter
from pathlib import Path
import hashlib, json, numpy as np, sys
from klab.data.packing import TokenBlockDataset, epoch_order

r,b=map(Path,sys.argv[1:])
o=b/"work/co-batch"; p=lambda f:r/"work/composition-preflight"/f
prior=json.loads(p("summary.json").read_bytes())
orig=(r/"work/inputs/train.jsonl").read_bytes().splitlines(keepends=True)
h=lambda v:hashlib.sha256(v).hexdigest()
arrh=lambda v:h(np.asarray(v,dtype="<i8").tobytes())
n=65536
assert len(orig)==n and h(b"".join(orig))=="f688f6142c5496e1c23d89660c083f02ffc1cf17b1ea112c413f9bf79a8d2a0a"
d=np.load(p("draft-orders.npz"),allow_pickle=False)
second=epoch_order(n,43,1).tolist()
assert arrh(second)==prior["design"]["unmodified_second_epoch_sha256"]
ref=epoch_order(n,43,0).tolist()
blocks=np.empty(n,dtype=np.int64);blocks[ref]=np.arange(n)//8
orders={k:d[k].tolist()+second for k in ("grouped","interleaved")}
a,z=orders.values()
assert a[:64*32]==z[:64*32] and a[1872*32:]==z[1872*32:]
assert all(sorted(a[i:i+256])==sorted(z[i:i+256]) for i in range(0,2*n,256))
prep=Path((r/"work/prepare.log").read_text().splitlines()[-1])
ds=TokenBlockDataset(np.load(prep/"train.npy"),64,supervision=np.load(prep/"train_supervision.npy"))
assert len(ds)==n
xx,yy=map(np.stack,zip(*(ds.numpy_microblock(i)[:2] for i in range(n)),strict=True))
runtime=epoch_order(2*n,113,0).tolist()
contract=dict(schema_version=1,starts=[79,103,257],lab_commit="6b488cbdbc7796ed57d0d386e35608e60de0acbe",
              runtime_shuffle_seed=113,batch_size=32,updates=4096,window_updates=8,
              first_differing_update=65,last_differing_update=1872,prior_cpu_design=prior["design"],
              corpus_sha256=h(b"".join(orig)),arms={})
for start in range(0,2*n,32):
    left,right=a[start:start+32],z[start:start+32]
    yt1,yt2=yy[left],yy[right]
    assert np.array_equal(np.sort(yt1[yt1!=-100]),np.sort(yt2[yt2!=-100]))
for arm,order in orders.items():
    assert arrh(order[:n])==prior["design"][arm+"_order_sha256"]
    assert sorted(order[:n])==sorted(order[n:])==list(range(n))
    material=[None]*(2*n)
    for dst,src in enumerate(order): material[runtime[dst]]=orig[src]
    inputs=b"".join(material)
    path=b/f"work/inputs/co-{arm}.jsonl"; path.write_bytes(inputs)
    ledger=[]
    co=0
    for i in range(4096):
        rows=order[32*i:32*(i+1)]
        x=xx[rows].astype("<i8"); y=yy[rows].astype("<i8")
        valid=int((y!=-100).sum())
        assert valid==192
        digest=h(x.tobytes()+y.tobytes()+(x!=0).astype("u1").tobytes())
        ledger.append([i+1,valid,digest])
        if 64<=i<1872:
            co+=sum(m*(m-1)//2 for m in Counter(blocks[rows]).values())
    assert co==prior["design"][arm+"_pair_count_manipulated_updates"]
    audit=("".join(json.dumps(v)+"\n" for v in ledger)).encode()
    (b/f"work/audit/co-{arm}.expected.ndjson").write_bytes(audit)
    contract["arms"][arm]={"ordered_rows_sha256":arrh(order),"materialized_jsonl_sha256":h(inputs),
                           "applied_batch_ledger_sha256":h(audit),"same_generator_block_row_pairs":co}
windows=range(64*32,1872*32,32)
contract["same_input_token_histogram_updates"]=sum(np.array_equal(np.sort(xx[a[s:s+32]].ravel()),np.sort(xx[z[s:s+32]].ravel())) for s in windows)
contract["same_nonpadding_input_tokens_updates"]=sum(np.count_nonzero(xx[a[s:s+32]])==np.count_nonzero(xx[z[s:s+32]]) for s in windows)
(o/"input-contract.json").write_text(json.dumps(contract,indent=2,default=int)+"\n")
PY
~~~

The resulting `work/co-batch/input-contract.json` must match the
[recorded data receipt](input-contract.json). For both arms, derive
the flat reference config with only `dataset.train_path` changed:

~~~sh
for arm in grouped interleaved; do
  klab config derive flat-reference.yaml \
     --set "dataset.train_path=\"work/inputs/co-$arm.jsonl\"" --output "co-$arm.yaml"
  klab data prepare "co-$arm.yaml"
done
~~~

Compare the prepared batch contents to the corresponding
`work/audit/co-*.expected.ndjson` using the native batch audit
in the whole-batch recipe. Then use the same verified same-start
donor for both arms via `--promote` as in the [early-choice
replay](../lookup-order-confirmation/EARLY-CHOICE-RESULT.md#native-replay).
Use the established read-only observer to validate that the batch
hash/step/targets and group rate agree with the frozen expectations;
the `co-` configs have the original flat-rate reference parameters.

For each arm, use the declared checkpoint list and exact answer panel:

~~~sh
klab eval "$CELL" --runs-dir "$RUNS" --checkpoint "$CHECKPOINT" --backend cpu \
    --answers "$R/assets/answers.json" > primary.json
# At 4,096 only:
klab eval "$CELL" --runs-dir "$RUNS" --checkpoint "$CHECKPOINT" --backend cpu \
    --answers "$R/assets/displacement/answers.json" > secondary.json
~~~

Join successful item IDs to the corresponding `pairs.json` and
credit a pair only if both members are exact. Preserve the familiar
and novel denominators separately.
