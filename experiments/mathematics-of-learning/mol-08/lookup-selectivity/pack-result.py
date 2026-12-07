"""Remove runtime machine paths from native reports; preserve score values."""
import hashlib, json, re, sys
from pathlib import Path

raw, out=map(Path,sys.argv[1:])
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def write(p,d): p.write_text(json.dumps(d,sort_keys=True,indent=2)+"\n")
result=json.loads((raw/"summary.json").read_text())
result["source_panel_sha256"]=sha(out/"source-lookup.json")
result["native_eval_seconds"]={p.stem.removeprefix("time-"):float(p.read_text().splitlines()[0].split()[1]) for p in raw.glob("time-*.txt")}
result["oracle"]={"answerable_correct":192,"hidden_rejected":48,"reject_any_marker_answerable_correct":96}
records={}
(out/"scores").mkdir(exist_ok=True)
for test in ("eval","presence-eval"):
    for seed in ("43","47"):
        p=raw/f"{test}-{seed}.json"
        if not p.exists():
            continue
        d=json.loads(p.read_text())
        ident={k:d["identity"][k] for k in ("run_id","checkpoint_sha256","tokenizer_sha256","step")}
        assert ident["step"]==2048 and re.fullmatch("[a-f0-9]{64}",ident["checkpoint_sha256"])
        assert ident["checkpoint_sha256"]==result["seeds"][seed]["identity"]["checkpoint_sha256"]
        record={"identity":ident,"ranking":{k:d["ranking"][k] for k in ("sha256","protocol","items")}}
        dest=out/"scores"/p.name
        # Keep individual scores reviewable without copying absolute paths/config.
        with dest.open("w") as f:
            f.write('{"identity":'+json.dumps(record["identity"],sort_keys=True)+',\n"ranking":{"sha256":'+json.dumps(record["ranking"]["sha256"])+',"protocol":'+json.dumps(record["ranking"]["protocol"])+',"items":[\n')
            f.write(",\n".join(json.dumps(i,sort_keys=True) for i in record["ranking"]["items"]))
            f.write("\n]}}\n")
        records[p.name]={"native_sha256":sha(p),"compact_sha256":sha(dest)}
result["receipts"]=records
write(out/"result.json",result)
