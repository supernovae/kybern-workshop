import collections, hashlib, json
from pathlib import Path
import numpy as np

def take(arm):
    p = Path("work")/arm
    data, = (p/"data").glob("*/train.npy")
    rows = [json.loads(line)["messages"] for line in (p/"chat/train.jsonl").read_text().splitlines()]
    return rows, np.load(data), np.load(data.with_name("train_supervision.npy"))

left,x,u=take("repetition")
right,y,v=take("coverage")
assert len(left)==len(right)==96 and x.shape==y.shape and u.shape==v.shape
assert np.array_equal(u,v)
assert np.array_equal(x[u.astype(bool)],y[v.astype(bool)])
changed = 0
for a,b in zip(left,right):
    assert a[1:]==b[1:]
    p,q=(json.loads(t[0]["content"]) for t in (a,b))
    changed += p.pop("question") != q.pop("question")
    assert p==q
assert changed==48
a,b=(Path("work")/arm/"chat/validation.jsonl" for arm in ("repetition","coverage"))
assert a.read_bytes()==b.read_bytes()
print(json.dumps({
    "rendered_rows":len(left), "changed_questions":changed, "supervision_mask_identical":True,
    "supervised_tokens_identical":True, "packed_array_shape":list(x.shape),
    "validation_sha256":hashlib.sha256(a.read_bytes()).hexdigest(),
    "eligible_labels":dict(collections.Counter(r[1]["content"] for r in left)),
}, indent=2))
