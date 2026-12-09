# A perfect score on conflicts did not transfer to agreement

[Study](README.md) · [Native replay](REPRODUCE.md)

This is a post-hoc examination of saved ordinary runs. No model was
trained, no qualification changed, and no confirmation item was opened.

## Read the saved conflict outputs by verdict order

| Start / update | Complete `pass/fail` worlds /34 | Complete `fail/pass` worlds /30 | Exact items /256 | Opposite visible verdict | Other text |
| --- | ---: | ---: | ---: | ---: | ---: |
| 853 / 200 | 0 | 0 | 128 | 128 | 0 |
| 853 / 208 | 32 | 0 | 192 | 64 | 0 |
| 853 / 216 | 34 | 30 | 256 | 0 | 0 |
| 857 / 224 | 0 | 4 | 146 | 110 | 0 |
| 857 / 256 | 0 | 30 | 132 | 68 | 56 |

At update 200, start 853 said `pass` on all 256 items. At update 208,
32 of the 34 `pass/fail` worlds worked and none in the reverse order
did. Start 857's final checkpoint had more complete worlds than at
224 even though its overall item score fell. It said `fail` to every
left query. On 28 of the 34 `pass/fail` worlds, it said `ss` to both
right-query tag variants, so those worlds got every item wrong. The
other six `pass/fail` worlds got two items right. All 30 opposite-order
worlds got all four right. The tag changed zero of the 128 matched
predictions at this endpoint. Neither trajectory is summarized well by
the mean item score.

## Change one visible verdict

All original worlds have two opposite verdicts. In that setting,
a system can read either one verdict and use the pointer to decide
whether to invert it. The conflict panel cannot distinguish that rule
from copying the indicated receipt. For instance, holding the left
verdict fixed while changing the right verdict to agree must change
the answer to a right query; a left-only rule cannot account for that.

Starting with each of the 256 development items, make two edits:
replace the selected verdict with the unselected one, or replace
the unselected verdict with the selected one. In the first case the
right answer changes; in the second it stays the same. This produces
512 development items covering both agreement verdicts, both pointers
and both tags. Every edited item had the same native prompt token count
as its source item. Receipt IDs, pointer, tag and line order were preserved.

| Frozen start / update | Original conflicts correct /256 | Selected-field edits correct /256 | Unselected-field edits correct /256 |
| --- | ---: | ---: | ---: |
| 853 / 208 | 192 | 0 | 0 |
| 853 / 216 | 256 | 0 | 0 |
| 857 / 256 | 132 | 0 | 0 |

All 1,536 edited outputs were the **opposite** of the common visible
verdict, with no out-of-list answers. This demonstrates a systematic
failure on the agreement edits, not how the network computes its
conflict answers. Agreement was absent from these training streams.
The finding does not contradict the earlier
[mixed agreement/conflict pointer control](../receipt-pointer-shape/README.md)
or establish a general capacity limit. Keep the original treatment
unrun. Before drawing a conclusion about structured vs. conventional
coverage, require a comparison where both baselines pass the two verdict
orders, selected/unselected interventions and agreement at useful
non-ceiling points on untouched development families.

## Reproduce with saved baselines

Finish the baseline reproduction and use its scratch directory `$D`.
Use the same pinned Model Lab and PyTorch runtime. Make only the new
diagnostic panel; the initial panel stays unchanged.

~~~sh
cd "$D"
"$PY" - <<'PY'
import json, re
from pathlib import Path

base=json.loads(Path("development.answers.json").read_text())
rows=[]
for item in base["items"]:
    lines=item["prompt"].splitlines()
    left,right=(re.fullmatch(r"Record: (\S+) (pass|fail) ([AB])",line) for line in lines[:2])
    pointer=re.fullmatch(r"Tag: [AB] ([LR])",lines[3])[1]
    selected="LR".index(pointer)
    verdicts=(left[2],right[2]); assert verdicts[0]!=verdicts[1]
    assert item["accepted"]==[verdicts[selected]]
    for kind,pos in (("selected",selected),("unselected",1-selected)):
        out=lines.copy()
        fields=out[pos].split()
        fields[2]=verdicts[1-pos]
        out[pos]=" ".join(fields)
        rows.append(dict(item,id=f"{item['id']}-{kind}",prompt="\n".join(out),
                         accepted=[verdicts[1-pos]],category=f"{kind}-{pointer}"))
assert len(rows)==512
Path("agreement-dev.answers.json").write_text(
    json.dumps(dict(base,name="answer-changing-coverage-agreement-development",items=rows),
               sort_keys=True,indent=2)+"\n")
PY
sha256sum agreement-dev.answers.json
mkdir -p agreement-error-audit
for entry in '853 208' '853 216' '857 256'; do
  read -r seed step <<< "$entry"
  cell="$D/wording-$seed"
  export KLAB_WORK_DIR="$cell/state"
  stem=$(printf 'step_%08d_gen_' "$step")
  run="mol-answer-wording-$seed-verified"
  set -- "$cell/runs/$run/checkpoints/$stem"*
  test "$#" = 1 && test -d "$1" || exit 1
  klab checkpoint verify "$1" --json > "agreement-error-audit/$seed-$step.verify.json"
  klab eval "$run" --runs-dir "$cell/runs" --checkpoint "$1" --backend cpu \
    --answers "$D/agreement-dev.answers.json" > "agreement-error-audit/$seed-$step.eval.json"
done
"$PY" - <<'PY'
import json
from pathlib import Path
for seed,step in [(853,208),(853,216),(857,256)]:
    base=json.loads(Path(f"wording-{seed}/{step}.eval.json").read_text())
    edit=json.loads(Path(f"agreement-error-audit/{seed}-{step}.eval.json").read_text())
    assert edit["identity"]["checkpoint_sha256"]==base["identity"]["checkpoint_sha256"]
    orig={i["id"]:i for i in base["answers"]["items"]}
    print(seed,step,base["answers"]["overall"]["correct"])
    for kind in ("selected","unselected"):
        rows=[i for i in edit["answers"]["items"] if i["id"].endswith("-"+kind)]
        assert len(rows)==256
        same=sum(i["prompt_tokens"]==orig[i["id"].rsplit("-",1)[0]]["prompt_tokens"] for i in rows)
        opposite=sum(i["normalized_answer"]=={"pass":"fail","fail":"pass"}[i["accepted"][0]] for i in rows)
        print(kind, sum(i["correct"] for i in rows),same,opposite)
PY
~~~

The new panel SHA-256 is
`be3694124a1a2c88408583abbe80b03571728c30710b54bb4e9d43438a0105d4`.
Observed native CPU evaluation SHA-256s for the three rows, respectively:

- `34f044b92ba9279a82b7f6f0c67f1788e79b5f72b684e34e6243870059e9da10`
- `b218a016aa591cde2c065488e9a11e6a22ed93d22321b0b21736748f275ff5d0`
- `ee26171c1f8b97f3227eb899e31fca4ac45274e57e560c59517882708434ba16`

For the conflict-order readout, use the original CPU evaluation at
200, 208, 216, 224 and 256 as applicable. Group by the four items
listed in `development.groups.json`; classify each normalized answer
as exact, equal to the opposite receipt's verdict, or other text.
Split the strict group count by the accepted `L`-query verdict.
