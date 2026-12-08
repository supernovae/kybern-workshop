# Both runs learned the assigned keys within the training layout

The four ROCm runs in [the frozen plan](plan.json) completed at 1,536
updates and 294,912 applied targets each. The same-seed starts had
byte-identical model weights and equal optimizer, random state, cursor
and schedule contents. Model Lab `6b488cbdbc7796ed57d0d386e35608e60de0acbe`
trained in BF16; native CPU exact generation scored the three checkpoints.
An independent recount matched the exact accepted answers and group scores.

| Seed | Assignment | Exact at 512 / 1,024 / 1,536 (of 256) | Strict groups at those checkpoints (of 64) |
| ---: | --- | --- | --- |
| 281 | Stable | 0 / 24 / 0 | 0 / 0 / 0 |
| 281 | Volatile | 64 / 64 / 56 | 0 / 0 / 0 |
| 283 | Stable | 0 / 0 / 0 | 0 / 0 / 0 |
| 283 | Volatile | 48 / 32 / 16 | 0 / 0 / 0 |

The stable arms missed qualification. We score both arms against the
same stable law here; the volatile samples carry no evidence for that
law. Correct items in that arm did not produce complete groups. See the
[checkpoint and score receipts](result.json).

## A single irrelevant character breaks the learned decision

A read-only endpoint check changes the pairs but keeps the key and hint
edits. At each training distance (1 and 5 on the label ring), both
stable models passed 64/64 groups on sampled training prompts.
Validation distance 21 is unseen as an exact pair, yet preserves the
same relation between the two suffix indices modulo four. Both retained
partial transfer (51/64 and 45/64 groups). Distance 27 broke that suffix
relation, and both scored 0/64. Almost every answer they generated
outside the choices combined parts of the two visible labels: 220 of
224 for 281 and all 208 for 283. Every output on the four-distance
diagnostic used the normal stop. The [context receipt](context-result.json)
records each slice.

The one-token [neighbor control](neighbor-result.json) isolates a
shortcut more tightly. Start with each distance-21 prompt. Keep its
correct candidate, key and hint identical. Change only the suffix of
the **unselected** candidate. A same-length sham moves that suffix by
four positions around its eight-symbol ring, preserving its class
modulo four. The contrast moves it by two, breaking the relation.
Both edits are one token, keep the other candidate's prefix fixed,
and use unordered pairs absent from training and validation.

| Seed | Original exact / 256 | Same-class edit / 256 | Class-breaking edit / 256 | Failed the contrast after passing both controls |
| ---: | ---: | ---: | ---: | ---: |
| 281 | 230 | 227 | 0 | 226/226 |
| 283 | 218 | 218 | 0 | 218/218 |

The training corpus made the right suffix equal to the left suffix
plus one modulo four, so there was no reward for ignoring that cue.
These edits establish dependence on the irrelevant neighbor's suffix
in these checkpoints; they do not locate the computation in a layer.
Broadening the reliable-hint fixture to 20 distances already worked,
but the task and data are different, so that is not a controlled
comparison. The next useful contrast removes the suffix dependency
at the **same 128 distinct training pairs and target budget**. Do not
scale or start a rarity comparison from this failed fixture.

## Reproduce the checkpoint diagnosis

The same [native training commands](README.md#native-reproduction)
replay each of the four runs. To regenerate the diagnostic panels,
keep the ring, key pair order, 16 left indices (0, 4, …, 60), and L/R
hint order from the recipe. For the distance panel, loop over
`(1, 5, 21, 27)`, left index, opposite-key pair, key and hint;
use IDs `{hop}-{i}-{key}-{hint}` and category `hop-{hop}`.
Use name `stable-key-context-shift-v1`.

For the neighbor panel, use the distance-21 context and loop over
left index, opposite-key pair, selected side, hint, and suffix
offset `(0, 4, 2)`. Only modify the unselected candidate: keep its
prefix and replace its suffix with the symbol offset by the indicated
number of steps in `mnpqrstw`, wrapping after eight. Categories are
`base`, `sham`, and `contrast`; IDs are
`{i}-{key}-{hint}-{category}`. Use name
`stable-key-neighbor-edit-v1`. Both panels use `split: development`,
`max_new_tokens: 12`, schema version 1, item kind `text`, and the
same sorted-key JSON serialization with a final newline. For both
stable runs, use the endpoint and the following native scorer.
Compare each normalized answer with the unchanged control target.

~~~sh
for seed in 281 283; do
  name="stable-key-$seed-stable"
  set -- "$D/runs/$name/checkpoints/step_00001536_gen_"*
  [ "$#" = 1 ] && [ -d "$1" ] || exit 1
  klab eval "$name" --runs-dir "$D/runs" --checkpoint "$1" --backend cpu \
    --answers "$D/neighbor-edit.json" > "$D/$seed-neighbor.eval.json"
  klab eval "$name" --runs-dir "$D/runs" --checkpoint "$1" --backend cpu \
    --answers "$D/context-diagnostic.json" > "$D/$seed-context.eval.json"
done
~~~
