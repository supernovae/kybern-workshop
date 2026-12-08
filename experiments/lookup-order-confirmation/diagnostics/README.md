# When the model's actual answer is a candidate

This **exploratory, outcome-conditioned** diagnostic does not change the
frozen primary gate. At 4,096 updates, start 101 × order 127 ranked both
correct answers first on 57/64 novel pairs among four visible values plus
two prespecified familiar foils, but freely emitted both correctly on
0/64 pairs.

The prespecified foil set rarely contained the value the model actually
emitted. To test whether the correct value beat that competitor, select
the novel items the model got wrong with a valid label of the form
`'a_m'` and compare two candidates: the oracle value versus the model's
actual wrong first line. Each item uses the same prompt and the native
sum of conditional log probabilities over just the answer tokens (no
EOS). These are per-item scores on a selected failure subset, not
general-population accuracy.

| Start × order | Incorrect novel items | Valid-label misses tested | Actual wrong answer outranked the oracle | Oracle outranked actual |
| --- | ---: | ---: | ---: | ---: |
| 101 × 113 | 100 | 100 | 99 | 1 |
| 101 × 127 | 118 | 116 | 116 | 0 |

The high restricted rank is real for those candidate sets, but does not
establish answer selection against competitors the model actually uses.
For these selected failures, replacing greedy decoding with a wider
search for the highest-probability answer tokens is not by itself a
sufficient explanation or fix. This does not prove that every error is
a memorization mechanism. [Native ranking summaries](actual-foil-summary.json).

~~~sh
for cell in 101-113 101-127; do
  for cp in "$PWD"/work/runs/"confirm-$cell"/checkpoints/step_00004096_gen_*; do
    klab eval "confirm-$cell" --runs-dir "$PWD/work/runs" --checkpoint "$cp" \
      --backend cpu --ranking "diagnostics/$cell-actual-foil.ranking.json"
  done
done
~~~
