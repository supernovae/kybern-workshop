# Does ordinary exposure qualify two-hop lookup?

[Initial qualification](README.md) · [Native replay](REPRODUCE.md) · [Program status](../mathematics-of-learning/STATUS.md)

**Question:** Did too little practice prevent the related canary from
learning in the ordinary mixture, even though the model could emit many
correct answers? Test 1% vs. 8% ordinary two-hop targets on the same
1,197,440-parameter core, with no informative cues. The 8% setting was
chosen before training as a single substantial exposure contrast, not as
an optimum.

## What changed

Replace 4,480 of 64,000 background A rows with seven additional copies of
each of the 640 existing R rows. Swap 35 instances per answer in each
1,000-row block, using spread-out positions and the fixed seed in
[density.py](density.py). This adds **no distinct R examples**. Related
targets rise from 1,920 to 15,360; total targets remain 192,000, and all
1,920 independent-copy targets stay in the exact same rows. The remaining
rows, complete sequence of supervised output IDs and packed validation
are byte-identical. The [pack audit](density-packed.json) reproduced
byte-for-byte in a second scratch directory. The two step-zero weight
files share SHA-256
`9d5689fa6f1142cd5e85d5be622c6ed4688ca075a048772e85bfecb77041b8e2`.
Model, optimizer schedule and development cases are unchanged. This is a
mixture-exposure contrast, not a way of varying repetition independently
of the background rows it replaces or of the batches they change.

## Matched seed 619

| Update | 1% R groups /120 | 8% R groups /120 | 1% I groups /30 | 8% I groups /30 |
| ---: | ---: | ---: | ---: | ---: |
| 0 | 0 | 0 | 0 | 0 |
| 32 | 0 | 0 | 28 | 30 |
| 64 | 0 | 0 | 30 | 30 |
| 128 | 15 | 0 | 30 | 30 |
| 256 | 6 | 5 | 0 | 27 |
| 512 | 0 | 93 | 30 | 19 |
| 768 | 0 | 120 | 30 | 30 |
| 1024 | 42 | 120 | 30 | 30 |
| 1536 | 71 | 120 | 30 | 30 |
| 1952 | 4 | 120 | 30 | 30 |
| 1984 | 24 | 120 | 30 | 30 |
| 2000 | 23 | 120 | 30 | 30 |

At 8%, two-hop lookup passed from the first scored save at or above
update 768 and stayed at 120/120 through cutoff; the unchanged 1% arm
peaked at 71/120 and closed at 23/120. The base plus answer-changing
first-hop query-flip pair at cutoff rose from **24/120 to 120/120**.
This is not just more individual correct answers: all six declared
intervention slots were exact at 768 and thereafter in the denser run.

Independent copy did not qualify as an acquisition-rate assay. It was
already 30/30 at the first nonzero 8% save, dipped to 19/30 at 512, and
returned to 30/30. An early ceiling or a later recovery is not a measured
initial acquisition interval. Training took 56 seconds including startup
on one B70, plus 16 seconds for verified CPU scoring. The first crossing
is interval-censored, and 1% never passed. Do not compute a speedup as if
both first crossings were observed.

[Native 8% readout](density-r08-seed619.json) · [Native 1% readout](result.json).
No confirmation evaluation and no cue training. Repeating the same
examples can help a small model acquire this rule on new pairs, but this
single matched seed does not separate the effects of order, dose and
reduced competing A exposure or establish a general learning law.

## Reproduce

Rebuild the source, tokenizer and stock Model Lab from
[the original recipe](REPRODUCE.md). Set `BASELINE` to the resulting
scratch directory with the prepared data and the documented scripts.
Keep `CPU_PY`, `XPU_PY` and `PROFILE` as specified there. Use a new
empty scratch directory:
 
```bash
export BASELINE CPU_PY XPU_PY PROFILE
bash /path/to/kybern-workshop/experiments/sparse-canary-qualification/replay-density.sh
```

Pass `prepare` to run only the CPU array check without training.
`packed.json` from that command is the native packed-data receipt.
