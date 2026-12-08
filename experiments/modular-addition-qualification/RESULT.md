# Result: learned the labels, not the rule

The true-label run answered **117/117 training queries** at update 512
but did not get both orientations right for **any of the 13 held-out
development groups**, at any observed checkpoint. Its highest ordinary
development score was 1/26. The shuffled-label model still fitted
**116/117 training labels** at update 4,096 and got **1/13** strict
development groups correct. The untrained model got 0/13.

| Updates | Applied targets per arm | True-label seen /117 | True-label strict dev /13 | Shuffled strict dev /13 |
| ---: | ---: | ---: | ---: | ---: |
| 0 | 0 | 0 | 0 | 0 |
| 512 | 65,536 | 117 | 0 | 1 |
| 1,024 | 131,072 | 117 | 0 | 1 |
| 1,536 | 196,608 | 116 | 0 | 3 |
| 2,048 | 262,144 | 117 | 0 | 2 |
| 2,560 | 327,680 | 117 | 0 | 0 |
| 3,072 | 393,216 | 117 | 0 | 0 |
| 3,584 | 458,752 | 117 | 0 | 0 |
| 4,096 | 524,288 | 117 | 0 | 1 |

Both runs completed on one Arc Pro B70 in BF16 (native run IDs
`mod13-oracle-17` and `mod13-shuffle-17`). Observed training end-to-end
times were 37.93 and 37.41 seconds, excluding offline data prep and the
standalone CPU generation scoring. Each full update applied 128
assistant-side targets across 32 cases, including delimiters. All 18
scored generations passed the full checkpoint verifier; initial
weight files matched byte-for-byte. The prepared arrays agreed except
at exactly the 111 changed answer tokens; the masks and token histograms
were identical. [Compact receipts](results/qualification.json) pin the
native scores, checkpoint weights, panels, backend and run times.

**Decision:** this native recipe fails transfer qualification. Leave
confirmation unopened. Do not use these trajectories to estimate a
seed/order effect, to claim absence of a learnable modular regime,
or to draw conclusions about training DarkMatter. Training success on
the shuffled control rules out a general failure to fit these prompts.
The next observation should come from a task already known to yield
strict exact outputs on fresh examples, not from expanding this grid.
