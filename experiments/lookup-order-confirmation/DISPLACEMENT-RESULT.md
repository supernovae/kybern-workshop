# Smaller early weight movement did not predict transfer on a new shuffle

The [frozen confirmation](DISPLACEMENT-PROTOCOL.md) changed the
starting weights and batch chronology, but not batch membership,
learning rate, model, or 786,432 supervised targets per trajectory.
All eight native ROCm runs matched their applied batch and group
rate traces. The early choices for all four starts were sealed before any exact
endpoint scoring. An independent aggregation matched both summaries
byte for byte. Each model was scored on both frozen exact panels.

Values are strict pairs out of 64. An arrow goes from the reference
to the new shuffle. Familiar controls gate interpretation.

| Start | Primary familiar | Primary novel | Secondary familiar | Secondary novel | Lower movement picked |
| ---: | ---: | ---: | ---: | ---: | :--- |
| 233 | 64 → 62 | 61 → 37 (−24) | 64 → 63 | 57 → 46 (−11) | New shuffle |
| 239 | 64 → 64 | 51 → 42 (−9) | 64 → 64 | 53 → 36 (−17) | New shuffle |
| 241 | 64 → 64 | 34 → 64 (+30) | 64 → 63 | 28 → 63 (+35) | Reference |
| 251 | 64 → 64 | 49 → 0 (−49) | 64 → 64 | 50 → 2 (−48) | Reference |

All four starts cleared the familiar and materiality thresholds on
both panels. **Three of the four favored the opposite run from the
low-movement rule**, on both panels. The effect of order itself
repeated and its direction agreed across panels for every start.
These are two evaluations of the same trajectories, not eight
independent starts.

| Prespecified choice | Primary novel pairs lost | Secondary novel pairs lost |
| --- | ---: | ---: |
| Lower checkpoint displacement | 63 | 63 |
| Lower validation loss | 30 | 35 |
| Lower mean preclip gradient norm | 9 | 17 |
| Always reference | 30 | 35 |
| Always new shuffle | 82 | 76 |

The cheaper measurement failed on both panels. This was not an
underdifferentiated screen: both schedules produced clear winners,
but the proxy selected poorly. Lower gradient norm happened to do
best on this new contrast; it had 39 versus zero regret for movement
on the prior screen. Do not promote it after seeing these outcomes,
tune the checkpoint interval or norm, or add an automatic selector.

The entire early aggregation (16 checkpoint weight files, 8 validation
receipts and 4,096 gradient norm observations, plus batch and rate hashes)
took **1.845 s elapsed** on this host using two CPU threads. That is not
the cost of selecting a model: the discarded quarter-run would still
add 1,024 optimizer updates per start to a single fixed 4,096-update
run, before replay overhead. Neither compute savings nor better
DarkMatter training is established.

[Machine-readable evidence and run fingerprints](results/displacement.json).
Exact native replay and the four starts are in
[the frozen protocol](DISPLACEMENT-PROTOCOL.md). The secondary panel
does not reuse the earlier novel value sets. For the early choice,
read the single saved weight shard at each of 512 and 1,024 on CPU,
match tensor names, and evaluate
`sqrt(sum(torch.sum((new[k].double() - old[k].double())**2) for k in old))`.
The applied batch trace, rate, and both exact eval identities are
recorded per trajectory in the receipt.
