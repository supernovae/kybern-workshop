# Lookup batch grouping

Do related examples teach the lookup rule differently when they arrive
in one optimizer update versus being spread over the same eight-update
window? [Lookup order confirmation](../lookup-order-confirmation/README.md)
showed a real path effect at fixed batch membership, but its predictors
didn't transfer. This study changes batch membership intentionally. It
does not claim to explain that earlier intact-batch effect.

A group is one eight-example generator block sharing a query, variable
names, and target-label offset. The grouped stream puts each block in
one batch. The interleaved stream puts its eight members in eight
different batches. The same training rows appear in each eight-update
window, with the same target-token histogram, query/namespace/answer
strata and nonpadding input-token count in each optimizer update.
The exact input-token histograms differ in the manipulated updates;
this tests the **batching recipe**, not the isolated effect of a
co-membership statistic or a change in unique information.

At the same weights, the sum of window gradients for an equally
weighted token-level loss is the same in exact arithmetic when no
batch-coupled operators are present. Actual AdamW sees one gradient
at a time and changes moments and weights after each update. The
intervention changes the distribution of per-update gradients without
changing what the model observes over the window. That makes gradient
interference or reinforcement plausible, not established.

## Frozen pilot

- On one ROCm device, match weights within starts 79 and 103 (earlier
  lookup anchors) and 257 (new). Use native Model Lab at the pinned
  revision, 32 rows and 192 supervised targets per update. Confirm
  the first 64 updates are identical; manipulate 65–1,872 only. Updates
  1,873–4,096, including all of epoch two, are identical. The rate
  after warmup is 0.001, and optimizer, data, model and 786,432
  supervised targets stay fixed.
- Both incoming streams are fingerprinted before training. Verify the
  native packing and actual applied batches, rather than trusting
  file order. [Expected hashes and matching audit](input-contract.json).
- Score both members of each exact pair at 512, 1,024, 2,048, 3,072
  and 4,096 updates on the same original 64 familiar and 64 novel
  pairs. Novel gain at 4,096 is primary. Also score the existing
  secondary exact panel at 4,096; it uses separate novel value
  sets, but the runs themselves are not independent between panels.
- To advance the grouped recipe, both arms must pass 54/64 familiar
  at 4,096 in every start on both panels. Require novel gains of at
  least 7/64 in at least two of three starts on **each** panel,
  including the new start, and no loss of 7/64 or more in either
  panel. Report time/targets to at least 48/64 novel with familiar
  qualified, confirmed by the next scored checkpoint when available,
  separately from the advancement decision. Report failures and
  censored trajectories without endpoint replacement.
- Qualifying gains justify a new assessment on fresh starts and
  batch construction, not automatic adoption. Mixed or null results
  close this grouping recipe. Do not change the grouping strength,
  optimizer, checkpoint rule or model size to rescue it. The prior
  closed wording, tag, capacity, and modular-addition studies stay closed.

[Reproduce the data, run, and scoring](REPRODUCE.md).

[Verified results and decision](RESULT.md).
