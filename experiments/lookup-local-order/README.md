# What changes when two optimizer batches swap order?

[Mathematics of Learning](../mathematics-of-learning/README.md) · [Native replay](REPRODUCE.md) · [Protocol](protocol.json)

An intact-batch reorder [changed eventual lookup](../lookup-order-confirmation/CHRONOLOGY-RESULT.md).
Here we ask whether two updates already change preferences and how much
of that change survives if the gradient of each batch is held fixed.

## Control

Use the two B70 start-103 histories (orders 113 and 127) at step 512
of the [hardware bridge](../lookup-order-confirmation/RESULT.md#what-the-controls-show).
These are two different learned states from the same initialization,
not two independent seeds. Promote each checkpoint into three native
runs: A→B, B→A, and an A→B replay on the same device. A and B are the
complete applied batches at updates 513 and 514 of history 113.
The observer checked the exact bytes and reversal at the trainer.
Each child applies 384 targets; both updates use a rate of 0.001.
Starting weights match the respective parent byte for byte. AdamW
starts empty in all six children; we did not import or perturb the
historical moments. The run and its native CPU readout took 118 seconds
locally. Calibration includes 128 examples and 64 exact pairs, separate
from the original untouched test.

## Result

Positive differences favor A→B; margin is the mean correct-minus-foil
log probability per continuation token. Every A→B replay matches the
corresponding endpoint weights and all item margins exactly.

| Parent order | Native mean margin difference | Exact pairs parent → A→B / B→A | Frozen-gradient mean difference | Cosine of frozen and native weight differences |
| --- | ---: | --- | ---: | ---: |
| 113 | +0.00151 | 0 → 0 / 0 of 64 | −0.01694 | 0.927 |
| 127 | +0.01279 | 4 → 1 / 2 of 64 | +0.09430 | 0.902 |

The predeclared mean-margin threshold (0.00001 nats and 10×
replay discrepancy) passed in both histories. Index and binding moved
in opposite directions in history 113. Neither order improved the
exact-pair score over the parent at these early checkpoints. The local
change is reproducible; it does not establish a better training order.

## Separate optimizer arithmetic from the behavioral effect

Recover each batch's post-clipping gradient from its first AdamW
moment, when both branches have the exact same weights and empty
moments. Its implied second moment matches the saved one to within
7×10⁻⁸ relative L2. The CPU AdamW formula reproduces the native first
weight move within 4×10⁻⁷ relative L2 and the native CPU scorer
exactly reproduces the original parent margins. Apply the two gradients
offline in each order without recomputing the second gradient. The
same AdamW arithmetic alone produces order dependence, including
moment history and decoupled weight decay. Score the predicted
weights in memory; neither native checkpoint is modified.

The optimizer-only weight difference aligns well with the measured
one, yet predicts the **opposite** margin direction in history 113
and a much larger effect in 127. This rules out using a high
weight-space cosine as a substitute for the behavioral measurement in
these controls. The contrast bundles second-gradient recomputation
and its clipping; it does not isolate curvature, the old moments,
or a cause of eventual acquisition. No larger order or norm sweep
on these two histories is justified by this readout.

[Native summaries and fingerprints](results/result.json) ·
[Frozen-gradient diagnostic](results/frozen-result.json)
