# Frozen-weight gradient diagnostic

The [grouping comparison](RESULT.md) improved qualified transfer in
two starts, but failed its promotion gate. This follow-up asked a
narrower descriptive question: at identical weights and equal data,
did grouping reduce variability specifically along a held-out lookup
direction? It did not train or update the model.

We used the verified step-zero checkpoints for starts 103 and 257.
The three full eight-update windows start at 65, 961 and 1,801. Native
inputs, targets and masks match each intended optimizer batch, and
both partitions contain the same complete packed rows per window.
Use FP32 native CPU next-token negative log-likelihood, before any
training clipping, optimizer state, or dropout. For each batch, the
quantity projected is the negative gradient of mean loss over its
192 supervised tokens.

The task direction is the unit gradient of teacher-forced
`NLL(visible foil) - NLL(correct)` on the independent
[calibration panel](../lookup-order-confirmation/assets/early-choice/answers.json).
Each foil is the other accepted value from the same swap pair. All
128 correct/foil prompts and masks match per item and each answer span
has six supervised tokens. Each sham swaps the signs for 16 of the
32 pairs in each task, using Python `random.Random` with seeds
2026120831 and 2026120832. Shuffle assignments are pair-level and fixed
before gradient measurement. The same task and sham directions are
used for both partitions of a window.

Compute the mean of the eight raw batch gradients and compare it
with the same window evaluated directly in chunks of 16 rows.
All 12 checks agreed within **7.5 × 10⁻⁸** in relative L2, normalized
by RMS batch-gradient norm (preset tolerance 10⁻⁵). This verifies
the matched-data control, not equality of AdamW updates.

| Start | Task | Sham 1 | Sham 2 |
| ---: | ---: | ---: | ---: |
| 103 | 0.877 | 0.557 | 0.461 |
| 257 | 0.985 | 1.050 | 0.610 |

Entries are the median across the three windows of grouped divided by
interleaved population SD of the signed projection. Smaller than one
means less variation. On both starts at least one sham fell more than
the real task direction. **The diagnostic failed its task-specific
check.** It supports neither a reduction specific to lookup nor an
optimizer explanation for the learning curves. It does not rule out a
change later in training or in the directions AdamW actually uses.
No further norm or projection sweep on these starts. The run took
69.3 seconds elapsed on this CPU host, with no GPU training.

[Coded receipt: all windows, projections, and hashes](projection-result.json).

## Source prevalence check

The original 65,536 training rows were scanned using the published
label grammar. Define an offset as the right character's index minus
the left character's index, modulo eight. The six observed offsets
had 10,704 to 11,168 training answers each. Offsets 6 and 7 had zero
occurrences in both the training prompts and answers; they were the
correct answer for all 128 original novel evaluation items (59 and
69). The familiar slice queried offset 0. The visible novel values
are provided at test time, so the benchmark measures using the rule
with untrained label combinations. It cannot show preservation of
weak evidence already present in the training corpus.
