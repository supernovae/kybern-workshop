# Can an early probe choose a better training order?

After the [halfway switch](MIDPOINT-RESULT.md), run a small prospective
screen before attempting a large seed population or modifying
the optimizer. Can an early, task-specific measurement identify
which order to keep before committing most of the budget?

## Frozen comparison

- Use previously untested initialization seeds 211, 223, 227 and 229.
  Each crosses the same existing flat-rate reference and reordered
  streams on one ROCm node. Train via native Model Lab. Match
  start weights, optimizer, warmup, batch membership, all 4,096
  audited updates, and 786,432 supervised targets; retain the
  same checkpoint cadence. A start is one paired observation.
- At update 1,024 (196,608 targets), measure the median over
  calibration pairs of the worse of their two answer margins.
  A margin is the native mean answer-token log probability of
  the correct answer minus that of the best wrong value from a
  fixed 64-label candidate set
  (the eight-by-eight label grammar). All candidates are the same
  for both conditions and chosen independently of output. This
  is a choice signal, not calibrated confidence or proof of
  free generation. Larger predicts the better order.
- Use the same fixed calibration panel to measure strict exact
  novel-pair scores as a simpler task-specific baseline; do not
  use the final panel early. Compare also with lower native
  validation loss, lower mean preclip gradient norm over the
  preceding 512 updates, lower L2 weight displacement from
  update 512 to 1,024, and both fixed-order rules. Exposure
  ties by design. Exact predictor ties use reference.
- Score the distinct, frozen final exact-answer panel at 4,096.
  Qualify both arms of a start at 54/64 familiar pairs. Only
  `|novel difference| >= 7` is informative about which order
  wins. Report all starts and exact effects, including ties,
  failed familiar controls and reversals. On the informative
  starts, compute novel pairs lost by the predicted choice
  versus the better endpoint (total regret). At least three
  informative starts and strictly lower regret than every
  simpler rule are required to justify a larger confirmation
  or the engineering cost of an update-alignment detector.
  No tuning the margin, checkpoint or threshold after scoring.
- The 64 strict calibration pairs are balanced between assignment
  and indexing, use the same label grammar, and exclude exact
  training, validation and frozen evaluation prompts. Also hold
  out the four-value **sets** used in the final novel panel,
  so a permutation of the same values cannot join the two panels.
  The published declaration and SHA-256 fix the calibration panel;
  check early receipts before opening endpoint scores.

The original four-start crossover gate remains a separate, failed
test. This screen is about whether a cheap test can guide one
decision. It cannot estimate an architecture- or backend-wide effect.


## Prepared calibration declaration

[Calibration prompts and oracle answers](assets/early-choice/answers.json),
[exact pairs](assets/early-choice/pairs.json) and
[input fingerprints and overlap audit](assets/early-choice/contract.json)
were committed before any new starts. Keep the candidate set fixed.
Native ranking accepts up to 16 choices per item, so score five
chunks for each calibration prompt. Include the correct label in
each chunk and partition the other 63 labels into chunks of up to
15, in ascending first-then-last-letter order. Check the repeated
correct score agrees, then combine the 64 scores before taking
the strongest foil and the minimum of the two member margins.

[Completed prospective screen and measured costs](EARLY-CHOICE-RESULT.md).
