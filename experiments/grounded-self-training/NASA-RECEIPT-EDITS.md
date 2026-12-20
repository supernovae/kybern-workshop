# Frozen NASA receipt-edit diagnostic

For runnable study helpers, start from [the pinned replay worktree](REPLAY.md).

Same seed-41 B70 baseline, saves at 600 and 800 updates. No training. Take every supported development item, swap the two printed names while leaving years in place, change only the matching row's year, or change only the distractor's year. Each edited prompt is evaluated separately; the printed years are fictional counterfactuals, not new factual labels. The exact match-and-read oracle passed all 643 per edit. Always picking either position gets only 311 or 332. Freezing the original correct answer passes only the unselected-year edit.

| Step | Original exact | Swap names | Edit matching year | Edit distractor year | Original + all three |
|---:|---:|---:|---:|---:|---:|
| 600 | 372/643 | 305/643 | 257/643 | 382/643 | 98/643 |
| 800 | 350/643 | 269/643 | 246/643 | 352/643 | 97/643 |

Conditioned on the original being correct, step 800 stayed correct on 314/350 distractor edits, followed 218/350 matching-year edits, and followed 173/350 swaps. Step 600 did so on 338/372, 225/372 and 187/372. The endpoint picked the right label on 380/643 swaps but got label plus year right on just 269; this is not only a label-selection failure. Only 10/350 froze the original full answer on the matching-year edit at step 800, so simple answer memorization alone is not an adequate summary. Some cases flip from wrong to right; do not interpret marginal differences as within-item retention. This is one seed, two correlated saves, development only. It demonstrates behavioral sensitivity and failures, not an internal mechanism or a result about recursive collapse.

The exact resolver is an appropriate workflow baseline and an inexpensive candidate for external verification. An end-to-end learning experiment must keep independent verification and teacher influence separate; this baseline remains unqualified as a self-training parent. No teacher or final holdout was evaluated.

## Replay

After the [baseline replay](NASA-B70-BASELINE.md), build the panel and evaluate the two retained generations with the same runtime:

```sh
python build_nasa_receipt_edits.py generated/answers.json receipt-edits.dev.json
for GEN in step_00000600_gen_000004 step_00000800_gen_000005; do
  klab eval nasa-year-seed41 --runs-dir work/runs --checkpoint "$GEN" \
    --answers receipt-edits.dev.json --backend xpu --runtime-profile "$PROFILE"
done
python score_nasa_receipt_edits.py receipt-edits.dev.json BASELINE_RECEIPT EDIT_RECEIPT
```

Join baseline and edited receipts from the same generation. Edited panel SHA256: `824a98c4a86b6bf498b630c61566d39bc1e851f778ca2dfd41dca550ca819511`. Edited native receipts SHA256: step 600 `de012a3815b63c68c61ba31cb10ce6fdbacdde2845d9ceecaed199b2bfe4473a`; step 800 `73c649121848646bbaaa9a20bce507cb7bd7f4d849e7bd3dee524a58a5aec338`. Do not use these edits as training data or calibration of a final result.
