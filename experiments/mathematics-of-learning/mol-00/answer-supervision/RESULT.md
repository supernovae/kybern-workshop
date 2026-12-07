# MOL-00.5: Direct supervision did not qualify this neural assay

**Both copy arms failed.** On a fresh split, native Model Lab packed the
same intact tokens for both copy arms. Every row contained one answer digit,
newline and EOS in the expected positions. The masked arm supplied loss on
those three tokens; the full-token arm supplied loss on 18 tokens per row,
including the same three. At 256 steps, with four rows per update, each
run saw 1,024 answer digits. Masked runs counted 3,072 optimizer targets,
versus 18,432 for full-token runs. Same architecture (28,960 parameters),
paired seeds, tokenizer and row order; no accelerator or engine change.

| Arm | Seeds | Seen exact / 40 | Unseen exact / 24 | Digit ranking |
| --- | --- | ---: | ---: | ---: |
| Full-token copy | 11, 29 | 20 | 12 | 50% seen and unseen |
| Answer-only copy | 11, 29 | 0 | 0 | 50% seen and unseen |
| Answer-only shuffled | 11, 29 | 0 | 0 | 50% seen and unseen |

The full-token models produced valid integer forms everywhere, without
learning the rule in this assay. The masked models stopped without
returning an integer. Removing the stopping requirement by ranking the
two digits did not rescue either arm. The declared threshold was not met.
See [checkpoint and mask receipts](result.json).

**Decision:** Close the binary-copy neural assay at this budget. The run
does not evaluate sampling and cannot tell us whether structured coverage
helps an already learnable task. Move the next neural comparison to a
previously learnable controlled task; use the binary cube for exact
identifiability and impossibility checks instead.
