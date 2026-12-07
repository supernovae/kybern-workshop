# MOL-00.5: Does focusing the loss on answers qualify the assay?

The previous full-token packed test never cleared chance, even on seen
examples. On a fresh split, compare three paired arms: full-token copy,
assistant-only copy, and assistant-only balanced shuffled labels. Use
identical isolated 32-token rows, tokenizer, seed, row order, architecture
and 256 optimizer steps. The first two arms differ only in the loss mask;
both see the same number of label exposures, but total supervised targets
differ by design. This is an assay test, not a claim of superiority at
equal training loss tokens or general pretraining efficiency.

Withhold both values of bit 0 for every suffix in the held-out split.
Freeze seeds 11 and 29. Use exact integer generation as the primary test:
both masked copy seeds must reach 38/40 seen, 22/24 unseen and beat their
paired shuffled unseen score by at least six. Read the two-choice score if
generation does not qualify, without overriding the gate. Verify the actual
label, newline, EOS and mask on every prepared row before training. If
the matched full-token arm also passes, alignment and the changed split
are enough to qualify this setup and the mask is not necessary. If neither
copy arm passes, stop this assay and reuse an already learnable task.
