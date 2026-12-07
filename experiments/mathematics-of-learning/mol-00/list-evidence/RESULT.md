# The lookup model did not qualify for the evidence contrast

Both retained varied-name endpoints were verified by checkpoint digest,
then evaluated at update 2,048 using CPU with PyTorch 2.15.0. No weights
were changed. A deterministic reference independently parsed the literal
list and index and verified all 120 answer keys. The result receipt pins
the frozen panel and checkpoint hashes.

| Seed | Plain | Full with legend | Alternate | Sham | Missing |
| --- | ---: | ---: | ---: | ---: | ---: |
| 43 | 14/24 | 2/24 | 1/24 | 5/24 | 0/24 |
| 47 | 14/24 | 3/24 | 4/24 | 1/24 | 0/24 |

Neither seed met the 16/24 plain gate. Adding the legend alone then lost
11 to 12 correct answers per seed despite changing none of the facts.
All prompts produced a completed line. Neither this drop nor the zero
missing scores isolate evidence sensitivity: the model didn't reliably
answer even when evidence was present in the new format. This is a failed
probe qualification, not a reason to train a larger lookup model.

**Decision:** Close this lookup format as an abstention probe. Preserve the
exact arithmetic as the reference. A retained typed-decision model is a
possible follow-up only if its original response vocabulary includes
insufficient evidence and its unchanged control qualifies. The reserve
checkpoints currently document yes/no, which does not qualify abstention.
Do not ask another lookup specialist to invent the output protocol.

[Protocol and panel](README.md) | [Native receipt summary](result.json)
