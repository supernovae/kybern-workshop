# Research knowledge base

Use this before you spend tokens. Start with the symptom you saw, find the closest comparable evidence, and pick a check that would change your next decision. This is a field guide for [Kybern Model Lab](https://github.com/supernovae/model-lab), alongside Workshop's runnable recipes and experiment records.

| If you are asking... | Start here |
| --- | --- |
| Engram rows moved, but did they store anything the model can read? | [Conditional memory: separate the write, address, and read](conditional-memory.md#engram-reads) |
| Validation loss fell, but factual recall did not. Could it be the scorer or output format? | [Factual recall: test whether the cue changes the answer ranking](conditional-memory.md#factual-ranking) |
| Should I repeat a fact more, space it differently, or vary the wording? | [Factual acquisition: count actual doses and track retention](conditional-memory.md#exposure-retention) |
| Should I scale the model, narrow the fact bank, or try a different memory reader? | [Escalation: work through the cheaper failure modes first](conditional-memory.md#cheap-escalation) |

## What a useful note looks like

Give each question a stable ID and an anchor. Label outside evidence separately from what we reproduced. State the model family, scale, task and training regime that matter to the claim. Include the cheapest discriminating check, what each outcome would change, and a pointer to the full local receipt or primary paper. Use **reported**, **locally observed**, and **open** to distinguish claims, and update the existing entry when evidence changes.

Keep this index short. Link full tables and protocols rather than copying them here. The Model Lab [research guide](https://github.com/supernovae/model-lab/blob/main/docs/researching-with-model-lab.md) covers experiment design and run evidence. Workshop owns the evidence notes; Model Lab can point to them at the point of decision without treating a paper as a result for the current run.
