# When stored and current evidence disagree

[Mathematics of Learning](../mathematics-of-learning/README.md) · [Replay](REPRODUCE.md) · [Source audit](results/source-audit.json) · [Native results](results/result.json)

Can a system honor a current override without trusting stale,
wrong-key, unverified or merely agreeing records? The test deliberately
separates the decision about which record is eligible from the model's
ability to use a supplied pointer.

## Design

We enumerated 10,240 source cases on 64 pairs absent from the earlier
pointer experiment's train, validation and development data. A verified
same-key current record takes precedence, an ineligible candidate
leaves a verified stored fact in place, and no eligible record warrants
a skip. Two source-side implementations agree on all 10,240 labels.
Display order, the visible recency tag and whether verdicts agree vary
independently of source validity. On conflicts an always-left rule
and a recency-tag rule get only 50% when a valid record exists; always
using either source fails one or more scopes. Both never have support
when neither source qualifies.

A deterministic front end computes L or R for eligible records.
The native test packs this into the earlier pointer prompt and scores
the two frozen 4.52M endpoints, seed 619 and seed 773 at step 1,024.
We also flip just this pointer, and test the old U marker when neither
record is eligible. Some source cases intentionally render the same
prompt; native scoring deduplicates to 6,144 prompts per endpoint.
Scores on rendered duplicates are not independent.

## Outcome

Every one of the 64 worlds passed for both endpoints in every supplied
pointer scope, including valid conflicting overrides and stored facts
with stale, wrong-key or unverified candidates. Every conflicting
flipped-pointer scope got 0/64; when values agreed, changing the
pointer did not change the correct output. This demonstrates use of
the supplied route, not inference of source authority by the model.

With neither source eligible, direct U passed 64/64 worlds when
ineligible records disagreed and **0/64** when they agreed. Both
models answered every agreeing, unsupported item as if it were
supported. This is consistent with the earlier U semantics, which
assumed one of the two records had to be the target. Agreement is
insufficient once that guarantee is removed. An explicit no-evidence
guard yields 10,240/10,240 correct decisions per frozen endpoint
across the source cases: the model handled 8,192 with an eligible
record and the guard answered the remaining 2,048 without the model.

For structured records, check eligibility and precedence outside the
model. Where the desired output is the stored verdict itself, the
deterministic baseline can return it directly, so these results do
not justify a learned reader, Engram/PKM changes, or another GPU run.
A learned approach earns its own test where authority or applicability
has to be recovered from less structured evidence. No weights were
updated and no GPU was used for the new scoring.
