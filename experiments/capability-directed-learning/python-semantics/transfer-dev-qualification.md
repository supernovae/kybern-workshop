# Transfer benchmark development qualification

This is a **public development fixture**, not a final holdout or a model score.
It exercises authored tasks that do not come from the current nine lesson
templates. Familiar Python concepts intentionally overlap; the control flow and
contracts differ. Exclude this fixture, its controls, and all Workshop eval
material from either corpus. The independent final panel still needs separate
authorship, a family split, and a frozen manifest before training.

| Family | Required behavior | Incorrect controls rejected |
| --- | --- | --- |
| Reversible aggregate | Combine LIFO undo with observations of accumulated state | FIFO undo; ignore undo |
| Cycle boundary | Traverse a mapping lazily; stop before repeating a node; do not mistake an empty-string target for a missing edge | Skip origin; treat falsy target as missing |
| Ordered destructive match | Cancel the oldest issuance per key yet return surviving labels in global order | Cancel newest; reverse survivor order |
| Supplied inverted queue | Follow a fictional API contract rather than its suggestive names; preserve falsy payloads | Use the wrong named method; drop falsy payloads |

Model Lab loaded the hash-pinned [task](bench-transfer-dev.yaml), rendered the
prompt and tests, applied its normal stop handling, and executed the programs
under Bubblewrap on the 5900X with system Python 3.14.4. All four authored
references passed and all eight one-change wrong answers failed assertions.
No checkpoint or generated model output was evaluated. The prior ROCm
qualification used a venv whose interpreter resolves under host `/tmp`;
Bubblewrap replaces `/tmp` in its worker and could not start that interpreter.
System Python passed the isolation check without a system change. Retain
mandatory isolation for generated answers, and qualify full checkpoint loading
and scoring with a sandbox-compatible runtime separately.

## Bulk-source decision

The [official Stack v2 dedup index](https://huggingface.co/datasets/bigcode/the-stack-v2-dedup)
at `611ef38fbfab78b65b38be47e870e4b3d70de038` lists six dedicated Python
Parquet shards plus validation metadata. The metadata API reports gated access;
anonymous download of its pinned README returned HTTP 401. The dataset card
states that bulk Software Heritage access requires an agreement. Its blob,
revision, origin, path and license fields are useful for traceability, but
the index is not itself an admitted Python text corpus.

The [third-party Python subset](https://huggingface.co/datasets/Cyrile/dataset-the-stack-v2-dedup-sub)
at `6c8f6f2651a40fcbbfbc9d2561f334e06aae4800` is public and lists 84 Python
shards. In one nonrandom, 24-row viewer window, all rows carried blob and
revision IDs, nine had detected licenses and 15 were labeled `no_license`.
The card labels the aggregate license `other` and defers to the original
file terms. Do not use its public availability to bypass the upstream
agreement or substitute for origin, file-notice, and opt-out verification.
Use both indices only as discovery leads for directly acquired, pinned
upstream repositories unless those questions are resolved.

No shards were downloaded or admitted and this does not increase the
30.29M raw candidate tally. Code-only bulk supply would not fill the
51.2M documentation or 25.6M author-written Python web targets. Prefer
batch acquisition from pinned documentation roots with separate notices and
measure deduplicated yield by stratum before making any sampling decision.
No training launched; the 256M-target per-arm recipe is unchanged.
