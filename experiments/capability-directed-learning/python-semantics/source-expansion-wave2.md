# Second Python source expansion screen

On December 1, the 5900X screened fourteen additional Git snapshots with the
same 16K screening tokenizer as the [first wave](stdlib-expansion-2026-12-01.md).
The screen normalized and exact-deduplicated documents against the earlier
inventory, including the original CPython and lecture inputs. This is
candidate capacity, before final license, split, near-duplicate and packing
checks. No source is promoted by appearing here.

| Stratum | Newly measured raw tokens | Cumulative raw tokens | Reference-arm targets |
| --- | ---: | ---: | ---: |
| Code | 3,224,590 | 21,952,384 | 140,800,000 |
| Documentation | 1,464,809 | 2,414,388 | 51,200,000 |
| Reference | 0 | 5,769,687 | 38,400,000 |
| Author-written web prose | 123,511 | 154,208 | 25,600,000 |
| Total | 4,812,910 | 30,290,667 | 256,000,000 |

The enriched arm still uses 5.12M lesson targets in place of the same
number of reference targets. The shared stdlib exposure, source quotas,
structural holdouts and [checkpoint tests](checkpoint-learning-panel.md)
are unchanged. General writing material is a separate research question;
this wave did not add an unrelated general-prose slice.

| Candidate | Selected scope | Git commit | Retained docs / raw tokens |
| --- | --- | --- | ---: |
| psf/requests | src/requests | `3c7baaa05ab4aa49cc819ce3a819d260de19c157` | 19 / 54,538 |
| encode/httpx | httpx | `e347fb5e93b91f7cf63a575f595f33db8d90fe20` | 23 / 71,408 |
| sqlalchemy/sqlalchemy | lib/sqlalchemy | `7729f88db0e157074974a0917d0cddd5dec9da84` | 218 / 1,979,547 |
| celery/celery | celery | `e3179b4c2c467d6f364427700f4c786159d083f3` | 151 / 439,222 |
| pydantic/pydantic | pydantic | `1cf2055e62c225057c7e1a3a81c3317c37c1b3e4` | 54 / 314,689 |
| pytest-dev/pytest | src | `f0b067d1921ab1fcb96aa484aa9ce0574e1fe8c0` | 80 / 365,186 |
| pallets/flask | docs | `49943b5a94413a530761350f04e896f76e8d620e` | 76 / 118,368 |
| sphinx-doc/sphinx | doc | `793bb7e01c2196250d2ac644d6cc85af3efb53b9` | 155 / 396,028 |
| fastapi/fastapi | English docs | `7249dc22a18a6292dc784876fd2d9853cead2cf7` | 159 / 527,028 |
| mkdocs/mkdocs | docs | `2862536793b3c67d9d83c33e0dd6d50a791928f8` | 19 / 84,510 |
| nedbat/coveragepy | doc | `e9b7d781273f34bb07472c280bf8ce2fdb2c7dae` | 41 / 125,373 |
| swcarpentry/python-novice-inflammation | lesson episodes | `b5cd6be541383192446c193699513d54e153f3b7` | 13 / 68,961 |
| carpentries-incubator/python-intermediate-development | lesson episodes | `0d4a57ecc6e8284a2605efebb5b13d2be86fe0d4` | 31 / 144,541 |
| aosabook/500lines | ten English design chapters | `fba689d101eb5600f5c8f4d7fd79912498e950e2` | 10 / 123,511 |

Candidate file inventory SHA-256:
`afd5fb1121d2e4afd33b4edf82daac530124350bba8961e3c8a1202cb48cb97c`.
The screen captured root notice digests but does not resolve file-level
exceptions. Retain the Carpentries author attributions and distinguish the
[500 Lines prose and code terms](https://github.com/aosabook/500lines/blob/fba689d101eb5600f5c8f4d7fd79912498e950e2/LICENSE.md).
Group related forks and sources before holdout selection; the candidate
inventory's one-stratum selection does not itself prevent family leakage.

## Bounded bulk-source check

- [CodeParrot Clean](https://huggingface.co/datasets/codeparrot/codeparrot-clean)
  public viewer: 240 Python paths across three small windows; 137 carried
  screened license labels and contributed 323,787 sample raw tokens.
  The viewer rows have repository and path but no pinned source revision.
  Treat this as a bulk discovery index or candidate for independent rights
  verification, not a replacement for source evidence. It contributes zero
  to the table.
- [Common Pile Stack V2 Edu](https://huggingface.co/datasets/common-pile/stackv2_edu_filtered)
  public viewer has per-item origin metadata, but none of the 240 rows
  sampled by the same offsets had a Python path. The viewer index was partial
  and mixed-format, so this establishes neither a Python yield nor its
  absence. Find a Python-targeted shard or an indexed origin export before
  bulk acquisition. Neither dataset was downloaded in bulk or admitted.

The new sources broaden tooling, web frameworks and teaching styles, but
small hand-picked sets have not closed the quota gaps. Prioritize curated
bulk sources with source-level notices for the next acquisition, especially
docs and author-written web prose. Independent executable evals and the
matched lesson inventory still need to be completed. No model run launched.
