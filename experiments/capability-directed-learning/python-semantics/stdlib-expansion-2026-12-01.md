# Python pilot: source expansion and stdlib test

The 256M targets per arm, source balance, matched comparison and independent
executable evaluation are unchanged. We expanded the candidate pool instead
of repeating CPython or reducing the planned breadth.

## Measured on the 5900X

| Stratum | Candidate raw tokens after screening | Reference-arm target budget |
| --- | ---: | ---: |
| Code | 18,727,794 | 140,800,000 |
| Documentation | 949,579 | 51,200,000 |
| Reference | 5,769,687 | 38,400,000 |
| Author-written web prose | 30,697 | 25,600,000 |
| Total | 25,477,757 | 256,000,000 |

This includes the original CPython and lecture counts; about 20.40M raw
tokens are new. Raw counts are capacity evidence only. The final rightsholder
and attribution review, family split, near-dedup, type/content review, study
tokenizer, and actual packed inventory can reduce the yield. No lesson
targets are counted here. In the enriched arm the 5.12M lesson targets still
replace 5.12M ordinary reference targets; none of the other quotas move.

The source screen reads Git snapshots, not live checkout files. It used the
16K smoke tokenizer, no special tokens, global exact-text dedup after
normalization, and no truncation. Code was restricted to implementation
trees, excluding identified tests, vendor and benchmark paths; the screen
held explicitly flagged license headers and captured upstream notices for
review. The source inventory records revision, path, document digest and
screened count per retained file. Inventory SHA-256:
`e2c9785c41c718be31e48702f64a31d982c3528b56cc7868235db5b5ddc3a8db`.

| New source | Selected area | Pinned commit | Retained raw tokens |
| --- | --- | --- | ---: |
| sympy/sympy | sympy Python implementation | `595233a4090b9b28fe6a3e5af63f4d63a4c9b874` | 5,300,828 |
| pandas-dev/pandas | pandas Python implementation | `2f8a5c46573458a94accaaed8f533b53b49bf4d3` | 2,485,530 |
| scipy/scipy | scipy Python implementation | `1e2e5031529d8b2595fd868f1d52e973798eb54f` | 3,655,731 |
| astropy/astropy | astropy Python implementation | `9dcdffccf5e19542ff85947284e9587523b2796e` | 2,135,269 |
| scikit-learn/scikit-learn | sklearn Python implementation | `9fc8a9773da00e68b58521dd209c7feb32eaddd6` | 2,203,503 |
| django/django | intro, topics and how-to docs | `2f3b1ef1235c500019a1dc6de44cc15b1389fd53` | 532,782 |
| pypa/packaging.python.org | guides and tutorials | `2589be9e544be4a03156f4eabc62f12f61990bdf` | 57,612 |
| python/peps | PEPs, raw status and individual notices not yet filtered | `11c90dd248b4d144a8ded297c40d14685087730f` | 3,862,644 |
| python/typing | specification and reference | `07c1001873e9a105a47a23cf6f0d0db1c7b42252` | 131,067 |
| aosabook/aosabook | English PyPy, Mercurial and Twisted chapters | `12308deff812eb3a4fa4e210ae5496e154961311` | 30,697 |

## Can ordinary stdlib training learn the same relationships?

Give both arms identical ordinary stdlib exposure. In the matched 2% slot,
use the same grounded claims, example programs and verified results in
their conventional and enriched renderings. That tests representation,
rather than whether one arm saw a fact the other never encountered.

A syntax-only census against pinned CPython v3.14.2 read 17 files spanning
collections, contextlib, dataclasses, enum, functools, heapq, JSON, pathlib
and typing. It found 332 top-level definitions, 223 literal `__all__` entries,
and 125 top-level import clauses or imported names. Each witness has a Git
path, file digest and line span. These are overlapping kinds of syntactic
evidence, not counts of unique APIs or proof of behavior. Conditional
imports, re-exports, C-backed APIs, platform-dependent behavior and
dynamic `__all__` need additional evidence. Do not infer an API contract
from names or imports; use the pinned documentation and executable
checks, with no model supplying the answer key.

At the same checkpoints, compare the [recall and transfer tracks](checkpoint-learning-panel.md)
and vary the test across taught APIs, matched exposed-but-unenriched
controls, and novel compositions. If both arms learn the behavior, report
whether one learned it earlier or retained it longer, or whether there was
no measured advantage. Do not interpret low scores in both arms as
evidence that ordinary exposure is sufficient.

## Still open before launch

- Expand all strata, especially documentation and web prose, and broaden
  code beyond the first scientific cluster. The original CodeSearchNet
  Python endpoint redirected to its region and the regional endpoint
  refused this read. It was not downloaded. Prefer a revision-attributed
  bulk code candidate or additional directly pinned projects rather than
  accepting an unverified mirror as equivalent.
- Filter notices and revisions, keep historical and implementation-specific
  material distinct from the oracle, then deduplicate across all sources
  and measure the actual packed mix.
- Build enough distinct stdlib lesson families and validate independent
  executable tests. No paired scientific run has started.
