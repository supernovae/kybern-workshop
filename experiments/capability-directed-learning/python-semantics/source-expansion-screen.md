# Python source expansion screen

Keep ordinary code, tutorials and author-written prose separate from the
source of truth for Python semantics. The release does not draw from any of
the candidates below until attribution, file-level exceptions, family
assignments and overlap are checked. This screen does not change the
256M-target plan or claim that a stratum is ready.

| Candidate | Proposed use | Measured raw yield |
| --- | --- | ---: |
| [Scientific Python Lectures 2024.1](https://github.com/scipy-lectures/scientific-python-lectures/tree/d6e830cd33376753b89257d8dd7da9ef6c218a9d) | Documentation only | 27,260 tokens / 11 RST files |
| [CodeSearchNet Python](https://github.com/github/CodeSearchNet#downloading-data-from-s3) | Ordinary Python code only, subject to source-level review | Unmeasured |
| [Architecture of Open Source Applications](https://aosabook.org/) | Candidate author-written prose: PyPy, Mercurial and Twisted chapters | Unmeasured |

The lecture screen used raw tracked RST under `intro/language/` and
`advanced/advanced_python/`, normalized CRLF, trimmed and exact-deduplicated
within the candidate, with no include expansion or special tokens. It used
the same 16K screening tokenizer as the [CPython capacity audit](cpython-source-capacity.md).
These are pre-filter counts; near duplicates, cross-source overlap, final
family splits and packed yield remain unmeasured. Preserve the upstream
CC BY 4.0 notice and author file for the lectures:

- `LICENSE.rst`: `4b76b643fe97ae767088081771e7cac6b33ff105940bb5e6f6d82b3ff032bf06`
- `AUTHORS.rst`: `0ffad177463fabd80558890959f160061ede4f4930aa0d8bbb47eebf7430f320`

CodeSearchNet is a historical, function-level source. Keep repository,
file and revision pointers and use [its upstream license mapping](https://github.com/github/CodeSearchNet/blob/master/resources/README.md#license-files)
to review each admitted repository; the project tooling license does not
cover the extracted snippets. Partition repository families across all
sources, rather than accepting upstream train/test labels as a clean split
for this experiment.

Do not use the [current official Stack Exchange dump](https://stackoverflow.com/help/data-dumps)
for acquisition; its download requires a no-LLM-training affirmation.
The web quota remains unfilled.
