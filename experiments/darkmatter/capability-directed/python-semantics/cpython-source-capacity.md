# CPython candidate capacity (2026-12-01)

CPython v3.14.2 supplies a cleanly identified seed source and semantics
authority. It does not supply enough varied training text for the planned
Python comparison. This is a capacity screen, not a Corpus release or a
license clearance. No training was started from this measurement.

| Stratum | CPython documents after exact dedup | Raw tokens | Targets planned per reference arm |
| --- | ---: | ---: | ---: |
| Python code | 645 | 2,946,933 | 140,800,000 |
| Documentation | 55 | 331,925 | 51,200,000 |
| Reference | 336 | 1,775,976 | 38,400,000 |
| Python web | 0 | 0 | 25,600,000 |

For the enriched arm, ordinary reference falls to 33,280,000 targets and
worked lessons need 5,120,000. No lesson targets are included in this screen.
No packed counts, near-duplicate audit, structural or repository-family
holdouts, or additional rights review have been performed. Raw tokens and
actual training targets are not interchangeable.

## How the screen was counted

- Source: [CPython v3.14.2](https://github.com/python/cpython/tree/df793163d5821791d4e7caf88885a2c11a107986),
  read from the Git tree at that commit, not a working directory. Upstream
  `LICENSE` SHA-256:
  `b0e25a78cffb43f4d92de8b61ccfa1f1f98ecbc22330b54b5251e7b6ba010231`.
  Retain notices and review source exceptions before release.
- Code: `Lib/**/*.py`, excluding `Lib/test/`, `Lib/idlelib/idle_test/`,
  `Lib/tkinter/test/`, `Lib/ctypes/test/`, `Lib/distutils/tests/`,
  `Lib/unittest/test/`, `Lib/_pyrepl/test/`, and paths with a
  `tests`, `_vendor`, or `_bundled` component.
- Documentation: `Doc/howto/`, `Doc/tutorial/`, and `Doc/using/` RST
  files. Reference: `Doc/reference/` and `Doc/library/` RST files.
- Decode Python per its encoding declaration and RST as UTF-8. Normalize
  CRLF, trim document boundary whitespace, and skip empty files. Global
  exact-text SHA-256 dedup, first path in lexical order, removed two files.
- Count the deduplicated whole documents with the 16K ROCm smoke tokenizer,
  no special tokens added and no truncation. Screening tokenizer SHA-256:
  `b3047a59bed53f10c8f42dd2b3aee23cb952b93fcd2347d5b11cc2d40305f2b8`.
  The shared study tokenizer still needs to be fitted and pinned independently.

## Next

Pin additional Python projects and documentation with their notices and
repository-family exclusions. Treat the web stratum as unfilled until there
is an explicitly sourced, rights-reviewed candidate. Count each stratum
again with the actual study tokenizer after the final family split; do not
fill the shortfall by repeating CPython or quietly changing the mix. Keep
this record beside the [run log](run-log.md) so a later capacity estimate
can be distinguished from a verified release.
