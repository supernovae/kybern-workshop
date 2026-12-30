# Python teaching and documentation inventory

This batch measures source capacity on the 5900X, not packed or admitted
training data. It adds 328 source files and 1,471,023 screened raw tokens
after exact deduplication. Rebuilding the inventory from the same inputs and
tokenizer yielded byte-identical receipts. No model run started.

| Stratum | Added raw | Cumulative raw | Reference-arm training targets |
| --- | ---: | ---: | ---: |
| Code | 0 | 21,952,384 | 140,800,000 |
| Documentation | 952,922 | 3,367,310 | 51,200,000 |
| Reference | 162,139 | 5,931,826 | 38,400,000 |
| Author-written web | 355,962 | 510,170 | 25,600,000 |
| Total | 1,471,023 | 31,761,690 | 256,000,000 |

The 5.12M matched enrichment slot, shared ordinary Python exposure and
256M-target-per-arm budget remain unchanged. Documentation candidates have
about 6.6% of the planned target as **raw** tokens; author-written web has
about 2.0%. Neither percentage predicts usable packed yield. Do not fill
gaps by relabeling code, repeating textbooks or silently changing quotas.

## Inputs and accounting

| Origin | Selected scope | Files | Raw tokens |
| --- | --- | ---: | ---: |
| thinkcompute/thinkcompute.github.io | Python chapters and labs, without notebook outputs | 31 | 155,133 docs |
| annalenalamprecht/CoTaPP | Utrecht course lecture notebooks, no solutions notebook | 12 | 78,163 docs |
| UtrechtUniversity/workshop-introduction-to-python | Course book notebooks, no solutions or data packages | 8 | 19,430 docs |
| patmorin/ods | Selected author-owned LaTeX chapters; not the Python source directory | 7 | 97,316 docs |
| numpy/numpy | User/developer guides and direct reference files; not generated docs or C API | 143 | 217,589 docs; 132,337 reference |
| pandas-dev/pandas | Getting started, user guide and direct reference files | 92 | 385,291 docs; 29,802 reference |
| programminghistorian/jekyll | English published lessons explicitly tagged Python, with authors and DOI | 35 | 355,962 web |
| python/peps | Accepted/active/final/provisional with public-domain or CC0 notices screened | 0 | 0; 411 matched prior source hashes |

The [batch receipt](teaching-source-receipt.json) records the eight exact
Git commits, notice hashes and outcomes. The scan reads selected pinned Git
blobs without checking out or running repository code, records origin and
notice digests and applies the same 16K tokenizer as the prior waves. For
notebooks the screen retains authored Markdown and code cells in document
order, not outputs or attachments; code in these mixed documents is not
also counted in the code stratum. The lesson journal scan uses per-article
authors, DOIs and canonical URLs; linked example datasets are not fetched.
The book scan and course selects do not validate Python or algorithm claims.
The raw LaTeX count includes markup and is not an estimate of extracted
prose. The inventory excludes Workshop itself; final family disjointness,
near-duplicate checks, extraction cleanup and file-level notices remain
separate admission work.

The inventory is keyed by repository, commit, Git blob, source hash and
normalized hash. SHA-256 `cbefc2fd1f5da8ccbbf6ebffe61a9f4f5b914c4ee37512434d7ba3be492230f8`.
No full text or redistributed course material is attached here. Keep the
original attributions and notice exceptions with the accepted files later.

## Which source classes can move the needle?

- **Documentation/reference:** use a ranked index of actively maintained
  Python projects with explicit documentation roots and notices, then
  acquire only pinned text paths in batches. Include rendered docstrings
  only after validating an extraction method and cross-stratum dedup.
  Ten copies of a guide in releases do not count as ten independent guides.
- **Author-written web:** curate at the publisher or author level, starting
  with lessons where each entry has canonical provenance and reuse terms.
  Treat RSS or crawler data as a discovery index, not evidence of rights.
- **Scale:** the remaining raw-to-target gaps are about 47.8M docs and 25.1M
  web. At this batch's rates, those gaps are roughly 50 docs batches and
  70 web batches even before filtering. These are size comparisons, not an
  acquisition or training ETA. A substantially larger provenance-rich
  source or repeatable publisher/project catalog is needed; a few more
  textbooks will improve coverage but will not close the gap.

No noncommercial textbooks, third-party mirrored Stack shards, book
figures, notebook outputs or assignment solutions were selected as sources
in their own right. File-level review still has to exclude embedded
third-party material before any release.
