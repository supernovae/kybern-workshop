# DarkMatter Micro Python: run log

The question is whether replacing a small part of ordinary Python text with
teacher-free, execution-checked lessons helps two identical models trained
from scratch learn usable Python sooner. The [study recipe](README.md) defines
the model, mixtures and grading. Record failed and inconclusive runs alongside
successful ones.

## Status at closeout

The 256M paired study did not launch. The one-update runtime qualification
and the separate [24.576M paired diagnostic](diagnostic-24576m-status.md)
completed. The smaller [iterator study](../iterator-state/README.md) is a
separate research record, not the 256M pair.

## Planned 256M run order

| Stage | Schedule on 5900X ROCm | What it can answer |
| --- | --- | --- |
| Native runtime qualification | Completed 2026-12-01 20:42 UTC. One update on the 114M study model, BF16, seed 41, 16,384 target cap. Uses a CPython-only fixture. | Can the actual model update and write a valid checkpoint on this runtime? No result about learning. |
| Seed 41 reference | Planned first after runtime and corpus qualification. 256M targets from scratch. | Baseline checkpoint curve and time-to-capability. |
| Seed 41 enriched | Planned second on the same device, after the reference arm. 256M targets from scratch. | Whether replacing 2% of targets improves or harms held-out executable behavior at equal exposure. |
| Matched continuation | After the pair, using identical ordinary Python batches without lesson replay. | Whether an observed gain survives subsequent ordinary training. |

Before launching the pair, record the exact shared tokenizer and packed
release digests, actual target counts and pair IDs retained in both slots,
rights and source manifests, independent final execution families, and the ROCm
checkpoint verification. The [structural coverage protocol](https://github.com/supernovae/kybern-workshop/blob/4737ea6/experiments/darkmatter/capability-directed/python-semantics/coverage-protocol.md) explains why more
literal variants do not count as more coverage. The nine-pair compiler
qualification is enough to check plumbing, not to fill the 5.12M lesson-target
slot. Do not substitute those pairs or launch unresolved mixture templates.

## 2026-12-01: runtime qualification

- The earlier cached container saw the GPU but its runtime probe exited with
  status `-11` before a verified update. The initial native ROCm attempt also
  left no verified update or checkpoint. Neither is a scientific run.
- Native retry uses an isolated Linux checkout of Lab
  `7e585fd778ce1d888e2b5114f1aac1940808d940` (the reviewed #824 head),
  an RX 7900 XTX and PyTorch 2.15 with ROCm 10.0. The persistent job
  started, and Lab's split audit rejected identical text in training and
  validation before an optimizer update. The original fixture remains intact.
- The retry removes overlapping and duplicate rows from the validation fixture
  only; Lab's split audit passed before launch. It keeps the same model, training
  fixture, tokenizer, and update budget. The isolated validation fixture has
  189 eligible rows (the config caps the runtime at 16 documents) and SHA-256
  `59667bc491c234f02521dbba7fcc545161873406d9bd8326dadf915f90c419ee`.
  That retry passed isolation but failed packing before an update: the
  32,768-token source cap would have cut a selected document at 37,495 tokens.
  A third launch at 20:40 UTC derives a 16-document train fixture with
  nonbinding source-size ceilings, preserving the original one-update,
  16,384-target training cap. No audits were disabled. No optimizer update
  was reached on that launch.
- The whole-document job packed both splits and initialized the study model on
  ROCm (run `d260743581bb4613b4201631c1204494`), then initial validation failed
  because Triton could not find `Python.h`. It completed zero updates. The
  next attempt points only that process at existing matching CPython 3.14.4
  headers; it uses the same run configuration and no system package changes.
- **Passed:** run `7be6ac98b9d54c1dbdb7dd1e413f6e5b` completed one optimizer
  update and 16,384 targets. `klab checkpoint verify` validated both weights
  shards and training state for full resume. Step-one checkpoint manifest
  SHA-256: `9c162ca4b5e5f7bae57894c8e7f79ee217588456322448cdea46dc8b2cda9b39`.
  The trainer flagged a gradient norm of 12.815 against its advisory in this
  no-warmup smoke; one update says nothing about stability or study quality.
  Keep header discovery in the local runtime launcher; do not depend on a
  temporary directory or bake a host path into the Workshop recipe.
- Workshop #169 and Model Lab #824 are merged. The fixed CPython anchor
  output was byte-identical across the review fix. The held-out evaluation
  and matched corpus remain separate work.

## What to publish after the pair

Record the Lab commit, dataset and tokenizer hashes, seed, run ID, backend,
precision, actual targets and device time at each checkpoint. Compare executable
pass@1 on the same task families and checkpoints. Keep parsing, execution,
behavioral and tool-result-use failures separate. Publish aggregate curves,
example failures cleared for release, and limitations. If neither arm clears
the coding floor, report the pilot as inconclusive. A one-seed lead is a
reason to repeat with seeds 43 and 47, not a general scaling claim.
