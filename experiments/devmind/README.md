# Devmind

Devmind is a 1.25B-parameter decoder (845M active per token; 403M of the parameters are Engram table rows) trained from scratch with
[Kybern Model Lab](https://github.com/supernovae/model-lab), biased toward
software development: Python first, then JavaScript and TypeScript, GitHub
issues and pull requests, and reference documentation. It is meant to be a
complete demonstration of Lab, from pinned sources to a chat model, and a
baseline to change one thing at a time.

**Pretraining and the first long-context stage are done; the rest is not.**
[STATUS.md](STATUS.md) says what exists and what is left. The sections below
were written before the run: they say which numbers were measured on the
hardware beforehand and which were plans, and the records under
[results](results/pretraining/README.md) say what happened.

## What it is

| | |
| --- | --- |
| Parameters | 1,247,407,744, of which 844,737,536 are active per token (the 402,670,720 Engram table parameters and the memory adapters are the difference from the 730M dense core; the tables are sparse, so they add memory but no compute; computed from the table rows, since `klab inspect` fails on the flex config, see Known gaps); 28 layers, width 1,536, 24 heads, feed-forward 4,096 |
| Context | Pretrained at 4,096 tokens, then lengthened to 16,384 and 32,768 tokens in two short stages with YaRN RoPE scaling |
| Attention | Dense causal attention. Pretraining uses compiled flex attention (`attention-flex.yaml`); the long-context and chat stages recompute and keep flash SDPA (`attention.yaml`). Standard RoPE base during pretraining |
| Memory | Engram n-gram tables (orders 2 and 3, two hash heads) after blocks 1 and 14, from the first update; order 2 at about 524k rows and order 3 at about 1.05M rows per head |
| Tokenizer | 32,768-entry BPE fitted on the corpus, with the ChatML markers as single tokens |
| Pretraining | 12 billion tokens in ten strata, see [corpus](corpus/README.md); four cards with `zero1`, compiled blocks, flex attention, fused AdamW, no activation recomputation |
| After pretraining | two long-context stages (750 million tokens), then chat tuning, then optional preference tuning, see [post-training](post-training/README.md) |

The earlier 340M model and its later variants are gone from this directory.
Their files are in Git history before this recipe was added.

## Files

- `model.yaml`, `attention.yaml`, `attention-flex.yaml`, `optimizer.yaml`: the
  model, its attention (flash SDPA for every stage that recomputes, compiled
  flex for pretraining) and the pretraining optimizer.
- `pretrain.yaml`, `long-context.yaml`, `long-context-32k.yaml`,
  `post-training/instruct.yaml`, `post-training/prefer.yaml`: one section per
  training stage. Each stage starts from the previous stage's run.
- `context-16k.yaml`, `context-32k.yaml`: the longer contexts (`max_seq_len`
  and YaRN RoPE scaling), composed into the long-context stages and every
  stage after them.
- `long-context-abf.yaml`: a `klab try` delta that compares a larger RoPE base
  with YaRN for the first long-context stage.
- `paths.example.yaml`, `long-context.paths.example.yaml`,
  `post-training/paths.example.yaml`: the local paths and measured counts each
  stage needs. Copy them outside Git and fill them in.
- `corpus/`: the corpus project (33 pinned sources), the release mixture, the
  tokenizer sampling plan, the pretraining and long-context token mixture
  templates and the base config `corpus export` needs.

## What was measured

### Four cards, tuned (the pretraining configuration)

Four Arc Pro B70 (32 GiB), bf16, this model, 4,096-token rows, updates of
131,072 targets, PyTorch 2.15.0+xpu, Lab PR #524 (`klab runtime tune`). These
runs fed **synthetic tokens**, for 2 to 150 updates each; the first warmup on
the real prepared data re-measures them. All use compiled blocks, micro-batch
1, `training.deterministic: false` and one process per card confined with
`ZE_AFFINITY_MASK` (Lab does it).

| Parallel mode and settings | Targets/s | Device peak |
| --- | --- | --- |
| One card, flash SDPA, recomputation on, unfused AdamW (starting point) | 5,850 | 17.9 GiB |
| One card, flex, recomputation off, fused AdamW | 9,840 | 24.3 GiB |
| Four cards `replicated` (host-staged gradient merge) | 24,310 | 24.3 GiB |
| Four cards `zero1` | **36,550** | 19.4 GiB |
| Four cards `zero2`, micro-batch 2 | 36,750 | 22.7 GiB |
| Four cards `zero2` | 32,160 | 16.5 GiB |
| Four cards `fsdp` | 24,630 | 12.8 GiB |
| Four cards `zero1`, 2x Engram tables (the recipe) | **36,190** | 21.5 GiB |

The recipe's burn-in ran 150 updates in about 9 minutes at a steady 3.60 s per
update (3.57 to 3.62), with host RAM peaking near 33 GB. At 36.4k targets/s,
12 billion tokens take about **3.8 days**. What mattered, in order: compiled
flex attention (about 1.6x: 44 against 21 TFLOPS at head_dim 64), recomputation
off (about 1.2x), `zero1` over xccl in place of the host-staged merge (1.5x on
four cards), and fused AdamW (2%). Larger micro-batches gave under 5%. GEMMs
already ran near the card's peak (about 140 TFLOPS), and all 28 blocks compile
with no graph breaks; what stays eager is the Engram lookup, the chunked head,
gradient accumulation and clipping.

Limits found on this box, all recorded in Lab's `docs/intel-xpu.md`:

- `zero1` at micro-batch 2, and any sharded mode with 4x Engram tables (1M and
  2M rows), stall in an xccl collective after one to three updates. The kernel
  log shows copy-engine job timeouts and engine resets on the `xe` driver
  and `VM worker error: -12`. oneCCL IPC-cache and temp-buffer switches and
  `UR_L0_V2_FORCE_DISABLE_COPY_OFFLOAD` did not help. The recipe stays at
  micro-batch 1 with 2x tables; watch the first hour of the run. A killed stall
  can leave a card unusable for about a minute.
- A process that sees several Arc cards mirrors device memory in host RAM.
  Lab confines each rank to its card; never set `ZE_AFFINITY_MASK` to an
  empty value, and never use `PYTORCH_ALLOC_CONF=expandable_segments:True`
  (it removes the mirror but stalls xccl). Four-card host RAM is about 33 GB.
- Flex attention cannot be recomputed (PyTorch issue 166926), so it needs
  recomputation off; Lab refuses the combination. Rows of 16,384 and 32,768
  tokens need recomputation and keep SDPA.
- Engram table size does not change step time; each 4x costs about 9 GiB of
  weights, gradients and Adam state per card in replicated mode.
  `klab data engram-sizing` on 33.5M sampled tokens projected 3.6 billion
  distinct trigrams at 12 billion tokens, so 2x tables are still well under the
  25 percent collision target the sizing tool recommends (about 37.7M rows,
  2.4B parameters). Take the 2x tables as a first run; if the first run shows
  the memory is useful, a later run can go larger once the collective stall is
  fixed or the tables are sharded.

### Earlier measurements (two cards, SDPA, smaller tables)

Arc Pro B70 (32 GiB), bf16, the same model with 65,537-row Engram tables and a 32,768-entry tokenizer, Python
source as text, Lab at `475b76d7`, PyTorch 2.15.0+xpu. One row per microbatch,
updates of 131,072 targets except where noted, 10 updates per run; targets/s is
the median of updates 4 to 10. Every run set `ZE_AFFINITY_MASK` so the process
saw only its own card, except the one marked (see below). The two-card row used
Lab at `cd5646e2` ([Lab #431](https://github.com/supernovae/model-lab/pull/431)),
which confines each process to its card itself. These runs used
`max_seq_len: 32768`; pretraining now sets 4,096, which changes no weight and
only the size of the RoPE tables.

| Rows | Attention and settings | Targets/s | Device peak |
| --- | --- | --- | --- |
| 4,096 | dense, compiled blocks and loss, no recomputation | **8,076** | 23.1 GiB |
| 4,096 | same, process sees both cards | 7,865 | 23.1 GiB |
| 4,096 | same, two processes at once, one per card | 7,781 + 8,203 = 15,984 | 23.1 GiB each |
| 4,096 | same, one run on both cards (`secondary_device_indices: [1]`) | **12,682** | 23.1 GiB each |
| 8,192 | dense, compiled, no recomputation | 5,493 | 28.6 GiB |
| 16,384 | dense, recomputation (compile is refused with it), 4-row updates | 2,348 | 21.2 GiB |
| 32,768 | dense, recomputation, 4-row updates | out of memory | |
| 32,768 | same plus `optimizer.state_offload: true` | 1,285 | 22.1 GiB |

The earlier version of this recipe used `local_selected` sparse attention with
recomputation on 8,192-token rows. It ran at 1,437 targets/s, and dense
attention with recomputation (which turns compile off) at 3,087. Sparse
attention pays at long contexts and at inference, not when pretraining a model
this size at short rows; DeepSeek added its sparse attention to an already
trained dense model.

What that means for the plan:

- **Pretrain on 4,096-token rows, on all four cards.** They are 47% faster than
  8,192-token rows. The earlier two-card SDPA run trained at 12,682 targets/s;
  the tuned four-card configuration above is about 2.9 times that. Card 0 may
  also drive the desktop: alone it ran at 6,773 targets/s against 8,124 on
  card 1, and every update waits for the slower card, so close GPU-heavy
  desktop applications during the run. Host RAM use for the two-card run was 20.9 GiB.
- **Lengthen the context at the end, in two short stages.** Almost all
  training stays at 4,096 tokens, where it is cheapest. Then stage 2 trains
  500 million tokens on 16,384-token rows and stage 3 250 million on
  32,768-token rows, about 6% of pretraining together. Each stage applies
  YaRN RoPE scaling from the 4,096-token original context, and its data puts
  every document of 4,096 tokens or more at the start of its own rows, with
  ordinary shorter text packed around them so short-context skill is kept.
  This is the pattern Code Llama, Qwen2.5 and DeepSeek-V3 used. Whether YaRN
  or a larger RoPE base works better for this model is an experiment:
  `long-context-abf.yaml` is the other arm (see
  [post-training](post-training/README.md#long-context)). On one card the
  stages take about 2.5 and 2.3 days; two cards are not measured at these
  lengths.
- **A larger model is not recommended on this hardware.** Doubling the
  parameters roughly halves the speed, and the card has little room left at
  4,096-token rows without recomputation.

The two-card measurements were taken with the earlier, smaller Engram tables
(65,537 rows). Lab's memory planner estimates well above its ceiling for the
pretraining config, against the 21.5 GiB measured, and would refuse it, so
`pretrain.yaml` sets `runtime.memory.estimate_policy: observe`. Keep the spill guard on (the
default): a run that outgrows the card on XPU slows to a stop instead of
failing, and the guard stops it.

## Run it

Every command is a Lab command; see Lab's `AGENTS.md` and
[corpus preparation](https://github.com/supernovae/model-lab/blob/main/docs/corpus-preparation.md).
`$WORK` is a directory on a disk with at least 400 GiB free (not `/tmp`), and
`$R` is this directory.

### 1. Corpus

`corpus/release.yaml` declares the build behaviour as named options under
`policy` (Lab `docs/corpus-preparation.md`, "Release policy"): held-out text that
a train document duplicates keeps the held-out copy and drops the train copy
(`heldout_overlap: drop_train_copy`); duplicates are found on raw and normalized
text, chained to the smallest document id, and an incompatible-rights duplicate
fails the build; the bounded-memory builder is always used
(`build.strategy: disk`). `documents.exclusions` is `none`: the privacy screen
(secrets and private identifiers, disallowed platform mirrors, unknown page
provenance) is available as `research_privacy` but is not applied to this
recipe yet.

```sh
klab --work-dir "$WORK" corpus budget-init "$R/corpus/corpus.yaml"
klab --work-dir "$WORK" corpus acquire "$R/corpus/corpus.yaml"
BUILD=$(klab --work-dir "$WORK" corpus build "$R/corpus/corpus.yaml" --offline)
RELEASE=$(klab --work-dir "$WORK" corpus freeze "$BUILD")
klab corpus audit "$RELEASE"
```

Read the per-source table in `$BUILD/report.md` before going on: every source
should have retained documents, and any source that lost files to a rights
decision shows why.

`corpus.yaml` declares the transport budget `budget-init` starts (80 GiB of
source bytes, 1 TiB of disk, seven days). Acquisition downloads about 43 GiB of
dataset shards plus fifteen git repositories; the git sources select files by
pattern, so the budget admits them without metering them. Each Hugging Face
source's `max_bytes` is eight times its shards' compressed size, because the
budget reserves disk for the sum of those caps. `--plan` and `--source-id`
steps need a ledger and exact pinned transfers, so they do not apply to the
git sources. Put `$WORK` for these steps on cold storage: the shards are read a
few times. Run the later steps (`export`, `tokenizer`, `describe`,
`materialize-mixture`, training) with a `--work-dir` on fast storage.

**Gate: cross-split near-duplicates.** The validation sources come from shards
no training source uses, but copied files, forked repositories and re-posted
pages can still put near-copies of validation text in training. Exact
duplicates are refused at build. Near-duplicates are not, and before any
pretraining run you must complete
[`corpus/near-duplicate-screen.md`](corpus/near-duplicate-screen.md).

The screen indexes the validation documents and streams the training split
past them, so the training side costs almost no memory and it covers the whole
release. It screens every document or stops with no report. Only the
validation index is bounded: `--max-heldout-documents` (default 1,000,000) and
`--max-heldout-shingles` (default 200,000,000). The index takes about 8 bytes
per validation shingle (roughly one per word) plus about 4 KB per validation
document.

This recipe's validation side is small: each of the six held-out sources keeps
one row in 200 of its shard (`hash_modulus: 200`), an estimated 40 MB of
Parquet together, well inside the default bounds. Expect one to two hours for
the 12 billion training tokens on one core, after the release is verified:

```sh
klab --work-dir "$WORK" corpus near-duplicates "$RELEASE" > "$WORK/near-duplicates.json"
```

If it stops at a bound, count the documents it indexes (every non-training row
of `documents.jsonl`, including dropped ones) and raise the bounds above them;
shingles are about one per word, typically bytes / 6, so bytes / 4 leaves
headroom:

```sh
jq -n 'reduce (inputs | select(.split != "train")) as $d
  ([0, 0]; [.[0] + 1, .[1] + ($d.text | utf8bytelength)])' \
  "$RELEASE/documents.jsonl"   # [documents, text bytes]
klab --work-dir "$WORK" corpus near-duplicates "$RELEASE" \
  --max-heldout-documents "$HELDOUT_DOCUMENTS" \
  --max-heldout-shingles "$((HELDOUT_BYTES / 4))" > "$WORK/near-duplicates.json"
```

Copy the report's `coverage`, `candidate_count` and `identical_text_count`
into the record and decide every pair. `klab preflight` reads the same
decisions as a machine-checkable file, `$WORK/near-duplicate-decisions.yaml`
(format in Lab's [corpus preparation](https://github.com/supernovae/model-lab/blob/main/docs/corpus-preparation.md)):
it names the report by the SHA-256 of `near-duplicates.json` and lists a
decision for every reported pair. If `candidates_truncated` is true, the
report lists only the first `--max-candidates` pairs (default 20,000): rerun
with that raised until every pair is listed. Do not start pretraining on an
empty or unfilled record.

### 2. Tokenizer and mixture

```sh
EXPORT=$(klab --work-dir "$WORK" corpus export "$RELEASE" --view lm \
  --base-run-config "$R/corpus/export-base.yaml" --vocab-size 32768)
```

Copy `$EXPORT/tokenizer.yaml` to `$WORK/tokenizer.yaml` and add two things to
the copy: `chat_template: chatml`, and the contents of
`corpus/tokenizer-sampling.yaml` under `sampling:`. The template makes
`<|im_start|>` and `<|im_end|>` single tokens before any chat data exists.

The sampling chooses each stratum's documents by a seeded hash (`seed`), not
from the start of the release, so the vocabulary does not favour whichever
sources come first. Any change to `corpus/tokenizer-sampling.yaml` (seed,
weights, quota) or to the release means fitting the tokenizer again, and a
tokenizer fitted before `seed` existed does not verify. Pass `--workers 12` and
`--scratch-dir` to `klab tokenizer train`; the fit then reuses stored shards for
its replay and audit. On a synthetic 12 GB release the selection took 52 s on
one worker and 13 s on 12; the 188 GB release is projected at a few minutes plus
the BPE fit itself.

```sh
klab tokenizer train "$WORK/tokenizer.yaml"
klab corpus describe "$RELEASE" --tokenizer "$WORK/tokenizer/tokenizer.json" \
  --mixture "$R/corpus/mixture.template.yaml"
```

`describe` reports real token counts per source and, with `--mixture`, refuses a
stratum whose quota the release cannot supply (unique tokens times
`max_exposures`). Treat it as the gate before going on. `freeze` already
refuses a build whose bytes cannot reach a quota at a conservative 3 bytes per
token, but only the tokenizer count is exact. If a stratum is short, lower its
quota and its weight in `corpus/release.yaml` together (they must agree), give
the difference to `web`, and rebuild the release.

Fill the four `${...}` values in a copy of `corpus/mixture.template.yaml`
(`FAMILY_INVENTORY` is where the next command writes the inventory, for example
`$WORK/family-inventory.jsonl`), then:

```sh
klab corpus derive-family-inventory "$WORK/mixture.yaml"
klab corpus materialize-mixture "$WORK/mixture.yaml" --output "$WORK/mixture"
klab corpus verify-mixture "$WORK/mixture.yaml" --output "$WORK/mixture"
```

`splits.yaml` assigns whole sources to splits and no reviewed split freeze is
run, so `finalize-family-inventory` does not apply; `derive-family-inventory`
writes the inventory with each source as one family. The mixture still ranks
documents, not families, so a stratum of several sources is drawn across all of
them. It needs each source's `domains` to name its mixture stratum, which the
`python`, `web_code` and `systems_code` sources now do. The long-context mixtures
reuse the same inventory file.

### 3. Pretrain

```sh
klab config compose "$R/pretrain.yaml" model="$R/model.yaml" \
  attention="$R/attention-flex.yaml" optimizer="$R/optimizer.yaml" \
  "$WORK/paths.yaml" --output "$WORK/pretrain.yaml"
klab inspect "$WORK/pretrain.yaml"
PREPARED=$(klab data prepare "$WORK/pretrain.yaml")  # prints the published root
klab data engram-sizing "$PREPARED" --config "$WORK/pretrain.yaml" \
  --target-tokens 12000000000 --output "$WORK/engram-sizing.json"
klab stage "$WORK/pretrain.yaml" --runtime b70-xpu --through warmup \
  --output "$WORK/stages/pretrain"
klab preflight "$WORK/pretrain.yaml" --output "$WORK/preflight" \
  --stage-bundle "$WORK/stages/pretrain" --recipe "$R" \
  --near-duplicates "$WORK/near-duplicates.json" \
  --near-duplicate-decisions "$WORK/near-duplicate-decisions.yaml" \
  --engram-sizing "$WORK/engram-sizing.json"
klab train "$WORK/pretrain.yaml" --runtime b70-xpu --run-id devmind-pretrain \
  --require-prepared --stage-bundle "$WORK/stages/pretrain" \
  --preflight "$WORK"/preflight/preflight-*.json
```

`klab preflight` ([Lab's playbook](https://github.com/supernovae/model-lab/blob/main/docs/pretraining-preflight.md))
exits non-zero on any FAIL and `klab train` refuses a pretraining run without
its report. Read every WARN before starting; commit and merge the recipe and
Lab first, since a dirty or unmerged tree is a WARN.

`pretrain.yaml` trains on cards 0 to 3 with `runtime.parallel.mode: zero1`. Do not set `ZE_AFFINITY_MASK`
yourself: Lab confines each of its processes to its own card, and a mask you
set is left alone, so `ZE_AFFINITY_MASK=0` would hide the other cards from the run. Read
the warmup's measured device peak and targets/s before committing days of
compute and compare them with the table above; record them here.

### 4. After pretraining

[Post-training](post-training/README.md) covers the long-context stages, chat
tuning, preference tuning, checking the result and what can be published.

The pretraining run itself, with every interruption and what was changed to
finish it, is recorded in [results/pretraining](results/pretraining/README.md).
Which stages are done and what is left is in [STATUS.md](STATUS.md).

## Known gaps

Open in Lab:

| Gap | Effect here | Lab |
| --- | --- | --- |
| A mixture cannot select or upweight long documents, and its stratum shares must match the release | The long-context stages get only as many long documents as the corpus holds in pretraining's shares; read the share from the mixture receipt's `row_layout` | |
| Grouped-query attention is refused with SDPA | Full-width keys and values: about 5.3 GiB of generation cache per 32,768-token sequence | |
| The leakage screen covers probe items only | Nothing checks the corpus against HumanEval or MBPP | |
| `klab inspect` fails on a flex-attention config | Read parameter counts from the table rows; `klab stage` is unaffected | [#525](https://github.com/supernovae/model-lab/issues/525) |
| Sharded modes stall in an xccl collective at micro-batch 2 or with 4x Engram tables | The recipe stays at micro-batch 1 with 2x tables; larger tables wait for a fix or table sharding | [#526](https://github.com/supernovae/model-lab/issues/526) |

Now in Lab and not yet used by this recipe: remote-code Hugging Face export
(#415), chat and multi-field converters (#416), per-stratum `max_exposures`
(#418), archive, PDF and MediaWiki sources (#419), and executed code
benchmarks and weight quantization (#420). The long-context stages use RoPE
scaling (#427, #429), `document_start` packing (#418) and the long-context
measurements (#430); pretraining uses one process per card (#428, #431).

## Changing it

Change one setting with `klab try DELTA.yaml --vs "$WORK/pretrain.yaml"` on a
small budget and read the record. One comparison this recipe has not made and
should: `model.memory: none` against the n-gram tables. A change to the declarations after a result is recorded is a new recipe
beside this one.
