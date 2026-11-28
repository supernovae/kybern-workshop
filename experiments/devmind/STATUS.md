# DevMind: where it stands and how to finish

Written 28 November 2026, when work paused for machine maintenance. Read this
first when picking the project up again. It says what exists, what is left in
order, and what to check before starting anything.

## What exists

| Stage | Run ID | Status | Checkpoint manifest | Record |
| --- | --- | --- | --- | --- |
| Pretraining, 4,096 tokens, 12 billion tokens | `devmind-pretrain-r3-a18` | completed, step 91,553, validation loss 2.019 | `08a9e212…7532c51eb` | [results/pretraining](results/pretraining/README.md) |
| Stage 2, 16,384 tokens, RoPE base 1,000,000 | `devmind-lc16k-abf-500m` | completed, step 3,815, held-out loss 1.9970 | `ffdb7a3b…96af733a` | [results/long-context-16k](results/long-context-16k/README.md#full-run-at-base-1000000) |
| Stage 2, 16,384 tokens, YaRN (not carried forward) | `devmind-lc16k-yarn-500m` | completed, step 3,815, held-out loss 1.9920 | `5d027e40…b936bb2c` | same record |
| Stage 3, 32,768 tokens | | not started | | |
| Chat tuning | | not started, no data yet | | |
| Preference tuning (optional) | | not started | | |
| Final evaluation and export | | not started | | |

The stage 2 checkpoint to continue from is `devmind-lc16k-abf-500m`. YaRN had
slightly lower loss and could not retrieve a fact from the start of a long
context; the record explains the choice.

What is kept, after a cleanup on 28 November:

- **Working copies.** The run store holds weights for the pretraining run and
  `devmind-lc16k-abf-500m` only. Both verified with `klab checkpoint verify`
  after the cleanup, at full resume level.
- **A second storage pool on the host** holds checksum-verified copies of all
  three final checkpoints, two earlier pretraining checkpoints (steps 25,775
  and 51,828, 28% and 57% of the budget) to restart or study the base model
  from, the run configs, launch scripts, probe outputs and the prepared
  16,384-token data. The YaRN full run's weights exist only there.
- **Records without weights.** The dead pretraining attempts and the short
  stage 2 arms (three position encodings, three seeds, 39 million tokens each)
  keep their run records, but their weights were deleted. The arms cannot be
  probed again; their results are in the long-context record.

The host keeps its own `RESUME.md` in the DevMind work directory with the
local paths and launch commands; this page has none.

## Before starting any run

Check each of these on the host; every one has stopped or damaged a run
before. The reasons are in [results/pretraining](results/pretraining/README.md).

1. The Level Zero driver package `libze-intel-gpu1` is at 26.27. Version
   26.40 hangs multi-card collectives. Maintenance that upgrades packages
   will move it.
2. Each of the four cards passes a copy test on its own before a multi-card
   launch.
3. After a reboot: the machine is headless, the render nodes are accessible
   to the training user, and the ZFS cache cap is still 8 GiB.
4. A changed kernel changes the runtime identity. Recovering or continuing an
   existing run then needs `--allow-runtime-drift`; a new child stage does not.
5. Free disk covers the run: about 3 GB of data and 30 GB of checkpoints per
   long-context run. The work volume had 675 GB free after the cleanup.
6. `lm-eval` loads in the interpreter that will run probes. `klab probe
   --config full` now refuses up front if it does not.
7. Nothing else reads checkpoints while training runs.
8. The dashboard and its sampler do not restart on their own after a reboot.

## What is left, in order

### 1. Close stage 2

- **Decide whether to look at the two short-needle misses.**
  `devmind-lc16k-abf-500m` missed 2 of 18 short-needle items at about 31
  tokens where every other checkpoint scored 18 of 18. It is within noise. A
  cheap check is `klab probe devmind-lc16k-abf-500m --vs
  devmind-pretrain-r3-a18 --config standard`, which also shows what the
  extension cost at short context against the pretrained model.
- **Add the raised base to the recipe.** The declarations still describe
  YaRN. The run was made from the composed stage 2 config with
  `klab config derive "$WORK/stage2.yaml" --set attention.rope_base=1000000.0
  --set attention.rope_scaling=null --output "$WORK/stage2-abf.yaml"`. Add a
  `context-16k` variant that says the same thing and link this record; do not
  edit `context-16k.yaml`, which the YaRN result was recorded against.

### 2. Stage 3: 32,768 tokens, 250 million tokens

Declared in [long-context-32k.yaml](long-context-32k.yaml); commands in
[post-training](post-training/README.md#long-context). Open points, none of
them measured:

- **Position encoding.** `context-32k.yaml` is YaRN at factor 8, which stage
  2 ruled out. The stage file suggests doubling the base again (2,000,000)
  with no scaling. Keeping 1,000,000 is the other candidate. Stage 2's main
  lesson was to run short paired arms and read retrieval before spending the
  full budget, so do that here: two or three short arms from
  `devmind-lc16k-abf-500m`, the same seeds, then
  `klab probe ARM --vs OTHER_ARM --config full`. At a 32,768-token window the
  `long_needle` and `kv_recall` cells of 65,536 and 98,304 characters (about
  20,000 and 30,000 tokens) come into range without a suite change.
- **Data.** A 32,768-token mixture with halved quotas was materialized on the
  host but has not been verified, prepared or used. Run
  `klab corpus verify-mixture` before `klab data prepare`.
- **Speed and memory on four cards are unknown.** One card measured 1,285
  targets/s at 22.1 GiB with optimizer state offload. Stage 2 ran four cards
  at about 8,300 tokens/s with SDPA attention and recomputation. Run
  `klab stage ... --through warmup` and read its memory before the real run.
- **Starting a child stage from a parent.** Stage 2 needed a local change to
  Lab and a `--promote` workaround to start from the flex-pretrained parent,
  and could not be staged or measured with `klab stage`. Lab now handles a
  child stage directly
  ([model-lab#752](https://github.com/supernovae/model-lab/pull/752),
  [#755](https://github.com/supernovae/model-lab/pull/755)): the config names
  its parent in `training.parent_checkpoint`, `klab stage CHILD.yaml --through
  warmup` runs the pilots from that parent, and `klab train` needs neither
  `--promote` nor a preflight waiver. None of this has run on the four cards
  yet; stage 3 is its first use, so move the trainer checkout to a main commit
  that includes #755 and rehearse the start first. The commit stage 2 ran on
  is kept on the Lab branch `local/promote-across-dense-attention-kernel`.
- **Count the release verification passes while staging.** Staging stage 2
  read the release three times. Later Lab work appears to fix that and it has
  not been re-measured (noted in Lab's rolling backlog).
- Use run ID `devmind-long-context-32k` or a name that states the encoding.

### 3. Chat tuning

Declared in [post-training/instruct.yaml](post-training/instruct.yaml). It
has no data. The sources, revisions and filters are listed in
[post-training](post-training/README.md#chat); they need downloading,
converting to Lab's conversation format and a `chat-paths.yaml`. The
question-and-answer set grounded in the `practice` and `reference` documents
does not exist yet and has to be written or generated. The stage composes the
32,768-token context, with the same position encoding stage 3 ends up using.

### 4. Preference tuning (optional)

[post-training/prefer.yaml](post-training/prefer.yaml). Needs pairs built
from the chat checkpoint's own passing and failing samples.

### 5. Check the result

- `klab probe RUN --config standard`, `klab compare RESULT --references`,
  `klab eval RUN`, and `klab bench` for HumanEval and MBPP.
- The held-back final probe split has not been read. Read it once, with
  `--config final`, for the checkpoint already chosen.
- Checks owed from pretraining: the four strata with no validation documents
  (notebooks, practice, reference, systems code), memorization on the repeated
  `practice` and `reference` strata, a full tokenizer audit, and whether the
  Engram tables help (`klab try` with `model.memory: none`).
- Loss continuity across the pretraining recoveries was never examined.

### 6. Export

`klab weights export` and `klab weights quantize`, see
[post-training](post-training/README.md#publish). The corpus was assembled
under a private-research rights policy, so what may be published is a
decision for the owner before anything is uploaded.

## Starting a session with an agent

Paste this, then add what you want done:

> We are resuming the DevMind model in kybern-workshop
> (`experiments/devmind`). Read `experiments/devmind/STATUS.md`, the two
> records under `experiments/devmind/results/`, and Model Lab's `AGENTS.md`
> before doing anything. Then read `RESUME.md` in the DevMind work directory
> on this host for local paths and launch commands. Confirm from fresh
> evidence that nothing is training, that the three checkpoints in the status
> table still verify with `klab checkpoint verify`, and go through "Before
> starting any run" item by item, reporting each result. Do not start
> training, delete anything or change a declaration until I confirm the
> plan. The next piece of work is the first unfinished item under "What is
> left".

Update the table and the list on this page whenever a stage finishes or a
decision is made, in the same pull request as its record.
