# After pretraining

Each stage starts from a checkpoint named in `training.parent_checkpoint`.
The child loads the parent's weights and starts a fresh optimizer and
schedule. It keeps the tokenizer and model shape; the long-context stages
raise `model.max_seq_len` and adjust RoPE. Later stages should use the context
configuration selected for their parent.

## Long context

Pretraining stays at 4,096 tokens. Two short stages then lengthen the context,
each from the one before: 500 million tokens at 16,384 (stage 2) and 250
million at 32,768 (stage 3). Stage 2 has been run; stage 3 has not
([status](../STATUS.md)).

**Data.** Copy `corpus/long-context-mixture.template.yaml`, fill its four
`${...}` values as for the pretraining mixture (the same family inventory file;
`derive-family-inventory` has already written it), and materialize it:

```sh
klab corpus materialize-mixture "$WORK/long-context-mixture.yaml" \
  --output "$WORK/long-context-mixture"
klab corpus verify-mixture "$WORK/long-context-mixture.yaml" \
  --output "$WORK/long-context-mixture"
```

It keeps pretraining's stratum shares, which Lab requires, and starts every
document of 4,096 tokens or more on a row of its own, so long documents fill
whole rows in order while shorter text packs around them. The receipt's
`row_layout` gives, per stratum, how many rows belong wholly to one long
document. Lab cannot yet select or upweight long documents, so that share is
whatever the corpus holds; if it is small, the stages mostly train long rows
of packed short documents, and the long-context measurements below will show
it. Copy `long-context.paths.example.yaml` to `$WORK/long-context-paths.yaml`
and fill it in from the receipt.

**Stage 2.** Set `training.parent_checkpoint` in a copy of `long-context.yaml`
to the pretraining run directory, then:

```sh
klab config compose "$WORK/long-context.yaml" model="$R/model.yaml" \
  attention="$R/attention.yaml" "$R/context-16k.yaml" "$WORK/paths.yaml" \
  "$WORK/long-context-paths.yaml" --output "$WORK/stage2.yaml"
klab inspect "$WORK/stage2.yaml"
klab data prepare "$WORK/stage2.yaml"
klab stage "$WORK/stage2.yaml" --runtime b70-xpu --through warmup \
  --output "$WORK/stages/long"
klab train "$WORK/stage2.yaml" --runtime b70-xpu --run-id devmind-long-context \
  --require-prepared --stage-bundle "$WORK/stages/long"
```

About 2.5 days on one card at the measured 2,348 targets/s, less on two.

**YaRN or a larger RoPE base.** Stage 2 uses YaRN. Before committing its full
budget, compare it with a larger RoPE base (`long-context-abf.yaml`) as two
`klab try` arms from the same pretrained parent on a shortened budget. 50
million tokens is about 6 hours per arm on one card:

```sh
klab config derive "$WORK/stage2.yaml" --set training.max_tokens=50000000 \
  --set training.max_steps=382 --set optimizer.decay_steps=382 \
  --set optimizer.warmup_steps=20 --output "$WORK/stage2-short.yaml"
klab try "$R/long-context-abf.yaml" --vs "$WORK/stage2-short.yaml"
```

Then compare the arms the way Lab's
[context extension guide](https://github.com/supernovae/model-lab/blob/main/docs/evaluation.md#comparing-context-extensions)
describes: held-out loss by position on a long-document panel, and
`klab probe TRY_ID --vs BASELINE --config full` for `long_needle` retrieval at
each length and the short-context probes that show what the extension costs.
Train the full stage with whichever wins; it is one comparison on one seed, so
record it as such.

The comparison is recorded in
[results/long-context-16k](../results/long-context-16k/README.md). Over three
paired seeds YaRN had 0.7% lower held-out loss and could not retrieve a fact
from the start of a context of 10,000 tokens or more; base 1,000,000 retrieved
at every length and depth. The full stage 2 was rerun at base 1,000,000 and
finished with 0.25% higher held-out loss than the YaRN full run and retrieval
across the window. The declarations here still describe YaRN.

### Stage 3: 32K rehearsal

Stage 3 is unstarted. On the next approved resume, reuse the materialized
32,768-token mixture if it verifies. On a fresh host, copy the long-context
mixture with `row_tokens: 32768` and halve every quota to preserve the shares.
In either case, use a dedicated output and paths binding for the 32K mixture.

1. Use a Model Lab checkout containing
   [`1316ee08`](https://github.com/supernovae/model-lab/commit/1316ee08ca8727c15c4c156445579ea708f69631)
   ([#755](https://github.com/supernovae/model-lab/pull/755)). The CPU regression
   test loads the configured parent in both pilots and trains from the stage
   bundle. The old checkout needed a `--promote` workaround. Keep the actual
   Stage 2 trainer revision (`e0bbbb0c`) with the historical record.
2. Set `training.parent_checkpoint` in a local copy of
   [long-context-32k.yaml](../long-context-32k.yaml) to the verified
   `devmind-lc16k-abf-500m` checkpoint (RoPE base 1,000,000, step 3,815,
   manifest `ffdb7a3b…96af733a`). Record the full manifest digest from the
   checkpoint verification. Compose the candidate as above, with 32K rows,
   the intended four-device layout, and no RoPE scaling. Keep the checked-in
   YaRN declaration as a reference; the live candidates are bases 1,000,000
   and 2,000,000.
3. Verify the mixture and prepare the composed config, then rehearse only
   through warmup. Use the real four-B70 settings for this measurement and
   confirm the bundle reports all four devices and the expected parent.

```sh
klab corpus verify-mixture "$WORK/long-context-32k-mixture.yaml" \
  --output "$WORK/long-context-32k-mixture"
klab data prepare "$WORK/stage3.yaml"
klab stage "$WORK/stage3.yaml" --runtime b70-xpu --through warmup \
  --output "$WORK/stages/long-32k"
```

The paths above are examples; use the local bindings from the host handoff.
Save the verification output and stage receipt. In the Stage 3 record, write
down the Lab SHA, parent digest, device layout, effective attention kernel and
precision, peak memory per card, and measured targets/s. Track release
verification separately across mixture verification, preparation and staging:
for each command record elapsed time, receipt hits versus full reads, and
logical bytes read if measured. Stage 2 read the 764 GB release three times.
[#755](https://github.com/supernovae/model-lab/pull/755) did not re-measure that
path; report which passes were avoided and leave unknown counts as unknown.

A successful rehearsal establishes that the configuration starts on the four
cards. It does not choose a RoPE base. Compare short paired arms from the same
parent with matched seeds, data, target budgets and probe precision. Read
retrieval by depth, multi-key recall and short-context results before choosing
a base for the 250M-token run. Link the rehearsal and comparison from
[STATUS.md](../STATUS.md#2-stage-3-32768-tokens-250-million-tokens).

## Chat

For chat tuning, compose the context configuration selected by Stage 3 in
place of the example `context-32k.yaml` if a different variant wins.

`instruct.yaml` tunes on conversations rendered with the ChatML template, with
only the assistant's replies as targets. Lab reads conversations as JSONL
(`local_chat`, [format](https://github.com/supernovae/model-lab/blob/main/docs/post-training.md#conversation-data))
and [converts](https://github.com/supernovae/model-lab/blob/main/docs/datasets.md#convert-chat-instruction-and-multi-field-rows)
chat, instruction and multi-field datasets into it. This stage has no data yet.

Recommended sources, all checked on the Hub on 2026-11-12:

| Dataset | Revision | License | Use |
| --- | --- | --- | --- |
| `HuggingFaceTB/smoltalk2` (`SFT`) | `fc6cc2103c066455aade5d7fbb346039ae36ca5e` | per subset | The Qwen3 and DeepSeek-generated subsets. Skip the OpenHermes subset and the summarization subset. |
| `nvidia/OpenCodeInstruct` | `8f3ba5bafe4d6e8db46082cf7ae6741bc370604d` | CC-BY-4.0 | Rows whose unit tests all pass (`average_test_score == 1.0`) |
| `bigcode/self-oss-instruct-sc2-exec-filter-50k` | `356bb069eee815daa6e23e9a282eeefe1490ad44` | ODC-By | Execution-checked Python tasks |
| `bigcode/commitpackft` | `fc56fe33c030c6daa414c2b112c932b8eed085e6` | MIT | Real commits as edit instructions |
| `OpenAssistant/oasst2` | `179dd21fc55192153d94adb0e0ce8f69e222bf75` | Apache-2.0 | English, top-ranked replies only |
| `Agent-Ark/Toucan-1.5M` | `0df3cf37f2abefb380370cfb02eabea2a35ae782` | Apache-2.0 | A small sample for tool use |

Tool calls are written into the transcript as text by Lab; nothing in the
exported template or `klab serve` handles tools yet.

This is also where the engineering-practice material should do most of its
work: a few tens of thousands of question-and-answer and summarization
conversations grounded in the `practice` and `reference` documents. One percent
of pretraining gives a model this size the vocabulary; it will not recall the
content reliably without this.

```sh
klab config compose "$R/post-training/instruct.yaml" model="$R/model.yaml" \
  attention="$R/attention.yaml" "$R/context-32k.yaml" "$WORK/chat-paths.yaml" \
  --output "$WORK/instruct.yaml"
klab data prepare "$WORK/instruct.yaml"
klab data budget --prepared-root "$PREPARED" --config "$WORK/instruct.yaml" \
  --passes 2 --output "$WORK/instruct-budget.yaml"
klab train "$WORK/instruct-budget.yaml" --runtime b70-xpu --run-id devmind-instruct
klab chat devmind-instruct --message 'Write a function that parses an ISO 8601 date.'
```

## Preferences (optional)

`prefer.yaml` runs direct preference optimization on one device. No public
preference set is both clean and about code. The practical source is the model
itself: sample the instruct checkpoint on the execution-checked prompts, run the
shipped tests, and pair a passing reference (chosen) with a failing sample
(rejected). `nvidia/When2Call` (`train_pref`, CC-BY-4.0) adds pairs about when
not to call a tool.

## Check the result

```sh
klab probe devmind-instruct --config standard
klab compare RESULT --references
klab eval devmind-instruct
```

Probes cover held-out loss, calibration, recall and four multiple-choice tasks.
[`klab bench`](https://github.com/supernovae/model-lab/blob/main/docs/probes.md#code-benchmarks-klab-bench) runs HumanEval and
MBPP in a sandbox. Nothing yet checks this corpus for copies of their problems.

## Publish

[`klab weights export`](https://github.com/supernovae/model-lab/blob/main/docs/post-training.md#export-for-hugging-face) writes a
Hugging Face directory; a model with n-gram memory is exported with Lab's
modeling code. [`klab weights quantize`](https://github.com/supernovae/model-lab/blob/main/docs/post-training.md#quantize-weights)
writes int8 or int4 weights for serving; training keeps FP32 weights and
optimizer state.
