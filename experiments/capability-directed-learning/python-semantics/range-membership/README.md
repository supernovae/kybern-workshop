# Range membership: answerability before contrast selection

Separate follow-up to the [matched pilot's training-format diagnostic](../diagnostic-24576m-status.md#training-format-control-separates-recall-from-transfer). Both original checkpoints could answer 12/12 sampled seen range lessons in their respective training syntax, but neither completed a fresh range flip under the diagnostic's shared ranking format. This fixture makes training and evaluation use the same prompt. It does not rerun or revise the original pilot.

## Frozen CPU fixture

The historical generator used CPython 3.14.4. The two independent runs on the 5900X matched byte-for-byte. The fixture receipt SHA-256 is 034184bc258937462e1fabc1f285bd8b5c73aab4a401c3877a35ce7e671f7909.

| Split | Distinct range families | Literal answers | Purpose |
| --- | ---: | ---: | --- |
| Train candidate pool | 192 | 1,536 | Direct range membership; not a delivered training mixture |
| Seen recall | 16 from train | 128 | Prove exact common-format answer generation on admitted examples |
| Development | 32 | 256 | Direct membership on new ranges |
| Final, near | 64 | 512 | Direct membership on independently held-out ranges |
| Final, hard | 64 | 512 | 32 reversed and 32 reverse-sliced families, scored separately |

Every family is balanced between True and False. A second integer-based oracle agrees with CPython on all 2,816 distinct items. The split rejects repeated starts and exact member-set duplicates, including reverse equivalents. Signed steps, number widths, both edges, in-bounds off-stride values, and out-of-bounds stride matches are represented. This is an unseen-family split, not a claim of no shared numbers or no overlapping intervals. The fixture intentionally excludes empty ranges and unit steps.

Training records are the prompt plus a bare Boolean literal and newline. Eval sends the identical prefix without its answer. No choices or edit labels are shown during free generation. Both existing tokenizer candidates preserved prompt/answer/newline boundaries and gave True/False equal continuation length on every probed row. Model Lab's answer-panel reader accepted all four derived panels. The [artifact index](../historical-artifacts.md) catalogs the historical generator and format audit. Never feed final files or answer metadata into training.

## Scoring and next decision

Count exact free generation, strict all-three flip/preserve accuracy, and all-eight-family correctness. Triplets within each family reuse items, so report model-seed results individually and use the family, not triplet, as the resampling unit. The four answer patterns are balanced: a fixed answer or position-only sequence cannot exceed 25% exact triplets. The bounds-only and stride-only rules get 384/512 and 448/512 near individual answers, and 169/512 and 320/512 near triplets; both get 0/64 full families. Single-answer accuracy alone is therefore not a useful abstraction claim. Report the three negative categories and the two hard subgroups separately.

Before comparing lesson selection, qualify free generation on the seen controls in a small, separate same-format run. Confirm each scored seen example was delivered, compare with an expression-removed baseline, and inspect malformed output vs correctly formatted but wrong answers. Keep both final splits sealed during development. If the control fails, fix answer production before comparing generalization; report the failure instead of assuming model capacity is the cause.

Once that control passes, select targeted contrast sets and a diverse legal-edit baseline from the same frozen executable pool. Match training seed, initialization, objective, serialization, background at physical batch positions, exact target count, answer balance, and available numeric/length strata. Audit actual flip/preserve coverage rather than labeling every edit as contrastive. Matching the delivered rows exactly would test ordering, not selection. Publish no comparison until the frozen boundary, actual exposure, and background isolation have been checked.

This section records preparation. The two controls below ran afterward; neither changed the larger plan.

## First recall control: valid output, no reliable recall

Seed 41 trained from scratch on the 5900X ROCm runner (4,524,800 dense parameters, all-token next-token loss, 256 updates, 524,288 supervised targets). The corpus replayed only the 128 fixed seen cases; development families entered validation only. The physical batch-order audit found all 128 complete prompt/answer/newline records, 68–94 times each, in just the first 128 updates. Terminal checkpoint verification passed. Both final panels remained unopened by the model.

| Terminal checkpoint | Exact | True recall | False recall | Invalid or capped |
| --- | ---: | ---: | ---: | ---: |
| 128 actual seen prompts | 64/128 | 64/64 | 0/64 | 0 |
| 128 expression-removed prompts, matched token length | 64/128 | 64/64 | 0/64 | 0 |
| 256 new direct development prompts | 128/256 | 128/128 | 0/128 | 0 |

All three panels returned True on every item. Development therefore had zero strict triplets and zero complete families. For comparison, the development bounds-only rule gets 192/256 individual answers and 83/256 triplets; the stride-only rule gets 224/256 and 160/256. Neither heuristic passes a full family.

This failed the preregistered 90%-per-label recall control. It was not a newline or malformed-answer failure. Scoring the two equally long answer candidates on seen prompts mostly preferred one label at a time: True for all cases at steps 64 and 256; False for 111/128 with 17 ties at step 192. At step 256, the mean True-vs-False score was very similar for true cases (0.139) and false cases (0.134). This neither establishes absence of semantic information nor makes the current contrast-selection comparison interpretable.

**Next:** try a same-scale answer-supervised positive control before any new contrast arm. Verify packing retains the identical prompt, Boolean and stop, with the loss mask on answer tokens instead of the surrounding repeated text. Keep the two final panels untouched. This proposed diagnostic changes objective and packing; a pass would establish answerability, not by itself isolate the cause of the first failure.

Evidence hashes: terminal weights receipt 84e17aceef335e41ee6ca70ba3952a14a6f8716966f1264e394077f42fab17a5; physical delivery 0ca3147d89c86ed3c8d51cfe11973cfcec000857e71e036a7d1cabeb75fd8105; preterminal and terminal candidate diagnosis 1ce678e9a1b17c5b9dc72d7e5138356c36b73d790bbcf53661cd5cf3e26da2ed. No contrast-selection run was started.

## Answer-supervised control: the default flipped, recall did not improve

The second seed-41 run retained the 4,524,800-parameter model, tokenizer and exact prompt/answer strings. It used native isolated assistant-only packing instead of the prior concatenated all-token stream. Across 256 updates there were 524,288 nominal packed positions, including padding, and 3,072 supervised targets: one Boolean, newline and EOS per row. The physical sampler audit confirmed eight complete exposures per seen case, 512 True and 512 False answer targets, no loss on the prompt or padding, and matching validation boundaries. The terminal checkpoint verified.

| Terminal panel | Exact | True recall | False recall | Invalid or capped |
| --- | ---: | ---: | ---: | ---: |
| Seen | 64/128 | 0/64 | 64/64 | 0 |
| Seen, expression replaced at equal token length | 0/128 | 0/64 | 0/64 | 128 stopped without a Boolean |
| Direct development | 128/256 | 0/128 | 128/128 | 0 |

All intact prompts got False. Direct development again got 0/256 flip/preserve triplets and 0/32 complete families. Changing both packing and the objective prevents attributing the change of default to the answer mask. Likewise, responding differently to a prompt with its expression removed is not evidence of learning membership. An 8-exposure isolated run does not rule out stronger answer-focused training.

**Disposition:** close the small radius of this range-format sweep; keep both final range panels sealed. We do not have a passing positive control for range, so don't treat this outcome as a test of contrast selection. To test contrast selection without another templating detour, use a task with replicated exact recall and headroom on difficult unseen cases. A candidate is the [spaced requested-index control](../../iterator-state/README.md#answer-changing-pair-proximity), which had 126/128 and 128/128 seen, but 50/96 and 41/96 on renamed plus novel values. A new selection comparison must not silently retest proximity or treat those earlier development results as final.

Evidence hashes: terminal weights receipt 86072bc522a5ebfc7d760f00fcf7a46eec9451c9c7c95715f808ed53d6e46a84; packed mask and delivery 4c8205cd0d2735504391f460a90d8ef02c46b872438511cce4ea67bc95dcb515; aggregate ad0df94d6178f7b783b12074e22c1467d01e19ab6185fd50717694fa5582d173. No new contrast selection run was launched.
