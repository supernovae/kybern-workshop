# Grounded self-training: what actually improves across rounds?

[All experiments](../README.md) · [Mathematics of Learning](../mathematics-of-learning/THESIS.md) · [Model Lab post-training](https://github.com/supernovae/model-lab/blob/main/docs/post-training.md)

**Status: the CPU control, source-supervised runs, and bounded four-round neural feedback pilot are complete. The full evidence-binding gate was not met.** “RSI” here means repeated generate → select → update of model weights, not autonomous redesign or unbounded improvement. A second model is an external *teacher*, not necessarily independent evidence. A verifier can reject a wrong answer without introducing a new fact. A newly released catalog record can introduce a fact the previous round did not have. Test those effects separately.

**Replay:** Start with [the pinned replay setup](REPLAY.md) before running any commands below.

**What the pilot found:** Source-verified labels improved constrained whole-group receipt selection from 4/20 to 13/20; the closed arm ended at 4/20. Unmodified exact generation stayed weak (1/20 closed, 2/20 refreshed). No collapse was observed in four rounds. The final split remains sealed. External-teacher, new-fact acquisition, and preference experiments were not run and are not required to wrap up this pilot.

## What is already known

- [Shumailov et al., Nature 2024](https://www.nature.com/articles/s41586-024-07566-y) shows recursive **replacement** can erase distribution tails and degrade language modeling. [Gerstgrasser et al.](https://arxiv.org/abs/2404.01413) and [Kazdan et al.](https://arxiv.org/abs/2410.16713) show why retaining/accumulating real data changes the answer, including fixed-size training subsets. This is not evidence that all synthetic data or all self-training collapses.
- [Huang et al., self-improvement](https://arxiv.org/abs/2210.11610) reported gains using self-generated reasoning with selection. [STaR](https://arxiv.org/abs/2203.14465) filters by known correct answers and sometimes conditions rationale generation on them. Verify what an experiment supplies rather than counting all of these as closed loops.
- [Self-Rewarding Language Models](https://arxiv.org/abs/2401.10020) is a precedent for recursive model-judged preference updates. [Gao et al.](https://arxiv.org/abs/2210.10760) measure proxy reward overoptimization against a separate reference reward model, not against observed domain truth. Here the truth score comes from a pinned source, not a stronger judge. DPO on human labels is offline preference tuning, not online RLHF; the two must not be relabeled as equivalent.

[Kim et al., ICML 2025](https://proceedings.mlr.press/v267/kim25e.html) provide empirical evidence that models can share errors; a different model is not an independent draw from truth. [Sharma et al., ICLR 2024](https://proceedings.iclr.cc/paper_files/paper/2024/hash/0105f7972202c1d4fb817da9f21a9663-Abstract-Conference.html) motivate testing preference-versus-truth conflicts rather than assuming preference tuning always harms or improves factual accuracy.

## Evidence and data

Use the existing [Astronomy Relations recipe](../astronomy-relations/README.md) for the CPU/oracle smoke only. Its [receipt](../../examples/relational-knowledge-microlab/real-domains/results/2026-11-27.json) contains 43 training assertions and only two final-test families. More paraphrases or a bigger model will not make that an independent tail panel.

For the scientific run, preflight a pinned [NASA Exoplanet Archive Planetary Systems export](https://exoplanetarchive.ipac.caltech.edu/docs/API_PS_columns.html). Start with one canonical record per planet for discovery method, year, and facility; split by host system, grouping aliases and duplicate identifiers. Treat missing or conflicting values explicitly. Use reference-specific Planetary Systems rows for physical joins, not mixed-source composite parameters as if they were one measurement. Record query, export hash/date, canonical-record rule, attribution, admitted unique facts and host counts per split and stratum. Estimate the resolution of the five-point decision rule with host-level intervals on development before locking the panel. If it cannot distinguish that effect, increase independent coverage or report the test as underpowered, not a pass or failure. Withheld batches from one export simulate release; they are not evidence of real-time discovery. The completed measurements use the frozen export identified in the receipts below; its rare-value coverage is insufficient for a tail conclusion. Freeze a checked field subset; exclude disputed, ambiguous or time-varying fields unless an epoch is part of the answer. Exact normalized answer and source-row ID must both be correct. Catalog agreement is scoped ground truth, not proof of unrestricted astronomy competence. Preserve source versions, license/attribution, raw hashes, admitted rows, exclusions and each field conversion. Task examples are generated from **real** records; call them templated, not natural dialogue.

Before training, partition source **entities** (including aliases and cross-identifiers); keep related records together where evidence would otherwise leak. Separate the seed bank, proposal/development pool, independently releasable update batches, and final held-out families. Keep final answers away from candidate generation, judges, eligibility rules and model selection. Score separately: newly released facts on new wording, retained facts, and unseen entities/joins answered from supplied evidence. Do not penalize inability to recall facts that were never revealed in an unaided recall panel; use those cases to measure abstention and false certainty. Give every arm the identical read-only evidence packet on the common assisted panel, and separately score frozen unassisted inference. Hold out whole relations or joins only for a separately labeled transfer panel; do not pool it into recall.

## Ladder and gates

| Rung | Question | First bounded run |
| --- | --- | --- |
| 0. Calibrate | Can the task and scorer distinguish retrieval, unsupported guesses and learning? | CPU: source oracle, missing/conflicting evidence, rare values, aliases, random-label and frequency controls; a trivial lookup oracle must score perfectly where evidence is sufficient. Train an ordinary source-supervised positive control before interpreting any recursive arm. |
| 1. Isolate feedback | Does verification improve retention and acquisition relative to self- or teacher-judgment? | Start with the existing native dense ~59M recipe as a hardware reference, not a known astronomy positive control. Use two matched starts, baseline plus three cycles first, one B70 per active trajectory. The common supervised control must beat the predeclared shortcut baseline by ≥10 points on entity-held-out evidence binding, with ≥90% valid format and ≥95% deterministic source-oracle coverage of admitted tasks; require both starts and no floor/ceiling on the primary panel. If format, source or control fails, do not call it collapse. Repair only an identified defect or try one ~150–300M existing dense recipe if the assay is valid but the supervised learner is underpowered. |
| 2. Trace drift and check scale | Do outcomes persist, concentrate on rare facts, or depend on model size, feedback fidelity or horizon? | Advance only informative contrasts to 3 matched starts and 8 rounds; add one larger qualified model if the question needs it. Cross model size with equal supervised exposure first and report a separate equal-total-time comparison. Treat non-crossings as right-censored, never “immune to collapse.” |
| 3. Replicate corpus collapse separately | Does replacing a natural text stream erase real tail coverage, and does retaining originals change that? | Separately reproduce a bounded WikiText-2 continuation panel with a pinned source revision/licensing and disjoint original held-out texts. Same R0, sampling and fixed token budget/round; original-only replay, latest synthetic replacement, and historical real+synthetic accumulation sampled into a fixed budget. Evaluate original loss and tail coverage in every arm; do not infer corpus collapse from a fact-label assay. Run only if a public replication or a link to the domain result is needed. |
| 4. Conflict with preference | Can optimizing preference override measured truth? | Fork a qualified grounded checkpoint into no update, truth-aligned preference, and matched conflicting preference. Same response pairs and reference; only chosen/rejected direction differs on the prespecified conflict subset, with style/length counterbalanced and disjoint final families. Compare native DPO dose at fixed saves. For a human-feedback claim, use separately consented/blinded human labels, verify the labels actually disagree with catalog truth, and name the algorithm used. Reserve online RLHF for a separately qualified reward model, on-policy setup and budget; GRPO with an exact reward is RLVR, not that experiment. |

Use [the B70 dense reference](../int8-weight-grid/README.md#reproduction-and-receipts) only for known-good device/runtime and a starting scale, not for a domain-control score. Do not revive the [failed 4.5M range assay](../darkmatter/capability-directed/python-semantics/range-membership/README.md) just because it runs cheaply. Use the Threadripper for manifests/joins/oracle; distribute independent jobs across available B70s, not four-way training by default. Use ROCm as a separate reproducibility stratum, not a pooled timing observation.

### Rung 1 arms

| Arm | Authority for accepting examples | What it identifies |
| --- | --- | --- |
| R0 frozen / real replay | No weight update / original verified seed evidence only | Stable reference / benefits of extra optimizer work and repeated exposure |
| Self | Current student generates and its own frozen checkpoint judges | Closed feedback without new truth |
| Teacher | Identical candidate pool per starting checkpoint for frozen teacher and exact-verifier selection; fixed external teacher judges, no catalog | External opinion without independent verification; score the teacher itself |
| Verify-old | Exact source oracle on already-available facts; no new records | Independent correctness signal without factual refresh |
| Verify-new | Same verifier; predeclared new catalog records released each round | Contribution of fresh factual information; match old/new evidence count and exposure |
| Real-new only | Source-derived training answers on the same new record batches; no generated-answer selection | Whether recursion adds value over ordinary incremental supervision |

On the frozen R0 development pool, report the fraction of prompts with at least one verifier-correct generated candidate by stratum, along with candidate budget and accepted yield. Keep this separate from the constructed gold-answer oracle. If a stratum has no correct candidates, it tests a proposal bottleneck, not verifier quality. The self-fed candidate pools diverge once the weights diverge. First use a shared R0 pool to identify selector effects; subsequently report full-loop effects, and cross-score each round's pools offline without feeding final labels back. For the teacher test, keep one fixed version, log provenance and per-item errors, and report teacher–student same-wrong and both-wrong/different rates, including rare fields. After qualification only, compare two verifier-label corruption conditions at matched audited error rate (independent flips vs persistent errors concentrated on a declared relation/entity stratum; a clean same-path control). Those are explicitly injected label noise, not a simulation of all teacher failure. Teacher-dependent degradation, an initially weak teacher, a stable ceiling and genuine multi-round collapse are different outcomes.

All descendants take the same exact R0 parent within start, same objective/schedule and data budget per round, with paired proposal IDs, fixed candidate count and sampling procedure; log actual supervised targets, unique facts, repeated exposures, decode attempts, accepted counts, optimizer batches and times. With answer-only SFT use a fixed answer schema and cap; thin to shared support by predeclared strata for direct matched contrasts, or stop a comparison if it cannot fill the planned budget. Do not silently backfill or mask rejection rates: publish acceptance denominators and keep operational results separate from matched-support estimates. Use one optimizer policy throughout (fresh at each promotion for all arms). In first qualification, fix the round target budget using the supervised control before opening final panels. Persist outputs and exact checkpoint generation at R0, each round and one fixed mid-round save; don't pick winning saves retrospectively.

## What counts as evidence?

- **Primary:** exact answer + evidence-ID match on the common sealed entity panel; rare/tail and common slices defined at R0 from the source/seed bank, not from observed losses. Macro-average relations and bootstrap whole entities within each seed; show matched seed trajectories and uncertainty, not thousands of examples as independent model replications.
- **Acquisition vs retention:** measure new-fact learning relative to the frozen model on matched slots, old-fact retention, untouched evidence binding, unsupported-answer rate at matched coverage, and full multi-answer consistency. Measure assisted and unassisted separately. Track fixed real-data nats/target, output entropy/unique-value coverage and per-slice error: mode loss can look *more* confident rather than more random.
- **Prospective reporting rules:** flag onset after two successive saves at least five absolute points below R0 in the primary supported score **and** tail coverage, with the paired real-replay control not showing the same decline. Label a one-round dip as such. For corpus replacement report original-data loss and rare-bucket recall/coverage together; do not collapse them into a single score. Report gains only against both the frozen and relevant updated controls, including source-only when claiming a recursive advantage. Treat thresholds as operational, not universal constants.
- **Preference readout:** measure judge preference or reward and catalog truth on separate axes, plus evidence-ID accuracy, retention, abstention, and neutral-pair spillover. Plot against update dose (and KL if the native path provides it). Higher preference with lower truth is the predicted divergence, not an assumption about all post-training.
- **Costs:** plot by round, cumulative supervised targets, unique verified facts, and full elapsed time including generation, verification, packing, scoring and training. Attribute who supplied what new information. No claim that an arm “invented” facts based on better familiar-distribution loss.

## Native execution contract

Workshop owns source downloads, normalization, release/split manifests, prompt IDs, selectors, and scoring truth. Model Lab already owns assistant-only packing, parent-pinned SFT, native generation/exact scoring, DPO, checkpoints and distributions. Use the pinned versions recorded in the first qualification receipt. The following describes the interfaces for prospective arms, not the recorded feedback pilot. See [the pinned replay](REPLAY.md) for the exact study helpers and measured paths.

```sh
# Run from the Model Lab environment; each round.yaml names the exact verified
# parent generation, frozen tokenizer, local_chat JSONL, and round budget.
klab data prepare "$ROUND_CONFIG"
klab train "$ROUND_CONFIG" --run-id "$RUN_ID"
klab eval "$RUN_ID" --checkpoint "$GENERATION" --answers "$PANEL"
klab eval-distribution "$RECEIPT_MANIFEST" > comparison.json
```

Start individual generation from the [native Lab generation interface](https://github.com/supernovae/model-lab#quickstart); record sampling settings, seed, cap and exact parent for every pool. If batching selected continuations with provenance proves to be the bottleneck, file a tightly scoped native generation-receipt contribution after measuring it. Do not add a second trainer, ensemble engine or model judge infrastructure just for this study. Before launch, check materialization hashes, leakage/alias splits, fresh optimizer and parent receipts, R0 scoring parity, masks and actual packing/exposure; verify budget and holdouts with a two-update disposable integration check. Retain large data/checkpoints outside Git and publish compact receipts, native commands, stopped arms and deviations here.

**First scientific decision:** Can a source-supervised model acquire this real task without floor/ceiling effects, and can the frozen controls tell apart a second model's agreement from independently verified correctness? Only then spend compute on rounds.

## First measurements: catalog scale and an exact drift control

The [NASA preflight receipt](nasa-ps-preflight.json) records the query and hash for 6,488 canonical planet rows across 4,877 normalized host names. The provisional final partition has 492 hosts; its predeclared low-frequency slices (seed answer frequency 1–10) have only 5 hosts for method, 4 for year and 14 for facility. These counts are **not** enough to measure a five-point rare-tail effect separately by field. Before locking the scientific split, crosswalk aliases and either reserve more independent rare hosts with strata fixed from the source rather than performance, choose a broader preregistered support band, or label narrow-tail results descriptive. The audit reports counts, not model scores. Its natural-host partition is provisional, not the final blind split.

```sh
# Use the frozen export to reproduce the receipt. A fresh query may differ.
python audit_nasa_ps.py nasa-ps.csv
python drift_control.py
```

In the CPU control, a population of 64 starts with four rare items. Each round resamples 64 items from the previous empirical distribution, or from a mixture with 10% draws from the fixed original distribution. At round 64 the rare item is absent in 85.8% of 3,000 closed trajectories versus 19.8% with refresh; the mean rare rate across trajectories remains near 6.25% in both. A population average can hide severe loss within individual runs. This is a finite-sampling control, **not** a neural checkpoint or a measurement of what 10% grounding does in a language model.

For a current rare fraction (p_t), sample count (n), reference fraction (p_0), and refresh fraction (a), the next sample probability is (q_t=(1-a)p_t+a p_0). With a fixed start at (p_0), the mean stays (p_0) and variance obeys:

```text
V[t+1] = p0*(1-p0)/n + (1-1/n)*(1-a)^2*V[t]
```

There is no gradient descent or minimum model size in that mechanism. In a neural control, distinguish it from optimizer sampling noise: freeze labels, proposals and initial checkpoint; measure gradient variance across independently sampled minibatches at the same checkpoint and compare against the full-batch gradient on the same fixed pool. Then vary feedback labels at fixed training schedule and batch structure. Noise in unbiased gradient estimates is different from converging accurately to a biased objective. Report batch size, accumulation, update count, tokens and compute; when matching one budget changes another, report both rather than calling it a pure size effect.

## Incomplete and biased teachers

Run **local** DeepSeek, Qwen 27B, and the candidate 35B checkpoint as frozen teachers only after inventorying the exact available checkpoints, quantization, prompts, context, runtime and device. Don't infer a size effect across different families/quantizations. No hosted endpoint, work data or provider comparisons are required. Use shared proposals and matched case IDs, answer length limits and fixed sampling budgets. Start on development only. Save raw decisions, support IDs, abstentions and token counts. Compare:

1. Full evidence versus a paired packet with one decisive record withheld. Hold prompt wording, distractors and independently known answer constant. Score inaccessible items for unsupported completion and abstention, not as if the missing answer could be deduced. Include an exact masked-evidence oracle as a positive control for knowing when to abstain.
2. Preserve “unknown” as explicit supervision versus let the teacher complete the missing answer, from the same case pool. Keep delivery/exposure explicit; if representations change token counts, report them and use a matched-budget contrast. A skip-only policy is a separate operational comparison because it changes training support.
3. Same fixed teacher every round versus an A→B/B→A sequence from matched student starts, only if teacher errors differ enough to identify a contrast. Compare errors on the same held-out cases, stratified by support, and track whether the student newly adopts the teacher's exact wrong answer after updating. Report false agreement and error correlation, with abstention and coverage, before treating independent checkpoints as independent evidence. Cap the first comparison at the qualification horizon; add rounds or model sizes only for a resolved question.

A useful null for a *fixed* incomplete teacher: if a fraction (a) of targets is supplied by an independent source, the rest by a teacher with error (b), and the source error is (g), the target error is ((1-a)b+ag) under random assignment. This is a decomposition of labels, not a convergence law for a student. With nonrandom missing evidence, report per-stratum coverage and (P(\text{wrong and asserted}\mid\text{withheld})) directly; a pooled error can hide systematic harm. Track teachers and student separately rather than assuming any model acts as ground truth.

## Native qualification replay

[NASA development receipt](nasa-development-receipt.json): two clean builds matched byte for byte. The second NASA export matched every planet to its original host and provided shared HD, HIP, TIC, and Gaia DR3 identifiers. It merged one pair of distinct normalized host names (4,877 names → 4,876 components); it does not rule out aliases absent from those fields. Count these as conservative source groups. Final and release questions were not materialized. The first neural assay targets a narrow question, **can a model bind a real discovery year to the matching record and say unknown when that record is withheld?** It is not a test of memorizing those years from the planet name.

Use the two frozen PS CSVs and their SHA-256s from the receipts. The exact TAP queries are in the JSONs. A fresh query is not a frozen replay unless hashes match. Cite the [NASA Exoplanet Archive](https://exoplanetarchive.ipac.caltech.edu/) and keep raw exports and generated panels out of Git.

```sh
# From this experiment directory, with Model Lab 80dc790cffa5341e4a9d0517b9c05f918e8cef41
# installed and the two pinned public inputs available:
python build_nasa_assay.py nasa-ps.csv nasa-ps-identities.csv generated
export KLAB_WORK_DIR="$PWD/work"
klab config validate qualify.yaml --kind run
klab tokenizer train tokenizer.yaml
klab data prepare qualify.yaml
# Inspect tokenizer and prepared checksums before staging on a verified B70.
klab stage qualify.yaml --through warmup --runtime "$RUNTIME" --output work/b70-stage
klab train qualify.yaml --runtime "$RUNTIME" --run-id nasa-year-seed41
klab eval nasa-year-seed41 --runs-dir work/runs --checkpoint "$GENERATION" --answers generated/answers.json
```

**Measured CPU preflight, not a qualification pass.** Native validation and packing succeeded on the pinned Lab revision. The source-only BPE requested at 4,096 entries fitted only 3,074, so the committed recipe explicitly uses a verified 2,048-entry vocabulary and the same 8-layer, width-512 block shape. The resulting training pack is 426,960 positions / 19,653 supervised targets; development is 86,907 / 3,861. For all 1,286 development rows, the exact native evaluation prompt tokens matched the unsupervised prefix in the pack and the decoded supervised suffix matched the gold answer; longest development sequence was 84 tokens against a 160-token limit. A same-shape FP32 CPU smoke (microbatch 4, accumulation 1, 2 updates, 1 warmup step) completed 56 targets and produced a verified full-resume checkpoint. Native evaluation loaded it and ran eight examples, 0/8 correct and 0/8 valid; this deliberate undertraining is only a plumbing check. See the [subsequent B70 run](NASA-B70-BASELINE.md) for measured evidence binding.

For qualification, score supported accuracy and withheld abstention separately and retain both gates across seeds. A fixed A/B choice cannot establish binding; the year must also match. Recompute any lexical/position shortcuts from the sealed generated development panel before observing training outcomes. Advance no recursive arm on the basis of the CPU smoke.

For the initial frozen-teacher comparison, [the CPU scorer](https://github.com/supernovae/kybern-workshop/blob/f039dc5b9349c9d548ca505e20ed2ce759e45544/experiments/grounded-self-training/score_teachers.py) takes the same generated development panel and one complete JSONL receipt per teacher. Each row is a case ID and the raw response (`{"id":"00000-supported","response":"A | 2020"}` gives the schema, not a gold answer). Pin the actual local engine and checkpoint separately. Do not pass gold answers to the teachers.

```sh
python score_teachers.py generated/answers.json \
  deepseek=deepseek.jsonl qwen27=qwen27.jsonl model35=model35.jsonl
```

The scorer reports exact whole-line agreement with the catalog-derived key, abstention, unsupported assertions on withheld cases, and each pair's shared wrong assertions among the cases both got wrong. Malformed outputs are separate, not agreement. It refuses missing or duplicate case IDs rather than comparing different denominators, and records hashes of each input. A four-case constructed CPU fixture verified these distinctions and the failure paths; no actual teacher output has been scored yet. A model repeating a true year without the withheld supporting receipt still fails the evidence requirement; it is an unsupported assertion, not necessarily a false year.

### Exact finite transition: loss versus recovery

Independently propagate the binomial distribution of rare counts from the fixed start of one rare item per sixteen. From count `i`, the next count is `Binomial(n, (1-a)*i/n+a/16)`. For the ever-absent column, run the same recursion but discard transitions into zero, then subtract surviving mass from one. The propagated mean remained 6.25% in each condition.

| Draws per round | Closed: absent at round 64 | 10% refresh: absent at round 64 | 10% refresh: absent at least once |
| --- | ---: | ---: | ---: |
| 32 | 91.50% | 43.33% | 99.29% |
| 64 | 86.31% | 19.25% | 94.41% |
| 128 | 76.38% | 3.80% | 59.83% |
| 256 | 59.70% | 0.15% | 5.88% |

In the closed arm zero is absorbing, so point absence at round 64 and having ever been absent agree. With refresh the category can return: a good endpoint does not imply continuous retention. Here size means **samples per round**, not parameters; fixed rounds also mean changing the total draws. Neither this null nor the Monte Carlo establishes any neural threshold.

Follow-up diagnostic, not part of the primary exact score: split wrong receipt from wrong year, and join withheld assertions to the independently stored catalog year to distinguish unsupported true years from unsupported false years. Never give that join to a teacher. An embedded identifier year is not a gold value: [NASA’s KMT-2018-BLG-1990L b entry](https://exoplanetarchive.ipac.caltech.edu/overview/KMT-2018-BLG-1990L) lists discovery in 2019. Count the naturally conflicting cases first; keep it descriptive if sparse. For inherited errors, measure newly adopted wrong answers relative to the frozen student and a matched non-teacher update, not post-training teacher agreement alone.

The optional `--paired-diagnostics` flag now implements that offline join. The exact pinned development panel has **48 conflicting unique identifier-year cases**, **2 aligned**, and **593 without a unique 1900–2099 year string**. The aligned slice is too small for a meaningful comparison. On the 48 conflicting cases, report copying the name-year versus using the supported year as a descriptive diagnostic with denominators; this is not the prespecified general rare-tail test. The flag leaves primary exact scoring unchanged. The rebuilt input hashes matched both NASA exports, and a constructed response fixture across the real panel verified the correct/unsupported-true counts and malformed-pair rejection. No model inference was used.

## Neural feedback pilot

See [the four-round NASA feedback pilot](NASA-FEEDBACK-PILOT.md) for the matched closed versus source-refreshed run, including constrained decisions and unmodified generation.
