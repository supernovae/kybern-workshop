# Conditional memory and factual recall

**Scope:** Engram-style hashed n-gram memory, controlled cue-to-value learning, and distinguishing memory behavior from model-wide validation loss. These notes help choose a test. They set no universal recall threshold or training budget.

<a id="engram-reads"></a>
## MEM-001: The table moved. Can the model use it?

**Published evidence.** [DeepSeek Engram](https://arxiv.org/html/2601.07372v1) shows the utility of learned local features in large models trained on 262B tokens, not that a row is a literal fact slot. [Frozen Memory Is Not Enough](https://arxiv.org/html/2608.17050#S4.SS4) compares transferred with random and disabled memory and finds task-dependent answer support. [EngramEdit](https://arxiv.org/html/2610.10533v1) deliberately fits selected rows in a pretrained model. [Memory Grafting](https://arxiv.org/html/2605.20948) builds frozen payloads from a donor model and trains a reader. These separate writing from reading; neither proves ordinary pretraining automatically writes usable facts in a small from-scratch model.

**Locally observed.** [Phase 3B](../../experiments/sparse-memory-ablations/phase3b-device-engram-audit.md) traced a frozen device table to the gradient path, not dense AdamW decay. [Phase 3C](https://github.com/supernovae/kybern-workshop/pull/181) verified repeat counts and that the repaired rows moved. It did not show useful factual recall. Whole-row shifts also affect random initial features, so a shift on its own cannot identify learned content. The [Phase 3D reader control](../../experiments/sparse-memory-ablations/phase3d-device-engram-reader.md) measured a delivered signal with the gate held constant, but its attempted value encoding did not qualify even on the fitting tags.

**Cheapest next check.** Keep the trunk, reader and PKM fixed. Supply known payloads for a small set of isolated addresses. Compare correct payloads, reciprocal swaps, an equal-size sham, and memory off; test tags kept out of payload fitting. An exact key-value map provides a scoring sanity check. If the output follows the swapped payload on both cues, the reader can use such a payload under those conditions; investigate the normal training write or address path. If it does not, check address binding, scale and reader sensitivity before spending more training tokens. An injected payload is a positive control, not evidence of joint training success.

<a id="factual-ranking"></a>
## MEM-002: Better loss, but the model still guesses

**Published evidence.** [BEAR](https://aclanthology.org/2024.findings-naacl.155/) compares the likelihoods of true and alternative statements. [Hertel's independent adaptation experiments](https://tatehertel.com/research/engram) found lower perplexity without measurable improvement on the tested downstream benchmarks. That report fine-tunes existing models and is not a factual readout study.

**Locally observed.** The [Phase 3C checkpoints](https://github.com/supernovae/kybern-workshop/pull/181) did not yield reliable cue-specific ranking even when alternatives were controlled. Disabling PKM lowered loss on the true answer but did not reliably improve its margin over the foil. General loss, value loss, and preference for the correct value answer different questions.

**Cheapest next check.** Use two candidates of the same length, matched as closely as possible for token frequency. Make each candidate the correct value for one cue and the foil for the other. Report first-token margin, complete continuation margin, both-cues-correct count, and ordinary generation separately. Score each continuation under its own prefix. A constant answer preference cannot pass both cues. If ranking works but generation does not, inspect output competition or formatting before changing training. If ranking also misses, stop calling the gap a decoding problem.

<a id="exposure-retention"></a>
## MEM-003: Did repeated exposure teach, stick, or transfer?

**Published evidence.** [Chang et al.](https://arxiv.org/html/2406.11813v2) measure acquisition soon after exposure and later forgetting in continued OLMo pretraining; paraphrased repeats often held up longer than duplicates. [Allen-Zhu and Li](https://arxiv.org/abs/2309.14316) use controlled biographies to separate storage from extraction and show the value of varying how facts are expressed. Neither establishes a repeat threshold for a newly initialized hybrid model.

**Locally observed.** [Phase 3B](../../experiments/sparse-memory-ablations/phase3b-device-engram-audit.md) showed why intended counts are not seen counts. [Phase 3C](https://github.com/supernovae/kybern-workshop/pull/181) audited actual packed exposure. Its saved checkpoints were regularly refreshed, so they cannot measure retention after a scheduled gap.

**Cheapest next check.** Audit cue and answer survival in packed trainer order, including first and last exposure and whether repeats share an update. Hold fact count, target-token budget and immediate address suffix fixed. Change only time between exposures or variation outside that suffix. Score before the exposure, immediately after it, and after a matched gap, with both seen forms and disjoint variants. Run the two changes separately if you need to know which one helped.

<a id="cheap-escalation"></a>
## MEM-004: Should I buy more scale for this?

**Published evidence.** [Ye, Feldman and Talwar](https://proceedings.mlr.press/v306/ye26e.html) found that skewed frequencies can depress fact accuracy and that targeted data pruning helped a 110M-parameter GPT-2 remember more facts under their setup. This supports testing a smaller, balanced fact bank. It does not tell us how to size DarkMatter's Engram or PKM or what will work in its corpus.

**Decision order.** Verify the exact exposures and live updates. Establish a positive reader control. Check cue-specific ranking and retention, then work toward generalization or higher load one variable at a time. A null result before a positive control is a reason to narrow the diagnosis, not a reason by itself to buy more capacity or to rule it out. Mark local single-seed results as such.
