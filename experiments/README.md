# Workshop experiments

[Workshop home](../README.md)

Start with a question, not a model family. Each row below points to a top-level directory under `experiments/`; open its README for the question, the exact source declarations, native commands, and results.

## Research studies

| Experiment | Question |
| --- | --- |
| [Mathematics of Learning](mathematics-of-learning/README.md) | Which acquisition and learning choices help on reproducible small worlds? |
| [Logical holdout for two-hop lookup](lookup-logical-holdout/README.md) | Does a matched model transfer to unseen rule pairings, and does ordinary validation detect the gap? |
| [INT8 weight-grid training](int8-weight-grid/README.md) | Can native weight-grid updates match BF16 quality, and can native INT8 compute save B70 time? |
| [Grounded self-training](grounded-self-training/README.md) | When do recursive updates drift, retain knowledge, or improve against independent evidence? |
| [Sparse-canary qualification](sparse-canary-qualification/README.md) | Can ordinary training acquire both sparse canaries on held-out combinations? |
| [Checkpoint receipt binding](receipt-binding/README.md) | Can the model select the requested checkpoint when receipts disagree? |
| [Explicit receipt pointer](receipt-pointer/README.md) | Can the model use a supplied row pointer when receipts disagree? |
| [Receipt ID representation](receipt-ids/README.md) | Do simpler IDs or putting the query first rescue unmarked receipt matching? |
| [Answer-changing coverage](answer-changing-coverage/README.md) | Can a different correct answer outperform a harmless surface change on revisited examples? |
| [Receipt-pointer allocation](receipt-pointer-allocation/README.md) | Do more decisive examples accelerate an already learned pointer rule? |
| [Receipt-pointer width](receipt-pointer-width/README.md) | Can a narrower core learn the same behavior at a matched target budget? |
| [Receipt-pointer shape](receipt-pointer-shape/README.md) | How does trading depth for width affect pointer acquisition at nearly fixed parameters? |
| [Receipt-pointer selectivity](receipt-pointer-selectivity/README.md) | Can the model answer supported cases and abstain only when the available receipts disagree? |
| [Receipt-pointer composition](receipt-pointer-composition/README.md) | Can two typed verdicts be combined when one branch is indeterminate? |
| [Receipt OR adaptation](receipt-pointer-or-adaptation/README.md) | Can one supervised update teach a new typed rule without losing existing decisions? |
| [Stored and current evidence precedence](receipt-live-override/README.md) | When should a system use stored facts, honor a valid override, or decline? |
| [Arithmetic grouping qualification](arithmetic-grouping/README.md) | Can an ordinary learner qualify before testing a redundant operation-order bit? |
| [Modular addition qualification](modular-addition-qualification/README.md) | Can exact output distinguish table memorization from learning an arithmetic rule? |
| [Lookup learning order](lookup-learning-order/README.md) | Cross saved starting weights with example order and measure time to reliable held-out execution. |
| [Lookup batch grouping](lookup-batch-grouping/README.md) | Compare placing related examples together versus distributing them across matched optimizer windows. |
| [Two-batch optimizer order](lookup-local-order/README.md) | Does a local order swap change scores, and does frozen-gradient AdamW explain the change? |
| [Cue-layout coverage](cue-layout-coverage/README.md) | Test whether matched exposure to two field orders supports exact cue use on new pairs. |
| [Stable key binding](lookup-stable-key/README.md) | Compare repeated stable assignments with matched contradictory labels on novel candidate contexts. |
| [Relational Knowledge Microlab](relational-knowledge/README.md) | Compare prose, triples, procedures, and alternate representations on the same miniature worlds. |
| [Astronomy relations](astronomy-relations/README.md) | Compare equivalent relation encodings on pinned astronomy facts; measure held-out loss and composition as well as token count. |
| [Addition carry-order qualification](arithmetic-addition-carry/README.md) | Does least-significant-first output make addition learn sooner across carry types? |
| [LM-head gradient bottleneck](lm-head-bottleneck/README.md) | Test gradient projection and head rank at matched budgets on TinyStories. |
| [Gradient routing](gradient-routing/README.md) | Test whether full-rank head factorization changes learning from a matched initial function. |
| [Muon and AdamW rate controls](muon-rate-controls/README.md) | Separate group learning rates under fixed RMS matching instead of moving warmup, decay, and both optimizers at once. |
| [Resident-first model qualification](resident-first/README.md) | Compare device-resident sparse hybrids and verify what fits, trains, and serves locally. |
| [Sparse-memory ablations (A0–A4 & Phase 3B–3H)](sparse-memory-ablations/README.md) | Test dense, Engram, PKM, and GRMC ablations plus device-Engram and PKM positive controls. |
| [Capability-directed learning](capability-directed-learning/README.md) | Measure whether curriculum, coverage, or memory interventions improve specific held-out capabilities. |
| [Iterator-state transfer](iterator-transfer/README.md) | Separate recalling seen values from applying an iterator state rule on new code. |
| [Python semantics and corpus enrichment](python-semantics/README.md) | Test whether static Python relations and verified examples help transfer without a model teacher. |
| [Python relative indexing](python-relative-index/README.md) | Separate ordinary list lookup from counting from the end. |
| [Base-mix coverage and curriculum](base-mix-coverage/README.md) | Compare data exposure, targeted examples, and held-out transfer with fixed budgets. |
| [Boundary diversity](boundary-diversity/README.md) | Test whether contrastive or structural diversity changes generalization on a fixed A2 checkpoint recipe. |
| [Sparse-memory positive controls](memory-positive-controls/README.md) | Verify that memory interventions can detect a learned signal before using them to rank models. |
| [Operator composition and transfer](operator-transfer/README.md) | Separate learning an operator in isolation from transfer into nearby contexts. |
| [Typed decisions on ROCm](typed-decisions-rocm/README.md) | Test bounded typed-decision behavior on a small ROCm model. |

## Model recipes and examples

- [DarkMatter](../campaigns/darkmatter-zero/README.md), [Waymark](waymark/README.md), [DevMind](devmind/README.md), and [TinyStories](tinystories/README.md) own model definitions and their dependent corpus, training, and post-training stages.
- [Offline CPU installation check](../examples/synthetic-cpu/README.md), [TinyStories CPU microlab](../examples/tinystories-microlab/README.md), and [custom attention example](../examples/custom-attention/README.md) are starting points for using the tools.

New independently runnable research starts under `experiments/<question>/`, even if it uses one of the model recipes. Put its protocol, declarations, reproduction commands and compact results there; link the baseline instead of copying it. Keep dependent model recipes with their model. For established studies with published paths, the top-level directory gives a working entry point and the original files remain the source of truth until a tested migration can preserve their references.
