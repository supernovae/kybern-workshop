# Can one redundant bit make arithmetic grouping cheaper to learn?

[Workshop catalog](../README.md) · [Replay](REPRODUCE.md) · [Frozen gate](gate.json) · [Native results](results/baseline.json)

The first test is whether an ordinary small model can give exact answers on
the compound task and on its component calculations. Both B70 starts failed
this check. **The useful-bit versus sham comparison was not run.**

## Source and controls

For three operands from 2–9, generate both parenthesizations and both
operator orders using one addition and one multiplication. For instance,
`(2 + 3) * 4` and `2 + (3 * 4)` need different answers. Use a three-digit
output with spaces between digits and no answer choices. CPython's AST
and independent arithmetic formulas agreed on every emitted answer.
We group all 2,048 renders by 120 unordered operand multisets before
splitting (84 train, 12 each validation/development/confirmation).
This prevents commute-equivalent trees from crossing splits. There are
576 distinct canonical trees. Typed gold is generated mechanically.

The candidate bit encodes whether addition or multiplication is evaluated
first. It is derivable from the parentheses and operators and never
contains the result. The sham flips with grouping too, but its polarity is
set independently per operand multiset and balanced within each split.
The ordinary model sees a fixed neutral token in the same slot. Native
packing verified the same label tokens, target masks and lengths in all
three streams; only that one input token differs on compound examples.

A grouping flip changes all 1,024 pairs. The useful bit alone can score
at most 68/2,048 exact answers. Yet choosing the larger of two displayed
answers when addition goes first would solve every pair without doing
the computation. This is why the gate uses free generation.
Each arm has 1,520 unique compound training prompts and 704 common
single-operation training controls, with 16 documented control repeats
to reach an exact batch multiple. The standalone probes check recall
of those taught operations; they are not a new arithmetic test set.

## Ordinary qualification

Two 4.52M starts (911 and 919), one B70 each. Native Model Lab
`6b488cbdbc7796ed57d0d386e35608e60de0acbe`, PyTorch `2.15.0+xpu`.
Both applied 1,024 verified optimizer batches, 131,072 supervised
targets per start. Saved checkpoint scoring used native CPU exact
generation. The gate required at least 40/44 pairs **in each operator
order** and at least 90% in each atomic category at two consecutive
declared checkpoints, an earlier partial pass, and retention.

| Ordinary start | Best strict pairs /88 across scored saves | Endpoint strict pairs /88 | Endpoint exact items /176 | Endpoint taught addition /496 | Endpoint taught multiplication /208 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 911 | 1 | 0 | 12 | 64 | 19 |
| 919 | 3 | 1 | 27 | 64 | 20 |

[Endpoint error readout](results/endpoint-errors.json): both runs emitted
three-digit answers on all 176 development items. Only five and six
errors, respectively, were the value from the opposite grouping. Of
the 176 compound prompts, start 911 got both constituent calculations
right when asked separately on none; start 919 did so on six and
answered two of those compounds correctly. These are too few supported
cases to diagnose composition, precedence, or cue utility.

**Decision:** Stop this grouping recipe at the measured budget. Native
wiring and syntax were fine; the models had not reliably acquired
even the single-operation controls. Confirmation remained unscored.
If returning to this question, first reproduce or establish an
exact-answer ordinary learner on compatible arithmetic, then use a
fresh grouping panel. More compute or a better format may help, but
this run does not decide which.

[Teaching Arithmetic to Small Transformers](https://proceedings.iclr.cc/paper_files/paper/2024/hash/6bf82fdcbd92b6a7793b3894422d2437-Abstract-Conference.html)
shows that representation can affect learning of single operations.
[Interpreting the Latent Structure of Operator Precedence](https://arxiv.org/abs/2510.13908)
uses similar expression shapes to study a pretrained instruction-tuned
model. Neither measures the local redundant-bit acquisition contrast.
