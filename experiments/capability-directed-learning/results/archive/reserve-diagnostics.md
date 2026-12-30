# Archived: fixed-capacity reserve diagnostics

**Status: closed diagnostic, not an active research track.** These experiments
asked whether one 910K-parameter checkpoint could learn a synthetic eligibility
rule from labeled nested state, at one fixed positive capacity. They did not
test base-training data efficiency, the minimum capable model size, or a
coding agent reading source and producing an executable policy.

| Change tested | What it established | Preserved evidence |
| --- | --- | --- |
| Nested state and one matched flat-state arm | No reliable fitted or fresh-wording rule under the tested settings. Flattening alone did not fix it. | [Raw results and checkpoint identities](../2026-11-30-item-reserve-fixed-capacity.json) |
| Assistant-only versus decision-only loss, three matched seeds | Neither objective learned the rule, even in canonical answer order. The deterministic typed predicate passed all 176 rows and is the proper control. | [Raw results, matched exposure and checks](../2026-12-01-item-reserve-matched-decision-loss.json) |

Keep the raw files and the [exact fixture and recipes](../../typed-decision-rocm/README.md#reserve-preconditions-at-fixed-capacity).
Do not queue a repeat or a scale-up of this setup based on these negatives.
The related [capacity-only warmup experiment](../README.md#replicate-the-32-update-warmup)
is a separate, narrower positive control. The current research question is
[10M base-training data coverage](../../README.md#what-we-need-to-learn-before-the-full-run).
