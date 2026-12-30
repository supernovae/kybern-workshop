# Checkpoint panel: recall, use, and transfer

**Question:** When does a model remember a taught fact, use it on a different
instance, and apply the idea in a new situation? These are three valuable
outcomes. Score them separately rather than discounting exact recall or
calling it generalization.

## Run the same probes at each checkpoint

| Track | What the model sees | What counts |
| --- | --- | --- |
| Taught fact, closed book | A taught fact with both its original wording and a separately authored paraphrase, without docs or hints. | Exact API, signature, contract or result. Report original and paraphrased scores separately. |
| Taught operation, fresh instance | The same operation in an unfamiliar prompt with new inputs, including cases where a single change reverses the answer. | Correct result on both sides of the change, or code that passes hidden executable checks. |
| Untaught composition | A held-out program or task family that combines familiar operations in a new control/data-flow pattern. | First attempt passes behavioral and edge-case tests. Changing names or literals does not create a new family. |
| Supplied contract | A matched composition test with the minimal contract in the prompt. Include a separate fictional API with a supplied contract and executable shim. | Uses the specified behavior, including cases where familiar names or patterns would give a wrong answer. No credit for guessing an API the prompt never defined. |

For example, teach that deque `popleft()` removes the oldest item. First
ask for the method name and effect, then ask what happens after a new
sequence of appends and pops. Finally ask for a tiny scheduler that keeps
first-seen job order while tasks can enqueue new jobs. Hidden tests vary
insertion order and empty queue behavior. In a separate supplied-contract
case, give a fresh API whose retrieval rule is defined in the prompt.
Require the same behavior even though the method names cannot have been
memorized from the training text. This is a public design example, not a
held-out task.

## Read the learning curve

- Freeze prompt variants, families, scoring, and decode settings before the
  run. Grade both arms at initialization and roughly every 32M targets.
  Keep reusable development panels separate from an independently authored
  final panel. Do not tune on or repeatedly run the final panel.
- For taught facts, verify exposure in the actual packed stream. Track
  first and last exposure and counts through each checkpoint, including
  known mentions in the ordinary corpus. A held-out task family is not a
  claim that its constituent concepts never appeared in training.
- Plot paired, family-level curves for recall, new-instance execution,
  held-out composition, and supplied-contract execution. Record eligible
  items and denominators. Keep seed variation separate from variation
  across task families. Do not aggregate the tracks into one score.
- Preset separate usefulness thresholds and require a second consecutive
  checkpoint to confirm a crossing. Report the interval between the last
  measured miss and first measured hit, not the exact step when the model
  learned it. If an earlier target window matters, declare closer checkpoints
  symmetrically for both arms before launch.
- If only exact wording improves, report wording-specific recall. If
  paraphrases and fresh executions improve but compositions do not, report
  useful recall and near transfer. If supplied contracts rescue composition
  where closed-book attempts fail, treat missing or inaccessible API
  knowledge as a candidate bottleneck, not proof that the entire gap is
  recall. Report gains on independently held-out executable families as
  transfer, not as general creativity.
- After matched ordinary-data continuation with no lesson replay, rescore the
  development tracks to see which gains stick. Keep ordinary validation
  loss and train throughput separate from capability gains.

The design rewards precise use of stable library contracts and leaves
implementation choices open. A novel-looking solution is not better merely
because it is different; any implementation that satisfies the specification
and tests earns credit. This panel is planned, not yet implemented as the
independent evaluation suite.
