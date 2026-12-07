# MOL-00.2: How many extra random observations recover the rule?

[Calibration](../README.md) | [What we learned](../../LEARNINGS.md)

**Question.** Was the rank-aware result at 23 labels worth acting on, or does a little extra random coverage make it unnecessary? The first run had only three random seeds. Compare full-column rank and exact held-out recovery at **23, 25, and 28 labels** with the same 16 seeds (100 through 115) and a fresh, fixed eight-state holdout `[5, 12, 17, 24, 31, 34, 49, 60]`. These states were not the first evaluation panel; each run still withholds them from its own acquisition.

**Only budget varies across the three declarations.** The 64-state cube, 23-column Walsh basis, seeded uniform and label-blind rank-aware policies, and fixed-sign negative control are unchanged. Use the selected three-way law from the first run. The design matrices do not depend on labels, so rerunning all four worlds is unnecessary for the primary rank comparison. Score recovery as full rank and held-out RMSE <= 1e-9. Report observed counts and median finite condition numbers, not a universal probability. The rank-aware acquisition is deterministic, so identical rows across its seeds are one design, not independent replications. The random draw at a new budget is not assumed to be a nested prefix.

**Freeze the decision rule before looking at results.** If any random budget at or below 25 observations reaches at least 15/16 exact recoveries, there is no case here for adding a sampler to the neural trainer. If only budget 28 meets that bar while the 23-label rank-aware policy succeeds, there is a small candidate label-cost advantage worth a separate neural test, not a default change. If none meet it, test a second independently frozen world/holdout before investing. If the controls fail, fix the instrument, not the hypothesis. Cut off at 28 or on a failed control; no training and no new Lab feature.

Run only the existing command (Model Lab [#886](https://github.com/supernovae/model-lab/pull/886) at `160d92258d1c8bac190a1cc35f1aafa275220084`), from the Workshop root:

```sh
R="$PWD/experiments/mathematics-of-learning/mol-00/rank-curve"
WORK="$HOME/klab-experiments/mol-00/rank-curve"
mkdir -p "$WORK"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
for budget in 23 25 28; do
  klab data binary-design "$R/budget-$budget.json" --output "$WORK/budget-$budget.json"
done
```
