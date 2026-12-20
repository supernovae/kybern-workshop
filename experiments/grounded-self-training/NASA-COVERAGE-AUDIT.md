# NASA qualification: host versus planet coverage

The existing discovery-year assay places all distractors in different reconciled host components from the queried planet. A CPU control that maps catalog planet names to host components and returns the only displayed row from the queried component passed **1,286/1,286** original development items and **1,929/1,929** fictional receipt edits, including identity swaps. It abstains when no row belongs to the queried component. This is a catalog-assisted test of what the panel permits, not evidence that the neural model learned that shortcut. It does not invalidate the earlier failure on this easier panel. It limits what a future pass can establish: those panels alone cannot establish planet-level identity binding.

Reconcile the two pinned catalogs with `build_nasa_assay.reconcile`. For ASCII four-digit discovery years, group by the reconciled component and the existing split. Count unordered pairs once within component. Same-year and different-year host counts can overlap.

| Split | Hosts with 2+ eligible planets | Planets in those hosts | Hosts with 3+ | Hosts with a same-year pair | Hosts with a different-year pair | Same-/different-year pairs |
|---|---:|---:|---:|---:|---:|---:|
| Seed | 558 | 1,385 | 173 | 435 | 200 | 844 / 398 |
| Development | 104 | 254 | 35 | 86 | 35 | 142 / 68 |

The original and edited development panels were pinned to hashes in the [baseline](NASA-B70-BASELINE.md) and [edit report](NASA-RECEIPT-EDITS.md). To replay the shortcut, parse the quoted names in each row and the query with the same JSON grammar as `build_nasa_assay.oracle`; map each through the frozen planet-to-component table; assert at most one match and compare its receipt ID and displayed year (or `unknown`) against the stored answer. No model or final holdout was opened for this audit.

Before interpreting a size or coverage comparison as planet-level evidence use, add a sibling diagnostic: keep two same-host receipts fixed and change only the queried planet; include both same-year and different-year groups. Same-year groups require the exact receipt label, not just the year. For hosts with three or more eligible planets, query an absent third sibling with both displayed receipts unchanged. Use the original exact-planet oracle and a host-only comparator; sample or report uncertainty at host granularity rather than treating all pairs as independent. Keep seed hosts for any training-coverage intervention and development hosts for scoring. No new training is required to evaluate the saved baseline on this diagnostic. This audit neither identifies a capacity threshold nor qualifies the baseline as a self-training parent.
