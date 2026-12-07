# MOL-00.7: Is the smallest certificate a good noisy measurement plan?

Use the five-bit cube and canonical query mask 0. By XOR translation the
plans apply to any query, if measurement access and cost are symmetric.
Fit a correctly specified degree-1 or degree-2 Walsh polynomial, with
zero-mean independent equal-variance measurement errors (one variance unit).
Never measure the queried mask. Freeze matched budgets before observing:
6/12/24/31 for additive, 16/24/31 for pairwise.

1. **Face repeats**: use the previous minimal face, round-robin the repeated
   measurements in ascending mask order, and apply the signed certificate
   to the per-vertex means.
2. **Broad full rank**: choose distinct non-query rows. Before full rank,
   greedily select by largest squared orthogonal residual; afterward use
   the largest determinant gain via leverage. Break ties by lowest mask.
   Use ordinary least squares for the query.
3. **Query-directed shells**: calculate the best continuous-allocation
   lower bound, and compare a rounded feasible plan when budget allows.
   At Hamming radii r=1..5, solve for signed total shell weights w with
   sum w=1 and sum w*r^k=0 for k=1..d. Minimize sum |w| by enumerating
   supports of d+1 radii, allowing zero coefficients. Split shell weights
   evenly among its masks. Start with one measurement per used mask and
   add each remaining repeat where reducing w_mask^2/count gives the
   largest reduction; break ties by lowest mask. Keep those prediction
   weights fixed. Do not claim the rounded plan is globally integer-optimal.

Score exact variance divided by the error variance. Also report the signed
bias from one omitted degree-(d+1) interaction, the product of indicators
that the first d+1 bits match the query. The fit still uses the declared
lower-degree basis. Report this bias separately from variance, not as a
sweep of plausible model violations. For fixed per-record noise or a
systematic labeling error, repeating the same corpus item does not draw a
new error; calculate a separate fixed-noise-column with perfectly shared
within-mask noise and independent errors across masks.

**Decision:** Distinguish fewest distinct labels from lower error per
measurement before recommending data collection. Stop after this comparison
unless a new concrete application changes the question. No neural training.
