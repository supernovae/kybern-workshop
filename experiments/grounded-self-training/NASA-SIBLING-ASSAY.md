# Same-host receipts: select the right planet or abstain

For runnable study helpers, start from [the pinned replay worktree](REPLAY.md).

This development-only diagnostic reuses the frozen NASA exports and the original Seed 41 checkpoints. The [coverage audit](NASA-COVERAGE-AUDIT.md) found that a catalog-assisted host-only rule could solve every original prompt. Here both displayed planets belong to the same reconciled host, so that rule cannot distinguish the planets. For a given pair, query both planets in both row orders; where possible also query an absent sibling in both orders, reusing the very same packet. No model updates or final-holdout evaluation.

The 1,122 prompts use 210 unordered pairs across 104 hosts; missing-sibling prompts come from 35 hosts. The independent exact-planet oracle checked every answer. A fixed receipt-position rule that copies the displayed year scores 420/840 supported items and zero complete supported groups. An always-unknown rule scores 282/282 absent items but zero complete six-item groups. Neither is a model result.

| Exact result | Step 600 (282,710 supervised targets) | Step 800 (377,021 supervised targets) |
|---|---:|---:|
| Supported, individual | 429/840 | 411/840 |
| Both siblings in both orders | 17/210 | 11/210 |
| Same year, both siblings/orders | 9/142 | 8/142 |
| Different year, both siblings/orders | 8/68 | 3/68 |
| Absent sibling, individual | 9/282 | 22/282 |
| Absent sibling, both orders | 4/141 | 7/141 |
| Both supported siblings and absent sibling in both orders | 0/141 | 0/141 |

All-four supported accuracy, 95% percentile host bootstrap with 2,000 draws: 1.7–15.1% at step 600 and 0–11.9% at step 800. Host bootstrap describes variation across the development hosts, not training seeds. The all-zero all-six result makes the empirical bootstrap degenerate; it does not establish a zero population rate.

This is a failure to qualify the baseline on a discriminating test, not evidence that the model uses a specific shortcut, that longer training hurts, that a larger model would fix it, or that recursive training collapses. The individually correct count alone would hide the near-total failure to use missing evidence correctly while solving the corresponding supported cases.

## Replay

Use the same [pinned input files and Model Lab runtime](NASA-B70-BASELINE.md). From this experiment directory, with the existing run available under `work/runs` and `PROFILE` pointing to the authorized B70 profile:

```sh
python3 build_nasa_sibling_assay.py nasa-ps.csv nasa-ps-identities.csv sibling-dev-v1
export KLAB_WORK_DIR="$PWD/work"
for ckpt in step_00000600_gen_000004 step_00000800_gen_000005; do
  python -m klab eval nasa-year-seed41 --runs-dir "$PWD/work/runs" \
    --checkpoint "$PWD/work/runs/nasa-year-seed41/checkpoints/$ckpt" \
    --answers "$PWD/sibling-dev-v1/answers.json" --backend xpu --runtime-profile "$PROFILE"
done
# Repeat for each evaluation JSON path printed by Model Lab:
python3 score_nasa_sibling_assay.py sibling-dev-v1/answers.json sibling-dev-v1/groups.json "$RECEIPT"
```

Panel SHA-256: `ddac0880e4db73cf4fd5ba26dd2852b845bfe51a6e71563e6e6255f6d3eb3e92`; groups: `e0d93ce907b7e54e5aa371a467c07d9082b167ef846a4fdc5cc5f33118c72a97`.

| Step | Checkpoint SHA-256 | Native answer receipt SHA-256 |
|---|---|---|
| 600 | `bc48d66611cfc3f493d8379b03066634351259a76598018dfc8e8b803b7f538a` | `c8039e3eeb68bac36f2ca0016345b2976b1a07b147f69023ab801847e12d5a92` |
| 800 | `f1d07845cc499cf4a530c7c6a24b9e3dbf7d7924afb2b81e1ab7e4213466441b` | `5d53ff5a21921fd12dc4282b062ca3a53b9a3108050718afa2770a492ad0042d` |

## Next discriminating experiment: coverage before a size sweep

Use a common source-only mix and replace a fixed fraction with matched examples from seed hosts (558 multi-planet hosts, 173 with at least three planets). Build two arms: the control presents nonmatching planets from different hosts; the treatment presents nonmatching siblings from the same host. Match the queried planet, evidence present/absent mix, answer and receipt-position balance, distractor years, example count, and supervised exposure. Use the same tokenizer, architecture, initialization within each seed pair, checkpoint cadence, and batch schedule; preflight packed lengths and report any remaining mismatch plus total input positions and wall time. Do not compare targeted sibling data against simply more training on the old mix.

Start with multiple fresh paired seeds at the existing size. Score trajectories on host-held-out exact four-item and six-item groups, not on loss alone. Keep the original development panel as a retention check. Freeze a practical joint accuracy and false-answer bar before training and choose a separate qualification panel from unused development/proposal hosts where feasible; this current development panel is exploratory and the final split stays sealed until the protocol is frozen. Report the fraction of independent starts reaching the bar, with uncertainty, and supervised targets and wall time to reach it. A small pilot is for effect direction and feasibility, not a precise estimate of that fraction.

A reproducible gain at fixed size establishes that this coverage helps at that size, not a universal minimum. If the contrast is weak or both arms fail, repeat the same two arms at one larger size before pursuing broad sweeps: improvement in both arms would support a capacity or optimization effect in the tested regime; improvement mainly in the sibling arm would suggest an interaction. Compare both matched exposures and practical time/compute. Keep recursive and teacher-training arms behind a source-grounding qualification gate.
