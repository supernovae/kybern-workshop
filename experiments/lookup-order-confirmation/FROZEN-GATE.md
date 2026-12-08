Freeze before training: 4 new starts 101/103/107/109 crossed with row orders
113/127, plus same-cell runtime replay 101-by-113 on the same ROCm card.
Native checkpoints at 0 then every 512 applied updates to 4096, no best save.
All training cells consume 786432 applied targets and the same prepared arrays.
Primary: native exact free generation, both prompts correct per value-swap pair.
64 novel combinations and 64 familiar combinations; balanced by binding/index.
Pass only if all 8 original cells score >=54/64 familiar at endpoint AND the
same order switch gains >=7/64 novel for at least one start and loses >=7/64
for another. Report each paired delta and interval to two consecutive >=54/64
familiar checkpoints; not an ensemble/population estimate. Replay compares
batch bytes, step-0 and checkpoint tensor bytes and score deltas; no extra seed.
Secondary diagnostic: candidates include familiar out-of-context foils;
keep it separate from exact emission. No fresh-panel selection or use in fit.
