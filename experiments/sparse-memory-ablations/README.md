# DarkMatter 5-Rung Iso-FLOP Ablation Matrix (`A0..A4`)

This recipe tests each architectural pillar of DarkMatter at `D = 1024` (`seq_len = 4096`, `300,154,880` tokens across `2,290` updates on four Intel Arc Pro B70 cards) with active training compute matched within `1.06%` across all five rungs.

## Question & Stepwise Hypotheses

| Rung | Declaration | Active Train FLOPs / Token | Delta vs `A4` | Total Params (Dense / Sparse) | Architectural Addition Tested |
| --- | --- | --- | --- | --- | --- |
| `A0` | [`A0_dense_matched_flops.yaml`](A0_dense_matched_flops.yaml) | `2,003,828,736` | `-1.06%` | `283.67M` (`283.67M` / `0`) | 12-layer pure dense Transformer baseline (`R=1`) |
| `A1` | [`A1_hybrid_static_mem.yaml`](A1_hybrid_static_mem.yaml) | `2,016,562,176` | `-0.44%` | `436.82M` (`285.75M` / `151.07M`) | Static additive PKM (`operator_mode: additive`) + `[2, 3, 4]` Engram (`R=1`) |
| `A2` | [`A2_hybrid_fast_weights.yaml`](A2_hybrid_fast_weights.yaml) | `2,013,583,872` | `-0.58%` | `338.62M` (`187.55M` / `151.07M`) | Shared-KV looped trunk (`4 × R=3`, 64-tok local window) + rank-8 PKM fast-weight operators (`abstain_gate: true`) |
| `A3` | [`A3_hybrid_grmc.yaml`](A3_hybrid_grmc.yaml) | `2,013,583,872` | `-0.58%` | `338.62M` (`187.55M` / `151.07M`) | `GradientValve` (`mode: sidecar`, `trunk_min_scale: 0.05`, `memory_max_scale: 2.0`, `abstain_reg_weight: 0.002`) |
| `A4` | [`A4_darkmatter_full.yaml`](A4_darkmatter_full.yaml) | `2,025,386,496` | `0.00%` | `339.42M` (`188.35M` / `151.07M`) | Subspace-partitioned residual bus (`d_work=768, d_mem=256`, Gate-Zero) + CPLM pointer-copy head + 3-step latent JEPA head |

Every rung logs step metrics and `probe_interval: 500` GRMC probes (`ssi`, `erank_working_bus`, `erank_memory_bus`, `eta_head`, `pkm_top1pct_share`, `pkm_dead_slot_frac`, `pkm_abstain_rate`, `gsnr_trunk`, `gsnr_pkm`) into `../../work/ledger/darkmatter-grmc-ablation/`.

## Exact Commands

1. Generate the deterministic algorithmic-binding and factual-cloze probes, planting the factual canary corpus documents into a small pretraining stratum before materializing `../../work/mixture`:

```sh
WORK=experiments/work

klab grmc generate-probes \
  --output-dir "$WORK/probes" \
  --canary-corpus-out "$WORK/probes/factual_canaries_corpus.jsonl"
```

2. Prepare the shared `ablation` token cache once, then build the sibling `<prepared_root>.routing/` surprise sidecar used by `A3` and `A4` (`A0..A2` read the same untouched prepared root):

```sh
PREPARED=$(klab data prepare experiments/sparse-memory-ablations/A0_dense_matched_flops.yaml)
klab data score-routing \
  --prepared-root "$PREPARED" \
  --reference-checkpoint "$WORK/runs/rho1-reference-001" \
  --ngram-weight 0.5 \
  --json
```

3. Run all five rungs (and repeat across paired seeds `[42, 43, 44]` with `klab config derive ... --set seed=43` before drawing multi-seed conclusions):

```sh
for RUNG in \
  A0_dense_matched_flops \
  A1_hybrid_static_mem \
  A2_hybrid_fast_weights \
  A3_hybrid_grmc \
  A4_darkmatter_full; do
  klab train "experiments/sparse-memory-ablations/${RUNG}.yaml" \
    --run-id "dm-${RUNG}-s42" \
    --runtime intel-arc
done
```

4. Screen runs at 150M–300M tokens with the early-stop advisor and render the four paper figures (compartmentalization trajectory, Iso-FLOP Pareto frontier, PKM slot health, and bus effective rank):

```sh
klab grmc advise --exp darkmatter-grmc-ablation --ledger-root "$WORK/ledger"
klab grmc plots --exp darkmatter-grmc-ablation --ledger-root "$WORK/ledger" --output "$WORK/figures"
```

## Device Engram follow-ups

- [Phase 3B: gradient repair and four-B70 audit](phase3b-device-engram-audit.md)
- [Phase 3C: verified repeat counts and recall](phase3c-device-engram-dose.md)
- [Phase 3D: frozen reader payload control](phase3d-device-engram-reader.md)

## Product-key memory follow-ups

- [Phase 3F: ordinary PKM writes versus frozen values](phase3f-pkm-native-writes.md)
