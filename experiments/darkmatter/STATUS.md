# DarkMatter: current status

Written 28 November 2026 when the recipe declarations were created.

## What exists

| Stage | Run ID | Status | Notes |
| --- | --- | --- | --- |
| Declarations & Model Card | — | ready | `tokenizer.yaml`, `model.yaml` (`role_embeddings: true`, `memory_boundary_token_ids: [3, 5, 13]`), `optimizer.yaml`, `pretrain.yaml`, `cooldown-32k.yaml`, `sft-tools.yaml`, `convert-tools.example.yaml`, and `tools.example.json` validated against Lab (`60.35B` total, `1.92B` active/token, `16.04 GiB` Rank-0 hot cache, `39.00 GiB` NVMe store) |
| Corpus mixture (`semantic_knn`) & Day-0 `agentic_v1` tokenizer | — | not started | Needs corpus release, `klab tokenizer train tokenizer.yaml`, `deepseek_safe_v1` memory-map, `semantic_knn` mixture build, `klab data engram-sizing`, and `klab data score-rho1` with a trained same-tokenizer reference checkpoint |
| 4× B70 smoke & warmup pilot | — | not started | Measure real per-card peak VRAM, host RSS under `MemoryMax=84G`, NVMe read/write bandwidth, and tokens/s |
| Stage 1 WSD pretraining (`4,096` ctx, up to `300B` tokens) | — | not started | |
| Stage 2 branchable WSD cooldown (`32,768` ctx, `15B` tokens, YaRN + `local_selected`) | — | not started | |
| Stage 3 tool-calling SFT (`sft-tools.yaml`, `agentic_v1`), `klab eval --tool-use` & MTP speculation | — | not started | |

## Hardware preflight checklist (4× Intel Arc Pro B70)

1. Confirm `libze-intel-gpu1` is pinned at `26.27` (driver `26.40` hangs multi-card `xccl` collectives).
2. Confirm systemd memory limits (`MemoryMax=84G`, `MemorySwapMax=0`) and ZFS ARC cap leave headroom above the `16.04 GiB` Rank-0 Zipfian Hot Cache plus four confined rank processes.
3. Place `model.memory_nvme_dir` on a local PCIe Gen4/Gen5 NVMe filesystem supporting `O_DIRECT` (at least `200 GiB` free for the `39 GiB` active store and incremental checkpoints).
4. Run `klab stage "$WORK/pretrain.yaml" --through warmup --runtime intel-arc` and record real peak VRAM, host RSS, and target throughput before starting Stage 1.
