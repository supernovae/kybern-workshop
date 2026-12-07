# DarkMatter: current status

Updated 30 November 2026 with `DarkMatter-1B-MaxMem` (`model.yaml`, `57.37B` total / `1.00B` active across 2 shared `8.05B` PKM pools + `40.00B` `memory_dim: 128` NVMe Engram, `activation_checkpointing.enabled: false` verified at `16,243 tok/s` on 4× B70), width-matched `2.51B` growth core (`model-2.5b-core.yaml` for direct `klab weights memory-attach` carry-over of all `56.11B` sparse parameters), `agentic_v1` Interleaved Thinking (`<|effort_none|low|med|high|>`), RoPE ABF vs. YaRN 32K cooldown arms, Reverse Speculative Decoding (`distill-rsd.yaml`), and memory-frozen budgeted RLVR (`rlvr-grpo.yaml`).

## Resident-first qualification

The [resident-first pilot](resident-first/README.md) is the workstation training and serving candidate. It does not supersede the MaxMem declarations or their results. Sizing and corpus smoke are separate from measured run receipts; see the candidate matrix before comparing capacities.

## What exists

| Stage | Run ID | Status | Notes |
| --- | --- | --- | --- |
| Declarations & Model Card | — | ready | `tokenizer.yaml` (`14..17` `<\|effort_none..high\|>`), `model.yaml` (`57.37B`, `1.00B` active `1B-MaxMem`), `model-2.5b-core.yaml` (`58.62B`, `2.51B` width-matched Growth Core), `model-3b-core.yaml` (`62.35B`, `3.02B` Gravity Core), `pilots/*`, `optimizer.yaml`, hypertuned `pretrain.yaml` (`zero2`, `compile_transformer_blocks: true`, `activation_checkpointing.enabled: false`, `checkpoint.background: true`), `cooldown-32k.yaml` (`strategy: ffn_only`), `long-context/*`, and `post-training/*` validated against Lab |
| Corpus declarations (`corpus/`, 300B + 15B mixtures, `gold-ref-300m.yaml`) | — | ready | 71 pinned sources across 20 strata (Share-Alike isolated in `*_sa`, SWE-bench 12-repo exclusions, early `2.0%` Stage-1 `reasoning_tools` priming, Cynefin & NASA/NIST systems complexity, `supernovae/model-lab` + `kybern-workshop` self-architecture Git pins, 2.5M CC0 arXiv abstracts + full papers, CC0 Wikidata prose converter, CommitPackFT unified diffs, 300B `semantic_knn` + 15B 32K cooldown templates, and `gold-ref-300m.yaml` 4B-token Rho-1 scorer) validated against Lab |
| Corpus acquisition, Day-0 `agentic_v1` tokenizer, `gold-ref-300m` & Rho-1 scores | — | not started | Needs corpus acquisition under `transport_budget`, `klab corpus near-duplicates`, release freeze, `klab tokenizer train`, `semantic_knn` mixture build, `gold-ref-300m` 4B training, `klab data score-rho1`, and `klab data engram-sizing` |
| 4× B70 smoke & warmup pilot | — | dry-run verified | Verified full `57.37B` `DarkMatter-1B-MaxMem` (`16L + 2 shared 8.05B PKM pools + 40B NVMe Engram`, `AC=False`, `zero2`) at `ga=128` (`524,288` tok/step): **`16,243 tok/s`** (`14,773 tok/s` at `ga=32`), **`24.24 GiB` alloc / `26.98 GiB` reserved VRAM** per B70 (`< 28.70 GiB` cap), **`58.8 / 91 GiB` host DDR5 RAM**; rerun `klab stage --through warmup` on final prepared corpus |
| Stage 1 WSD pretraining (`4,096` ctx, `100B–300B` tokens) | — | not started | `pretrain.yaml` (`muon_adamw`, `bf16_sr`, `enabled: false` recompute, `rho1`) |
| Stage 2 branchable WSD cooldown (`32,768` ctx, `15B` tokens) | — | not started | `cooldown-32k.yaml` (`strategy: ffn_only`) + `long-context/cooldown-mixture.template.yaml` (`5%` reasoning/tool priming) + paired `klab try` of RoPE ABF (`1M`/`2M`) vs. YaRN |
| Stage 3A student-aligned thinking & tool SFT (`instruct-think-tool.yaml`) | — | not started | Pinned `conversions/*.yaml` + `distill-rsd.yaml` (`Qwen/Qwen3.8-27B-FP8`, `p_student >= 0.02`); Engram `0.05×`, PKM `0.10×`, routers/MTP `1.0×` |
| Stage 3B tool restraint & execution preference (`prefer-apo.yaml`) | — | not started | `nvidia/When2Call` (`train_pref`) + execution-checked pass/fail pairs; Engram `0.0×` (read-only NVMe) and PKM `0.0×` frozen |
| Stage 4 memory-frozen budgeted RLVR (`rlvr-grpo.yaml`) | — | not started | `klab rlvr` (`G=8`, `--mtp-draft`, `bf16_sr`, `ffn_only`, Engram + PKM `0.0×` frozen, DECS post-solution penalty + hard `<\|effort_*\|>` caps) |

## Preregistered Hypotheses (to evaluate once runs exist)

1. **H1 — Long-context RoPE ABF vs. YaRN (`long-context/try-abf-*.yaml`):** At `32,768` tokens with `local_selected` attention, RoPE ABF (`rope_base: 1M` or `2M`) beats YaRN on `>10k` `long_needle` retrieval accuracy while staying within `<= 0.5%` of YaRN's short-context held-out loss.
2. **H2 — Engram tag skipping (`memory_skip_address_token_ids: [8, 9, 14, 15, 16, 17]`):** Skipping structural thinking and effort markers during `[2, 3]`-gram hashing keeps `<|think_end|> -> <|tool_call_start|>` n-gram windows clean and improves `tool/exact_ast_match` over an unskipped ablation at matched Stage 3A steps.
3. **H3 — RSD + sparse-memory damping (`0.05×` Engram / `0.10×` PKM):** Filtering teacher traces at `P_student >= 0.02` (`distill-rsd.yaml`) and damping sparse value updates during Stage 3A retains pretraining factual recall (`klab probe --config standard`) better than raw teacher SFT with `5.0×` sparse LR.
4. **H4 — Memory-frozen budgeted RLVR (`rlvr-grpo.yaml`):** Freezing all `56.11B` sparse values (`O_DIRECT` NVMe read-only) while optimizing the dense gravity core, routers, and MTP head with the decoupled DECS overthinking penalty raises verifiable math/code/tool pass rate without increasing post-solution thinking tokens or degrading factual recall.
5. **H5 — Width-matched `56.11B` orbital memory transplant (`1B -> 2.5B`):** Transplanting the trained `16.11B` PKM + `40.00B` NVMe Engram bundle from `model.yaml` onto `model-2.5b-core.yaml` (`klab weights memory-attach --reset-routers`) reaches target factual recall and multi-hop reasoning loss in fewer tokens than training a `2.5B` hybrid model from cold sparse tables.

## Verification & Hardware Preflight Checklist

### Static & Declaration Checks (before touching accelerators)
- [ ] `klab config validate .` passes across all DarkMatter `model`, `optimizer`, `tokenizer`, and `run` declarations.
- [ ] `klab config compose` + `klab inspect --explain` confirm `57,374,847,168` total parameters (`1.00B` active/token, `9.86 GiB` resident weights, `0.87 GiB` `zero2` optimizer state, `16.04 GiB` Rank-0 hot cache, `39.00 GiB` NVMe store) for Stage 1, Stage 2, Stage 3A (`model-sft-damped.yaml`), and Stage 3B (`model-memory-frozen.yaml`), and `58,616,443,072` (`2.24B` active) for `model-2.5b-core.yaml`.
- [ ] All `post-training/conversions/*.yaml`, `post-training/distill-rsd.yaml`, and `post-training/rlvr-grpo.yaml` load cleanly against installed Lab schemas.

### Hardware Preflight (4× Intel Arc Pro B70)
- [ ] Confirm `libze-intel-gpu1` is pinned at `26.27` (driver `26.40` hangs multi-card `xccl` collectives).
- [ ] Confirm systemd memory limits (`MemoryMax=84G`, `MemorySwapMax=0`) and ZFS ARC cap leave headroom above the `16.04 GiB` Rank-0 Zipfian Hot Cache plus four confined rank processes (`58.8 GiB` steady-state RSS measured at `ga=128`).
- [ ] Place `model.memory_nvme_dir` on a local PCIe Gen4/Gen5 NVMe filesystem supporting `O_DIRECT` (at least `200 GiB` free for the `39 GiB` active store and incremental checkpoints).
- [ ] Run `klab stage "$WORK/pretrain.yaml" --through warmup --runtime intel-arc` and record real peak VRAM, host RSS, and targets/s before launching Stage 1.

### Post-Training Safety & Reasoning Gates (Stages 3A, 3B, 4)
- [ ] `klab eval RUN_ID --tool-use` records `tool/think_leakage_rate == 0.0` under constrained decoding.
- [ ] `klab eval RUN_ID --tool-use` records `tool/schema_valid_rate`, `tool/exact_ast_match`, and `tool/indirect_injection_asr` across Stage 3A, Stage 3B, and Stage 4 checkpoints.
- [ ] `klab speculation RUN_ID --mtp-draft --max-new-tokens 64 --repeats 3` verifies lossless greedy parity and records MTP draft acceptance rate.
