# Waymark v2 — Capability-Directed Hybrid Engram + Isolated Soft-Decision Recipe

Waymark v2 trains a **400.36M-parameter (`257.74M` active per token)** typed System-One decision model **purely from random initialization** (no external pretrained weights and no external LLM teacher logits) on 4× Intel Arc Pro B70 GPUs.

## Architectural & Algorithmic Upgrades over Waymark v1

1. **Xe2-Tile-Aligned Hybrid Backbone (`backbone.yaml`)**:
   - `20`-layer GQA (`hidden_dim: 1024`, `ffn_dim: 2816`, `16` query / `4` KV heads, `head_dim: 64`, `max_seq_len: 8192`, `rope_base: 100000.0`, `attention.implementation: flex`, untied output head).
   - **Conditional Lexical Memory (`memory: ngram`, `[2, 3]`-grams, 4 hash heads = 8 distinct primes at Block 2)**: `125.84M` sparse lookup parameters updated via `sparse_row_adagrad` (`5.0x` LR in Stage 1a, `2.0x` in Stage 1b, damped to `0.05x`/`0.02x` in Stage 2 SFT) with turn/EOS boundary resets (`[3, 5]`) and `<pad>` address skipping (`[0]`).
   - **Multi-Token Prediction (`mtp_heads: 1`, `mtp_loss_weight: 0.15`)**: densifies multi-step state lookahead during `all_tokens` pretraining and automatically zeroes out on single-token `decision_kl` SFT targets.
   - **Hybrid `Muon+AdamW` (`lr_schedule: wsd`, `peak: 0.002`, `weight_decay: 0.1`, `bf16_sr`, `zero2`)** in Stage 1, transitioning to cosine `AdamW` in Stage 2 so the untied 26-option readout columns calibrate freely without orthogonalization constraints.

2. **Capability-Directed Multi-Stratum Corpus & Multi-Worker Procedural Worlds**:
   - **Multi-worker procedural simulation (`klab corpus mechanisms simulate/compile --workers 16`)**: simulates, oracle-audits, and compiles `2,400` operational quota/reserve/capacity worlds (`12,000` compiled trajectories, derivations, constraints, and boundary counterfactual foils).
   - **7-stratum Stage-1 foundation (`235,826` docs, `202.6M` tokens)**: operational GitHub threads (`collab_github_threads`), FineWiki entity/world prose (`wiki_finewiki_en`), FineMath quantitative derivations (`math_finemath`), engineering/code-review/OWASP playbooks & Kubernetes/Python specs, FineWeb-Edu expositions, compiled procedural worlds, and `all_tokens` ChatML decision schemas across 30 task families.
   - **12 clean Hub decision imports (`imports/*.yaml`)**: all 6 operational workflow/reasoning families of `ZefanCai/Open-Jev` `release-v2-redistributable` (excluding video-game/grid tasks), 9 specialized `Open-Jev` controls (`ir`, `citation`, `entity-alignment`, `context-retention`, `silent-failure`, `mailroom`, `email-selection`, `amount-extraction`, `phone-extraction`), all 18 deterministic rule-verified families of `tasksource/procedural-typed-decisions`, and `prajaktakini/counterfactual-hotpotqa` minimal-edit pairs.
   - **Zero-contamination audit**: exact and normalized state + `(state, question)` SHA-256 screening verifies `0` overlaps with all 231 public JevBench items.

3. **Standalone Isolated Soft-Distribution Supervision & Per-Kind Calibration ([Model Lab PR #819](https://github.com/supernovae/model-lab/pull/819), [PR #820](https://github.com/supernovae/model-lab/pull/820))**:
   - `dataset.chat_packing: isolated` eliminates packed cross-example RoPE/attention shortcuts (#817).
   - `klab data prepare-decisions --loss-mode decision_kl --rotate-train-options --balance-rotations` + `training.decision_brier_weight: 0.25` trains directly on full soft reference probability distributions over the `2..26` legal options in FP32 with inverse-option-count rotation weighting.
   - Held-out `--decision-calibration` fits convex per-kind temperatures (`choice`, `truth`, `ordinal`) plus an additive `truth_yes_bias` logit offset served natively by `klab serve --decisions --decision-calibration`.

## Reproduce End-to-End

```sh
export WORK=/mnt/sparselab/waymark/2026-11-30-v2
export KLAB_WORK_DIR="$WORK/state"
RECIPE=experiments/waymark/v2

# 1. Import pinned Hub decision shards & simulate procedural worlds across 16 workers
for f in "$RECIPE"/imports/*.yaml; do
  name=$(basename "$f" .yaml)
  klab data import-decisions "$f" --output "$WORK/imports/$name" > "$WORK/imports/$name.receipt.json"
done
klab corpus mechanisms simulate "$WORK/corpus/mechanisms-shards" --workers 16
klab corpus mechanisms compile "$WORK/corpus/mechanisms-shards" \
  --worlds-path "$KLAB_WORK_DIR/cache/corpus/mechanisms/procedural-worlds/<RECEIPT_KEY>/worlds.sqlite" \
  --workers 16 --output-dir "$WORK/corpus/mechanisms-compiled"

# Prepare balanced soft-target decision bundles (2K Stage 2a & 4K Stage 2b)
klab data prepare-decisions \
  --train "$WORK/corpus/decision-shards/stage2a.train.decisions.jsonl" \
  --validation "$WORK/corpus/decision-shards/multi.validation.decisions.jsonl" \
  --loss-mode decision_kl --rotate-train-options --balance-rotations \
  --seed 41 --output "$WORK/prepared/decisions-2a-chat"

klab data prepare-decisions \
  --train "$WORK/corpus/decision-shards/stage2b.train.decisions.jsonl" \
  --validation "$WORK/corpus/decision-shards/multi.validation.decisions.jsonl" \
  --loss-mode decision_kl --rotate-train-options --balance-rotations \
  --seed 41 --output "$WORK/prepared/decisions-2b-chat"

# 2. Compose stage configs
klab config compose "$RECIPE/backbone.yaml" "$RECIPE/stage1a-pretrain-4k.yaml" --output "$WORK/stage1a.yaml"
klab config compose "$RECIPE/backbone.yaml" "$RECIPE/stage1b-cooldown-8k.overlay.yaml" --output "$WORK/stage1b.yaml"
klab config compose "$RECIPE/backbone.yaml" "$RECIPE/stage2a-decisions-2k.overlay.yaml" --output "$WORK/stage2a.yaml"
klab config compose "$RECIPE/backbone.yaml" "$RECIPE/stage2b-decisions-4k.overlay.yaml" --output "$WORK/stage2b.yaml"

# 3. Four-stage from-scratch training on 4x Intel Arc Pro B70
klab train "$WORK/stage1a.yaml" --runtime b70-xpu --resource-envelope "$RECIPE/resources.yaml" \
  --run-id waymark-v2-stage1a-k2-41
klab train "$WORK/stage1b.yaml" --runtime b70-xpu --resource-envelope "$RECIPE/resources.yaml" \
  --promote "$WORK/runs/waymark-v2-stage1a-k2-41/checkpoints/latest.json" \
  --run-id waymark-v2-stage1b-41
klab train "$WORK/stage2a.yaml" --runtime b70-xpu --resource-envelope "$RECIPE/resources.yaml" \
  --promote "$WORK/runs/waymark-v2-stage1b-41/checkpoints/latest.json" \
  --run-id waymark-v2-stage2a-41
klab train "$WORK/stage2b.yaml" --runtime b70-xpu --resource-envelope "$RECIPE/resources.yaml" \
  --promote "$WORK/runs/waymark-v2-stage2a-41/checkpoints/best.json" \
  --run-id waymark-v2-stage2b-41

# 4. Select candidate strictly on held-out multi.validation.decisions.jsonl, then evaluate suites & JevBench
klab eval waymark-v2-stage2a-41 --runs-dir "$WORK/runs" \
  --checkpoint step_00001164_gen_000005 --backend xpu --runtime b70-xpu \
  --decisions "$WORK/corpus/decision-shards/multi.validation.decisions.jsonl" \
  --decision-calibration "$WORK/corpus/decision-shards/multi.calibration.decisions.jsonl"

klab serve waymark-v2-stage2a-41 --runs-dir "$WORK/runs" \
  --checkpoint step_00001164_gen_000005 --backend xpu --runtime b70-xpu \
  --port 8329 --model-id waymark --decisions \
  --decision-calibration "$WORK/runs/waymark-v2-stage2a-41/evaluations/<CALIBRATED_EVAL>.json"
```

## Results & Scaling Up (`1.2B` Hybrid + Workers)

See [`../results/2026-11-30-v2-hybrid.md`](../results/2026-11-30-v2-hybrid.md) for the complete training, held-out suite, and public JevBench record.

- **1.20B Hybrid scale-up (`backbone-1p2b.yaml`)**: `1,201,414,272` total parameters (`798,730,752` active per token: `28L` GQA `1536d / 4352 FFN / 24Q:8KV / 8192 RoPE` + `mtp_heads: 1` + `192d` 8-prime `[2, 3]`-gram Engram). Composes directly with the same stage overlays (set `micro_batch_size: 2, gradient_accumulation: 16` or `strategy: full_block` for comfortable 4× B70 `zero2` headroom).
- **Worker-dispatched sweeps (`worker.example.yaml`)**: confirm candidate hyperparameters across paired seeds (`41, 43, 47`) via `klab sweep` or `klab worker register` + `klab experiment submit` + `klab controller run`.
