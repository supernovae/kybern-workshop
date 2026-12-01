# Waymark

Waymark is a pure from-scratch, capability-directed **Hybrid Engram-GQA-MTP** typed decision model for System-One workflows: deciding which evidence to trust (`truth` / `noul`), where a request should route (`choice`), and where an item sits on an ordered rubric (`ordinal` / `score`) in **one forward pass per question**. Given `(state, question, options)`, Waymark returns a calibrated probability distribution over the legal options so downstream software can execute confident decisions immediately and defer uncertain ones.

Unlike recipes that fine-tune a multi-trillion-token external base checkpoint or distill logits from a proprietary teacher LLM, Waymark trains **100% from random initialization** using high-representation-density operational/world corpora, multi-worker procedural world simulation (`klab corpus mechanisms`), conditional `[2, 3]`-gram lexical memory (`Engram`), Multi-Token Prediction (`MTP`), isolated conversation packing (`chat_packing: isolated`), and exact FP32 soft-distribution supervision (`decision_kl + Brier`).

[Baseline Run Record (`258M` active)](results/2026-11-30-baseline.md) · [TypeSafe System-One / Jev](https://typesafe.ai/blog/introducing-system-one-models-and-jev) · [JevBench Protocol](https://github.com/fstandhartinger/jevbench)

---

## Training Goals & Jev-Parity Scale Roadmap

JevBench's composite score (`25%` Intelligence above chance, `25%` Calibration, `25%` Speed, `25%` Cost) applies a quadratic `(Intelligence / 50)^2` penalty whenever `Intelligence < 50` (`~65.5%` raw accuracy). On our completed `157.3M`-token baseline proof (`backbone-258m-active.yaml`), Waymark **already reaches elite Calibration (`88.6` score at `ECE = 0.057`) and Speed (`92.9` score at `18.0 ms` raw / `0.186 s` adjusted p50)**—meaning parity with published Jev-style models is governed directly by scaling capability-directed tokens and active trunk capacity along the ladder below:

| Rung & Declaration | Params (Active / Total) | Capability-Directed Token & Post-Training Target | Reference Jev-Model Parity Target | Target JevBench Intelligence / Raw Acc | Est. 4× Arc Pro B70 Time | Est. 8× H100 / B200 Worker Time | Status |
| --- | --- | --- | --- | --- | --- | --- | --- |
| **0. Baseline Proof** ([`backbone-258m-active.yaml`](backbone-258m-active.yaml)) | `257.7M` / `400.4M` (`20L`, `1024d`, `128d` Engram) | `157.3M` Stage-1 (`4K` + `8K` WSD) + `74.5K` isolated soft `decision_kl` SFT | Recipe & calibration proof (`0.689` Brier, `0.057` ECE, `18.0 ms` p50, `97.2%` paraphrase agree) | `32.5%` raw acc (`52.9%` `judge_hard`, `52.6%` `long_policy`) | `1.1 hrs` *(measured)* | `< 10 min` | **Completed** ([record](results/2026-11-30-baseline.md)) |
| **1. Next Run Target — Open-Release Candidate** ([`backbone-400m-active.yaml`](backbone-400m-active.yaml) · [`stage1a-400m-active-8b.yaml`](stage1a-400m-active-8b.yaml)) | **`400.6M` / `671.1M`** (`24L`, `1152d`, `18Q:6KV`, `160d` Engram) | **`6B – 10B` Stage-1** (`8.0B` configured) + `300K` soft `decision_kl` SFT + finite-action Brier-RL | **Compact Specialized Jev Parity** (`jeff 400M`, `Laya 421M`, `kev 0.6B`) — clears `(I/50)^2` cliff (`~65–72` composite) | **`46 – 54`** (`~63% – 68%` raw acc) | **`~30 – 45 hrs`** *(~55K tok/s)* | **`~3.5 – 6 hrs`** | **Next Run Target** *(HuggingFace release candidate)* |
| **2. Confirmation Scale-Up** ([`backbone-1p2b.yaml`](backbone-1p2b.yaml)) | **`798.7M` / `1,201.4M`** (`28L`, `1536d`, `24Q:8KV`, `192d` Engram) | **`25B – 40B` Stage-1** (with Rho-1 excess-loss weighting) + `500K` soft SFT + policy rollouts + Brier-RL | **2B–4B Open Jev Parity** (`Open-Jev 2B`, `decider-2b`, `decision-machine-1`, `open-alternative-jev 4B`; `~72–75` composite) | **`61 – 66`** (`~73% – 77%` raw acc) | **`~9 – 14 days`** *(WSD-resumable)* | **`~14 – 24 hrs`** | **Queued after `400M-active` confirmation** |
| **3. Frontier Scale-Up** ([`backbone-2p4b.yaml`](backbone-2p4b.yaml)) | **`1,538.4M` / `2,377.3M`** (`32L`, `2048d`, `32Q:8KV`, `256d` Engram) | **`100B – 200B` Stage-1** + `1M+` SFT + simulator RL | **Frontier System-One Intelligence Parity** (`Open-Jev 9B`, `SemIf 4B`, `TypeSafe Jev 1.13`) | **`75 – 85`** (`~83% – 90%` raw acc) | **`~35 – 65 days`** | **`~2.5 – 4.5 days`** | **Optional post-`1.20B` rung** |

---

## Architecture & Capability-Directed Design

1. **Xe2-Aligned Hybrid Engram-GQA-MTP Trunk**:
   - All Waymark rungs use `head_dim: 64` GQA, `rope_base: 100000.0`, `max_seq_len: 8192`, `attention.implementation: flex` (training) / fused `SDPA` (variable-length evaluation & serving), untied `16,384`-vocab ChatML output heads, and `bf16_sr` stochastic-rounded master weights.
   - **Conditional Lexical Memory (`memory: ngram`, `[2, 3]`-grams, 4 hash heads = 8 distinct primes after Block 2)**: offloads surface entity/API/phrase associations into sparse lookup tables updated via `sparse_row_adagrad` (`5.0x` LR in Stage 1a, `2.0x` in Stage 1b, damped to `0.05x`/`0.02x` in Stage 2 SFT) with ChatML turn/EOS resets (`[3, 5]`) and `<pad>` address skipping (`[0]`).
   - **Multi-Token Prediction (`mtp_heads: 1`, `mtp_loss_weight: 0.15`)**: densifies multi-step state lookahead during `all_tokens` pretraining and automatically zero-masks on single-position `decision_kl` SFT targets.
   - **Kimi-K2-Scaled `Muon+AdamW` WSD (`peak: 0.002, weight_decay: 0.1, rms_scale: 0.2`)** in Stage 1, transitioning to cosine `AdamW` in Stage 2 so the untied 26-option readout columns calibrate freely without orthogonalization constraints.

2. **Capability-Directed Multi-Stratum Data & Multi-Worker Procedural Worlds**:
   - **Multi-worker procedural simulation (`klab corpus mechanisms simulate/compile --workers 16`)**: simulates, oracle-audits, and compiles quota/reserve/capacity state worlds into verified trajectories, derivations, constraints, and boundary counterfactual foils.
   - **7-stratum Stage-1 foundation**: operational GitHub issue/PR threads, FineWiki entity/world prose, FineMath quantitative derivations, engineering/code-review/OWASP playbooks & Kubernetes/Python specs, FineWeb-Edu expositions, compiled procedural worlds, and `all_tokens` ChatML decision schemas.
   - **12 pinned Hub decision imports (`imports/*.yaml`)**: the 6 operational workflow/reasoning families of `ZefanCai/Open-Jev` `release-v2-redistributable` (video-game/ASCII-grid families excluded), 9 `Open-Jev` controls (`ir`, `citation`, `entity-alignment`, `context-retention`, `silent-failure`, `mailroom`, `email-selection`, `amount-extraction`, `phone-extraction`), all 18 deterministic rule-verified families of `tasksource/procedural-typed-decisions`, and `prajaktakini/counterfactual-hotpotqa` minimal-edit pairs (zero external LLM teacher logits).

3. **Isolated Soft-Target `decision_kl` + Brier Supervision & Per-Kind Calibration**:
   - `dataset.chat_packing: isolated` prevents cross-example RoPE/attention shortcuts.
   - `klab data prepare-decisions --loss-mode decision_kl --rotate-train-options --balance-rotations` + `training.decision_brier_weight: 0.25` supervises the exact FP32 probability distribution over the `2..26` legal options with inverse-option-count rotation weighting.
   - Held-out `--decision-calibration` fits convex per-kind temperatures (`choice`, `truth`, `ordinal`) plus an additive `truth_yes_bias` logit offset served natively by `klab serve --decisions --decision-calibration`.

---

## HuggingFace Release Gate for `waymark-400m-active`

The `400M-active` (`671M` total) run is designated as our open-weights release candidate if it clears the Tier-1 parity bar:

1. **Permissive license closure**: `stage1a-400m-active-8b.yaml` restricts Stage-1 sources to permissive redistributable licenses (`CC0-1.0; Apache-2.0; CC-BY-4.0; ODC-By-1.0`). For Stage-2 SFT on a public Apache-2.0 release build, train on the `CC0-1.0` (`Open-Jev`) + `Apache-2.0` (`procedural-typed-decisions`) imports and keep `counterfactual-hotpotqa-long.yaml` (`CC-BY-SA-4.0`) strictly as a held-out evaluation suite so ShareAlike obligations never attach to the weights.
2. **Sealed decontamination receipt**: verify `0` exact or normalized `state` and `(state, question)` overlaps against all public JevBench items across every training shard.
3. **Promotion gate**: confirm `Intelligence >= 48` (`>= 64%` raw accuracy), `ECE <= 0.065`, and `p50 <= 25 ms` across paired seeds (`41, 43, 47`) on untouched held-out splits before publishing weights.

---

## Run the Recipe

Set `WORK` to a directory outside Git and `KLAB_WORK_DIR="$WORK/state"`. Copy `experiments/waymark/` declarations into `$WORK/`:

```sh
export WORK=/mnt/sparselab/waymark/run
export KLAB_WORK_DIR="$WORK/state"
mkdir -p "$WORK"
cp -R experiments/waymark/* "$WORK/"

# 1. Fit or verify the shared 16K ChatML tokenizer & import decision shards
klab tokenizer train "$WORK/tokenizer.yaml"
for f in "$WORK"/imports/*.yaml; do
  name=$(basename "$f" .yaml)
  klab data import-decisions "$f" --output "$WORK/imports/$name" > "$WORK/imports/$name.receipt.json"
done

# 2. Simulate & compile procedural worlds across 16 workers
klab corpus mechanisms simulate "$WORK/corpus/mechanisms-shards" --workers 16
klab corpus mechanisms compile "$WORK/corpus/mechanisms-shards" \
  --worlds-path "$KLAB_WORK_DIR/cache/corpus/mechanisms/procedural-worlds/<RECEIPT_KEY>/worlds.sqlite" \
  --workers 16 --output-dir "$WORK/corpus/mechanisms-compiled"

# 3. Prepare balanced isolated soft-decision SFT bundles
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

# 4. Train Next Target: Waymark 400M-Active (8.0B Stage 1a -> 8K Stage 1b -> Soft Decision Stage 2)
klab inspect "$WORK/stage1a-400m-active-8b.yaml" --explain
klab train "$WORK/stage1a-400m-active-8b.yaml" --runtime b70-xpu \
  --resource-envelope "$WORK/resources.yaml" --run-id waymark-400m-active-stage1a-41

klab config compose "$WORK/backbone-400m-active.yaml" "$WORK/stage1b-cooldown-8k.overlay.yaml" \
  --output "$WORK/stage1b-400m-active.yaml"
klab train "$WORK/stage1b-400m-active.yaml" --runtime b70-xpu \
  --resource-envelope "$WORK/resources.yaml" \
  --promote "$WORK/runs/waymark-400m-active-stage1a-41/checkpoints/latest.json" \
  --run-id waymark-400m-active-stage1b-41

klab config compose "$WORK/backbone-400m-active.yaml" "$WORK/stage2a-decisions-2k.overlay.yaml" \
  --output "$WORK/stage2a-400m-active.yaml"
klab train "$WORK/stage2a-400m-active.yaml" --runtime b70-xpu \
  --resource-envelope "$WORK/resources.yaml" \
  --promote "$WORK/runs/waymark-400m-active-stage1b-41/checkpoints/latest.json" \
  --run-id waymark-400m-active-stage2a-41

# 5. Evaluate on held-out suites & serve for JevBench
klab eval waymark-400m-active-stage2a-41 --runs-dir "$WORK/runs" \
  --checkpoint best.json --backend xpu --runtime b70-xpu \
  --decisions "$WORK/corpus/decision-shards/multi.validation.decisions.jsonl" \
  --decision-calibration "$WORK/corpus/decision-shards/multi.calibration.decisions.jsonl"

klab serve waymark-400m-active-stage2a-41 --runs-dir "$WORK/runs" \
  --checkpoint <SELECTED_GENERATION> --backend xpu --runtime b70-xpu \
  --port 8329 --model-id waymark --decisions \
  --decision-calibration "$WORK/runs/waymark-400m-active-stage2a-41/evaluations/<CALIBRATED_EVAL>.json"
```

To scale to `1.20B` (`backbone-1p2b.yaml`) or `2.40B` (`backbone-2p4b.yaml`) after confirming `400M-active`, compose the target backbone with the same stage overlays. For paired-seed confirmation (`41, 43, 47`) across local or remote workers, see [`worker.example.yaml`](worker.example.yaml).
