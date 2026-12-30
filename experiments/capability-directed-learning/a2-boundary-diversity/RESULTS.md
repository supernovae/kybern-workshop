# DarkMatter A2 Boundary Pair Proximity Pilot — Study Ledger (`RESULTS.md`)

## 1. Pinned Identity, Sizing & Quad-B70 Execution Contract

- **Repositories & Commits:**
  - `model-lab`: `d657c71b26bb56faaa07818dce408e63b470c68d` (PR `#846`, includes fused `F.rms_norm` on fast-weight PKM `(U, V)` operator codes; runtime `source_sha256: 9523fcdc901eaa8ce2f31b5f2d070d6d01c13ebaf55dba1ca71f0c33f258c112`). Zero trainer or model changes were made for this pilot.
  - `kybern-workshop` base `main`: `3ecab8aec31d7925d920af61d144843dff81a492`; canonical parent recipe [`A2_hybrid_fast_weights.yaml`](../../sparse-memory-ablations/A2_hybrid_fast_weights.yaml) (`sha256: d051d7bf24ebd5204cf3bd19ceb5f8023e6b92e9108518427a601ec0cb15ae12`, model name `darkmatter-ablation-a2-hybrid-fast-weights`).
- **Hybrid Parameter & Compute Sizing ([`a2_canonical_inspect.json`](receipts/a2_canonical_inspect.json)):**

| Model Name | Active Params (FLOP-bearing) | Sparse Lookup Params (PKM + Engram) | Active FLOPs / Token (`seq_len=4096`) | Total Declared Params |
| --- | ---: | ---: | ---: | ---: |
| `darkmatter-ablation-a2-hybrid-fast-weights` | `187,583,554` | `151,069,952` | `2,013,583,872` | `338,623,042` |

- **Hardware & Runtime Profile ([`b70_dm_doctor_receipt.json`](receipts/b70_dm_doctor_receipt.json)):**
  - Registered pilot runtime: 4× `Intel(R) Arc(TM) Pro B70 Graphics` (`torch 2.15.0+xpu`), `parallel.mode: zero2` (`device_index: 0, secondary_device_indices: [1, 2, 3]`), `precision: bf16`, `master_weight_dtype: bf16_sr`, `attention.implementation: flex`, `trunk_loop: {num_loops: 3, local_window_size: 64}`, `memory_storage: device`, `compile_transformer_blocks: true`, `compile_output_head_loss: false`, `output_head_chunk_tokens: 2048`.
- **Frozen Schedule & Data Path Disclosure:**
  - Fresh-start initialization (`scope.continuation: FRESH`) across matched seeds `43` and `47`; **step-0 `.safetensors` weight shards verified byte-identical within each seed** ([`init_weight_parity.json`](receipts/init_weight_parity.json)).
  - Budget: `153` updates × `131,072` global applied targets/update (`micro_batch_size=1, gradient_accumulation=32, seq_len=4096` across 4 ZeRO-2 shards) = **`20,054,016` supervised targets** (`4,896` full blocks, exact `1.0×` single-epoch pass).
  - Shared short schedule overrides: `optimizer.warmup_steps: 16` (`muon_adamw`, `lr_schedule: wsd`), `evaluation.every_steps: 38` (`max_batches: 16`), `checkpoint: {every_steps: null, save_on_new_best: false, background: true, steps: [0, 38, 76, 114, 153]}`.
  - Native `dataset.source: local_text` (`klab data prepare --cold-verify`) used identically for both arms (`tokenizer_sha256: c745e8c768cb2ec0b1a08975bd34904e3d11b4f2b992e08f85b250c998d599bc`). Because this uses plain-text role ID `0` rather than role-segmented `local_token_mixture`, absolute loss/probe values are **not** directly comparable to production-mixture A2 runs.

## 2. Physical Sealed-Block Audit ([`block_audit_receipt.json`](receipts/block_audit_receipt.json))

| Audited Invariant | Arm A (`separated`) | Arm B (`copacked`) | Status |
| --- | ---: | ---: | --- |
| Prepared `train` `.npy` SHA-256 | `294e30caefa89a3e…` | `b0f8f78f28a46b30…` | Verified |
| Packed positions / full `4,096`-token blocks | `20,054,017` / `4,896` | `20,054,017` / `4,896` | Exact match |
| `<pad>` (`id=0`) tokens / masked targets / trailing remainder | `0` / `0` / `0` | `0` / `0` / `0` | Zero padding |
| Worked synthetic examples intact inside single block | `36,864 / 36,864` | `36,864 / 36,864` | Zero boundary splits |
| Synthetic token share vs permissive natural background | `8.2758%` / `91.7242%` | `8.2758%` / `91.7242%` | Byte-matched per block |
| Real sibling pairs in **same** `4,096`-token block | `0 / 18,432` | `18,432 / 18,432` | Clean separation vs co-packing |
| `<eos>` (`id=3`) or Engram resets (`[3,5,13]`) between co-packed siblings | n/a | `0 / 18,432` | Unobstructed causal span |
| Co-packed answer-to-answer distance (min / median / max tokens) | n/a | `43` / `44` / `46` | Within Pass 1–3 global `4096` KV **and** Pass 2–3 `64`-tok local window |
| Template-disjoint unrelated partners in Arm A local slots | `18,432 / 18,432` | n/a | Local dose controlled (Arm C redundant) |

## 3. Training Telemetry & Post-#846 Fast-Weight Health ([`execution_records.json`](receipts/execution_records.json))

*Training progress and background validation loss are reported strictly as health/parity checks—never as evidence of boundary rule transfer.*

| Run ID | Arm | Seed | Wall (s) | Steady `tok/s` | Step-0 Val Loss | Step-153 Val Loss | `erank_working / D` | PKM Top-1% Share | Terminal Checkpoint SHA-256 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `a2-diversity-separated-s43` | A (`separated`) | `43` | `528.9` | `48,532.6` | `12.0192` | `5.5856` | `0.2834` | `0.5890` | `f7fccb186e46ef0d…` |
| `a2-diversity-copacked-s43` | B (`copacked`) | `43` | `527.1` | `48,440.2` | `12.0192` | `5.5847` | `0.3227` | `0.5402` | `b11d79a31679869a…` |
| `a2-diversity-separated-s47` | A (`separated`) | `47` | `506.6` | `48,916.5` | `11.9993` | `5.5620` | `0.3200` | `0.4997` | `93755d9cfeb29c5a…` |
| `a2-diversity-copacked-s47` | B (`copacked`) | `47` | `526.0` | `48,748.3` | `11.9993` | `5.5786` | `0.3054` | `0.5712` | `4be8c21100bac7a8…` |

## 4. Paired Boundary Evaluation Results (`klab eval` + `score_boundary_study.py`)

### 4.1 Primary Held-Out Development Split (`development`, 64 families = 640 items, `quadratic-plus-linear` & `shifted-scale`)

| Seed | Relation | Arm A (`separated`) | Arm B (`copacked`) | Paired `(both / A_only / B_only / neither)` | `B - A` | Exact McNemar $p$ |
| ---: | --- | --- | --- | --- | ---: | ---: |
| `43` | `code-flip` | `10/64` (`15.62%`, Wilson `[8.7%, 26.4%]`) | `0/64` (`0.00%`, `[0.0%, 5.7%]`) | `0 / 10 / 0 / 54` | `-15.62 pp` | `0.0020` |
| `43` | `code-preserve` | `22/64` (`34.38%`, `[23.9%, 46.6%]`) | `32/64` (`50.00%`, `[38.1%, 61.9%]`) | `7 / 15 / 25 / 17` | `+15.62 pp` | `0.1539` |
| `43` | `code-rename` / `code-full` | `0/64` (`0.00%`) / `0/64` (`0.00%`) | `0/64` (`0.00%`) / `0/64` (`0.00%`) | `0 / 0 / 0 / 64` | `0.00 pp` | `1.0000` |
| `43` | `table-flip` / `table-preserve` / `table-full` | `0/64` (`0.00%`) across all 3 | `0/64` (`0.00%`) across all 3 | `0 / 0 / 0 / 64` | `0.00 pp` | `1.0000` |
| `47` | `code-flip` | `1/64` (`1.56%`, `[0.3%, 8.3%]`) | `2/64` (`3.12%`, `[0.9%, 10.7%]`) | `0 / 1 / 2 / 61` | `+1.56 pp` | `1.0000` |
| `47` | `code-preserve` | `29/64` (`45.31%`, `[33.7%, 57.4%]`) | `30/64` (`46.88%`, `[35.2%, 58.9%]`) | `4 / 25 / 26 / 9` | `+1.56 pp` | `1.0000` |
| `47` | `code-rename` / `code-full` | `0/64` (`0.00%`) / `0/64` (`0.00%`) | `0/64` (`0.00%`) / `0/64` (`0.00%`) | `0 / 0 / 0 / 64` | `0.00 pp` | `1.0000` |
| `47` | `table-flip` / `table-preserve` / `table-full` | `0/64` (`0.00%`) across all 3 | `0/64` (`0.00%`) across all 3 | `0 / 0 / 0 / 64` | `0.00 pp` | `1.0000` |

### 4.2 Diagnostic Controls (`known_control`, `development_incontext`, `--ranking`, & Seed-43 Curve)

- **In-distribution training templates on fresh integer states (`known_control`, 192 families = 1,920 items):**
  - `code-flip`: Seed `43` A=`1/192` (`0.52%`) vs B=`0/192` (`0.00%`, $p=1.0000$); Seed `47` A=`3/192` (`1.56%`) vs B=`7/192` (`3.65%`, $p=0.3438$).
  - `code-preserve`: Seed `43` A=`57/192` (`29.69%`) vs B=`96/192` (`50.00%`, $p=0.0011$); Seed `47` A=`91/192` (`47.40%`) vs B=`93/192` (`48.44%`, $p=0.9378$).
  - `code-rename` / `table-*`: `0/192` (`0.00%`) in both arms across both seeds (`gen_caps`: Seed `43` A=`6`, B=`6`; Seed `47` A=`4`, B=`57`).
  - *Diagnostic takeaway:* Even on the **exact 6 training templates**, neither arm solved `<` vs `<=` boundary discrimination at 20M fresh-start tokens (`code-flip` `0.0%–3.6%`, far below the `25.0%` random binary pair baseline).
- **Greedy item & format error breakdown (`development`, `max_new_tokens=6`, zero length-cap truncations on `development`):**
  - Arm B (`copacked`) achieved **`100%` valid binary surface output (`128/128` on `code-flip` and `128/128` on `code-preserve`, 0 non-binary stops) on both seeds**, whereas Arm A had residual non-binary stops (`25` and `24` items on Seed `43`; `4` and `3` on Seed `47`).
  - However, on this evaluation, **Arm B collapsed onto a near-constant `"1"` label bias** (`pred_1 = 317` vs `pred_0 = 10` on Seed `43`; `pred_1 = 323` vs `pred_0 = 44` on Seed `47`), which mechanically yields `50.0%` item accuracy, `~50%` `code-preserve` (passing all `"1, 1"` pairs), and `~0%` `code-flip` (which requires opposite answers `"0"` and `"1"`). On Seed `43`, Arm A emitted a mixed `"0"`/`"1"` prior (`pred_0 = 135, pred_1 = 88`), producing `10/64` (`15.62%`) `code-flip` pairs—still below the `25%` random-pair chance level—while on Seed `47` Arm A leaned `"0"` (`pred_0 = 341, pred_1 = 36`, `1/64` `code-flip`).
  - On zero-shot `table-*` (`State:` / `Condition:`) prompts, all 4 runs stopped immediately with empty newline (`non_01_stop = 128/128`), confirming a strict prompt-format bottleneck when `Answer:` does not follow `Python:`.
- **Two-shot in-context sibling diagnostic (`development_incontext`, 64 families = 640 items):**
  - Prefixing two worked sibling examples did **not** lift `code-flip` (`2/64` vs `0/64` on Seed `43`; `3/64` vs `2/64` on Seed `47`), showing that these two demonstrations were not enough to solve the task; the probe does not isolate the failed subskill.
  - However, Arm B (`copacked`, trained on `\n\n`-joined multi-example composites) showed markedly stronger multi-example format continuation: on Seed `43`, `code-rename` item accuracy rose to `64/128` (`128/128` valid binary form vs `47/128` in Arm A), and on Seed `47`, zero-shot `table-preserve` jumped from `0/64` (Arm A) to **`17/64` (`26.56%`, McNemar $p < 0.0001$)** in Arm B!
- **Secondary binary log-likelihood ranking diagnostic (`development.ranking.json`, 640 items / 128 flip pairs):**
  - Overall item accuracy is near the `50.0%` chance level in every run: Seed `43` A=`50.78%` (`joint_accuracy = 5.08%`, mean margin `+0.0045`), B=`50.00%` (`joint = 0.00%`, margin `+0.0067`); Seed `47` A=`49.38%` (`joint = 0.78%`, margin `-0.0152`), B=`49.92%` (`joint = 1.37%`, margin `+0.0090`). Ranking eliminates greedy stop/format failures and confirms that neither arm acquired boundary log-odds separation at 20M fresh-start tokens.
- **Seed-43 development milestone curve (`steps 38, 76, 114, 153`):**
  - `code-flip` (`A / B` out of `64`): step `38` `0 / 0` -> step `76` `0 / 0` -> step `114` `3 / 0` -> step `153` `10 / 0`.
  - `code-preserve` (`A / B` out of `64`): step `38` `32 / 32` -> step `76` `32 / 32` -> step `114` `23 / 32` -> step `153` `22 / 32`.

### 4.3 Closed One-Shot Terminal Check (`final`, 64 families = 640 items, `reflected-affine` & `translated-square`)

*Evaluated once at terminal step `153` only ([`results/final-oneshot/`](results/final-oneshot/)) and excluded from [`study.json`](study.json).*

| Seed | `code-flip` (`A` vs `B`) | `code-preserve` (`A` vs `B`) | `code-rename` / `code-full` | `table-flip` / `table-preserve` / `table-full` |
| ---: | --- | --- | --- | --- |
| `43` | `2/64` (`3.12%`) vs `0/64` (`0.00%`, $p=0.50$) | `32/64` (`50.00%`) vs `33/64` (`51.56%`, $p=1.00$) | `0/64` vs `0/64` | `0/64` vs `0/64` |
| `47` | `0/64` (`0.00%`) vs `2/64` (`3.12%`, $p=0.50$) | `25/64` (`39.06%`) vs `26/64` (`40.62%`, $p=1.00$) | `0/64` vs `0/64` | `0/64` vs `0/64` |

## 5. Nearby Prior Art Pins

1. **ContraCode — Contrastive Code Representation Learning (Jain et al., 2021, *arXiv:2007.04973*):** Motivates pairing minimally differing program variants vs semantics-preserving renames (`code-rename`) so representations separate functional boundary edits (`<` vs `<=`) from surface identifier changes (`a, b` -> `u, v`). *What it does not prove:* ContraCode trains encoder representations with an explicit contrastive loss on pretrained/parsed programs; it does not establish that causal next-token co-packing from random initialization teaches arithmetic execution in 20M tokens.
2. **CFQ — Measuring Compositional Generalization (Keysers et al., ICLR 2020, *arXiv:1912.09713*):** Motivates splitting strictly on **program construction family** (`quadratic-plus-linear`, `shifted-scale`, `linear-diff`, `step-floor`) while matching primitive atoms (`+`, `-`, `*`, `<`, `<=`, small integers) and reporting paired family consistency (`code-full`). *What it does not prove:* Compositional split hygiene prevents template leakage, but cannot yield non-zero compound-family transfer when in-distribution `known_control` accuracy has not yet emerged above chance.
3. **In-Context Pretraining: Language Modeling Beyond Document Boundaries (Shi et al., ICLR 2024, *arXiv:2310.10638*):** Demonstrates that grouping related documents into the same pretraining context window improves cross-document conditioning and in-context continuation. *What it does not prove:* Consistent with Shi et al., our co-packed Arm B immediately learned cleaner multi-example surface formatting (`100%` binary form on `Python:` items and `+26.6 pp` on two-shot `table-preserve` in Seed `47`), but sequence composition alone does not substitute for base pretraining token horizon needed to compute integer expressions.

## 6. Evidence Classification, Single Recommendation & Unverified Items

- **Actual Evidence Shape:** **`insufficient evidence` (pre-emergence capability floor at 20M fresh-start tokens) + `mixed across seeds` on `code-flip` (`-15.62 pp` on Seed `43` vs `+1.56 pp` on Seed `47`), with `format-limited` zero-shot `table-*` and `code-rename` transfer.**
  - Co-packing (`Arm B`) cleanly improved canonical binary output formatting (`128/128` valid form on `code-flip`/`code-preserve` across both seeds) and two-shot multi-example continuation (`development_incontext`), with similar throughput (`~48.6k tok/s`), background validation loss (`~5.58`), or PKM fast-weight rank (`erank_working/D ≈ 0.31`).
  - However, because a fresh-start 338.6M-parameter A2 model at `20.05M` total tokens (`val_loss ≈ 5.57`) shows near-chance binary ranking on development and 0.0% to 3.6% exact code-flip on familiar templates with fresh values, co-packing caused Arm B to settle on a cleaner majority-class `"1"` label prior without reliably distinguishing `<` from `<=` at equality.
- **Single Recommendation — Iterate One Bounded Experimental Knob (Parent Checkpoint Horizon):**
  - **Do not promote fresh-start co-packing to a larger production run yet.** Instead, keep the exact audited zero-pad `separated` vs `copacked` packs, `8.28%` synthetic dose, and evaluation panels fixed, and **change one knob: initialize both arms from the 300M-token Gate-1 `A2` candidate checkpoint, if its data lineage excludes the test families** (`darkmatter-ablation-a2-hybrid-fast-weights`) rather than step-0 random weights. Re-screen on `development` + `known_control` across seeds `43` and `47` once `known_control` `code-flip` clears the `25%` random-pair baseline.
- **What Remains Unverified:**
  1. Whether `copacked` beats `separated` on exact `<` vs `<=` boundary discrimination once initialized from a pretrained A2 checkpoint capable of basic Python integer evaluation (`known_control` `code-flip > 25%`).
  2. Behavior under the production `local_token_mixture` role-segmented pipeline (`klab corpus materialize-mixture` / `verify-mixture --audit` / `klab preflight`).
  3. Zero-shot `State:/Condition:` table transfer when non-boundary table formatting examples are present in shared background data.
  4. Mid-run preemption/resume dynamics (`--resume`), as all 4 quad-B70 runs completed continuously in ~8.5 minutes each (`resume_level: "full"` verified statically via `klab checkpoint verify`).

## 7. Wider held-out loss check (forward only)

The pilot evaluated 16 blocks (65,536 targets). On one B70, we reloaded the same four step-153 checkpoints and scored every complete block in their identical validation pack: **537 blocks, 2,199,552 targets** each. The first 16 blocks reproduce the original training-time evaluation within 0.002 nats per run. The tail adds 521 previously unscored blocks from this same split; this is broader coverage, not a second independent corpus. No training or behavioral-panel rerun.

| Seed | First 16: separated | First 16: co-packed | Full: separated | Full: co-packed | Full co-packed minus separated (nats) |
| --- | ---: | ---: | ---: | ---: | ---: |
| 43 | 5.58543 | 5.58461 | 5.98566 | 5.96412 | -0.02155 |
| 47 | 5.56211 | 5.57862 | 5.95635 | 5.98567 | +0.02933 |

On the previously unscored tail alone, co-packed minus separated was **-0.02218** nats at seed 43 and **+0.02972** at seed 47. Seed 47's separated-arm gain is not confined to the original short slice. These are two seeds and a single validation pack; this diagnostic does not establish a general preference for either packing recipe or change the boundary-transfer result.

[Checkpoint-linked evaluation and per-block score receipt](results/wider-validation-loss.json).
