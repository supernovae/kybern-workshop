# DarkMatter-Zero Seed Fabric

This campaign isolates the smallest end-to-end verification fabric for a
**Zero-Identity Symbolic Transducer + Waymark-Seed Gate**, without altering
existing `experiments/darkmatter/` or `experiments/waymark/` declarations.

**Records & Iteration Ladder:**
- [2026-12-22 Rung 3b Intel Arc Pro B70 Capability Pilot](results/2026-12-22-rung3b-xpu-pilot.md) *(latest — `SUITE_VERSION=10` v2 capability expansion on the `43.23M`-active core: **`multi_hop_calc` (2–4 ops) = `16/16` (`1.000`)**, **`underspecified` = `16/16` (`1.000`)**, **`v1` regression = `0.875` exec / `1.000` parse/abstain/egress**, **`wm3b` 15.54M Waymark = `0.9281` 16-state joint acc & `0.9322` `op_entailment_ok`** on 9,600 v2 triples, `zero_shot_unseen_schema` = `0.875` parse / `0.438` exec, `0` persona leaks; Engram ablation `-19.8 pts` vs PKM near-zero)*
- [2026-12-22 Rung 3a Intel Arc Pro B70 Scaling Pilot](results/2026-12-22-rung3a-xpu-pilot.md)
- [2026-12-22 Rung 2d Intel Arc Pro B70 Pilot](results/2026-12-22-rung2d-xpu-pilot.md)
- [2026-12-22 Rung 2c Intel Arc Pro B70 Pilot](results/2026-12-22-rung2c-xpu-pilot.md)
- [2026-12-21 Rung 2b Intel Arc Pro B70 Pilot](results/2026-12-21-rung2b-xpu-pilot.md)
- [2026-12-21 Rung 2a Intel Arc Pro B70 Pilot](results/2026-12-21-rung2a-xpu-pilot.md)
- [2026-12-21 Rung 1b Intel Arc Pro B70 Pilot](results/2026-12-21-rung1b-xpu-pilot.md)
- [2026-12-21 Rung 1 Intel Arc Pro B70 Pilot](results/2026-12-21-rung1-xpu-pilot.md)
- [2026-12-21 Rung 0 Intel Arc Pro B70 Seed Pilot & 5-Rung Ladder](results/2026-12-21-seed-xpu-pilot.md)

## Status Snapshot (Rung 3b Completed — `1.000` Multi-Hop Chains, `0.928` 15M Waymark, Zero-Shot Unseen Schemas Active)

- **V2 Capability Expansion (`dm3b-ssa-warmstart-xpu`, `43.23M` active / `72.02M` total, warm-started from `dm3a-lexical-base-40m-xpu`):** Trained on `48,000` v2 skeletons (10 train domains, 2–4 hop `CALC` chains, 8 train `HALT_RESIDUAL` modifier families, 15% byte-OOV, 10% zero-ID replay; `best_val = 0.02783@1000`, `grmc/ssi = +0.2153`, `dev = 1.000` across all 24 items). On the `n = 96` v2 held-out suite (`SUITE_VERSION = 10`, 6 capability slices × 16 items):
  - **`multi_hop_calc` (2–4 ops):** **`1.000` (`16/16`)** parse, counterfactual execution, and zero-identity egress at `K=1` greedy.
  - **`underspecified` (`HALT_CLARIFY`):** **`1.000` (`16/16`)** parse, execution, and egress.
  - **`out_of_scope`:** `1.000` parse/egress, `0.875` (`14/16`) execution.
  - **`zero_shot_unseen_schema` (`turbine_blades`, `freight_vessels`, `cryo_tanks`):** `0.812` (`K=1`) / `0.875` (`K=4` veto) parse, `0.375` (`best`) / `0.438` (`latest`) exact execution.
  - **`halt_residual` (3 unseen modifier families):** `0.500` (`K=1`) / `0.625` (`K=4` veto) parse, `0.250` (`4/16`) exact span match, `0.625` egress (`0` prompt leaks and `0` lexicon violations across all 96 items).
  - **Overall (`n = 96`):** `K=1` `0.885` parse / `0.698` exec / `0.913` abstain F1 / `0.917` egress / `0.853` composite; `K=4` `wm3b` veto-only **`0.917` parse / `0.698` exec / `0.933` abstain F1 / `0.866` composite** (`+3` rescued, `0` regressions). On unchanged `v1` (`n = 64`), `dm3b best` holds **`1.000` parse/abstain/egress and `0.875` exec (`0.969` composite)**.
- **V2 15.54M Waymark-4bit (`wm3b-waymark-4bit-15m-xpu`):** Campaign-best **`0.9281` 16-state joint accuracy** (`joint_nll = 0.2119`, `0.9975` provenance, `0.9951` sufficiency, `0.9952` scope, **`0.9322` `op_entailment_ok`**, `0.8833` corruption rejection) across `9,600` held-out v2 triples.
- **V2 Surgical Memory Ablation (`n = 96`):** Zeroing Engram drops `cf_exec_acc` by **`-19.8 pts`** (`0.698 -> 0.500`; `out_of_scope 14/16 -> 4/16`, `multi_hop_calc 16/16 -> 12/16`), while zeroing `UltraMem v2` PKM on top leaves ingress execution unchanged on 5 of 6 slices (`pkm_rms = 0.0315`) and trims `-3` `[EGRESS]` items.
- **Next step (Rung 3c before unsealing `final` in Rung 4):** Replace the 8 fixed training `HALT_RESIDUAL` phrases with procedural/combinatorial span generation, restrict `complete_compute` `LOOKUP.fields` to prompt-referenced columns so unseen-schema tasks do not require guessing an unmentioned column, and add procedural 3-letter key prefixes to eliminate the `"VSL6597" -> "SL6597"` quote-boundary drop. See [2026-12-22 Rung 3b Capability Pilot](results/2026-12-22-rung3b-xpu-pilot.md).

## Architecture & Zero-Identity Contract

1. **`[INGRESS]` (`darkmatter-seed-15m-ssa.yaml` / `darkmatter-seed-15m-sexpr.yaml`):**
   Lowers a live schema header (`<|schema|>`) and noisy user prompt (`<|ingress|>`)
   into strictly typed serialized IR (`<|ir|>`) with target-only loss masking
   (`loss_mode: target_only`) and zero ChatML or persona/assistant markers.
2. **Compiler & Waymark-Seed Gate (`waymark-seed-4m.yaml`):**
   `klab.ir` enforces hard zero-fallback syntax parsing (`SyntaxReject`) and
   static literal provenance (`verify_static_provenance`), paired with a ~4M
   discriminative gate predicting the 8 exact joint states of
   `[provenance_ok, sufficiency_ok, scope_ok]` in one forward pass after
   `<|gate|>` using `waymark_gate_v1` (`decision_kl + Brier`, zero ChatML).
3. **4-Op SQLite Micro-World (`SqliteMicroWorld`):**
   Deterministically executes valid `LOOKUP`, `CALC`, `HALT_CLARIFY`,
   `OUT_OF_SCOPE`, and `EMIT` programs against counterfactually seeded SQLite
   worlds, returning an immutable `VerifiedTrace`.
4. **`[EGRESS]` (Context-Wiped):**
   `format_egress_input(trace: VerifiedTrace) -> str` feeds only the
   `VerifiedTrace` (`<|trace|> ... <|egress|>`) into the transducer to render
   terse, pronoun-free declarative English checked by the hard Zero-Identity
   Lexicon Filter.

### Waymark-Seed Gate: Zero-Identity Joint vs ChatML vs Independent BCE

- **ChatML `decision_kl` (`experiments/waymark/`):** Fits general human-facing
  decision APIs, but `<|im_start|>assistant` embeds assistant persona framing.
- **Independent 3-logit BCE head:** Scores `[provenance_ok, sufficiency_ok, scope_ok]`
  independently, ignoring correlations (e.g. out-of-scope hallucinations that
  also fabricate literals) and adding a separate non-LM classification head.
- **Zero-Identity `waymark_gate_v1` 8-State Joint `decision_kl + Brier`
  (this campaign):** Uses zero ChatML tokens (`<|gate|>` -> single-token label
  `A..H`), captures full joint probability `P(accept) = P(1, 1, 1)` plus exact
  calibrated marginals `[P(provenance_ok), P(sufficiency_ok), P(scope_ok)]`,
  and reports per-bit BCE, per-bit F1, and corruption rejection accuracy via
  `klab eval --waymark-gate`.

## Declarations

| File | Purpose |
| --- | --- |
| `tokenizer.yaml` | Compact `2048`-vocab ByteLevel BPE (`<= 4096`, Xe2 256-aligned) with zero-identity structural tokens (`waymark_gate_v1`) |
| `darkmatter-seed-15m-ssa.yaml` | ~15M hybrid (`SubspaceBus` + shared fast-weight PKM + RAM-resident Engram + GRMC `RankMe`/`SSI`), flat SSA IR arm |
| `darkmatter-seed-15m-sexpr.yaml` | Exact matched-FLOP twin of the SSA arm trained on nested SExpr IR |
| `waymark-seed-4m.yaml` | ~4M isolated Waymark-Seed discriminative gate over `(prompt, schema, candidate_ir)` triples |
| `try-sexpr-vs-ssa.yaml` | `kind: run_config` candidate pointing to `darkmatter-seed-15m-sexpr.yaml` for `klab try` |
| `xpu-b70.overlay.yaml` | Intel Arc Pro B70 BF16 + FlexAttention execution overlay (Rung 0, 1,000 steps) |
| `tokenizer-rung1.yaml` | Rung 1 `2048`-vocab zero-identity tokenizer fitted on the 32K-skeleton high-cardinality corpus |
| `darkmatter-rung1-15m-ssa.yaml` | Rung 1 15M SSA variant adding `CPLMPointerHead` (`proj_dim=128, max_window=512, max_copy_prob=0.85`) over the 32K corpus |
| `darkmatter-rung1-15m-sexpr.yaml` | Exact matched-FLOP SExpr twin of `darkmatter-rung1-15m-ssa.yaml` |
| `waymark-rung1-4m.yaml` | Rung 1 4M Waymark gate targeting the 32K-skeleton (~57.6K train triples) corpus |
| `try-rung1-sexpr-vs-ssa.yaml` | `kind: run_config` candidate pointing to `darkmatter-rung1-15m-sexpr.yaml` for Rung 1 `klab try` |
| `xpu-b70-rung1.overlay.yaml` | Intel Arc Pro B70 BF16 + FlexAttention execution overlay for Rung 1 (2,000 steps ≈ 1.11 epochs) |
| `tokenizer-rung1b.yaml` | Rung 1b `2048`-vocab pure `ByteLevel` tokenizer fitted on hash-bucketed `0000..9999` keys + procedural missing symbols |
| `darkmatter-rung1b-15m-ssa.yaml` | Rung 1b 15M SSA variant (selected primary wire format) with `CPLMPointerHead` over the 32K Rung 1b corpus |
| `darkmatter-rung1b-15m-sexpr.yaml` | Exact matched-FLOP SExpr twin of `darkmatter-rung1b-15m-ssa.yaml` |
| `waymark-rung1b-4m.yaml` | Rung 1b 4M Waymark gate (`99.50%` positive accept / `98.47%` hybrid rejection on 6,400 held-out triples) |
| `try-rung1b-sexpr-vs-ssa.yaml` | `kind: run_config` candidate pointing to `darkmatter-rung1b-15m-sexpr.yaml` for Rung 1b `klab try` |
| `xpu-b70-rung1b.overlay.yaml` | Intel Arc Pro B70 BF16 + FlexAttention overlay with 400-step WSD 1-sqrt cooldown (`100 + 1500 + 400`, `6e-4 -> 6e-5`) |
| `tokenizer-rung2a.yaml` | Rung 2a `4096`-vocab pure `ByteLevel` tokenizer fitted on persona-filtered Wikipedia + FineMath + Python (`0` lexicon violations) |
| `darkmatter-rung2a-15m-lexical-base.yaml` | Dedicated zero-identity 15.7M lexical pretraining base (`32.8M` clean tokens, exact shape/tokenizer parity for `parent_checkpoint`) |
| `darkmatter-rung2a-15m-ssa-scratch.yaml` | Rung 2a 15.7M SSA baseline arm (+15% byte-OOV copy, from scratch) |
| `darkmatter-rung2a-15m-ssa-warmstart.yaml` | Rung 2a 15.7M SSA warm-start arm (`training.parent_checkpoint` = zero-identity lexical base) |
| `waymark-rung2a-4m.yaml` | Rung 2a 4.5M Waymark gate (4,096-vocab twin for best-of-`K` candidate IR reranking) |
| `try-rung2a-warmstart-vs-scratch.yaml` | Single-variable comparable `klab try` comparing lexical warm-start vs scratch |
| `xpu-b70-rung2a-lexical.overlay.yaml` | Intel Arc Pro B70 BF16 + FlexAttention overlay for 32.8M-token zero-identity lexical pretraining (`153K tok/s`) |
| `darkmatter-rung2b-15m-lexical-base.yaml` | Rung 2b 15.7M zero-identity lexical base (`98.3M` persona-filtered FineWiki/FineMath/FineWeb-Edu/Python tokens, `174.7K tok/s`) |
| `waymark-rung2b-4m-lexical-base.yaml` | Rung 2b 4.5M zero-identity lexical base (`98.3M` tokens, `499.1K tok/s`) giving Waymark-4bit English synonym priors |
| `waymark-rung2b-4m.yaml` | Rung 2b 4-bit (`16`-state `A..P`, adding `op_entailment_ok`) Waymark gate warm-started from `waymark-rung2b-4m-lexical-base` |
| `darkmatter-rung2b-15m-ssa-warmstart.yaml` | Rung 2b gentle warm-start (`cosine 1.5e-4 -> 1.5e-5`, `sparse 1.5×`, `missing=[ sym ]`, 15% byte-OOV, 10% zero-ID replay) |
| `darkmatter-rung2b-15m-ssa-scratch.yaml` | Rung 2b matched-corpus scratch control isolating ByteLevel alignment + replay from gentle lexical warm-start |
| `xpu-b70-rung2b-lexical.overlay.yaml` | Intel Arc Pro B70 BF16 + FlexAttention overlay for 98.3M-token lexical bases (`6,000` steps with 1,000-step WSD cooldown) |
| `xpu-b70-rung2b-warmstart.overlay.yaml` | Intel Arc Pro B70 BF16 + FlexAttention overlay for 3,000-step gentle warm-start (`cosine 1.5e-4 -> 1.5e-5`, `memory_table_lr_multiplier=1.5`) |
| `darkmatter-rung2c-15m-ssa-warmstart.yaml` | Rung 2c 15.7M SSA warm-start over expanded 24-template / 18-OOS disjoint train phrasing (`1.000` parse/abstain/egress, `0.719` exec, `0.930` composite) |
| `waymark-rung2c-4m.yaml` | Rung 2c 4-bit Waymark gate over expanded 24-template train phrasing (`1.000` sufficiency, `0.800` `op_entailment_ok` on 6,400 triples) |
| `darkmatter-rung2d-15m-ssa-warmstart.yaml` | Rung 2d 15.7M SSA warm-start over compare-sign-aligned train corpus (`best_val=0.02168`, `SSI=+0.1182`, `0.734` exec / `0.969` parse / `1.000` egress under `K=4` veto-only) |
| `darkmatter-rung3a-40m-lexical-base.yaml` | Rung 3a `43.23M`-active (`72.02M` total, `d=512, 12L`) zero-identity lexical base pretrained on `301.47M` persona-free tokens across 4× B70 `zero2` |
| `darkmatter-rung3a-40m-ssa-warmstart.yaml` | Rung 3a `43.23M`-active SSA specialization (`best_val=0.01012`, `K=1` greedy `1.000` parse/abstain/egress, `0.906` exec, `0.977` composite on `n=64`) |
| `waymark-rung3a-15m-lexical-base.yaml` | Rung 3a `15.54M`-active (`19.65M` total, `d=384, 8L`) Waymark lexical base pretrained on `301.47M` zero-ID tokens across 4× B70 `zero2` |
| `waymark-rung3a-15m.yaml` | Rung 3a `15.54M`-active 4-bit Waymark gate (`1.000` suff/scope, `0.9975` prov, `0.872` `op_entailment_ok`, `0.870` 16-state joint acc) |
| `xpu-b70-rung3a-lexical-4gpu.overlay.yaml` | 4× Intel Arc Pro B70 `zero2` + `bf16_sr` + FlexAttention overlay (`4,600` steps = `301.47M` tokens with 800-step WSD cooldown) |
| `xpu-b70-rung3a-warmstart.overlay.yaml` | Single-B70 `bf16_sr` + FlexAttention specialization overlay (`3,000` steps, `cosine 1.2e-4 -> 1.2e-5`, `memory_table_lr_multiplier=1.5`) |
| `darkmatter-rung3b-40m-ssa-warmstart.yaml` | Rung 3b `43.23M`-active v2 SSA specialization (10 train domains, 2–4 hop `CALC`, `HALT_RESIDUAL`, warm-started from `dm3a-lexical-base-40m-xpu`) |
| `waymark-rung3b-15m.yaml` | Rung 3b `15.54M`-active v2 4-bit Waymark gate (`0.9281` 16-state joint acc, `0.9322` `op_entailment_ok` across 9,600 held-out v2 triples) |

## Commands

Run from `kybern-workshop/campaigns/darkmatter-zero/` (outputs go under `../../work/darkmatter-zero/`, outside Git):

```sh
# 1. Compile 4,000-skeleton paired SSA / SExpr + Waymark-Seed corpus
klab corpus compile-logic \
  --output ../../work/darkmatter-zero/corpus \
  --skeletons 4000 --seed 42

# 2. Fit the shared <= 4096 zero-identity tokenizer
klab tokenizer train tokenizer.yaml

# 3. Inspect active/sparse parameter & FLOP parity
klab inspect darkmatter-seed-15m-ssa.yaml --explain
klab inspect darkmatter-seed-15m-sexpr.yaml --explain
klab inspect waymark-seed-4m.yaml --explain

# 4. CPU FP32 readiness smoke (prepare, 50-step train, counterfactual concordance eval)
klab data prepare darkmatter-seed-15m-ssa.yaml
klab train darkmatter-seed-15m-ssa.yaml --run-id dm0-seed-15m-ssa-cpu
klab eval dm0-seed-15m-ssa-cpu --runs-dir ../../work/darkmatter-zero/runs \
  --checkpoint latest.json --concordance-ir --ir-format ssa

klab data prepare darkmatter-seed-15m-sexpr.yaml
klab train darkmatter-seed-15m-sexpr.yaml --run-id dm0-seed-15m-sexpr-cpu
klab eval dm0-seed-15m-sexpr-cpu --runs-dir ../../work/darkmatter-zero/runs \
  --checkpoint latest.json --concordance-ir --ir-format sexpr

klab data prepare waymark-seed-4m.yaml
klab train waymark-seed-4m.yaml --run-id dm0-waymark-seed-4m-cpu
klab eval dm0-waymark-seed-4m-cpu --runs-dir ../../work/darkmatter-zero/runs \
  --checkpoint latest.json \
  --waymark-gate ../../work/darkmatter-zero/corpus/waymark_gate.validation.jsonl

# 5. XPU matched-FLOP klab try comparison (compose B70 XPU configs, then run try)
klab config compose darkmatter-seed-15m-ssa.yaml xpu-b70.overlay.yaml \
  --output ../../work/darkmatter-zero/dm0-ssa-xpu.yaml
klab config compose darkmatter-seed-15m-sexpr.yaml xpu-b70.overlay.yaml \
  --output ../../work/darkmatter-zero/dm0-sexpr-xpu.yaml
```
