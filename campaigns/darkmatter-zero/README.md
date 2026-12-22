# DarkMatter-Zero Seed Fabric

This campaign isolates the smallest end-to-end verification fabric for a
**Zero-Identity Symbolic Transducer + Waymark-Seed Gate**, without altering
existing `experiments/darkmatter/` or `experiments/waymark/` declarations.

**Records & Iteration Ladder:**
- [2026-12-22 Rung 2c Intel Arc Pro B70 Pilot](results/2026-12-22-rung2c-xpu-pilot.md) *(latest — 15.7M / 6.4M-active greedy `K=1` on `n=64`: **`parse=1.000`**, **`abstain_f1=1.000`**, **`zero_id_egress=1.000`**, **`cf_exec_acc=0.719`** (+25 pts), **`composite=0.930`**, `SSI=+0.116`, `0` persona leaks; 2c-0/2c-1 prove 4M Waymark is a `100%` sufficiency verifier but capacity-capped on sibling-op routing)*
- [2026-12-21 Rung 2b Intel Arc Pro B70 Pilot](results/2026-12-21-rung2b-xpu-pilot.md)
- [2026-12-21 Rung 2a Intel Arc Pro B70 Pilot](results/2026-12-21-rung2a-xpu-pilot.md)
- [2026-12-21 Rung 1b Intel Arc Pro B70 Pilot](results/2026-12-21-rung1b-xpu-pilot.md)
- [2026-12-21 Rung 1 Intel Arc Pro B70 Pilot](results/2026-12-21-rung1-xpu-pilot.md)
- [2026-12-21 Rung 0 Intel Arc Pro B70 Seed Pilot & 5-Rung Ladder](results/2026-12-21-seed-xpu-pilot.md)

## Status Snapshot (Rung 2c Completed — `1.000` Parse/Abstain/Egress, `0.719` Exec, `0.930` Composite)

- **Ablation 2c-0 (zero-cost symbolic sibling-op enumeration on Rung 2b checkpoints):** Handing all provenance-valid sibling ops to 4M Waymark (`WM4-gentle` / `WM4-5e5`) dropped `cf_exec_acc` from `0.469 -> 0.266 / 0.250` (`out_of_scope` `12/16 -> 4/16`), proving that a 4M gate trained on 8 narrow templates cannot out-vote a 15.7M transducer on unseen-synonym op entailment.
- **Ablation 2c-1 (15.7M + 4.5M on expanded 24-template / 18-OOS disjoint train phrasing, identical sealed `validation`/`heldout`):**
  - `dm2c-ssa-warmstart-xpu` cut validation loss another `-31%` (`0.0349 -> 0.0242@1500`, `SSI = +0.116`, `erank = 0.587`, `pkm_top1 = 0.091`) and jumped **`+25.0 pts`** on `n = 64` held-out greedy `K=1`: **`parse_valid = 1.000` (`64/64`)**, **`abstain_f1 = 1.000` (`32/32`)**, **`zero_id_egress = 1.000` (`64/64`, `0` leaks)**, **`cf_exec_acc = 0.719` (`46/64`; `out_of_scope 16/16`, `complete_compute 12/16`, `underspecified 12/16`)**, **`composite = 0.930`** (`1.000` on `dev`).
  - `dm2c-waymark-4bit-4m-gentle-xpu` hit **`1.000` (`6,400/6,400`) sufficiency accuracy** (`op_entailment_ok = 0.800`) and lifted `multi_row_compare` (`6/16 -> 8/16`) under `SymEnum`, while still underperforming the 15.7M generator on `complete_compute`/`out_of_scope` (`0.516` overall)—confirming Waymark-4M as a structural veto gate until gate capacity scales alongside the backbone.
- **Next step (5 items from `cf_exec_acc >= 0.80` before Rung 3 `UNPARSED_RESIDUAL`):** Tighten `HALT_CLARIFY` prompt-grounding in `klab.ir` static provenance (rejecting unmentioned schema-column hallucinations like `coolant_lpm`), align `"from X to Y"` sign consistency in `train`, and optionally step to Tier-1 (~30M–50M active + 15M Waymark). See [2026-12-22 Rung 2c Pilot](results/2026-12-22-rung2c-xpu-pilot.md#5-key-causal-takeaways--exact-taxonomy-of-remaining-1864-misses).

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
