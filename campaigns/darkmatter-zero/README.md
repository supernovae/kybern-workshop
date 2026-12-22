# DarkMatter — Zero-Identity Symbolic Compiler & Waymark Gate

> **Start here:** Read the full **[Architecture & Empirical Review (`ARCHITECTURE.md`)](ARCHITECTURE.md)** for the end-to-end system design, why this differs from RAG and ReAct chat agents, and the complete Rung 0–5 receipts.

This campaign holds the immutable YAML declarations, commands, and pilot records for **DarkMatter**—a persona-free natural-language symbolic transducer (`43.23M` active / `72.02M` total) paired with a deterministic Rust compiler boundary (`crates/klab-ir`), pluggable multi-backend `StepFabricRunner`, and a separate `15.54M`-active **Waymark** discriminative gate.

**Records & Iteration Ladder:**
- [2026-12-22 Rung 5 — Multi-Backend Step-Function Fabric, Gated `PROPOSE_WRITE`, and Backbone Expansion Diagnostic](results/2026-12-22-rung5-step-fabric-pilot.md) *(latest — single-seed `42` pilot on 2× B70, 5 simultaneous deterministic backends `sqlite` + `units` + `sympy` + `repo` + `state` + dry-run `PROPOSE_WRITE -> PLAN_READY`: `v3 dev` **`1.000` (`24/24`)**; `v3 heldout` (`n=96`, `K=4` `wm5` 4-bit joint) **`0.938` parse**, **`0.677` exec**, **`1.000` (`96/96`) egress**, **`0/96` leaks/lexicon violations**, **`16/16` `sympy+sqlite`**, **`14/16` multi-turn `state`** (`K=1`/veto); `wm5` **`1.0000` prov/suff/scope & `0.9771` 16-state joint** on `9,600` triples; `zero_engram` collapses `PROPOSE_WRITE` `11/16 -> 0/16` while PKM stays inert at `rms=0.0315`; `v3 final` sealed)*
- [2026-12-22 Rung 4 — 3-Seed Qualification & One-Shot `final` Unsealing](results/2026-12-22-rung4-final-qualification.md) *(3 paired seeds `41, 42, 43` on 4× B70, `576` total v2 items: `v2 heldout` `K=4` veto **`0.983 ± 0.012` parse**, **`0.767 ± 0.034` exec**, **`0.991 ± 0.009` abstain F1**, **`0.979 ± 0.018` egress**, **`0.930 ± 0.010` composite** -> one-shot **`v2 final` `K=4` veto `0.938 ± 0.018` parse**, **`0.753 ± 0.024` exec (`-1.4 pts`)**, **`0.991 ± 0.009` abstain F1**, **`0.993 ± 0.012` egress**, **`0.919 ± 0.015` composite (`-1.1 pts`)**, `multi_hop 0.958`, `halt_residual 0.958`, `unseen_schema 0.542`, **`0/576` leaks/lexicon violations**; 3-seed `wm4` `0.9988 ± 0.0005` prov / `0.9110 ± 0.0094` joint)*
- [2026-12-22 Rung 3d Intel Arc Pro B70 ByteLevel Alignment Pilot](results/2026-12-22-rung3d-xpu-pilot.md)
- [2026-12-22 Rung 3c Intel Arc Pro B70 Remediation Pilot](results/2026-12-22-rung3c-xpu-pilot.md)
- [2026-12-22 Rung 3b Intel Arc Pro B70 Capability Pilot](results/2026-12-22-rung3b-xpu-pilot.md)
- [2026-12-22 Rung 3a Intel Arc Pro B70 Scaling Pilot](results/2026-12-22-rung3a-xpu-pilot.md)
- [2026-12-22 Rung 2d Intel Arc Pro B70 Pilot](results/2026-12-22-rung2d-xpu-pilot.md)
- [2026-12-22 Rung 2c Intel Arc Pro B70 Pilot](results/2026-12-22-rung2c-xpu-pilot.md)
- [2026-12-21 Rung 2b Intel Arc Pro B70 Pilot](results/2026-12-21-rung2b-xpu-pilot.md)
- [2026-12-21 Rung 2a Intel Arc Pro B70 Pilot](results/2026-12-21-rung2a-xpu-pilot.md)
- [2026-12-21 Rung 1b Intel Arc Pro B70 Pilot](results/2026-12-21-rung1b-xpu-pilot.md)
- [2026-12-21 Rung 1 Intel Arc Pro B70 Pilot](results/2026-12-21-rung1-xpu-pilot.md)
- [2026-12-21 Rung 0 Intel Arc Pro B70 Seed Pilot & 5-Rung Ladder](results/2026-12-21-seed-xpu-pilot.md)

## Status Snapshot (Rung 5 Multi-Backend Step Fabric Pilot Completed; Rung 4 3-Seed Qualified on `v2`)

- **Rung 5 Multi-Backend Step-Function Fabric (`seed = 42` pilot on 2× B70, [`model-lab#917`](https://github.com/supernovae/model-lab/pull/917)):** Extended `crates/klab-ir` with `CALL(backend=..., op=..., args=[ ... ])` and terminal dry-run `PROPOSE_WRITE(...) -> PLAN_READY`, executing 5 deterministic backends (`sqlite`, `units`, `sympy`, `repo`, `state`) in one SSA DAG (`max = 357` tokens, `0` truncations). `dm5-ssa-warmstart-xpu` (`48e7f96b9fbb484ab459549fdbbfb101`, `grmc_ssi = +0.2277`) hit **`1.000` (`24/24`) on `v3 dev`**, and on `v3 heldout` (`n = 96`, 4 salts) achieved **`1.000` (`96/96`) context-wiped `[EGRESS]` (`0/96` leaks/lexicon violations)**, **`16/16` (`1.000`) on `sympy+sqlite`**, **`14/16` (`0.875`) on air-gapped multi-turn `state`**, and `0.938` parse / `0.677` exec / `0.814` composite under `K=4` `wm5` 4-bit joint reranking (`wm5`: **`1.0000` prov/suff/scope**, **`0.9771` 16-state joint** on `9,600` triples). Forward-only `zero_engram` collapsed `PROPOSE_WRITE` `11/16 -> 0/16` while PKM remained inert (`rms = 0.0315`, `0/96` exec delta). **`v3 final` remains sealed.**
- **Rung 4 3-Seed Qualification & One-Shot `v2 final` Unseal (`seeds 41, 42, 43`, `576` total v2 items, `K=4` `wm4` veto-only):** `v2 heldout` **`0.983 ± 0.012` parse**, **`0.767 ± 0.034` exec**, **`0.991 ± 0.009` `abstain_f1`**, **`0.979 ± 0.018` egress**, **`0.930 ± 0.010` composite** -> one-shot **`v2 final` `0.938 ± 0.018` parse**, **`0.753 ± 0.024` exec (`-1.4 pts`)**, **`0.991 ± 0.009` `abstain_f1`**, **`0.993 ± 0.012` egress**, **`0.919 ± 0.015` composite (`-1.1 pts`)**, **`0/576` leaks/lexicon violations**.
- **Next step (Rung 5b / Rung 6):** Rebalance `HALT_CLARIFY` share (`4.17% -> >=10%`), remove ByteLevel glue on `(kg to g)` / `field=<col>`, drop inert PKM (`-28.8M` params) in favor of dual-depth Engram + `max_seq_len: 1024–2048` + `klab.backends` entry-point plugins, then run 3-seed confirmation before unsealing `v3 final`. See [2026-12-22 Rung 5 Pilot & Backbone Expansion Diagnostic](results/2026-12-22-rung5-step-fabric-pilot.md) and [Architecture & Empirical Review](ARCHITECTURE.md).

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
3. **Deterministic SQLite Micro-World (`SqliteMicroWorld`):**
   Deterministically executes valid `LOOKUP`, `CALC`, `HALT_CLARIFY`,
   `HALT_RESIDUAL`, `OUT_OF_SCOPE`, and `EMIT` programs against counterfactually
   seeded SQLite worlds, returning an immutable content-hashed `VerifiedTrace`.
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
| `darkmatter-rung3c-40m-ssa-warmstart.yaml` | Rung 3c `43.23M`-active v2 SSA remediation (procedural `HALT_RESIDUAL` spans, 20% OOV 3-letter key prefixes, minimal `MUL` lookup fields) |
| `waymark-rung3c-15m.yaml` | Rung 3c `15.54M`-active v2 4-bit Waymark gate (`0.9985` provenance, `0.9964` sufficiency across 9,600 held-out v2 triples) |
| `darkmatter-rung3d-40m-ssa-warmstart.yaml` | Rung 3d `43.23M`-active v2 SSA ByteLevel alignment (`val_loss=0.01978`, `0.979` parse, `1.000` abstain F1, `0.958` egress, `0.792` exec, `0.932` composite) |
| `waymark-rung3d-15m.yaml` | Rung 3d `15.54M`-active v2 4-bit Waymark gate (`0.9992` provenance, `F1 0.9995` across 9,600 held-out v2 triples) |
| `darkmatter-rung5-40m-ssa-warmstart.yaml` | Rung 5 `43.23M`-active v3 multi-backend Step-Function Fabric SSA (`sqlite` + `units` + `sympy` + `repo` + `state` + dry-run `PROPOSE_WRITE`: `1.000` dev, `1.000` egress / `16/16` `sympy+sqlite` / `14/16` `state` on `v3 heldout`) |
| `waymark-rung5-15m.yaml` | Rung 5 `15.54M`-active v3 4-bit Waymark gate (`1.0000` prov/suff/scope, `0.9771` `op_entailment_ok` / 16-state joint acc on 9,600 held-out v3 triples) |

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
