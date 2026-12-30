# DarkMatter A2 Boundary Pair Proximity Pilot (`a2-boundary-diversity`)

Recorded data-only pilot testing whether co-packing `<` vs `<=` pure-integer boundary sibling programs inside the same native causal sequence (`copacked`, Arm B) improves exact decision-boundary discrimination over placing the exact same sibling programs in separate sequences (`separated`, Arm A) on **DarkMatter A2 (`darkmatter-ablation-a2-hybrid-fast-weights`)** at a 20M-target fresh-start budget on quad Intel Arc Pro B70.

## Scope & Protocol Summary

- **Single treatment variable (pair proximity only):**
  - **Arm A (`separated`):** Real `<` vs `<=` boundary siblings placed in distinct `4,096`-token blocks; near composite slots (`"\n\n"` separator) are filled with template-disjoint, block-disjoint, answer-matched, dyad-length-matched unrelated boundary examples so local synthetic density, position, separator tokens, and answer priors are matched without needing a third Arm C.
  - **Arm B (`copacked`):** Real `<` vs `<=` boundary siblings co-packed inside the same composite JSONL record (`u_prompt + " " + u_ans + "\n\n" + v_prompt + " " + v_ans + "\n"`), strictly interior to one `4,096`-token block with zero `<eos>` (`id=3`) or Engram boundary resets (`[3, 5, 13]`) between siblings (`answer-to-answer distance = 43..46 tokens`, inside both Shared-KV global `4,096` causal attention on all 3 trunk loops and the `64`-token local sliding window on loops 2..3).
- **Invariants held identical across Arm A and Arm B:**
  - Model declaration: canonical [`A2_hybrid_fast_weights.yaml`](../../sparse-memory-ablations/A2_hybrid_fast_weights.yaml) (`338,623,042` total declared params; `187,583,554` Active FLOP-bearing Params; `151,069,952` Sparse Lookup Params, `2,013,583,872` Active FLOPs/Token at `seq_len=4096`).
  - Worked synthetic examples (`36,864` examples = `18,432` real pairs = `1,659,640` tokens = `8.2758%` of pack), rights-cleared permissive non-Share-Alike natural background (`18,394,377` tokens = `91.7242%` of pack from `code_python`, `math_finemath`, `web_fineweb_edu`, `ref_python_docs`), held-out natural validation pack (`3,446` docs, `2,200,146` tokens), and `agentic_v1` `131,072`-vocab BPE tokenizer (`c745e8c7…`).
  - Exact zero-pad block count (`4,896` full `4,096`-token blocks = `20,054,016` supervised targets = `153` updates × `131,072` targets/update = exact `1.0×` single-epoch pass), identical per-seed `epoch_order` block permutation (`seeds: [43, 47]`), identical `warmup_steps: 16`, identical milestone checkpoints (`[0, 38, 76, 114, 153]`), and identical step-0 `.safetensors` weight bytes within each seed.
- **`local_text` vs production `local_token_mixture` contract note:**
  - Both arms use Model Lab's native `dataset.source: local_text` preparation (`klab data prepare --cold-verify`) with canonical A2 `role_embeddings: true` (plain text maps to default role ID `0` uniformly in both arms). Scores from this `local_text` pilot are **not** directly comparable to runs trained on the production `local_token_mixture` recipe; any production-path confirmation requires `klab corpus materialize-mixture`, `klab corpus verify-mixture --audit`, a stage bundle, and standard pretraining preflight.

## Family Split & Leakage Boundaries

- **Split before rendering:**
  - **Training templates (6):** `offset-plus`, `offset-minus`, `scale-plus`, `affine`, `square`, and `reflect`.
  - **Development templates (2; 64 families, 640 items):** `quadratic-plus-linear` and `shifted-scale`.
  - **One-shot final templates (2; 64 families, 640 items):** `reflected-affine` and `translated-square`.
  - **Companion development diagnostics:**
    - `known_control` (192 families = 1,920 items): fresh unseen integer states on the 6 training templates (separates base arithmetic/code competence from cross-family transfer).
    - `development_incontext` (64 families = 640 items): held-out `development` items prefixed with two worked sibling examples from a distinct held-out family (separates context-format continuation from durable zero-shot weights transfer).
    - `development.ranking.json` (640 items, 128 flip pairs): binary log-likelihood scoring over `" 0"` vs `" 1"`.
- **What the family split excludes vs does not exclude:**
  - *Excludes:* exact prompt strings, source AST hashes, sibling pairs, and named construction templates across train (6), development (2), and final (2); CPython-verified oracle behavior (`<` vs `<=` flips at equality and preserves strictly below/above equality; capture-avoiding `a, b -> u, v` renaming preserves semantics).
  - *Does not exclude:* shared Python syntax (`if ... else`, `<`, `<=`, arithmetic operators `+`, `-`, `*`), shared prompt framing (`Python:` / `Answer:` on code items), small integer literal tokens, algebraically related expressions, or general Python comparisons present in natural `stackv2_edu_filtered` / `ref_python_docs` background documents (which are identical block-for-block across Arm A and Arm B).

## Directory Layout

- [`configs/`](configs/) — Validated DarkMatter A2 declarations (`a2_{separated,copacked}_s{43,47}.yaml`).
- [`receipts/`](receipts/) — Fixture, pack-build, physical block-audit, B70 runtime doctor, canonical A2 inspect, execution, and step-0 weight-parity receipts.
- [`results/`](results/) — Development `StudyResult` manifests (`development-answers-result.json`, `known-control-answers-result.json`, `development-incontext-answers-result.json`, `development-ranking-result.json`), per-seed paired summaries (`paired/`), and isolated one-shot terminal confirmation summaries (`final-oneshot/`, excluded from `study.json`).
- [`study.json`](study.json) is the development-only Model Lab Studies index.
- [`RESULTS.md`](RESULTS.md) — Complete experimental ledger, statistical tables, prior-art pins, evidence classification, and bounded next-step recommendation.

## Inspect the record

Validate these declarations with `klab config validate configs` from this directory. The pack fingerprints and checkpoint digests in the receipts refer to the measured runs. Raw corpora, local preparation helpers, native prediction files, and weights are not distributed here. This archive records the pilot rather than providing a one-command rerun. The study manifest resolves development evidence when pointed at the original run store; the one-shot summaries remain separate.
