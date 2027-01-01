<p align="center">
  <img src="docs/assets/workshop-banner.svg" alt="Kybern Workshop — Small models. Shareable experiments." width="100%">
</p>

<p align="center">
  <a href="https://github.com/supernovae/kybern-workshop/actions/workflows/declarations.yml"><img src="https://github.com/supernovae/kybern-workshop/actions/workflows/declarations.yml/badge.svg" alt="Declarations CI"></a>
  <a href="https://github.com/supernovae/model-lab"><img src="https://img.shields.io/badge/Workbench-Kybern%20Model%20Lab-7ceac4" alt="Kybern Model Lab"></a>
  <a href="https://github.com/supernovae/model-lab"><img src="https://img.shields.io/badge/Python-3.14-3776AB?logo=python&amp;logoColor=white" alt="Python 3.14"></a>
  <a href="docs/native-workflow.md"><img src="https://img.shields.io/badge/Recipes-YAML%20%26%20JSON-a7a2ff" alt="Declarative Recipes"></a>
  <a href="https://kybern.dev"><img src="https://img.shields.io/badge/Learn-kybern.dev-0d1726?labelColor=17243a&amp;color=7ceac4" alt="kybern.dev"></a>
</p>

<p align="center">
  <a href="experiments/tinystories/README.md">TinyStories Base</a> ·
  <a href="experiments/tinystories/lm-head-bottleneck/README.md">LM-Head Experiment</a> ·
  <a href="experiments/tinystories/gradient-routing/README.md">Gradient-Routing Study</a> ·
  <a href="examples/synthetic-cpu/README.md">Basic CPU Smoke</a> ·
  <a href="components/README.md">Custom Components</a> ·
  <a href="experiments/waymark/README.md">Waymark</a> ·
  <a href="experiments/devmind/README.md">Devmind</a> ·
  <a href="campaigns/darkmatter-zero/ARCHITECTURE.md">DarkMatter</a> ·
  <a href="experiments/README.md">Experiment Catalog</a> ·
  <a href="#community-experiments--forks">Community Experiments</a> ·
  <a href="docs/research/README.md">Research Knowledge Base</a> ·
  <a href="https://kybern.dev/experiments/">Kybern Research</a>
</p>

**Kybern Workshop** holds the experiment recipes we run with **[Kybern Model Lab](https://github.com/supernovae/model-lab)**: dataset locks, tokenizer configs, model `RunConfig` files, `try` changes, and the recorded outputs of each run. Use them to see exactly what we ran, repeat a run on your own hardware, or copy a recipe and test your own idea.

We publish everything we record, including negative and inconclusive results: an experiment's predictions are written before it runs, and its results are filled in afterwards whichever way they go. Small models are easier to understand when you can see where they go wrong.

A few things to know before you start:

- You only need this repository and Lab to run the recipes.
- We don't publish model weights. A reproduction trains its own model and gets its own run IDs.

---

## Find an experiment

Open the [experiment directory](experiments/README.md) to choose a study by question and get directly to its configurations, native commands, and results. Standalone studies have top-level entries; the model families below hold their own training recipes.

## Research Program

[Mathematics of Learning](experiments/mathematics-of-learning/README.md) tests learning and acquisition claims on small, reproducible worlds before they earn a larger model run.
[Lookup order confirmation](experiments/lookup-order-confirmation/README.md) tests whether a change in training order helps one initialization and hurts another.
[Lookup batch grouping](experiments/lookup-batch-grouping/README.md) tests a matched grouping intervention on the same corpus.
[Stable key binding](experiments/lookup-stable-key/README.md) tests whether a small model learns a repeated arbitrary relationship and applies it to new cases.
[Learning Collider reference specimens](experiments/lookup-stable-key/REFERENCE-SPECIMENS.md) preserve the four matched trajectories, from partial selection to reliable transfer. The [frozen output readout](experiments/lookup-stable-key/BINDING-READOUT.md) shows when a partial answer can be reconstructed from visible choices.

## Active Experiments & Recipes

| Experiment | What it tests | Status & Evidence | Links |
| --- | --- | --- | --- |
| **TinyStories Base (58.9M)** | A from-scratch story model shaped like llama2.c's 42M (width 512, 8 layers, 32,768-token tokenizer, V/D = 64), trained for four passes over every unique TinyStories story on two Arc Pro B70s. | **Trained.** Held-out loss 1.329, 0.438 bits per byte, in 93 minutes on two B70s (one run, Lab `827a4ef8`). The README records the data cleaning, tokenizer, learning-rate sweep, loss curve and a sample story. | [Recipe](experiments/tinystories/README.md) · [Results](experiments/tinystories/README.md#6-check-the-model) |
| **Is the LM Head a Gradient Bottleneck?** | A preregistered test of [arXiv 2603.10145](https://arxiv.org/abs/2603.10145) on the TinyStories base: head rank, vocabulary size and SpamLang sweeps over three seeds, with the share of the logit gradient lost in the head measured on every arm. | **Done 2026-11-14.** P1, P2, P3 and P6 supported; P4 contradicted (a full-rank factored head is 0.043 nats worse than the plain head); P5 supported on loss, one seed. A rank-16 head costs 0.84 nats, rank 256 still 0.089. | [Experiment](experiments/tinystories/lm-head-bottleneck/README.md) |
| **TinyStories Gradient Routing** | A 32k-vocabulary TinyStories follow-up comparing the dense LM head with a full-rank identity-initialized factorization, starting from the same function. | **Completed on ROCm, 2026-11-19.** Across three paired seeds, the factorized head had higher validation loss at matched tokens and wall time. Mean fixed-token difference: +0.0207 nats per target (~2.1% higher perplexity); the 95% interval includes zero, so the result is inconclusive. | [Experiment](experiments/tinystories/gradient-routing/README.md) · [Protocol](experiments/tinystories/gradient-routing/PROTOCOL.md) · [Reproduction](experiments/tinystories/gradient-routing/REPRODUCE.md) |
| **TinyStories Microlab** | The same experiment on CPU: a 1.5M-parameter model on 20,000 stories, heads of rank 8 to 128 against the full head, three seeds. | **Ready to run.** One recipe check recorded (seed 1); no sweep result yet. | [Microlab Guide](examples/tinystories-microlab/README.md) |
| **Relational Knowledge Microlab** | Prose, graph and procedural views of deterministic miniature basins with held-out families and objective answer choices. | **CPU pilot completed.** Seven views at three paired seeds. Every variant raised held-out prose loss. The mixed view answered more development context questions. | [Recipe and results](examples/relational-knowledge-microlab/README.md) |
| **Astronomy Relations** | Triples and factorized representations of the same pinned Wikidata assertions from ten planetary and dwarf-planet families. | **CPU pilot completed.** Factorization used 25% fewer serialized training tokens. At matched optimizer update time, held-out triples loss rose by 0.296 nats across three paired seeds. Both arms scored 25% on the astronomy context panel. | [Source and preparation](examples/relational-knowledge-microlab/real-domains/README.md) · [Training results](examples/relational-knowledge-microlab/real-domains/exposure/README.md#cpu-result) · [Expansion and retention](examples/relational-knowledge-microlab/real-domains/expansion/README.md) |
| **Basic Synthetic CPU** | An offline end-to-end check: synthetic text, BPE tokenizer, one training step, evaluation and a run report. | **Ready to run.** Offline on CPU, no downloads. | [Recipe Guide](examples/synthetic-cpu/README.md) · [Offline Check (kybern.dev)](https://kybern.dev/models/cpu-smoke/) |
| **Waymark (`258M` -> `400M` active -> `1.20B+` hybrid)** | A pure from-scratch, capability-directed Hybrid Engram-GQA-MTP typed System-One decision model (`choice`, `truth`/`noul`, `ordinal`/`score` in one forward pass): `[2, 3]`-gram Engram (`sparse_row_adagrad`), 1-block MTP, multi-worker procedural world simulation (`klab corpus mechanisms`), isolated soft-target `decision_kl + Brier` SFT across 30 task families, and per-kind temperature + `truth_yes_bias` calibration. | **Baseline (`258M` active / `400M` total) completed on four Arc Pro B70s** (`2.252` nats Stage-1a loss, `51.96%` retrieval test, `65.58%` binary donor, `0.689` JevBench Brier, `0.057` ECE, `18.0 ms` p50). **Next target configured:** `400M-active` (`671M` total, `8.0B` tokens, HuggingFace release candidate), followed by `1.20B` (`25B–40B` tokens) and `2.40B` scale-ups. | [Recipe & Training Goals](experiments/waymark/README.md) · [400M-Active Target](experiments/waymark/stage1a-400m-active-8b.yaml) · [Baseline Results](experiments/waymark/results/2026-11-30-baseline.md) |
| **Devmind (1.25B, 845M active)** | A from-scratch, development-leaning decoder with dense attention and `[2, 3]`-gram Engram memory: pinned sources, a 12B-token mixture, 4K pretraining, long-context promotion, chat, and preference stages. | **Pretraining & 16K stage completed.** 12B-token 4K pretraining (`devmind-pretrain-r3-a18`, val loss `2.019`) and 16K long-context (`devmind-lc16k-abf-500m`, RoPE base `1M`, held-out loss `1.9970`) finished and verified; 32K, chat, and preference stages remain. | [Recipe](experiments/devmind/README.md) · [Status](experiments/devmind/STATUS.md) · [Corpus](experiments/devmind/corpus/README.md) · [Post-training](experiments/devmind/post-training/README.md) |
| **DarkMatter (4-Lobe Unified `32k`: `230.0M` Default / `621.3M` Conditional Active)** | A persona-free modular natural-language symbolic compiler over deterministic compute: **Lobe 1 Forager** (`49.69M` active / `20.98M` sparse, 2-hop `PROBE -> INSPECT`), **Lobe 2 Transducer** (`130.60M` active / `167.81M` sparse, `14.86B` WSD base), **Lobe 3 Docstring- & Diff-Visible Waymark Gate** (`49.69M` active / `20.98M` sparse, calibrated `T*`, `spec:` + `#1012`-normalized diffs), and **Asymmetric Conditional Lobe 4 Code Patch Synthesizer** (`391.30M` active / `167.81M` sparse, `10.00B` code-first base + targeted `<\|hunk\|>` & execution-verified real-Python SFT, dormant at `0` FLOPs outside `PROPOSE_PATCH`; `130.6M` compact variant hot-swappable). Default 3-lobe path: `229.98M` active (`459.97M` fwd FLOPs/tok); conditional 4-lobe path: `621.29M` active (`1,242.57M` fwd FLOPs/tok). Enforced by a Rust compiler wall (`crates/klab-ir`), 8 finite kernel primitives (`sqlite`, `fts`, `waypath`, `code`, `repo`, `units`, `sympy`, `state` + OpenAPI 3.x & plugins), zero-FLOP macros, and 6 declarative `pack.yaml` manifests (`klab fabric serve`). | **Rung 34 completed (`v4 final` qualified `0.9557`, 3 paired seeds, `0` leaks).** Targeted `<\|hunk\|>` editing (`max_new_tokens=512`), `spec:`-visible `wm34` (`48/48` XOR, `96/96` Dual, `0.9902` P1, `33/33` Bit-4, `24/24` `hv@05`), and multi-threaded `3..65`-line `compile-exec-bugfix` (`991` unique real Python functions = `3.01×` R33, `0%` AST overlap) on locked `fg20`/`dm28` set an all-time perfect **`18/18` (`1.0000`) Tier 4** live repair (`11/12` Tier 3a, `12/30` frozen Tier 3b with first `3/3` `ho_03_prorated_charge`, `100%` oracle fidelity, `0` regret, `100%` `<\|hunk\|>`), cut `code_final_v1` `PATCH_FENCE_INVALID` `7 -> 4/90`, and crushed `5/5` live `code_final_v1` hidden-fail patches below `p_accept <= 0.0310` (Policy 2/3 `-40%` false-positive `PLAN_READY` with live Policy 3 recovery), while isolating `43/90` `HUNK_NOT_FOUND` from exact un-numbered `<<<OLD` matching. Next: line-numbered hunk anchoring + `<\|patch\|>` fallback and `>= 3,000` real-repo bug fixes before sealing `code_final_v2`. | [Architecture](campaigns/darkmatter-zero/ARCHITECTURE.md) · [Evidence](campaigns/darkmatter-zero/EVIDENCE.md) · [Experiments](campaigns/darkmatter-zero/EXPERIMENTS.md) · [Open Questions](campaigns/darkmatter-zero/OPEN_QUESTIONS.md) · [Rung 34 Report](campaigns/darkmatter-zero/results/2027-01-01-rung34-hunk-abi-spec-waymark-and-exec-scale.md) |

---

## Running Workshop Experiments with Kybern Model Lab

Every recipe here runs with **[Kybern Model Lab](https://github.com/supernovae/model-lab)**.
Install **Python 3.14** and [uv](https://docs.astral.sh/uv/), then clone both repositories side by side:

```sh
git clone https://github.com/supernovae/model-lab.git
git clone https://github.com/supernovae/kybern-workshop.git

cd model-lab
uv sync --locked --extra cpu --dev
. .venv/bin/activate
export KLAB_WORK_DIR="$HOME/.local/share/klab"
```

All commands below assume the activated `model-lab` `.venv`. If you prefer not to activate it, prefix any command with `uv run --project /path/to/model-lab --locked klab`.

### 1. Run a Quick Offline CPU Smoke Test

Check that your install works end to end. This downloads nothing (more in the [offline installation check on kybern.dev](https://kybern.dev/models/cpu-smoke/)):

```sh
klab readiness smoke --family dense --output "$KLAB_WORK_DIR/first-run"
klab dashboard --runs-dir "$KLAB_WORK_DIR/first-run/runs"
```

To run the same stages from declarations, follow [`examples/synthetic-cpu/README.md`](examples/synthetic-cpu/README.md).

### 2. Run Your First Controlled Comparison (`TinyStories Microlab`)

The [TinyStories microlab](examples/tinystories-microlab/README.md) prepares
20,000 stories and a 4,096-token tokenizer, then tests on CPU whether a rank-32
output head trains a worse model than the full head, and how much of the logit
gradient each passes back:

```sh
WORK="$KLAB_WORK_DIR/experiments/tinystories-microlab"
mkdir -p "$WORK"
cp -R ../kybern-workshop/examples/tinystories-microlab/{declarations,policy.yaml,rank-32.yaml,rank-sweep.yaml} "$WORK"/
cd "$WORK"
klab data lock declarations/source.yaml --output source.lock.json
klab data snapshot source.lock.json --output snapshot
klab tokenizer train declarations/tokenizer.yaml
klab try rank-32.yaml --vs declarations/run.yaml --config policy.yaml --backend cpu
```

When `try` finishes, it prints a `TRY_ID`. Use it to read the verdict, dig into the runs, or open the dashboard:

```sh
klab report TRY_ID
klab explore TRY_ID
klab dashboard
```

### 3. Run DarkMatter Interactive Glass-Box UI

Verify all six declarative DarkMatter Knowledge Packs offline and launch the local Glass-Box web demo (using `--demo-replay` on CPU without model weights, or pass `--run-id` / `--waymark-run-id` for live neural serving):

```sh
cd ../kybern-workshop/campaigns/darkmatter-zero
klab fabric selftest \
  --pack packs/lab-repo.pack.yaml \
  --pack packs/biotech-bench.pack.yaml \
  --pack packs/ops-deploy.pack.yaml \
  --pack packs/openapi-platform.pack.yaml \
  --pack packs/waypath-web.pack.yaml \
  --pack packs/code-airlock.pack.yaml
klab fabric serve \
  --pack packs/lab-repo.pack.yaml \
  --pack packs/biotech-bench.pack.yaml \
  --pack packs/waypath-web.pack.yaml \
  --pack packs/code-airlock.pack.yaml \
  --demo-replay
```

### 4. Train the TinyStories Base Model on a GPU

The [base recipe](experiments/tinystories/README.md) walks through every step on a
registered accelerator runtime: pinning and cleaning the data, fitting the
32,768-token tokenizer, the learning-rate sweep and the four-pass training run.
It needs about 24 GB of disk and took 93 minutes on two Intel Arc Pro B70s; on
other hardware, register your own runtime with Lab's
[runtime guide](https://github.com/supernovae/model-lab/blob/main/docs/runtime.md).
The [LM-head experiment](experiments/tinystories/lm-head-bottleneck/README.md)
then runs three sweeps from the same workspace.

### The Everyday Experiment Loop

| Goal | Kybern Model Lab Command | What it does |
| --- | --- | --- |
| **Validate a config** | `klab config validate run.yaml --kind run` | Checks YAML or JSON configs before you spend time on data or training. |
| **Test one change** | `klab try DELTA.yaml --vs BASELINE.yaml` | Trains the baseline and the candidate (or reuses a baseline it already checked), scores held-out loss, and runs quick probes. |
| **Confirm across seeds** | `klab sweep SWEEP.yaml` | Trains the baseline once per seed, compares every value of a setting at each seed, and reports the mean change with its standard error. |
| **Read the verdict** | `klab report TRY_ID` | Prints the comparison report, the change in metrics, and a probe summary. |
| **Inspect weights & loss** | `klab explore TRY_ID` | Computes per-token loss, attention maps, and weight statistics. |
| **Generate text** | `klab generate RUN_ID --checkpoint CHECKPOINT --prompt "..."` | Writes greedy or sampled continuations from a checkpoint. |
| **Browse visually** | `klab dashboard` | Opens a local web UI for runs, Pareto frontiers, probes, and checkpoints. |

---

## Community Experiments & Forks

This is where we list experiments people run in their own forks and repositories: replications, new baselines, and changes to our recipes.

| Project / Fork | Author | Question / Experiment | Model & Backend | Summary / Findings |
| --- | --- | --- | --- | --- |
| *Nothing listed yet.* | — | Repeat a recipe, test an architecture change, or run the [LM-head experiment](experiments/tinystories/lm-head-bottleneck/README.md) on your hardware. | CPU / GPU / MLX | [Open a PR](CONTRIBUTING.md) to add yours. |

If you've run something with these recipes, we'd like to hear about it. That could be a recipe repeated on different hardware (CUDA, ROCm, Intel XPU, or Apple Silicon with MLX), a replication of the LM-head experiment, or a clean negative result. Open a pull request that adds a row to the table. [CONTRIBUTING.md](CONTRIBUTING.md) explains what to include.

---

## Learn & Explore on [kybern.dev](https://kybern.dev)

The website walks through these recipes in more detail:

- **[Offline CPU Installation Check](https://kybern.dev/models/cpu-smoke/)** — A quick way to check a new Kybern Model Lab install.
- **[Experiments & Research Roadmap](https://kybern.dev/experiments/)** — Planned studies on conditional memory, fact swaps, and context overrides, plus ideas you can test on your own hardware.
- **[Matched Comparisons](https://kybern.dev/learn/lab/matched-comparisons/) & [Inspecting Runs](https://kybern.dev/learn/lab/inspect-runs/)** — How to set up a fair comparison with paired seeds and read probe verdicts.
- **[Free 18-Lesson Curriculum](https://kybern.dev/learn/)** — Hands-on lessons, from tensors and autograd to building a causal decoder and running your own comparisons.

---

## Repository Structure

```text
kybern-workshop/
├── campaigns/
│   └── darkmatter-zero/       # DarkMatter: unified 32k 4-lobe compiler, 6 declarative packs & Rung 0–31 receipts
├── components/                # Python package for custom model parts (the only Python here)
├── examples/
│   ├── custom-attention/      # Train with an attention kind from components/
│   ├── synthetic-cpu/         # Offline synthetic CPU smoke recipe
│   └── tinystories-microlab/  # The LM-head experiment on CPU: try, then a rank sweep
├── experiments/
│   ├── devmind/               # Devmind: model, corpus, training stages and post-training
│   ├── tinystories/           # TinyStories base model and original study records
│   ├── waymark/               # Waymark: from-scratch capability-directed hybrid typed decision model
│   └── <experiment>/          # Standalone study start points (see experiments/README.md)
└── docs/
    └── native-workflow.md     # Which klab command to use for each job
```

## Contributing

We welcome pull requests for replications, new recipes, improvements to a baseline, and links to your forks. Start with [CONTRIBUTING.md](CONTRIBUTING.md) and the [Kybern Community Lab guide](https://kybern.dev/research/community-lab/).

## License

Workshop's recipes, configs, and documentation are [MIT licensed](LICENSE). Datasets, upstream model sources and any recorded third-party text keep their own licenses.
