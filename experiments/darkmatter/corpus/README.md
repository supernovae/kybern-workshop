# DarkMatter 300B Corpus

Seventy-one pinned sources across twenty strata, targeting **300 billion tokens** for Stage 1 WSD pretraining and **15 billion tokens** at `32,768`-token context for Stage 2 cooldown. Every Hugging Face shard is pinned to its exact commit revision, byte size, and SHA-256 as reported by the Hub on 2026-11-29; every archive and PDF is pinned to its measured SHA-256; every Git source is pinned to an exact commit hash.

Nothing has been downloaded or counted yet. Token shares below are target quotas for `release.yaml` and the mixture templates.

## Mixture (300B Stage 1)

| Stratum | Share | Target Tokens | Max Exposures | Share-Alike Isolated? | Sources |
| --- | ---: | ---: | :---: | :---: | --- |
| `web` | 29.5% | 88.5B | 1 | No | `HuggingFaceTB/smollm-corpus` (`fineweb-edu-dedup`, 64 train shards + 1 held-out) |
| `code_core` | 20.0% | 60.0B | 1 | No | `common-pile/stackv2_edu_filtered` — Python, JavaScript, TypeScript, C++, C, Go, Rust, Shell, Markdown (sorted with `metadata.repo_name` & `metadata.path`) |
| `open_science` | 12.0% | 36.0B | 1 | No | `common-pile/peS2o_filtered`, `common-pile/arxiv_papers_filtered`, `common-pile/arxiv_abstracts_filtered` (`2.5M` CC0 abstracts across `cs.AI`/`cs.LG`/`nlin.AO`), `PleIAs/common_corpus` (`OpenScience` English STEM shards) |
| `math` | 7.5% | 22.5B | 2 | No | `HuggingFaceTB/finemath` (`finemath-4plus`, 63 train shards + 1 held-out) |
| `books_pd` | 7.0% | 21.0B | 1 | No | `common-pile/project_gutenberg_filtered` (14 train + 1 held-out), `PleIAs/common_corpus` (`OpenCulture` English high-OCR-quality books) |
| `code_collab_diffs` | 6.5% | 19.5B | 2 | No | `common-pile/github_archive_filtered` (18 train + 1 held-out; SWE-bench repos excluded), `bigcode/commitpackft` unified diffs (`conversions/commitpackft-diffs.yaml`) |
| `structured_facts_sa` | 4.0% | 12.0B | 2 | **Yes (`CC-BY-SA`)** | `HuggingFaceFW/finewiki` (14 train + 1 held-out), `common-pile/wikimedia_filtered` (34 train + 1 held-out) |
| `civic_standards` | 3.5% | 10.5B | 2 | No | IETF RFC archives (`RFCs8501-9000.tar.gz`, `RFCs9001-9500.tar.gz`), NIST & NASA public-domain handbooks (`pypdf` 7.0.1), `common-pile/usgpo_filtered`, `common-pile/uspto_filtered` |
| `structured_facts_cc0` | 2.0% | 6.0B | 2 | No (`CC0-1.0`) | Wikidata entity dossiers rendered into multi-property prose/Markdown cards (`conversions/wikidata-dossiers.yaml`) |
| `reasoning_tools` | 2.0% | 6.0B | 2 | No (`Apache-2.0`) | Early Stage-1 agentic, tool-schema, terminal-execution & anti-sycophantic reasoning priming (`OpenThoughts-Agent-v1-SFT` + `Toucan-1.5M`, `conversions/stage1-agentic-priming.yaml`) |
| `books_textbooks` | 1.5% | 4.5B | 2 | No (`CC-BY`) | `common-pile/pressbooks_filtered`, `common-pile/oercommons_filtered` (OpenStax / Open Textbook Library OER), `common-pile/doab_filtered` |
| `books_textbooks_sa` | 1.5% | 4.5B | 2 | **Yes (`CC-BY-SA`)** | `common-pile/libretexts_filtered` (OER STEM textbooks containing CC-BY-SA sections) |
| `notebooks` | 1.5% | 4.5B | 2 | No | Kaggle notebooks (reused from Devmind) |
| `reference` | 0.6% | 1.8B | 2 | No | Python docs & PEPs, Node.js API, TypeScript handbook, React, Express, Kubernetes, GitHub docs, the Rust book, tldr pages |
| `sensemaking_complexity` | 0.3% | 0.9B | 2 | No (Public Domain) | NASA System Safety Handbook Vol. 1 (`SP-2010-580`) & Vol. 2 (`SP-2014-612` complex socio-technical systems), NIST SP 800-160v1r1, NIST AI 100-1 & AI 600-1 |
| `reference_sa` | 0.2% | 0.6B | 2 | **Yes (`CC-BY-SA`)** | MDN Web Docs |
| `sensemaking_sa` | 0.1% | 0.3B | 2 | **Yes (`CC-BY-SA`)** | Cynefin.io Open Sensemaking & Complexity Wiki (*Cynefin*, *Future Backwards*, *Probe-Sense-Respond*, *Estuarine Mapping*) |
| `self_architecture` | 0.1% | 0.3B | 2 | No (`MIT`) | `supernovae/model-lab` & `supernovae/kybern-workshop` pinned Git repositories (DarkMatter's own `DenseLM`, `ultramem_v2`, `tiered_nvme` Engram, and `klab` codebase & docs) |
| `practice` | 0.1% | 0.3B | 2 | No | Microsoft engineering playbook, Google code review guide |
| `practice_sa` | 0.1% | 0.3B | 2 | **Yes (`CC-BY-SA`)** | OWASP Cheat Sheet Series, OWASP Web Security Testing Guide |

Grouped by domain: **29.5% web**, **26.5% code & collaboration/diffs**, **12.0% open science**, **10.0% books & textbooks**, **7.5% math**, **6.0% structured facts**, **3.5% civic & technical standards**, **2.0% early agentic & tool priming**, **1.5% notebooks**, **1.0% reference & practice**, and **0.5% Cynefin sensemaking, systems complexity & self-architecture**.

## License Hygiene & Share-Alike Isolation

Every source carries `weight_license_status: separate_analysis_required` and `redistribution_mode: metadata_reconstruction_only`. Every Share-Alike (`CC-BY-SA`) source sits in its own dedicated `*_sa` stratum (`books_textbooks_sa`, `structured_facts_sa`, `sensemaking_sa`, `reference_sa`, `practice_sa`), so a strictly non-Share-Alike build can drop those five strata cleanly without touching any other source.

### Benchmark Hygiene & Deduplication

- **SWE-bench repository exclusions:** Before building `code_core` and `code_collab_diffs`, exclude the 12 SWE-bench repositories (`astropy`, `django`, `matplotlib`, `seaborn`, `flask`, `requests`, `xarray`, `pylint`, `pytest`, `scikit-learn`, `sphinx`, `sympy`) so evaluation stays uncontaminated.
- **Exact & near-duplicate gates:** [`release.yaml`](release.yaml) enforces `heldout_overlap: drop_train_copy` across `[raw, normalized]` keys (keeping every `*_heldout` validation document and dropping any matching training copy). Run Lab's template-aware near-duplicate screen (`klab corpus near-duplicates`) before freezing the release.
- **Long-form book integrity:** `books_pd`, `books_textbooks`, `books_textbooks_sa`, and `open_science` keep whole books, chapters, and papers intact (`>= 32,768` tokens). [`../long-context/cooldown-mixture.template.yaml`](../long-context/cooldown-mixture.template.yaml) sets `min_document_tokens: 32768` on those four strata under `packing: document_start` so Stage 2's `row_layout` packs real full-length books and papers on whole 32K rows.
- **Wikidata prose cards vs. bare triples:** Workshop's [Astronomy Relations](../../../examples/relational-knowledge-microlab/real-domains/README.md) study showed that bare RDF triples and factorized relation formats raised held-out prose loss compared to natural prose. [`conversions/wikidata-dossiers.yaml`](conversions/wikidata-dossiers.yaml) uses Lab's declarative `klab data convert` (`mapping.kind: text`) to turn CC0 Wikidata entity tables into clean multi-property Markdown/prose cards that pack dense lexical facts into DarkMatter's `40.00B` `tiered_nvme` Engram table and `16 GiB` Zipfian Hot Cache.

## Left Out on Purpose

| Source | Reason |
| --- | --- |
| `institutional-books-1.0` | Restrictive institutional/non-commercial access and copyright encumbrances |
| `Nemotron-CC` | Encumbered synthetic/web license terms incompatible with a clean open-corpus baseline |
| `Books3` | Copyright-encumbered shadow-library books; replaced by Public Domain Gutenberg, PleIAs `OpenCulture`, DOAB, PressBooks, and OERCommons |
| `Cosmopedia v2`, `smol-summarize` | Workshop screening found truncation, factual errors, and instruction violations |
| `The Stack v1`, `codeparrot/github-code-clean`, raw `The Stack v2` | Stale 2022 snapshots or Software Heritage bulk-agreement S3 requirement; replaced by `common-pile/stackv2_edu_filtered` |
| `OpenHermes`, `OpenOrca`, `Alpaca`, `Magicoder`, `CodeFeedback` | Upstream teacher terms restrict reuse or unclear origin |
| Google SRE books, DORA PDFs, STPA handbook, ISO/IEEE paywalled standards | Non-commercial, no-derivatives, or closed licensing; replaced by IETF RFCs, NIST SPs, NASA SP-2016-6105, USGPO, and USPTO |
| HumanEval, MBPP, MultiPL-E, DS-1000, CRUXEval, BigCodeBench, SWE-bench | Held out strictly for evaluation |

---

## Two-Pass CPU/XPU Enrichment Workflow

`$R` is `experiments/darkmatter` and `$WORK` is a directory on fast NVMe storage outside Git.

### 1. Convert Local Declarative Sources & Build the 300B Release

Run the two declarative `klab data convert` recipes first (zero custom scripts required), then acquire, split, screen near-duplicates, and freeze the release:

```sh
# 1a. Render CC0 Wikidata entity JSONL into prose/Markdown dossiers
klab data convert "$WORK/wikidata-dossiers.yaml" \
  --output "$WORK/wikidata-dossiers" --json
klab data verify-conversion "$WORK/wikidata-dossiers" --json

# 1b. Render MIT CommitPackFT unified diffs (`{unified_diff(...)}`)
klab data convert "$R/corpus/conversions/commitpackft-diffs.yaml" \
  --output "$WORK/commitpackft-diffs" --json
klab data verify-conversion "$WORK/commitpackft-diffs" --json

# 1c. Acquire under durable transport ledger, split, screen, and freeze
klab --work-dir "$WORK/corpus-work" corpus budget-init "$R/corpus/corpus.yaml"
klab --work-dir "$WORK/corpus-work" corpus acquire "$R/corpus/corpus.yaml"
klab --work-dir "$WORK/corpus-work" corpus near-duplicates "$R/corpus/corpus.yaml"
klab --work-dir "$WORK/corpus-work" corpus release "$R/corpus/corpus.yaml"
```

### 2. Fit the Day-0 `agentic_v1` Tokenizer & Build the `semantic_knn` 300B Mixture

Fit the tokenizer using [`tokenizer-sampling.yaml`](tokenizer-sampling.yaml) and [`../tokenizer.yaml`](../tokenizer.yaml), then materialize the baseline reference mixture and its `semantic_knn`-reordered twin:

```sh
# Pass 1 (CPU multi-core EncoderPool): base reference schedule
klab --work-dir "$WORK/corpus-work" corpus materialize-mixture \
  "$WORK/mixture-base.yaml" --output "$WORK/mixture-base"

# Pass 2 (CPU multi-core MinHash+SimHash LSH + greedy NN-TSP): semantic_knn order
klab --work-dir "$WORK/corpus-work" corpus materialize-mixture \
  "$WORK/mixture-semantic-knn.yaml" --output "$WORK/mixture-semantic-knn"

# Byte-for-byte inventory & cryptographic audit
klab --work-dir "$WORK/corpus-work" corpus verify-mixture \
  "$WORK/mixture-semantic-knn.yaml" --output "$WORK/mixture-semantic-knn" --audit
```

**Note on `segment_dtype` (`uint16` vs. `int32`):** [`mixture-base.template.yaml`](mixture-base.template.yaml) and [`mixture-semantic-knn.template.yaml`](mixture-semantic-knn.template.yaml) declare `token_cache: sealed`, `segment_dtype: uint16`, and `token_output: references` to halve sealed segment disk footprint (`~600 GB` vs. `~1.2 TB` at 300B tokens). Because `uint16` stores token IDs `0..65,535`, use `segment_dtype: uint16` with a `uint16`-safe `agentic_v1` tokenizer (for example `vocab_size: 49152` or `65280`, multiples of 256). When running DarkMatter's checked-in `131,072`-vocab [`../tokenizer.yaml`](../tokenizer.yaml), set `segment_dtype: int32` in both templates before materializing.

### 3. Train the 4B-Token Gold Reference Scorer (`gold-ref-300m.yaml`) & Run Offline Rho-1

[`gold-ref-300m.yaml`](gold-ref-300m.yaml) is a `303M`-parameter dense BF16 model (`15` layers, `hidden_dim: 1024`, `ffn_dim: 2816`, `16` Q / `4` KV heads, tied `131,072` embeddings) trained for `4B` tokens strictly on [`gold-ref-mixture.template.yaml`](gold-ref-mixture.template.yaml) — **only** the highest-purity strata (`books_textbooks` OpenStax/OER/PressBooks/DOAB, `FineMath 4+`, `peS2o_filtered`, `FineWiki`, and permissive engineering references/playbooks):

```sh
klab --work-dir "$WORK/corpus-work" corpus materialize-mixture \
  "$WORK/gold-ref-mixture.yaml" --output "$WORK/gold-ref-mixture"

klab config compose "$R/corpus/gold-ref-300m.yaml" "$WORK/paths-gold-ref.yaml" \
  --output "$WORK/gold-ref-300m.yaml"
klab inspect "$WORK/gold-ref-300m.yaml" --explain
klab train "$WORK/gold-ref-300m.yaml" --run-id darkmatter-gold-ref-300m --runtime intel-arc
```

Once `darkmatter-gold-ref-300m` finishes, run `klab data score-rho1` once offline over the prepared 300B stream to write SHA-256-bound `loss_weights.fp16.npy`:

```sh
PREPARED=$(klab data prepare "$WORK/pretrain.yaml")

klab data score-rho1 \
  --prepared-root "$PREPARED" \
  --ref-checkpoint "$WORK/runs/darkmatter-gold-ref-300m/checkpoints/latest" \
  --keep-fraction 0.70 \
  --min-weight 0.15
```

**How Rho-1 cleans noisy web and OCR strata without dropping entire documents:** Because `gold-ref-300m` never trains on web crawls or historical OCR, it assigns high loss to archaic OCR glitches in `project_gutenberg_filtered` / `OpenCulture` and navigation boilerplate in `FineWeb-Edu`, while assigning low loss to clean factual prose, mathematical derivations, and API syntax. During DarkMatter Stage 1 training (`training.token_loss_weighting: rho1`), per-token excess loss `L_ref(t) - L_base(t)` keeps the top `70%` learnable high-signal tokens at weight `1.0` and damps the remaining `30%` noisy/boilerplate tokens to `min_weight: 0.15`, preserving dense factual signal without losing long-range document structure.

### 4. Pre-Populate DarkMatter's `16 GiB` Rank-0 Zipfian Hot Cache (`engram-sizing`)

Run `klab data engram-sizing` over the 300B prepared stream so Block 2's `40.00B` `tiered_nvme` Engram pre-populates its `16.0 GiB` Rank-0 host hot cache with the corpus's highest-frequency `[2, 3]`-gram row IDs before Step 1:

```sh
klab data engram-sizing "$PREPARED" \
  --config "$WORK/pretrain.yaml" \
  --output "$WORK/engram_sizing.json"
```

Bind `$WORK/engram_sizing.json` into `$WORK/paths.yaml` (`model.memory_hot_cache_sizing_path`), recompose `$WORK/pretrain.yaml`, and stage warmup on the 4× B70 box.
