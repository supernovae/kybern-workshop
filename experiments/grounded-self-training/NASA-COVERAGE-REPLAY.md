# Replaying the NASA coverage and width comparisons

For runnable study helpers, start from [the pinned replay worktree](REPLAY.md).

Use the source snapshots and tokenizer recipe referenced by the [initial native run](NASA-B70-BASELINE.md). Pin Model Lab to `80dc790cffa5341e4a9d0517b9c05f918e8cef41` and repack with its native trainer. These commands assume the original input preparation has produced `generated/seed.jsonl`, `generated/development.jsonl`, `generated/answers.json` and `work/tokenizer/tokenizer.json`. The tokenizer file SHA-256 is `03c59edb5dd9863b14180b1d5c5f446e48ce0eb34edc74c16a4ef89e5dda50e5` (distinct from its reported semantic identity).

```sh
python build_nasa_coverage_contrast.py nasa-ps.csv nasa-ps-identities.csv \
  work/tokenizer/tokenizer.json generated/seed.jsonl coverage-v1
```

To rebuild the proposal-only qualification panel used for both widths:

```sh
python - <<'PY'
import json
from pathlib import Path
import build_nasa_sibling_assay as b

split = b.split
b.split = lambda host: "development" if split(host) == "proposals" else "excluded"
panel, groups = b.build(b.read(Path("nasa-ps.csv")), b.read(Path("nasa-ps-identities.csv")))
panel["name"] = "nasa-year-proposal-siblings"
for name, value in [("qualification-answers.json", panel), ("qualification-groups.json", groups)]:
    (Path("coverage-v1") / name).write_bytes((json.dumps(value, ensure_ascii=False) + "\n").encode())
PY
```

Check both digests against the [frozen protocol](NASA-COVERAGE-PILOT.md). Use `qualify.yaml` as base, changing only `name`, `seed`, `dataset.train_path` (`coverage-v1/cross-host.jsonl` or `coverage-v1/sibling.jsonl`), arm-specific `dataset.cache_dir`, `logging.root_dir`, and device index. Paths can be made absolute. Run seeds 67 and 71 for both arms. For the wider configuration also change `model.hidden_dim` to 768, `model.ffn_dim` to 2064, and `model.num_heads` to 12, reusing the packed data. Use the same runtime profile device index for the training config. With one B70 run the cells in sequence at index 0; the published parallel run put the cells 67/control, 67/sibling, 71/sibling, 71/control on indexes 0, 1, 2, 3 respectively.

```sh
klab data prepare "$CONFIG" --cold-verify
klab train "$CONFIG" --runs-dir "$RUNS" --run-id "$RUN" --backend xpu \
  --runtime-profile "$TRAIN_PROFILE" --require-prepared
# For index-0-trained runs:
klab eval "$RUN" --runs-dir "$RUNS" --checkpoint "$GENERATION" --backend xpu \
  --runtime-profile "$EVAL_PROFILE" --answers coverage-v1/qualification-answers.json
python score_nasa_sibling_assay.py coverage-v1/qualification-answers.json \
  coverage-v1/qualification-groups.json "$ANSWER_RECEIPT"
```

Score steps 200, 400, 600 and 800. The old-panel retention check uses `generated/answers.json` at step 800, counted only when both IDs with the same numeric prefix are correct.

At the pinned Lab version, the CLI may reject parallel-trained index-1/2/3 runs: it validates against the training device initially while native frozen inference selects XPU index 0. To replay the observed evaluator path for those runs, select index 0 with a genuinely authorized XPU profile and use the same native loader and scorer below. It does not alter the stored checkpoint or require editing authorization evidence.

```sh
python - "$RUNS" "$RUN" "$GENERATION" "$EVAL_PROFILE" "$PANEL" <<'PY'
import sys
from pathlib import Path
from klab.device_visibility import confine
confine("xpu", 0)
from klab.config.models import RunConfig
from klab.evaluation.answers import read_answers, score_answers
from klab.evaluation.inference import load_run, write_inference_result
from klab.runtime_profile import authorize_profile, load_runtime_profile

runs, run, generation, device_profile, path = sys.argv[1:]
root = Path(runs)
saved = RunConfig.model_validate_json((root / run / "resolved_config.yaml").read_text())
eval_config = saved.model_copy(update={"runtime": saved.runtime.model_copy(
    update={"backend": "xpu", "precision": "fp32", "device_index": 0})})
authorization = authorize_profile(load_runtime_profile(Path(device_profile)), eval_config)
loaded = load_run(run, root, generation, "xpu", authorization=authorization,
                  hash_training_state=False, hash_run_data=False)
panel, digest = read_answers(Path(path))
print(write_inference_result(loaded.run, "answers", score_answers(loaded, panel, digest)))
PY
```

The published index-0 control path reproduced its step-200 native CLI receipt byte for byte. Compare reproduced input checksums and metrics, and record any runtime/device drift rather than assuming cross-host receipt hashes will match. See the [27M results](NASA-COVERAGE-RESULTS.md) and [60M results](NASA-WIDTH-RESULTS.md) for counts, initialization checks and receipt fingerprints.
