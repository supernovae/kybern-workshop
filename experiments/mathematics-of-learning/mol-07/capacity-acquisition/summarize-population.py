"""Report the predeclared seed-paired, strict wording endpoint."""
import hashlib
import json
from pathlib import Path
from statistics import median
from summarize import score

SEEDS = (59, 61, 67, 71)
ARMS = ("repetition", "coverage")
STEPS = (256, 512, 1024)
PANELS = ("development", "confirmation")


def read(path):
    return json.loads(path.read_text())


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def total(result):
    return sum(pair[0] for pair in result["pairs"].values())


work = Path("work")
pop = Path("population")
assert (pop / "DONE").is_file()
result = {
    "schema_version": 1, "seeds": list(SEEDS),
    "input_audit_sha256": sha(work / "input-audit.json"),
    "panel_sha256": {p: sha(work / "panels" / f"{p}.decisions.jsonl") for p in PANELS},
    "pairs": [],
}
native_manifest = {
    "schema_version": 1, "evaluation": "decisions", "metric": ["overall", "accuracy"],
    "budgets": [32768, 65536, 131072], "threshold": 0.875, "direction": "at_least",
    "baseline": ARMS[0], "candidate": ARMS[1], "paired_by_seed": True,
    "cohorts": {arm: [] for arm in ARMS},
}
panels = {
    p: {row["id"]: row for row in map(json.loads, (work / "panels" / f"{p}.decisions.jsonl").read_text().splitlines())}
    for p in PANELS
}
starts = []
sources = set()
tokenizers = set()
for seed in SEEDS:
    pair = {"seed": seed}
    result["pairs"].append(pair)
    initial = []
    for arm in ARMS:
        folder = pop / f"{arm}-{seed}"
        run_id = f"capacity-population-{arm}-{seed}"
        weights, = (work / "runs" / run_id / "checkpoints").glob("step_00000000_*/*.safetensors")
        initial.append(sha(weights))
        arm_result = pair[arm] = {
            "initial_weights_sha256": initial[-1],
            "train_invocation_seconds": float((folder / "train-wall-seconds.txt").read_text()),
        }
        for panel in PANELS:
            arm_result[panel] = []
            for step in STEPS:
                path = folder / f"{panel}-{step}.json"
                identity = read(path)["identity"]
                ver = read(folder / f"verify-{step}.json")
                assert ver["valid"] and ver["resume_level"] == "full"
                assert identity["config"]["seed"] == seed and identity["run_id"] == run_id
                assert identity["training_runtime"]["backend"] == "xpu"
                assert identity["tokens_seen"] == step * 128
                sources.add(identity["source_identity_sha256"])
                tokenizers.add(identity["tokenizer_sha256"])
                data = read(path)
                point = score(data, panels[panel])
                point["strict_total"] = total(point)
                point["native_item_accuracy"] = data["decisions"]["overall"]["accuracy"]
                arm_result[panel].append(point)
                if panel == "confirmation":
                    native_manifest["cohorts"][arm].append(str(path))
    assert initial[0] == initial[1]
    starts.append(initial[0])
    pair["strict_confirmation_endpoint_delta"] = (
        pair["coverage"]["confirmation"][-1]["strict_total"] -
        pair["repetition"]["confirmation"][-1]["strict_total"]
    )
assert len(sources) == len(tokenizers) == 1 and len(set(starts)) == len(SEEDS)
result["training_source_sha256"] = sources.pop()
result["tokenizer_sha256"] = tokenizers.pop()
result["median_paired_delta"] = median(p["strict_confirmation_endpoint_delta"] for p in result["pairs"])
Path("population-native-manifest.json").write_text(json.dumps(native_manifest, indent=2) + "\n")
print(json.dumps(result, indent=2))
