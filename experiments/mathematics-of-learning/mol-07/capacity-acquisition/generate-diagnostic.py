import json
import runpy
from pathlib import Path
g = runpy.run_path(str(Path(__file__).with_name("generate.py")))
# Keep all training names and wordings, with new positive capacities only.
rows = g["panel"]("known-wording", g["TRAIN"], ("bin", "rack", "bay"), (3, 7))
with Path("work/panels/known-wording-new-counts.decisions.jsonl").open("w", encoding="utf-8") as out:
    for row in rows:
        out.write(json.dumps(row, sort_keys=True, separators=(",", ":")) + "\n")
