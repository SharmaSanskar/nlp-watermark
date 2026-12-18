"""Project paths plus small jsonl and config helpers."""
import json
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
GENERATED = ROOT / "data" / "generated"
FEATURES = ROOT / "data" / "features"
RESULTS = ROOT / "results"
CHECKPOINTS = ROOT / "checkpoints"


def read_jsonl(path):
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                pass  # last line can be cut off if a job got killed
    return rows


def write_jsonl(path, rows, append=False):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a" if append else "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


def load_config(name):
    return yaml.safe_load((ROOT / "configs" / name).read_text(encoding="utf-8"))


def load_generated(domain):
    """All shards of the sweep for one domain, sorted by record id."""
    rows = [r for p in sorted(GENERATED.glob(f"{domain}.shard*.jsonl")) for r in read_jsonl(p)]
    return sorted(rows, key=lambda r: r["id"])
