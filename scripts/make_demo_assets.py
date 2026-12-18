"""copies what demo.ipynb needs into demo/ so it runs without the big data / checkpoint folders
  python scripts/make_demo_assets.py
run after evaluate.py. examples are picked at random (seed 0) from the unseen-key test set
"""
import json
import random
import shutil
import sys
from pathlib import Path

import torch
from transformers import AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.splits import make_splits
from src.utils import CHECKPOINTS, FEATURES, GENERATED, RESULTS, ROOT, load_config, load_generated, read_jsonl

DEMO = ROOT / "demo"
KEY, DELTA, GAMMA = 4, 2.0, 0.25  # key 4 is never used in training
cfg = load_config("sweep.yaml")
tok = AutoTokenizer.from_pretrained(cfg["models"]["code"])
rng = random.Random(0)


def pick(data, records_by_id, idx):
    """Records for the given feature rows, with the decoded tokens added for display."""
    rows = []
    for i in idx:
        r = dict(records_by_id[data["meta"][i]["id"]])
        r["tokens"] = [tok.decode([t]) for t in r["completion_token_ids"][: int(data["mask"][i].sum())]]
        rows.append(r)
    return rows


def subset(data, idx):
    """Feature dict restricted to rows idx."""
    return {"features": data["features"][idx].clone(), "mask": data["mask"][idx].clone(),
            "labels": data["labels"][idx].clone(), "meta": [data["meta"][i] for i in idx]}


def cat(parts):
    """Concatenate feature dicts."""
    return {"features": torch.cat([p["features"] for p in parts]), "mask": torch.cat([p["mask"] for p in parts]),
            "labels": torch.cat([p["labels"] for p in parts]), "meta": [m for p in parts for m in p["meta"]]}


DEMO.mkdir(exist_ok=True)
(DEMO / "models").mkdir(exist_ok=True)
examples, settings = [], {}
for domain in ("code", "json", "prose"):
    data = torch.load(FEATURES / f"{domain}.pt", weights_only=False)
    by_id = {r["id"]: r for r in load_generated(domain)}
    held = make_splits(data["meta"], **cfg["splits"])["test_heldout"]
    meta = data["meta"]
    wm = [i for i in held if meta[i]["key"] == KEY and meta[i]["delta"] == DELTA
          and meta[i]["gamma"] == GAMMA and meta[i]["watermarked"]]
    # two watermarked examples, each paired with the unwatermarked output for the same prompt and setting
    chosen = rng.sample(sorted(wm), 2)
    idx = []
    for i in chosen:
        twin = next(j for j in held if meta[j]["prompt_id"] == meta[i]["prompt_id"] and meta[j]["key"] == KEY
                    and meta[j]["delta"] == DELTA and meta[j]["gamma"] == GAMMA and not meta[j]["watermarked"])
        idx += [i, twin]
    rows = [{**r, "kind": "model"} for r in pick(data, by_id, idx)]
    parts = [subset(data, idx)]

    if domain == "code":
        # one human solution (same prompt as the first example) and the first example after renaming variables
        pid = meta[chosen[0]]["prompt_id"]
        for name, match, kind in (("human_code", lambda m: m["id"] == f"human_{pid.replace('/', '_')}_g{GAMMA}_k{KEY}", "human"),
                                  ("attack_rename_code", lambda m: m["id"] == f"{meta[chosen[0]]['id']}_rename", "rename")):
            ev = torch.load(FEATURES / f"{name}.pt", weights_only=False)
            ev_rows = {r["id"]: r for r in read_jsonl(GENERATED / "eval" / f"{name}.jsonl")}
            j = [k for k, m in enumerate(ev["meta"]) if match(m)]
            if j:
                rows += [{**r, "kind": kind} for r in pick(ev, ev_rows, j)]
                parts.append(subset(ev, j))
            else:
                print(f"no {kind} example found for {pid}")

    torch.save(cat(parts), DEMO / f"features_{domain}.pt")
    examples += [{**r, "domain": domain} for r in rows]
    shutil.copy(CHECKPOINTS / f"scorer_{domain}_transformer_full.pt", DEMO / "models" / f"scorer_{domain}.pt")

    # tuned thresholds from evaluate.py so the demo gives the same decisions
    ev = json.loads((RESULTS / f"eval_{domain}.json").read_text(encoding="utf-8"))
    settings[domain] = {"sweet_entropy_threshold": ev["sweet_entropy_threshold"],
                        "entropy_weight_alpha": ev["entropy_weight_alpha"],
                        "thresholds_at_1fpr": {d: ev["thresholds_at_1fpr_val"][d]
                                               for d in ("kgw", "sweet", "entropy_weighted", "scorer_transformer")}}

# write examples, settings and the tokenizer
with open(DEMO / "examples.jsonl", "w", encoding="utf-8") as f:
    for r in examples:
        f.write(json.dumps(r) + "\n")
(DEMO / "settings.json").write_text(json.dumps(settings, indent=2), encoding="utf-8")
tok.save_pretrained(DEMO / "tokenizer")
print(f"wrote {len(examples)} examples to demo/")
