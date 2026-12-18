"""per-token features -> data/features/{name}.pt
  python scripts/extract_features.py --domain code
  python scripts/extract_features.py --domain code --input data/generated/eval/human_code.jsonl
"""
import argparse
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.features import extract
from src.generate import load_model
from src.utils import FEATURES, load_config, load_generated, read_jsonl

ap = argparse.ArgumentParser()
ap.add_argument("--domain", required=True, choices=["code", "json", "prose"])
ap.add_argument("--input", default=None, help="jsonl of records (default: the sweep output)")
ap.add_argument("--limit", type=int, default=None)
args = ap.parse_args()

cfg = load_config("sweep.yaml")
if args.input:
    records, name = read_jsonl(args.input), Path(args.input).stem
else:
    records, name = load_generated(args.domain), args.domain
records = records[: args.limit]

# features need the same model that generated the text (entropy, top-5 mass etc. come from its logits)

model, tok = load_model(cfg["models"][args.domain])
data = extract(records, model, tok, args.domain, cfg["max_new_tokens"][args.domain],
               source=args.input or f"sweep:{args.domain}")
FEATURES.mkdir(parents=True, exist_ok=True)
torch.save(data, FEATURES / f"{name}.pt")
print(f"wrote data/features/{name}.pt: features {tuple(data['features'].shape)}")
