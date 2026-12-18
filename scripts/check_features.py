"""check a feature file: nan/inf, green fraction vs gamma, entropy by token type
  python scripts/check_features.py --name json
"""
import argparse
import sys
from pathlib import Path

import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.features import FEATURE_NAMES, TYPE_COL, TYPES
from src.utils import FEATURES

ap = argparse.ArgumentParser()
ap.add_argument("--name", required=True, help="e.g. code, json, human_code")
args = ap.parse_args()

d = torch.load(FEATURES / f"{args.name}.pt", weights_only=False)
x, mask = d["features"], d["mask"]
print(f"features {tuple(x.shape)}, real tokens {int(mask.sum())}, "
      f"NaN {int(torch.isnan(x).sum())}, inf {int(torch.isinf(x).sum())}")

# one row per real token, with the record-level label and gamma copied onto each token
tok = pd.DataFrame(x[mask].numpy(), columns=FEATURE_NAMES)
tok["type"] = [TYPES[int(t)] for t in x[mask][:, TYPE_COL]]
tok["watermarked"] = d["labels"].unsqueeze(1).expand_as(mask)[mask].numpy().astype(bool)
tok["gamma"] = torch.tensor([m["gamma"] for m in d["meta"]]).unsqueeze(1).expand_as(mask)[mask].numpy()

print("\ngreen fraction (unwatermarked should be ~gamma):")
print(tok.groupby(["gamma", "watermarked"]).green.mean().round(3).to_string())
print("\nby token type:")
print(tok.groupby("type").agg(share=("entropy", lambda s: len(s) / len(tok)),
                              entropy=("entropy", "mean"), top5_mass=("top5_mass", "mean")).round(3).to_string())
