"""Approach 1: fine-tune an encoder classifier on the completion text only (no key)
  python scripts/train_encoder.py --domain code
  python scripts/train_encoder.py --domain code+json      (one model for both)
  python scripts/train_encoder.py --domain code --sanity  (should give AUC ~0.5)
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.train_encoder import train
from src.utils import load_config

ap = argparse.ArgumentParser()
ap.add_argument("--domain", required=True, choices=["code", "json", "code+json", "prose"])
ap.add_argument("--sanity", action="store_true")  # unwatermarked only, labelled by delta <= 1
ap.add_argument("--max-train", type=int, default=None)
args = ap.parse_args()

cfg = load_config("encoder.yaml")
if args.max_train:
    cfg["max_train_examples"] = args.max_train
result = train(args.domain, cfg, load_config("sweep.yaml")["splits"], sanity=args.sanity)
print(f"best val AUC: {result['best_val_auc']:.4f}")
