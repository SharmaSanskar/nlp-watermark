"""quick look at the generated data: counts, mean z by delta, lengths, a few samples
  python scripts/check_sweep.py --domain json
"""
import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.utils import load_generated

ap = argparse.ArgumentParser()
ap.add_argument("--domain", required=True)
ap.add_argument("--show", type=int, default=5)
args = ap.parse_args()

df = pd.DataFrame(load_generated(args.domain)).drop(columns=["completion_token_ids", "prompt_text"])
print(f"{len(df)} records, {df.prompt_id.nunique()} prompts, duplicate ids: {df.id.duplicated().sum()}")
print(df.watermarked.value_counts().rename("count").to_string(), "\n")
print(df.groupby(["gamma", "delta", "watermarked"]).agg(
    n=("id", "size"), z=("z_score", "mean"), z_std=("z_score", "std"),
    tokens=("num_scored_tokens", "mean"), truncated=("hit_max_tokens", "mean")).round(2).to_string())
# print a few watermarked samples to eyeball quality
for _, r in df[df.watermarked].sample(min(args.show, len(df)), random_state=0).iterrows():
    print(f"\n--- {r.id}  z={r.z_score:.2f}  T={r.num_scored_tokens}\n{r.completion_text[:600]}")
