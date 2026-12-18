"""generate the dataset for one domain (resumable)
  python scripts/run_sweep.py --domain json
  python scripts/run_sweep.py --domain code --shard 2 --num-shards 4
  python scripts/run_sweep.py --domain json --limit 5      (quick test)
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.generate import run_sweep
from src.utils import load_config

ap = argparse.ArgumentParser()
ap.add_argument("--domain", required=True, choices=["code", "json", "prose"])
ap.add_argument("--shard", type=int, default=0)
ap.add_argument("--num-shards", type=int, default=1)
ap.add_argument("--limit", type=int, default=None)
ap.add_argument("--batch-size", type=int, default=None)
args = ap.parse_args()

cfg = load_config("sweep.yaml")
if args.batch_size:
    cfg["batch_size"] = args.batch_size
# shards split the prompts, so several jobs can run at once on the cluster
run_sweep(args.domain, cfg, args.shard, args.num_shards, args.limit)
