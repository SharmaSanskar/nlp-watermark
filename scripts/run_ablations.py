"""Approach 2: small hyperparameter search, then every feature variant x {transformer, mlp}
  python scripts/run_ablations.py --domain code
  python scripts/run_ablations.py --domain json --skip-search
  python scripts/run_ablations.py --domain code --skip-search --variants no_logprob
    (adds to the existing ablations json, keeps the size picked by the earlier search)
"""
import argparse
import itertools
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.train_scorer import train
from src.utils import CHECKPOINTS, FEATURES, RESULTS, load_config

ap = argparse.ArgumentParser()
ap.add_argument("--domain", required=True, choices=["code", "json", "prose"])
ap.add_argument("--skip-search", action="store_true")
ap.add_argument("--variants", nargs="+", default=None, help="only train these variants")
args = ap.parse_args()

# load features and the earlier results file, if any
cfg, split_cfg = load_config("scorer.yaml"), load_config("sweep.yaml")["splits"]
data = torch.load(FEATURES / f"{args.domain}.pt", weights_only=False)
CHECKPOINTS.mkdir(exist_ok=True)
model_cfg = dict(cfg["model"])
out_file = RESULTS / f"ablations_{args.domain}.json"
old = json.loads(out_file.read_text()) if out_file.exists() else None
if args.skip_search and old:
    model_cfg = old["chosen_model_cfg"]

# grid over model size using the full feature set, best val AUC wins
search = []
if not args.skip_search:
    for d_model, n_layers in itertools.product(cfg["search"]["d_model"], cfg["search"]["n_layers"]):
        trial_cfg = {**model_cfg, "d_model": d_model, "n_layers": n_layers}
        r = train(data, split_cfg, cfg, cfg["variants"]["full"], "transformer", trial_cfg)
        print(f"d_model={d_model} n_layers={n_layers}: val AUC {r['val_auc']:.4f} ({r['n_params']} params)")
        search.append(r)
    model_cfg = max(search, key=lambda r: r["val_auc"])["model_cfg"]
print("using", model_cfg)

# each feature variant with both architectures, at the chosen size
ablation = []
variants = {k: v for k, v in cfg["variants"].items() if args.variants is None or k in args.variants}
for variant, columns in variants.items():
    for arch in ("transformer", "mlp"):
        r = train(data, split_cfg, cfg, columns, arch, model_cfg,
                  out_path=CHECKPOINTS / f"scorer_{args.domain}_{arch}_{variant}.pt")
        print(f"{variant:<15} {arch:<12} val AUC {r['val_auc']:.4f}")
        ablation.append({"variant": variant, **r})

if args.variants and old:
    # keep the earlier runs, replace only the variants trained now
    ablation = [r for r in old["ablation"] if r["variant"] not in variants] + ablation
    search = old["search"]
RESULTS.mkdir(exist_ok=True)
out_file.write_text(json.dumps({"chosen_model_cfg": model_cfg, "search": search, "ablation": ablation}, indent=2))
