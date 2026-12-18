"""pass@1 for code and schema validity for json, for every generated record
  python scripts/run_correctness.py --domains code json
"""
import argparse
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.correctness import check_code, validate, write_outputs
from src.prompts import load_prompts
from src.utils import RESULTS, load_config, load_generated, write_jsonl

ap = argparse.ArgumentParser()
ap.add_argument("--domains", nargs="+", default=["code", "json"], choices=["code", "json"])
ap.add_argument("--workers", type=int, default=os.cpu_count())
args = ap.parse_args()
cfg = load_config("sweep.yaml")

frames = []
for domain in args.domains:
    tasks = {p["prompt_id"]: p["task"] for p in load_prompts(domain, cfg)}
    records = load_generated(domain)

    def check(r):
        """Pass/fail for one record (tests for code, schema validation for json)."""
        task = tasks[r["prompt_id"]]
        if domain == "code":
            outcome = check_code(r["prompt_id"], task, r["completion_text"])
            return {"id": r["id"], "outcome": outcome, "ok": outcome == "pass"}
        outcome = validate(r["completion_text"], task["schema"])
        return {"id": r["id"], "outcome": outcome, "ok": outcome == "valid"}

    with ThreadPoolExecutor(args.workers) as pool:
        results = list(tqdm(pool.map(check, records), total=len(records), desc=domain))
    write_jsonl(RESULTS / f"correctness_{domain}.jsonl", results)

    # attach the sweep settings so the summary can group by delta / gamma
    meta = pd.DataFrame([{k: r[k] for k in ("id", "domain", "prompt_id", "watermarked", "delta", "gamma")}
                         for r in records])
    frames.append(meta.merge(pd.DataFrame(results), on="id"))

summary = write_outputs(pd.concat(frames), cfg["json"]["min_valid_rate"], RESULTS)
print(summary.round(3).to_string())
