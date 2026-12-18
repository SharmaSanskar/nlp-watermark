"""download the datasets into data/raw/ as jsonl
  python scripts/download_data.py
  python scripts/download_data.py --only c4
"""
import argparse
import json
import sys
from pathlib import Path

from datasets import load_dataset

RAW = Path(__file__).resolve().parents[1] / "data" / "raw"

JSB_HF_ID = "epfl-dlab/JSONSchemaBench"
JSB_SUBSETS = [
    "Github_easy", "Github_medium", "Github_hard", "Glaiveai2K", "Kubernetes",
    "Snowplow", "JsonSchemaStore", "WashingtonPost",
]


def write_jsonl(path, rows):
    """Write rows (any iterable) to a jsonl file and return how many were written."""
    n = 0
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
            n += 1
    print(f"  wrote {n:>6} rows -> {path.relative_to(RAW.parents[1])}")
    return n


def get_humaneval():
    """HumanEval test set, keeping only the fields we use."""
    print("HumanEval")
    ds = load_dataset("openai/openai_humaneval", split="test")
    return write_jsonl(RAW / "humaneval.jsonl", (
        {k: ex[k] for k in ("task_id", "prompt", "canonical_solution", "test", "entry_point")}
        for ex in ds
    ))


def get_mbpp():
    """All splits of sanitized MBPP in one file, with the split kept as a column."""
    print("MBPP (sanitized)")
    rows = []
    for split in ("train", "validation", "test", "prompt"):
        ds = load_dataset("google-research-datasets/mbpp", "sanitized", split=split)
        for ex in ds:
            rows.append({
                "task_id": ex["task_id"], "split": split, "prompt": ex["prompt"],
                "code": ex["code"], "test_list": ex["test_list"],
                "test_imports": ex["test_imports"],
            })
    return write_jsonl(RAW / "mbpp.jsonl", rows)


def get_jsonschemabench():
    """Schemas from the JSONSchemaBench subsets listed in JSB_SUBSETS."""
    print("JSONSchemaBench")
    rows = []
    for subset in JSB_SUBSETS:
        for split, ds in load_dataset(JSB_HF_ID, subset).items():
            for i, ex in enumerate(ds):
                # some subsets have no unique_id, so make one from subset/split/position
                rows.append({"schema_id": ex.get("unique_id") or f"{subset}_{split}_{i}",
                             "subset": subset, "split": split, "json_schema": ex["json_schema"]})
    return write_jsonl(RAW / "jsonschemabench.jsonl", rows)


def get_c4(n_docs, prompt_words, min_words):
    """First n_docs long enough C4 realnewslike docs, split into prompt and human continuation."""
    # streamed, so we never download all of C4. skip docs too short for prompt + continuation
    print(f"C4 realnewslike (streaming, {n_docs} docs)")
    ds = load_dataset("allenai/c4", "realnewslike", split="validation", streaming=True)
    rows = []
    for i, ex in enumerate(ds):
        words = ex["text"].split()
        if len(words) < min_words:
            continue
        rows.append({
            "doc_id": f"c4_{i}", "url": ex["url"], "text": ex["text"],
            "prompt_text": " ".join(words[:prompt_words]),
            "human_continuation": " ".join(words[prompt_words:]),
        })
        if len(rows) >= n_docs:
            break
    return write_jsonl(RAW / "c4_realnewslike.jsonl", rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", choices=["humaneval", "mbpp", "jsb", "c4"])
    ap.add_argument("--c4-docs", type=int, default=300)
    ap.add_argument("--c4-prompt-words", type=int, default=64)
    ap.add_argument("--c4-min-words", type=int, default=300)
    args = ap.parse_args()
    RAW.mkdir(parents=True, exist_ok=True)

    jobs = {
        "humaneval": get_humaneval,
        "mbpp": get_mbpp,
        "jsb": get_jsonschemabench,
        "c4": lambda: get_c4(args.c4_docs, args.c4_prompt_words, args.c4_min_words),
    }
    # keep going if one dataset fails, report at the end
    failed = []
    for name, fn in jobs.items():
        if args.only and name != args.only:
            continue
        try:
            fn()
        except Exception as e:
            print(f"  FAILED {name}: {type(e).__name__}: {e}")
            failed.append(name)
    if failed:
        sys.exit(f"failed: {failed}")


if __name__ == "__main__":
    main()
