"""Train/val/test splits by prompt, so no prompt shows up in two splits."""
import random
from collections import defaultdict


def prompt_parts(prompt_ids, val_frac=0.15, test_frac=0.15, seed=0):
    """Map each prompt_id to "train", "val" or "test"."""
    # the sweep uses this too, so it only generates held-out keys for test prompts
    prompts = sorted(set(prompt_ids))
    random.Random(seed).shuffle(prompts)
    n_test, n_val = round(len(prompts) * test_frac), round(len(prompts) * val_frac)
    part = {p: "test" for p in prompts[:n_test]}
    part.update({p: "val" for p in prompts[n_test:n_test + n_val]})
    part.update({p: "train" for p in prompts[n_test + n_val:]})
    return part


def make_splits(meta, train_keys, heldout_keys, val_frac=0.15, test_frac=0.15, seed=0):
    """Split by prompt (train/val/test). Held-out keys only go into test_heldout, and only for
    test prompts. A wm output and its twin always end up in the same split."""
    part = prompt_parts([m["prompt_id"] for m in meta], val_frac, test_frac, seed)

    splits = {"train": [], "val": [], "test": [], "test_heldout": []}
    for i, m in enumerate(meta):
        p = part[m["prompt_id"]]
        if m["key"] in heldout_keys:
            if p == "test":
                splits["test_heldout"].append(i)
        elif m["key"] in train_keys:
            splits[p].append(i)
    check_splits(meta, splits, heldout_keys)
    return splits


def check_splits(meta, splits, heldout_keys):
    """Assert there is no prompt or key leakage between the splits."""
    prompts = {name: {meta[i]["prompt_id"] for i in idx} for name, idx in splits.items()}
    for a, b in [("train", "val"), ("train", "test"), ("val", "test"),
                 ("train", "test_heldout"), ("val", "test_heldout")]:
        assert not prompts[a] & prompts[b], f"prompt leak between {a} and {b}"
    for name in ("train", "val", "test"):
        assert all(meta[i]["key"] not in heldout_keys for i in splits[name]), f"held-out key in {name}"
    assert all(meta[i]["key"] in heldout_keys for i in splits["test_heldout"])

    where = defaultdict(set)
    for name, idx in splits.items():
        for i in idx:
            m = meta[i]
            where[(m["prompt_id"], m["delta"], m["gamma"], m["key"], m["sample_idx"])].add(name)
    assert all(len(s) == 1 for s in where.values()), "a wm/unwm pair got split up"
