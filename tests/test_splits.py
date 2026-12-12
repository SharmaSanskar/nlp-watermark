import itertools

import numpy as np
import pytest

from src.metrics import auc, threshold_at_fpr, tpr_at_fpr
from src.splits import check_splits, make_splits, prompt_parts

CFG = dict(train_keys=[1, 2, 3], heldout_keys=[4, 5], val_frac=0.2, test_frac=0.2, seed=0)


def fake_meta(n_prompts=40):
    return [{"prompt_id": f"P{p}", "delta": d, "gamma": 0.5, "key": k, "sample_idx": s, "watermarked": w}
            for p, d, k, s, w in itertools.product(range(n_prompts), [1.0, 2.0], [1, 2, 3, 4, 5], [0, 1], [True, False])]


def test_split_rules():
    meta = fake_meta()
    splits = make_splits(meta, **CFG)
    prompts = {k: {meta[i]["prompt_id"] for i in v} for k, v in splits.items()}
    assert not prompts["train"] & prompts["test"] and not prompts["val"] & prompts["test"]
    assert prompts["test_heldout"] <= prompts["test"]
    assert {meta[i]["key"] for i in splits["train"] + splits["val"] + splits["test"]} == {1, 2, 3}
    assert {meta[i]["key"] for i in splits["test_heldout"]} == {4, 5}
    for name in splits:  # classes balanced in every split
        labels = [meta[i]["watermarked"] for i in splits[name]]
        assert sum(labels) * 2 == len(labels)


def test_deterministic():
    assert make_splits(fake_meta(), **CFG) == make_splits(fake_meta(), **CFG)


def test_check_catches_prompt_leak():
    meta = fake_meta()
    splits = make_splits(meta, **CFG)
    leaked = next(i for i in splits["test"])
    splits["train"].append(leaked)
    with pytest.raises(AssertionError):
        check_splits(meta, splits, [4, 5])


def test_check_catches_key_leak():
    meta = fake_meta()
    splits = make_splits(meta, **CFG)
    splits["train"].append(splits["test_heldout"][0])
    with pytest.raises(AssertionError):
        check_splits(meta, splits, [4, 5])


def test_metrics():
    y = np.array([0] * 100 + [1] * 100)
    assert auc(y, np.r_[np.zeros(100), np.ones(100)]) == 1.0
    rng = np.random.default_rng(0)
    neg = rng.normal(size=10000)
    thr = threshold_at_fpr(neg, 0.01)
    assert (neg > thr).mean() == pytest.approx(0.01, abs=0.002)
    assert tpr_at_fpr(y, np.r_[rng.normal(size=100), rng.normal(10, 1, size=100)]) == 1.0


def test_sweep_strengths_main_gamma_plus_check():
    from src.generate import strengths
    grid = {"gamma": 0.25, "deltas": [0.5, 1.0, 2.0, 4.0], "gamma_check": [[2.0, 0.5]]}
    assert strengths(grid) == [(0.5, 0.25), (1.0, 0.25), (2.0, 0.25), (4.0, 0.25), (2.0, 0.5)]


def test_sweep_only_generates_heldout_keys_for_test_prompts():
    # the sweep skips held-out keys on train/val prompts; make_splits should still
    # pick the same test prompts and use every record that was generated
    full = fake_meta()
    part = prompt_parts([m["prompt_id"] for m in full], CFG["val_frac"], CFG["test_frac"], CFG["seed"])
    sweep = [m for m in full if m["key"] not in CFG["heldout_keys"] or part[m["prompt_id"]] == "test"]
    a, b = make_splits(full, **CFG), make_splits(sweep, **CFG)
    for name in a:
        assert {full[i]["prompt_id"] for i in a[name]} == {sweep[i]["prompt_id"] for i in b[name]}
        assert len(a[name]) == len(b[name])
    assert sum(len(v) for v in b.values()) == len(sweep)
