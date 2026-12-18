import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("make_tables", ROOT / "scripts" / "make_tables.py")
make_tables = importlib.util.module_from_spec(spec)
spec.loader.exec_module(make_tables)


def fake_scores(n_prompts=40, per_prompt=10, seed=0):
    rng = np.random.default_rng(seed)
    groups = np.repeat(np.arange(n_prompts), per_prompt)
    labels = np.tile([0, 1], len(groups) // 2)
    good = labels + rng.normal(0, 0.5, len(labels))
    bad = labels + rng.normal(0, 3.0, len(labels))
    return labels, good, bad, groups


def test_paired_bootstrap_same_scores_is_not_significant():
    labels, good, _, groups = fake_scores()
    diff, lo, hi, p = make_tables.paired_bootstrap(labels, good, good, groups, n=200)
    assert diff == 0 and lo == 0 and hi == 0 and p == 1.0


def test_paired_bootstrap_finds_a_clear_difference():
    labels, good, bad, groups = fake_scores()
    diff, lo, hi, p = make_tables.paired_bootstrap(labels, good, bad, groups, n=200)
    assert diff > 0 and lo > 0 and p < 0.05


def test_tpr_fpr_at_uses_validation_threshold():
    neg_val = np.linspace(0, 1, 1001)  # 1% fpr threshold is 0.99
    labels = np.array([0, 0, 1, 1])
    scores = np.array([0.5, 0.995, 0.98, 1.5])
    tpr, fpr = make_tables.tpr_fpr_at(labels, scores, neg_val, 0.01)
    assert tpr == 0.5 and fpr == 0.5


def test_write_makes_md_and_csv(tmp_path, monkeypatch):
    monkeypatch.setattr(make_tables, "TABLES", tmp_path)
    make_tables.write(pd.DataFrame({"a": [1.23456, float("nan")], "b": ["x", "y"]}), "t", "title")
    md = (tmp_path / "t.md").read_text()
    assert "# title" in md and "1.235" in md and "| x |" in md
    assert (tmp_path / "t.csv").exists()


def test_threshold_metrics_matches_hand_count():
    neg_val = np.linspace(0, 1, 1001)  # threshold 0.99
    labels = np.array([0, 0, 1, 1])
    scores = np.array([0.5, 0.995, 0.98, 1.5])  # tp=1, fp=1, fn=1, tn=1
    m = make_tables.threshold_metrics(labels, scores, neg_val)
    assert m["accuracy"] == 0.5 and m["precision"] == 0.5 and m["recall"] == 0.5 and m["F1"] == 0.5
