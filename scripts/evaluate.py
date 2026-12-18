"""run every detector on the same test records and compute all the results
  python scripts/evaluate.py --domain code
uses whatever checkpoints / eval sets exist and skips the rest.
thresholds (1% FPR) are picked on validation and then used unchanged everywhere else.
also saves every detector's score per record to results/scores_{domain}.npz (for make_tables.py)
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import detectors
from src.features import FEATURE_NAMES, TYPE_COL, TYPES
from src.metrics import auc, auc_ci, threshold_at_fpr, tpr_at_fpr
from src.splits import make_splits
from src.utils import CHECKPOINTS, FEATURES, GENERATED, RESULTS, load_config, load_generated, read_jsonl

ap = argparse.ArgumentParser()
ap.add_argument("--domain", required=True, choices=["code", "json", "prose"])
args = ap.parse_args()
domain = args.domain
split_cfg = load_config("sweep.yaml")["splits"]
ENTROPY, GREEN = FEATURE_NAMES.index("entropy"), FEATURE_NAMES.index("green")
max_length = load_config("encoder.yaml")["max_length"]

# load the main feature file and splits. records are reordered to match the feature rows
main = torch.load(FEATURES / f"{domain}.pt", weights_only=False)
by_id = {r["id"]: r for r in load_generated(domain)}
records = [by_id[m["id"]] for m in main["meta"]]
splits = {k: np.array(v, dtype=int) for k, v in make_splits(main["meta"], **split_cfg).items()}
y = main["labels"].numpy()

# baseline settings are tuned on val. missing checkpoints are skipped later
sweet_threshold = detectors.tune_sweet_threshold(main, splits["val"])
entropy_alpha = detectors.tune_entropy_alpha(main, splits["val"])
encoders = {"encoder": CHECKPOINTS / f"encoder_{domain}"}
if domain in ("code", "json"):
    encoders["encoder_pooled"] = CHECKPOINTS / "encoder_code+json"
scorers = {arch: CHECKPOINTS / f"scorer_{domain}_{arch}_full.pt" for arch in ("transformer", "mlp")}
scorers["transformer_no_logprob"] = CHECKPOINTS / f"scorer_{domain}_transformer_no_logprob.pt"


def score_all(records, data):
    """Returns {detector: scores} and the transformer's per-token scores (or None)."""
    # data is None when an eval set has no feature file yet, then only text-based detectors run
    scores, token_scores = {"kgw": detectors.kgw_scores(records)}, None
    if data is not None:
        scores["sweet"] = detectors.sweet_scores(data, sweet_threshold)
        scores["entropy_weighted"] = detectors.entropy_weighted_scores(data, entropy_alpha)
    for name, path in encoders.items():
        if path.exists():
            scores[name] = detectors.encoder_scores(path, records, max_length)
    for arch, path in scorers.items():
        if path.exists() and data is not None:
            scores[f"scorer_{arch}"], ts = detectors.scorer_scores(path, data)
            token_scores = ts if arch == "transformer" else token_scores
    return scores, token_scores


saved = {}  # everything that goes into scores_{domain}.npz


def save_scores(prefix, scores, **extra):
    """Add scores (and any extra arrays) to the npz under prefix/."""
    for d, s in scores.items():
        saved[f"{prefix}/{d}"] = np.asarray(s, dtype=np.float32)
    for k, v in extra.items():
        saved[f"{prefix}/{k}"] = np.asarray(v)


def summary(labels, s, threshold, with_ci=False):
    """AUC, TPR and FPR at the given threshold, optionally with a bootstrap CI for AUC."""
    out = {"n": int(len(labels)), "auc": auc(labels, s),
           "tpr_at_1fpr": tpr_at_fpr(labels, s, threshold=threshold),
           "fpr": float((s[labels == 0] > threshold).mean()) if (labels == 0).any() else None}
    if with_ci:
        out["auc_ci"] = auc_ci(labels, s)
    return out


# score the main set once, everything below reuses these
scores, token_scores = score_all(records, main)
val = splits["val"]
thresholds = {d: threshold_at_fpr(s[val][y[val] == 0], 0.01) for d, s in scores.items()}
test, held = splits["test"], splits["test_heldout"]
results = {"domain": domain, "split_cfg": split_cfg, "sweet_entropy_threshold": sweet_threshold,
           "entropy_weight_alpha": entropy_alpha,
           "thresholds_at_1fpr_val": thresholds, "detectors": list(scores)}

# exp 1: seen keys vs held-out keys (both on test prompts)
results["key_generalization"] = {
    d: {"seen": summary(y[test], s[test], thresholds[d], True),
        "heldout": summary(y[held], s[held], thresholds[d], True)} for d, s in scores.items()}

# exp 2: detection vs strength (gamma, delta) and vs length, and which detector wins where
deltas = np.array([m["delta"] for m in main["meta"]])
gammas = np.array([m["gamma"] for m in main["meta"]])
lengths = np.array([m["num_tokens"] for m in main["meta"]])
buckets = {"0-50": (0, 50), "50-100": (50, 100), "100-200": (100, 200), "200-inf": (200, 10**9)}


def subset_summary(idx, with_ci=False):
    """Summary for every detector on idx, None if it has only one class."""
    if len(set(y[idx])) < 2:
        return None
    return {d: summary(y[idx], s[idx], thresholds[d], with_ci) for d, s in scores.items()}


def by_strength(idx):
    """Summaries per (gamma, delta) setting."""
    return {f"g{g}_d{dl}": subset_summary(idx[(gammas[idx] == g) & (deltas[idx] == dl)])
            for g, dl in sorted(set(zip(gammas.tolist(), deltas.tolist())))}


def by_length(idx, with_ci=False):
    """Summaries per output length bucket."""
    return {name: subset_summary(idx[(lengths[idx] >= lo) & (lengths[idx] < hi)], with_ci)
            for name, (lo, hi) in buckets.items()}


# sanity check for the length shortcut (position is j/T, so the scorer can see length):
# how well does output length alone separate wm from unwm? direction picked on val
sign = 1.0 if auc(y[val], lengths[val].astype(float)) >= 0.5 else -1.0
len_score = sign * lengths.astype(float)
results["length_only"] = {
    "direction": "longer = wm" if sign > 0 else "shorter = wm",
    "mean_len_wm": float(lengths[test][y[test] == 1].mean()),
    "mean_len_unwm": float(lengths[test][y[test] == 0].mean()),
    **summary(y[test], len_score[test], threshold_at_fpr(len_score[val][y[val] == 0], 0.01), True)}
print(f"length-only baseline: AUC {results['length_only']['auc']:.3f} "
      f"(mean length wm {results['length_only']['mean_len_wm']:.0f}, unwm {results['length_only']['mean_len_unwm']:.0f})")

# per-record scores for make_tables.py
split_name = np.full(len(y), "", dtype=object)
for k, idx in splits.items():
    split_name[idx] = k
save_scores("main", scores, labels=y, split=split_name.astype(str), delta=deltas, gamma=gammas,
            length=lengths, key=np.array([m["key"] for m in main["meta"]]), length_only=len_score,
            prompt=np.array([m["prompt_id"] for m in main["meta"]]),
            **{f"threshold/{d}": t for d, t in thresholds.items()})

results["by_delta"] = by_strength(test)
results["by_length"] = by_length(test, with_ci=True)
# only the winner per cell is kept here, the full numbers are in the npz
results["by_delta_length"] = {}
for name, (lo, hi) in buckets.items():
    idx = test[(lengths[test] >= lo) & (lengths[test] < hi)]
    cells = by_strength(idx)
    results["by_delta_length"][name] = {
        k: None if v is None else {"auc": {d: v[d]["auc"] for d in v},
                                   "best": max(v, key=lambda d: v[d]["auc"]),
                                   "auc_best": max(v[d]["auc"] for d in v)}
        for k, v in cells.items()}


# cross-domain: scorer trained on another domain, run as is on this domain's test set
results["cross_domain"] = {}
for other in ("code", "json", "prose"):
    path = CHECKPOINTS / f"scorer_{other}_transformer_full.pt"
    if other == domain or not path.exists():
        continue
    s, _ = detectors.scorer_scores(path, main)
    t = threshold_at_fpr(s[val][y[val] == 0], 0.01)
    save_scores("cross", {f"trained_on_{other}": s})
    results["cross_domain"][f"trained_on_{other}"] = summary(y[test], s[test], t, True)
    print(f"scorer trained on {other}: AUC on {domain} test {results['cross_domain'][f'trained_on_{other}']['auc']:.3f}")


def eval_set(name):
    """Records of an eval set in feature-file order, plus the features (None if not extracted)."""
    feat_path = FEATURES / f"{name}.pt"
    rows = read_jsonl(GENERATED / "eval" / f"{name}.jsonl")
    if not feat_path.exists():
        return rows, None
    data = torch.load(feat_path, weights_only=False)
    ids = {r["id"]: r for r in rows}
    return [ids[m["id"]] for m in data["meta"]], data


# exp 3: false positives on human text
if (GENERATED / "eval" / f"human_{domain}.jsonl").exists():
    rows, data = eval_set(f"human_{domain}")
    s_human, _ = score_all(rows, data)
    save_scores("human", s_human)
    results["human_fpr"] = {d: {"human_fpr": float((s > thresholds[d]).mean()),
                                "model_unwm_test_fpr": float((scores[d][test][y[test] == 0] > thresholds[d]).mean()),
                                "n_human": len(s)} for d, s in s_human.items()}

# exp 4: attacks, AUC on attacked records vs the same records before the attack
results["attacks"] = {}
row_of = {m["id"]: i for i, m in enumerate(main["meta"])}
for path in sorted((GENERATED / "eval").glob(f"attack_*_{domain}.jsonl")):
    rows, data = eval_set(path.stem)
    if not rows:
        continue  # attack applied to nothing
    # only compare records where the attack kept the program / json behaviour the same
    keep = np.array([r["semantics_ok"] for r in rows])
    src = np.array([row_of[r["source_id"]] for r in rows])
    labels = np.array([int(r["watermarked"]) for r in rows])
    s_att, _ = score_all(rows, data)
    save_scores(path.stem, s_att, source_row=src, labels=labels, semantics_ok=keep)
    results["attacks"][path.stem] = {
        "n_records": len(rows), "semantics_preserved": float(keep.mean()),
        **{d: {"clean": summary(labels[keep], scores[d][src[keep]], thresholds[d]),
               "attacked": summary(labels[keep], s[keep], thresholds[d])} for d, s in s_att.items()}}

# exp 5: which token types the transformer scores highest
if token_scores is not None:
    m = main["mask"][test]
    types = main["features"][test][..., TYPE_COL][m].long()
    ts = token_scores[test][m]
    labels_tok = torch.tensor(y[test]).unsqueeze(1).expand_as(m)[m]
    results["token_types"] = {
        TYPES[t]: {"share": float((types == t).float().mean()),
                   "mean_abs_score": float(ts[types == t].abs().mean()),
                   "mean_score_wm": float(ts[(types == t) & (labels_tok == 1)].mean()),
                   "mean_score_unwm": float(ts[(types == t) & (labels_tok == 0)].mean())}
        for t in range(len(TYPES)) if (types == t).any()}

# learned vs fixed weighting: per entropy bin, (mean score of green tokens - red tokens) for the
# transformer, next to the entropy^alpha weight
if token_scores is not None:
    m = main["mask"][test]
    ent = main["features"][test][..., ENTROPY][m]
    green = main["features"][test][..., GREEN][m] > 0.5
    ts = token_scores[test][m]
    # equal-count bins, since most code/json tokens have entropy near 0
    edges = torch.quantile(ent, torch.linspace(0, 1, 11))
    bins = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        b = (ent >= lo) & (ent <= hi)
        if (b & green).any() and (b & ~green).any():
            bins.append({"entropy_low": float(lo), "entropy_high": float(hi), "entropy_mean": float(ent[b].mean()),
                         "learned_weight": float(ts[b & green].mean() - ts[b & ~green].mean()),
                         "fixed_weight": float(detectors.entropy_weights(ent[b], entropy_alpha).mean()),
                         "n_tokens": int(b.sum())})
    learned = np.array([b["learned_weight"] for b in bins])
    fixed = np.array([b["fixed_weight"] for b in bins])
    results["learned_vs_fixed_weighting"] = {
        "alpha": entropy_alpha, "bins": bins,
        "spearman": float(pd.Series(learned).corr(pd.Series(fixed), method="spearman")) if len(bins) > 2 else None}

RESULTS.mkdir(exist_ok=True)
(RESULTS / f"eval_{domain}.json").write_text(json.dumps(results, indent=2))
np.savez_compressed(RESULTS / f"scores_{domain}.npz", **saved)
for d in scores:
    kg = results["key_generalization"][d]
    print(f"{d:<20} AUC seen {kg['seen']['auc']:.3f}  held-out {kg['heldout']['auc']:.3f}  "
          f"TPR@1%FPR seen {kg['seen']['tpr_at_1fpr']:.3f}")
print(f"wrote results/eval_{domain}.json")
