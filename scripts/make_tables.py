"""Tables for the report, from results/scores_*.npz and the results/*.json files.

    python scripts/make_tables.py --domains code json prose

Writes results/tables/*.md and *.csv. Skips anything that's missing.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.metrics import auc, auc_ci, threshold_at_fpr
from src.utils import RESULTS

TABLES = RESULTS / "tables"
FPR_LEVELS = (0.001, 0.01, 0.05)
NAMES = {"kgw": "KGW", "sweet": "SWEET", "entropy_weighted": "Entropy-weighted",
         "scorer_transformer": "Scorer (transformer)", "scorer_mlp": "Scorer (MLP)",
         "scorer_transformer_no_logprob": "Scorer, no logprob",
         "encoder": "Encoder", "encoder_pooled": "Encoder (code+json)", "length_only": "Length only"}


def write(df, name, title=""):
    TABLES.mkdir(parents=True, exist_ok=True)
    df.to_csv(TABLES / f"{name}.csv", index=False)
    # small markdown writer so we don't need tabulate
    cols = list(df.columns)
    lines = [f"# {title}", ""] if title else []
    lines += ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for _, row in df.iterrows():
        lines.append("| " + " | ".join(fmt(row[c]) for c in cols) + " |")
    (TABLES / f"{name}.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("wrote", f"results/tables/{name}.md")


def fmt(v):
    if isinstance(v, float):
        return "" if np.isnan(v) else f"{v:.3f}"
    return str(v)


def load_npz(domain):
    path = RESULTS / f"scores_{domain}.npz"
    if not path.exists():
        return None
    z = np.load(path, allow_pickle=False)
    return {k: z[k] for k in z.files}


def detectors_in(z, prefix="main"):
    skip = {"labels", "split", "delta", "gamma", "length", "key", "prompt", "source_row", "semantics_ok"}
    found = [k.split("/", 1)[1] for k in z if k.startswith(prefix + "/") and "/threshold/" not in k]
    found = [d for d in found if d not in skip]
    return [d for d in NAMES if d in found]


def tpr_fpr_at(labels, scores, neg_val, level):
    # threshold from the validation negatives, then measured on this subset
    t = threshold_at_fpr(neg_val, level)
    return float((scores[labels == 1] > t).mean()), float((scores[labels == 0] > t).mean())


def threshold_metrics(labels, scores, neg_val, level=0.01):
    """Accuracy, precision, recall and F1 at the validation threshold for one FPR level."""
    pred = scores > threshold_at_fpr(neg_val, level)
    tp = int((pred & (labels == 1)).sum())
    fp = int((pred & (labels == 0)).sum())
    fn = int((~pred & (labels == 1)).sum())
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"accuracy": float((pred == (labels == 1)).mean()), "precision": precision,
            "recall": recall, "F1": f1}


def paired_bootstrap(labels, a, b, groups, n=1000, seed=0):
    # AUC(a) - AUC(b) on the same records, resampling whole prompts (outputs of one prompt
    # are not independent). returns diff, 95% CI, two-sided p
    rng = np.random.default_rng(seed)
    uniq = np.unique(groups)
    rows_of = {g: np.where(groups == g)[0] for g in uniq}
    diffs = []
    for _ in range(n):
        idx = np.concatenate([rows_of[g] for g in rng.choice(uniq, len(uniq))])
        if len(set(labels[idx].tolist())) == 2:
            diffs.append(auc(labels[idx], a[idx]) - auc(labels[idx], b[idx]))
    diffs = np.array(diffs)
    p = 2 * min((diffs <= 0).mean(), (diffs >= 0).mean())
    return auc(labels, a) - auc(labels, b), np.percentile(diffs, 2.5), np.percentile(diffs, 97.5), min(p, 1.0)


def main_table(domains):
    # AUC with CI and TPR at several FPR levels, seen and unseen keys
    rows = []
    for domain in domains:
        z = load_npz(domain)
        if z is None:
            continue
        y, split = z["main/labels"], z["main/split"]
        val_neg = (split == "val") & (y == 0)
        for d in detectors_in(z):
            s = z[f"main/{d}"]
            for part, name in (("test", "seen keys"), ("test_heldout", "unseen keys")):
                m = split == part
                lo, hi = auc_ci(y[m], s[m])
                row = {"domain": domain, "test set": name, "detector": NAMES[d],
                       "AUC": auc(y[m], s[m]), "AUC 95% CI": f"{lo:.3f}-{hi:.3f}"}
                for level in FPR_LEVELS:
                    tpr, fpr = tpr_fpr_at(y[m], s[m], s[val_neg], level)
                    row[f"TPR @ {level:.1%} FPR"] = tpr
                    if level == 0.01:
                        row["actual FPR (target 1%)"] = fpr
                rows.append(row)
    if rows:
        write(pd.DataFrame(rows), "main_metrics",
              "AUC and TPR at fixed FPR (thresholds picked on validation)")


def threshold_table(domains):
    # classification metrics once a detector is used as a yes/no test at 1% FPR.
    # test sets are balanced (every watermarked output has its twin), so accuracy is meaningful
    rows = []
    for domain in domains:
        z = load_npz(domain)
        if z is None:
            continue
        y, split = z["main/labels"], z["main/split"]
        val_neg = (split == "val") & (y == 0)
        for d in detectors_in(z):
            if d == "length_only":
                continue
            s = z[f"main/{d}"]
            for part, name in (("test", "seen keys"), ("test_heldout", "unseen keys")):
                m = split == part
                rows.append({"domain": domain, "test set": name, "detector": NAMES[d],
                             **threshold_metrics(y[m], s[m], s[val_neg])})
    if rows:
        write(pd.DataFrame(rows), "threshold_metrics",
              "Accuracy, precision, recall and F1 at the 1% FPR threshold (picked on validation)")


def significance_table(domains):
    rows = []
    for domain in domains:
        z = load_npz(domain)
        if z is None or "main/prompt" not in z:
            continue
        y, split, prompt = z["main/labels"], z["main/split"], z["main/prompt"]
        for a, b in (("scorer_transformer", "entropy_weighted"), ("scorer_transformer", "sweet"),
                     ("scorer_transformer", "kgw"), ("entropy_weighted", "kgw")):
            if f"main/{a}" not in z or f"main/{b}" not in z:
                continue
            for part, name in (("test", "seen keys"), ("test_heldout", "unseen keys")):
                m = split == part
                diff, lo, hi, p = paired_bootstrap(y[m], z[f"main/{a}"][m], z[f"main/{b}"][m], prompt[m])
                rows.append({"domain": domain, "test set": name, "comparison": f"{NAMES[a]} vs {NAMES[b]}",
                             "AUC difference": diff, "95% CI": f"{lo:+.3f} to {hi:+.3f}", "p": p})
    if rows:
        write(pd.DataFrame(rows), "significance",
              "Paired bootstrap of AUC differences (1000 resamples of prompts)")


def strength_table(domains):
    rows = []
    for domain in domains:
        ev = read_json(f"eval_{domain}.json")
        if not ev:
            continue
        for setting, cell in ev["by_delta"].items():
            if not cell:
                continue
            gamma, delta = setting[1:].split("_d")
            for d in NAMES:
                if d in cell:
                    rows.append({"domain": domain, "gamma": float(gamma), "delta": float(delta),
                                 "detector": NAMES[d], "AUC": cell[d]["auc"], "TPR @ 1% FPR": cell[d]["tpr_at_1fpr"]})
    if rows:
        write(pd.DataFrame(rows), "by_strength", "AUC and TPR by watermark strength (test set, seen keys)")


def length_table(domains):
    rows = []
    for domain in domains:
        ev = read_json(f"eval_{domain}.json")
        if not ev:
            continue
        for bucket, cell in ev["by_length"].items():
            if not cell:
                continue
            for d in NAMES:
                if d in cell:
                    c = cell[d]
                    ci = c.get("auc_ci")
                    rows.append({"domain": domain, "tokens": bucket, "n": c["n"], "detector": NAMES[d],
                                 "AUC": c["auc"], "AUC 95% CI": f"{ci[0]:.3f}-{ci[1]:.3f}" if ci else "",
                                 "TPR @ 1% FPR": c["tpr_at_1fpr"]})
    if rows:
        write(pd.DataFrame(rows), "by_length", "AUC and TPR by output length (test set, seen keys)")


def human_table(domains):
    rows = []
    before = read_json("human_fpr_code_before_fence.json")
    for domain in domains:
        ev = read_json(f"eval_{domain}.json")
        if not ev or "human_fpr" not in ev:
            continue
        for d in NAMES:
            if d not in ev["human_fpr"]:
                continue
            h = ev["human_fpr"][d]
            row = {"domain": domain, "detector": NAMES[d], "n human": h["n_human"],
                   "FPR on human text": h["human_fpr"], "FPR on model unwatermarked": h["model_unwm_test_fpr"]}
            if before and domain == "code" and d in before["human_fpr"]:
                row["human FPR before fence fix"] = before["human_fpr"][d]["human_fpr"]
            rows.append(row)
    if rows:
        write(pd.DataFrame(rows), "human_fpr", "False positives on human-written text (1% FPR threshold)")


def attack_table(domains):
    rows = []
    for domain in domains:
        ev = read_json(f"eval_{domain}.json")
        if not ev:
            continue
        for name, a in ev.get("attacks", {}).items():
            attack = name.removeprefix("attack_").removesuffix(f"_{domain}")
            for d in NAMES:
                if d not in a:
                    continue
                c, t = a[d]["clean"], a[d]["attacked"]
                rows.append({"domain": domain, "attack": attack, "n": a["n_records"], "detector": NAMES[d],
                             "AUC clean": c["auc"], "AUC attacked": t["auc"],
                             "TPR clean": c["tpr_at_1fpr"], "TPR attacked": t["tpr_at_1fpr"],
                             "FPR clean": c["fpr"], "FPR attacked": t["fpr"]})
    if rows:
        write(pd.DataFrame(rows), "attacks", "Attacks: before vs after, same records, 1% FPR threshold from validation")


def cross_table(domains):
    rows = []
    for domain in domains:
        ev = read_json(f"eval_{domain}.json")
        if not ev:
            continue
        own = ev["key_generalization"].get("scorer_transformer", {}).get("seen")
        if own:
            rows.append({"test domain": domain, "scorer trained on": domain, "AUC": own["auc"],
                         "TPR @ 1% FPR": own["tpr_at_1fpr"]})
        for k, c in ev.get("cross_domain", {}).items():
            rows.append({"test domain": domain, "scorer trained on": k.removeprefix("trained_on_"),
                         "AUC": c["auc"], "TPR @ 1% FPR": c["tpr_at_1fpr"]})
    if rows:
        write(pd.DataFrame(rows), "cross_domain", "Scorer trained on one domain, tested on another (seen keys)")


def ablation_table(domains):
    rows = []
    for domain in domains:
        ab = read_json(f"ablations_{domain}.json")
        if not ab:
            continue
        for r in ab["ablation"]:
            rows.append({"domain": domain, "variant": r["variant"], "arch": r["arch"],
                         "features": ", ".join(r["columns"]), "params": r["n_params"], "val AUC": r["val_auc"]})
        for r in ab["search"]:
            c = r["model_cfg"]
            rows.append({"domain": domain, "variant": f"size d={c['d_model']} L={c['n_layers']}", "arch": "transformer",
                         "features": "all", "params": r["n_params"], "val AUC": r["val_auc"]})
    if rows:
        write(pd.DataFrame(rows), "ablations", "Scorer ablations and size search (validation AUC)")


def correctness_table():
    path = RESULTS / "correctness_summary.csv"
    if not path.exists():
        return
    df = pd.read_csv(path)
    df = df[["domain", "gamma", "delta", "n_prompts", "rate", "ci_low", "ci_high"]].rename(
        columns={"rate": "pass@1 / validity", "ci_low": "95% CI low", "ci_high": "95% CI high"})
    write(df, "correctness", "Watermark cost: code pass@1 and JSON schema validity (delta 0 = no watermark)")


def read_json(name):
    path = RESULTS / name
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--domains", nargs="+", default=["code", "json", "prose"])
    args = ap.parse_args()
    main_table(args.domains)
    threshold_table(args.domains)
    significance_table(args.domains)
    strength_table(args.domains)
    length_table(args.domains)
    human_table(args.domains)
    attack_table(args.domains)
    cross_table(args.domains)
    ablation_table(args.domains)
    correctness_table()
