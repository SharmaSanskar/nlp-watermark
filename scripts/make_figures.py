"""plots from the results/ files, skips anything that's missing
  python scripts/make_figures.py --domains code json prose
"""
import argparse
import json
import sys
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, roc_curve

matplotlib.use("Agg")  # no display on the cluster
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.utils import RESULTS

FIG = RESULTS / "figures"


def save(fig, name):
    """Save to results/figures/{name}.png and close the figure."""
    fig.tight_layout()
    fig.savefig(FIG / f"{name}.png", dpi=150)
    plt.close(fig)
    print("wrote", f"results/figures/{name}.png")


def grouped_bars(ax, groups: dict, series: list):
    """Side-by-side bars, groups = {label: {series: value}}."""
    width = 0.8 / len(series)
    for k, name in enumerate(series):
        ax.bar(np.arange(len(groups)) + k * width, [g.get(name, np.nan) for g in groups.values()],
               width, label=name)
    ax.set_xticks(np.arange(len(groups)) + 0.4 - width / 2, list(groups), rotation=20, ha="right")
    ax.legend()


def figures(domain):
    """Figures built from eval_{domain}.json, the correctness summary and the ablations json."""
    ev_path = RESULTS / f"eval_{domain}.json"
    ev = json.loads(ev_path.read_text(encoding="utf-8")) if ev_path.exists() else None
    corr = RESULTS / "correctness_summary.csv"

    # watermark tax: correctness vs delta with KGW AUC on a second axis
    if corr.exists() and domain in ("code", "json"):
        df = pd.read_csv(corr)
        df = df[df.domain == domain]
        fig, ax = plt.subplots(figsize=(6, 4))
        ax2 = ax.twinx()
        for gamma, g in df.groupby("gamma"):
            g = g.sort_values("delta")
            ax.plot(g.delta, g.rate, "o-", label=f"correctness γ={gamma}")
            if ev:
                cells = [ev["by_delta"].get(f"g{gamma}_d{d}") if d > 0 else None for d in g.delta]
                aucs = [c["kgw"]["auc"] if c else (0.5 if d == 0 else np.nan) for c, d in zip(cells, g.delta)]
                ax2.plot(g.delta, aucs, "s--", label=f"KGW AUC γ={gamma}")
        ax.set(xlabel="δ", ylabel="pass@1" if domain == "code" else "schema validity", ylim=(0, 1))
        ax2.set(ylabel="detection AUC", ylim=(0.4, 1.01))
        fig.legend(loc="lower right", bbox_to_anchor=(0.85, 0.2))
        ax.set_title(f"Watermark tax ({domain})")
        save(fig, f"watermark_tax_{domain}")

    if ev:
        # auc per length bucket, one line per detector
        fig, ax = plt.subplots(figsize=(6, 4))
        buckets = list(ev["by_length"])
        for d in ev["detectors"]:
            ax.plot(buckets, [ev["by_length"][b][d]["auc"] if ev["by_length"][b] else np.nan for b in buckets],
                    "o-", label=d)
        ax.set(xlabel="scored tokens", ylabel="AUC", title=f"AUC by output length ({domain})")
        ax.legend()
        save(fig, f"auc_by_length_{domain}")

        fig, ax = plt.subplots(figsize=(7, 4))
        grouped_bars(ax, {d: {k: v["auc"] for k, v in ev["key_generalization"][d].items()}
                          for d in ev["detectors"]}, ["seen", "heldout"])
        ax.set(ylabel="AUC", ylim=(0.4, 1.01), title=f"Key generalization ({domain})")
        save(fig, f"key_generalization_{domain}")

        if ev["attacks"]:
            fig, axes = plt.subplots(1, len(ev["attacks"]), figsize=(5 * len(ev["attacks"]), 4), squeeze=False)
            for ax, (name, a) in zip(axes[0], ev["attacks"].items()):
                grouped_bars(ax, {d: {k: a[d][k]["auc"] for k in ("clean", "attacked")}
                                  for d in ev["detectors"] if d in a}, ["clean", "attacked"])
                ax.set(ylabel="AUC", ylim=(0.4, 1.01),
                       title=f"{name} (semantics kept {a['semantics_preserved']:.0%})")
            save(fig, f"attacks_{domain}")

        # best detector in each (strength, length) cell
        grid = ev["by_delta_length"]
        rows = sorted({k for cells in grid.values() for k in cells})
        cols = list(grid)
        fig, ax = plt.subplots(figsize=(1.8 * len(cols) + 2, 0.6 * len(rows) + 1.5))
        best_auc = np.array([[grid[c][r]["auc_best"] if grid[c].get(r) else np.nan for c in cols] for r in rows])
        ax.imshow(best_auc, vmin=0.5, vmax=1.0, cmap="viridis", aspect="auto")
        for i, r in enumerate(rows):
            for j, c in enumerate(cols):
                cell = grid[c].get(r)
                if cell:
                    ax.text(j, i, f"{cell['best']}\n{cell['auc_best']:.2f}", ha="center", va="center", fontsize=7,
                            color="white" if cell["auc_best"] < 0.8 else "black")
        ax.set_xticks(range(len(cols)), cols)
        ax.set_yticks(range(len(rows)), rows)
        ax.set(xlabel="scored tokens", ylabel="γ, δ", title=f"Best detector by strength and length ({domain})")
        save(fig, f"winner_grid_{domain}")

        if "learned_vs_fixed_weighting" in ev:
            lv = ev["learned_vs_fixed_weighting"]
            x = [b["entropy_mean"] for b in lv["bins"]]
            # both curves scaled to max 1, only the shape is compared
            norm = lambda v: np.array(v) / (np.abs(v).max() or 1)
            fig, ax = plt.subplots(figsize=(6, 4))
            ax.plot(x, norm([b["learned_weight"] for b in lv["bins"]]), "o-", label="learned (transformer)")
            ax.plot(x, norm([b["fixed_weight"] for b in lv["bins"]]), "s--", label=f"fixed: entropy^{lv['alpha']}")
            ax.set_xscale("symlog", linthresh=0.01)  # most code/json entropies are near 0
            ax.set(xlabel="token entropy (nats)", ylabel="weight of green evidence (normalized)",
                   title=f"Learned vs hand-set weighting ({domain}), Spearman {lv['spearman']:.2f}"
                   if lv["spearman"] is not None else f"Learned vs hand-set weighting ({domain})")
            ax.legend()
            save(fig, f"learned_vs_fixed_{domain}")

        if "token_types" in ev:
            tt = ev["token_types"]
            fig, ax = plt.subplots(figsize=(6, 4))
            ax.bar(list(tt), [v["mean_abs_score"] for v in tt.values()])
            ax.set(ylabel="mean |per-token score|", title=f"Token-type attribution ({domain})")
            save(fig, f"token_types_{domain}")

    abl_path = RESULTS / f"ablations_{domain}.json"
    if abl_path.exists():
        rows = json.loads(abl_path.read_text(encoding="utf-8"))["ablation"]
        groups = {}
        for r in rows:
            groups.setdefault(r["variant"], {})[r["arch"]] = r["val_auc"]
        fig, ax = plt.subplots(figsize=(7, 4))
        grouped_bars(ax, groups, ["transformer", "mlp"])
        ax.set(ylabel="validation AUC", ylim=(0.4, 1.01), title=f"Feature ablation ({domain})")
        save(fig, f"ablation_{domain}")


# detectors shown in the score-based figures
MAIN = ["kgw", "sweet", "entropy_weighted", "scorer_transformer", "encoder"]
# names used in the report
LABELS = {"kgw": "KGW", "sweet": "SWEET", "entropy_weighted": "Entropy-weighted z",
          "scorer_transformer": "Feature Scorer", "encoder": "Text Classifier"}


def score_figures(domain):
    """Figures that need the per-record scores from evaluate.py (results/scores_{domain}.npz)."""
    path = RESULTS / f"scores_{domain}.npz"
    if not path.exists():
        return
    z = np.load(path)
    y, split = z["main/labels"], z["main/split"]
    dets = [d for d in MAIN if f"main/{d}" in z.files]
    m = split == "test_heldout"

    # roc with log x axis, so the low false alarm part is readable
    fig, ax = plt.subplots(figsize=(6, 4.5))
    for d in dets:
        fpr, tpr, _ = roc_curve(y[m], z[f"main/{d}"][m])
        ax.plot(fpr, tpr, label=f"{LABELS[d]} (AUC {roc_auc_score(y[m], z[f'main/{d}'][m]):.2f})")
    ax.plot([1e-3, 1], [1e-3, 1], "k:", lw=0.8)
    ax.axvline(0.01, color="gray", lw=0.8, ls="--")
    ax.set_xscale("log")
    ax.set(xlim=(1e-3, 1), ylim=(0, 1.01), xlabel="false positive rate (log)", ylabel="true positive rate",
           title=f"ROC, unseen keys ({domain})")
    ax.legend(fontsize=8)
    save(fig, f"roc_{domain}")

    # tpr at a few fpr levels, thresholds from validation negatives
    neg_val = (split == "val") & (y == 0)
    groups = {}
    for d in dets:
        s = z[f"main/{d}"]
        groups[LABELS[d]] = {f"{lvl:.1%} FPR": float((s[m & (y == 1)] > np.quantile(s[neg_val], 1 - lvl)).mean())
                     for lvl in (0.001, 0.01, 0.05)}
    fig, ax = plt.subplots(figsize=(7, 4))
    grouped_bars(ax, groups, list(next(iter(groups.values()))))
    ax.set(ylabel="true positive rate", ylim=(0, 1.01), title=f"Detection at fixed false positive rates ({domain})")
    save(fig, f"tpr_at_fpr_{domain}")

    # auc per delta (main gamma only)
    t = split == "test"
    deltas = sorted(set(z["main/delta"][t & (y == 1)].tolist()))
    fig, ax = plt.subplots(figsize=(6, 4))
    for d in dets:
        s = z[f"main/{d}"]
        aucs = []
        for dl in deltas:
            # each watermarked output vs its twins at the same setting
            k = t & (z["main/gamma"] == 0.25) & (z["main/delta"] == dl)
            aucs.append(roc_auc_score(y[k], s[k]) if len(set(y[k].tolist())) == 2 else np.nan)
        ax.plot(deltas, aucs, "o-", label=LABELS[d])
    ax.set(xlabel="δ (γ = 0.25)", ylabel="AUC", ylim=(0.45, 1.01), title=f"AUC by watermark strength ({domain})")
    ax.legend(fontsize=8)
    save(fig, f"auc_by_delta_{domain}")


def auc_bars(domains):
    """AUC on unseen keys for the main detectors, one group of bars per domain."""
    groups = {}
    for domain in domains:
        path = RESULTS / f"scores_{domain}.npz"
        if not path.exists():
            continue
        z = np.load(path)
        y, m = z["main/labels"], z["main/split"] == "test_heldout"
        groups[domain] = {LABELS[d]: roc_auc_score(y[m], z[f"main/{d}"][m]) for d in MAIN if f"main/{d}" in z.files}
    if not groups:
        return
    fig, ax = plt.subplots(figsize=(7, 3.8))
    grouped_bars(ax, groups, [LABELS[d] for d in MAIN])
    ax.set_xticks(ax.get_xticks(), list(groups), rotation=0, ha="center")
    ax.axhline(0.5, color="gray", lw=0.8, ls=":")
    ax.set(ylabel="AUC (unseen keys)", ylim=(0.4, 1.0), title="AUC per detector (0.5 = coin flip)")
    ax.legend(fontsize=8, ncol=3, loc="upper left")
    save(fig, "auc_bars")


ap = argparse.ArgumentParser()
ap.add_argument("--domains", nargs="+", default=["code", "json"])
args = ap.parse_args()
FIG.mkdir(parents=True, exist_ok=True)
for domain in args.domains:
    figures(domain)
    score_figures(domain)
auc_bars(args.domains)
