"""Approach 2: train the TokenScorer (or the MLP version) on a subset of the features."""
import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from src.features import FEATURE_NAMES, TYPE_COL, Scaler
from src.generate import pick_device
from src.metrics import auc
from src.model import TokenScorer
from src.splits import make_splits


def train_step(batch, model, optimizer, max_grad_norm=1.0):
    features, mask, labels = batch

    logits, _ = model(features, mask)
    loss = torch.nn.functional.binary_cross_entropy_with_logits(logits, labels.float())
    loss.backward()

    torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
    optimizer.step()
    optimizer.zero_grad()

    return float(loss.item())


def model_inputs(features, mask, scaler, columns):
    """Normalize, pick the columns, and put token_type last (model ignores it if not used)."""
    x = scaler.transform(features, mask)
    cont = [FEATURE_NAMES.index(c) for c in columns if c != "token_type"]
    return torch.cat([x[..., cont], features[..., TYPE_COL:TYPE_COL + 1]], dim=-1)


def build_model(columns, arch, model_cfg):
    """TokenScorer sized for the chosen feature columns."""
    return TokenScorer(n_continuous=len([c for c in columns if c != "token_type"]),
                       use_token_type="token_type" in columns,
                       use_attention=arch == "transformer", **model_cfg)


@torch.no_grad()
def predict(model, x, mask, batch_size=256):
    """Returns (P(watermarked) [N], per-token scores [N, T])."""
    model.eval()
    device = next(model.parameters()).device
    probs, token_scores = [], []
    for i in range(0, len(x), batch_size):
        logits, scores = model(x[i:i + batch_size].to(device), mask[i:i + batch_size].to(device))
        probs.append(torch.sigmoid(logits).cpu())
        token_scores.append(scores.cpu())
    return torch.cat(probs).numpy(), torch.cat(token_scores)


def train(data, split_cfg, cfg, columns, arch, model_cfg, out_path=None):
    """Train one scorer config with early stopping on val AUC.

    data is a loaded feature file. The scaler is fit on train only and saved in the checkpoint.
    """
    torch.manual_seed(cfg["seed"])
    device = pick_device()
    splits = make_splits(data["meta"], **split_cfg)
    feats, mask, labels = data["features"], data["mask"], data["labels"].float()
    tr, va = splits["train"], splits["val"]

    scaler = Scaler.fit(feats[tr], mask[tr])
    x = model_inputs(feats, mask, scaler, columns)
    loader = DataLoader(TensorDataset(x[tr], mask[tr], labels[tr]), batch_size=cfg["batch_size"], shuffle=True)

    model = build_model(columns, arch, model_cfg).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg["lr"])
    history, best, bad_epochs = [], None, 0
    for epoch in range(cfg["epochs"]):
        model.train()
        losses = [train_step([t.to(device) for t in b], model, optimizer) for b in loader]
        probs, _ = predict(model, x[va], mask[va])
        row = {"epoch": epoch, "train_loss": float(np.mean(losses)), "val_auc": auc(labels[va].numpy(), probs)}
        history.append(row)
        if best is None or row["val_auc"] > best["val_auc"]:
            best, bad_epochs = row, 0
            checkpoint = {"state_dict": {k: v.cpu() for k, v in model.state_dict().items()},
                          "columns": columns, "arch": arch, "model_cfg": model_cfg,
                          "scaler": scaler.state(), "split_cfg": split_cfg}
        else:
            bad_epochs += 1
            if bad_epochs > cfg["patience"]:
                break
    if out_path is not None:
        torch.save({**checkpoint, "history": history}, out_path)
    n_params = sum(p.numel() for p in model.parameters())
    return {"columns": columns, "arch": arch, "model_cfg": model_cfg, "n_params": n_params,
            "best_epoch": best["epoch"], "val_auc": best["val_auc"], "history": history}


def load_scorer(path):
    """Load a saved scorer as (model, scaler, columns)."""
    ckpt = torch.load(path, weights_only=False)
    model = build_model(ckpt["columns"], ckpt["arch"], ckpt["model_cfg"])
    model.load_state_dict(ckpt["state_dict"])
    return model.to(pick_device()), Scaler(**ckpt["scaler"]), ckpt["columns"]
