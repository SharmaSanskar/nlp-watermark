"""Approach 1: fine-tune CodeBERT / DeBERTa on the completion text only (no key)."""
import json
import random

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

from src.generate import pick_device
from src.metrics import auc, tpr_at_fpr
from src.splits import make_splits
from src.utils import CHECKPOINTS, load_generated


def train_step(batch, model, optimizer, scheduler, max_grad_norm=1.0):
    loss = model(**batch).loss
    loss.backward()

    torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
    optimizer.step()
    if scheduler is not None:
        scheduler.step()
    optimizer.zero_grad()

    return float(loss.item())


@torch.no_grad()
def predict(model, tokenizer, texts, max_length, batch_size=64):
    """P(watermarked) for each text."""
    model.eval()
    probs = []
    for i in range(0, len(texts), batch_size):
        enc = tokenizer(texts[i:i + batch_size], truncation=True, max_length=max_length,
                        padding=True, return_tensors="pt").to(model.device)
        probs.append(torch.softmax(model(**enc).logits.float(), -1)[:, 1].cpu())
    return torch.cat(probs).numpy() if probs else np.zeros(0)


def load_records(domain, sanity):
    """Generated records for a domain, which can be pooled like "code+json".

    Sanity run: only unwatermarked records, labelled by delta <= 1. Should get AUC ~0.5.
    """
    records = [r for d in domain.split("+") for r in load_generated(d)]
    for r in records:
        r["label"] = int(r["watermarked"])
    if sanity:
        records = [{**r, "label": int(r["delta"] <= 1.0)} for r in records if not r["watermarked"]]
    return records


def train(domain, cfg, split_cfg, sanity=False):
    """Fine-tune on one domain and keep the checkpoint with the best val AUC."""
    random.seed(cfg["seed"])
    torch.manual_seed(cfg["seed"])
    run_name = domain + ("_sanity" if sanity else "")
    out_dir = CHECKPOINTS / f"encoder_{run_name}"
    device = pick_device()

    records = load_records(domain, sanity)
    splits = make_splits(records, **split_cfg)
    train_idx = splits["train"]
    if cfg["max_train_examples"]:
        train_idx = random.sample(train_idx, min(cfg["max_train_examples"], len(train_idx)))
    val = [records[i] for i in splits["val"]]
    print(f"{run_name}: train {len(train_idx)}, val {len(val)}")

    name = cfg["models"][domain]
    tokenizer = AutoTokenizer.from_pretrained(name)
    # transformers 5 loads weights in the checkpoint's dtype; deberta-v3-base ships as float16,
    # and AdamW on fp16 weights turns them all to NaN after one step. train in float32.
    model = AutoModelForSequenceClassification.from_pretrained(
        name, num_labels=2, use_kernels=False, dtype=torch.float32).to(device)
    if device.type == "mps":
        # a 16 x 512 batch needs ~12 GB without this, over the GPU limit on an 18 GB Mac.
        # recomputes activations in the backward pass: same training, ~25% slower, ~4 GB
        model.gradient_checkpointing_enable()

    def collate(batch):
        enc = tokenizer([r["completion_text"] for r in batch], truncation=True,
                        max_length=cfg["max_length"], padding=True, return_tensors="pt")
        enc["labels"] = torch.tensor([r["label"] for r in batch])
        return enc

    loader = DataLoader([records[i] for i in train_idx], batch_size=cfg["batch_size"],
                        shuffle=True, collate_fn=collate)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg["lr"])
    total = len(loader) * cfg["epochs"]
    scheduler = get_linear_schedule_with_warmup(optimizer, int(cfg["warmup_frac"] * total), total)

    history, best_auc, bad_epochs = [], -1.0, 0
    for epoch in range(cfg["epochs"]):
        model.train()
        losses = [train_step({k: v.to(device) for k, v in b.items()}, model, optimizer, scheduler)
                  for b in tqdm(loader, desc=f"epoch {epoch}")]
        scores = predict(model, tokenizer, [r["completion_text"] for r in val], cfg["max_length"])
        y = np.array([r["label"] for r in val])
        row = {"epoch": epoch, "train_loss": float(np.mean(losses)),
               "val_auc": auc(y, scores), "val_tpr_at_1fpr": tpr_at_fpr(y, scores, 0.01)}
        history.append(row)
        print(row)
        # always save epoch 0 since val AUC can be nan on tiny runs
        if epoch == 0 or row["val_auc"] > best_auc:
            best_auc, bad_epochs = row["val_auc"], 0
            model.save_pretrained(out_dir)
            tokenizer.save_pretrained(out_dir)
        else:
            bad_epochs += 1
            if bad_epochs > cfg["patience"]:
                break
    (out_dir / "train_info.json").write_text(json.dumps(
        {"domain": domain, "sanity": sanity, "config": cfg, "splits": split_cfg, "history": history}, indent=2))
    return {"run": run_name, "best_val_auc": best_auc, "history": history}
