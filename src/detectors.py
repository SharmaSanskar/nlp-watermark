"""Baseline and learned detectors. Each maps records (or their feature file) to one score per record."""
import numpy as np
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from src.features import FEATURE_NAMES
from src.generate import pick_device
from src.metrics import auc
from src.train_encoder import predict as encoder_predict
from src.train_scorer import load_scorer, model_inputs
from src.train_scorer import predict as scorer_predict
from src.watermark import WatermarkConfig, detect_ids

ENTROPY, GREEN = FEATURE_NAMES.index("entropy"), FEATURE_NAMES.index("green")


def kgw_scores(records):
    """Plain KGW z-score per record, using that record's key and gamma."""
    return np.array([detect_ids(r["completion_token_ids"],
                                WatermarkConfig(key=r["key"], gamma=r["gamma"], vocab_size=r["vocab_size"]),
                                r["context_token_id"])["z"] for r in records])


def sweet_scores(data, threshold):
    """SWEET (Lee et al. 2024): same z-score but only over tokens with entropy > threshold."""
    x, mask = data["features"], data["mask"]
    gamma = torch.tensor([m["gamma"] for m in data["meta"]])
    keep = mask & (x[..., ENTROPY] > threshold)
    T = keep.sum(1).float()
    G = (x[..., GREEN] * keep).sum(1)
    z = (G - gamma * T) / torch.sqrt(T * gamma * (1 - gamma)).clamp_min(1e-9)
    return torch.where(T > 0, z, torch.zeros_like(z)).numpy()


def tune_sweet_threshold(data, idx, grid=np.linspace(0.0, 3.0, 16)):
    """Entropy threshold from grid with the best AUC on idx (pass val indices)."""
    y = data["labels"].numpy()[idx]
    return float(max(grid, key=lambda t: auc(y, sweet_scores(data, t)[idx])))


def entropy_weights(entropy, alpha):
    return entropy.clamp_min(0) ** alpha


def entropy_weighted_scores(data, alpha):
    """KGW z-score with each token weighted by entropy^alpha."""
    # z_w = sum w (g - gamma) / sqrt(gamma (1 - gamma) sum w^2), with w = entropy^alpha.
    # still N(0,1) with no watermark, and alpha = 0 is plain KGW
    x, mask = data["features"], data["mask"]
    gamma = torch.tensor([m["gamma"] for m in data["meta"]]).unsqueeze(1)
    w = entropy_weights(x[..., ENTROPY], alpha) * mask
    num = (w * (x[..., GREEN] - gamma)).sum(1)
    den = torch.sqrt(gamma.squeeze(1) * (1 - gamma.squeeze(1)) * (w ** 2).sum(1))
    return torch.where(den > 0, num / den.clamp_min(1e-9), torch.zeros_like(num)).numpy()


def tune_entropy_alpha(data, idx, grid=(0.5, 1.0, 2.0, 4.0)):
    """alpha from grid with the best AUC on idx (pass val indices)."""
    y = data["labels"].numpy()[idx]
    return float(max(grid, key=lambda a: auc(y, entropy_weighted_scores(data, a)[idx])))


def encoder_scores(checkpoint_dir, records, max_length=512):
    """P(watermarked) per record from a fine-tuned encoder checkpoint (Approach 1)."""
    tok = AutoTokenizer.from_pretrained(checkpoint_dir)
    model = AutoModelForSequenceClassification.from_pretrained(checkpoint_dir, use_kernels=False).to(pick_device())
    return encoder_predict(model, tok, [r["completion_text"] for r in records], max_length)


def scorer_scores(checkpoint_path, data):
    """P(watermarked) per record from a saved TokenScorer checkpoint (Approach 2)."""
    model, scaler, columns = load_scorer(checkpoint_path)
    return scorer_predict(model, model_inputs(data["features"], data["mask"], scaler, columns), data["mask"])
