import math

import numpy as np
import torch

from src.detectors import ENTROPY, GREEN, entropy_weighted_scores, sweet_scores
from src.features import FEATURE_NAMES


def fake_data(N=400, T=100, gamma=0.5, p_green_high=None, seed=0):
    """Random entropies in [0, 3]; green flags Bernoulli(gamma), or with probability p_green_high
    on high-entropy tokens (a watermark that only shows where the model had a choice)."""
    g = torch.Generator().manual_seed(seed)
    x = torch.zeros(N, T, len(FEATURE_NAMES))
    x[..., ENTROPY] = torch.rand(N, T, generator=g) * 3
    p = torch.full((N, T), gamma)
    if p_green_high is not None:
        p[x[..., ENTROPY] > 1.5] = p_green_high
    x[..., GREEN] = (torch.rand(N, T, generator=g) < p).float()
    lengths = torch.randint(10, T + 1, (N,), generator=g)
    mask = torch.arange(T).unsqueeze(0) < lengths.unsqueeze(1)
    return {"features": x, "mask": mask, "labels": torch.zeros(N, dtype=torch.long),
            "meta": [{"gamma": gamma}] * N}


def plain_z(data):
    x, m = data["features"], data["mask"]
    T = m.sum(1).float()
    G = (x[..., GREEN] * m).sum(1)
    return ((G - 0.5 * T) / torch.sqrt(T * 0.25)).numpy()


def test_sweet_with_threshold_below_all_entropies_is_kgw():
    d = fake_data()
    assert np.allclose(sweet_scores(d, -1.0), plain_z(d), atol=1e-5)


def test_entropy_weighted_alpha_zero_is_kgw():
    d = fake_data()
    assert np.allclose(entropy_weighted_scores(d, 0.0), plain_z(d), atol=1e-5)


def test_entropy_weighted_null_is_standard_normal():
    for alpha in (0.5, 1.0, 2.0, 4.0):
        z = entropy_weighted_scores(fake_data(N=2000), alpha)
        assert abs(z.mean()) < 0.1 and 0.9 < z.std() < 1.1, (alpha, z.mean(), z.std())


def test_weighting_helps_when_signal_is_in_high_entropy_tokens():
    d = fake_data(p_green_high=0.65)
    assert entropy_weighted_scores(d, 2.0).mean() > plain_z(d).mean()


def test_empty_sequence_scores_zero():
    d = fake_data(N=3)
    d["mask"][1] = False
    assert sweet_scores(d, 0.0)[1] == 0 and entropy_weighted_scores(d, 1.0)[1] == 0
    assert all(math.isfinite(v) for v in entropy_weighted_scores(d, 1.0))
