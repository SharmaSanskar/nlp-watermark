import torch

from src.model import TokenScorer


def make(use_attention=True, use_token_type=True):
    torch.manual_seed(0)
    return TokenScorer(n_continuous=5, use_token_type=use_token_type, use_attention=use_attention).eval()


def batch(B=3, T=20, lengths=(20, 7, 1)):
    x = torch.randn(B, T, 6)
    x[..., -1] = torch.randint(0, 6, (B, T)).float()
    mask = torch.zeros(B, T, dtype=torch.bool)
    for b, n in enumerate(lengths):
        mask[b, :n] = True
    return x, mask


def test_parameter_count_about_300k():
    n = sum(p.numel() for p in make().parameters())
    assert 200_000 < n < 450_000, n


def test_output_shapes():
    for model in (make(), make(use_attention=False), make(use_token_type=False)):
        x, mask = batch()
        logits, scores = model(x, mask)
        assert logits.shape == (3,) and scores.shape == (3, 20)


def test_padding_does_not_change_predictions():
    for model in (make(), make(use_attention=False)):
        x, mask = batch()
        with torch.no_grad():
            ref, _ = model(x, mask)
            x2 = x.clone()
            x2[~mask] = 123.0  # garbage in padded positions
            x2[..., -1][~mask] = 5.0
            alt, _ = model(x2, mask)
            x3 = torch.cat([x, torch.zeros(3, 15, 6)], dim=1)  # more padding
            m3 = torch.cat([mask, torch.zeros(3, 15, dtype=torch.bool)], dim=1)
            longer, _ = model(x3, m3)
        assert torch.allclose(ref, alt, atol=1e-5)
        assert torch.allclose(ref, longer, atol=1e-5)


def test_logits_are_mean_of_token_scores():
    model = make()
    x, mask = batch()
    with torch.no_grad():
        logits, scores = model(x, mask)
    expected = torch.stack([scores[b][mask[b]].mean() for b in range(3)])
    assert torch.allclose(logits, expected, atol=1e-5)
