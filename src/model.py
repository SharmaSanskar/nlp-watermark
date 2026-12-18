"""Approach 2 model: scores each token from its features, then averages."""
import torch
from torch import nn


class TokenScorer(nn.Module):
    """Approach 2. Small transformer over per-token features -> score per token -> masked mean.
    use_attention=False swaps the transformer for a per-token MLP (ablation)."""

    def __init__(self, n_continuous, use_token_type=True, use_attention=True,
                 d_model=128, n_layers=2, n_heads=4, ff_dim=256,
                 dropout=0.1, type_dim=16, n_types=6, max_len=512):
        super().__init__()
        self.use_token_type = use_token_type
        self.use_attention = use_attention
        self.type_emb = nn.Embedding(n_types, type_dim) if use_token_type else None
        self.in_proj = nn.Linear(n_continuous + (type_dim if use_token_type else 0), d_model)
        self.pos_emb = nn.Embedding(max_len, d_model)
        if use_attention:
            layer = nn.TransformerEncoderLayer(d_model, n_heads, ff_dim, dropout, batch_first=True)
            self.encoder = nn.TransformerEncoder(layer, n_layers, enable_nested_tensor=False)
        else:
            blocks = []
            for _ in range(n_layers):
                blocks += [nn.Linear(d_model, ff_dim), nn.ReLU(), nn.Dropout(dropout), nn.Linear(ff_dim, d_model)]
            self.encoder = nn.Sequential(*blocks)
        self.head = nn.Linear(d_model, 1)

    def forward(self, features: torch.Tensor, mask: torch.Tensor):
        # features: [B, T, n_continuous + 1], last column is the token type id
        # returns (logits [B], token_scores [B, T])
        B, T, _ = features.shape

        cont = features[..., :-1].masked_fill(~mask.unsqueeze(-1), 0.0)
        if self.use_token_type:
            type_ids = features[..., -1].long().masked_fill(~mask, 0)
            x = torch.cat([cont, self.type_emb(type_ids)], dim=-1)
        else:
            x = cont

        positions = torch.arange(T, device=features.device)
        h = self.in_proj(x) + self.pos_emb(positions)

        if self.use_attention:
            h = self.encoder(h, src_key_padding_mask=~mask)
        else:
            h = self.encoder(h)

        token_scores = self.head(h).squeeze(-1)
        masked_scores = token_scores.masked_fill(~mask, 0.0)
        logits = masked_scores.sum(dim=1) / mask.sum(dim=1).clamp(min=1)

        return logits, token_scores
