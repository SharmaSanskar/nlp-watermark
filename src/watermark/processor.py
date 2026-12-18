"""Watermark config and the HF logits processor that adds the green-list bias."""
from dataclasses import dataclass

import torch
from transformers import LogitsProcessor

from .hashing import green_list_ids


@dataclass(frozen=True)
class WatermarkConfig:
    """Key, green fraction gamma and logit bias delta for one watermark."""

    key: int
    gamma: float = 0.5
    delta: float = 2.0
    vocab_size: int = 151936  # qwen logits width, not len(tokenizer)

    def __post_init__(self):
        if not 0.0 < self.gamma < 1.0:
            raise ValueError(f"gamma must be in (0, 1), got {self.gamma}")
        if self.delta < 0:
            raise ValueError(f"delta must be >= 0, got {self.delta}")
        if self.key <= 0:
            raise ValueError(f"key must be positive, got {self.key}")


class KGWLogitsProcessor(LogitsProcessor):
    """Adds delta to the green-list logits at every generation step."""
    # HF runs custom processors before temperature / top-p, so the bias goes on the raw logits.
    # input_ids includes the prompt, so the first green list is seeded by the last prompt token.

    def __init__(self, config):
        self.config = config
        self.key = config.key
        self.gamma = config.gamma
        self.delta = config.delta

    def __call__(self, input_ids, scores):
        if scores.shape[-1] != self.config.vocab_size:
            raise ValueError(f"logits width {scores.shape[-1]} != vocab_size {self.config.vocab_size}")
        prev_token_ids = input_ids[:, -1].detach().to("cpu")
        return self._bias_logits(scores, prev_token_ids)

    def _bias_logits(self, scores, prev_token_ids):
        """Add delta to the green logits of each row."""
        if self.delta == 0:
            return scores

        vocab_size = scores.shape[-1]
        for b in range(scores.shape[0]):
            green = green_list_ids(int(prev_token_ids[b]), self.key, vocab_size, self.gamma)
            scores[b, green.to(scores.device)] += self.delta

        return scores
