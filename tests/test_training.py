import torch
from transformers import BertConfig, BertForSequenceClassification, get_linear_schedule_with_warmup

from src import train_encoder, train_scorer


def test_encoder_train_step():
    torch.manual_seed(0)
    cfg = BertConfig(vocab_size=100, hidden_size=32, num_hidden_layers=1, num_attention_heads=2,
                     intermediate_size=64, num_labels=2)
    model = BertForSequenceClassification(cfg).train()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    sched = get_linear_schedule_with_warmup(opt, 0, 100)
    batch = {"input_ids": torch.randint(0, 100, (8, 12)), "attention_mask": torch.ones(8, 12, dtype=torch.long),
             "labels": torch.tensor([0, 1] * 4)}
    losses = [train_encoder.train_step(batch, model, opt, sched) for _ in range(30)]
    assert all(isinstance(l, float) for l in losses)
    assert losses[-1] < losses[0] * 0.5
    assert all(p.grad is None or (p.grad == 0).all() for p in model.parameters())
    assert sched.get_last_lr()[0] < 1e-3  # the scheduler was stepped


class MeanModel(torch.nn.Module):
    # dummy model with the same interface as TokenScorer

    def __init__(self, F):
        super().__init__()
        self.lin = torch.nn.Linear(F, 1)

    def forward(self, x, mask):
        s = self.lin(x).squeeze(-1)
        return (s * mask).sum(1) / mask.sum(1), s


def test_scorer_train_step():
    torch.manual_seed(0)
    model = MeanModel(4).train()
    opt = torch.optim.AdamW(model.parameters(), lr=0.05)
    labels = torch.tensor([0.0, 1.0] * 8)
    x = torch.randn(16, 10, 4) + labels.view(-1, 1, 1)
    mask = torch.ones(16, 10, dtype=torch.bool)
    losses = [train_scorer.train_step((x, mask, labels), model, opt) for _ in range(50)]
    assert all(isinstance(l, float) for l in losses)
    assert losses[-1] < losses[0] * 0.5
    assert all(p.grad is None or (p.grad == 0).all() for p in model.parameters())
