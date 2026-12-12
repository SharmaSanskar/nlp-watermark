import math

import pytest
import torch
from transformers import Qwen2Config, Qwen2ForCausalLM

from src.features import (FEATURE_NAMES, IDENTIFIER, KEYWORD, LITERAL, OTHER, PUNCT, STRING, Scaler,
                          assemble_features, code_char_types, completion_logits, json_char_types)
from src.watermark.hashing import green_mask


def tiny_model():
    torch.manual_seed(0)
    cfg = Qwen2Config(vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                      num_attention_heads=4, num_key_value_heads=2)
    return Qwen2ForCausalLM(cfg).eval()


def test_logit_offset_matches_direct_computation():
    """Row j of completion_logits must be the distribution the model used to produce token j."""
    model = tiny_model()
    prompt, completion = [5, 9, 13, 2], [7, 30, 1, 44, 8]
    logits = completion_logits(model, prompt, completion)
    assert logits.shape == (5, 64)
    for j, tok in enumerate(completion):
        with torch.no_grad():
            direct = model(torch.tensor([prompt + completion[:j]])).logits[0, -1]
        assert torch.allclose(logits[j], direct, atol=1e-4)
        assert torch.log_softmax(logits[j], -1)[tok] == pytest.approx(torch.log_softmax(direct, -1)[tok].item(), abs=1e-4)


def test_code_char_types():
    text = "Sure:\n```python\ndef f(x):\n    return x + 1 # hi\ns = 'a'\n```"
    t = code_char_types(text)
    at = lambda s: t[text.index(s)]
    assert at("Sure") == OTHER and at("def") == KEYWORD and at("f(") == IDENTIFIER
    assert at("1 #") == LITERAL and at("+") == PUNCT and at("'a'") == STRING and at("# hi") == OTHER


def test_code_char_types_survives_truncated_code():
    assert len(code_char_types("```python\ndef f(x:\n    '''unterminated")) > 0


def test_json_char_types():
    text = 'Here: {"name": "bob", "age": 3, "ok": true, "tags": ["x"]}'
    t = json_char_types(text)
    at = lambda s: t[text.index(s)]
    assert at("Here") == OTHER and at("{") == PUNCT and at('"name"') == IDENTIFIER
    assert at('"bob"') == STRING and at("3") == LITERAL and at("true") == LITERAL and at('"x"') == STRING


def test_scaler_fit_on_masked_only_and_type_untouched():
    x = torch.randn(4, 10, len(FEATURE_NAMES)) * 3 + 5
    x[..., -1] = torch.randint(0, 6, (4, 10)).float()
    mask = torch.zeros(4, 10, dtype=torch.bool)
    mask[:, :6] = True
    x[~mask] = 1000.0  # padding must not affect the statistics
    s = Scaler.fit(x, mask)
    z = s.transform(x, mask)
    assert torch.allclose(z[mask][:, :-1].mean(0), torch.zeros(len(FEATURE_NAMES) - 1), atol=1e-4)
    assert torch.equal(z[mask][:, -1], x[mask][:, -1]) and (z[~mask] == 0).all()
    s2 = Scaler(**s.state())
    assert torch.allclose(s2.transform(x, mask), z)


# assemble_features
V, T, KEY, GAMMA = 50, 6, 3, 0.5


def _inputs(logits):
    chosen = torch.tensor([3, 7, 1, 0, 49, 22])
    prev = torch.tensor([11, 3, 7, 1, 0, 49])
    types = torch.tensor([0, 1, 2, 3, 4, 5])
    return logits, chosen, prev, types, KEY, GAMMA


def test_assemble_features_values():
    torch.manual_seed(0)
    logits = torch.randn(T, V)
    out = assemble_features(*_inputs(logits))
    assert out.shape == (T, len(FEATURE_NAMES)) and out.dtype == torch.float32
    logp = torch.log_softmax(logits, -1)
    _, chosen, prev, types, _, _ = _inputs(logits)
    for j in range(T):
        assert out[j, 0] == pytest.approx(-(logp[j].exp() * logp[j]).sum().item(), abs=1e-4)
        assert out[j, 1] == pytest.approx(logp[j, chosen[j]].item(), abs=1e-5)
        assert out[j, 2] == float(green_mask(int(prev[j]), KEY, V, GAMMA)[chosen[j]])
        assert out[j, 3] == pytest.approx(j / T)
        assert out[j, 4] == pytest.approx(logp[j].exp().topk(5).values.sum().item(), abs=1e-5)
        assert out[j, 5] == float(types[j])


def test_assemble_features_uniform():
    out = assemble_features(*_inputs(torch.zeros(T, V)))
    assert torch.allclose(out[:, 0], torch.full((T,), math.log(V)), atol=1e-4)
    assert torch.allclose(out[:, 4], torch.full((T,), 5 / V), atol=1e-5)


def test_assemble_features_no_nan_on_degenerate_rows():
    logits = torch.full((T, V), float("-inf"))
    logits[:, :3] = torch.tensor([0.0, -1.0, -2.0])
    logits[0] = torch.full((V,), -100.0)
    logits[0, 3] = 100.0  # nearly all mass on the chosen token
    chosen = torch.tensor([3, 0, 1, 2, 0, 1])
    out = assemble_features(logits, chosen, torch.tensor([11, 3, 0, 1, 2, 0]), torch.zeros(T, dtype=torch.long), KEY, GAMMA)
    assert torch.isfinite(out).all()
    assert out[0, 0] == pytest.approx(0.0, abs=1e-3)
