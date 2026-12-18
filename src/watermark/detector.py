"""KGW detection: count green tokens and turn the count into a z-score."""
import math

from .hashing import green_mask


def z_score(token_ids, key, gamma, vocab_size, context_token_id=None):
    """Returns (z, T, num_green). Only generated tokens are scored; the first one uses
    context_token_id (last prompt token) as its predecessor if given."""
    if not token_ids:
        return (0.0, 0, 0)

    if context_token_id is not None:
        pairs = [(context_token_id, token_ids[0])]
        pairs.extend(zip(token_ids[:-1], token_ids[1:]))
    else:
        pairs = list(zip(token_ids[:-1], token_ids[1:]))

    total = len(pairs)
    if total == 0:
        return (0.0, 0, 0)

    num_green = 0
    for prev_id, tok_id in pairs:
        if green_mask(prev_id, key, vocab_size, gamma)[tok_id].item():
            num_green += 1

    z = (num_green - gamma * total) / math.sqrt(total * gamma * (1.0 - gamma))
    return (float(z), total, num_green)


def detect_ids(token_ids, config, context_token_id=None):
    """z, number of scored tokens, green count and green fraction as a dict."""
    z, n, g = z_score([int(t) for t in token_ids], config.key, config.gamma,
                      config.vocab_size, context_token_id)
    return {"z": float(z), "num_scored": int(n), "num_green": int(g),
            "green_fraction": g / n if n else 0.0}


def detect_text(text, tokenizer, config):
    """Same as detect_ids but re-tokenizes raw text first."""
    # no prompt here, so the first token is only used as context
    ids = tokenizer(text, add_special_tokens=False)["input_ids"]
    if not ids:
        return {"z": 0.0, "num_scored": 0, "num_green": 0, "green_fraction": 0.0}
    return detect_ids(ids[1:], config, context_token_id=ids[0])


def roundtrip_ok(token_ids, tokenizer):
    """True if decode -> encode gives the same ids back."""
    ids = [int(t) for t in token_ids]
    return tokenizer(tokenizer.decode(ids), add_special_tokens=False)["input_ids"] == ids
