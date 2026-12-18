"""Per-token features for Approach 2 (and the SWEET / entropy-weighted baselines)."""
import io
import keyword
import re
import tokenize

import torch
from tqdm import tqdm

from src.generate import chat_prompt
from src.watermark.hashing import green_mask

FEATURE_NAMES = ["entropy", "logprob", "green", "position", "top5_mass", "token_type"]
TYPE_COL = FEATURE_NAMES.index("token_type")
META_KEYS = ["id", "prompt_id", "key", "delta", "gamma", "sample_idx", "watermarked"]

TYPES = ["keyword", "identifier", "literal", "string", "punct", "other"]
KEYWORD, IDENTIFIER, LITERAL, STRING, PUNCT, OTHER = range(6)

CODE_FENCE = re.compile(r"```(?:python|py)?[ \t]*\n(.*?)(?:```|\Z)", re.S)
STRING_TOKENS = {"STRING", "FSTRING_START", "FSTRING_MIDDLE", "FSTRING_END"}


# ---- token types ----
# first give every character a type, then each model token takes the type of its
# first non-space character

def code_char_types(text):
    """Char types from the python tokenizer over the code block. Markdown etc around it is "other"."""
    types = [OTHER] * len(text)
    m = CODE_FENCE.search(text)
    start, code = (m.start(1), m.group(1)) if m else (0, text)
    line_starts = [0] + [i + 1 for i, c in enumerate(code) if c == "\n"]
    try:
        for t in tokenize.generate_tokens(io.StringIO(code).readline):
            name = tokenize.tok_name[t.type]
            if t.type == tokenize.NAME:
                kind = KEYWORD if keyword.iskeyword(t.string) else IDENTIFIER
            elif t.type == tokenize.NUMBER:
                kind = LITERAL
            elif name in STRING_TOKENS:
                kind = STRING
            elif t.type == tokenize.OP:
                kind = PUNCT
            else:
                continue
            a = start + line_starts[t.start[0] - 1] + t.start[1]
            b = start + line_starts[t.end[0] - 1] + t.end[1]
            types[a:b] = [kind] * (b - a)
    except (tokenize.TokenError, SyntaxError, IndexError):
        pass  # truncated code, keep what we got
    return types


def json_char_types(text):
    """Char types for JSON from a small state machine.

    keys -> identifier, string values -> string, numbers/true/false/null -> literal,
    brackets : , -> punct.
    """
    types = [OTHER] * len(text)
    starts = [i for i in (text.find("{"), text.find("[")) if i >= 0]
    if not starts:
        return types
    stack, expect_key, i = [], False, min(starts)
    while i < len(text):
        c = text[i]
        if c == '"':
            j = i + 1
            while j < len(text) and text[j] != '"':
                j += 2 if text[j] == "\\" else 1
            kind = IDENTIFIER if expect_key and stack and stack[-1] == "{" else STRING
            types[i:j + 1] = [kind] * (len(types[i:j + 1]))
            i = j + 1
            continue
        if c in "{[":
            stack.append(c)
            expect_key = c == "{"
            types[i] = PUNCT
        elif c in "}]":
            if stack:
                stack.pop()
            types[i] = PUNCT
            if not stack:
                break  # end of the top level value
        elif c == ":":
            expect_key = False
            types[i] = PUNCT
        elif c == ",":
            expect_key = bool(stack) and stack[-1] == "{"
            types[i] = PUNCT
        elif c.isalnum() or c in "-+.":
            types[i] = LITERAL
        i += 1
    return types


def token_types(token_ids, tokenizer, domain):
    """Type id (index into TYPES) for each model token."""
    text = tokenizer.decode(token_ids, skip_special_tokens=True)
    if domain == "code":
        chars = code_char_types(text)
    elif domain == "json":
        chars = json_char_types(text)
    else:
        return [OTHER] * len(token_ids)  # prose

    result, start = [], 0
    for i in range(len(token_ids)):
        # decode prefixes, not single tokens, so offsets survive tokens that split a utf-8 char
        end = min(len(tokenizer.decode(token_ids[: i + 1], skip_special_tokens=True)), len(text))
        span = range(min(start, end), end)
        first = next((j for j in span if not text[j].isspace()), None)
        result.append(OTHER if first is None else chars[first])
        start = end
    return result


# ---- features ----

def assemble_features(logits, chosen_ids, prev_ids, token_types, key, gamma):
    """[T, 6] features for one completion, columns in FEATURE_NAMES order."""
    T, V = logits.shape
    if T == 0:
        return torch.empty((0, 6), dtype=torch.float32)

    log_probs = torch.log_softmax(logits, dim=-1)
    probs = log_probs.exp()

    # Avoid 0.0 * -inf = NaN when logits contain -inf
    p_log_p = torch.where(probs > 0, probs * log_probs, torch.zeros_like(probs))
    entropy = -p_log_p.sum(dim=-1)

    logprob = log_probs[torch.arange(T), chosen_ids]

    green = torch.tensor(
        [
            1.0 if green_mask(int(prev_ids[j]), key, V, gamma)[int(chosen_ids[j])].item() else 0.0
            for j in range(T)
        ],
        dtype=torch.float32,
    )

    position = torch.arange(T, dtype=torch.float32) / T
    top5_mass = probs.topk(min(5, V), dim=-1).values.sum(dim=-1)
    tok_type = token_types.to(torch.float32)

    return torch.stack([entropy, logprob, green, position, top5_mass, tok_type], dim=-1)


@torch.no_grad()
def completion_logits(model, prompt_ids, completion_ids):
    """[T, V] logits for the completion tokens from one forward pass, on cpu."""
    # the logits that produced completion token j are at position L-1+j
    ids = torch.tensor([prompt_ids + completion_ids], device=model.device)
    logits = model(ids).logits[0]
    L, T = len(prompt_ids), len(completion_ids)
    return logits[L - 1: L - 1 + T].float().cpu()


def extract(records, model, tokenizer, domain, max_tokens, source=""):
    """Returns a dict saved as data/features/{name}.pt:
    features [N, T, 6] (not normalized), mask [N, T], labels [N], meta (one dict per record)."""
    N = len(records)
    features = torch.zeros(N, max_tokens, len(FEATURE_NAMES))
    mask = torch.zeros(N, max_tokens, dtype=torch.bool)
    meta = []
    for n, r in enumerate(tqdm(records, desc=f"features {domain}")):
        ids = r["completion_token_ids"][:max_tokens]
        meta.append({**{k: r[k] for k in META_KEYS}, "num_tokens": len(ids)})
        if not ids:
            continue
        prompt_ids = tokenizer(chat_prompt(tokenizer, r["prompt_text"]),
                               add_special_tokens=False)["input_ids"]
        assert prompt_ids[-1] == r["context_token_id"], f"{r['id']}: prompt ids don't match generation"
        logits = completion_logits(model, prompt_ids, ids)
        feats = assemble_features(
            logits, torch.tensor(ids), torch.tensor([r["context_token_id"]] + ids[:-1]),
            torch.tensor(token_types(ids, tokenizer, domain)), r["key"], r["gamma"])
        features[n, :len(ids)] = feats
        mask[n, :len(ids)] = True
    labels = torch.tensor([int(r["watermarked"]) for r in records])
    return {"features": features, "mask": mask, "labels": labels, "meta": meta, "source": source}


class Scaler:
    """Standardizes features with train split stats. The token_type column is left as is."""

    def __init__(self, mean, std):
        self.mean = torch.tensor(mean)
        self.std = torch.tensor(std)

    @classmethod
    def fit(cls, features, mask):
        x = features[mask]
        mean, std = x.mean(0), x.std(0).clamp_min(1e-6)
        mean[TYPE_COL], std[TYPE_COL] = 0.0, 1.0
        return cls(mean.tolist(), std.tolist())

    def transform(self, features, mask):
        return ((features - self.mean) / self.std) * mask.unsqueeze(-1)

    def state(self):
        return {"mean": self.mean.tolist(), "std": self.std.tolist()}
