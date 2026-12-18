"""KGW green list: which token ids are green for a given key and previous token."""
from functools import lru_cache
import hashlib

import torch


def green_list_ids(prev_token_id, key, vocab_size, gamma):
    """Green list for one step: first gamma*V ids of a permutation seeded by (key, prev token)."""
    digest = hashlib.sha256(f"{key}:{prev_token_id}".encode("utf-8")).digest()
    seed = int.from_bytes(digest[:8], "little") % (2**63 - 1)

    gen = torch.Generator(device="cpu")
    gen.manual_seed(seed)

    green_size = int(gamma * vocab_size)
    perm = torch.randperm(vocab_size, generator=gen, dtype=torch.long)
    return perm[:green_size]


@lru_cache(maxsize=2048)
def _green_mask_cached(prev_token_id, key, vocab_size, gamma):
    mask = torch.zeros(vocab_size, dtype=torch.bool)
    mask[green_list_ids(prev_token_id, key, vocab_size, gamma)] = True
    return mask


def green_mask(prev_token_id, key, vocab_size, gamma):
    # bool mask over the vocab. cached because detection sees the same prev tokens a lot
    return _green_mask_cached(int(prev_token_id), int(key), int(vocab_size), float(gamma))
