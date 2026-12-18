"""Model loading, batched sampling and the generation sweep."""
import itertools
import zlib

import torch
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer, LogitsProcessorList

from src.prompts import load_prompts
from src.splits import prompt_parts
from src.utils import GENERATED, read_jsonl, write_jsonl
from src.watermark import KGWLogitsProcessor, WatermarkConfig, detect_ids

CODE_MODEL = "Qwen/Qwen2.5-Coder-1.5B-Instruct"
PROSE_MODEL = "Qwen/Qwen2.5-1.5B-Instruct"


def pick_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def load_model(name):
    """Load a causal LM and its tokenizer on the best available device."""
    device = pick_device()
    dtype = torch.float32 if device.type == "cpu" else torch.float16
    tokenizer = AutoTokenizer.from_pretrained(name)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"  # needed for batched generation
    model = AutoModelForCausalLM.from_pretrained(name, dtype=dtype, use_kernels=False).to(device).eval()
    return model, tokenizer


def chat_prompt(tokenizer, user_message):
    """Wrap a user message in the model's chat template."""
    msgs = [{"role": "user", "content": user_message}]
    return tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)


@torch.no_grad()
def generate_batch(model, tokenizer, prompts, wm, max_new_tokens, temperature=1.0, top_p=0.95,
                   seed=None, min_new_tokens=0):
    """Sample one completion per (chat formatted) prompt. wm=None means no watermark."""
    if seed is not None:
        torch.manual_seed(seed)
    enc = tokenizer(list(prompts), return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
    procs = LogitsProcessorList([KGWLogitsProcessor(wm)]) if wm is not None else None
    out = model.generate(
        **enc, logits_processor=procs, do_sample=True, temperature=temperature, top_p=top_p,
        top_k=0, repetition_penalty=1.0,  # qwen's generation_config sets top_k=20 and rep. penalty 1.1
        max_new_tokens=max_new_tokens, min_new_tokens=min_new_tokens,
        pad_token_id=tokenizer.pad_token_id,
    )

    eos = model.generation_config.eos_token_id
    stop = set([eos] if isinstance(eos, int) else list(eos or []))
    stop |= {t for t in (tokenizer.eos_token_id, tokenizer.pad_token_id) if t is not None}

    plen = enc["input_ids"].shape[1]
    results = []
    for b in range(len(prompts)):
        gen = out[b, plen:].tolist()
        cut = next((i for i, t in enumerate(gen) if t in stop), None)
        ids = gen if cut is None else gen[:cut]
        results.append({
            "completion_ids": ids,
            "context_token_id": int(enc["input_ids"][b, -1]),
            "completion_text": tokenizer.decode(ids, skip_special_tokens=True),
            "hit_max_tokens": cut is None,
        })
    return results


def record_id(prompt_id, delta, gamma, key, sample, watermarked):
    """Unique id for one generation. Also how a resumed sweep knows what's done."""
    return (f"{prompt_id.replace('/', '_')}_d{delta}_g{gamma}_k{key}_s{sample}_"
            f"{'wm' if watermarked else 'nw'}")


def strengths(grid):
    """Every delta at the main gamma, plus the extra (delta, gamma) pairs."""
    return [(d, grid["gamma"]) for d in grid["deltas"]] + [tuple(p) for p in grid.get("gamma_check", [])]


def run_sweep(domain, cfg, shard=0, num_shards=1, limit=None):
    """Generate every (prompt, delta, gamma, key, sample) for one shard, wm and unwm.

    Each watermarked output gets an unwatermarked twin with the same labels (delta, gamma, key)
    so the splits keep them together. Results are appended as we go, so a killed job can resume.
    """
    all_prompts = load_prompts(domain, cfg)
    prompts = all_prompts[shard::num_shards][:limit]
    out_path = GENERATED / f"{domain}.shard{shard}.jsonl"
    done = {r["id"] for r in read_jsonl(out_path)} if out_path.exists() else set()

    grid = cfg["grid"]
    configs = [(delta, gamma, key, sample, wm)
               for (delta, gamma), key, sample, wm in itertools.product(
                   strengths(grid), grid["keys"], range(grid["samples"]), [True, False])]
    # held-out keys are only ever used on test prompts, so skip them everywhere else.
    # The split is computed from the full prompt list, same as make_splits does later.
    sp = cfg["splits"]
    part = prompt_parts([p["prompt_id"] for p in all_prompts], sp["val_frac"], sp["test_frac"], sp["seed"])

    def needed(p, key):
        return key not in sp["heldout_keys"] or part[p["prompt_id"]] == "test"

    total = sum(needed(p, c[2]) for p in prompts for c in configs)
    print(f"{domain} shard {shard}/{num_shards}: {len(prompts)} prompts, "
          f"{total} generations, {len(done)} already done")
    if len(done) >= total:
        return

    model, tok = load_model(cfg["models"][domain])
    vocab_size = model.config.vocab_size
    bs = cfg["batch_size"]
    bar = tqdm(total=total, initial=len(done))

    for delta, gamma, key, sample, watermarked in configs:
        wm = WatermarkConfig(key=key, gamma=gamma, delta=delta, vocab_size=vocab_size)
        todo = [p for p in prompts if needed(p, key)
                and record_id(p["prompt_id"], delta, gamma, key, sample, watermarked) not in done]
        for i in range(0, len(todo), bs):
            batch = todo[i:i + bs]
            ids = [record_id(p["prompt_id"], delta, gamma, key, sample, watermarked) for p in batch]
            # seed from the record id so a resumed run samples the same thing
            outs = generate_batch(
                model, tok, [chat_prompt(tok, p["prompt_text"]) for p in batch],
                wm if watermarked else None, max_new_tokens=cfg["max_new_tokens"][domain],
                seed=zlib.crc32(ids[0].encode()), **cfg["sampling"])
            rows = []
            for rid, p, o in zip(ids, batch, outs):
                det = detect_ids(o["completion_ids"], wm, o["context_token_id"])
                rows.append({
                    "id": rid, "domain": domain, "prompt_id": p["prompt_id"],
                    "watermarked": watermarked, "delta": delta, "gamma": gamma, "key": key,
                    "sample_idx": sample, "vocab_size": vocab_size,
                    "prompt_text": p["prompt_text"], "completion_text": o["completion_text"],
                    "completion_token_ids": o["completion_ids"],
                    "context_token_id": o["context_token_id"], "hit_max_tokens": o["hit_max_tokens"],
                    "z_score": det["z"], "num_scored_tokens": det["num_scored"],
                    "green_fraction": det["green_fraction"],
                })
            write_jsonl(out_path, rows, append=True)
            bar.update(len(rows))
    bar.close()
