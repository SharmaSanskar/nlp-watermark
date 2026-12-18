"""human-written and attacked eval sets, same format as the sweep records so every detector
runs on them unchanged. only test prompts are used. needs results/correctness_{domain}.jsonl
  python scripts/make_eval_sets.py --domain code
  python scripts/make_eval_sets.py --domain code --only human   (skip the attacks)
"""
import argparse
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from transformers import AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.attacks import CODE_ATTACKS, JSON_ATTACKS, attack_completion
from src.correctness import check_code, validate
from src.generate import chat_prompt, strengths
from src.prompts import load_prompts
from src.splits import make_splits
from src.utils import GENERATED, RESULTS, load_config, load_generated, read_jsonl, write_jsonl

ap = argparse.ArgumentParser()
ap.add_argument("--domain", required=True, choices=["code", "json", "prose"])
ap.add_argument("--only", choices=["human", "attacks"], default=None)
args = ap.parse_args()
domain = args.domain

# test prompts only (seen and held-out keys), so nothing here was used for training
cfg = load_config("sweep.yaml")
records = load_generated(domain)
splits = make_splits(records, **cfg["splits"])
test = [records[i] for i in splits["test"] + splits["test_heldout"]]
tok = AutoTokenizer.from_pretrained(cfg["models"][domain])
prompts = {p["prompt_id"]: p for p in load_prompts(domain, cfg)}
out_dir = GENERATED / "eval"


def with_text(base, text, **extra):
    """Copy of a record with new completion text and its token ids."""
    return {**base, "completion_text": text,
            "completion_token_ids": tok(text, add_special_tokens=False)["input_ids"], **extra}


# human text (code and prose only, there's no human json)
if domain in ("code", "prose") and args.only != "attacks":
    human = []
    for pid in sorted({r["prompt_id"] for r in test}):
        p = prompts[pid]
        task = p["task"]
        if domain == "prose":
            text = tok.decode(tok(task["human_continuation"], add_special_tokens=False)["input_ids"]
                              [: cfg["max_new_tokens"]["prose"]])
        else:
            text = task["prompt"] + task["canonical_solution"] if pid.startswith("HumanEval/") else task["code"]
            # same ```python fence the model always writes, otherwise the first tokens look very unusual
            text = "```python\n" + text.strip("\n") + "\n```"
        # last prompt token seeds the green list for the first completion token, same as in generation
        context = tok(chat_prompt(tok, p["prompt_text"]), add_special_tokens=False)["input_ids"][-1]
        # one copy per (gamma, key) so human text gets scored under every setting the models saw
        for gamma in sorted({g for _, g in strengths(cfg["grid"])}):
            for key in cfg["grid"]["keys"]:
                base = {"id": f"human_{pid.replace('/', '_')}_g{gamma}_k{key}", "domain": domain,
                        "prompt_id": pid, "watermarked": False, "delta": 0.0, "gamma": gamma, "key": key,
                        "sample_idx": 0, "vocab_size": records[0]["vocab_size"],
                        "prompt_text": p["prompt_text"], "context_token_id": context}
                human.append(with_text(base, text))
    write_jsonl(out_dir / f"human_{domain}.jsonl", human)
    print(f"human_{domain}: {len(human)} records")

# attacks. semantics_ok = same test / validation result as before the attack
if domain in ("code", "json") and args.only != "human":
    attacks = CODE_ATTACKS if domain == "code" else JSON_ATTACKS
    before = {r["id"]: r["outcome"] for r in read_jsonl(RESULTS / f"correctness_{domain}.jsonl")}

    def outcome(r):
        """Test / validation result for a record, to compare with the one before the attack."""
        task = prompts[r["prompt_id"]]["task"]
        if domain == "code":
            return check_code(r["prompt_id"], task, r["completion_text"])
        return validate(r["completion_text"], task["schema"])

    for name, attack in attacks.items():
        attacked = []
        for r in test:
            try:
                text = attack_completion(r["completion_text"], attack, domain)
            except Exception:
                continue  # can't apply (syntax error, bad json, nothing changed)
            attacked.append(with_text(r, text, id=f"{r['id']}_{name}", source_id=r["id"], attack=name))
        with ThreadPoolExecutor() as pool:
            after = list(pool.map(outcome, attacked))
        for r, out in zip(attacked, after):
            r["semantics_ok"] = out == before[r["source_id"]]
        write_jsonl(out_dir / f"attack_{name}_{domain}.jsonl", attacked)
        ok = sum(r["semantics_ok"] for r in attacked)
        print(f"attack_{name}_{domain}: {len(attacked)}/{len(test)} applicable, {ok} semantics preserved")

