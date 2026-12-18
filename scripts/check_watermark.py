"""sanity check the watermark on the real prose model:
watermarked text should have z > 4, delta=0 / wrong key / human text should be around 0
  python scripts/check_watermark.py --n 8
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.generate import PROSE_MODEL, chat_prompt, generate_batch, load_model
from src.prompts import PROSE_TEMPLATE
from src.utils import RAW, RESULTS, read_jsonl
from src.watermark import WatermarkConfig, detect_ids, detect_text, roundtrip_ok

ap = argparse.ArgumentParser()
ap.add_argument("--n", type=int, default=8)
ap.add_argument("--delta", type=float, default=2.0)
ap.add_argument("--gamma", type=float, default=0.5)
ap.add_argument("--tokens", type=int, default=200)
args = ap.parse_args()

docs = read_jsonl(RAW / "c4_realnewslike.jsonl")[: args.n]
model, tok = load_model(PROSE_MODEL)
V = model.config.vocab_size
# same key as the watermark, then no bias, then a different key
wm = WatermarkConfig(key=1, gamma=args.gamma, delta=args.delta, vocab_size=V)
no_wm = WatermarkConfig(key=1, gamma=args.gamma, delta=0.0, vocab_size=V)
wrong = WatermarkConfig(key=2, gamma=args.gamma, delta=args.delta, vocab_size=V)

# same prompts with and without the watermark, fixed length so z-scores are comparable
chats = [chat_prompt(tok, PROSE_TEMPLATE.format(prompt=d["prompt_text"])) for d in docs]
kw = dict(max_new_tokens=args.tokens, min_new_tokens=args.tokens)
marked = generate_batch(model, tok, chats, wm, seed=0, **kw)
delta0 = generate_batch(model, tok, chats, no_wm, seed=1, **kw)

rows = []
for d, a, b in zip(docs, marked, delta0):
    # first human token acts as the context for the second, like the prompt's last token for generations
    human = tok(d["human_continuation"], add_special_tokens=False)["input_ids"][: args.tokens + 1]
    rows.append({
        "watermarked": detect_ids(a["completion_ids"], wm, a["context_token_id"])["z"],
        "from_text": detect_text(a["completion_text"], tok, wm)["z"],
        "delta0": detect_ids(b["completion_ids"], wm, b["context_token_id"])["z"],
        "wrong_key": detect_ids(a["completion_ids"], wrong, a["context_token_id"])["z"],
        "human": detect_ids(human[1:], wm, human[0])["z"],
        "roundtrip_ok": roundtrip_ok(a["completion_ids"], tok),
    })

# print a table of z-scores and save the raw rows
cols = ["watermarked", "from_text", "delta0", "wrong_key", "human"]
print("".join(f"{c:>13}" for c in cols) + "   roundtrip")
for r in rows:
    print("".join(f"{r[c]:>13.2f}" for c in cols) + f"   {'ok' if r['roundtrip_ok'] else 'DIFF'}")
print("".join(f"{sum(r[c] for r in rows) / len(rows):>13.2f}" for c in cols) + "   <- mean")
print("\nwatermarked sample:\n" + marked[0]["completion_text"][:500])
RESULTS.mkdir(exist_ok=True)
(RESULTS / "watermark_check.json").write_text(json.dumps({"args": vars(args), "rows": rows}, indent=2))
