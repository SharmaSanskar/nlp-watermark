"""Prompt templates and loaders for the code, json and prose domains."""
import json
import random

from jsonschema.validators import validator_for

from src.utils import RAW, read_jsonl

HUMANEVAL_TEMPLATE = ("Complete the following Python function. Return the complete function "
                      "in a single ```python code block.\n\n{prompt}")
MBPP_TEMPLATE = ("{prompt}\nYour code should pass these tests:\n{tests}\n\n"
                 "Return the function in a single ```python code block.")
JSON_TEMPLATE = ("Generate a JSON instance that conforms to the following JSON Schema. "
                 "Output only the JSON, in a single ```json code block.\n\n{schema}")
PROSE_TEMPLATE = "Continue the following news article. Write at least 200 more words.\n\n{prompt}"


def load_prompts(domain, cfg):
    """List of {prompt_id, prompt_text, task}. task is the raw dataset row (tests, schema, ...)."""
    if domain == "code":
        prompts = [{"prompt_id": t["task_id"], "task": t,
                    "prompt_text": HUMANEVAL_TEMPLATE.format(prompt=t["prompt"])}
                   for t in read_jsonl(RAW / "humaneval.jsonl")]
        prompts += [{"prompt_id": f"MBPP/{t['task_id']}", "task": t,
                     "prompt_text": MBPP_TEMPLATE.format(prompt=t["prompt"], tests="\n".join(t["test_list"]))}
                    for t in read_jsonl(RAW / "mbpp.jsonl")]
        return prompts
    if domain == "json":
        return json_prompts(**cfg["json"])
    if domain == "prose":
        return [{"prompt_id": d["doc_id"].replace("c4_", "C4/"),
                 "prompt_text": PROSE_TEMPLATE.format(prompt=d["prompt_text"]), "task": d}
                for d in read_jsonl(RAW / "c4_realnewslike.jsonl")]
    raise ValueError(domain)


def json_prompts(n_schemas, max_schema_chars, seed, **_):
    """Fixed sample of JSONSchemaBench schemas that are short, valid and have no remote $refs."""
    usable = []
    for row in read_jsonl(RAW / "jsonschemabench.jsonl"):
        text = row["json_schema"]
        if len(text) > max_schema_chars or '"$ref": "http' in text:
            continue
        try:
            schema = json.loads(text)
            validator_for(schema).check_schema(schema)
        except Exception:
            continue
        if isinstance(schema, dict):
            usable.append({"prompt_id": f"JSB/{row['subset']}/{row['schema_id']}",
                           "prompt_text": JSON_TEMPLATE.format(schema=text),
                           "task": {**row, "schema": schema}})
    # sort first so the sample doesn't depend on file order
    usable.sort(key=lambda p: p["prompt_id"])
    return random.Random(seed).sample(usable, min(n_schemas, len(usable)))
