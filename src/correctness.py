"""pass@1 for code, schema validity for JSON, and the correctness-vs-delta summary."""
import json
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
from jsonschema.validators import validator_for

matplotlib.use("Agg")
import matplotlib.pyplot as plt

# not real sandboxing, just stops generated code from using the network by accident
NO_NETWORK = (
    "import socket\n"
    "def _blocked(*a, **k):\n"
    "    raise OSError('network disabled in sandbox')\n"
    "socket.socket = _blocked\n"
    "socket.create_connection = _blocked\n"
)

CODE_FENCE = re.compile(r"```(?:python|py)?[ \t]*\n(.*?)(?:```|\Z)", re.S)
JSON_FENCE = re.compile(r"```(?:json)?[ \t]*\n(.*?)(?:```|\Z)", re.S)


def extract_code(completion):
    """First ```python block (also works if generation got cut off), else the whole text."""
    m = CODE_FENCE.search(completion)
    return m.group(1) if m else completion


def run_program(source, timeout=10.0):
    """Run source in a separate python process in a temp dir. Returns pass / fail / timeout."""
    # -I ignores PYTHON* env vars and user site-packages
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "program.py"
        path.write_text(NO_NETWORK + source, encoding="utf-8")
        env = {"PATH": "/usr/bin:/bin"}
        if os.name == "nt":  # python won't start on windows without SYSTEMROOT
            env = {"PATH": os.environ.get("PATH", ""), "SYSTEMROOT": os.environ["SYSTEMROOT"]}
        try:
            # -X utf8 so printing non-ascii doesn't crash the program on windows
            proc = subprocess.run([sys.executable, "-I", "-X", "utf8", str(path)], cwd=tmp,
                                  timeout=timeout, capture_output=True, env=env)
        except subprocess.TimeoutExpired:
            return "timeout"
    return "pass" if proc.returncode == 0 else "fail"


def humaneval_program(task, completion):
    """Full test program for a HumanEval task."""
    # keep the prompt for its imports. if the model wrote the full function it redefines the stub,
    # if it only wrote the body then prompt + body is the function
    code = extract_code(completion)
    sep = "\n" if f"def {task['entry_point']}" in code else ""
    return task["prompt"] + sep + code + "\n\n" + task["test"] + f"\ncheck({task['entry_point']})\n"


def mbpp_program(task, completion):
    return "\n".join(task["test_imports"] + [extract_code(completion)] + task["test_list"]) + "\n"


def check_code(prompt_id, task, completion, timeout=10.0):
    """Run the task's tests on a completion: pass / fail / timeout."""
    build = humaneval_program if prompt_id.startswith("HumanEval/") else mbpp_program
    return run_program(build(task, completion), timeout)


def extract_json(completion):
    """First ```json block, else the span from the first { or [ to the last } or ]."""
    m = JSON_FENCE.search(completion)
    if m:
        return m.group(1).strip()
    starts = [i for i in (completion.find("{"), completion.find("[")) if i >= 0]
    end = max(completion.rfind("}"), completion.rfind("]"))
    return completion[min(starts):end + 1] if starts and end > min(starts) else completion.strip()


def validate(completion, schema):
    """unparseable / invalid / valid, or schema_error if the validator itself breaks."""
    try:
        instance = json.loads(extract_json(completion))
    except json.JSONDecodeError:
        return "unparseable"
    try:
        ok = validator_for(schema)(schema).is_valid(instance)
    except Exception:
        return "schema_error"
    return "valid" if ok else "invalid"


def bootstrap_ci(values, n=1000, seed=0):
    """95% bootstrap CI of the mean."""
    values = np.asarray(values, dtype=float)
    rng = np.random.default_rng(seed)
    means = rng.choice(values, (n, len(values))).mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def kept_schemas(df, min_valid_rate):
    """Schemas the model gets right often enough without a watermark."""
    unwm = df[(df.domain == "json") & ~df.watermarked]
    rate = unwm.groupby("prompt_id").ok.mean()
    return sorted(rate[rate >= min_valid_rate].index)


def summarize(df, min_valid_rate):
    """df has columns domain, prompt_id, watermarked, delta, gamma, ok, outcome.
    Unwatermarked rows are pooled as delta = 0. Rate = mean over prompts of the per-prompt pass rate."""
    df = df.copy()
    keep = kept_schemas(df, min_valid_rate)
    df = df[(df.domain != "json") | df.prompt_id.isin(keep)]
    df["condition_delta"] = np.where(df.watermarked, df.delta, 0.0)

    rows = []
    for (domain, gamma, delta), g in df.groupby(["domain", "gamma", "condition_delta"]):
        per_prompt = g.groupby("prompt_id").ok.mean()
        lo, hi = bootstrap_ci(per_prompt.values)
        row = {"domain": domain, "gamma": gamma, "delta": delta, "n_records": len(g),
               "n_prompts": len(per_prompt), "rate": per_prompt.mean(), "ci_low": lo, "ci_high": hi}
        for outcome, frac in g.outcome.value_counts(normalize=True).items():
            row[f"frac_{outcome}"] = frac
        rows.append(row)
    return pd.DataFrame(rows), keep


def plot_correctness(summary, path):
    """Pass rate vs delta, one panel per domain and one line per gamma."""
    domains = list(summary.domain.unique())
    fig, axes = plt.subplots(1, len(domains), figsize=(5 * len(domains), 4), squeeze=False)
    for ax, domain in zip(axes[0], domains):
        for gamma, g in summary[summary.domain == domain].groupby("gamma"):
            g = g.sort_values("delta")
            ax.errorbar(g.delta, g.rate, yerr=[g.rate - g.ci_low, g.ci_high - g.rate],
                        marker="o", capsize=3, label=f"γ={gamma}")
        ax.set(xlabel="δ (0 = unwatermarked)", ylim=(0, 1),
               ylabel="pass@1" if domain == "code" else "schema validity", title=domain)
        ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def write_outputs(df, min_valid_rate, results_dir):
    """Save the summary csv, the kept schema list and the correctness plot."""
    summary, keep = summarize(df, min_valid_rate)
    summary.to_csv(results_dir / "correctness_summary.csv", index=False)
    (results_dir / "json_kept_schemas.json").write_text(json.dumps(keep, indent=1))
    (results_dir / "figures").mkdir(exist_ok=True)
    plot_correctness(summary, results_dir / "figures" / "correctness_vs_delta.png")
    return summary
