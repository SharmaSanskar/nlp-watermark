"""everything after the sweep, in order. output goes to the screen and logs/run_all.log
  python scripts/run_all.py              (whole thing)
  python scripts/run_all.py --list       (show the steps)
  python scripts/run_all.py --from 12    (restart from step 12 after a failure)
"""
import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DOMAINS = ["code", "json", "prose"]


def steps():
    """Flat list of pipeline commands, one string per step."""
    s = [[f"check_sweep.py --domain {d} --show 2" for d in DOMAINS],
         ["run_correctness.py --domains code json"],
         [f"extract_features.py --domain {d}" for d in DOMAINS],
         [f"train_encoder.py --domain {d}" for d in ["code", "json", "code+json", "prose"]],
         ["train_encoder.py --domain code --sanity"],
         [f"run_ablations.py --domain {d}" for d in DOMAINS],
         [f"make_eval_sets.py --domain {d}" for d in DOMAINS],
         ["EVAL_FEATURES"],  # expanded later, the files only exist after make_eval_sets
         [f"evaluate.py --domain {d}" for d in DOMAINS],
         ["make_figures.py --domains code json prose"]]
    return [cmd for group in s for cmd in group]


def eval_feature_cmds():
    """extract_features commands for every eval set made by make_eval_sets."""
    cmds = []
    for d in DOMAINS:
        for f in sorted((ROOT / "data" / "generated" / "eval").glob(f"*_{d}.jsonl")):
            cmds.append(["extract_features.py", "--domain", d, "--input", str(f)])
    return cmds


def run(cmd, log):
    """Run one script, sending its output to both the screen and the log. Returns the exit code."""
    script, *rest = cmd if isinstance(cmd, list) else cmd.split()
    argv = [sys.executable, str(ROOT / "scripts" / script)] + rest
    env = {**os.environ, "PYTHONUNBUFFERED": "1", "PYTHONIOENCODING": "utf-8"}
    proc = subprocess.Popen(argv, cwd=ROOT, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    # read1 so progress bars show up as they happen instead of after the step ends
    for chunk in iter(lambda: proc.stdout.read1(4096), b""):
        sys.stdout.buffer.write(chunk)
        sys.stdout.flush()
        log.write(chunk)
        log.flush()
    return proc.wait()


ap = argparse.ArgumentParser()
ap.add_argument("--from", dest="start", type=int, default=1)
ap.add_argument("--list", action="store_true")
args = ap.parse_args()

todo = steps()
if args.list:
    for i, c in enumerate(todo, 1):
        print(f"{i:3d}  {c}")
    sys.exit()

# run the steps in order, stop at the first one that fails
(ROOT / "logs").mkdir(exist_ok=True)
t_all = time.time()
with open(ROOT / "logs" / "run_all.log", "ab") as log:
    for i, cmd in enumerate(todo, 1):
        if i < args.start:
            continue
        for c in (eval_feature_cmds() if cmd == "EVAL_FEATURES" else [cmd]):
            header = f"\n===== step {i}: {c if isinstance(c, str) else ' '.join(c)}  ({time.strftime('%H:%M:%S')}) =====\n"
            print(header, flush=True)
            log.write(header.encode())
            t = time.time()
            code = run(c, log)
            msg = f"----- step {i} finished in {(time.time() - t) / 60:.1f} min, exit code {code}\n"
            print(msg, flush=True)
            log.write(msg.encode())
            if code != 0:
                print(f"STOPPED at step {i}. Fix it, then: python scripts/run_all.py --from {i}")
                sys.exit(code)
print(f"all done in {(time.time() - t_all) / 3600:.1f} h")
