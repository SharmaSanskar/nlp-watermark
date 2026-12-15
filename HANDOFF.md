# Handoff: finishing the pipeline

**Done already, don't redo:** data generation (36,010 outputs), correctness checks, and feature
extraction for the three main sets. Everything left is training and evaluation, which runs
from the data in this folder.

**What's left:** encoder training (Approach 1), TokenScorer training and ablations
(Approach 2), the attack and human eval sets, evaluation, and figures.

| Machine | Expected time |
|---|---|
| NVIDIA GPU, 8 GB+ | ~2.5–4 h |
| Apple Silicon M4 Pro / Max | ~3–6 h |
| Apple Silicon M-series base chip (Air) | ~8–12 h |

On the Windows PC this was handed off from, encoder training hung after epoch 0 and the machine
restarted. Since then, model loading passes `use_kernels=False`, which turns off the Hugging Face
hub kernels that transformers otherwise swaps in at the train/eval switch, the likely cause. If a
Windows machine still restarts, cap the GPU power in an admin PowerShell with
`nvidia-smi -pl 180` and retry.

---

## 1. Check the folder

These must exist:

```
data/raw/            humaneval.jsonl, mbpp.jsonl, jsonschemabench.jsonl, c4_realnewslike.jsonl
data/generated/      code.shard0.jsonl, json.shard0.jsonl, prose.shard0.jsonl
data/features/       code.pt, json.pt, prose.pt
results/             correctness_code.jsonl, correctness_json.jsonl
```

Verified before handoff: 19,510 / 6,600 / 9,900 generated records (code / json / prose), feature
files matching them one-to-one, and 19,510 / 6,600 correctness results. `results/figures/` already
holds one plot (`correctness_vs_delta.png`) from the correctness step; the rest come at the end.

If a `checkpoints/` folder exists, delete it before starting.

## 2. Setup (Python 3.13)

**macOS (Apple Silicon):** needs Python 3.13 (`brew install python@3.13`, or the installer from
python.org).
```bash
cd nlp-watermark
python3.13 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

**Linux with NVIDIA GPU:**
```bash
cd nlp-watermark
python3.13 -m venv .venv
source .venv/bin/activate
pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cu132
pip install -r requirements.txt
python -c "import torch; print(torch.cuda.is_available())"     # must print True
```

**Windows with NVIDIA GPU (PowerShell):**
```powershell
cd C:\nlp-watermark          # keep the path short
py -3.13 -m venv .venv
.venv\Scripts\Activate.ps1   # if blocked: Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cu132
pip install -r requirements.txt
python -c "import torch; print(torch.cuda.is_available())"     # must print True
```

Install torch **before** the requirements on Windows/Linux. Plain `pip install torch` gives a
CPU-only build on Windows. If `cu132` fails, update the NVIDIA driver first.

## 3. Verify (5 minutes)

```bash
pytest
python scripts/check_features.py --name code
python scripts/check_features.py --name json
python scripts/check_features.py --name prose
```

- **`pytest`:** all tests must pass. The fingerprint test in `tests/test_watermark.py` matters
  most: it confirms your torch builds the same green lists as the machine that generated the
  data. **If it fails, stop**; results would be wrong.
- **Each `check_features`:** `NaN 0, inf 0`, and unwatermarked green fraction about 0.25 at
  γ 0.25 and about 0.5 at γ 0.5. Shapes: code `(19510, 256, 6)`, json `(6600, 256, 6)`,
  prose `(9900, 200, 6)`.

The first run downloads models (Qwen 1.5B ×2 at about 3 GB each, then CodeBERT and DeBERTa).

## 4. Run

Leave the terminal open. Keep the machine plugged in and awake.

**macOS / Linux:**
```bash
mkdir -p logs
caffeinate -dims zsh -c '
set -e
for d in code json code+json prose; do python scripts/train_encoder.py --domain $d; done
python scripts/train_encoder.py --domain code --sanity
for d in code json prose; do python scripts/run_ablations.py --domain $d; done
for d in code json prose; do python scripts/make_eval_sets.py --domain $d; done
for d in code json prose; do for f in data/generated/eval/*_$d.jsonl; do python scripts/extract_features.py --domain $d --input $f; done; done
for d in code json prose; do python scripts/evaluate.py --domain $d; done
python scripts/make_figures.py --domains code json prose
echo ALL DONE
' 2>&1 | tee logs/rest.log
```
On macOS, `caffeinate` keeps it awake; don't close the lid. On Linux, replace the first line
with `bash -c '`.

**Windows (PowerShell):** set sleep to never first: `powercfg /change standby-timeout-ac 0`
(admin).
```powershell
& {
  function Step { Write-Host "`n===== $args  ($(Get-Date -Format HH:mm)) =====" -ForegroundColor Cyan
                  python @args; if ($LASTEXITCODE -ne 0) { throw "FAILED: python $args" } }
  $D = "code","json","prose"
  foreach ($d in "code","json","code+json","prose") { Step scripts/train_encoder.py --domain $d }
  Step scripts/train_encoder.py --domain code --sanity
  foreach ($d in $D) { Step scripts/run_ablations.py --domain $d }
  foreach ($d in $D) { Step scripts/make_eval_sets.py --domain $d }
  foreach ($d in $D) {
    Get-ChildItem "data\generated\eval\*_$d.jsonl" | ForEach-Object {
      Step scripts/extract_features.py --domain $d --input $_.FullName } }
  foreach ($d in $D) { Step scripts/evaluate.py --domain $d }
  Step scripts/make_figures.py --domains code json prose
  Write-Host "`nALL DONE" -ForegroundColor Green
}
```

**Order matters:** `evaluate.py` needs every domain's scorer trained (it tests cross-domain
transfer), so it runs after all training.

## 5. If it stops partway

Every step writes its output only when it finishes, so check what exists and start from the
first missing step. Don't rerun the whole thing.

| Step | Done when this exists |
|---|---|
| encoder `<d>` (code, json, code+json, prose) | `checkpoints/encoder_<d>/train_info.json` |
| encoder sanity | `checkpoints/encoder_code_sanity/train_info.json` |
| ablations `<d>` | `results/ablations_<d>.json` |
| eval sets `<d>` | `data/generated/eval/human_<d>.jsonl` |
| eval-set features | a `data/features/<name>.pt` for every `data/generated/eval/<name>.jsonl` |
| evaluate `<d>` | `results/eval_<d>.json` |
| figures | `results/figures/ablation_prose.png` (the last figure written) |

An encoder folder without `train_info.json` is unfinished; the rerun overwrites it.

## 6. Don't

- Don't rerun `run_sweep.py`, `download_data.py`, `run_correctness.py`, or `extract_features.py`
  on the main sets. They're done, and changing them invalidates everything after.
- Don't edit `configs/sweep.yaml`. The train/val/test split is computed from it, and the data
  was generated for exactly these settings.
- Don't change `configs/encoder.yaml` or `configs/scorer.yaml` without agreeing first; results
  must come from one set of settings.

## 7. Send back

```bash
# macOS / Linux
mkdir -p results/encoder_info
for d in checkpoints/encoder_*; do cp "$d/train_info.json" "results/encoder_info/$(basename $d).json"; done
zip -r results.zip results logs
```
```powershell
# Windows
New-Item -ItemType Directory -Force results\encoder_info | Out-Null
Get-ChildItem checkpoints -Directory -Filter "encoder_*" | ForEach-Object {
  Copy-Item "$($_.FullName)\train_info.json" "results\encoder_info\$($_.Name).json" }
Compress-Archive -Path results -DestinationPath results.zip -Force
```

Share `results.zip` (metrics, figures, training histories). Model weights in `checkpoints/` are
large and not needed.

## Context, if you want it

- `README.md`: what the project is and how the code is laid out.
- `docs/PROJECT_GUIDE.md`: full walkthrough of every stage and design decision.
- `docs/ai_usage.md`: the course's AI usage log. If you use an AI coding tool on this, add a row.
