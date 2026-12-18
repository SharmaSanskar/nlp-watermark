# Trained vs. Statistical Detection of Watermarked Code, JSON, and Prose

CS6120 final project. We add a KGW watermark (Kirchenbauer et al., 2023) to Qwen2.5 outputs
for code (HumanEval, MBPP), JSON (JSONSchemaBench) and prose (C4), and compare detectors:

- KGW z-score, SWEET (entropy threshold), and a fixed entropy-weighted z-score (no training)
- Approach 1: fine-tuned CodeBERT / DeBERTa on the text alone (no key)
- Approach 2: a small transformer over per-token features (entropy, green flag, token type, ...)

AI usage is documented in `docs/ai_usage.md`.

## Setup

```bash
python3.13 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python scripts/download_data.py
pytest
```

## Demo

`demo.ipynb` runs the detectors on a few saved test outputs (no training, no big downloads, about a
minute on CPU). It uses the small files in `demo/` and the tables in `results/`.

```bash
pip install -r requirements.txt
jupyter nbconvert --to notebook --execute demo.ipynb --output demo.ipynb   # or open it in VS Code / Jupyter
```

The last cell can watermark a new prompt with Qwen2.5-Coder-1.5B (set `RUN_LIVE = True`, ~3 GB download).

## Running

```bash
python scripts/check_watermark.py                 # z-scores on a few prose samples
python scripts/run_sweep.py --domain code         # also json, prose (or scripts/slurm/sweep.sbatch)
python scripts/check_sweep.py --domain code
python scripts/run_correctness.py --domains code json
python scripts/extract_features.py --domain code
python scripts/train_encoder.py --domain code     # Approach 1 (also json, code+json, prose)
python scripts/run_ablations.py --domain code     # Approach 2
python scripts/make_eval_sets.py --domain code     # --only human to rebuild just the human set
for f in data/generated/eval/*_code.jsonl; do python scripts/extract_features.py --domain code --input $f; done
python scripts/evaluate.py --domain code          # run after all domains are trained (cross-domain)
python scripts/make_figures.py --domains code json prose
python scripts/make_tables.py                     # report tables in results/tables/
python scripts/make_demo_assets.py                # files for demo.ipynb
```

## Layout

```
configs/            sweep / encoder / scorer settings
src/watermark/      green list, logits processor, z-score detector
src/generate.py     model loading, sampling, generation sweep
src/prompts.py      prompt templates for each dataset
src/correctness.py  pass@1 (sandboxed) and JSON schema validation
src/features.py     token types and per-token features
src/model.py        TokenScorer
src/splits.py       train/val/test split by prompt and key
src/train_*.py      training for the two approaches
src/detectors.py    all detectors, src/metrics.py for AUC / TPR
src/attacks.py      code and JSON attacks
scripts/            one script per step, scripts/slurm/ for the cluster
```
