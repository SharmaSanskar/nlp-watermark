# Where the results are

All numbers come from `scripts/evaluate.py` (writes `results/eval_*.json` and `results/scores_*.npz`),
`scripts/run_ablations.py` (`results/ablations_*.json`) and `scripts/run_correctness.py`.
`scripts/make_tables.py` and `scripts/make_figures.py` only read those files.

Thresholds for TPR / FPR are always picked on the validation set (unwatermarked outputs) and then used
unchanged on test, human text and attacks. "Seen keys" = test prompts with keys 1-3, "unseen keys" = test
prompts with keys 4-5 (never used in training).

## Tables (`results/tables/`, each as .md and .csv)

| file | what's in it |
|---|---|
| main_metrics | AUC with 95% bootstrap CI, TPR at 0.1% / 1% / 5% FPR, and the FPR we actually got on test when targeting 1%. Every detector, seen and unseen keys |
| significance | paired bootstrap of AUC differences between detectors (resampling prompts), with 95% CI and p-value |
| by_strength | AUC and TPR at 1% FPR for each (γ, δ) setting |
| by_length | AUC (with CI) and TPR by number of scored tokens (0-50, 50-100, 100-200, 200+) |
| human_fpr | false positive rate on human-written code and prose, next to the rate on model unwatermarked text. Code also shows the number from before the ```python fence fix |
| attacks | AUC, TPR and FPR before and after each attack, on the same records |
| cross_domain | scorer trained on one domain, tested on another |
| ablations | validation AUC for each feature variant (incl. no_logprob), transformer vs MLP, and the size search |
| correctness | code pass@1 and JSON schema validity per δ with 95% CI (δ = 0 is no watermark) |

## Figures (`results/figures/`)

| file | what it shows |
|---|---|
| roc_{domain} | ROC curves on unseen keys, log scale on the false positive axis, dashed line at 1% |
| tpr_at_fpr_{domain} | TPR at 0.1% / 1% / 5% FPR per detector (unseen keys) |
| auc_by_delta_{domain} | AUC per watermark strength (γ = 0.25, seen keys) |
| auc_by_length_{domain} | AUC per length bucket |
| winner_grid_{domain} | best detector in each strength × length cell |
| key_generalization_{domain} | seen vs unseen keys per detector |
| attacks_{domain} | AUC before / after each attack |
| learned_vs_fixed_{domain} | scorer's learned weight per entropy bin next to the entropy^α weight |
| token_types_{domain} | mean per-token scorer score by token type |
| ablation_{domain} | feature ablation, transformer vs MLP |
| watermark_tax_{domain}, correctness_vs_delta | pass@1 / schema validity vs δ |

## Raw scores

`results/scores_{domain}.npz` has every detector's score for every record (`main/<detector>`, with
`main/labels`, `main/split`, `main/delta`, `main/gamma`, `main/length`, `main/key`, `main/prompt`),
the human set (`human/<detector>`), each attack (`attack_<name>_<domain>/<detector>`, plus
`source_row`, `labels`, `semantics_ok`) and cross-domain scorers (`cross/trained_on_<domain>`).
