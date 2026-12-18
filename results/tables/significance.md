# Paired bootstrap of AUC differences (1000 resamples of prompts)

| domain | test set | comparison | AUC difference | 95% CI | p |
|---|---|---|---|---|---|
| code | seen keys | Scorer (transformer) vs Entropy-weighted | 0.021 | +0.007 to +0.035 | 0.004 |
| code | unseen keys | Scorer (transformer) vs Entropy-weighted | 0.009 | -0.006 to +0.024 | 0.224 |
| code | seen keys | Scorer (transformer) vs SWEET | 0.027 | +0.014 to +0.041 | 0.000 |
| code | unseen keys | Scorer (transformer) vs SWEET | 0.015 | -0.002 to +0.032 | 0.084 |
| code | seen keys | Scorer (transformer) vs KGW | 0.112 | +0.094 to +0.129 | 0.000 |
| code | unseen keys | Scorer (transformer) vs KGW | 0.096 | +0.072 to +0.119 | 0.000 |
| code | seen keys | Entropy-weighted vs KGW | 0.091 | +0.076 to +0.104 | 0.000 |
| code | unseen keys | Entropy-weighted vs KGW | 0.087 | +0.068 to +0.104 | 0.000 |
| json | seen keys | Scorer (transformer) vs Entropy-weighted | 0.043 | +0.007 to +0.078 | 0.024 |
| json | unseen keys | Scorer (transformer) vs Entropy-weighted | -0.012 | -0.040 to +0.017 | 0.434 |
| json | seen keys | Scorer (transformer) vs SWEET | 0.042 | +0.005 to +0.078 | 0.026 |
| json | unseen keys | Scorer (transformer) vs SWEET | 0.028 | -0.007 to +0.064 | 0.122 |
| json | seen keys | Scorer (transformer) vs KGW | 0.136 | +0.098 to +0.170 | 0.000 |
| json | unseen keys | Scorer (transformer) vs KGW | 0.119 | +0.082 to +0.154 | 0.000 |
| json | seen keys | Entropy-weighted vs KGW | 0.093 | +0.061 to +0.128 | 0.000 |
| json | unseen keys | Entropy-weighted vs KGW | 0.131 | +0.098 to +0.162 | 0.000 |
| prose | seen keys | Scorer (transformer) vs Entropy-weighted | -0.005 | -0.010 to +0.000 | 0.052 |
| prose | unseen keys | Scorer (transformer) vs Entropy-weighted | -0.010 | -0.018 to -0.002 | 0.010 |
| prose | seen keys | Scorer (transformer) vs SWEET | -0.001 | -0.008 to +0.005 | 0.706 |
| prose | unseen keys | Scorer (transformer) vs SWEET | -0.009 | -0.019 to -0.000 | 0.036 |
| prose | seen keys | Scorer (transformer) vs KGW | 0.004 | -0.002 to +0.010 | 0.186 |
| prose | unseen keys | Scorer (transformer) vs KGW | 0.004 | -0.005 to +0.014 | 0.324 |
| prose | seen keys | Entropy-weighted vs KGW | 0.009 | +0.004 to +0.014 | 0.000 |
| prose | unseen keys | Entropy-weighted vs KGW | 0.014 | +0.008 to +0.020 | 0.000 |
