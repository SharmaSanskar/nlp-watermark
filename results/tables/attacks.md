# Attacks: before vs after, same records, 1% FPR threshold from validation

| domain | attack | n | detector | AUC clean | AUC attacked | TPR clean | TPR attacked | FPR clean | FPR attacked |
|---|---|---|---|---|---|---|---|---|---|
| code | add_comments | 4421 | KGW | 0.728 | 0.720 | 0.234 | 0.214 | 0.015 | 0.013 |
| code | add_comments | 4421 | SWEET | 0.813 | 0.783 | 0.376 | 0.302 | 0.009 | 0.005 |
| code | add_comments | 4421 | Entropy-weighted | 0.819 | 0.768 | 0.414 | 0.267 | 0.013 | 0.004 |
| code | add_comments | 4421 | Scorer (transformer) | 0.835 | 0.578 | 0.477 | 0.983 | 0.015 | 0.971 |
| code | add_comments | 4421 | Scorer (MLP) | 0.830 | 0.600 | 0.443 | 0.966 | 0.013 | 0.909 |
| code | add_comments | 4421 | Scorer, no logprob | 0.782 | 0.677 | 0.334 | 0.356 | 0.016 | 0.137 |
| code | add_comments | 4421 | Encoder | 0.659 | 0.650 | 0.095 | 0.187 | 0.005 | 0.038 |
| code | add_comments | 4421 | Encoder (code+json) | 0.680 | 0.662 | 0.125 | 0.214 | 0.010 | 0.041 |
| code | reformat | 2592 | KGW | 0.748 | 0.723 | 0.248 | 0.215 | 0.012 | 0.015 |
| code | reformat | 2592 | SWEET | 0.832 | 0.812 | 0.415 | 0.379 | 0.010 | 0.006 |
| code | reformat | 2592 | Entropy-weighted | 0.840 | 0.816 | 0.456 | 0.399 | 0.013 | 0.012 |
| code | reformat | 2592 | Scorer (transformer) | 0.858 | 0.736 | 0.547 | 0.685 | 0.016 | 0.333 |
| code | reformat | 2592 | Scorer (MLP) | 0.853 | 0.764 | 0.503 | 0.618 | 0.012 | 0.234 |
| code | reformat | 2592 | Scorer, no logprob | 0.798 | 0.779 | 0.369 | 0.331 | 0.019 | 0.022 |
| code | reformat | 2592 | Encoder | 0.669 | 0.654 | 0.098 | 0.090 | 0.005 | 0.005 |
| code | reformat | 2592 | Encoder (code+json) | 0.698 | 0.685 | 0.134 | 0.102 | 0.013 | 0.003 |
| code | rename | 4145 | KGW | 0.719 | 0.651 | 0.200 | 0.196 | 0.011 | 0.055 |
| code | rename | 4145 | SWEET | 0.803 | 0.728 | 0.348 | 0.253 | 0.008 | 0.021 |
| code | rename | 4145 | Entropy-weighted | 0.810 | 0.738 | 0.386 | 0.267 | 0.012 | 0.017 |
| code | rename | 4145 | Scorer (transformer) | 0.828 | 0.587 | 0.452 | 0.980 | 0.015 | 0.966 |
| code | rename | 4145 | Scorer (MLP) | 0.823 | 0.615 | 0.420 | 0.954 | 0.014 | 0.912 |
| code | rename | 4145 | Scorer, no logprob | 0.774 | 0.705 | 0.307 | 0.234 | 0.015 | 0.016 |
| code | rename | 4145 | Encoder | 0.645 | 0.643 | 0.071 | 0.070 | 0.004 | 0.003 |
| code | rename | 4145 | Encoder (code+json) | 0.669 | 0.660 | 0.095 | 0.090 | 0.009 | 0.010 |
| code | strip_comments | 1867 | KGW | 0.764 | 0.694 | 0.277 | 0.196 | 0.013 | 0.015 |
| code | strip_comments | 1867 | SWEET | 0.856 | 0.765 | 0.445 | 0.313 | 0.006 | 0.014 |
| code | strip_comments | 1867 | Entropy-weighted | 0.856 | 0.772 | 0.482 | 0.363 | 0.012 | 0.019 |
| code | strip_comments | 1867 | Scorer (transformer) | 0.854 | 0.628 | 0.542 | 0.938 | 0.020 | 0.899 |
| code | strip_comments | 1867 | Scorer (MLP) | 0.851 | 0.617 | 0.506 | 0.909 | 0.015 | 0.822 |
| code | strip_comments | 1867 | Scorer, no logprob | 0.814 | 0.739 | 0.410 | 0.318 | 0.014 | 0.020 |
| code | strip_comments | 1867 | Encoder | 0.684 | 0.647 | 0.113 | 0.117 | 0.004 | 0.013 |
| code | strip_comments | 1867 | Encoder (code+json) | 0.706 | 0.658 | 0.149 | 0.158 | 0.009 | 0.045 |
| json | reorder_keys | 1308 | KGW | 0.602 | 0.585 | 0.081 | 0.080 | 0.025 | 0.028 |
| json | reorder_keys | 1308 | SWEET | 0.705 | 0.648 | 0.210 | 0.144 | 0.028 | 0.025 |
| json | reorder_keys | 1308 | Entropy-weighted | 0.716 | 0.660 | 0.210 | 0.171 | 0.015 | 0.028 |
| json | reorder_keys | 1308 | Scorer (transformer) | 0.736 | 0.553 | 0.235 | 0.833 | 0.003 | 0.774 |
| json | reorder_keys | 1308 | Scorer (MLP) | 0.730 | 0.578 | 0.192 | 0.603 | 0.009 | 0.504 |
| json | reorder_keys | 1308 | Scorer, no logprob | 0.697 | 0.644 | 0.119 | 0.089 | 0.015 | 0.007 |
| json | reorder_keys | 1308 | Encoder | 0.494 | 0.503 | 0.033 | 0.000 | 0.055 | 0.000 |
| json | reorder_keys | 1308 | Encoder (code+json) | 0.541 | 0.518 | 0.014 | 0.009 | 0.000 | 0.000 |
| json | whitespace | 1350 | KGW | 0.600 | 0.563 | 0.078 | 0.029 | 0.025 | 0.012 |
| json | whitespace | 1350 | SWEET | 0.703 | 0.588 | 0.207 | 0.094 | 0.027 | 0.027 |
| json | whitespace | 1350 | Entropy-weighted | 0.715 | 0.595 | 0.207 | 0.081 | 0.016 | 0.026 |
| json | whitespace | 1350 | Scorer (transformer) | 0.734 | 0.520 | 0.233 | 0.976 | 0.003 | 0.975 |
| json | whitespace | 1350 | Scorer (MLP) | 0.730 | 0.538 | 0.191 | 0.891 | 0.009 | 0.860 |
| json | whitespace | 1350 | Scorer, no logprob | 0.694 | 0.567 | 0.122 | 0.035 | 0.017 | 0.019 |
| json | whitespace | 1350 | Encoder | 0.496 | 0.526 | 0.032 | 0.000 | 0.053 | 0.000 |
| json | whitespace | 1350 | Encoder (code+json) | 0.542 | 0.508 | 0.014 | 0.749 | 0.000 | 0.751 |
