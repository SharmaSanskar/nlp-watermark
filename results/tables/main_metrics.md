# AUC and TPR at fixed FPR (thresholds picked on validation)

| domain | test set | detector | AUC | AUC 95% CI | TPR @ 0.1% FPR | TPR @ 1.0% FPR | actual FPR (target 1%) | TPR @ 5.0% FPR |
|---|---|---|---|---|---|---|---|---|
| code | seen keys | KGW | 0.737 | 0.717-0.755 | 0.155 | 0.238 | 0.007 | 0.332 |
| code | unseen keys | KGW | 0.722 | 0.698-0.746 | 0.148 | 0.243 | 0.027 | 0.334 |
| code | seen keys | SWEET | 0.822 | 0.806-0.837 | 0.275 | 0.377 | 0.010 | 0.541 |
| code | unseen keys | SWEET | 0.802 | 0.780-0.823 | 0.278 | 0.388 | 0.009 | 0.542 |
| code | seen keys | Entropy-weighted | 0.828 | 0.812-0.843 | 0.304 | 0.410 | 0.014 | 0.545 |
| code | unseen keys | Entropy-weighted | 0.808 | 0.788-0.830 | 0.301 | 0.431 | 0.010 | 0.543 |
| code | seen keys | Scorer (transformer) | 0.849 | 0.834-0.863 | 0.355 | 0.485 | 0.013 | 0.566 |
| code | unseen keys | Scorer (transformer) | 0.818 | 0.797-0.839 | 0.351 | 0.478 | 0.019 | 0.546 |
| code | seen keys | Scorer (MLP) | 0.842 | 0.826-0.857 | 0.394 | 0.449 | 0.013 | 0.563 |
| code | unseen keys | Scorer (MLP) | 0.815 | 0.794-0.836 | 0.381 | 0.445 | 0.012 | 0.557 |
| code | seen keys | Scorer, no logprob | 0.798 | 0.781-0.814 | 0.229 | 0.343 | 0.016 | 0.455 |
| code | unseen keys | Scorer, no logprob | 0.763 | 0.741-0.786 | 0.225 | 0.335 | 0.015 | 0.458 |
| code | seen keys | Encoder | 0.694 | 0.676-0.713 | 0.058 | 0.130 | 0.006 | 0.276 |
| code | unseen keys | Encoder | 0.612 | 0.587-0.638 | 0.006 | 0.054 | 0.004 | 0.179 |
| code | seen keys | Encoder (code+json) | 0.734 | 0.715-0.752 | 0.065 | 0.172 | 0.007 | 0.309 |
| code | unseen keys | Encoder (code+json) | 0.606 | 0.580-0.630 | 0.017 | 0.065 | 0.015 | 0.171 |
| code | seen keys | Length only | 0.588 | 0.567-0.610 | 0.000 | 0.000 | 0.000 | 0.000 |
| code | unseen keys | Length only | 0.547 | 0.519-0.574 | 0.000 | 0.000 | 0.000 | 0.000 |
| json | seen keys | KGW | 0.604 | 0.567-0.637 | 0.031 | 0.096 | 0.031 | 0.173 |
| json | unseen keys | KGW | 0.613 | 0.570-0.658 | 0.023 | 0.090 | 0.010 | 0.163 |
| json | seen keys | SWEET | 0.698 | 0.665-0.729 | 0.140 | 0.196 | 0.027 | 0.251 |
| json | unseen keys | SWEET | 0.703 | 0.663-0.743 | 0.223 | 0.257 | 0.033 | 0.357 |
| json | seen keys | Entropy-weighted | 0.697 | 0.661-0.730 | 0.087 | 0.200 | 0.011 | 0.340 |
| json | unseen keys | Entropy-weighted | 0.744 | 0.706-0.781 | 0.137 | 0.250 | 0.020 | 0.530 |
| json | seen keys | Scorer (transformer) | 0.740 | 0.707-0.771 | 0.189 | 0.242 | 0.002 | 0.324 |
| json | unseen keys | Scorer (transformer) | 0.732 | 0.694-0.773 | 0.187 | 0.250 | 0.003 | 0.313 |
| json | seen keys | Scorer (MLP) | 0.735 | 0.704-0.768 | 0.182 | 0.196 | 0.007 | 0.329 |
| json | unseen keys | Scorer (MLP) | 0.725 | 0.684-0.763 | 0.173 | 0.200 | 0.010 | 0.343 |
| json | seen keys | Scorer, no logprob | 0.702 | 0.670-0.736 | 0.024 | 0.100 | 0.002 | 0.227 |
| json | unseen keys | Scorer, no logprob | 0.689 | 0.648-0.729 | 0.060 | 0.167 | 0.037 | 0.297 |
| json | seen keys | Encoder | 0.523 | 0.488-0.558 | 0.084 | 0.091 | 0.096 | 0.129 |
| json | unseen keys | Encoder | 0.482 | 0.436-0.528 | 0.063 | 0.073 | 0.097 | 0.100 |
| json | seen keys | Encoder (code+json) | 0.572 | 0.534-0.609 | 0.038 | 0.038 | 0.000 | 0.102 |
| json | unseen keys | Encoder (code+json) | 0.531 | 0.484-0.576 | 0.013 | 0.013 | 0.000 | 0.060 |
| json | seen keys | Length only | 0.477 | 0.443-0.513 | 0.002 | 0.002 | 0.000 | 0.022 |
| json | unseen keys | Length only | 0.522 | 0.474-0.568 | 0.000 | 0.000 | 0.000 | 0.027 |
| prose | seen keys | KGW | 0.970 | 0.962-0.978 | 0.747 | 0.812 | 0.007 | 0.865 |
| prose | unseen keys | KGW | 0.967 | 0.956-0.977 | 0.738 | 0.804 | 0.022 | 0.873 |
| prose | seen keys | SWEET | 0.976 | 0.968-0.982 | 0.816 | 0.840 | 0.006 | 0.893 |
| prose | unseen keys | SWEET | 0.980 | 0.972-0.987 | 0.800 | 0.840 | 0.018 | 0.916 |
| prose | seen keys | Entropy-weighted | 0.979 | 0.973-0.985 | 0.797 | 0.846 | 0.007 | 0.904 |
| prose | unseen keys | Entropy-weighted | 0.980 | 0.973-0.987 | 0.789 | 0.851 | 0.011 | 0.907 |
| prose | seen keys | Scorer (transformer) | 0.974 | 0.967-0.981 | 0.591 | 0.778 | 0.012 | 0.904 |
| prose | unseen keys | Scorer (transformer) | 0.971 | 0.960-0.979 | 0.571 | 0.742 | 0.007 | 0.902 |
| prose | seen keys | Scorer (MLP) | 0.928 | 0.915-0.941 | 0.529 | 0.596 | 0.004 | 0.733 |
| prose | unseen keys | Scorer (MLP) | 0.935 | 0.918-0.951 | 0.516 | 0.567 | 0.000 | 0.700 |
| prose | seen keys | Scorer, no logprob | 0.967 | 0.959-0.974 | 0.523 | 0.665 | 0.012 | 0.849 |
| prose | unseen keys | Scorer, no logprob | 0.961 | 0.950-0.973 | 0.500 | 0.658 | 0.007 | 0.842 |
| prose | seen keys | Encoder | 0.696 | 0.668-0.721 | 0.136 | 0.196 | 0.010 | 0.296 |
| prose | unseen keys | Encoder | 0.719 | 0.684-0.752 | 0.124 | 0.167 | 0.011 | 0.291 |
| prose | seen keys | Length only | 0.496 | 0.483-0.509 | 0.000 | 0.000 | 0.000 | 0.000 |
| prose | unseen keys | Length only | 0.497 | 0.483-0.511 | 0.000 | 0.000 | 0.000 | 0.000 |
