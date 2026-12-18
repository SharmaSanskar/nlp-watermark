# Accuracy, precision, recall and F1 at the 1% FPR threshold (picked on validation)

| domain | test set | detector | accuracy | precision | recall | F1 |
|---|---|---|---|---|---|---|
| code | seen keys | KGW | 0.615 | 0.970 | 0.238 | 0.382 |
| code | unseen keys | KGW | 0.608 | 0.900 | 0.243 | 0.382 |
| code | seen keys | SWEET | 0.684 | 0.975 | 0.377 | 0.543 |
| code | unseen keys | SWEET | 0.689 | 0.977 | 0.388 | 0.555 |
| code | seen keys | Entropy-weighted | 0.698 | 0.966 | 0.410 | 0.576 |
| code | unseen keys | Entropy-weighted | 0.711 | 0.977 | 0.431 | 0.599 |
| code | seen keys | Scorer (transformer) | 0.736 | 0.974 | 0.485 | 0.647 |
| code | unseen keys | Scorer (transformer) | 0.729 | 0.962 | 0.478 | 0.638 |
| code | seen keys | Scorer (MLP) | 0.718 | 0.971 | 0.449 | 0.614 |
| code | unseen keys | Scorer (MLP) | 0.716 | 0.973 | 0.445 | 0.611 |
| code | seen keys | Scorer, no logprob | 0.663 | 0.954 | 0.343 | 0.505 |
| code | unseen keys | Scorer, no logprob | 0.660 | 0.958 | 0.335 | 0.496 |
| code | seen keys | Encoder | 0.562 | 0.956 | 0.130 | 0.228 |
| code | unseen keys | Encoder | 0.525 | 0.923 | 0.054 | 0.102 |
| code | seen keys | Encoder (code+json) | 0.583 | 0.962 | 0.172 | 0.292 |
| code | unseen keys | Encoder (code+json) | 0.525 | 0.817 | 0.065 | 0.121 |
| json | seen keys | KGW | 0.532 | 0.754 | 0.096 | 0.170 |
| json | unseen keys | KGW | 0.540 | 0.900 | 0.090 | 0.164 |
| json | seen keys | SWEET | 0.584 | 0.880 | 0.196 | 0.320 |
| json | unseen keys | SWEET | 0.612 | 0.885 | 0.257 | 0.398 |
| json | seen keys | Entropy-weighted | 0.594 | 0.947 | 0.200 | 0.330 |
| json | unseen keys | Entropy-weighted | 0.615 | 0.926 | 0.250 | 0.394 |
| json | seen keys | Scorer (transformer) | 0.620 | 0.991 | 0.242 | 0.389 |
| json | unseen keys | Scorer (transformer) | 0.623 | 0.987 | 0.250 | 0.399 |
| json | seen keys | Scorer (MLP) | 0.594 | 0.967 | 0.196 | 0.325 |
| json | unseen keys | Scorer (MLP) | 0.595 | 0.952 | 0.200 | 0.331 |
| json | seen keys | Scorer, no logprob | 0.549 | 0.978 | 0.100 | 0.181 |
| json | unseen keys | Scorer, no logprob | 0.565 | 0.820 | 0.167 | 0.277 |
| json | seen keys | Encoder | 0.498 | 0.488 | 0.091 | 0.154 |
| json | unseen keys | Encoder | 0.488 | 0.431 | 0.073 | 0.125 |
| json | seen keys | Encoder (code+json) | 0.519 | 1.000 | 0.038 | 0.073 |
| json | unseen keys | Encoder (code+json) | 0.507 | 1.000 | 0.013 | 0.026 |
| prose | seen keys | KGW | 0.902 | 0.991 | 0.812 | 0.893 |
| prose | unseen keys | KGW | 0.891 | 0.973 | 0.804 | 0.881 |
| prose | seen keys | SWEET | 0.917 | 0.993 | 0.840 | 0.910 |
| prose | unseen keys | SWEET | 0.911 | 0.979 | 0.840 | 0.904 |
| prose | seen keys | Entropy-weighted | 0.919 | 0.991 | 0.846 | 0.913 |
| prose | unseen keys | Entropy-weighted | 0.920 | 0.987 | 0.851 | 0.914 |
| prose | seen keys | Scorer (transformer) | 0.883 | 0.985 | 0.778 | 0.869 |
| prose | unseen keys | Scorer (transformer) | 0.868 | 0.991 | 0.742 | 0.849 |
| prose | seen keys | Scorer (MLP) | 0.796 | 0.993 | 0.596 | 0.744 |
| prose | unseen keys | Scorer (MLP) | 0.783 | 1.000 | 0.567 | 0.723 |
| prose | seen keys | Scorer, no logprob | 0.827 | 0.982 | 0.665 | 0.793 |
| prose | unseen keys | Scorer, no logprob | 0.826 | 0.990 | 0.658 | 0.790 |
| prose | seen keys | Encoder | 0.593 | 0.950 | 0.196 | 0.324 |
| prose | unseen keys | Encoder | 0.578 | 0.938 | 0.167 | 0.283 |
