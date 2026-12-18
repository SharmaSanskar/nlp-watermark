# AUC and TPR by watermark strength (test set, seen keys)

| domain | gamma | delta | detector | AUC | TPR @ 1% FPR |
|---|---|---|---|---|---|
| code | 0.250 | 0.500 | KGW | 0.566 | 0.019 |
| code | 0.250 | 0.500 | SWEET | 0.627 | 0.037 |
| code | 0.250 | 0.500 | Entropy-weighted | 0.623 | 0.045 |
| code | 0.250 | 0.500 | Scorer (transformer) | 0.662 | 0.060 |
| code | 0.250 | 0.500 | Scorer (MLP) | 0.647 | 0.026 |
| code | 0.250 | 0.500 | Scorer, no logprob | 0.621 | 0.015 |
| code | 0.250 | 0.500 | Encoder | 0.524 | 0.007 |
| code | 0.250 | 0.500 | Encoder (code+json) | 0.593 | 0.015 |
| code | 0.250 | 1.000 | KGW | 0.632 | 0.052 |
| code | 0.250 | 1.000 | SWEET | 0.728 | 0.109 |
| code | 0.250 | 1.000 | Entropy-weighted | 0.725 | 0.146 |
| code | 0.250 | 1.000 | Scorer (transformer) | 0.747 | 0.124 |
| code | 0.250 | 1.000 | Scorer (MLP) | 0.768 | 0.086 |
| code | 0.250 | 1.000 | Scorer, no logprob | 0.672 | 0.075 |
| code | 0.250 | 1.000 | Encoder | 0.574 | 0.000 |
| code | 0.250 | 1.000 | Encoder (code+json) | 0.645 | 0.026 |
| code | 0.250 | 2.000 | KGW | 0.769 | 0.169 |
| code | 0.250 | 2.000 | SWEET | 0.877 | 0.431 |
| code | 0.250 | 2.000 | Entropy-weighted | 0.893 | 0.472 |
| code | 0.250 | 2.000 | Scorer (transformer) | 0.928 | 0.573 |
| code | 0.250 | 2.000 | Scorer (MLP) | 0.924 | 0.517 |
| code | 0.250 | 2.000 | Scorer, no logprob | 0.844 | 0.288 |
| code | 0.250 | 2.000 | Encoder | 0.737 | 0.075 |
| code | 0.250 | 2.000 | Encoder (code+json) | 0.764 | 0.127 |
| code | 0.250 | 4.000 | KGW | 0.963 | 0.764 |
| code | 0.250 | 4.000 | SWEET | 0.989 | 0.951 |
| code | 0.250 | 4.000 | Entropy-weighted | 0.991 | 0.963 |
| code | 0.250 | 4.000 | Scorer (transformer) | 0.998 | 0.981 |
| code | 0.250 | 4.000 | Scorer (MLP) | 0.999 | 0.978 |
| code | 0.250 | 4.000 | Scorer, no logprob | 0.989 | 0.876 |
| code | 0.250 | 4.000 | Encoder | 0.955 | 0.536 |
| code | 0.250 | 4.000 | Encoder (code+json) | 0.964 | 0.640 |
| code | 0.500 | 2.000 | KGW | 0.759 | 0.187 |
| code | 0.500 | 2.000 | SWEET | 0.903 | 0.356 |
| code | 0.500 | 2.000 | Entropy-weighted | 0.917 | 0.427 |
| code | 0.500 | 2.000 | Scorer (transformer) | 0.916 | 0.685 |
| code | 0.500 | 2.000 | Scorer (MLP) | 0.898 | 0.640 |
| code | 0.500 | 2.000 | Scorer, no logprob | 0.863 | 0.461 |
| code | 0.500 | 2.000 | Encoder | 0.671 | 0.030 |
| code | 0.500 | 2.000 | Encoder (code+json) | 0.703 | 0.052 |
| json | 0.250 | 0.500 | KGW | 0.518 | 0.022 |
| json | 0.250 | 0.500 | SWEET | 0.611 | 0.033 |
| json | 0.250 | 0.500 | Entropy-weighted | 0.614 | 0.056 |
| json | 0.250 | 0.500 | Scorer (transformer) | 0.606 | 0.011 |
| json | 0.250 | 0.500 | Scorer (MLP) | 0.616 | 0.000 |
| json | 0.250 | 0.500 | Scorer, no logprob | 0.600 | 0.044 |
| json | 0.250 | 0.500 | Encoder | 0.509 | 0.122 |
| json | 0.250 | 0.500 | Encoder (code+json) | 0.527 | 0.000 |
| json | 0.250 | 1.000 | KGW | 0.538 | 0.022 |
| json | 0.250 | 1.000 | SWEET | 0.580 | 0.100 |
| json | 0.250 | 1.000 | Entropy-weighted | 0.588 | 0.111 |
| json | 0.250 | 1.000 | Scorer (transformer) | 0.620 | 0.078 |
| json | 0.250 | 1.000 | Scorer (MLP) | 0.596 | 0.033 |
| json | 0.250 | 1.000 | Scorer, no logprob | 0.576 | 0.011 |
| json | 0.250 | 1.000 | Encoder | 0.531 | 0.100 |
| json | 0.250 | 1.000 | Encoder (code+json) | 0.548 | 0.000 |
| json | 0.250 | 2.000 | KGW | 0.624 | 0.033 |
| json | 0.250 | 2.000 | SWEET | 0.725 | 0.144 |
| json | 0.250 | 2.000 | Entropy-weighted | 0.723 | 0.167 |
| json | 0.250 | 2.000 | Scorer (transformer) | 0.761 | 0.211 |
| json | 0.250 | 2.000 | Scorer (MLP) | 0.766 | 0.133 |
| json | 0.250 | 2.000 | Scorer, no logprob | 0.732 | 0.067 |
| json | 0.250 | 2.000 | Encoder | 0.549 | 0.089 |
| json | 0.250 | 2.000 | Encoder (code+json) | 0.565 | 0.000 |
| json | 0.250 | 4.000 | KGW | 0.741 | 0.233 |
| json | 0.250 | 4.000 | SWEET | 0.844 | 0.556 |
| json | 0.250 | 4.000 | Entropy-weighted | 0.855 | 0.544 |
| json | 0.250 | 4.000 | Scorer (transformer) | 0.939 | 0.689 |
| json | 0.250 | 4.000 | Scorer (MLP) | 0.927 | 0.622 |
| json | 0.250 | 4.000 | Scorer, no logprob | 0.879 | 0.267 |
| json | 0.250 | 4.000 | Encoder | 0.539 | 0.100 |
| json | 0.250 | 4.000 | Encoder (code+json) | 0.652 | 0.178 |
| json | 0.500 | 2.000 | KGW | 0.610 | 0.167 |
| json | 0.500 | 2.000 | SWEET | 0.732 | 0.144 |
| json | 0.500 | 2.000 | Entropy-weighted | 0.723 | 0.122 |
| json | 0.500 | 2.000 | Scorer (transformer) | 0.758 | 0.222 |
| json | 0.500 | 2.000 | Scorer (MLP) | 0.790 | 0.189 |
| json | 0.500 | 2.000 | Scorer, no logprob | 0.725 | 0.111 |
| json | 0.500 | 2.000 | Encoder | 0.489 | 0.044 |
| json | 0.500 | 2.000 | Encoder (code+json) | 0.571 | 0.011 |
| prose | 0.250 | 0.500 | KGW | 0.877 | 0.237 |
| prose | 0.250 | 0.500 | SWEET | 0.886 | 0.281 |
| prose | 0.250 | 0.500 | Entropy-weighted | 0.900 | 0.326 |
| prose | 0.250 | 0.500 | Scorer (transformer) | 0.908 | 0.126 |
| prose | 0.250 | 0.500 | Scorer (MLP) | 0.807 | 0.000 |
| prose | 0.250 | 0.500 | Scorer, no logprob | 0.872 | 0.096 |
| prose | 0.250 | 0.500 | Encoder | 0.530 | 0.000 |
| prose | 0.250 | 1.000 | KGW | 0.983 | 0.852 |
| prose | 0.250 | 1.000 | SWEET | 0.996 | 0.941 |
| prose | 0.250 | 1.000 | Entropy-weighted | 0.996 | 0.933 |
| prose | 0.250 | 1.000 | Scorer (transformer) | 0.987 | 0.785 |
| prose | 0.250 | 1.000 | Scorer (MLP) | 0.959 | 0.119 |
| prose | 0.250 | 1.000 | Scorer, no logprob | 0.978 | 0.489 |
| prose | 0.250 | 1.000 | Encoder | 0.525 | 0.007 |
| prose | 0.250 | 2.000 | KGW | 0.999 | 0.978 |
| prose | 0.250 | 2.000 | SWEET | 0.999 | 0.985 |
| prose | 0.250 | 2.000 | Entropy-weighted | 0.999 | 0.978 |
| prose | 0.250 | 2.000 | Scorer (transformer) | 0.994 | 0.978 |
| prose | 0.250 | 2.000 | Scorer (MLP) | 0.996 | 0.956 |
| prose | 0.250 | 2.000 | Scorer, no logprob | 0.991 | 0.748 |
| prose | 0.250 | 2.000 | Encoder | 0.704 | 0.104 |
| prose | 0.250 | 4.000 | KGW | 1.000 | 1.000 |
| prose | 0.250 | 4.000 | SWEET | 1.000 | 1.000 |
| prose | 0.250 | 4.000 | Entropy-weighted | 1.000 | 1.000 |
| prose | 0.250 | 4.000 | Scorer (transformer) | 1.000 | 1.000 |
| prose | 0.250 | 4.000 | Scorer (MLP) | 1.000 | 1.000 |
| prose | 0.250 | 4.000 | Scorer, no logprob | 1.000 | 1.000 |
| prose | 0.250 | 4.000 | Encoder | 0.985 | 0.807 |
| prose | 0.500 | 2.000 | KGW | 1.000 | 0.993 |
| prose | 0.500 | 2.000 | SWEET | 0.999 | 0.993 |
| prose | 0.500 | 2.000 | Entropy-weighted | 1.000 | 0.993 |
| prose | 0.500 | 2.000 | Scorer (transformer) | 1.000 | 1.000 |
| prose | 0.500 | 2.000 | Scorer (MLP) | 0.986 | 0.904 |
| prose | 0.500 | 2.000 | Scorer, no logprob | 0.999 | 0.993 |
| prose | 0.500 | 2.000 | Encoder | 0.722 | 0.059 |
