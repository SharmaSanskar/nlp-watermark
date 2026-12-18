# False positives on human-written text (1% FPR threshold)

| domain | detector | n human | FPR on human text | FPR on model unwatermarked | human FPR before fence fix |
|---|---|---|---|---|---|
| code | KGW | 890 | 0.021 | 0.007 | 0.024 |
| code | SWEET | 890 | 0.012 | 0.010 | 0.016 |
| code | Entropy-weighted | 890 | 0.020 | 0.014 | 0.019 |
| code | Scorer (transformer) | 890 | 0.719 | 0.013 | 0.926 |
| code | Scorer (MLP) | 890 | 0.653 | 0.013 | 0.916 |
| code | Scorer, no logprob | 890 | 0.033 | 0.016 |  |
| code | Encoder | 890 | 0.000 | 0.006 | 0.000 |
| code | Encoder (code+json) | 890 | 0.000 | 0.007 | 0.000 |
| prose | KGW | 450 | 0.007 | 0.007 |  |
| prose | SWEET | 450 | 0.011 | 0.006 |  |
| prose | Entropy-weighted | 450 | 0.011 | 0.007 |  |
| prose | Scorer (transformer) | 450 | 0.107 | 0.012 |  |
| prose | Scorer (MLP) | 450 | 0.464 | 0.004 |  |
| prose | Scorer, no logprob | 450 | 0.024 | 0.012 |  |
| prose | Encoder | 450 | 0.044 | 0.010 |  |
