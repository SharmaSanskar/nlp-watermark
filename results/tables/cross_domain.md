# Scorer trained on one domain, tested on another (seen keys)

| test domain | scorer trained on | AUC | TPR @ 1% FPR |
|---|---|---|---|
| code | code | 0.849 | 0.485 |
| code | json | 0.812 | 0.391 |
| code | prose | 0.796 | 0.347 |
| json | json | 0.740 | 0.242 |
| json | code | 0.728 | 0.227 |
| json | prose | 0.663 | 0.147 |
| prose | prose | 0.974 | 0.778 |
| prose | code | 0.908 | 0.603 |
| prose | json | 0.877 | 0.567 |
