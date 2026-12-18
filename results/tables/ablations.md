# Scorer ablations and size search (validation AUC)

| domain | variant | arch | features | params | val AUC |
|---|---|---|---|---|---|
| code | full | transformer | entropy, logprob, green, position, top5_mass, token_type | 134305 | 0.845 |
| code | full | mlp | entropy, logprob, green, position, top5_mass, token_type | 100513 | 0.844 |
| code | no_green | transformer | entropy, logprob, position, top5_mass, token_type | 134241 | 0.764 |
| code | no_green | mlp | entropy, logprob, position, top5_mass, token_type | 100449 | 0.770 |
| code | no_entropy | transformer | logprob, green, position, top5_mass, token_type | 134241 | 0.834 |
| code | no_entropy | mlp | logprob, green, position, top5_mass, token_type | 100449 | 0.842 |
| code | no_token_type | transformer | entropy, logprob, green, position, top5_mass | 133185 | 0.862 |
| code | no_token_type | mlp | entropy, logprob, green, position, top5_mass | 99393 | 0.847 |
| code | no_logprob | transformer | entropy, green, position, top5_mass, token_type | 134241 | 0.803 |
| code | no_logprob | mlp | entropy, green, position, top5_mass, token_type | 100449 | 0.799 |
| code | size d=64 L=2 | transformer | all | 134305 | 0.844 |
| code | size d=64 L=3 | transformer | all | 184289 | 0.842 |
| code | size d=128 L=2 | transformer | all | 333537 | 0.838 |
| code | size d=128 L=3 | transformer | all | 466017 | 0.837 |
| code | size d=256 L=2 | transformer | all | 928609 | 0.836 |
| code | size d=256 L=3 | transformer | all | 1324385 | 0.821 |
| json | full | transformer | entropy, logprob, green, position, top5_mass, token_type | 466017 | 0.745 |
| json | full | mlp | entropy, logprob, green, position, top5_mass, token_type | 266337 | 0.746 |
| json | no_green | transformer | entropy, logprob, position, top5_mass, token_type | 465889 | 0.646 |
| json | no_green | mlp | entropy, logprob, position, top5_mass, token_type | 266209 | 0.640 |
| json | no_entropy | transformer | logprob, green, position, top5_mass, token_type | 465889 | 0.733 |
| json | no_entropy | mlp | logprob, green, position, top5_mass, token_type | 266209 | 0.712 |
| json | no_token_type | transformer | entropy, logprob, green, position, top5_mass | 463873 | 0.755 |
| json | no_token_type | mlp | entropy, logprob, green, position, top5_mass | 264193 | 0.752 |
| json | no_logprob | transformer | entropy, green, position, top5_mass, token_type | 465889 | 0.714 |
| json | no_logprob | mlp | entropy, green, position, top5_mass, token_type | 266209 | 0.724 |
| json | size d=64 L=2 | transformer | all | 134305 | 0.748 |
| json | size d=64 L=3 | transformer | all | 184289 | 0.742 |
| json | size d=128 L=2 | transformer | all | 333537 | 0.741 |
| json | size d=128 L=3 | transformer | all | 466017 | 0.750 |
| json | size d=256 L=2 | transformer | all | 928609 | 0.744 |
| json | size d=256 L=3 | transformer | all | 1324385 | 0.744 |
| prose | full | transformer | entropy, logprob, green, position, top5_mass, token_type | 184289 | 0.979 |
| prose | full | mlp | entropy, logprob, green, position, top5_mass, token_type | 133601 | 0.935 |
| prose | no_green | transformer | entropy, logprob, position, top5_mass, token_type | 184225 | 0.837 |
| prose | no_green | mlp | entropy, logprob, position, top5_mass, token_type | 133537 | 0.827 |
| prose | no_entropy | transformer | logprob, green, position, top5_mass, token_type | 184225 | 0.976 |
| prose | no_entropy | mlp | logprob, green, position, top5_mass, token_type | 133537 | 0.933 |
| prose | no_token_type | transformer | entropy, logprob, green, position, top5_mass | 183169 | 0.979 |
| prose | no_token_type | mlp | entropy, logprob, green, position, top5_mass | 132481 | 0.937 |
| prose | no_logprob | transformer | entropy, green, position, top5_mass, token_type | 184225 | 0.967 |
| prose | no_logprob | mlp | entropy, green, position, top5_mass, token_type | 133537 | 0.905 |
| prose | size d=64 L=2 | transformer | all | 134305 | 0.976 |
| prose | size d=64 L=3 | transformer | all | 184289 | 0.978 |
| prose | size d=128 L=2 | transformer | all | 333537 | 0.975 |
| prose | size d=128 L=3 | transformer | all | 466017 | 0.975 |
| prose | size d=256 L=2 | transformer | all | 928609 | 0.978 |
| prose | size d=256 L=3 | transformer | all | 1324385 | 0.971 |
