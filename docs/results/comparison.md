# Comparison on the 48 test participants

Models: deepseek-v4.1-flash:cloud, glm-5.3:cloud, mistral-large-4:cloud, kimi-k3.1-pro:cloud, nemotron-3-ultra:cloud

## Totals: RMSE, MAE and R2
| system | PHQ9 RMSE | PHQ9 MAE | PHQ9 R2 | GAD7 RMSE | GAD7 MAE | GAD7 R2 |
|---|---|---|---|---|---|---|
| Training mean | 5.495 | 4.395 | -0.000 | 5.047 | 4.098 | -0.006 |
| E5-large fine-tuned | 4.419 | 3.603 | 0.353 | 4.082 | 2.945 | 0.342 |
| deepseek-v4.1-flash:cloud | 4.245 | 3.255 | 0.403 | 4.738 | 3.688 | 0.113 |
| glm-5.3:cloud | 3.971 | 3.101 | 0.478 | 4.504 | 3.326 | 0.199 |
| kimi-k3.1-pro:cloud | 4.242 | 3.265 | 0.404 | 4.806 | 3.677 | 0.088 |
| mistral-large-4:cloud | 4.172 | 3.283 | 0.424 | 4.620 | 3.709 | 0.157 |
| nemotron-3-ultra:cloud | 4.748 | 3.690 | 0.253 | 4.525 | 3.610 | 0.191 |

## RMSE before and after the coherence review
| system | stage | PHQ9 RMSE | GAD7 RMSE |
|---|---|---|---|
| deepseek-v4.1-flash:cloud | after review | 4.245 | 4.738 |
| deepseek-v4.1-flash:cloud | before review | 4.189 | 4.700 |
| glm-5.3:cloud | after review | 3.971 | 4.504 |
| glm-5.3:cloud | before review | 3.999 | 4.554 |
| kimi-k3.1-pro:cloud | after review | 4.242 | 4.806 |
| kimi-k3.1-pro:cloud | before review | 4.242 | 4.822 |
| mistral-large-4:cloud | after review | 4.172 | 4.620 |
| mistral-large-4:cloud | before review | 4.171 | 4.620 |
| nemotron-3-ultra:cloud | after review | 4.748 | 4.525 |
| nemotron-3-ultra:cloud | before review | 4.753 | 4.576 |

## Item-level MAE
| system | instrument | item_mae |
|---|---|---|
| Training mean | phq9 | 0.799 |
| deepseek-v4.1-flash:cloud | phq9 | 0.712 |
| glm-5.3:cloud | phq9 | 0.660 |
| mistral-large-4:cloud | phq9 | 0.711 |
| kimi-k3.1-pro:cloud | phq9 | 0.686 |
| nemotron-3-ultra:cloud | phq9 | 0.725 |
| Training mean | gad7 | 0.781 |
| deepseek-v4.1-flash:cloud | gad7 | 0.761 |
| glm-5.3:cloud | gad7 | 0.728 |
| mistral-large-4:cloud | gad7 | 0.787 |
| kimi-k3.1-pro:cloud | gad7 | 0.751 |
| nemotron-3-ultra:cloud | gad7 | 0.703 |

## Cost and reliability
| system | participants | degraded | agent_failures | repaired_calls | imputed_items_pct | human_review_flags | wall_s_per_participant | llm_calls | prompt_tokens | completion_tokens |
|---|---|---|---|---|---|---|---|---|---|---|
| deepseek-v4.1-flash:cloud | 48 | 0 | 0 | 43 | 40.5 | 3 | 12.0 | 283 | 659207 | 133905 |
| glm-5.3:cloud | 48 | 0 | 0 | 26 | 47.7 | 2 | 16.2 | 266 | 593066 | 96587 |
| mistral-large-4:cloud | 48 | 0 | 0 | 31 | 52.5 | 3 | 188.3 | 271 | 564909 | 747586 |
| kimi-k3.1-pro:cloud | 48 | 0 | 0 | 53 | 52.9 | 2 | 35.6 | 293 | 748120 | 130438 |
| nemotron-3-ultra:cloud | 48 | 0 | 0 | 47 | 42.7 | 3 | 72.7 | 287 | 645681 | 132672 |

## Reference check
The training mean and E5-large reproduce the values of the text-channel study.
