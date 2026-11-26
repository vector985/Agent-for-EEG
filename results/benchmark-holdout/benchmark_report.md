# Agent4EEG benchmark

Mode `offline_replay` · split `holdout` · revision `synthetic-v1`
378 completed runs from 54 tasks × 7 strategies × 1 repeats.

The offline controller replays annotated plans and prescribed error responses. These measurements cover execution mechanics.

| Strategy | Success | Correct termination | Recovery | Fault coverage | Silent errors | Median s | P95 s | API calls |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| reference | 48/48 | 6/6 | 12/12 | 12/12 | 0/48 | 0.2732 | 0.5779 | 0 |
| react | 39/48 | 6/6 | 3/12 | 12/12 | 3/42 | 0.3728 | 0.6795 | 0 |
| plan | 36/48 | 6/6 | 0/12 | 12/12 | 3/39 | 0.2448 | 0.4737 | 0 |
| verified | 48/48 | 6/6 | 12/12 | 12/12 | 0/48 | 0.4063 | 0.7919 | 0 |
| no-validation | 45/48 | 6/6 | 9/12 | 12/12 | 3/48 | 0.3851 | 0.7336 | 0 |
| no-checkpoint | 42/48 | 6/6 | 6/12 | 12/12 | 0/42 | 0.3918 | 0.7294 | 0 |
| no-replanning | 42/48 | 6/6 | 6/12 | 12/12 | 0/42 | 0.3882 | 0.7586 | 0 |

## By task length

| Strategy | 3–4 steps | 5–7 steps | 8–10 steps |
| --- | ---: | ---: | ---: |
| reference | 16/16 | 16/16 | 16/16 |
| react | 13/16 | 13/16 | 13/16 |
| plan | 12/16 | 12/16 | 12/16 |
| verified | 16/16 | 16/16 | 16/16 |
| no-validation | 15/16 | 15/16 | 15/16 |
| no-checkpoint | 14/16 | 14/16 | 14/16 |
| no-replanning | 14/16 | 14/16 | 14/16 |

## Paired completion differences

| Verified minus | Tasks | Difference | 95% bootstrap interval |
| --- | ---: | ---: | ---: |
| reference | 48 | +0.0% | +0.0% to +0.0% |
| react | 48 | +18.8% | +8.3% to +31.2% |
| plan | 48 | +25.0% | +12.5% to +37.5% |
| no-validation | 48 | +6.2% | +0.0% to +12.5% |
| no-checkpoint | 48 | +12.5% | +4.2% to +22.9% |
| no-replanning | 48 | +12.5% | +4.2% to +22.9% |

Task manifest `tasks.jsonl` · per-run scores `scores.jsonl` · detailed index `summary.json`.
