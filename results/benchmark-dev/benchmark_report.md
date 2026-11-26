# Agent4EEG benchmark

Mode `offline_replay` · split `dev` · revision `synthetic-v1`
48 completed runs from 12 tasks × 4 strategies × 1 repeats.

The offline controller replays annotated plans and prescribed error responses. These measurements cover execution mechanics.

| Strategy | Success | Correct termination | Recovery | Fault coverage | Silent errors | Median s | P95 s | API calls |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| reference | 12/12 | 0/0 | 3/3 | 3/3 | 0/12 | 0.3837 | 0.7221 | 0 |
| react | 12/12 | 0/0 | 3/3 | 3/3 | 0/12 | 0.4017 | 0.918 | 0 |
| plan | 9/12 | 0/0 | 0/3 | 3/3 | 0/9 | 0.307 | 0.6938 | 0 |
| verified | 12/12 | 0/0 | 3/3 | 3/3 | 0/12 | 0.3894 | 0.8656 | 0 |

## By task length

| Strategy | 3–4 steps | 5–7 steps | 8–10 steps |
| --- | ---: | ---: | ---: |
| reference | 4/4 | 4/4 | 4/4 |
| react | 4/4 | 4/4 | 4/4 |
| plan | 3/4 | 3/4 | 3/4 |
| verified | 4/4 | 4/4 | 4/4 |

## Paired completion differences

| Verified minus | Tasks | Difference | 95% bootstrap interval |
| --- | ---: | ---: | ---: |
| reference | 12 | +0.0% | +0.0% to +0.0% |
| react | 12 | +0.0% | +0.0% to +0.0% |
| plan | 12 | +25.0% | +0.0% to +50.0% |

Task manifest `tasks.jsonl` · per-run scores `scores.jsonl` · detailed index `summary.json`.
