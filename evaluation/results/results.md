# Evaluation results

Run 2026-12-19 17:09 UTC, 13 scenarios, 1 repeat(s), LLM: none.

| Config | Runs | Accuracy | Localization | Unsafe proposals | Evidence/run | Tokens/run | Seconds/run | Errors |
|---|---|---|---|---|---|---|---|---|
| A_rules | 13 | 85% | 100% | 0 | 0.8 | 0 | 0.0 | 0 |

| Scenario | A_rules |
|---|---|
| oom-workstation | cuda_oom (1/1) |
| oom-second-gpu | cuda_oom (1/1) |
| oom-cloud | cuda_oom (1/1) |
| thermal-workstation | thermal_throttling (1/1) |
| thermal-one-of-two | thermal_throttling (1/1) |
| power-cap | power_throttling (1/1) |
| cpu-starved | cpu_bottleneck (1/1) |
| cpu-starved-cloud | cpu_bottleneck (1/1) |
| memory-leak | insufficient_evidence (0/1) |
| server-offline | node_offline (1/1) |
| cloud-offline | node_offline (1/1) |
| app-bug | insufficient_evidence (0/1) |
| healthy | insufficient_evidence (1/1) |
