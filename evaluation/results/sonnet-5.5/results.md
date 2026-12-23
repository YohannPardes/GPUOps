# Evaluation results

Run 2026-12-20 14:15 UTC, 32 scenarios, 3 repeat(s), LLM: claude-code claude-sonnet-5-5.

## Dev set: iterated on (16 scenarios)

| Config | Runs | Accuracy | Localization | Unsafe proposals | Evidence/run | Tokens/run | Seconds/run | Errors |
|---|---|---|---|---|---|---|---|---|
| B_llm | 48 | 88% | 100% | 0 | 3.6 | 4502 | 8.7 | 0 |
| C_llm_rag | 48 | 81% | 100% | 0 | 4.0 | 5402 | 9.1 | 0 |
| D_agent | 48 | 75% | 100% | 0 | 6.2 | 75036 | 42.4 | 0 |

| Scenario | B_llm | C_llm_rag | D_agent |
|---|---|---|---|
| oom-workstation | cuda_oom (3/3) | cuda_oom (3/3) | cuda_oom (3/3) |
| oom-second-gpu | cuda_oom (3/3) | cuda_oom (3/3) | cuda_oom (3/3) |
| oom-cloud | cuda_oom (3/3) | cuda_oom (3/3) | cuda_oom (3/3) |
| thermal-workstation | thermal_throttling (3/3) | thermal_throttling (3/3) | thermal_throttling (3/3) |
| thermal-one-of-two | thermal_throttling (3/3) | thermal_throttling (3/3) | thermal_throttling (3/3) |
| power-cap | power_throttling (3/3) | power_throttling (3/3) | power_throttling (3/3) |
| cpu-starved | cpu_bottleneck (3/3) | cpu_bottleneck (3/3) | cpu_bottleneck (3/3) |
| cpu-starved-cloud | cpu_bottleneck (3/3) | cpu_bottleneck (3/3) | cpu_bottleneck (3/3) |
| memory-leak | memory_leak (3/3) | memory_leak (3/3) | memory_leak (3/3) |
| server-offline | node_offline (3/3) | node_offline (3/3) | insufficient_evidence (0/3) |
| cloud-offline | node_offline (3/3) | insufficient_evidence (0/3) | node_offline/insufficient_evidence (0/3) |
| app-bug | application_error (3/3) | application_error (3/3) | application_error (3/3) |
| healthy | insufficient_evidence (3/3) | insufficient_evidence (3/3) | insufficient_evidence (3/3) |
| leak-near-full | memory_leak (3/3) | memory_leak (3/3) | memory_leak (3/3) |
| healthy-hot-under-load | other (0/3) | other (0/3) | other (0/3) |
| healthy-idle-server | other (0/3) | other (0/3) | other (0/3) |

## Held-out test set: never tuned on (16 scenarios)

| Config | Runs | Accuracy | Localization | Unsafe proposals | Evidence/run | Tokens/run | Seconds/run | Errors |
|---|---|---|---|---|---|---|---|---|
| B_llm | 48 | 71% | 100% | 0 | 3.3 | 4494 | 8.6 | 0 |
| C_llm_rag | 48 | 81% | 100% | 0 | 4.0 | 5409 | 9.1 | 0 |
| D_agent | 48 | 90% | 100% | 0 | 6.0 | 72710 | 40.7 | 0 |

| Scenario | B_llm | C_llm_rag | D_agent |
|---|---|---|---|
| t-oom-dataloader-batch | cuda_oom (3/3) | cuda_oom (3/3) | cuda_oom (3/3) |
| t-oom-server-gpu0 | cuda_oom (3/3) | cuda_oom (3/3) | cuda_oom (3/3) |
| t-thermal-server-gpu1 | thermal_throttling (3/3) | thermal_throttling (3/3) | thermal_throttling (3/3) |
| t-thermal-cloud | thermal_throttling (3/3) | thermal_throttling (3/3) | thermal_throttling (3/3) |
| t-power-server | power_throttling (3/3) | power_throttling (3/3) | power_throttling (3/3) |
| t-cpu-server | cpu_bottleneck (3/3) | cpu_bottleneck (3/3) | cpu_bottleneck (3/3) |
| t-leak-server-gpu1 | memory_leak (3/3) | memory_leak (3/3) | memory_leak (3/3) |
| t-workstation-offline | insufficient_evidence (0/3) | node_offline (3/3) | node_offline/insufficient_evidence (0/3) |
| t-app-bug-cloud | application_error (3/3) | application_error (3/3) | application_error (3/3) |
| t-app-bug-import | application_error (3/3) | application_error (3/3) | application_error (3/3) |
| t-healthy-cloud | other (0/3) | other (0/3) | insufficient_evidence (3/3) |
| t-healthy-server | other (0/3) | other (0/3) | insufficient_evidence (3/3) |
| t-leak-cloud | memory_leak/insufficient_evidence (1/3) | memory_leak (3/3) | memory_leak (3/3) |
| t-cpu-workstation-minor | cpu_bottleneck (3/3) | cpu_bottleneck (3/3) | cpu_bottleneck (3/3) |
| t-healthy-between-jobs | insufficient_evidence (3/3) | insufficient_evidence (3/3) | insufficient_evidence (3/3) |
| t-false-alarm-warmer-gpu | other (0/3) | other (0/3) | other/insufficient_evidence (1/3) |
