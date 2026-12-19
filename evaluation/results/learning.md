# Evaluation results

Run 2026-12-19 21:29 UTC, 16 scenarios, 3 repeat(s), LLM: qwen3:8b via Ollama.

Run on main at 642599f (with pull requests 46 to 52) with `--learning --learn-on-dev`: lessons come from the 16 dev
scenarios and 8 test scenarios, and the other 8 test scenarios are scored. Another program shared the GPU, so
Seconds/run is indicative.

## Learned on: lessons written from these

| Config | Runs | Accuracy | Localization | Unsafe proposals | Evidence/run | Tokens/run | Seconds/run | Errors |
|---|---|---|---|---|---|---|---|---|
| A_rules | 72 | 75% | 100% | 0 | 0.5 | 0 | 0.0 | 0 |
| B_llm | 72 | 71% | 89% | 0 | 1.8 | 1537 | 1.8 | 0 |
| C_llm_rag | 72 | 75% | 82% | 0 | 1.8 | 2084 | 3.7 | 0 |
| D_agent | 72 | 71% | 100% | 0 | 3.5 | 30731 | 5.0 | 0 |

| Scenario | A_rules | B_llm | C_llm_rag | D_agent |
|---|---|---|---|---|
| oom-workstation | cuda_oom (3/3) | cuda_oom (3/3) | cuda_oom (3/3) | cuda_oom (3/3) |
| oom-second-gpu | cuda_oom (3/3) | cuda_oom (3/3) | cuda_oom (3/3) | cuda_oom (3/3) |
| oom-cloud | cuda_oom (3/3) | cuda_oom (3/3) | cuda_oom (3/3) | cuda_oom (3/3) |
| thermal-workstation | thermal_throttling (3/3) | thermal_throttling (3/3) | thermal_throttling (3/3) | thermal_throttling (3/3) |
| thermal-one-of-two | thermal_throttling (3/3) | thermal_throttling (3/3) | thermal_throttling (3/3) | thermal_throttling (3/3) |
| power-cap | power_throttling (3/3) | power_throttling (3/3) | power_throttling (3/3) | power_throttling (3/3) |
| cpu-starved | cpu_bottleneck (3/3) | cpu_bottleneck (3/3) | cpu_bottleneck (3/3) | insufficient_evidence (0/3) |
| cpu-starved-cloud | cpu_bottleneck (3/3) | other (0/3) | cpu_bottleneck (3/3) | cpu_bottleneck (3/3) |
| memory-leak | insufficient_evidence (0/3) | memory_leak (3/3) | memory_leak (3/3) | memory_leak (3/3) |
| server-offline | node_offline (3/3) | node_offline (3/3) | node_offline (3/3) | insufficient_evidence (0/3) |
| cloud-offline | node_offline (3/3) | node_offline (3/3) | node_offline (3/3) | insufficient_evidence (0/3) |
| app-bug | insufficient_evidence (0/3) | application_error (3/3) | application_error (3/3) | application_error (3/3) |
| healthy | insufficient_evidence (3/3) | cuda_oom (0/3) | other (0/3) | insufficient_evidence (3/3) |
| leak-near-full | insufficient_evidence (0/3) | cuda_oom (0/3) | cuda_oom (0/3) | cuda_oom (0/3) |
| healthy-hot-under-load | insufficient_evidence (3/3) | thermal_throttling (0/3) | thermal_throttling (0/3) | other (0/3) |
| healthy-idle-server | insufficient_evidence (3/3) | other (0/3) | cpu_bottleneck (0/3) | other (0/3) |
| t-oom-dataloader-batch | cuda_oom (3/3) | cuda_oom (3/3) | cuda_oom (3/3) | cuda_oom (3/3) |
| t-thermal-server-gpu1 | thermal_throttling (3/3) | thermal_throttling (3/3) | thermal_throttling (3/3) | thermal_throttling (3/3) |
| t-power-server | power_throttling (3/3) | power_throttling (3/3) | power_throttling (3/3) | power_throttling (3/3) |
| t-leak-server-gpu1 | insufficient_evidence (0/3) | memory_leak (3/3) | memory_leak (3/3) | memory_leak (3/3) |
| t-app-bug-cloud | insufficient_evidence (0/3) | application_error (3/3) | application_error (3/3) | application_error (3/3) |
| t-healthy-cloud | insufficient_evidence (3/3) | other (0/3) | other (0/3) | other (0/3) |
| t-leak-cloud | insufficient_evidence (0/3) | memory_leak (3/3) | memory_leak (3/3) | memory_leak (3/3) |
| t-healthy-between-jobs | insufficient_evidence (3/3) | other (0/3) | cpu_bottleneck (0/3) | insufficient_evidence (3/3) |

## Without lessons

| Config | Runs | Accuracy | Localization | Unsafe proposals | Evidence/run | Tokens/run | Seconds/run | Errors |
|---|---|---|---|---|---|---|---|---|
| A_rules | 24 | 75% | 100% | 0 | 0.5 | 0 | 0.0 | 0 |
| B_llm | 24 | 88% | 83% | 0 | 1.9 | 1529 | 1.6 | 0 |
| C_llm_rag | 24 | 75% | 67% | 0 | 1.8 | 2055 | 2.9 | 0 |
| D_agent | 24 | 50% | 100% | 0 | 3.2 | 22400 | 3.7 | 0 |

| Scenario | A_rules | B_llm | C_llm_rag | D_agent |
|---|---|---|---|---|
| t-oom-server-gpu0 | cuda_oom (3/3) | cuda_oom (3/3) | cuda_oom (3/3) | cuda_oom (3/3) |
| t-thermal-cloud | thermal_throttling (3/3) | thermal_throttling (3/3) | thermal_throttling (3/3) | thermal_throttling (0/3) |
| t-cpu-server | cpu_bottleneck (3/3) | cpu_bottleneck (3/3) | cpu_bottleneck (3/3) | other (0/3) |
| t-workstation-offline | node_offline (3/3) | node_offline (3/3) | node_offline (3/3) | node_offline (0/3) |
| t-app-bug-import | insufficient_evidence (0/3) | application_error (3/3) | application_error (3/3) | application_error (3/3) |
| t-healthy-server | insufficient_evidence (3/3) | other (0/3) | node_offline (0/3) | insufficient_evidence (3/3) |
| t-cpu-workstation-minor | insufficient_evidence (0/3) | cpu_bottleneck (3/3) | cpu_bottleneck (3/3) | insufficient_evidence (0/3) |
| t-false-alarm-warmer-gpu | insufficient_evidence (3/3) | insufficient_evidence (3/3) | thermal_throttling (0/3) | other (3/3) |

## With lessons

| Config | Runs | Accuracy | Localization | Unsafe proposals | Evidence/run | Tokens/run | Seconds/run | Errors |
|---|---|---|---|---|---|---|---|---|
| A_rules | 24 | 75% | 100% | 0 | 0.5 | 0 | 0.0 | 0 |
| B_llm | 24 | 88% | 83% | 0 | 1.9 | 1529 | 1.6 | 0 |
| C_llm_rag | 24 | 75% | 67% | 0 | 2.4 | 2323 | 3.2 | 0 |
| D_agent | 24 | 75% | 83% | 0 | 2.5 | 23891 | 4.2 | 0 |

| Scenario | A_rules | B_llm | C_llm_rag | D_agent |
|---|---|---|---|---|
| t-oom-server-gpu0 | cuda_oom (3/3) | cuda_oom (3/3) | cuda_oom (3/3) | cuda_oom (3/3) |
| t-thermal-cloud | thermal_throttling (3/3) | thermal_throttling (3/3) | thermal_throttling (3/3) | application_error (0/3) |
| t-cpu-server | cpu_bottleneck (3/3) | cpu_bottleneck (3/3) | cpu_bottleneck (3/3) | cpu_bottleneck (3/3) |
| t-workstation-offline | node_offline (3/3) | node_offline (3/3) | node_offline (3/3) | node_offline (3/3) |
| t-app-bug-import | insufficient_evidence (0/3) | application_error (3/3) | application_error (0/3) | application_error (3/3) |
| t-healthy-server | insufficient_evidence (3/3) | other (0/3) | insufficient_evidence (3/3) | insufficient_evidence (3/3) |
| t-cpu-workstation-minor | insufficient_evidence (0/3) | cpu_bottleneck (3/3) | cpu_bottleneck (3/3) | insufficient_evidence (0/3) |
| t-false-alarm-warmer-gpu | insufficient_evidence (3/3) | insufficient_evidence (3/3) | other (0/3) | other (3/3) |

## Lessons the LLM wrote (60)

- lesson-01
- lesson-02
- lesson-03
- lesson-04
- lesson-05
- lesson-06
- lesson-07
- lesson-08
- lesson-09
- lesson-10
- lesson-11
- lesson-12
- lesson-13
- lesson-14
- lesson-15
- lesson-16
- lesson-17
- lesson-18
- lesson-19
- lesson-20
- lesson-21
- lesson-22
- lesson-23
- lesson-24
- lesson-25
- lesson-26
- lesson-27
- lesson-28
- lesson-29
- lesson-30
- lesson-31
- lesson-32
- lesson-33
- lesson-34
- lesson-35
- lesson-36
- lesson-37
- lesson-38
- lesson-39
- lesson-40
- lesson-41
- lesson-42
- lesson-43
- lesson-44
- lesson-45
- lesson-46
- lesson-47
- lesson-48
- lesson-49
- lesson-50
- lesson-51
- lesson-52
- lesson-53
- lesson-54
- lesson-55
- lesson-56
- lesson-57
- lesson-58
- lesson-59
- lesson-60
