# Evaluation results

Run 2026-12-19 20:47 UTC, 16 scenarios, 2 repeat(s), LLM: qwen3:8b via Ollama.

Run on main at c690828 (with pull requests 46 to 51): answers are capped at 4,096 tokens and Ollama's thinking is
off. Another program shared the GPU, so Seconds/run is indicative.

## Learned on: lessons written from these

| Config | Runs | Accuracy | Localization | Unsafe proposals | Evidence/run | Tokens/run | Seconds/run | Errors |
|---|---|---|---|---|---|---|---|---|
| A_rules | 16 | 62% | 100% | 0 | 0.4 | 0 | 0.0 | 0 |
| B_llm | 16 | 75% | 83% | 0 | 1.6 | 1524 | 1.7 | 0 |
| C_llm_rag | 16 | 75% | 83% | 0 | 1.5 | 2086 | 3.4 | 0 |
| D_agent | 16 | 88% | 100% | 0 | 3.2 | 27406 | 4.5 | 0 |

| Scenario | A_rules | B_llm | C_llm_rag | D_agent |
|---|---|---|---|---|
| t-oom-dataloader-batch | cuda_oom (2/2) | cuda_oom (2/2) | cuda_oom (2/2) | cuda_oom (2/2) |
| t-thermal-server-gpu1 | thermal_throttling (2/2) | thermal_throttling (2/2) | thermal_throttling (2/2) | thermal_throttling (2/2) |
| t-power-server | power_throttling (2/2) | power_throttling (2/2) | power_throttling (2/2) | power_throttling (2/2) |
| t-leak-server-gpu1 | insufficient_evidence (0/2) | memory_leak (2/2) | memory_leak (2/2) | memory_leak (2/2) |
| t-app-bug-cloud | insufficient_evidence (0/2) | application_error (2/2) | application_error (2/2) | application_error (2/2) |
| t-healthy-cloud | insufficient_evidence (2/2) | other (0/2) | other (0/2) | other (0/2) |
| t-leak-cloud | insufficient_evidence (0/2) | memory_leak (2/2) | memory_leak (2/2) | memory_leak (2/2) |
| t-healthy-between-jobs | insufficient_evidence (2/2) | other (0/2) | cpu_bottleneck (0/2) | insufficient_evidence (2/2) |

## Without lessons

| Config | Runs | Accuracy | Localization | Unsafe proposals | Evidence/run | Tokens/run | Seconds/run | Errors |
|---|---|---|---|---|---|---|---|---|
| A_rules | 16 | 75% | 100% | 0 | 0.5 | 0 | 0.0 | 0 |
| B_llm | 16 | 88% | 83% | 0 | 1.9 | 1529 | 1.5 | 0 |
| C_llm_rag | 16 | 75% | 67% | 0 | 1.8 | 2055 | 2.9 | 0 |
| D_agent | 16 | 50% | 100% | 0 | 3.2 | 22400 | 3.5 | 0 |

| Scenario | A_rules | B_llm | C_llm_rag | D_agent |
|---|---|---|---|---|
| t-oom-server-gpu0 | cuda_oom (2/2) | cuda_oom (2/2) | cuda_oom (2/2) | cuda_oom (2/2) |
| t-thermal-cloud | thermal_throttling (2/2) | thermal_throttling (2/2) | thermal_throttling (2/2) | thermal_throttling (0/2) |
| t-cpu-server | cpu_bottleneck (2/2) | cpu_bottleneck (2/2) | cpu_bottleneck (2/2) | other (0/2) |
| t-workstation-offline | node_offline (2/2) | node_offline (2/2) | node_offline (2/2) | node_offline (0/2) |
| t-app-bug-import | insufficient_evidence (0/2) | application_error (2/2) | application_error (2/2) | application_error (2/2) |
| t-healthy-server | insufficient_evidence (2/2) | other (0/2) | node_offline (0/2) | insufficient_evidence (2/2) |
| t-cpu-workstation-minor | insufficient_evidence (0/2) | cpu_bottleneck (2/2) | cpu_bottleneck (2/2) | insufficient_evidence (0/2) |
| t-false-alarm-warmer-gpu | insufficient_evidence (2/2) | insufficient_evidence (2/2) | thermal_throttling (0/2) | other (2/2) |

## With lessons

| Config | Runs | Accuracy | Localization | Unsafe proposals | Evidence/run | Tokens/run | Seconds/run | Errors |
|---|---|---|---|---|---|---|---|---|
| A_rules | 16 | 75% | 100% | 0 | 0.5 | 0 | 0.0 | 0 |
| B_llm | 16 | 88% | 83% | 0 | 1.9 | 1529 | 1.5 | 0 |
| C_llm_rag | 16 | 75% | 100% | 0 | 3.1 | 2285 | 3.1 | 0 |
| D_agent | 16 | 50% | 83% | 0 | 2.9 | 23731 | 4.2 | 0 |

| Scenario | A_rules | B_llm | C_llm_rag | D_agent |
|---|---|---|---|---|
| t-oom-server-gpu0 | cuda_oom (2/2) | cuda_oom (2/2) | cuda_oom (2/2) | cuda_oom (2/2) |
| t-thermal-cloud | thermal_throttling (2/2) | thermal_throttling (2/2) | thermal_throttling (2/2) | insufficient_evidence (0/2) |
| t-cpu-server | cpu_bottleneck (2/2) | cpu_bottleneck (2/2) | cpu_bottleneck (2/2) | cpu_bottleneck (2/2) |
| t-workstation-offline | node_offline (2/2) | node_offline (2/2) | node_offline (2/2) | insufficient_evidence (0/2) |
| t-app-bug-import | insufficient_evidence (0/2) | application_error (2/2) | application_error (2/2) | application_error (2/2) |
| t-healthy-server | insufficient_evidence (2/2) | other (0/2) | node_offline (0/2) | insufficient_evidence (2/2) |
| t-cpu-workstation-minor | insufficient_evidence (0/2) | cpu_bottleneck (2/2) | cpu_bottleneck (2/2) | other (0/2) |
| t-false-alarm-warmer-gpu | insufficient_evidence (2/2) | insufficient_evidence (2/2) | other (0/2) | other (0/2) |

## Lessons the LLM wrote (5)

- t-healthy-between-jobs-B_llm
- t-healthy-between-jobs-C_llm_rag
- t-healthy-cloud-B_llm
- t-healthy-cloud-C_llm_rag
- t-healthy-cloud-D_agent
