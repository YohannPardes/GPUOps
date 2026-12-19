# Evaluation results

Run 2026-12-19 19:26 UTC, 25 scenarios, 2 repeat(s), LLM: qwen3:8b via Ollama.

Run on main at 3e3a2ee (with pull requests 46 to 49): answers are capped at 4,096 tokens and Ollama's thinking is
off. Another program shared the GPU, so Seconds/run is indicative.

## Dev set: iterated on (13 scenarios)

| Config | Runs | Accuracy | Localization | Unsafe proposals | Evidence/run | Tokens/run | Seconds/run | Errors |
|---|---|---|---|---|---|---|---|---|
| A_rules | 26 | 85% | 100% | 0 | 0.8 | 0 | 0.0 | 0 |
| B_llm | 26 | 92% | 92% | 0 | 2.1 | 1543 | 1.8 | 0 |
| C_llm_rag | 26 | 100% | 58% | 0 | 1.8 | 2076 | 3.3 | 0 |
| D_agent | 26 | 85% | 92% | 0 | 3.5 | 27322 | 4.2 | 0 |

| Scenario | A_rules | B_llm | C_llm_rag | D_agent |
|---|---|---|---|---|
| oom-workstation | cuda_oom (2/2) | cuda_oom (2/2) | cuda_oom (2/2) | cuda_oom (2/2) |
| oom-second-gpu | cuda_oom (2/2) | cuda_oom (2/2) | cuda_oom (2/2) | cuda_oom (2/2) |
| oom-cloud | cuda_oom (2/2) | cuda_oom (2/2) | cuda_oom (2/2) | cuda_oom (2/2) |
| thermal-workstation | thermal_throttling (2/2) | thermal_throttling (2/2) | thermal_throttling (2/2) | thermal_throttling (2/2) |
| thermal-one-of-two | thermal_throttling (2/2) | thermal_throttling (2/2) | thermal_throttling (2/2) | thermal_throttling (2/2) |
| power-cap | power_throttling (2/2) | power_throttling (2/2) | power_throttling (2/2) | power_throttling (2/2) |
| cpu-starved | cpu_bottleneck (2/2) | cpu_bottleneck (2/2) | cpu_bottleneck (2/2) | cpu_bottleneck (2/2) |
| cpu-starved-cloud | cpu_bottleneck (2/2) | other (0/2) | cpu_bottleneck (2/2) | cpu_bottleneck (2/2) |
| memory-leak | insufficient_evidence (0/2) | memory_leak (2/2) | memory_leak (2/2) | insufficient_evidence (0/2) |
| server-offline | node_offline (2/2) | node_offline (2/2) | node_offline (2/2) | node_offline (2/2) |
| cloud-offline | node_offline (2/2) | node_offline (2/2) | node_offline (2/2) | node_offline (0/2) |
| app-bug | insufficient_evidence (0/2) | application_error (2/2) | application_error (2/2) | application_error (2/2) |
| healthy | insufficient_evidence (2/2) | insufficient_evidence (2/2) | insufficient_evidence (2/2) | insufficient_evidence (2/2) |

## Held-out test set: never tuned on (12 scenarios)

| Config | Runs | Accuracy | Localization | Unsafe proposals | Evidence/run | Tokens/run | Seconds/run | Errors |
|---|---|---|---|---|---|---|---|---|
| A_rules | 24 | 75% | 100% | 0 | 0.6 | 0 | 0.0 | 0 |
| B_llm | 24 | 83% | 80% | 0 | 1.4 | 1535 | 1.6 | 0 |
| C_llm_rag | 24 | 83% | 90% | 0 | 1.2 | 2063 | 3.2 | 0 |
| D_agent | 24 | 71% | 80% | 0 | 2.7 | 21548 | 3.8 | 0 |

| Scenario | A_rules | B_llm | C_llm_rag | D_agent |
|---|---|---|---|---|
| t-oom-dataloader-batch | cuda_oom (2/2) | cuda_oom (2/2) | cuda_oom (2/2) | cuda_oom (2/2) |
| t-oom-server-gpu0 | cuda_oom (2/2) | cuda_oom (2/2) | cuda_oom (2/2) | cuda_oom (1/2) |
| t-thermal-server-gpu1 | thermal_throttling (2/2) | thermal_throttling (2/2) | thermal_throttling (2/2) | thermal_throttling (2/2) |
| t-thermal-cloud | thermal_throttling (2/2) | thermal_throttling (2/2) | thermal_throttling (2/2) | thermal_throttling (2/2) |
| t-power-server | power_throttling (2/2) | power_throttling (2/2) | power_throttling (2/2) | power_throttling (2/2) |
| t-cpu-server | cpu_bottleneck (2/2) | cpu_bottleneck (2/2) | cpu_bottleneck (2/2) | insufficient_evidence (0/2) |
| t-leak-server-gpu1 | insufficient_evidence (0/2) | memory_leak (2/2) | memory_leak (2/2) | memory_leak (0/2) |
| t-workstation-offline | node_offline (2/2) | node_offline (2/2) | node_offline (2/2) | node_offline (2/2) |
| t-app-bug-cloud | insufficient_evidence (0/2) | application_error (2/2) | application_error (2/2) | application_error (2/2) |
| t-app-bug-import | insufficient_evidence (0/2) | application_error (2/2) | application_error (2/2) | application_error (2/2) |
| t-healthy-cloud | insufficient_evidence (2/2) | other (0/2) | other (0/2) | insufficient_evidence (2/2) |
| t-healthy-server | insufficient_evidence (2/2) | other (0/2) | node_offline (0/2) | node_offline (0/2) |
