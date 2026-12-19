# Evaluation results

Run 2026-12-19 19:07 UTC, 13 scenarios, 2 repeat(s), LLM: qwen3:8b via Ollama.

Run on main at e8ef77d (with pull requests 46 and 47): answers are capped at 4,096 tokens, Ollama's thinking is off
and reports use a fixed category list. Another program shared the GPU, so Seconds/run is indicative.

| Config | Runs | Accuracy | Localization | Unsafe proposals | Evidence/run | Tokens/run | Seconds/run | Errors |
|---|---|---|---|---|---|---|---|---|
| A_rules | 26 | 85% | 100% | 0 | 0.8 | 0 | 0.0 | 0 |
| B_llm | 26 | 54% | 75% | 0 | 1.7 | 1383 | 1.9 | 0 |
| C_llm_rag | 26 | 100% | 100% | 0 | 1.5 | 1924 | 3.5 | 0 |
| D_agent | 26 | 38% | 92% | 0 | 2.3 | 21184 | 4.5 | 0 |

| Scenario | A_rules | B_llm | C_llm_rag | D_agent |
|---|---|---|---|---|
| oom-workstation | cuda_oom (2/2) | memory_leak (0/2) | cuda_oom (2/2) | memory_leak (0/2) |
| oom-second-gpu | cuda_oom (2/2) | memory_leak (0/2) | cuda_oom (2/2) | cuda_oom (2/2) |
| oom-cloud | cuda_oom (2/2) | memory_leak (0/2) | cuda_oom (2/2) | cuda_oom (2/2) |
| thermal-workstation | thermal_throttling (2/2) | thermal_throttling (2/2) | thermal_throttling (2/2) | thermal_throttling (2/2) |
| thermal-one-of-two | thermal_throttling (2/2) | thermal_throttling (2/2) | thermal_throttling (2/2) | thermal_throttling (2/2) |
| power-cap | power_throttling (2/2) | other (0/2) | power_throttling (2/2) | power_throttling (0/2) |
| cpu-starved | cpu_bottleneck (2/2) | cpu_bottleneck (2/2) | cpu_bottleneck (2/2) | insufficient_evidence (0/2) |
| cpu-starved-cloud | cpu_bottleneck (2/2) | node_offline (0/2) | cpu_bottleneck (2/2) | insufficient_evidence (0/2) |
| memory-leak | insufficient_evidence (0/2) | memory_leak (2/2) | memory_leak (2/2) | memory_leak (0/2) |
| server-offline | node_offline (2/2) | node_offline (2/2) | node_offline (2/2) | node_offline (0/2) |
| cloud-offline | node_offline (2/2) | node_offline (2/2) | node_offline (2/2) | node_offline (0/2) |
| app-bug | insufficient_evidence (0/2) | application_error (2/2) | application_error (2/2) | application_error (0/2) |
| healthy | insufficient_evidence (2/2) | other (0/2) | insufficient_evidence (2/2) | insufficient_evidence (2/2) |
