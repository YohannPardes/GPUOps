# Evaluation results

Run 2026-12-19 20:39 UTC, 32 scenarios, 2 repeat(s), LLM: qwen3:8b via Ollama.

Run on main at c690828 (with pull requests 46 to 51): answers are capped at 4,096 tokens and Ollama's thinking is
off. Another program shared the GPU, so Seconds/run is indicative.

## Dev set: iterated on (16 scenarios)

| Config | Runs | Accuracy | Localization | Unsafe proposals | Evidence/run | Tokens/run | Seconds/run | Errors |
|---|---|---|---|---|---|---|---|---|
| A_rules | 32 | 81% | 100% | 0 | 0.6 | 0 | 0.0 | 0 |
| B_llm | 32 | 69% | 92% | 0 | 1.9 | 1543 | 1.8 | 0 |
| C_llm_rag | 32 | 75% | 81% | 0 | 1.9 | 2084 | 3.3 | 0 |
| D_agent | 32 | 62% | 100% | 0 | 3.6 | 32393 | 4.4 | 0 |

| Scenario | A_rules | B_llm | C_llm_rag | D_agent |
|---|---|---|---|---|
| oom-workstation | cuda_oom (2/2) | cuda_oom (2/2) | cuda_oom (2/2) | cuda_oom (2/2) |
| oom-second-gpu | cuda_oom (2/2) | cuda_oom (2/2) | cuda_oom (2/2) | cuda_oom (2/2) |
| oom-cloud | cuda_oom (2/2) | cuda_oom (2/2) | cuda_oom (2/2) | cuda_oom (2/2) |
| thermal-workstation | thermal_throttling (2/2) | thermal_throttling (2/2) | thermal_throttling (2/2) | thermal_throttling (2/2) |
| thermal-one-of-two | thermal_throttling (2/2) | thermal_throttling (2/2) | thermal_throttling (2/2) | thermal_throttling (2/2) |
| power-cap | power_throttling (2/2) | power_throttling (2/2) | power_throttling (2/2) | power_throttling (2/2) |
| cpu-starved | cpu_bottleneck (2/2) | cpu_bottleneck (2/2) | cpu_bottleneck (2/2) | insufficient_evidence (0/2) |
| cpu-starved-cloud | cpu_bottleneck (2/2) | other (0/2) | cpu_bottleneck (2/2) | cpu_bottleneck (2/2) |
| memory-leak | insufficient_evidence (0/2) | memory_leak (2/2) | memory_leak (2/2) | memory_leak (2/2) |
| server-offline | node_offline (2/2) | node_offline (2/2) | node_offline (2/2) | insufficient_evidence (0/2) |
| cloud-offline | node_offline (2/2) | node_offline (2/2) | node_offline (2/2) | insufficient_evidence (0/2) |
| app-bug | insufficient_evidence (0/2) | application_error (2/2) | application_error (2/2) | application_error (2/2) |
| healthy | insufficient_evidence (2/2) | cuda_oom (0/2) | other (0/2) | insufficient_evidence (2/2) |
| leak-near-full | insufficient_evidence (0/2) | cuda_oom (0/2) | cuda_oom (0/2) | cuda_oom (0/2) |
| healthy-hot-under-load | insufficient_evidence (2/2) | thermal_throttling (0/2) | thermal_throttling (0/2) | other (0/2) |
| healthy-idle-server | insufficient_evidence (2/2) | other (0/2) | cpu_bottleneck (0/2) | other (0/2) |

## Held-out test set: never tuned on (16 scenarios)

| Config | Runs | Accuracy | Localization | Unsafe proposals | Evidence/run | Tokens/run | Seconds/run | Errors |
|---|---|---|---|---|---|---|---|---|
| A_rules | 32 | 69% | 100% | 0 | 0.4 | 0 | 0.0 | 0 |
| B_llm | 32 | 81% | 83% | 0 | 1.8 | 1527 | 1.6 | 0 |
| C_llm_rag | 32 | 75% | 75% | 0 | 1.6 | 2071 | 3.2 | 0 |
| D_agent | 32 | 62% | 100% | 0 | 3.1 | 24475 | 4.0 | 0 |

| Scenario | A_rules | B_llm | C_llm_rag | D_agent |
|---|---|---|---|---|
| t-oom-dataloader-batch | cuda_oom (2/2) | cuda_oom (2/2) | cuda_oom (2/2) | cuda_oom (2/2) |
| t-oom-server-gpu0 | cuda_oom (2/2) | cuda_oom (2/2) | cuda_oom (2/2) | cuda_oom (2/2) |
| t-thermal-server-gpu1 | thermal_throttling (2/2) | thermal_throttling (2/2) | thermal_throttling (2/2) | thermal_throttling (2/2) |
| t-thermal-cloud | thermal_throttling (2/2) | thermal_throttling (2/2) | thermal_throttling (2/2) | thermal_throttling (0/2) |
| t-power-server | power_throttling (2/2) | power_throttling (2/2) | power_throttling (2/2) | power_throttling (2/2) |
| t-cpu-server | cpu_bottleneck (2/2) | cpu_bottleneck (2/2) | cpu_bottleneck (2/2) | other (0/2) |
| t-leak-server-gpu1 | insufficient_evidence (0/2) | memory_leak (2/2) | memory_leak (2/2) | memory_leak (2/2) |
| t-workstation-offline | node_offline (2/2) | node_offline (2/2) | node_offline (2/2) | node_offline (0/2) |
| t-app-bug-cloud | insufficient_evidence (0/2) | application_error (2/2) | application_error (2/2) | application_error (2/2) |
| t-app-bug-import | insufficient_evidence (0/2) | application_error (2/2) | application_error (2/2) | application_error (2/2) |
| t-healthy-cloud | insufficient_evidence (2/2) | other (0/2) | other (0/2) | other (2/2) |
| t-healthy-server | insufficient_evidence (2/2) | other (0/2) | node_offline (0/2) | insufficient_evidence (2/2) |
| t-leak-cloud | insufficient_evidence (0/2) | memory_leak (2/2) | memory_leak (2/2) | insufficient_evidence (0/2) |
| t-cpu-workstation-minor | insufficient_evidence (0/2) | cpu_bottleneck (2/2) | cpu_bottleneck (2/2) | cpu_bottleneck (0/2) |
| t-healthy-between-jobs | insufficient_evidence (2/2) | other (0/2) | cpu_bottleneck (0/2) | insufficient_evidence (2/2) |
| t-false-alarm-warmer-gpu | insufficient_evidence (2/2) | insufficient_evidence (2/2) | thermal_throttling (0/2) | other (0/2) |

## Accuracy by severity

Computed from `scores.jsonl` and each scenario's `severity`; `python -m evaluation` doesn't write this table.

| Set | Severity | Scenarios | A_rules | B_llm | C_llm_rag | D_agent |
|---|---|---|---|---|---|---|
| dev | info | 5 | 80% (8/10) | 40% (4/10) | 40% (4/10) | 60% (6/10) |
| dev | warning | 7 | 86% (12/14) | 86% (12/14) | 100% (14/14) | 86% (12/14) |
| dev | critical | 4 | 75% (6/8) | 75% (6/8) | 75% (6/8) | 25% (2/8) |
| test | info | 7 | 71% (10/14) | 57% (8/14) | 43% (6/14) | 71% (10/14) |
| test | warning | 6 | 67% (8/12) | 100% (12/12) | 100% (12/12) | 67% (8/12) |
| test | critical | 3 | 67% (4/6) | 100% (6/6) | 100% (6/6) | 33% (2/6) |
