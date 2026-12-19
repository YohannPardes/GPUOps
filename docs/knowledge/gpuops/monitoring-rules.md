---
title: "GPUOps monitoring rules and alerts"
kind: documentation
source: gpuops
url: https://github.com/YohannPardes/gpuops/blob/main/docs/modules/monitoring.md
license: "GPUOps project documentation"
retrieved: 2026-12-19
---

# GPUOps monitoring rules and alerts

## How rules work
A monitoring rule has one or more conditions that must all hold, each a metric, an operator (>, >=, <, <=), a threshold and for_s (how long it must hold; 0 means the latest sample). It applies to a node and GPU, or to every node or GPU. Rules run without any LLM: the LLM is only used once, to draft a rule from plain language.

## Metrics a rule can watch
Per GPU: gpu_utilization_pct, gpu_memory_used_pct, gpu_temperature_c, gpu_power_w, gpu_throttled (1 if the GPU reports any throttle reason). Per node: cpu_pct, ram_used_pct, node_heartbeat_age_s. Percent thresholds must be between 0 and 100.

## Severity, action and cooldown
- severity: info, warning or critical. Notifications are routed by severity: Telegram from info up, and ntfy phone push (if configured) for critical alerts.
- action: notify sends an alert; investigate also hands the anomaly to the AI agent, which investigates and files an incident report.
- cooldown_s (default 600): the shortest time between two alerts of the same rule on the same GPU. A rule fires once when its conditions start to hold, stays quiet while they keep holding, and fires again only after they clear and come back past the cooldown.
- only_while_job_running: the rule counts only while a job runs on that GPU.

## Creating and deleting rules
Ask in plain language, for example "warn me if the 5090 stays above 85 C for 5 minutes while a job runs". The agent drafts a rule (POST /api/rules/from-text) and it is saved with created_by user. List rules with GET /api/rules and delete one with DELETE /api/rules/{id}. A rule naming a node or GPU not in the fleet is refused.

## Built-in rule: node silent
builtin-node-silent raises a critical alert when a node has sent no telemetry for more than defaults.heartbeat_timeout_s (15 s in fleet.yaml), and the node is marked offline. Built-in rules can't be deleted. Readings from a node that went silent never fire other rules.
