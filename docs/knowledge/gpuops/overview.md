---
title: "What GPUOps is and what it can do"
kind: documentation
source: gpuops
url: https://github.com/YohannPardes/gpuops/blob/main/Documentation.md
license: "GPUOps project documentation"
retrieved: 2026-12-19
---

# What GPUOps is and what it can do

## What GPUOps does
GPUOps AI is an operations assistant for a small multi-GPU fleet: GPU machines the team owns (a Windows 11 workstation with an RTX 5090, Linux servers read over SSH) plus cloud GPUs rented when the owned ones are full. It watches the fleet's telemetry, raises alerts from monitoring rules, schedules and preempts GPU jobs, investigates incidents with an AI agent grounded in runbooks, documentation and past incidents, and asks the administrator on Telegram before anything risky happens.

## The main principle: the agent recommends, the backend executes
The AI agent never places a job, rents a GPU or stops a node by itself. It files a proposal (an action), and deterministic code decides whether that action runs on its own or waits for a person's approval. Placement, preemption, rule evaluation and approval are plain code, not LLM decisions.

## What you can ask the GPUOps chat
The chat (Telegram, or POST /api/questions) answers questions with the agent's read tools and the knowledge base:
- The state of the fleet: which nodes and GPUs are online, their temperature, power, VRAM and utilization, and their recent history.
- Jobs: what is queued or running, a job's logs, why a job is waiting, where a new job would go (a dry run of the scheduler), and how past runs of a job went.
- Incidents: why a job failed or a GPU throttles. When the agent finds a real problem it also files an incident report.
- GPU knowledge: specs of the fleet's GPUs, nvidia-smi and NVML, throttling, Xid errors, drivers and CUDA, PyTorch memory and CUDA out-of-memory errors, checkpointing, multi-GPU training, containers.
- Cloud: what could be rented now and at what price, within the fleet's limits.
- How GPUOps itself works: importance and preemption, approvals, monitoring rules, the cloud burst.

The agent answers from what its tools and the knowledge base return. When the evidence doesn't support an answer, it says it has insufficient evidence rather than guessing.

## What the chat can do besides answering
- Draft a monitoring rule from plain language ("alert me when GPU 0 is above 85 C for 5 minutes"): POST /api/rules/from-text.
- Draft a job from plain language: POST /api/jobs/from-text returns a JobSpec to confirm; nothing runs until it is submitted to POST /api/jobs.
- Propose actions: schedule a job, cancel or move a job, change a job's importance, rent or stop a cloud node, create a rule, send a notification. The risky ones wait for approval.

## Parts of the system
- Control plane: one process (API, a tick every 5 seconds, the Telegram bot) on an always-on server, with SQLite for records and Qdrant for the knowledge base vectors.
- Node agents: one on each GPU machine. Every 2 seconds a node agent sends telemetry (NVML on Windows or Linux, nvidia-smi over SSH, or a replay), reports its jobs and fetches what it should start or stop.
- LLMs: the Claude API, an OpenAI-compatible API and Ollama on the local GPU are tried in that order on every call, so the assistant still works when one is down.
