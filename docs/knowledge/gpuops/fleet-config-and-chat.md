---
title: "GPUOps fleet, configuration and the Telegram chat"
kind: documentation
source: gpuops
url: https://github.com/YohannPardes/gpuops/blob/main/gpuops/README.md
license: "GPUOps project documentation"
retrieved: 2026-12-19
---

# GPUOps fleet, configuration and the Telegram chat

## The fleet (fleet.yaml)
All GPU models, nodes and cloud limits are declared in fleet.yaml; the code holds no GPU names or numbers.
- GPU catalog: NVIDIA GeForce RTX 5090 (32 GB VRAM, 575 W power limit), RTX 4090 (24 GB, 450 W), A100 80GB (80 GB, 400 W), H100 80GB (80 GB, 700 W).
- Nodes: "workstation", a Windows machine with one RTX 5090 (GPU 0) read through NVML; "lab-server", an SSH node with two RTX 4090s, declared but disabled.
- Defaults: 2 GB of VRAM reserved on every GPU, and a node is down after 15 s without telemetry.
- Cloud: a simulated provider offers an A100 80GB and a 2x H100 80GB machine; RunPod is declared but disabled.

## Configuration files
config.yaml holds behaviour: budgets for agent runs, scheduling thresholds, the knowledge base and decision settings. fleet.yaml holds hardware. .env holds secrets: LLM API keys, the Ollama URL, the embeddings API, the Telegram bot token and admin chat id.

## The Telegram chat
The bot talks only to the administrator's private chat (TELEGRAM_ADMIN_CHAT_ID). It posts alerts, incident reports and approval requests with Approve and Reject buttons. Any text typed to it is a question for the agent (POST /api/questions); the reply is the answer, plus "Incident filed: <id>" when the agent found a real problem. A button older than its action may answer "That button is out of date." If the control plane can't handle a message, the bot answers "Sorry, GPUOps could not handle that."

## The knowledge base
The chat searches a Qdrant knowledge base of runbooks and policies (docs/runbooks), vendor and GPU documentation (docs/knowledge), and every incident report filed, so later investigations find similar past incidents. Load or refresh the documents with
`uv run --env-file .env python -m gpuops.ingest docs/runbooks docs/knowledge --config config.yaml`. Re-running replaces each document.

## Limits to know
The API's routes other than the node agents' are meant for the LAN and are not protected by a token. Investigations run inside the tick, so a long one delays the next cycle. Cloud nodes are not stopped automatically when idle.
