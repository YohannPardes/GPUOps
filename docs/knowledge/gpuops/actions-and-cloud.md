---
title: "GPUOps actions and approvals"
kind: documentation
source: gpuops
url: https://github.com/YohannPardes/gpuops/blob/main/Documentation.md
license: "GPUOps project documentation"
retrieved: 2026-12-19
---

# GPUOps actions and approvals

## Which actions need approval
The kind of action alone decides, never what the AI says:
- Run on their own: schedule_job (on owned GPUs), create_monitoring_rule, send_notification.
- Wait for a person's approval: cancel_job, move_job, change_job_importance, provision_node (renting a cloud GPU), stop_node.
Anything that costs money, kills work or changes priorities waits for a person.

## How to approve or reject
The administrator gets a Telegram message with Approve and Reject buttons. A press calls POST /api/actions/{id}/approve or /reject; the approved action runs on the next tick (within about 5 seconds), and at most once. Pending and past actions are listed at GET /api/actions. Approving an action already decided returns 409 ("already decided"); a button for an action that no longer exists answers "no longer exists".

## Cloud burst: renting a GPU when the fleet is full
A job goes to a rented cloud GPU only when it sets allow_cloud: true and no owned GPU can hold it; owned GPUs are always tried first. GPUOps proposes the cheapest offer that fits (VRAM per GPU, GPU count, the provider's allowed models, the job's max_cost_per_hour and the fleet budget left) and a person must approve it. A rejected rental cancels the job.

## Cloud limits (fleet.yaml, cloud section)
- max_nodes: the most cloud nodes rented at once (2).
- max_cost_per_hour: the most all cloud nodes may cost together per hour (3.0 USD).
- idle_stop_minutes: declared (15) but not enforced yet; stop an idle node with an approved stop_node.
A rental that would break a limit is refused even with approval. The limits are checked again at rental time with the offer's current price. For the demo, cloud GPUs come from a simulated provider with made-up prices (an A100 80GB at 1.6 USD per hour, two H100 80GB at 5.0 USD per hour); the RunPod adapter is not built.
